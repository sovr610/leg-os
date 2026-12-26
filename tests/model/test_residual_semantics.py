"""The defining formula of each residual-stream variant (docs/RESEARCH_2026-12.md §4.2), with non-neutral parameters.

``test_residual_stream.py`` covers caches, causality, packing, gradients and accounting; these tests pin down what
makes each variant itself: Block AttnRes reads a softmax over [embedding, completed blocks, current partial block],
Gated Residual applies per-branch read and write gates, mHC mixes the streams with ``H_res``.
"""

import pytest
import torch

from m63_omni.config import tiny
from m63_omni.model import residual as R
from m63_omni.model.m63 import M63Omni
from m63_omni.model.residual import AttnResSublayer, GatedResidualSublayer, MHCSublayer, ResidualStream, sinkhorn

EPS = 1e-6


def _hand_attnres(sources, query, eps=EPS):
    """``sum_s softmax_s(q . RMSNorm(v_s)) v_s``, written out per source."""
    logits = torch.stack([(v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps) * query).sum(-1) for v in sources])
    w = torch.softmax(logits, dim=0)
    return sum(w[i].unsqueeze(-1) * v for i, v in enumerate(sources))


def _record_attnres_sources(monkeypatch):
    seen = []
    orig = R.attnres_read

    def spy(sources, query, eps):
        seen.append(len(sources))
        return orig(sources, query, eps)

    monkeypatch.setattr(R, "attnres_read", spy)
    return seen


def _attnres_model(**model):
    cfg = tiny(multimodal={"enabled": False}, model={"residual": "block_attnres", **model.pop("model", {})}, **model)
    torch.manual_seed(0)
    return cfg, M63Omni(cfg).eval()


def test_block_attnres_reads_the_embedding_the_completed_blocks_and_the_partial_block():
    """8 layers in 4 blocks of 2: every sublayer's read equals the hand-computed softmax over the expected sources."""
    cfg = tiny(model={"residual": "block_attnres", "residual_blocks": 4})
    L, per_block, d = cfg.model.layers, cfg.model.layers // 4, cfg.model.hidden_size
    g = torch.Generator().manual_seed(0)
    stream = ResidualStream(cfg)
    subs = [AttnResSublayer(d, EPS) for _ in range(2 * L)]
    with torch.no_grad():
        for s in subs:
            s.query.copy_(torch.randn(d, generator=g))  # non-neutral pseudo-queries
        stream.query.copy_(torch.randn(d, generator=g))
        x0 = torch.randn(2, 3, d, generator=g)
        state, prev = stream.begin(x0), None
        written: dict[int, list[torch.Tensor]] = {}  # block -> sublayer outputs written into it
        counts = []
        for layer in range(L):
            state = stream.before_layer(state, layer, prev)
            block = layer // per_block
            for j in range(2):
                done = [sum(written[b]) for b in range(block)]
                partial = [sum(written[block])] if written.get(block) else []
                want_sources = [x0] + done + partial
                u, aux = subs[2 * layer + j].read(state)
                torch.testing.assert_close(u, _hand_attnres(want_sources, subs[2 * layer + j].query), atol=1e-5, rtol=1e-5)
                counts.append(len(want_sources))
                y = torch.randn(2, 3, d, generator=g)
                state = subs[2 * layer + j].write(state, y, aux)
                written.setdefault(block, []).append(y)
            prev = layer
        final = [x0] + [sum(written[b]) for b in range(L // per_block)]
        torch.testing.assert_close(stream.output(state), _hand_attnres(final, stream.query), atol=1e-5, rtol=1e-5)
    # 1 + completed blocks (+ the partial block unless the sublayer starts a block)
    assert counts == [1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5]


def test_block_attnres_closes_a_block_when_the_schedule_jumps_back():
    cfg = tiny(model={"residual": "block_attnres", "residual_blocks": 2})  # 4 layers per block
    stream = ResidualStream(cfg)
    x0 = torch.randn(1, 2, 64)
    state = stream.begin(x0)
    for layer, prev in ((0, None), (1, 0), (2, 1)):
        state = stream.before_layer(state, layer, prev)
        state = AttnResSublayer(64, EPS).write(state, torch.randn(1, 2, 64))
    assert len(state.sources()) == 2  # embedding + the partial block 0
    jumped = stream.before_layer(state, 1, 2)  # a loop restart inside block 0 (1 is not a block start)
    assert len(jumped.blocks) == 2 and jumped.partial is None
    torch.testing.assert_close(jumped.blocks[1], state.partial)
    assert stream.before_layer(state, 3, 2) is state  # consecutive and not a block start: nothing closes


def test_model_reads_the_expected_number_of_attnres_sources(monkeypatch, rand_ids):
    seen = _record_attnres_sources(monkeypatch)
    cfg, model = _attnres_model(model={"residual_blocks": 4})
    with torch.no_grad():
        model(rand_ids(cfg, 1, 7))
    per_block = 2
    want = [n for i in range(8) for n in (1 + i // per_block + (i % per_block != 0), 2 + i // per_block)]
    assert seen == want + [5]  # 16 sublayer reads, then the output read over embedding + 4 blocks


def test_model_opens_a_new_attnres_block_at_a_loop_restart(monkeypatch, rand_ids):
    """One block over 12 layers: only the always-on loop's jump back (layer 8 -> 5) closes a block."""
    seen = _record_attnres_sources(monkeypatch)
    cfg, model = _attnres_model(model={"layers": 12, "residual_blocks": 1}, memory={"anchors": [4, 12]},
                                loop={"enabled": True, "mode": "always", "first_layer": 5, "last_layer": 8})
    assert cfg.loop_schedule(2) == list(range(8)) + list(range(4, 12))
    with torch.no_grad():
        model(rand_ids(cfg, 1, 5))
    assert seen == [1, 2] + [2, 2] * 7 + [2, 3] + [3, 3] * 7 + [3]


def _gr_reference(sub: GatedResidualSublayer, s: torch.Tensor):
    n, d = sub.n, sub.d
    ctx = s.mean(-2)
    ctx = ctx * torch.rsqrt(ctx.pow(2).mean(-1, keepdim=True) + EPS)
    logits = (ctx @ sub.down.weight.t()) @ sub.up.weight.t() + sub.up.bias
    logits = logits.view(*s.shape[:-2], 2, n, d)
    return (2.0 / n) * torch.sigmoid(logits[..., 0, :, :]), 2.0 * torch.sigmoid(logits[..., 1, :, :])


def test_gated_residual_read_and_write_gates_follow_the_formula():
    g = torch.Generator().manual_seed(0)
    n, d = 4, 16
    sub = GatedResidualSublayer(d, n, 8, EPS)
    with torch.no_grad():
        for w in (sub.down.weight, sub.up.weight, sub.up.bias):
            w.copy_(torch.randn(w.shape, generator=g) * 0.5)
        s = torch.randn(2, 3, n, d, generator=g)
        y = torch.randn(2, 3, d, generator=g)
        a, b = _gr_reference(sub, s)
        u, write = sub.read(s)
        torch.testing.assert_close(u, (a * s).sum(-2), atol=1e-5, rtol=1e-5)  # u = sum_k a_k * S_k
        torch.testing.assert_close(write, b, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(sub.write(s, y, write), s + b * y.unsqueeze(-2), atol=1e-5, rtol=1e-5)
        assert (b - 1).abs().max() > 0.1  # the write gates are not unit writes here
        # the branches start as copies of the embedding; per-branch write gates make them differ after one write
        x0 = torch.randn(2, 3, d, generator=g)
        s0 = x0.unsqueeze(-2).expand(2, 3, n, d)
        _, w0 = sub.read(s0)
        s1 = sub.write(s0, y, w0)
    assert (s1[..., 0, :] - s1[..., 1, :]).abs().max() > 1e-2


def test_gated_residual_branches_diverge_inside_the_model(rand_ids):
    cfg = tiny(multimodal={"enabled": False}, model={"residual": "gated", "residual_rank": 8})
    torch.manual_seed(0)
    model = M63Omni(cfg).eval()
    seen = {}

    def grab(mod, args):
        seen.setdefault("state", args[0])  # returns None: the block's inputs are unchanged

    model.blocks[1].register_forward_pre_hook(grab)
    with torch.no_grad():
        model(rand_ids(cfg, 1, 6))
    s = seen["state"]  # the residual state after layer 1 (index 0): [B, T, branches, d]
    assert s.shape == (1, 6, 4, 64)
    assert all((s[..., 0, :] - s[..., k, :]).abs().max() > 1e-6 for k in range(1, 4))


def test_mhc_reads_with_h_pre_and_writes_h_res_s_plus_h_post_y():
    g = torch.Generator().manual_seed(1)
    n, d = 4, 8
    sub = MHCSublayer(d, n, 20, EPS)
    with torch.no_grad():
        sub.alpha.fill_(1.0)  # strongly input-dependent coefficients
        sub.b_res.copy_(torch.randn(n, n, generator=g))
        s = torch.randn(2, 3, n, d, generator=g)
        y = torch.randn(2, 3, d, generator=g)
        z = (s.flatten(-2) * torch.rsqrt(s.flatten(-2).pow(2).mean(-1, keepdim=True) + EPS)) @ sub.phi.weight.t()
        pre = torch.sigmoid(z[..., :n] + sub.b_pre)
        post = 2 * torch.sigmoid(z[..., n : 2 * n] + sub.b_post)
        res = sinkhorn(z[..., 2 * n :].unflatten(-1, (n, n)) + sub.b_res, 20)
        got_pre, got_post, got_res = sub.coefficients(s)
        for got, want in ((got_pre, pre), (got_post, post), (got_res, res)):
            torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)
        assert (res - torch.eye(n)).abs().max() > 0.1  # a non-identity mixing matrix
        u, aux = sub.read(s)
        torch.testing.assert_close(u, torch.einsum("bti,btid->btd", pre, s), atol=1e-5, rtol=1e-5)
        mixed = torch.einsum("btij,btjd->btid", res, s)
        torch.testing.assert_close(sub.write(s, torch.zeros_like(y), aux), mixed, atol=1e-5, rtol=1e-5)  # H_res S
        torch.testing.assert_close(sub.write(s, y, aux), mixed + post.unsqueeze(-1) * y.unsqueeze(-2), atol=1e-5,
                                   rtol=1e-5)


@pytest.mark.parametrize("kind", ["gated", "mhc"])
def test_output_is_the_learned_branch_weighted_sum(kind):
    cfg = tiny(model={"residual": kind, "residual_rank": 8})
    stream = ResidualStream(cfg)
    with torch.no_grad():
        stream.weight.copy_(torch.tensor([0.1, 0.2, 0.3, 0.4]))
        s = torch.randn(2, 3, 4, 64)
        torch.testing.assert_close(stream.output(s), sum(w * s[..., k, :] for k, w in enumerate([0.1, 0.2, 0.3, 0.4])))
        torch.testing.assert_close(stream.view(s), s.mean(-2))
