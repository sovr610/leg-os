"""Residual-stream variants (docs/RESEARCH_2026-12.md §4.2): Block AttnRes, Gated Residual, mHC."""

import pytest
import torch

from m63_omni.config import ConfigError, reference, tiny
from m63_omni.model.card import model_card_markdown
from m63_omni.model.m63 import M63Omni
from m63_omni.model.manifest import analytic_backbone, build_manifest
from m63_omni.model.residual import MHCSublayer, sinkhorn
from m63_omni.runtime import capacity as cap

KINDS = {
    "block_attnres": {"residual": "block_attnres", "residual_blocks": 4},
    "gated": {"residual": "gated", "residual_rank": 8},
    "mhc": {"residual": "mhc"},
}


def _model(kind=None, seed=0, **sections):
    model = dict(sections.pop("model", {}))
    if kind is not None:
        model.update(KINDS[kind])
    cfg = tiny(multimodal={"enabled": False}, model=model, **sections)
    torch.manual_seed(seed)
    return cfg, M63Omni(cfg).eval()


def _decode_matches_full(model, ids, chunks=(5, 1, 7), **kw):
    with torch.no_grad():
        full = model(ids, **kw).logits
        cache, pieces, t = None, [], 0
        for n in chunks:
            o = model(ids[:, t : t + n], cache=cache, use_cache=True, **kw)
            cache, t = o.cache, t + n
            pieces.append(o.logits)
        while t < ids.shape[1]:
            o = model.step(ids[:, t : t + 1], cache)
            cache, t = o.cache, t + 1
            pieces.append(o.logits)
    torch.testing.assert_close(torch.cat(pieces, 1), full, atol=2e-5, rtol=2e-5)
    return cache


def test_validation():
    with pytest.raises(ConfigError, match="model.residual must be one of"):
        tiny(model={"residual": "hyper"})
    with pytest.raises(ConfigError, match="residual_blocks must divide"):
        tiny(model={"residual": "block_attnres", "residual_blocks": 3})
    with pytest.raises(ConfigError, match="residual_branches must be >= 2"):
        tiny(model={"residual": "mhc", "residual_branches": 1})
    with pytest.raises(ConfigError, match="residual_rank"):
        tiny(model={"residual": "gated", "residual_rank": 0})
    with pytest.raises(ConfigError, match="sinkhorn"):
        tiny(model={"residual": "mhc", "residual_sinkhorn_iters": 0})
    tiny(model={"residual_blocks": 3})  # the sub-keys are inert while the residual is pre-norm


def test_default_is_the_prenorm_reference():
    cfg, model = _model()
    assert cfg.model.residual == "prenorm" and model.residual_out is None
    assert all(b.res_mixer is None and b.res_moe is None for b in model.blocks)
    assert not any("res_" in k or "residual" in k for k in model.state_dict())
    assert build_manifest(cfg).resident["residual"] == 0 and cap.residual_stream_bytes_per_token(cfg) == 2 * 64


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_prefill_decode_causality_and_packing(kind, rand_ids):
    cfg, model = _model(kind)
    ids = rand_ids(cfg, 2, 21)
    cache = _decode_matches_full(model, ids)
    _, ref = _model()
    with torch.no_grad():  # residual variants mix over depth only: the caches are those of pre-norm
        assert cache.kv_bytes() == ref(ids, use_cache=True).cache.kv_bytes()
        alt = ids.clone()
        alt[:, 13:] = rand_ids(cfg, 2, 8, seed=5)
        a, b = model(ids).logits, model(alt).logits
        torch.testing.assert_close(a[:, :13], b[:, :13], atol=1e-6, rtol=0)
        seg = torch.tensor([[0] * 9 + [1] * 12])
        pos = torch.tensor([list(range(9)) + list(range(12))])
        packed = model(ids[:1], segment_ids=seg, position_ids=pos).logits
        alone = model(ids[:1, 9:]).logits
    torch.testing.assert_close(packed[:, 9:], alone, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_gradients_reach_every_residual_parameter_with_mtp(kind, rand_ids):
    cfg, model = _model(kind)
    model.train()
    ids = rand_ids(cfg, 2, 17)
    labels = torch.cat([ids[:, 1:], torch.full((2, 1), -100)], 1)
    out = model(ids, labels=labels, compute_mtp=True)
    (out.lm_loss + out.mtp_loss + out.router_aux_loss()).backward()
    res = {n: p for n, p in model.named_parameters() if ".res_" in n or n.startswith("residual_out")}
    assert res and all(p.grad is not None and torch.isfinite(p.grad).all() for p in res.values())
    assert sum(float(p.grad.abs().sum()) for p in res.values()) > 0


def _transplant(dst, src):
    missing, unexpected = dst.load_state_dict(src.state_dict(), strict=False)
    assert not unexpected and all(".res_" in k or k.startswith("residual_out") for k in missing)


def test_identity_initialisations_reduce_to_prenorm(rand_ids):
    """At their neutral settings every variant computes the pre-norm network (the sublayers RMS-normalise their input)."""
    sec = {"model": {"norm_eps": 1e-12}}  # AttnRes averages instead of summing: equal only up to the norm's eps
    cfg, ref = _model(**sec)
    ids = rand_ids(cfg, 2, 15)
    with torch.no_grad():
        want = ref(ids).logits
        _, attn = _model("block_attnres", **sec)  # pseudo-queries start at zero: uniform average over the sources
        _transplant(attn, ref)
        torch.testing.assert_close(attn(ids).logits, want, atol=1e-4, rtol=1e-4)
        _, gated = _model("gated", **sec)
        _transplant(gated, ref)
        for b in gated.blocks:
            for r in (b.res_mixer, b.res_moe):
                r.up.weight.zero_()  # read gates 1/n over identical copies, unit write gates
        torch.testing.assert_close(gated(ids).logits, want, atol=1e-5, rtol=1e-5)
        _, mhc = _model("mhc", **sec)
        _transplant(mhc, ref)
        for b in mhc.blocks:
            for r in (b.res_mixer, b.res_moe):
                r.alpha.zero_()
                r.b_res.fill_(-1e4).fill_diagonal_(0.0)  # H_res = I exactly
        torch.testing.assert_close(mhc(ids).logits, want, atol=1e-5, rtol=1e-5)
        assert not torch.allclose(_model("mhc", **sec)[1](ids).logits, want, atol=1e-3)  # the defaults do mix


def test_sinkhorn_and_mhc_coefficients_are_doubly_stochastic():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(5, 4, 4, generator=g) * 2
    m = sinkhorn(logits, 20)
    assert (m > 0).all()
    torch.testing.assert_close(m.sum(-2), torch.ones(5, 4), atol=1e-6, rtol=0)  # columns: exact (last step)
    torch.testing.assert_close(m.sum(-1), torch.ones(5, 4), atol=1e-2, rtol=0)  # rows: converging
    torch.testing.assert_close(sinkhorn(logits, 200).sum(-1), torch.ones(5, 4), atol=1e-5, rtol=0)
    sub = MHCSublayer(8, 4, 20, 1e-6)
    with torch.no_grad():
        sub.alpha.fill_(1.0)  # a strongly input-dependent mixing matrix
        s = torch.randn(2, 3, 4, 8, generator=g)
        pre, post, res = sub.coefficients(s)
        assert pre.shape == (2, 3, 4) and post.shape == (2, 3, 4) and res.shape == (2, 3, 4, 4)
        assert ((pre > 0) & (pre < 1)).all() and ((post > 0) & (post < 2)).all()
        torch.testing.assert_close(res.sum(-2), torch.ones(2, 3, 4), atol=1e-6, rtol=0)
        torch.testing.assert_close(res.sum(-1), torch.ones(2, 3, 4), atol=1e-2, rtol=0)
        y = torch.randn(2, 3, 8, generator=g)
        _, aux = sub.read(s)
        new = sub.write(s, y, aux)
        # columns sum to one, so mixing preserves the stream sum; the write adds sum_i H_post_i * y
        torch.testing.assert_close(new.sum(-2), s.sum(-2) + post.sum(-1, keepdim=True) * y, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_loop_and_memory_anchors(kind, rand_ids):
    for mode in ("optional", "always"):
        cfg, model = _model(kind, model={"layers": 12, **KINDS[kind], "residual_blocks": 6}, memory={"anchors": [4, 12]},
                            loop={"enabled": True, "first_layer": 5, "last_layer": 8, "mode": mode})
        ids = rand_ids(cfg, 1, 13)
        kw = {"loop_passes": 2} if mode == "optional" else {}
        _decode_matches_full(model, ids, chunks=(4, 4), **kw)
        with torch.no_grad():
            out = model(ids, **kw)
            assert out.loop_passes == 2 and set(out.anchor_hidden) == {3, 11}
            assert all(h.shape == (1, 13, 64) and torch.isfinite(h).all() for h in out.anchor_hidden.values())
            seg = model.forward_segmented(ids, torch.cat([ids[:, 1:], torch.full((1, 1), -100)], 1), segment_len=8,
                                          loop_passes=2)
        assert torch.isfinite(seg.lm_loss) and seg.memory_info  # memory updated from the residual's stream view


def test_parameter_accounting_matches_code_and_closed_form():
    for kind, over in KINDS.items():
        cfg = tiny(multimodal={"enabled": False}, model=over)
        torch.manual_seed(0)
        m = build_manifest(cfg)
        assert m.total == sum(p.numel() for p in M63Omni(cfg).parameters()), kind
        assert m.resident["residual"] == analytic_backbone(cfg)["residual"] > 0, kind
        assert m.active["residual"] == m.resident["residual"]  # every gate runs on every token
    d, L = 4096, 48
    full = {k: build_manifest(reference().replace(model=v)) for k, v in
            {"block_attnres": {"residual": "block_attnres"}, "gated": {"residual": "gated"},
             "mhc": {"residual": "mhc"}}.items()}
    assert full["block_attnres"].resident["residual"] == 2 * L * d + d  # ~0 parameters (0.4M)
    per_gr = full["gated"].resident["residual"] / (2 * L)
    assert per_gr == pytest.approx(d * 256 + 256 * 8 * d + 8 * d, abs=1)  # 9.47M per sublayer at rank 256
    assert 0.15 < full["gated"].resident["residual"] / build_manifest(reference()).active_incl_head < 0.18
    assert full["mhc"].resident["residual"] / (2 * L) == pytest.approx(0.393e6, rel=0.01)  # "about 0.4M per module"
    assert all(f.total - build_manifest(reference()).total == f.resident["residual"] for f in full.values())
    assert cap.residual_stream_bytes_per_token(reference().replace(model={"residual": "block_attnres"})) == 9 * d * 2
    assert cap.residual_stream_bytes_per_token(reference().replace(model={"residual": "mhc"})) == 4 * d * 2


def test_card_reports_the_residual_only_when_changed():
    assert "Residual stream" not in model_card_markdown(reference())
    md = model_card_markdown(reference().replace(model={"residual": "gated", "residual_rank": 128}))
    assert "Residual stream: gated (branches 4, rank 128)" in md


def test_gated_norm_sub_arm(rand_ids):
    with pytest.raises(ConfigError, match="model.norm must be"):
        tiny(model={"norm": "layernorm"})
    with pytest.raises(ConfigError, match="gated_norm_rank"):
        tiny(model={"norm": "rmsnorm_gated", "gated_norm_rank": 0})
    cfg, ref = _model()
    _, gn = _model(model={"norm": "rmsnorm_gated", "gated_norm_rank": 4})
    missing, unexpected = gn.load_state_dict(ref.state_dict(), strict=False)
    assert not unexpected and all(k.endswith(("down.weight", "up.weight", "up.bias")) for k in missing)
    ids = rand_ids(cfg, 2, 13)
    with torch.no_grad():
        torch.testing.assert_close(gn(ids).logits, ref(ids).logits, atol=1e-6, rtol=1e-6)  # the gate starts at exactly 1
    _decode_matches_full(gn, ids)
    gn.train()
    labels = torch.cat([ids[:, 1:], torch.full((2, 1), -100)], 1)
    gn(ids, labels=labels).lm_loss.backward()
    assert gn.blocks[3].moe_norm.up.weight.grad.abs().sum() > 0
    c = tiny(multimodal={"enabled": False}, model={"norm": "rmsnorm_gated", "gated_norm_rank": 4, "residual": "block_attnres"})
    torch.manual_seed(0)
    m = build_manifest(c)
    assert m.total == sum(p.numel() for p in M63Omni(c).parameters())
    assert m.resident["residual"] == analytic_backbone(c)["residual"] == 2 * 8 * (2 * 64 * 4 + 64) + 2 * 8 * 64 + 64
    assert m.resident["norms"] == build_manifest(tiny(multimodal={"enabled": False})).resident["norms"]
    assert "GatedNorm: rank-16" in model_card_markdown(reference().replace(model={"norm": "rmsnorm_gated"}))
