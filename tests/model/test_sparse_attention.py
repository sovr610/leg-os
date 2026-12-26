"""QSA-style sparse attention in the global layers: equivalence, causality, decode reads, conversion, distillation."""

import dataclasses
from pathlib import Path

import pytest
import torch

from m63_omni.config import ConfigError, load_config, reference, tiny
from m63_omni.kernels.sparse_attention import block_layout, indexer_scores, pool_keys
from m63_omni.model.m63 import M63Omni
from m63_omni.model.manifest import analytic_backbone, build_manifest
from m63_omni.model.sparse_attention import (
    convert_dense_to_sparse,
    freeze_all_but_indexers,
    indexer_parameters,
    init_indexer_from_attention,
    sparse_attention_layers,
)
from m63_omni.runtime import capacity as cap
from m63_omni.train.objectives import compute_loss

ROOT = Path(__file__).resolve().parents[2]


def _sparse(budget=8, window=4, phase="sparse", **sections):
    sp = {"kind": "qsa", "budget_tokens": budget, "compress_ratio": 4, "local_window": window, "indexer_heads": 2,
          "phase": phase}
    return tiny(multimodal={"enabled": False}, attention={"sparse": sp}, **sections)


@pytest.fixture
def dense():
    torch.manual_seed(0)
    return M63Omni(tiny(multimodal={"enabled": False})).eval()


@pytest.fixture
def sparse_model():
    torch.manual_seed(0)
    return M63Omni(_sparse()).eval()


def _labels(ids):
    return torch.cat([ids[:, 1:], torch.full((ids.shape[0], 1), -100)], 1)


def test_default_is_dense_and_adds_nothing():
    cfg = reference()
    assert cfg.attention.sparse.kind == "dense"
    torch.manual_seed(0)
    m = M63Omni(tiny())
    assert not list(sparse_attention_layers(m)) and build_manifest(tiny()).total == sum(p.numel() for p in m.parameters())
    assert cap.decode_kv_bytes_read(cfg, 131072) == cap.kv_bytes(cfg, 131072)
    assert cap.session_footprint(cfg, 131072).indexer == 0 and cap.indexer_key_bytes_per_token(cfg) == 0


def test_every_global_layer_and_the_mtp_layer_are_sparse(sparse_model):
    layers = list(sparse_attention_layers(sparse_model))
    assert len(layers) == 2 + 1  # 2 backbone attention layers + the MTP layer (the model stays one attention type)
    assert sparse_model.mtp.depths[0].attn.indexer is not None


def test_converted_model_equals_dense_when_the_budget_covers_the_context(dense, rand_ids):
    sparse = convert_dense_to_sparse(dense, _sparse(budget=64))
    ids = rand_ids(dense.cfg, 2, 45)
    seg = torch.tensor([[0] * 17 + [1] * 28, [0] * 45])
    with torch.no_grad():
        for kw in ({}, {"segment_ids": seg}, {"memory_enabled": False}):
            torch.testing.assert_close(sparse(ids, **kw).logits, dense(ids, **kw).logits, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("memory_enabled", [True, False])
def test_sparse_prefill_plus_decode_equals_full_forward(sparse_model, rand_ids, memory_enabled):
    cfg = sparse_model.cfg
    ids = rand_ids(cfg, 2, 53)
    with torch.no_grad():
        full = sparse_model(ids, memory_enabled=memory_enabled).logits
        dense_like = convert_dense_to_sparse(sparse_model, _sparse(budget=64))(ids, memory_enabled=memory_enabled).logits
        assert not torch.allclose(full, dense_like, atol=1e-4)  # the budget really binds at 53 tokens
        cache, pieces, t = None, [], 0
        for n in (19, 1, 5, 8, 1, 1, 18):  # irregular prefill chunks, then single-token decode steps
            o = sparse_model(ids[:, t : t + n], cache=cache, use_cache=True, memory_enabled=memory_enabled)
            cache, t = o.cache, t + n
            pieces.append(o.logits)
    torch.testing.assert_close(torch.cat(pieces, 1), full, atol=1e-5, rtol=1e-5)


def test_decode_reads_only_the_selected_kv(sparse_model, rand_ids):
    cfg = sparse_model.cfg
    ids = rand_ids(cfg, 1, 60)
    n_mem = cfg.memory.read_tokens_per_anchor
    with torch.no_grad():
        cache = sparse_model.prefill(ids[:, :59]).cache
        sparse_model.step(ids[:, 59:], cache)
    attn = [b.mixer for b in sparse_model.blocks if b.kind == "gated_gqa"]
    expect = cap.sparse_kv_tokens_read(cfg, 60)
    assert expect == 8 + 4
    assert all(a.last_kv_tokens_read == n_mem + expect for a in attn)  # memory tokens + budget + window, not 60
    a = cfg.attention
    assert cache.kv_bytes() == 2 * 59 * 2 * a.kv_heads * a.head_dim * 4  # the stored KV is unchanged (FP32 here)
    assert cache.indexer_bytes() == 2 * 59 * a.head_dim * 4  # plus per-token indexer keys in the reference cache


def test_causality_and_document_isolation(sparse_model, rand_ids):
    cfg = sparse_model.cfg
    ids = rand_ids(cfg, 2, 48)
    with torch.no_grad():
        base = sparse_model(ids).logits
        alt = ids.clone()
        alt[:, 30:] = rand_ids(cfg, 2, 18, seed=5)
        torch.testing.assert_close(sparse_model(alt).logits[:, :30], base[:, :30], atol=1e-6, rtol=0)
        # packed documents: changing document 0 never changes document 1 (doc 1 starts mid-block at 21)
        seg = torch.tensor([[0] * 21 + [1] * 27] * 2)
        pos = torch.tensor([list(range(21)) + list(range(27))] * 2)
        other = ids.clone()
        other[:, :21] = rand_ids(cfg, 2, 21, seed=7)
        a = sparse_model(ids, segment_ids=seg, position_ids=pos).logits
        b = sparse_model(other, segment_ids=seg, position_ids=pos).logits
    torch.testing.assert_close(a[:, 21:], b[:, 21:], atol=1e-6, rtol=0)
    assert not torch.allclose(a[:, :21], b[:, :21])


def test_conversion_makes_block_scores_mean_dense_logits(dense, rand_ids):
    sparse = convert_dense_to_sparse(dense, _sparse())
    layer = next(b.mixer for b in sparse.blocks if b.kind == "gated_gqa")
    x = torch.randn(1, 24, dense.cfg.model.hidden_size)
    rope = torch.arange(24).view(1, 24)
    with torch.no_grad():
        iq, iw = layer.indexer.queries(x, rope)
        ik = layer.indexer.keys(x, rope)
        q = layer.q_norm(layer.q_proj(x).view(1, 24, layer.Hq, layer.D).transpose(1, 2))
        k, _ = layer._kv(x)
        cos, sin = layer.rope.cos_sin(rope, q.dtype)
        q, k = layer.rope.apply(q, cos, sin), layer.rope.apply(k, cos, sin)
        logits = q[:, :2] @ k[:, :1].transpose(-1, -2) * layer.D ** -0.5  # query heads 0, 1 read KV head 0
        layout = block_layout(rope, 4)
        cand = torch.ones(1, 24, layout.n_blocks, dtype=torch.bool)
        scores = indexer_scores(iq, iw, pool_keys(ik, layout), cand)
        expect = 0.5 * logits.view(1, 2, 24, 6, 4).mean(-1).sum(1)
    torch.testing.assert_close(iw, torch.full_like(iw, 0.5))
    torch.testing.assert_close(scores.float(), expect, atol=1e-5, rtol=1e-5)


def test_converted_indexer_stays_closer_to_dense_than_a_random_one(dense, rand_ids):
    cfg = _sparse(budget=8)
    converted = convert_dense_to_sparse(dense, cfg)
    random = convert_dense_to_sparse(dense, cfg)
    torch.manual_seed(1)
    for layer in sparse_attention_layers(random):
        for p in layer.indexer.parameters():
            if p.dim() == 2:
                torch.nn.init.normal_(p, std=0.02)
    errs = {"converted": 0.0, "random": 0.0}
    with torch.no_grad():
        for seed in range(4):
            ids = rand_ids(dense.cfg, 2, 64, seed=seed)
            ref = torch.softmax(dense(ids, memory_enabled=False).logits, -1)
            for name, m in (("converted", converted), ("random", random)):
                errs[name] += (torch.softmax(m(ids, memory_enabled=False).logits, -1) - ref).abs().sum(-1).mean().item()
    assert errs["converted"] < errs["random"]


def test_warmup_phase_is_dense_and_distils_only_the_indexers(dense, rand_ids):
    cfg = _sparse(budget=8, phase="warmup")
    model = convert_dense_to_sparse(dense, cfg)
    ids = rand_ids(cfg, 2, 48)
    with torch.no_grad():
        torch.testing.assert_close(model(ids).logits, dense(ids).logits, atol=1e-5, rtol=1e-5)
    trainable = freeze_all_but_indexers(model)
    assert trainable == sum(p.numel() for p in indexer_parameters(model)) > 0
    model.train()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    kls = []
    for _ in range(6):
        out = model(ids, labels=_labels(ids))
        loss = compute_loss(cfg, out)
        assert "indexer" in loss.terms
        opt.zero_grad()
        out.indexer_loss.backward()
        opt.step()
        kls.append(float(out.indexer_loss.detach()))
    assert kls[-1] < kls[0]
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)


def test_sparse_phase_trains_the_model_and_only_the_kl_reaches_the_indexer(rand_ids):
    torch.manual_seed(0)
    cfg = _sparse(budget=8)
    model = M63Omni(cfg).train()
    ids = rand_ids(cfg, 2, 40)
    out = model(ids, labels=_labels(ids), compute_mtp=True)
    assert out.indexer_loss is not None and torch.isfinite(out.indexer_loss)
    out.lm_loss.backward(retain_graph=True)
    attn = next(b.mixer for b in model.blocks if b.kind == "gated_gqa")
    assert attn.q_proj.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in indexer_parameters(model))  # top-k selection is not differentiable
    out.indexer_loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in indexer_parameters(model) if p.dim() == 2)
    assert attn.indexer.q_proj.weight.grad.abs().sum() > 0
    total = compute_loss(cfg, out)
    assert total.terms["indexer"] == pytest.approx(float(out.indexer_loss.detach()))
    with torch.no_grad():
        assert model.eval()(ids).indexer_loss is None  # no KL outside training


def test_segmented_forward_and_trainer_carry_the_indexer_loss(rand_ids):
    from m63_omni.train.trainer import Trainer, synthetic_batch

    torch.manual_seed(0)
    cfg = _sparse(budget=8)
    model = M63Omni(cfg).train()
    ids = rand_ids(cfg, 1, 40)
    out = model.forward_segmented(ids, _labels(ids), segment_len=16)
    assert out.indexer_loss is not None
    tr = Trainer(model, lambda c: synthetic_batch(cfg, c, 2, 48, 0), total_positions=96)
    m = tr.train_step()
    assert "indexer" in m and m["indexer"] > 0


def test_conversion_rejects_mismatched_configs(dense):
    with pytest.raises(ValueError, match="kind: qsa"):
        convert_dense_to_sparse(dense, dense.cfg)
    with pytest.raises(ValueError, match="differ only in attention.sparse"):
        convert_dense_to_sparse(dense, _sparse(moe={"top_k": 1}))
    bad = _sparse()
    bad = bad.replace(attention={"sparse": {"indexer_head_dim": 8}})
    torch.manual_seed(0)
    layer = next(b.mixer for b in M63Omni(bad).blocks if b.kind == "gated_gqa")
    with pytest.raises(ValueError, match="indexer_head_dim == head_dim"):
        init_indexer_from_attention(layer)


def test_nope_globals_get_a_nope_indexer():
    cfg = _sparse().replace(attention={"rotary_dims": 0})
    torch.manual_seed(0)
    layer = next(b.mixer for b in M63Omni(cfg).blocks if b.kind == "gated_gqa")
    assert layer.indexer.rope.rotary_dims == 0


def test_manifest_and_capacity_account_for_qsa():
    small = _sparse()
    torch.manual_seed(0)
    assert build_manifest(small).total == sum(p.numel() for p in M63Omni(small).parameters())
    rec = load_config(ROOT / "configs" / "recommended.yaml")
    qsa = load_config(ROOT / "configs" / "long_context_qsa.yaml").replace(attention={"sparse": {"phase": "sparse"}})
    qsa_rec = rec.replace(attention={"sparse": dataclasses.asdict(qsa.attention.sparse)})
    m, mq = build_manifest(rec), build_manifest(qsa_rec)
    assert mq.resident["gqa_mixers"] == analytic_backbone(qsa_rec)["gqa_mixers"]
    assert 25e6 < mq.active_excl_head - m.active_excl_head < 40e6  # ~31M of indexers (research: about 31M)
    dense_read, sparse_read = cap.decode_kv_bytes_read(rec, 131072), cap.decode_kv_bytes_read(qsa_rec, 131072)
    assert dense_read == 3 * 1024**3  # §4.3: 3 GiB of KV per 128K decode step with 4 KV heads in BF16
    assert dense_read / sparse_read > 25  # research: about 40x with 64-byte pooled keys and no local window
    assert cap.sparse_kv_tokens_read(qsa_rec, 1000) == 1000  # short contexts are read whole (identical to dense)
    warm = qsa_rec.replace(attention={"sparse": {"phase": "warmup"}})
    assert cap.sparse_kv_tokens_read(warm, 131072) == 131072  # the warm-up phase still attends densely
    f = cap.serving_footprint(qsa_rec, 131072)  # FP8 pooled keys of the 12 global layers and the MTP layer(s)
    assert f.indexer == (12 + qsa_rec.mtp.layers) * 131072 // 4 * 128 and f.total > cap.serving_footprint(rec, 131072).total
    assert cap.session_footprint(qsa_rec, 131072, kv_dtype_bytes=1).indexer == 12 * 131072 // 4 * 128  # no MTP KV
    assert cap.indexer_key_bytes_per_token(qsa_rec, include_mtp=True) == (12 + qsa_rec.mtp.layers) * 128 / 4


def test_model_card_reports_sparse_decode_reads_only_when_enabled():
    from m63_omni.model.card import model_card, model_card_markdown

    assert model_card(reference())["sparse_attention"] is None
    cfg = load_config(ROOT / "configs" / "long_context_qsa.yaml").replace(attention={"sparse": {"phase": "sparse"}})
    card = model_card(cfg)
    assert card["sparse_attention"]["budget_tokens"] == 2048
    assert "QSA sparse global attention" in model_card_markdown(cfg)
    assert "QSA" not in model_card_markdown(reference())


@pytest.mark.parametrize(
    "override, message",
    [
        ({"kind": "dsa"}, "sparse.kind"),
        ({"phase": "joint"}, "sparse.phase"),
        ({"budget_tokens": 2050}, "multiple of compress_ratio"),
        ({"local_window": 2}, "local_window must be >= compress_ratio"),
        ({"indexer_heads": 0}, "indexer_heads"),
        ({"indexer_rope_dims": 31}, "indexer_rope_dims"),
        ({"indexer_rope_dims": 256}, "indexer_rope_dims"),
        ({"indexer_loss_weight": -1.0}, "indexer_loss_weight"),
        ({"compress_ratio": 0}, "compress_ratio"),
        ({"bogus": 1}, "unknown key"),
    ],
)
def test_invalid_sparse_configs_are_rejected(override, message):
    with pytest.raises(ConfigError, match=message):
        reference().replace(attention={"sparse": {"kind": "qsa", **override}})


def test_decode_uses_the_gather_path_and_prefill_reports_every_key_read(sparse_model, rand_ids, monkeypatch):
    import m63_omni.kernels.sparse_attention as ks

    gathered = []
    real = ks.gather_decode_attention

    def spy(q, k, v, attended, backend="sdpa"):
        out, n = real(q, k, v, attended, backend)
        gathered.append(n)
        return out, n

    monkeypatch.setattr(ks, "gather_decode_attention", spy)
    cfg = sparse_model.cfg
    ids = rand_ids(cfg, 1, 60)
    n_mem = cfg.memory.read_tokens_per_anchor
    attn = [b.mixer for b in sparse_model.blocks if b.kind == "gated_gqa"]
    with torch.no_grad():
        cache = sparse_model.prefill(ids[:, :59]).cache
        assert not gathered  # prefill applies the selection as a mask: every key is read ...
        assert all(a.last_kv_tokens_read == n_mem + 59 for a in attn)
        assert all(a.last_kv_tokens_attended < a.last_kv_tokens_read for a in attn)  # ... though fewer are attended
        sparse_model.step(ids[:, 59:], cache)
    assert len(gathered) == len(attn) and all(n == n_mem + 8 + 4 for n in gathered)  # one gather per global layer
    assert all(a.last_kv_tokens_read == a.last_kv_tokens_attended == n_mem + 8 + 4 for a in attn)


def test_warmup_trainer_steps_change_only_the_indexers(dense):
    from m63_omni.train.trainer import Trainer, synthetic_batch

    cfg = _sparse(budget=8, phase="warmup")
    model = convert_dense_to_sparse(dense, cfg).train()
    freeze_all_but_indexers(model)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    tr = Trainer(model, lambda c: synthetic_batch(cfg, c, 2, 48, 0), total_positions=10**6)
    for _ in range(3):
        m = tr.train_step()
    after = model.state_dict()
    changed = sorted(k for k in before if not torch.equal(before[k], after[k]))
    assert changed and all(".indexer." in k for k in changed)  # router biases (buffers) included: nothing else moves
    assert m["indexer_grad_norm"] > 0 and m["backbone_grad_norm"] == 0.0
    for p in model.parameters():  # unfreezing for the joint phase resumes the router bias updates
        p.requires_grad_(True)
    router = model.blocks[0].moe.router
    bias = router.bias.clone()
    router.update_bias(torch.tensor([5.0] + [0.0] * (cfg.moe.routed_experts - 1)))
    assert not torch.equal(router.bias, bias)


def test_trainer_clips_indexer_and_backbone_gradients_separately(monkeypatch):
    from m63_omni.train.trainer import Trainer, synthetic_batch

    torch.manual_seed(0)
    cfg = _sparse(budget=8, training={"clip_grad_norm": 1.0})
    model = M63Omni(cfg).train()
    clip = []
    real = torch.nn.utils.clip_grad_norm_

    def spy(params, max_norm, *a, **k):
        params = list(params)
        clip.append({id(p) for p in params})
        return real(params, max_norm, *a, **k)

    tr = Trainer(model, lambda c: synthetic_batch(cfg, c, 2, 48, 0), total_positions=10**6)
    idx = {id(p) for p in indexer_parameters(model)}
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy)
    # a huge indexer KL weight: under one global norm it would shrink the LM update to almost nothing
    tr.cfg = cfg.replace(attention={"sparse": {"indexer_loss_weight": 1e6}})
    m = tr.train_step()
    monkeypatch.undo()
    assert clip == [{id(p) for p in model.parameters()} - idx, idx]
    assert m["indexer_grad_norm"] > 1e3 * m["backbone_grad_norm"] > 0
    torch.manual_seed(0)
    dense = M63Omni(tiny(multimodal={"enabled": False})).train()
    d = Trainer(dense, lambda c: synthetic_batch(dense.cfg, c, 2, 48, 0), total_positions=10**6).train_step()
    assert "indexer_grad_norm" not in d and "backbone_grad_norm" not in d  # default: one global clip, as before


def test_capacity_cli_and_session_report_the_indexer_cache(capsys):
    import re

    from m63_omni.cli import main
    from m63_omni.runtime.session import Session

    assert main(["capacity", "--config", str(ROOT / "configs" / "long_context_qsa.yaml")]) == 0
    out = capsys.readouterr().out
    line = next(ln for ln in out.splitlines() if ln.strip().startswith("128K:") and " GB (" in ln)
    total = float(re.search(r"128K: (\d+\.\d+) GB", line).group(1))
    assert "indexer" in line
    nums = dict(re.findall(r"(KV|MTP KV|indexer|checkpoints) (\d+\.\d+)", line))
    mb = float(re.search(r"state\+memory (\d+) MB", line).group(1))
    assert sum(float(v) for v in nums.values()) + mb / 1e3 == pytest.approx(total, abs=0.02)  # the parts add up
    lower = next(ln for ln in out.splitlines() if ln.strip().startswith("128K: KV"))
    assert "indexer" in lower
    assert main(["capacity", "--config", str(ROOT / "configs" / "long_context.yaml")]) == 0
    assert "indexer" not in capsys.readouterr().out  # dense: unchanged output

    torch.manual_seed(0)
    model = M63Omni(_sparse()).eval()
    s = Session(model, "t", "s")
    s.ingest(list(range(1, 30)))
    b = s.state_bytes()
    assert b["indexer"] == s.cache.indexer_bytes() > 0 and b["kv"] == s.cache.kv_bytes()
    torch.manual_seed(0)
    d = Session(M63Omni(tiny(multimodal={"enabled": False})).eval(), "t", "s")
    d.ingest(list(range(1, 30)))
    assert d.state_bytes()["indexer"] == 0
