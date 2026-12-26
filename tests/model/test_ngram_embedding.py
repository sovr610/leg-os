"""Hashed n-gram embedding (docs/RESEARCH_2026-12.md §4.4; Engram / Qwen4), extra-parameter mode."""

from pathlib import Path

import pytest
import torch

from m63_omni.config import ConfigError, load_config, tiny
from m63_omni.model.card import model_card_markdown
from m63_omni.model.interleave import ImagePart, TextPart, build_sequence
from m63_omni.model.m63 import M63Omni
from m63_omni.model.manifest import analytic_backbone, build_manifest
from m63_omni.model.ngram import NgramEmbedding, _is_prime, ngram_parameters, table_parameters, table_rows
from m63_omni.runtime import capacity as cap
from m63_omni.runtime import speculative
from m63_omni.runtime.session import Session

ROOT = Path(__file__).resolve().parents[2]
NG = {"enabled": True, "rows_per_head": 97, "head_dim": 8, "heads_per_order": 2}


def _model(multimodal=False, seed=0, **sections):
    ng = {**NG, **sections.pop("ngram", {})}
    cfg = tiny(ngram=ng, **({} if multimodal else {"multimodal": {"enabled": False}}), **sections)
    torch.manual_seed(seed)
    return cfg, M63Omni(cfg).eval()


def test_validation_and_default_off():
    with pytest.raises(ConfigError, match="ngram.layer"):
        tiny(ngram={"enabled": True, "layer": 9})
    with pytest.raises(ConfigError, match="orders"):
        tiny(ngram={"enabled": True, "orders": [3, 3]})
    with pytest.raises(ConfigError, match="orders"):
        tiny(ngram={"enabled": True, "orders": []})
    with pytest.raises(ConfigError, match="table size"):
        tiny(ngram={"enabled": True, "vocab_multiple": 0.0})
    with pytest.raises(ConfigError, match="conv_kernel"):
        tiny(ngram={"enabled": True, "conv_kernel": -1})
    with pytest.raises(ConfigError, match="offload"):
        tiny(ngram={"offload": "disk"})
    cfg = tiny(multimodal={"enabled": False})
    torch.manual_seed(0)
    assert M63Omni(cfg).ngram is None and build_manifest(cfg).resident["ngram"] == 0 and cap.ngram_state_bytes(cfg) == 0


def test_tables_are_distinct_primes_and_sized_from_the_vocabulary():
    cfg = tiny(ngram=NG)
    rows = table_rows(cfg.ngram, cfg.model.vocab_size)
    assert len(rows) == 4 and len(set(rows)) == 4 and all(_is_prime(r) and r >= 97 for r in rows)
    by_vocab = table_rows(tiny(ngram={"enabled": True, "vocab_multiple": 3.0}).ngram, 512)
    assert by_vocab[0] >= 1536 and len(by_vocab) == 16  # 2 orders x 8 heads per order (defaults)


def test_hash_reads_only_the_suffix_and_never_crosses_documents():
    cfg = tiny(ngram={**NG, "orders": [2, 3]})
    torch.manual_seed(0)
    ng = NgramEmbedding(cfg)
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, 448, (1, 12), generator=g)
    reset = torch.zeros(1, 12, dtype=torch.bool)
    reset[0, 0] = True
    rows, _ = ng.row_indices(ids, reset)
    assert rows.shape == (1, 12, 4) and bool((rows[0, :, 0] != rows[0, :, 2]).any())  # orders hash differently
    alt = ids.clone()
    alt[0, 3] = (alt[0, 3] + 1) % 448
    rows_alt, _ = ng.row_indices(alt, reset)
    changed = (rows_alt != rows).any(-1)[0]
    # a token is read by the 2-grams at t and t+1 and the 3-grams up to t+2, and nowhere else
    assert changed.nonzero().flatten().tolist() == [3, 4, 5]
    # a document starting at position 7 hashes exactly like the same tokens on their own
    reset2 = reset.clone()
    reset2[0, 7] = True
    rows_packed, hist = ng.row_indices(ids, reset2)
    rows_alone, _ = ng.row_indices(ids[:, 7:], reset[:, :5])
    assert torch.equal(rows_packed[:, 7:], rows_alone)
    assert hist.tolist() == [ids[0, -2:].tolist()]  # history for decoding: the last max_order - 1 tokens
    reset3 = reset.clone()
    reset3[0, 11] = True
    assert ng.row_indices(ids, reset3)[1].tolist() == [[-1, int(ids[0, 11])]]  # nothing before the last document


@pytest.mark.parametrize("conv", [4, 0])
def test_prefill_decode_matches_full_forward_and_documents_stay_isolated(conv, rand_ids):
    cfg, model = _model(ngram={"conv_kernel": conv})
    ids = rand_ids(cfg, 2, 22)
    with torch.no_grad():
        full = model(ids).logits
        cache, pieces, t = None, [], 0
        for n in (3, 1, 6):
            o = model(ids[:, t : t + n], cache=cache, use_cache=True)
            cache, t = o.cache, t + n
            pieces.append(o.logits)
        clone = cache.clone()
        while t < 22:
            o = model.step(ids[:, t : t + 1], cache)
            cache, t = o.cache, t + 1
            pieces.append(o.logits)
        torch.testing.assert_close(torch.cat(pieces, 1), full, atol=1e-5, rtol=1e-5)
        assert clone.ngram is not cache.ngram and clone.ngram.ids.shape == (2, 2)
        assert cache.ngram_bytes() == 2 * cap.ngram_state_bytes(cfg, 4)  # batch 2, FP32
        seg = torch.tensor([[0] * 9 + [1] * 13])
        pos = torch.tensor([list(range(9)) + list(range(13))])
        packed = model(ids[:1], segment_ids=seg, position_ids=pos).logits
        alone = model(ids[:1, 9:]).logits
    torch.testing.assert_close(packed[:, 9:], alone, atol=1e-5, rtol=1e-5)


def test_ngram_changes_the_output_and_gets_gradients(rand_ids):
    cfg, model = _model()
    _, ref = _model(ngram={"enabled": False})
    ids = rand_ids(cfg, 2, 13)
    with torch.no_grad():
        assert not torch.allclose(model(ids).logits, ref(ids).logits, atol=1e-4)
    model.train()
    labels = torch.cat([ids[:, 1:], torch.full((2, 1), -100)], 1)
    model(ids, labels=labels, compute_mtp=True).lm_loss.backward()
    ng = model.ngram
    for p in (ng.table.weight, ng.w_k.weight, ng.w_v.weight, ng.conv_weight, ng.q_norm.weight):
        assert p.grad is not None and p.grad.abs().sum() > 0
    assert int((ng.table.weight.grad.abs().sum(-1) > 0).sum()) <= 2 * 13 * 4  # only the rows that were read


def test_inputs_embeds_need_ngram_ids(rand_ids):
    cfg, model = _model()
    ids = rand_ids(cfg, 1, 9)
    with torch.no_grad():
        with pytest.raises(ValueError, match="ngram_ids"):
            model(inputs_embeds=model.embed(ids))
        torch.testing.assert_close(model(inputs_embeds=model.embed(ids), ngram_ids=ids).logits, model(ids).logits)


def test_injected_once_inside_a_loop(rand_ids):
    cfg, model = _model(ngram={"layer": 5}, model={"layers": 12}, memory={"anchors": [4, 12]},
                        loop={"enabled": True, "first_layer": 5, "last_layer": 8})
    ids = rand_ids(cfg, 1, 15)
    with torch.no_grad():
        full = model(ids, loop_passes=2).logits
        o = model(ids[:, :6], use_cache=True, loop_passes=2)
        cache, pieces = o.cache, [o.logits]
        for t in range(6, 15):
            o = model.step(ids[:, t : t + 1], cache)
            cache = o.cache
            pieces.append(o.logits)
    torch.testing.assert_close(torch.cat(pieces, 1), full, atol=1e-5, rtol=1e-5)


def test_parameter_accounting_extra_parameter_mode():
    for over in ({}, {"conv_kernel": 0}, {"orders": [3], "heads_per_order": 8}):
        cfg = tiny(multimodal={"enabled": False}, ngram={**NG, **over})
        torch.manual_seed(0)
        m = build_manifest(cfg)
        assert m.total == sum(p.numel() for p in M63Omni(cfg).parameters())
        assert m.resident["ngram"] == ngram_parameters(cfg) == analytic_backbone(cfg)["ngram"]
        assert m.active["ngram"] == m.resident["ngram"] - table_parameters(cfg)  # lookups are not compute
    proxy = load_config(ROOT / "configs" / "tournament" / "ngram_l2.yaml")
    pm, base = build_manifest(proxy), build_manifest(load_config(ROOT / "configs" / "proxy_1b3.yaml"))
    assert 2.0e9 < table_parameters(proxy) < 2.1e9  # "about 2B table parameters at proxy scale" (Track A)
    assert pm.active_excl_head - base.active_excl_head == pm.active["ngram"] < 0.01 * base.active_excl_head
    host = proxy.replace(ngram={"offload": "host"})
    assert cap.host_offloaded_params(host) == table_parameters(proxy) and cap.host_offloaded_params(proxy) == 0
    gb = 80e9
    assert cap.sessions_per_deployment(host, pm.total, 1, gb, 32768) > cap.sessions_per_deployment(proxy, pm.total, 1, gb, 32768)
    md = model_card_markdown(host)
    assert "N-gram embedding at layer 2" in md and "served from host DRAM" in md


def test_media_session_passes_placeholder_ids_and_replays(rand_ids):
    cfg, model = _model(multimodal=True)
    img = torch.rand(3, 16, 16, generator=torch.Generator().manual_seed(0))
    seq = build_sequence(model, [TextPart([5, 6, 7]), ImagePart(img, n_tokens=4, asset_id="a1")])
    with torch.no_grad():
        out = model(inputs_embeds=seq.inputs_embeds, ngram_ids=seq.input_ids, modality_ids=seq.modality_ids)
    assert torch.isfinite(out.logits).all()
    s = Session(model, "t", "s")
    s.ingest_media([TextPart([5, 6, 7]), ImagePart(img, n_tokens=4, asset_id="a1")])
    s.ingest([9, 10, 11])
    live = s.next_logits().clone()
    s.replay()
    torch.testing.assert_close(s.next_logits(), live, atol=1e-5, rtol=1e-5)
    assert s.cache.ngram is not None


def test_speculative_decoding_rolls_back_the_ngram_state(rand_ids):
    cfg, model = _model(mtp={"layers": 2, "draft_tokens": 2})
    prompt = rand_ids(cfg, 1, 9)
    with torch.no_grad():
        plain, _, _ = speculative.generate(model, prompt, 7)
        spec, cache, stats = speculative.generate(model, prompt, 7, draft_tokens=2)
    assert plain.tolist() == spec.tolist() and stats.drafted > 0
    assert cache.ngram.ids[0].tolist() == (prompt[0].tolist() + plain.tolist())[-2:]


def test_session_state_bytes_report_the_ngram_state(rand_ids):
    cfg, model = _model()
    s = Session(model, "t", "s")
    s.ingest(rand_ids(cfg, 1, 12)[0].tolist())
    sb = s.state_bytes()
    assert set(sb) == {"kv", "recurrent", "memory", "indexer", "ngram"}
    assert sb["ngram"] == s.cache.ngram_bytes() > 0  # token history + dilated conv history, raw token IDs included
    s.delete()
    assert s.state_bytes()["ngram"] == 0
    off = Session(_model(ngram={"enabled": False})[1], "t", "s2")
    off.ingest([5, 6, 7])
    assert off.state_bytes()["ngram"] == 0 and off.state_bytes()["kv"] > 0
