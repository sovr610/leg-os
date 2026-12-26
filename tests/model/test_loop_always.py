"""Always-on SMELT-style loop (docs/RESEARCH_2026-12.md §4.5, Track G G3) beside the optional loop."""

from pathlib import Path

import pytest
import torch

from m63_omni.config import ConfigError, load_config, tiny
from m63_omni.model.card import model_card, model_card_markdown
from m63_omni.model.m63 import M63Omni
from m63_omni.model.manifest import build_manifest
from m63_omni.runtime import capacity as cap
from m63_omni.runtime.session import Session
from m63_omni.train.trainer import Trainer, synthetic_batch

ROOT = Path(__file__).resolve().parents[2]
LOOP = {"enabled": True, "first_layer": 5, "last_layer": 8}


def _cfg(**loop):
    return tiny(multimodal={"enabled": False}, model={"layers": 12}, memory={"anchors": [4, 12]},
                loop={**LOOP, "mode": "always", **loop})


def _model(cfg, seed=0):
    torch.manual_seed(seed)
    return M63Omni(cfg).eval()


def test_validation():
    with pytest.raises(ConfigError, match="loop.mode must be one of"):
        _cfg(mode="sometimes")
    with pytest.raises(ConfigError, match="needs loop.enabled"):
        tiny(loop={"mode": "always"})
    with pytest.raises(ConfigError, match="only applies to the always-on loop"):
        _cfg(mode="optional", residual_scale=0.5)
    with pytest.raises(ConfigError, match="residual_scale must be > 0"):
        _cfg(residual_scale=0.0)
    # the sampling probabilities do not apply to an always-on loop, so they are not validated
    assert _cfg(train_pass_probabilities=[0.0, 1.0]).loop_always
    assert _cfg(max_passes=3).loop_pass_counts() == [3]


def test_schedule_runs_only_max_passes():
    c = _cfg()
    assert c.loop_pass_counts() == [2] and c.default_loop_passes() == 2 and c.expected_train_passes() == 2.0
    assert c.loop_schedule(2) == list(range(8)) + [4, 5, 6, 7] + list(range(8, 12))
    with pytest.raises(ConfigError, match="always-on loop"):
        c.loop_schedule(1)
    opt = _cfg(mode="optional")
    assert opt.loop_pass_counts() == [1, 2] and opt.default_loop_passes() == 1


def test_always_on_equals_the_optional_loop_at_max_passes_and_scale_matters(rand_ids):
    always, optional = _model(_cfg()), _model(_cfg(mode="optional"))
    ids = rand_ids(always.cfg, 2, 17)
    with torch.no_grad():
        a = always(ids)
        assert a.loop_passes == 2
        torch.testing.assert_close(a.logits, optional(ids, loop_passes=2).logits, atol=0, rtol=0)
        with pytest.raises(ConfigError):
            always(ids, loop_passes=1)
        scaled = _model(_cfg(residual_scale=0.5))
        assert not torch.allclose(scaled(ids).logits, a.logits, atol=1e-4)


def test_scaled_loop_prefill_decode_and_training(rand_ids):
    cfg = _cfg(residual_scale=0.5)
    model = _model(cfg)
    ids = rand_ids(cfg, 2, 19)
    with torch.no_grad():
        full = model(ids).logits
        out = model.prefill(ids[:, :8])
        cache, pieces = out.cache, [out.logits]
        assert cache.loop_passes == 2 and len(cache.layers) == 16
        for t in range(8, 19):
            o = model.step(ids[:, t : t + 1], cache)
            cache = o.cache
            pieces.append(o.logits)
    torch.testing.assert_close(torch.cat(pieces, 1), full, atol=1e-5, rtol=1e-5)
    trainer = Trainer(_model(cfg).train(), lambda c: synthetic_batch(cfg, c, 2, 16), total_positions=96)
    assert [trainer.loop_passes(s) for s in range(6)] == [2] * 6
    assert all(h["loop_passes"] == 2 for h in trainer.fit(2))


def test_session_runs_the_loop_always_and_never_switches(rand_ids):
    model = _model(_cfg())
    s = Session(model, "t", "s")
    assert s.loop_passes == 2
    s.ingest([5, 6, 7, 8])
    assert s.cache.loop_passes == 2 and s.think_harder() is None  # already at max: nothing to switch, nothing logged
    with pytest.raises(ConfigError):
        s.set_loop_passes(1)
    assert s.prefix_key().loop_passes == 2


def test_accounting_counts_the_loop_on_every_token():
    cfg, opt = _cfg(), _cfg(mode="optional")
    m = build_manifest(cfg)
    assert m.per_token_active(cfg) == m.active_with_passes(cfg, 2) > m.active_incl_head
    assert build_manifest(opt).per_token_active(opt) == m.active_incl_head  # optional sessions start at 1 pass
    # 3 attention layers, 1 of them looped: 4 KV slots per token instead of 3
    assert cap.kv_bytes_per_token(cfg) == cap.kv_bytes_per_token(opt, loop_passes=2) == 4 / 3 * cap.kv_bytes_per_token(opt)
    assert cap.gdn_state_bytes(cfg) == cap.gdn_state_bytes(opt, loop_passes=2)
    assert cap.serving_footprint(cfg, 4096).total == cap.serving_footprint(opt, 4096, loop_passes=2).total
    tc, tc_opt = cap.training_compute(cfg, manifest=m), cap.training_compute(opt, manifest=m)
    loop_extra = m.loop_extra_active(cfg)
    assert tc.backbone - tc_opt.backbone == pytest.approx(6 * 0.5 * loop_extra * tc.positions)  # 2 passes vs 1.5 expected
    card = model_card(cfg)
    assert card["loop"]["mode"] == "always" and list(card["loop"]["active_per_pass_count"]) == [2]
    assert "Always-on loop (SMELT-style)" in model_card_markdown(cfg)


def test_loop_smelt_variant_is_compute_matched_on_the_proxy():
    base = load_config(ROOT / "configs" / "proxy_1b3.yaml")
    smelt = load_config(ROOT / "configs" / "tournament" / "loop_smelt.yaml")
    mb, ms = build_manifest(base), build_manifest(smelt)
    assert smelt.loop_always and smelt.loop.residual_scale == 0.5 and (smelt.loop.first_layer, smelt.loop.last_layer) == (5, 12)
    assert ms.total / mb.total == pytest.approx(1.0, abs=0.03)  # total parameters matched
    assert ms.per_token_active(smelt) / mb.active_incl_head == pytest.approx(1.0, abs=0.01)  # 6ND matched
    assert cap.kv_bytes_per_token(smelt) <= cap.kv_bytes_per_token(base)  # KV held (here: below)
    from m63_omni.train.tournament import build_candidates

    tiny_smelt = build_candidates(tiny(), [ROOT / "configs" / "tournament" / "loop_smelt.yaml"])[0].cfg
    assert tiny_smelt.loop_always and (tiny_smelt.loop.first_layer, tiny_smelt.loop.last_layer) == (1, 4)  # re-fitted


def test_tournament_scores_an_always_on_candidate_at_its_only_pass_count():
    from m63_omni.train.tournament import build_candidates, run_tournament

    cands = build_candidates(tiny(), [ROOT / "configs" / "tournament" / n for n in ("memory_off.yaml", "loop_smelt.yaml")])
    rep = run_tournament(cands, steps=2, batch=2, seq_len=16, eval_batches=1, budget="flops", timing_repeats=1)
    smelt = next(r for r in rep.results if r.name == "loop_smelt")
    assert list(smelt.loop_eval) == [2]
    base = next(r for r in rep.results if r.name == "memory_off")
    assert smelt.active_params > build_manifest(cands[1].cfg).active_excl_head  # the loop is always counted
    assert smelt.steps <= base.steps  # the FLOPs budget charges both passes
