"""Tournament arms for recurrent width, NoPE and KV heads (docs/RESEARCH_2026-12.md §4.1, §4.4, §14 #11/#21)."""

from pathlib import Path

from m63_omni.config import load_config, tiny
from m63_omni.eval.termination import POST_SFT_TERMINATION
from m63_omni.train.tournament import CandidateResult, TournamentReport, build_candidates, fit_recurrent_width, run_tournament

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ROOT / "configs" / "tournament"
NEW = ("kda_width_half", "kda_width_half_isoactive", "kda_gva2x", "kda_gva2x_isoactive", "nope_globals", "kv_heads_2")


def test_new_variants_load_standalone_and_map_onto_tiny_and_the_proxy():
    for base in (tiny(), load_config(ROOT / "configs" / "proxy_1b3.yaml"), load_config(ROOT / "configs" / "proxy_faithful.yaml")):
        by = {c.name: c.cfg for c in build_candidates(base, [VARIANTS / f"{n}.yaml" for n in NEW])}
        for name, cfg in by.items():  # inner width always follows the (possibly re-fitted) value heads
            assert cfg.gdn.inner_width == cfg.gdn.num_value_heads * cfg.gdn.value_dim, name
            assert cfg.model.hidden_size == base.model.hidden_size
        assert by["kda_gva2x"].gdn.num_value_heads == 16 and by["kda_gva2x"].layer_kinds().count("kda") > 0
        assert by["nope_globals"].attention.rotary_dims == 0 and by["kv_heads_2"].attention.kv_heads == 2
    t = {c.name: c.cfg for c in build_candidates(tiny(), [VARIANTS / f"{n}.yaml" for n in NEW])}
    assert t["kda_gva2x"].gdn.inner_width == 16 * 16 and t["kda_width_half"].gdn.inner_width == 4 * 16  # re-fitted
    pilot = load_config(VARIANTS / "kv_heads_2.yaml")
    assert pilot.attention.query_heads // pilot.attention.kv_heads == 8  # pilot shape: 16 query heads, 2 KV


def test_fit_recurrent_width_keeps_consistent_widths():
    d = tiny().to_dict()
    d["gdn"].update(value_heads=4, inner_width=999)
    assert fit_recurrent_width(d)["gdn"]["inner_width"] == 4 * 16
    d = tiny().to_dict()
    assert fit_recurrent_width(d)["gdn"]["inner_width"] == tiny().gdn.inner_width


def _result(name, loss, pending=()):
    return CandidateResult(name=name, overrides={}, resident_params=1, active_params=1.0, steps=1, positions=1,
                           train_flops=1.0, first_loss=loss, final_loss=loss, eval_loss=loss, eval_ci=(loss, loss),
                           train_tokens_per_s=1.0, prefill_tok_s=1.0, tpot_ms=1.0, kv_bytes_per_token=1.0,
                           recurrent_bytes=1, router_max_over_mean=1.0, pareto=True, pending_gates=list(pending))


def test_pending_post_sft_gate_blocks_winning_on_loss():
    rep = TournamentReport("x", "positions", [_result("ratio_3to1", 2.0), _result("nope_globals", 1.0, [POST_SFT_TERMINATION])])
    assert rep.winners == ["ratio_3to1"]
    md = rep.to_markdown()
    assert "Pending post-SFT gates" in md and "nope_globals: post_sft_termination" in md


def test_tournament_runs_the_width_and_nope_arms_on_tiny():
    cands = build_candidates(tiny(), [VARIANTS / f"{n}.yaml" for n in ("ratio_3to1", "kda_gva2x", "nope_globals")])
    rep = run_tournament(cands, steps=2, batch=2, eval_batches=1, timing_repeats=1)
    by = {r.name: r for r in rep.results}
    assert by["nope_globals"].pending_gates == [POST_SFT_TERMINATION] and "nope_globals" not in rep.winners
    assert by["kda_gva2x"].pending_gates == [] and by["kda_gva2x"].recurrent_bytes > by["ratio_3to1"].recurrent_bytes
