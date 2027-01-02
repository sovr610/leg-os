"""Tournament arms for recurrent width, NoPE and KV heads (docs/RESEARCH_2026-12.md §4.1, §4.4, §14 #11/#21)."""

from pathlib import Path

import pytest
import torch

from m63_omni.config import ConfigError, load_config, tiny
from m63_omni.eval.termination import POST_SFT_TERMINATION
from m63_omni.model.m63 import M63Omni
from m63_omni.model.manifest import build_manifest
from m63_omni.train.tournament import (
    ISOACTIVE_TOLERANCE,
    Candidate,
    CandidateResult,
    TournamentReport,
    _pareto,
    build_candidates,
    fit_recurrent_width,
    run_tournament,
    variant_directives,
)

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ROOT / "configs" / "tournament"
NEW = ("kda_width_half", "kda_width_half_isoactive", "kda_gva1x", "kda_gva1x_isoactive", "kda_gva2x",
       "kda_gva2x_isoactive", "nope_globals", "kv_heads_2")
WIDTH = ("kda", "kda_width_half", "kda_width_half_isoactive", "kda_gva1x", "kda_gva1x_isoactive", "kda_gva2x",
         "kda_gva2x_isoactive")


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


def _active(cfg):
    return build_manifest(cfg).active_excl_head


@pytest.mark.parametrize("base_file", ["proxy_1b3.yaml", "proxy_faithful.yaml"])
def test_isoactive_arms_match_kda_on_the_base_they_run_on(base_file):
    base = load_config(ROOT / "configs" / base_file)
    cands = {c.name: c for c in build_candidates(base, [VARIANTS / f"{n}.yaml" for n in WIDTH])}
    ref = _active(cands["kda"].cfg)
    for name in ("kda_width_half_isoactive", "kda_gva1x_isoactive", "kda_gva2x_isoactive"):
        c = cands[name]
        assert abs(_active(c.cfg) / ref - 1) <= ISOACTIVE_TOLERANCE, (base_file, name)
        assert c.overrides["moe"]["expert_hidden"] == c.cfg.moe.expert_hidden and "to match kda" in c.fits[0]
        assert "tournament" not in c.overrides
    ratio = {n: c.cfg.gdn.inner_width / base.model.hidden_size for n, c in cands.items()}
    assert ratio["kda_width_half"] == 0.5 and ratio["kda_gva1x"] == 1.0 and ratio["kda_gva2x"] == 2.0
    if base_file == "proxy_faithful.yaml":  # already 0.5x: the half arm is the kda arm, the 1x arm is grouped heads
        assert cands["kda_width_half"].cfg.fingerprint() == cands["kda"].cfg.fingerprint()
        assert cands["kda_gva1x"].cfg.gdn.value_heads == 8 and cands["kda_gva1x"].cfg.gdn.heads == 4
        assert (cands["kda_gva2x_isoactive"].cfg.moe.expert_hidden < cands["kda_gva1x_isoactive"].cfg.moe.expert_hidden
                < base.moe.expert_hidden)
    else:  # proxy_1b3 runs 1x: the stand-alone expert widths are its solutions, and the 1x arm is the kda arm
        assert cands["kda_width_half_isoactive"].cfg.moe.expert_hidden == 528
        assert cands["kda_gva2x_isoactive"].cfg.moe.expert_hidden == 368
        assert cands["kda_gva1x"].cfg.fingerprint() == cands["kda"].cfg.fingerprint()


def test_width_arms_drop_the_bases_grouped_value_heads():
    base = load_config(ROOT / "configs" / "recommended_value_heads32.yaml")
    assert base.gdn.value_heads == 32
    cands = {c.name: c for c in build_candidates(base, [VARIANTS / f"{n}.yaml" for n in ("kda_width_half", "kda_gva1x")])}
    half = cands["kda_width_half"].cfg.gdn
    assert half.heads == 4 and half.num_value_heads == 4 and half.inner_width == 512
    one = cands["kda_gva1x"]  # 8 value heads cannot group over 16 key heads: rounded up, and reported
    assert one.cfg.gdn.num_value_heads == 16 and "gdn.value_heads 8 -> 16" in one.fits[0]


def test_isoactive_fit_flags_arms_the_base_cannot_balance():
    c = {c.name: c for c in build_candidates(tiny(), [VARIANTS / "kda_gva2x_isoactive.yaml"])}["kda_gva2x_isoactive"]
    assert c.cfg.moe.expert_hidden >= 1 and any(f.startswith("NOT iso-active") for f in c.fits)


def test_tournament_skips_duplicates_and_reports_fits():
    small = tiny(multimodal={"enabled": False})
    wide = small.replace(gdn={"value_heads": 4, "inner_width": 64})
    cands = [Candidate("kda", small, {"model": {}}), Candidate("kda_width_half", small, {"gdn": {"heads": 2}}),
             Candidate("kda_gva1x_isoactive", wide, {"gdn": {"value_heads": 4}},
                       fits=["moe.expert_hidden 32 -> 24 to match kda"])]
    rep = run_tournament(cands, steps=1, batch=1, eval_batches=1, timing_repeats=1, budget="flops",
                         reference="kda_width_half")  # a skipped reference is replaced by its twin
    assert "identical to kda" in rep.skipped["kda_width_half"]  # e.g. the half arm on proxy_faithful
    assert {r.name for r in rep.results} == {"kda", "kda_gva1x_isoactive"}
    assert rep.fits == {"kda_gva1x_isoactive": ["moe.expert_hidden 32 -> 24 to match kda"]}
    assert "Re-fitted to this base" in rep.to_markdown() and rep.to_dict()["fits"] == rep.fits


def test_tournament_directives_are_validated_and_ignored_by_the_loader(tmp_path):
    for p in sorted(VARIANTS.glob("*.yaml")):
        variant_directives(p)  # every shipped directive is valid
    assert variant_directives(VARIANTS / "kda_gva2x_isoactive.yaml") == {"match_active": "kda"}
    assert load_config(VARIANTS / "kda_gva2x_isoactive.yaml").moe.expert_hidden == 368  # stand-alone: proxy_1b3 value
    bad = tmp_path / "bad.yaml"
    bad.write_text("tournament: {match_activ: kda}\n")
    with pytest.raises(ValueError, match="tournament directives"):
        variant_directives(bad)
    missing = tmp_path / "missing.yaml"
    missing.write_text("tournament: {match_active: nope}\n")
    with pytest.raises(ValueError, match="does not exist"):
        build_candidates(tiny(), [missing])


def test_pending_arm_cannot_knock_an_adoptable_arm_off_the_front():
    rows = [_result("baseline_rope", 2.00), _result("nope_globals", 1.95, [POST_SFT_TERMINATION])]
    _pareto(rows, loss_tol=0.01, tpot_rel_tol=0.15)
    assert {r.name: r.pareto for r in rows} == {"baseline_rope": True, "nope_globals": True}
    assert TournamentReport("x", "positions", rows).winners == ["baseline_rope"]
    # a pending arm can still be dominated, by an adoptable arm or by another pending arm
    rows = [_result("rope", 1.90), _result("nope", 2.00, [POST_SFT_TERMINATION]), _result("nope2", 2.10, [POST_SFT_TERMINATION])]
    _pareto(rows, loss_tol=0.01, tpot_rel_tol=0.15)
    assert [r.name for r in rows if r.pareto] == ["rope"]


def test_nope_arm_keeps_the_mtp_layers_rope():
    for base in (tiny(), load_config(ROOT / "configs" / "proxy_1b3.yaml")):
        cfg = build_candidates(base, [VARIANTS / "nope_globals.yaml"])[0].cfg
        assert cfg.attention.rotary_dims == 0 and cfg.mtp.attention_rotary_dims(cfg.attention) == base.attention.rotary_dims
    cfg = build_candidates(tiny(), [VARIANTS / "nope_globals.yaml"])[0].cfg
    with torch.device("meta"):
        m = M63Omni(cfg)
    assert m.mtp.depths[0].attn.rope.rotary_dims == 8
    assert all(b.mixer.rope.rotary_dims == 0 for b in m.blocks if b.kind == "gated_gqa")
    assert build_manifest(cfg).total == build_manifest(tiny()).total  # RoPE has no parameters
    assert load_config(VARIANTS / "nope_globals.yaml").mtp.rotary_dims == -1  # stand-alone: follows attention


def test_mtp_rotary_dims_default_off_and_validated():
    assert tiny().mtp.rotary_dims == -1
    with torch.device("meta"):
        assert M63Omni(tiny()).mtp.depths[0].attn.rope.rotary_dims == tiny().attention.rotary_dims
    for bad in (-2, 3, 18):
        with pytest.raises(ConfigError, match="mtp.rotary_dims"):
            tiny(mtp={"rotary_dims": bad})
    qsa = {"rotary_dims": 4, "sparse": {"kind": "qsa", "indexer_head_dim": 4}}  # the backbone's indexer fits
    tiny(attention=qsa)
    with pytest.raises(ConfigError, match="mtp.rotary_dims must be <= the QSA indexer head dim"):
        tiny(attention=qsa, mtp={"rotary_dims": 8})  # the MTP layer's indexer would follow its 8 RoPE dims
