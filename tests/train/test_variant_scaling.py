"""Base-relative tournament variants (``scale:``) and the calibration notes for variants written for another base."""

from pathlib import Path

import pytest

from m63_omni.config import ConfigError, apply_scale, load_config, merge_overrides, reference, tiny
from m63_omni.model.manifest import build_manifest
from m63_omni.runtime import capacity as cap
from m63_omni.train.tournament import Candidate, build_candidates, candidate_calibration, run_tournament

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ROOT / "configs" / "tournament"


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_scale_multiplies_the_parent_values_before_the_explicit_keys(tmp_path):
    (tmp_path / "base.yaml").write_text((ROOT / "configs" / "tiny.yaml").read_text())
    p = _write(tmp_path, "v.yaml", "extends: base.yaml\nscale: {moe: {routed_experts: 2, expert_hidden: 0.5, "
                                   "routed_scaling_factor: 2}, attention: {kv_heads: 0.5}}\nmoe: {top_k: 3}\n")
    c = load_config(p)
    assert (c.moe.routed_experts, c.moe.expert_hidden, c.moe.top_k, c.attention.kv_heads) == (16, 16, 3, 1)
    assert isinstance(c.moe.expert_hidden, int) and c.moe.routed_scaling_factor == 2 * tiny().moe.routed_scaling_factor
    no_parent = load_config(_write(tmp_path, "r.yaml", "scale: {moe: {routed_experts: 2, experts_per_node: 2}}\n"))
    assert no_parent.moe.routed_experts == 2 * reference().moe.routed_experts  # relative to the reference defaults
    assert no_parent.model == reference().model


@pytest.mark.parametrize("scale,match", [
    ({"moe": {"expert_hidden": 0.3}}, "is not an integer"),  # 32 x 0.3: never rounded
    ({"moe": {"top_kk": 2}}, "unknown key"),
    ({"moe": {"activation": 2}}, "only numeric keys"),
    ({"moe": {"token_dropping": 2}}, "only numeric keys"),  # bools are not numbers here
    ({"moe": {"top_k": 0}}, "positive number"),
    ({"moe": {"top_k": -2}}, "positive number"),
    ({"moe": {"top_k": True}}, "positive number"),
    ({"moe": {"top_k": "2"}}, "positive number"),
    ({"mooe": {"top_k": 2}}, "not a config section"),
    ({"moe": 2}, "not a config section"),
    ([2], "expected a mapping"),
])
def test_scale_validation(scale, match):
    with pytest.raises(ConfigError, match=match):
        apply_scale(tiny().to_dict(), scale)


def test_scale_and_explicit_value_for_the_same_key_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="moe.top_k both scaled and set explicitly"):
        merge_overrides(tiny().to_dict(), {"scale": {"moe": {"top_k": 2}}, "moe": {"top_k": 4}})
    (tmp_path / "base.yaml").write_text((ROOT / "configs" / "tiny.yaml").read_text())
    with pytest.raises(ConfigError, match="v.yaml: scale"):
        load_config(_write(tmp_path, "v.yaml", "extends: base.yaml\nscale: {moe: {top_k: 2}}\nmoe: {top_k: 4}\n"))
    with pytest.raises(ConfigError, match="node-limited"):  # the scaled config is validated like any other
        load_config(_write(tmp_path, "w.yaml", "extends: base.yaml\nmoe: {max_nodes_per_token: 1}\n"
                                               "scale: {moe: {top_k: 2}}\n"))


def test_build_candidates_applies_scale_to_the_run_base():
    for base in (tiny(), load_config(ROOT / "configs" / "proxy_1b3.yaml")):
        (c,) = build_candidates(base, [VARIANTS / "moe_total_2x.yaml"])
        assert c.cfg.moe.routed_experts == 2 * base.moe.routed_experts and c.overrides["scale"]
        assert c.extends == str((ROOT / "configs" / "proxy_faithful.yaml").resolve()) and c.base is base


def test_loop_smelt_and_its_control_differ_only_in_the_loop():
    for base_name in ("tiny", "proxy_1b3", "proxy_faithful"):
        base = load_config(ROOT / "configs" / f"{base_name}.yaml")
        smelt, ctrl = build_candidates(base, [VARIANTS / "loop_smelt.yaml", VARIANTS / "loop_smelt_control.yaml"])
        a, b = smelt.cfg.to_dict(), ctrl.cfg.to_dict()
        assert smelt.cfg.loop_always and not ctrl.cfg.loop.enabled
        assert {k: v for k, v in a.items() if k != "loop"} == {k: v for k, v in b.items() if k != "loop"}, base_name
        assert smelt.cfg.memory.enabled and ctrl.cfg.memory.enabled  # memory stays on, its anchor outside the loop
        assert all(not smelt.cfg.loop.first_layer <= x <= smelt.cfg.loop.last_layer for x in smelt.cfg.memory.anchors)
        assert smelt.cfg.moe.routed_experts == 2 * base.moe.routed_experts
        assert smelt.cfg.moe.expert_hidden * 2 == base.moe.expert_hidden
        assert smelt.cfg.attention.kv_heads * 2 == base.attention.kv_heads
    smelt, ctrl, proxy = (load_config(p) for p in (VARIANTS / "loop_smelt.yaml", VARIANTS / "loop_smelt_control.yaml",
                                                   ROOT / "configs" / "proxy_1b3.yaml"))
    tc = {k: cap.training_compute(c) for k, c in (("smelt", smelt), ("ctrl", ctrl), ("proxy", proxy))}
    assert build_manifest(smelt).total == build_manifest(ctrl).total  # the loop adds no parameters
    assert cap.kv_bytes_per_token(smelt) == 1.5 * cap.kv_bytes_per_token(ctrl) == 0.75 * cap.kv_bytes_per_token(proxy)
    assert tc["smelt"].total / tc["ctrl"].total == pytest.approx(1.214, abs=0.01)  # the YAML comment's +21%
    assert tc["smelt"].total / tc["proxy"].total == pytest.approx(1.065, abs=0.01)  # and +6.5% vs proxy_1b3


def test_gated_residual_arms_state_their_proxy_cost():
    proxy = load_config(ROOT / "configs" / "proxy_1b3.yaml")
    base_active = build_manifest(proxy).per_token_active(proxy, include_head=False)
    for name, rank, lo, hi in (("residual_gated_r128", 128, 0.15, 0.18), ("residual_gated_r64", 64, 0.07, 0.10)):
        cfg = load_config(VARIANTS / f"{name}.yaml")
        assert cfg.model.residual_rank == rank
        extra = build_manifest(cfg).per_token_active(cfg, include_head=False) / base_active
        assert lo < extra - 1 < hi, name  # r128 = d/8 on the proxy (Qwen's ratio); r64 = d/16, like 256 at d = 4096


def test_latent_arms_follow_track_b():
    a4, a2 = load_config(VARIANTS / "moe_latent_a4.yaml"), load_config(VARIANTS / "moe_latent_a2.yaml")
    assert (a4.moe_latent_dim(), a4.moe.routed_experts, a4.moe.expert_hidden, a4.moe.top_k) == (256, 640, 160, 24)
    assert a4.moe.latent_norm == "rmsnorm" and a4.moe.routed_scaling_factor == 1.5  # the base's; inert under the norm
    assert (a2.moe_latent_dim(), a2.moe.routed_experts, a2.moe.expert_hidden, a2.moe.top_k) == (512, 320, 160, 12)
    assert a2.moe.latent_norm == "none" and a2.moe.routed_scaling_factor == 2.5  # Track B §4.2: a2 has no norm


def test_calibration_notes_flag_absolute_values_written_for_another_base():
    t = tiny()
    by = {c.name: c for c in build_candidates(t, [VARIANTS / f"{n}.yaml" for n in
                                                   ("residual_gated_r128", "moe_total_1p5x", "moe_total_2x",
                                                    "loop_smelt", "top4", "untied_embeddings")])}
    cache: dict = {}
    (note,) = candidate_calibration(by["residual_gated_r128"], cache)
    assert "written for proxy_1b3.yaml" in note and "active parameters per token +453.6% here vs +16.2% there" in note
    for name in ("moe_total_1p5x", "moe_total_2x", "loop_smelt", "untied_embeddings"):
        assert candidate_calibration(by[name], cache) == [], name  # ratios carry over, or the effect agrees
    # top4 is absolute: fewer experts than proxy_1b3's top-6 there, more than tiny's top-2 here
    (top4,) = candidate_calibration(by["top4"], cache)
    assert "active parameters per token +37.5% here vs -18.8% there" in top4
    proxy = load_config(ROOT / "configs" / "proxy_1b3.yaml")
    (own,) = build_candidates(proxy, [VARIANTS / "residual_gated_r128.yaml"])
    assert candidate_calibration(own) == []  # on its own base there is nothing to note
    faithful = load_config(ROOT / "configs" / "proxy_faithful.yaml")
    (smelt,) = build_candidates(faithful, [VARIANTS / "loop_smelt.yaml"])
    assert "active parameters per token" in candidate_calibration(smelt)[0]  # its compute match was set on proxy_1b3
    assert candidate_calibration(Candidate("x", t, {})) == []  # built by hand: no base recorded, nothing to compare


def test_calibration_notes_reach_the_report():
    cands = build_candidates(tiny(), [VARIANTS / "ratio_3to1.yaml", VARIANTS / "residual_gated_r128.yaml"])
    rep = run_tournament(cands, steps=1, batch=2, seq_len=16, eval_batches=1, timing_repeats=1)
    assert "ratio_3to1" not in rep.notes and "written for proxy_1b3.yaml" in rep.notes["residual_gated_r128"][0]
    assert "Not exercised as intended" in rep.to_markdown()
