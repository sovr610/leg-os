"""Tournament arms for the residual / MoE-geometry / n-gram / loop / trust research items (docs/RESEARCH_2026-12.md)."""

import math
from pathlib import Path

import pytest

from m63_omni.config import load_config, tiny
from m63_omni.train.tournament import build_candidates, run_tournament

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ROOT / "configs" / "tournament"
ARMS = ("residual_block_attnres", "residual_gated_r128", "residual_mhc4", "gatednorm", "moe_router_v3", "moe_blueprint_top2", "moe_latent_a4",
        "moe_latent_a2", "moe_total_1p5x", "moe_total_2x", "first_block_dense", "ngram_l2", "ngram_l2_multibranch",
        "loop_smelt", "trust_aside_rotate", "trust_additive", "loop_smelt_control", "residual_gated_r64")


def test_every_arm_loads_on_its_own_base_and_maps_onto_tiny():
    by = {c.name: c.cfg for c in build_candidates(tiny(), [VARIANTS / f"{n}.yaml" for n in ARMS])}
    assert set(by) == set(ARMS)
    assert all(c.model.hidden_size == 64 for c in by.values())
    assert by["residual_block_attnres"].model.residual == "block_attnres" and by["residual_block_attnres"].model.residual_blocks == 8
    assert (by["residual_gated_r128"].model.residual, by["residual_gated_r128"].model.residual_rank) == ("gated", 128)
    assert by["residual_mhc4"].model.residual == "mhc" and by["ngram_l2_multibranch"].model.residual == "mhc"
    assert by["gatednorm"].model.norm == "rmsnorm_gated"
    assert by["ngram_l2"].ngram.enabled and by["ngram_l2"].ngram.layer == 2 and by["ngram_l2"].ngram.orders == (2, 3)
    assert by["loop_smelt"].loop_always and by["trust_aside_rotate"].model.trust_conditioning == "aside_rotate"
    assert by["trust_additive"].model.trust_conditioning == "additive" and by["first_block_dense"].moe.first_dense_layers == 1
    assert not by["loop_smelt_control"].loop.enabled and by["residual_gated_r64"].model.residual_rank == 64
    for n in ARMS:  # each also validates on the base its comment names (extends)
        load_config(VARIANTS / f"{n}.yaml")


@pytest.mark.slow
def test_research_arms_train_and_are_ranked_on_the_tiny_base():
    names = ("memory_off", "residual_mhc4", "residual_block_attnres", "moe_latent_a2", "first_block_dense", "ngram_l2",
             "trust_aside_rotate")
    rep = run_tournament(build_candidates(tiny(), [VARIANTS / f"{n}.yaml" for n in names]), steps=2, batch=2, seq_len=16,
                         eval_batches=1, timing_repeats=1)
    assert {r.name for r in rep.results} == set(names) and not rep.skipped
    assert all(math.isfinite(r.eval_loss) for r in rep.results)
