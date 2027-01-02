"""NVFP4 PTQ simulation for routed experts (docs/RESEARCH_2026-12.md §11, Track G G5) and its capacity accounting."""

import copy
import math

import pytest
import torch

from m63_omni.config import reference, tiny
from m63_omni.kernels.nvfp4 import (
    BITS_PER_ELEMENT,
    E2M1_VALUES,
    E4M3_MAX,
    e2m1_codes,
    e2m1_decode,
    fake_quant_nvfp4,
    logits_drift,
    quant_error,
    quantize_experts_,
    quantize_nvfp4,
    round_e2m1,
    round_e4m3,
    summarize_errors,
)
from m63_omni.model.card import model_card, model_card_markdown
from m63_omni.model.m63 import M63Omni
from m63_omni.model.manifest import build_manifest
from m63_omni.runtime import capacity as cap


# ------------------------------------------------------------------- formats
def test_e2m1_grid_round_trips_and_ties_go_to_even():
    grid = torch.tensor(E2M1_VALUES)
    assert torch.equal(round_e2m1(grid), grid) and torch.equal(round_e2m1(-grid[1:]), -grid[1:])
    ties = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    assert round_e2m1(ties).tolist() == [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0]
    assert round_e2m1(torch.tensor([0.26, 0.74, 5.01, 7.0, -100.0])).tolist() == [0.5, 0.5, 6.0, 6.0, -6.0]
    codes = e2m1_codes(torch.tensor([-0.1, 0.1, -6.0, 6.0]))
    assert codes.dtype == torch.uint8 and codes.tolist() == [0, 0, 15, 7]  # no negative zero code
    dec = e2m1_decode(torch.arange(16, dtype=torch.uint8))
    assert torch.equal(dec[:8], grid) and torch.equal(dec[9:], -grid[1:])


def test_e4m3_scales():
    x = torch.tensor([448.0, 500.0, 17.3, 0.3, 1e-4])
    assert round_e4m3(x).tolist() == [448.0, 448.0, 18.0, 0.3125, 0.0]


def test_block_scaled_quantisation_structure():
    torch.manual_seed(0)
    w = torch.randn(3, 40, 24) * torch.logspace(-2, 1, 24)  # channels of very different scale; K = 40 (not /16)
    q = quantize_nvfp4(w, block_dim=1)
    assert q.codes.shape == (3, 24, 3, 16) and q.codes.dtype == torch.uint8 and int(q.codes.max()) < 16
    assert torch.equal(round_e4m3(q.block_scales), q.block_scales)  # every block scale is an E4M3 value
    assert float(q.block_scales.max()) <= E4M3_MAX
    deq = q.dequantize()
    assert deq.shape == w.shape
    # each element is a grid value times its block's scale, and within half the widest grid gap of the input
    blocks = w.movedim(1, -1)
    scale = (q.block_scales * q.global_scale).repeat_interleave(16, dim=-1)[..., :40]
    assert ((deq.movedim(1, -1) - blocks).abs() <= scale * 1.0 + 1e-6).all()
    err = quant_error(w, deq)
    assert err.rel_fro < 0.15 and err.cosine > 0.99 and err.sqnr_db > 15


def test_mse_scale_search_never_loses_to_max_scaling():
    torch.manual_seed(1)
    w = torch.randn(8, 64, 32)
    e_max = quant_error(w, fake_quant_nvfp4(w, block_dim=1, scale_search="max"))
    e_mse = quant_error(w, fake_quant_nvfp4(w, block_dim=1, scale_search="mse"))
    assert e_mse.mse <= e_max.mse
    with pytest.raises(ValueError):
        quantize_nvfp4(w, scale_search="minmax")


def test_zeros_and_storage_size():
    z = torch.zeros(2, 32)
    assert torch.equal(fake_quant_nvfp4(z), z)
    q = quantize_nvfp4(torch.randn(64, 128), block_dim=-1)
    assert q.nbytes() == 64 * 128 // 2 + 64 * 128 // 16 + 4
    assert BITS_PER_ELEMENT == 4.5 and cap.DTYPE_BYTES["nvfp4"] == BITS_PER_ELEMENT / 8


# --------------------------------------------------------------------- model
def test_quantize_experts_changes_only_routed_experts():
    torch.manual_seed(0)
    model = M63Omni(tiny(multimodal={"enabled": False})).eval()
    ref = copy.deepcopy(model)
    report = quantize_experts_(model)
    assert len(report) == 3 * model.cfg.model.layers
    changed = {n for (n, a), (_, b) in zip(model.named_parameters(), ref.named_parameters()) if not torch.equal(a, b)}
    assert changed and all(n.split(".")[-1] in ("w_gate", "w_up", "w_down") and n.startswith("blocks.") for n in changed)
    summary = summarize_errors(report)
    assert summary["tensors"] == len(report) and summary["min_cosine"] > 0.98 and summary["worst_rel_fro"] < 0.2
    ids = torch.randint(0, 400, (1, 12), generator=torch.Generator().manual_seed(0))
    drift = logits_drift(ref, model, ids)
    assert math.isfinite(drift["kl_mean"]) and drift["kl_mean"] >= 0 and 0 <= drift["top1_agreement"] <= 1
    same = logits_drift(ref, ref, ids)
    assert same["kl_mean"] == pytest.approx(0.0, abs=1e-6) and same["top1_agreement"] == 1.0


def test_shared_experts_are_opt_in():
    torch.manual_seed(0)
    model = M63Omni(tiny(multimodal={"enabled": False})).eval()
    before = model.blocks[0].moe.shared[0].gate.weight.clone()
    quantize_experts_(model)
    assert torch.equal(model.blocks[0].moe.shared[0].gate.weight, before)
    report = quantize_experts_(model, include_shared=True)
    assert any(".shared." in k for k in report) and not torch.equal(model.blocks[0].moe.shared[0].gate.weight, before)


# ------------------------------------------------------------------ capacity
def test_capacity_accounts_for_nvfp4_experts():
    cfg = reference()
    m = build_manifest(cfg)
    q = cap.quantized_weight_bytes(cfg, m)
    routed = m.resident["routed_experts"]
    E = cfg.moe.routed_experts  # 160 (decision 24)
    assert q["routed_experts"] == pytest.approx(routed * 0.5625 + 4 * 3 * 48 * E)
    assert q["routers"] == 48 * E * 4096 * 4  # router kept in FP32
    assert q["total"] == pytest.approx(q["routed_experts"] + q["routers"] + q["other"])
    assert q["saving"] == pytest.approx(m.total * 2 - q["total"]) and 35e9 < q["total"] < 45e9  # vs ~129 GB BF16
    bf16 = cap.sessions_per_deployment(cfg, m.total, 1, 80e9, 32768)
    fp4 = cap.sessions_per_deployment(cfg, m.total, 1, 80e9, 32768, weights=q["total"])
    assert fp4 > bf16 == 0  # BF16 weights alone exceed one 80 GB GPU; NVFP4 experts leave room for sessions
    card = model_card(cfg, m)
    assert card["weights_bytes_nvfp4_routed_experts"] == q["total"]
    assert "NVFP4 routed experts" in model_card_markdown(cfg)
