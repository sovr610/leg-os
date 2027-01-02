"""Recurrent width: ``gdn.value_heads`` (grouped value heads) in the GDN and KDA mixers (docs/RESEARCH_2026-12.md §4.1)."""

from pathlib import Path

import pytest
import torch

from m63_omni.config import ConfigError, GDNConfig, load_config, reference, tiny
from m63_omni.train.tournament import ISOACTIVE_TOLERANCE
from m63_omni.model.gdn import GatedDeltaNet
from m63_omni.model.kda import KimiDeltaAttention
from m63_omni.model.m63 import M63Omni
from m63_omni.model.manifest import analytic_backbone, build_manifest
from m63_omni.runtime import capacity as cap

ROOT = Path(__file__).resolve().parents[2]
MiB = 1024**2


def _wide(pattern=("kda", "gdn", "kda", "gated_gqa"), value_heads=4, value_dim=16):
    return tiny(multimodal={"enabled": False}, model={"hybrid_pattern": list(pattern)},
                gdn={"value_heads": value_heads, "value_dim": value_dim, "inner_width": value_heads * value_dim})


def test_default_is_unchanged_and_value_heads_equal_heads_is_identical():
    assert reference().gdn.value_heads == 0 and reference().gdn.num_value_heads == 16
    same = tiny(gdn={"value_heads": 2})  # tiny has 2 key heads: an explicit no-op
    for cls in (GatedDeltaNet, KimiDeltaAttention):
        torch.manual_seed(0)
        a = cls(64, tiny().gdn)
        torch.manual_seed(0)
        b = cls(64, same.gdn)
        x = torch.randn(2, 9, 64)
        torch.testing.assert_close(a(x)[0], b(x)[0], atol=0, rtol=0)
        assert [p.shape for p in a.parameters()] == [p.shape for p in b.parameters()]


@pytest.mark.parametrize("cls", [GatedDeltaNet, KimiDeltaAttention])
def test_layer_shapes_state_and_modes(cls):
    cfg = GDNConfig(heads=2, key_dim=4, value_dim=6, inner_width=4 * 6, value_heads=4, conv_kernel=3, train_chunk=3)
    torch.manual_seed(0)
    layer = cls(16, cfg).double()
    x = torch.randn(2, 11, 16, dtype=torch.float64)
    y, st = layer(x, mode="chunked")
    assert y.shape == (2, 11, 16)
    assert st.recurrent.shape == (2, 4, 4, 6)
    assert layer.init_state(2, x.device, x.dtype).recurrent.shape == (2, 4, 4, 6)
    assert st.conv.shape == (2, 2 * 2 * 4 + 4 * 6, 2)
    assert layer.q_proj.out_features == 8 and layer.v_proj.out_features == 24 and layer.b_proj.out_features == 4
    y_rec, st_rec = layer(x, mode="recurrent")
    torch.testing.assert_close(y, y_rec)
    torch.testing.assert_close(st.recurrent, st_rec.recurrent)
    # prefill + token-by-token decode equals the full pass
    y1, s1 = layer(x[:, :5])
    parts = [y1]
    for t in range(5, 11):
        yt, s1 = layer(x[:, t : t + 1], s1)
        parts.append(yt)
    torch.testing.assert_close(torch.cat(parts, 1), y)


@pytest.mark.parametrize("cls", [GatedDeltaNet, KimiDeltaAttention])
def test_gradients_reach_every_parameter(cls):
    cfg = GDNConfig(heads=2, key_dim=4, value_dim=4, inner_width=16, value_heads=4, conv_kernel=2, train_chunk=4)
    torch.manual_seed(0)
    layer = cls(12, cfg)
    y, st = layer(torch.randn(2, 10, 12))
    (y.pow(2).sum() + st.recurrent.sum()).backward()
    for name, p in layer.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


def test_backbone_prefill_decode_isolation_and_causality(rand_ids):
    cfg = _wide()
    torch.manual_seed(0)
    model = M63Omni(cfg).eval()
    ids = rand_ids(cfg, 2, 27)
    with torch.no_grad():
        full = model(ids).logits
        out = model(ids[:, :11], use_cache=True)
        cache, pieces = out.cache, [out.logits]
        for t in range(11, 27):
            o = model.step(ids[:, t : t + 1], cache)
            cache = o.cache
            pieces.append(o.logits)
        torch.testing.assert_close(torch.cat(pieces, 1), full, atol=1e-5, rtol=1e-5)
        alt = ids.clone()
        alt[:, 15:] = rand_ids(cfg, 2, 12, seed=3)
        torch.testing.assert_close(model(alt).logits[:, :15], full[:, :15], atol=1e-6, rtol=0)
        seg = torch.tensor([[0] * 10 + [1] * 17])
        pos = torch.tensor([list(range(10)) + list(range(17))])
        packed = model(ids[:1], segment_ids=seg, position_ids=pos).logits
        alone = model(ids[:1, 10:]).logits
    torch.testing.assert_close(packed[:, 10:], alone, atol=1e-5, rtol=1e-5)
    # 6 recurrent layers x 4 value heads x 16 x 16 FP32 (+ conv state)
    assert sum(s.recurrent.numel() for s in cache.layers if hasattr(s, "recurrent")) == 6 * 2 * 4 * 16 * 16


def test_manifest_matches_closed_form_and_real_model():
    cfg = _wide()
    torch.manual_seed(0)
    assert build_manifest(cfg).total == sum(p.numel() for p in M63Omni(cfg).parameters())
    for pattern in (["gdn"] * 3 + ["gated_gqa"], ["kda"] * 3 + ["gated_gqa"]):
        full = reference().replace(model={"hybrid_pattern": pattern}, gdn={"value_heads": 32, "inner_width": 4096})
        m, a = build_manifest(full), analytic_backbone(full)
        assert m.resident["gdn_mixers"] == a["gdn_mixers"] and m.resident["kda_mixers"] == a["kda_mixers"]


def test_full_scale_width_costs_match_the_research():
    """§4.1: value_heads 32 costs about +0.6B active (KDA, low-rank gates) and 18 -> 36 MiB of BF16 state."""
    rec = load_config(ROOT / "configs" / "recommended.yaml")
    wide = load_config(ROOT / "configs" / "recommended_value_heads32.yaml")
    iso = load_config(ROOT / "configs" / "recommended_value_heads32_isoactive.yaml")
    m_rec, m_wide, m_iso = build_manifest(rec), build_manifest(wide), build_manifest(iso)
    extra = m_wide.active_excl_head - m_rec.active_excl_head
    assert 0.55e9 < extra < 0.7e9
    assert abs(m_iso.active_excl_head - m_rec.active_excl_head) < 2e6  # iso-active within 2M
    assert iso.moe.expert_hidden == 488  # decision 24's 640-wide experts (the blueprint's 1536 -> ~1190, §4.1)
    assert cap.gdn_state_bytes(rec) == 18 * MiB and cap.gdn_state_bytes(wide) == 36 * MiB
    assert cap.gdn_state_bytes(wide, 4) == 72 * MiB  # FP32 serving state
    f_rec, f_wide = cap.serving_footprint(rec, 131072), cap.serving_footprint(wide, 131072)
    assert f_wide.kv == f_rec.kv and f_wide.gdn > f_rec.gdn and f_wide.checkpoints > f_rec.checkpoints
    tc_rec = cap.training_compute(rec, manifest=m_rec)
    tc_wide = cap.training_compute(wide, manifest=m_wide)
    assert tc_wide.recurrent == pytest.approx(2 * tc_rec.recurrent) and tc_wide.backbone > tc_rec.backbone


def test_width_arms_on_the_proxy_are_iso_active():
    base = load_config(ROOT / "configs" / "tournament" / "kda.yaml")
    ref = build_manifest(base).active_excl_head
    for name, sign in (("kda_gva2x", 1), ("kda_width_half", -1)):
        un = build_manifest(load_config(ROOT / "configs" / "tournament" / f"{name}.yaml")).active_excl_head
        iso = build_manifest(load_config(ROOT / "configs" / "tournament" / f"{name}_isoactive.yaml")).active_excl_head
        assert sign * (un - ref) > 0.1 * ref  # the un-trimmed arm moves active parameters by > 10%
        assert abs(iso - ref) < ISOACTIVE_TOLERANCE * ref, name  # widths at multiples of 8: a step is 1.2% at top-6 + 1
    widths = {n: load_config(ROOT / "configs" / "tournament" / f"{n}.yaml").gdn for n in ("kda_width_half", "kda", "kda_gva2x")}
    assert [w.inner_width / 1024 for w in widths.values()] == [0.5, 1.0, 2.0]
    assert widths["kda_gva2x"].heads == 8 and widths["kda_gva2x"].num_value_heads == 16


@pytest.mark.parametrize(
    "override, message",
    [
        ({"value_heads": 24, "inner_width": 3072}, "multiple of gdn.heads"),
        ({"value_heads": -16}, "value_heads"),
        ({"value_heads": 32}, "value_heads \\* gdn.value_dim"),  # inner_width left at 2048
    ],
)
def test_invalid_value_heads_are_rejected(override, message):
    with pytest.raises(ConfigError, match=message):
        reference().replace(gdn=override)


def test_value_dim_may_differ_from_key_dim():
    cfg = reference().replace(gdn={"value_dim": 256, "inner_width": 4096})
    assert cap.gdn_state_bytes(cfg) == 2 * cap.gdn_state_bytes(reference())
    assert build_manifest(cfg).resident["gdn_mixers"] == analytic_backbone(cfg)["gdn_mixers"]
