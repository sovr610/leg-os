"""MoE geometry (docs/RESEARCH_2026-12.md §5): LatentMoE in every kernel, a dense first layer, geometry variants."""

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from m63_omni.config import ConfigError, load_config, reference, tiny
from m63_omni.kernels.moe import IMPLEMENTATIONS, latent_moe, swiglu_act
from m63_omni.model.card import model_card_markdown
from m63_omni.model.m63 import M63Omni
from m63_omni.model.manifest import analytic_backbone, build_manifest
from m63_omni.model.moe import MoELayer
from m63_omni.train.trainer import Trainer, synthetic_batch

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ROOT / "configs" / "tournament"


def _latent_case(seed=0, N=37, d=12, latent=8, h=4, E=7, k=3):  # widths in multiples of 16 bytes for grouped_mm
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(N, d, generator=g)
    idx = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(N)])
    idx[:9] = torch.tensor([0, 1, 2])[:k]  # overload a few experts
    w = torch.rand(N, k, generator=g)
    ws = [torch.randn(E, latent, h, generator=g) * 0.3, torch.randn(E, latent, h, generator=g) * 0.3,
          torch.randn(E, h, latent, generator=g) * 0.3]
    lin = {"latent_in": torch.randn(latent, d, generator=g) * 0.3, "latent_out": torch.randn(d, latent, generator=g) * 0.3}
    return x, idx, w, ws, lin, torch.rand(latent, generator=g) + 0.5


def _explicit(x, idx, w, ws, lin, norm, clamp):
    """Per-token loop: project down, sum the weighted experts in the latent, normalise, project up."""
    out = []
    for n in range(x.shape[0]):
        z = lin["latent_in"] @ x[n]
        agg = sum(w[n, j] * (swiglu_act(z @ ws[0][e], z @ ws[1][e], clamp) @ ws[2][e]) for j, e in enumerate(idx[n].tolist()))
        if norm is not None:
            agg = agg * torch.rsqrt(agg.pow(2).mean() + 1e-6) * norm
        out.append(lin["latent_out"] @ agg)
    return torch.stack(out)


@pytest.mark.parametrize("impl", sorted(IMPLEMENTATIONS))
@pytest.mark.parametrize("with_norm,clamp", [(False, 0.0), (True, 0.0), (True, 0.4)])
def test_latent_moe_in_every_kernel_matches_the_explicit_computation(impl, with_norm, clamp):
    x, idx, w, ws, lin, norm = _latent_case()
    norm = norm if with_norm else None
    kw = {"clamp": clamp} if clamp else {}
    want = _explicit(x, idx, w, ws, lin, norm, clamp)
    got = latent_moe(IMPLEMENTATIONS[impl], x, idx, w, *ws, norm_weight=norm, **lin, **kw)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


def test_latent_moe_layer_shapes_and_shared_experts_stay_full_width():
    cfg = tiny(moe={"latent_ratio": 4, "latent_norm": "rmsnorm"})
    torch.manual_seed(0)
    layer = MoELayer(64, cfg.moe)
    layer.reset_parameters(0.02, 0.01)
    assert layer.latent_dim == 16 and layer.w_gate.shape == (8, 16, 32) and layer.w_down.shape == (8, 32, 16)
    assert layer.router.weight.shape == (8, 64) and layer.shared[0].gate.weight.shape == (32, 64)
    x = torch.randn(2, 5, 64)
    out, stats = layer(x)
    flat = x.reshape(-1, 64)
    idx, wts, _, _ = layer.router(flat)
    lat = latent_moe(IMPLEMENTATIONS["reference"], flat, idx, wts, layer.w_gate, layer.w_up, layer.w_down,
                     latent_in=layer.latent_down.weight, latent_out=layer.latent_up.weight, norm_weight=layer.latent_norm)
    torch.testing.assert_close(out.reshape(-1, 64), lat + layer.shared[0](flat), atol=1e-6, rtol=1e-6)
    assert int(stats.counts.sum()) == 10 * cfg.moe.top_k


def test_latent_model_kernels_agree_decode_matches_and_gradients_flow(rand_ids):
    cfg = tiny(multimodal={"enabled": False}, moe={"latent_ratio": 4, "latent_norm": "rmsnorm"})
    torch.manual_seed(0)
    model = M63Omni(cfg).eval()
    ids = rand_ids(cfg, 2, 19)
    with torch.no_grad():
        outs = {}
        for impl in IMPLEMENTATIONS:
            model.set_kernel_mode(moe_impl=impl)
            outs[impl] = model(ids).logits
        for impl, o in outs.items():
            torch.testing.assert_close(o, outs["reference"], atol=1e-5, rtol=1e-5, msg=impl)
        model.set_kernel_mode(moe_impl="grouped")
        out = model(ids[:, :11], use_cache=True)
        cache, pieces = out.cache, [out.logits]
        for t in range(11, 19):
            o = model.step(ids[:, t : t + 1], cache)
            cache = o.cache
            pieces.append(o.logits)
        torch.testing.assert_close(torch.cat(pieces, 1), outs["grouped"], atol=1e-5, rtol=1e-5)
    model.train()
    labels = torch.cat([ids[:, 1:], torch.full((2, 1), -100)], 1)
    model(ids, labels=labels).lm_loss.backward()
    for name in ("latent_down.weight", "latent_up.weight", "latent_norm", "w_gate"):
        g = getattr(model.blocks[0].moe, name.split(".")[0])
        g = g.weight.grad if name.endswith(".weight") else g.grad
        assert g is not None and g.abs().sum() > 0, name


def test_validation():
    with pytest.raises(ConfigError, match="latent_ratio"):
        tiny(moe={"latent_ratio": 5})  # 64 is not divisible by 5
    with pytest.raises(ConfigError, match="latent_ratio"):
        tiny(moe={"latent_ratio": -1})
    with pytest.raises(ConfigError, match="latent_norm needs"):
        tiny(moe={"latent_norm": "rmsnorm"})
    with pytest.raises(ConfigError, match="latent_norm must be"):
        tiny(moe={"latent_ratio": 2, "latent_norm": "layernorm"})
    with pytest.raises(ConfigError, match="first_dense_layers"):
        tiny(moe={"first_dense_layers": 8})  # at least one MoE layer must remain
    with pytest.raises(ConfigError, match="dense_ffn_hidden"):
        tiny(moe={"dense_ffn_hidden": -1})


def test_first_layer_dense_routes_nothing_and_matches_active_parameters(rand_ids):
    cfg = tiny(multimodal={"enabled": False}, moe={"first_dense_layers": 1})
    assert cfg.moe_layer_indices() == list(range(1, 8)) and cfg.dense_ffn_hidden() == (2 + 1) * 32
    torch.manual_seed(0)
    model = M63Omni(cfg).eval()
    assert model.blocks[0].moe is None and model.blocks[0].ffn.gate.weight.shape == (96, 64)
    ids = rand_ids(cfg, 2, 15)
    with torch.no_grad():
        out = model(ids)
        assert len(out.router_stats) == 7 and all(int(s.counts.sum()) == s.tokens * 2 for s in out.router_stats)
        full = out.logits
        o = model(ids[:, :8], use_cache=True)
        cache, pieces = o.cache, [o.logits]
        for t in range(8, 15):
            o = model.step(ids[:, t : t + 1], cache)
            cache = o.cache
            pieces.append(o.logits)
    torch.testing.assert_close(torch.cat(pieces, 1), full, atol=1e-5, rtol=1e-5)
    model.update_router_biases(out.router_stats)  # per-MoE-layer stats line up with the MoE blocks
    assert model.blocks[1].moe.router.bias.abs().sum() > 0
    m = build_manifest(cfg)
    moe_layer = m.layer_active[1] - 8 * 64  # minus the router
    assert m.layer_active[0] == pytest.approx(moe_layer)  # dense FFN as wide as top_k + shared experts
    assert m.resident["dense_ffn"] == analytic_backbone(cfg)["dense_ffn"] == 3 * 64 * 96
    assert m.total == sum(p.numel() for p in model.parameters())
    torch.manual_seed(0)
    trainer = Trainer(M63Omni(cfg), lambda c: synthetic_batch(cfg, c, 2, 16), total_positions=64)
    assert trainer.monitor.L == 7  # dense layers have no experts to monitor
    assert all("dead_expert" not in h["alarms"] for h in trainer.fit(2))


def test_release_token_drop_gate_accepts_a_dense_first_layer():
    from m63_omni.eval.release import check_token_drops

    cfg = tiny(moe={"first_dense_layers": 1, "latent_ratio": 2}, training={"seq_len": 16})
    assert all(c.passed for c in check_token_drops(cfg))


def test_manifest_and_card_account_for_latent_and_dense_layers():
    for over in ({"latent_ratio": 4, "latent_norm": "rmsnorm"}, {"latent_ratio": 2}, {"first_dense_layers": 3},
                 {"first_dense_layers": 1, "dense_ffn_hidden": 40, "latent_ratio": 4}):
        cfg = tiny(multimodal={"enabled": False}, moe=over)
        torch.manual_seed(0)
        m, a = build_manifest(cfg), analytic_backbone(cfg)
        assert m.total == sum(p.numel() for p in M63Omni(cfg).parameters()), over
        for k in ("routed_experts", "shared_experts", "dense_ffn", "moe_latent"):
            assert m.resident[k] == a[k], (over, k)
        assert m.active["moe_latent"] == m.resident["moe_latent"]  # the projections run for every token
    full = reference().replace(moe={"latent_ratio": 4, "latent_norm": "rmsnorm", "routed_experts": 256, "top_k": 8})
    fm, ref = build_manifest(full), build_manifest(reference())
    # Track B's instantiation: 256 x 1536 top-8 in a 1024 latent has the reference's routed parameters and FLOPs,
    # plus 8.4M of down/up projections per layer (~0.4B)
    assert fm.resident["routed_experts"] == ref.resident["routed_experts"]
    assert fm.active["routed_experts"] == ref.active["routed_experts"]
    assert fm.resident["moe_latent"] == 48 * (2 * 4096 * 1024 + 1024)
    md = model_card_markdown(full)
    assert "1024-wide latent (LatentMoE, RMSNorm)" in md
    assert "dense (FFN 4608)" in model_card_markdown(reference().replace(moe={"first_dense_layers": 1}))


def test_geometry_variants_keep_the_intended_active_and_total_parameters():
    base = build_manifest(load_config(ROOT / "configs" / "proxy_faithful.yaml"))

    def ratio(name, key, which="resident"):
        m = build_manifest(load_config(VARIANTS / f"{name}.yaml"))
        return getattr(m, which)[key] / getattr(base, which)[key]

    for name in ("moe_fine_128x192_top4", "moe_latent_a4", "moe_latent_a2", "moe_total_1p5x", "moe_total_2x"):
        assert ratio(name, "routed_experts", "active") == pytest.approx(1.0), name  # same routed FLOPs per token
    assert ratio("moe_fine_128x192_top4", "routed_experts") == pytest.approx(1.0)
    assert ratio("moe_fine_128x192_top4", "shared_experts") == pytest.approx(1.0)  # 2 x 192 = 1 x 384
    assert ratio("moe_latent_a4", "routed_experts") == pytest.approx(1.0)
    assert ratio("moe_latent_a2", "routed_experts") == pytest.approx(1.0)
    assert ratio("moe_total_1p5x", "routed_experts") == pytest.approx(1.5)
    assert ratio("moe_total_2x", "routed_experts") == pytest.approx(2.0)
    fine = load_config(VARIANTS / "moe_fine_128x192_top4.yaml")
    assert 2 * fine.model.hidden_size / fine.moe.expert_hidden == pytest.approx(10.67, abs=0.01)  # Ling G 5.3 -> 10.7
    lat = load_config(VARIANTS / "moe_latent_a4.yaml")
    assert lat.moe_latent_dim() == 256 and lat.moe.top_k == 8 and lat.moe.latent_norm == "rmsnorm"


def test_geometry_and_dense_variants_map_onto_the_tiny_base():
    from m63_omni.train.tournament import build_candidates

    names = ("moe_fine_128x192_top4", "moe_latent_a4", "moe_latent_a2", "moe_total_1p5x", "moe_total_2x", "first_block_dense")
    by = {c.name: c.cfg for c in build_candidates(tiny(), [VARIANTS / f"{n}.yaml" for n in names])}
    assert by["moe_latent_a4"].moe_latent_dim() == 16 and by["moe_latent_a2"].moe_latent_dim() == 32  # ratios keep alpha
    assert by["first_block_dense"].moe.first_dense_layers == 1
    assert all(c.model.hidden_size == 64 and build_manifest(c).total < 1e8 for c in by.values())


def test_dense_ffn_uses_the_swiglu_clamp():
    cfg = tiny(moe={"first_dense_layers": 1, "ffn_clamp": 0.05})
    torch.manual_seed(0)
    ffn = M63Omni(cfg.replace(multimodal={"enabled": False})).blocks[0].ffn
    x = torch.randn(3, 64) * 10
    want = ffn.down(F.silu(ffn.gate(x).clamp(max=0.05)) * ffn.up(x).clamp(-0.05, 0.05))
    torch.testing.assert_close(ffn(x), want)


@pytest.mark.parametrize("over", [{"latent_ratio": 4, "latent_norm": "rmsnorm"}, {"latent_ratio": 2}, {},
                                  {"latent_ratio": 4, "shared_experts": 0}])
def test_default_dense_width_matches_the_moe_layer_with_latent_moe(over):
    cfg = tiny(multimodal={"enabled": False}, moe={"first_dense_layers": 1, **over})
    m, d = build_manifest(cfg), cfg.model.hidden_size
    moe_ffn = m.layer_active[1] - cfg.moe.routed_experts * d  # layers 0 and 1 share the mixer; minus the router
    assert abs(m.layer_active[0] - moe_ffn) <= 1.5 * d  # rounding the width to an integer: at most half a column
    if not over:
        assert cfg.dense_ffn_hidden() == (cfg.moe.top_k + cfg.moe.shared_experts) * cfg.moe.expert_hidden


def test_dense_first_layer_with_latent_moe_on_the_faithful_proxy():
    cfg = load_config(VARIANTS / "moe_latent_a4.yaml").replace(moe={"first_dense_layers": 1})
    m, d = build_manifest(cfg), cfg.model.hidden_size
    router = cfg.moe.routed_experts * d
    assert m.layer_active[0] == pytest.approx(m.layer_active[1] - router, abs=1.5 * d)  # was 13.25M vs 6.96M
    assert cfg.dense_ffn_hidden() < (cfg.moe.top_k + cfg.moe.shared_experts) * cfg.moe.expert_hidden
    explicit = cfg.replace(moe={"dense_ffn_hidden": 3456})
    assert explicit.dense_ffn_hidden() == 3456  # an explicit width is kept


def test_routed_scaling_factor_is_inert_under_the_latent_rmsnorm():
    """Why moe_latent_a4 sets no routed_scaling_factor: the latent RMSNorm undoes it once eps is negligible."""
    x = torch.randn(4, 64, generator=torch.Generator().manual_seed(0))
    outs = {}
    for norm in ("rmsnorm", "none"):
        for sf in (1.0, 2.5):
            cfg = tiny(moe={"latent_ratio": 4, "latent_norm": norm, "routed_scaling_factor": sf, "shared_experts": 0})
            torch.manual_seed(0)
            layer = MoELayer(64, cfg.moe)
            layer.reset_parameters(0.5, 0.5)  # activations far above the norm's eps
            with torch.no_grad():
                outs[norm, sf] = layer(x.unsqueeze(0))[0]
    torch.testing.assert_close(outs["rmsnorm", 2.5], outs["rmsnorm", 1.0], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(outs["none", 2.5], 2.5 * outs["none", 1.0], atol=1e-5, rtol=1e-4)  # without the norm: linear


BASES = ("tiny", "proxy_1b3", "proxy_faithful")
#: Track B §4.2 / §5 arms: (routed total, routed active, shared total, all-to-all bytes per token) relative to the
#: base they are applied to. Fine-grained top-4 doubles the dispatch; LatentMoE keeps it.
GEOMETRY = {"moe_fine_128x192_top4": (1.0, 1.0, 1.0, 2.0), "moe_latent_a4": (1.0, 1.0, 1.0, 1.0),
            "moe_latent_a2": (1.0, 1.0, 1.0, 1.0), "moe_total_1p5x": (1.5, 1.0, 1.0, 2.0), "moe_total_2x": (2.0, 1.0, 1.0, 1.0)}


@pytest.mark.parametrize("base_name", BASES)
def test_geometry_arms_keep_their_ratios_on_every_base(base_name):
    from m63_omni.train.tournament import build_candidates

    base = load_config(ROOT / "configs" / f"{base_name}.yaml")
    bm = build_manifest(base)
    for c in build_candidates(base, [VARIANTS / f"{n}.yaml" for n in GEOMETRY]):
        m = build_manifest(c.cfg)
        total, active, shared, dispatch = GEOMETRY[c.name]
        assert m.resident["routed_experts"] / bm.resident["routed_experts"] == pytest.approx(total), c.name
        assert m.active["routed_experts"] / bm.active["routed_experts"] == pytest.approx(active), c.name
        assert m.resident["shared_experts"] / bm.resident["shared_experts"] == pytest.approx(shared), c.name
        nodes = c.cfg.moe.routed_experts // c.cfg.moe.experts_per_node
        assert nodes == base.moe.routed_experts // base.moe.experts_per_node, c.name  # same expert-parallel layout
        a2a = c.cfg.moe.top_k * (c.cfg.moe_latent_dim() or c.cfg.model.hidden_size)  # top_k x the width dispatched
        assert a2a / (base.moe.top_k * base.model.hidden_size) == dispatch, c.name
    by = {c.name: c.cfg for c in build_candidates(base, [VARIANTS / f"{n}.yaml" for n in GEOMETRY])}
    d = base.model.hidden_size
    assert by["moe_latent_a4"].moe_latent_dim() == d // 4 and by["moe_latent_a2"].moe_latent_dim() == d // 2
    assert 2 * d / by["moe_fine_128x192_top4"].moe.expert_hidden == 2 * (2 * d / base.moe.expert_hidden)  # granularity x2
