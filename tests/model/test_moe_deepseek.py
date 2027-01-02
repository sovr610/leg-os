"""DeepSeek-V4.1-style MoE (decision 24): Sqrt(Softplus) affinities, normalised top-k weights x 1.5, per-group media
biases, the sequence-wise balance loss, no node limit, and the control arms that restore the blueprint's MoE."""

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from m63_omni.common import Modality
from m63_omni.config import SIGMOID_ROUTER, blueprint, load_config, reference, tiny
from m63_omni.model.manifest import build_manifest
from m63_omni.model.moe import MoELayer, Router, _sequence_balance_loss

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ROOT / "configs" / "tournament"


def _router(**moe):
    cfg = tiny(moe=moe).moe
    torch.manual_seed(0)
    r = Router(16, cfg)
    torch.nn.init.normal_(r.weight, std=0.5)
    return r, cfg


def test_affinities_are_sqrt_softplus_and_weights_are_normalised_times_1p5():
    r, cfg = _router()
    h = torch.randn(32, 16)
    idx, w, s, logits = r(h)
    torch.testing.assert_close(s, F.softplus(logits).sqrt())
    chosen = s.gather(-1, idx)
    torch.testing.assert_close(w, 1.5 * chosen / chosen.sum(-1, keepdim=True))
    assert (s > 0).all()  # never exactly zero, unlike a ReLU-style gate
    sig, _ = _router(router=SIGMOID_ROUTER)  # DeepSeek-V3's affinity stays selectable
    _, _, s2, logits2 = sig(h)
    torch.testing.assert_close(s2, torch.sigmoid(logits2))


def test_media_positions_select_with_their_own_bias():
    r, cfg = _router()
    h = torch.randn(12, 16)
    mods = torch.tensor([Modality.TEXT] * 4 + [Modality.IMAGE] * 2 + [Modality.VIDEO] * 2 + [Modality.AUDIO] * 2
                        + [Modality.TOOL, Modality.MEMORY])
    base = r(h, mods)[0]
    r.media_bias[0, 5] = 100.0  # vision group: image and video positions all pick expert 5
    idx, w, s, _ = r(h, mods)
    vision = (mods == Modality.IMAGE) | (mods == Modality.VIDEO)
    assert (idx[vision] == 5).any(-1).all()
    assert torch.equal(idx[~vision], base[~vision])  # text, tool, memory and audio keep their selection
    chosen = s.gather(-1, idx)
    torch.testing.assert_close(w, 1.5 * chosen / chosen.sum(-1, keepdim=True))  # no bias scales any output
    assert torch.equal(r(h)[0], r(h, torch.zeros(12, dtype=torch.long))[0])  # no modality ids: the text bias
    off, _ = _router(modality_bias=False)
    assert "media_bias" not in dict(off.named_buffers())


def test_each_bias_group_moves_by_its_own_loads():
    r, cfg = _router()
    E = cfg.routed_experts
    mc = torch.zeros(6, E, dtype=torch.long)
    mc[Modality.TEXT, 0] = 10  # text overloads expert 0
    mc[Modality.TOOL, 0] = 5
    mc[Modality.IMAGE, 1] = 4  # vision overloads expert 1 (image and video counted together)
    mc[Modality.VIDEO, 1] = 4
    r.update_bias(mc.sum(0), mc)
    step = cfg.bias_update_rate
    assert r.bias[0] == -step and r.bias[1] == step  # text: expert 0 down, the rest up
    assert r.media_bias[0, 1] == -step and r.media_bias[0, 0] == step
    assert torch.equal(r.media_bias[1], torch.zeros(E))  # no audio in the step: the audio bias keeps still
    plain, _ = _router(modality_bias=False)
    plain.update_bias(mc.sum(0), mc)  # one bias from every modality's load
    assert plain.bias[0] == -step and plain.bias[1] == -step


def test_sequence_balance_loss_is_per_row_and_one_when_balanced():
    torch.manual_seed(0)
    B, T, E, k = 3, 8, 4, 2
    s = torch.rand(B * T, E) + 0.1
    idx = torch.stack([torch.randperm(E)[:k] for _ in range(B * T)])
    valid = torch.ones(B, T, dtype=torch.bool)
    valid[2, 5:] = False
    got = _sequence_balance_loss(s, idx, valid, E, k)
    rows = []
    for b in range(B):
        sel = valid[b]
        sb, ib = s.view(B, T, E)[b][sel], idx.view(B, T, k)[b][sel]
        f = torch.bincount(ib.reshape(-1), minlength=E).float() * E / (k * sel.sum())
        P = (sb / sb.sum(-1, keepdim=True)).mean(0)
        rows.append((f * P).sum())
    torch.testing.assert_close(got, torch.stack(rows).mean())
    uniform = torch.ones(T, E)
    balanced = torch.tensor([[0, 1], [2, 3]] * (T // 2))
    torch.testing.assert_close(_sequence_balance_loss(uniform, balanced, torch.ones(1, T, dtype=torch.bool), E, k),
                               torch.tensor(1.0))


def test_the_moe_layer_reports_the_configured_balance_loss():
    torch.manual_seed(0)
    x = torch.randn(2, 6, 16)
    out = {}
    for kind in ("sequence", "batch"):
        torch.manual_seed(0)
        layer = MoELayer(16, tiny(moe={"balance_loss": kind}).moe)
        layer.reset_parameters(0.3, 0.3)
        _, stats = layer(x)
        out[kind] = stats.aux_loss
    assert out["sequence"] != out["batch"] and out["sequence"] > 0 and out["batch"] > 0
    torch.manual_seed(0)
    one = MoELayer(16, tiny(moe={"balance_loss": "sequence"}).moe)
    one.reset_parameters(0.3, 0.3)
    torch.manual_seed(0)
    two = MoELayer(16, tiny(moe={"balance_loss": "batch"}).moe)
    two.reset_parameters(0.3, 0.3)
    torch.testing.assert_close(one(x[:1])[1].aux_loss, two(x[:1])[1].aux_loss)  # one row: the two coincide


def test_the_reference_moe_has_no_node_limit_and_every_layer_routed():
    cfg = reference()
    r = Router(cfg.model.hidden_size, cfg.moe)
    assert not r.node_limited and cfg.moe_layer_indices() == list(range(cfg.model.layers))
    assert cfg.moe.routed_experts // cfg.moe.experts_per_node == 8  # the blueprint's 8 expert-parallel nodes
    assert Router(cfg.model.hidden_size, blueprint().moe).node_limited is False  # top-2 of 2 nodes never binds


def test_control_arms_restore_the_blueprint_routing_and_layout():
    faithful = load_config(ROOT / "configs" / "proxy_faithful.yaml")
    v3 = load_config(VARIANTS / "moe_router_v3.yaml")
    bp = load_config(VARIANTS / "moe_blueprint_top2.yaml")
    for c in (v3, bp):
        assert (c.moe.router, c.moe.routed_scaling_factor, c.moe.balance_loss, c.moe.modality_bias, c.moe.ffn_clamp) == (
            SIGMOID_ROUTER, 1.0, "batch", False, 0.0)
    assert (v3.moe.routed_experts, v3.moe.top_k, v3.moe.expert_hidden) == (160, 6, 160)  # the new layout
    assert (bp.moe.routed_experts, bp.moe.top_k, bp.moe.expert_hidden, bp.moe.max_nodes_per_token) == (64, 2, 384, 2)
    fa, ba = (build_manifest(c).per_token_active(c, include_head=False) for c in (faithful, bp))
    assert ba == pytest.approx(fa, rel=0.02)  # the control is iso-active with the new proxy


def test_a_model_trains_with_media_biases_and_checkpoints_them():
    from m63_omni.model.m63 import M63Omni

    cfg = tiny(multimodal={"enabled": False})
    torch.manual_seed(0)
    model = M63Omni(cfg)
    keys = model.state_dict().keys()
    assert all(f"blocks.{i}.moe.router.media_bias" in keys for i in cfg.moe_layer_indices())
    ids = torch.randint(0, cfg.model.vocab_size, (2, 12))
    mods = torch.zeros(2, 12, dtype=torch.long)
    mods[:, 6:] = Modality.IMAGE  # image-marked positions take the vision bias
    out = model(ids, labels=ids, modality_ids=mods)
    model.update_router_biases(out.router_stats)
    router = model.blocks[0].moe.router
    assert router.bias.abs().sum() > 0 and router.media_bias[0].abs().sum() > 0
    assert torch.equal(router.media_bias[1], torch.zeros_like(router.media_bias[1]))  # no audio positions
