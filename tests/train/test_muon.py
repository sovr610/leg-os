"""Muon optimizer (docs/RESEARCH_2026-12.md §5, Track B §1.3): Newton-Schulz orthogonalisation, parameter routing,
update-RMS matching, the AdamW fallback, training and resume."""

import math
from pathlib import Path

import pytest
import torch

from m63_omni.config import ConfigError, load_config, reference, tiny
from m63_omni.model.m63 import M63Omni
from m63_omni.train.checkpoint import CheckpointManager
from m63_omni.train.muon import Muon, Route, matrix_view, muon_update, newton_schulz, route_parameters
from m63_omni.train.trainer import Trainer, build_optimizer, synthetic_batch

ROOT = Path(__file__).resolve().parents[2]


def _rms(t):
    return float(t.pow(2).mean().sqrt())


def test_newton_schulz_returns_the_polar_factor():
    g = torch.Generator().manual_seed(0)
    for shape in [(16, 48), (48, 16), (64, 64)]:
        G = torch.randn(*shape, generator=g)
        U, _, Vh = torch.linalg.svd(G, full_matrices=False)
        O = newton_schulz(G, steps=10, stabilize_steps=2)
        assert O.shape == G.shape
        assert torch.allclose(O, U @ Vh, atol=2e-3)  # nearest semi-orthogonal matrix
        small = min(shape)
        gram = O @ O.mT if shape[0] <= shape[1] else O.mT @ O
        assert torch.allclose(gram, torch.eye(small), atol=3e-3)
        s5 = torch.linalg.svdvals(newton_schulz(G, steps=5))  # aggressive quintic only: a band around 1, not 1
        assert s5.max() < 1.25 and (s5 - 1).abs().max() > 1e-2
        assert torch.allclose(newton_schulz(3.7 * G, 10, 2), O, atol=1e-5)  # scale-invariant


def test_newton_schulz_is_batched_per_matrix():
    G = torch.randn(5, 32, 24, generator=torch.Generator().manual_seed(1))
    O = newton_schulz(G, 10, 2)
    for i in range(5):
        assert torch.allclose(O[i], newton_schulz(G[i], 10, 2), atol=1e-6)
    with pytest.raises(ValueError):
        newton_schulz(torch.randn(4), 5)
    with pytest.raises(ValueError):
        newton_schulz(G, 2, 3)


def _routing_cfg(**kw):
    return tiny(multimodal={"enabled": False}, model={"hybrid_pattern": ["kda", "gdn", "kda", "gated_gqa"], "tie_embeddings": False},
                **kw)


def test_parameter_routing_follows_the_research_groups():
    cfg = _routing_cfg()
    torch.manual_seed(0)
    model = M63Omni(cfg)
    r = route_parameters(model, cfg)
    assert set(r) == {n for n, p in model.named_parameters() if p.requires_grad}
    kind = {n: x.kind for n, x in r.items()}
    # AdamW: embeddings, head, norms, 1-D, router, conv1d, scalar gates, memory
    assert kind["embed.weight"] == "adamw_no_decay" and kind["lm_head.weight"] == "adamw"
    assert kind["blocks.0.moe.router.weight"] == "adamw" and kind["blocks.0.mixer.conv_weight"] == "adamw"
    assert kind["blocks.1.mixer.a_proj.weight"] == "adamw" and kind["blocks.0.mixer.b_proj.weight"] == "adamw"
    assert kind["blocks.0.mixer.A_log"] == "adamw_no_decay" and kind["final_norm.weight"] == "adamw_no_decay"
    assert all(k.startswith("adamw") for n, k in kind.items() if n.startswith("memory."))
    assert all(k.startswith("adamw") for n, k in kind.items() if model.get_parameter(n).dim() < 2)
    # Muon: projections, low-rank gate factors, shared experts, MTP; routed experts per expert
    for n in ("blocks.0.mixer.o_proj.weight", "blocks.0.mixer.f_down.weight", "blocks.0.mixer.g_up.weight",
              "blocks.1.mixer.g_proj.weight", "blocks.3.mixer.gate_proj.weight", "blocks.0.moe.shared.0.down.weight",
              "mtp.depths.0.ffn.gate.weight", "mtp.depths.0.attn.o_proj.weight"):
        assert kind[n] == "muon", n
    w = r["blocks.0.moe.w_gate"]
    assert w.kind == "muon" and w.batched
    # per-head Q/K/V: recurrent heads (2 x 16), attention query heads (4 x 16) and KV heads (2 x 16), MTP attention
    assert r["blocks.0.mixer.q_proj.weight"].row_blocks == cfg.gdn.heads == 2
    assert r["blocks.1.mixer.v_proj.weight"].row_blocks == 2
    assert r["blocks.3.mixer.q_proj.weight"].row_blocks == cfg.attention.query_heads == 4
    assert r["blocks.3.mixer.k_proj.weight"].row_blocks == cfg.attention.kv_heads == 2
    assert r["mtp.depths.0.attn.q_proj.weight"].row_blocks == 4
    assert r["blocks.3.mixer.o_proj.weight"].row_blocks == 1
    flat = route_parameters(model, cfg.replace(training={"muon": {"per_head_qkv": False, "per_expert": False}}))
    assert flat["blocks.3.mixer.q_proj.weight"].row_blocks == 1 and not flat["blocks.0.moe.w_gate"].batched


def test_routing_covers_the_encoders():
    cfg = tiny()
    torch.manual_seed(0)
    model = M63Omni(cfg)
    kind = {n: x.kind for n, x in route_parameters(model, cfg).items()}
    assert kind["multimodal.vision.layers.0.qkv.weight"] == "muon" and kind["multimodal.audio.layers.0.fc1.weight"] == "muon"
    assert kind["multimodal.vision.patch_embed.weight"] == "adamw"  # 4-D convolution
    assert kind["multimodal.audio.convs.0.weight"] == "adamw"  # 3-D convolution, not an expert stack
    for n in ("multimodal.vision.row_pos", "multimodal.resampler.queries", "multimodal.audio.ctc_head.weight",
              "multimodal.modality_embed.weight"):
        assert kind[n] == "adamw", n


def test_update_rms_matches_per_matrix_head_and_expert():
    g = torch.Generator().manual_seed(2)
    kw = dict(ns_steps=10, stabilize_steps=2, update_rms=0.18)
    u = muon_update(torch.randn(48, 64, generator=g), Route("w", "muon"), **kw)
    assert _rms(u) == pytest.approx(0.18, rel=1e-2)
    heads = muon_update(torch.randn(4 * 16, 64, generator=g), Route("q", "muon", row_blocks=4), **kw)
    for h in heads.reshape(4, 16, 64):
        assert _rms(h) == pytest.approx(0.18, rel=1e-2)
        assert torch.allclose(h @ h.T / (0.18 * 8) ** 2, torch.eye(16), atol=5e-3)  # each head orthogonal on its own
    experts = muon_update(torch.randn(6, 64, 32, generator=g), Route("w_up", "muon", batched=True), **kw)
    for e in experts:
        assert _rms(e) == pytest.approx(0.18, rel=1e-2)
    t = torch.randn(6, 64, 32)
    assert matrix_view(t, Route("w", "muon", batched=False)).shape == (6 * 64, 32)
    assert matrix_view(torch.randn(64, 8), Route("q", "muon", row_blocks=4)).shape == (4, 16, 8)


def test_muon_step_is_decoupled_decay_plus_scaled_orthogonal_momentum():
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(16, 32))
    p0 = p.detach().clone()
    opt = Muon([{"params": [p], "use_muon": True, "routes": [Route("p", "muon")], "weight_decay": 0.1}], lr=0.01,
               momentum=0.95, nesterov=True, ns_steps=10, ns_stabilize_steps=2, update_rms=0.2)
    g = torch.randn(16, 32)
    p.grad = g.clone()
    opt.step()
    expected = p0 * (1 - 0.01 * 0.1) - 0.01 * 0.2 * math.sqrt(32) * newton_schulz((1 + 0.95) * g, 10, 2)
    assert torch.allclose(p.detach(), expected, atol=1e-6)
    assert torch.equal(opt.state[p]["momentum_buffer"], g)
    with pytest.raises(ValueError, match="Route"):
        Muon([{"params": [p], "use_muon": True}], lr=0.01)


def test_adamw_fallback_matches_torch_adamw():
    torch.manual_seed(0)
    a = [torch.nn.Parameter(torch.randn(8, 4)), torch.nn.Parameter(torch.randn(4))]
    b = [torch.nn.Parameter(x.detach().clone()) for x in a]
    ours = Muon([{"params": [a[0]], "use_muon": False, "weight_decay": 0.1},
                 {"params": [a[1]], "use_muon": False, "weight_decay": 0.0}], lr=3e-3, betas=(0.9, 0.95), eps=1e-8)
    ref = torch.optim.AdamW([{"params": [b[0]], "weight_decay": 0.1}, {"params": [b[1]], "weight_decay": 0.0}],
                            lr=3e-3, betas=(0.9, 0.95), eps=1e-8)
    for step in range(4):
        grads = [torch.randn_like(x) for x in a]
        for x, y, gr in zip(a, b, grads):
            x.grad, y.grad = gr.clone(), gr.clone()
        ours.step()
        ref.step()
        for x, y in zip(a, b):
            assert torch.allclose(x, y, atol=1e-6), step


def test_default_is_adamw_and_unchanged():
    assert reference().training.optimizer == "adamw"
    cfg = tiny(multimodal={"enabled": False})
    opt = build_optimizer(M63Omni(cfg), cfg)
    assert type(opt) is torch.optim.AdamW and len(opt.param_groups) == 2
    muon = build_optimizer(M63Omni(cfg), cfg.replace(training={"optimizer": "muon"}))
    assert isinstance(muon, Muon)
    assert sum(len(g["params"]) for g in muon.param_groups) == sum(len(g["params"]) for g in opt.param_groups)


def test_muon_training_reduces_loss_and_moves_every_muon_matrix():
    cfg = tiny(multimodal={"enabled": False}, training={"optimizer": "muon"})
    torch.manual_seed(0)
    model = M63Omni(cfg)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    tr = Trainer(model, lambda c: synthetic_batch(cfg, c, 4, 64), total_positions=4 * 64 * 24)
    hist = tr.fit(24)
    assert hist[-1]["lm"] < hist[0]["lm"] - 1.0
    assert all(h["grad_norm"] > 0 for h in hist)
    routes = route_parameters(model, cfg)
    moved = [n for n, p in model.named_parameters() if routes[n].kind == "muon" and not torch.equal(p, before[n])]
    assert len(moved) == sum(r.kind == "muon" for r in routes.values())


def test_muon_resume_reproduces_uninterrupted_run(tmp_path):
    cfg = tiny(multimodal={"enabled": False}, training={"optimizer": "muon"})

    def make(seed, **kw):
        torch.manual_seed(seed)
        return Trainer(M63Omni(cfg), lambda c: synthetic_batch(cfg, c, 2, 64), total_positions=10**5, **kw)

    a = make(1)
    a.fit(4)
    b = make(1, checkpoints=CheckpointManager(tmp_path))
    b.fit(2)
    path = b.save()[0]
    c = make(99)
    c.resume(path)
    c.fit(2)
    for (k, x), y in zip(a.model.state_dict().items(), c.model.state_dict().values()):
        assert torch.equal(x, y), k


def test_muon_config_validation_and_yaml():
    for override, msg in [({"optimizer": "sgd"}, "training.optimizer"),
                          ({"muon": {"momentum": 1.0}}, "momentum"),
                          ({"muon": {"ns_steps": 0}}, "ns_steps"),
                          ({"muon": {"ns_stabilize_steps": 11}}, "ns_stabilize_steps"),
                          ({"muon": {"update_rms": 0.0}}, "update_rms"),
                          ({"muon": {"momentun": 0.9}}, "unknown key"),
                          ({"muon": {"nesterov": 1}}, "expected bool")]:
        with pytest.raises(ConfigError, match=msg):
            reference().replace(training=override)
    c = load_config(ROOT / "configs" / "tournament" / "optimizer_muon.yaml")
    assert c.training.optimizer == "muon" and c.training.muon.update_rms == 0.18 and c.training.muon.ns_steps == 10
    assert load_config(ROOT / "configs" / "full.yaml").training.optimizer == "adamw"
