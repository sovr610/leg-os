"""Stage-wise encoder freezing and encoder learning rates (RESEARCH_2026-12 §6, Track E F11)."""

from pathlib import Path

import pytest
import torch

from m63_omni.config import ConfigError, load_config, reference, tiny
from m63_omni.model.m63 import M63Omni
from m63_omni.runtime import capacity as cap
from m63_omni.train.encoder_schedule import EncoderSchedule, encoder_lr_multipliers, encoder_of
from m63_omni.train.trainer import Trainer, build_optimizer, synthetic_batch

ROOT = Path(__file__).resolve().parents[2]
SCHED = {"encoder_freeze_positions": 1000, "encoder_lr_mult": 0.1, "encoder_layer_decay": 0.5,
         "audio_encoder_freeze_from_positions": 5000}


def _model(**mm):
    torch.manual_seed(0)
    return M63Omni(tiny(multimodal=mm))


def _media_loss(m):
    img = m.multimodal.encode_image(torch.randn(1, 3, 16, 16), 4)
    aud, _, _ = m.multimodal.encode_audio(torch.randn(8000))
    return img.pow(2).mean() + aud.pow(2).mean()


def test_inactive_by_default_keeps_the_two_optimizer_groups():
    cfg = tiny()
    assert not EncoderSchedule.active(cfg) and encoder_lr_multipliers(M63Omni(cfg), cfg) == {}
    opt = build_optimizer(M63Omni(cfg), cfg)
    assert len(opt.param_groups) == 2 and all("lr_mult" not in g for g in opt.param_groups)
    t = Trainer(M63Omni(cfg), lambda c: synthetic_batch(cfg, c, 2, 16), total_positions=10**6)
    assert t.encoder_schedule is None
    assert "encoder_phase" not in t.train_step()


def test_phases_follow_positions():
    s = EncoderSchedule(tiny(multimodal=SCHED))
    assert s.phase(0).name == "encoders_frozen" and s.phase(999).audio_frozen
    assert s.phase(1000).name == "encoders_training"
    assert s.phase(4999).name == "encoders_training" and s.phase(5000).name == "audio_frozen"
    assert not s.phase(10**9).vision_frozen


def test_classification_and_layer_decayed_multipliers():
    m = _model(**SCHED)
    assert encoder_of("multimodal.vision.layers.0.qkv.weight") == "vision"
    assert encoder_of("multimodal.audio.convs.0.weight") == "audio"
    assert encoder_of("multimodal.audio.ctc_head.weight") is None  # M63's own head keeps training
    assert encoder_of("multimodal.vision_proj.1.weight") is None and encoder_of("multimodal.resampler.queries") is None
    mult = encoder_lr_multipliers(m, m.cfg)
    assert mult["multimodal.vision.ln_post.weight"] == pytest.approx(0.1)
    assert mult["multimodal.vision.layers.1.qkv.weight"] == pytest.approx(0.1)  # top layer (2 layers)
    assert mult["multimodal.vision.layers.0.qkv.weight"] == pytest.approx(0.05)
    assert mult["multimodal.vision.patch_embed.weight"] == pytest.approx(0.025)  # below every layer
    assert mult["multimodal.audio.convs.0.weight"] == pytest.approx(0.025)
    assert not any(k.startswith(("blocks.", "embed", "multimodal.vision_proj", "multimodal.audio.ctc_head")) for k in mult)
    opt = build_optimizer(m, m.cfg)
    seen = {id(p) for g in opt.param_groups for p in g["params"]}
    assert seen == {id(p) for p in m.parameters()}  # every parameter in exactly one group
    assert sorted({g.get("lr_mult", 1.0) for g in opt.param_groups}, reverse=True) == [1.0, 0.1, 0.05, 0.025]


def test_frozen_encoders_do_not_move_while_projectors_train():
    m = _model(**SCHED)
    s = EncoderSchedule(m.cfg)
    opt = build_optimizer(m, m.cfg)
    for g in opt.param_groups:
        g["lr"] = 1e-2 * g.get("lr_mult", 1.0)
    snap = {k: v.detach().clone() for k, v in m.named_parameters()}
    assert s.apply(m, 0).name == "encoders_frozen"
    opt.zero_grad(set_to_none=True)
    _media_loss(m).backward()
    opt.step()
    moved = {k for k, v in m.named_parameters() if not torch.equal(v, snap[k])}
    assert not any(encoder_of(k) for k in moved)  # ViT and audio encoder untouched (no grad, no decay, no moments)
    assert "multimodal.vision_proj.1.weight" in moved and "multimodal.audio_proj.1.weight" in moved
    assert "multimodal.resampler.queries" in moved
    assert all(p.grad is None for k, p in m.named_parameters() if encoder_of(k))
    # unfrozen: encoders train at their own (smaller) learning rate
    assert s.apply(m, 1000).name == "encoders_training"
    opt.zero_grad(set_to_none=True)
    _media_loss(m).backward()
    opt.step()
    assert not torch.equal(m.multimodal.vision.layers[1].qkv.weight, snap["multimodal.vision.layers.1.qkv.weight"])
    # late stage: audio frozen again, vision keeps training
    snap = {k: v.detach().clone() for k, v in m.named_parameters()}
    assert s.apply(m, 6000).name == "audio_frozen"
    opt.zero_grad(set_to_none=True)
    _media_loss(m).backward()
    opt.step()
    assert torch.equal(m.multimodal.audio.layers[0].qkv.weight, snap["multimodal.audio.layers.0.qkv.weight"])
    assert not torch.equal(m.multimodal.vision.layers[1].qkv.weight, snap["multimodal.vision.layers.1.qkv.weight"])


def test_trainer_hook_applies_phase_and_group_learning_rates():
    cfg = tiny(multimodal={"encoder_freeze_positions": 40, "encoder_lr_mult": 0.2})
    torch.manual_seed(0)
    t = Trainer(M63Omni(cfg), lambda c: synthetic_batch(cfg, c, 2, 16), total_positions=10**6)
    first = t.train_step()  # positions 0 -> frozen
    assert first["encoder_phase"] == "encoders_frozen"
    assert not t.model.multimodal.vision.layers[0].qkv.weight.requires_grad
    assert t.model.multimodal.vision_proj[1].weight.requires_grad
    base = next(g["lr"] for g in t.opt.param_groups if "lr_mult" not in g)
    enc = next(g["lr"] for g in t.opt.param_groups if g.get("lr_mult") == pytest.approx(0.2))
    assert enc == pytest.approx(0.2 * base)
    t.train_step()  # 32 positions
    third = t.train_step()  # 64 >= 40 -> unfrozen
    assert third["encoder_phase"] == "encoders_training"
    assert t.model.multimodal.vision.layers[0].qkv.weight.requires_grad


def test_training_compute_charges_frozen_encoders_forward_only():
    from m63_omni.data.mixture import BLUEPRINT_STAGES

    full = reference()
    frozen = full.replace(multimodal={"encoder_freeze_positions": 50_000_000_000})
    a, b = cap.training_compute(full, BLUEPRINT_STAGES), cap.training_compute(frozen, BLUEPRINT_STAGES)  # media from step 0
    assert b.encoders < a.encoders and b.backbone == a.backbone
    vision = a.encoders / (6.0 * 4.0 * sum(st.positions * (st.sampling_percent["image"] + st.sampling_percent["video"]) / 100
                                           for st in BLUEPRINT_STAGES))
    saved = 4.0 * vision * 50_000_000_000 * 0.20 * (6.0 - 2.0)  # Stage A: 10% image + 10% video
    assert a.encoders - b.encoders == pytest.approx(saved, rel=1e-9)
    a = cap.training_compute(full)
    all_frozen = full.replace(multimodal={"encoder_freeze_positions": 10**15})
    assert cap.training_compute(all_frozen).encoders == pytest.approx(cap.training_compute(full, encoders_trainable=False).encoders)
    # Stage A starts with a 0.35T text-only warm-up: freezing inside it saves no encoder compute
    warm = full.replace(multimodal={"encoder_freeze_positions": 350_000_000_000})
    assert cap.training_compute(warm).encoders == pytest.approx(a.encoders)
    beyond = full.replace(multimodal={"encoder_freeze_positions": 400_000_000_000})
    assert cap.training_compute(beyond).encoders < a.encoders


def test_recommended_config_adopts_the_schedule():
    rec = load_config(ROOT / "configs" / "recommended.yaml").multimodal
    assert rec.encoder_freeze_positions == 50_000_000_000 and rec.encoder_lr_mult == 0.15
    assert rec.audio_encoder_freeze_from_positions == 4_250_000_000_000  # Stage C start (3.5T + 0.75T)


@pytest.mark.parametrize("override, message", [
    ({"encoder_freeze_positions": -1}, "encoder_freeze_positions"),
    ({"encoder_lr_mult": 0.0}, "encoder_lr_mult"),
    ({"encoder_layer_decay": 1.5}, "encoder_layer_decay"),
    ({"encoder_freeze_positions": 100, "audio_encoder_freeze_from_positions": 50}, "must come after"),
])
def test_schedule_options_are_validated(override, message):
    with pytest.raises(ConfigError, match=message):
        tiny(multimodal=override)
