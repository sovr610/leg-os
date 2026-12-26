"""Stage-wise encoder freezing and encoder learning rates (RESEARCH_2026-12 §6, Track E F11)."""

from pathlib import Path

import pytest
import torch

from m63_omni.config import ConfigError, load_config, reference, tiny
from m63_omni.model.m63 import M63Omni
from m63_omni.runtime import capacity as cap
from m63_omni.train.encoder_schedule import (
    ALWAYS_TRAINED,
    EncoderSchedule,
    audio_scheduled,
    encoder_lr_multipliers,
    encoder_of,
    first_media_position,
)
from m63_omni.train.trainer import Trainer, build_optimizer, synthetic_batch

ROOT = Path(__file__).resolve().parents[2]
SCHED = {"encoder_freeze_positions": 1000, "encoder_lr_mult": 0.1, "encoder_layer_decay": 0.5,
         "audio_encoder_freeze_from_positions": 5000, "encoder_schedule_audio": "on"}  # treat the audio tower as pretrained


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
    cfg = tiny(multimodal={"encoder_freeze_positions": 40, "encoder_lr_mult": 0.2, "encoder_schedule_audio": "on"})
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
    from m63_omni.data.mixture import BLUEPRINT_STAGES, STAGES

    full = reference()
    frozen = full.replace(multimodal={"encoder_freeze_positions": 50_000_000_000})
    a, b = cap.training_compute(full, BLUEPRINT_STAGES), cap.training_compute(frozen, BLUEPRINT_STAGES)  # media from step 0
    assert b.encoders < a.encoders and b.backbone == a.backbone
    sp = [st.sampling_percent for st in BLUEPRINT_STAGES]  # visual = image + video + half of synchronized AV
    vision = a.encoders / (6.0 * 4.0 * sum(st.positions * (p["image"] + p["video"] + 0.5 * p["av_sync"]) / 100
                                           for st, p in zip(BLUEPRINT_STAGES, sp)))
    stage_a_visual = (sp[0]["image"] + sp[0]["video"] + 0.5 * sp[0]["av_sync"]) / 100
    saved = 4.0 * vision * 50_000_000_000 * stage_a_visual * (6.0 - 2.0)
    assert a.encoders - b.encoders == pytest.approx(saved, rel=1e-9)
    a = cap.training_compute(full)
    all_frozen = full.replace(multimodal={"encoder_freeze_positions": 10**15})
    assert cap.training_compute(all_frozen).encoders == pytest.approx(cap.training_compute(full, encoders_trainable=False).encoders)
    # Stage A starts with a 0.35T text-only warm-up: the freeze counts from the first media position (0.35T), so
    # 50B freezes positions 0.35T-0.40T, where Stage A's mix is 12% image + 5% video + half of 5% synchronized AV
    assert first_media_position(STAGES) == 350_000_000_000 and first_media_position(BLUEPRINT_STAGES) == 0
    rec = cap.training_compute(frozen)
    assert rec.encoders < a.encoders
    stage_a = 4.0 * vision * 50_000_000_000 * 0.195 * (6.0 - 2.0)
    assert a.encoders - rec.encoders == pytest.approx(stage_a, rel=1e-9)


def test_recommended_config_adopts_the_schedule():
    cfg = load_config(ROOT / "configs" / "recommended.yaml")
    rec = cfg.multimodal
    assert rec.encoder_freeze_positions == 50_000_000_000 and rec.encoder_lr_mult == 0.15
    assert rec.audio_encoder_freeze_from_positions == 4_250_000_000_000  # Stage C start (3.5T + 0.75T)
    # the audio tower trains from scratch there (audio_init: none): no warm-up freeze or LR scaling, late freeze only
    assert rec.audio_init == "none" and rec.encoder_schedule_audio == "auto" and not audio_scheduled(cfg)
    s = EncoderSchedule(cfg, first_media_position())
    assert s.freeze_until == 400_000_000_000  # behind the 0.35T text-only warm-up
    assert s.phase(0).name == "vision_frozen" and s.phase(399_999_999_999).name == "vision_frozen"
    assert s.phase(400_000_000_000).name == "encoders_training"
    assert s.phase(4_250_000_000_000).name == "audio_frozen"


def test_recommended_defaults_variant_mirrors_the_multimodal_defaults():
    from m63_omni.train.tournament import build_candidates

    rec = load_config(ROOT / "configs" / "recommended.yaml").multimodal
    arm = next(c for c in build_candidates(tiny(), [ROOT / "configs" / "tournament" / "recommended_defaults.yaml"])
               if c.name == "recommended_defaults").cfg.multimodal
    for key in ("timestamp_mode", "av_chunk_ms", "audio_attention", "temporal_patch_size", "timestamp_format",
                "timestamp_every", "audio_timestamp_interval_ms", "encoder_lr_mult", "encoder_layer_decay",
                "encoder_schedule_audio"):
        assert getattr(arm, key) == getattr(rec, key), key
    assert arm.encoder_freeze_positions == 300_000_000  # proxy-scaled, as configs/tournament/encoder_freeze.yaml


def test_from_scratch_audio_tower_is_never_warmed_up():
    """audio_init: none (auto) keeps the random audio tower training at the backbone LR from step 0."""
    cfg = tiny(multimodal={**SCHED, "encoder_schedule_audio": "auto"})
    assert not audio_scheduled(cfg)
    m = _model(**cfg.multimodal.__dict__)
    mult = encoder_lr_multipliers(m, cfg)
    assert mult and not any(k.startswith("multimodal.audio.") for k in mult)  # vision keeps its multipliers
    s = EncoderSchedule(cfg)
    ph = s.phase(0)
    assert ph.vision_frozen and not ph.audio_frozen and ph.name == "vision_frozen"
    s.apply(m, 0)
    assert all(p.requires_grad for k, p in m.named_parameters() if k.startswith("multimodal.audio."))
    assert not m.multimodal.vision.layers[0].qkv.weight.requires_grad
    assert s.phase(5000).audio_frozen  # the late (Stage C-D) freeze is a stage decision and still applies
    off = tiny(multimodal={**SCHED, "audio_frontend": "conv2d", "audio_init": "aut", "encoder_schedule_audio": "off"})
    assert audio_scheduled(tiny(multimodal={**SCHED, "audio_frontend": "conv2d", "audio_init": "aut",
                                            "encoder_schedule_audio": "auto"}))
    assert not audio_scheduled(off) and not EncoderSchedule(off).phase(0).audio_frozen


def test_fresh_parameters_of_the_aut_init_train_through_the_frozen_phase():
    """The learned 2x pool (and the CTC head) are new parameters next to an AuT checkpoint: never frozen, full LR.
    (tests/model/test_aut_init.py checks that every tensor the loader reports fresh is in ALWAYS_TRAINED.)"""
    cfg = tiny(multimodal={**SCHED, "audio_frontend": "conv2d", "audio_init": "aut", "encoder_schedule_audio": "auto"})
    m = _model(**cfg.multimodal.__dict__)
    assert ALWAYS_TRAINED == ("multimodal.audio.ctc_head.", "multimodal.audio.pool.")
    assert encoder_of("multimodal.audio.pool.weight") is None
    mult = encoder_lr_multipliers(m, cfg)
    assert not any(k.startswith("multimodal.audio.pool.") for k in mult)  # full LR, not 0.1 x 0.5^depth
    assert mult["multimodal.audio.frontend.conv2d1.weight"] == pytest.approx(0.1 * 0.5 ** cfg.multimodal.audio_layers)
    s = EncoderSchedule(cfg)
    opt = build_optimizer(m, cfg)
    for g in opt.param_groups:
        g["lr"] = 1e-2 * g.get("lr_mult", 1.0)
    snap = {k: v.detach().clone() for k, v in m.named_parameters()}
    assert s.apply(m, 0).name == "encoders_frozen"
    opt.zero_grad(set_to_none=True)
    aud, ctc, _ = m.multimodal.encode_audio(torch.randn(16000))
    (aud.pow(2).mean() + ctc.pow(2).mean()).backward()
    opt.step()
    moved = {k for k, v in m.named_parameters() if not torch.equal(v, snap[k])}
    assert {"multimodal.audio.pool.weight", "multimodal.audio.ctc_head.weight", "multimodal.audio_proj.1.weight"} <= moved
    assert not any(k.startswith(("multimodal.audio.layers.", "multimodal.audio.frontend.")) for k in moved)


def test_freeze_counts_from_the_first_media_position():
    cfg = tiny(multimodal={"encoder_freeze_positions": 40, "encoder_lr_mult": 0.2})
    s = EncoderSchedule(cfg, media_start_positions=100)
    assert s.phase(139).vision_frozen and not s.phase(140).vision_frozen
    assert EncoderSchedule(cfg).freeze_until == 40
    assert EncoderSchedule(tiny(multimodal={"encoder_lr_mult": 0.2}), 100).freeze_until == 0  # no freeze set
    with pytest.raises(ValueError, match="media_start_positions"):
        EncoderSchedule(cfg, -1)
    torch.manual_seed(0)
    t = Trainer(M63Omni(cfg), lambda c: synthetic_batch(cfg, c, 2, 16), total_positions=10**6, media_start_positions=64)
    assert [t.train_step()["encoder_phase"] for _ in range(4)] == ["vision_frozen"] * 4  # 0..96 < 104; audio from scratch
    assert t.train_step()["encoder_phase"] == "encoders_training"  # 128 >= 104


@pytest.mark.parametrize("override, message", [
    ({"encoder_freeze_positions": -1}, "encoder_freeze_positions"),
    ({"encoder_lr_mult": 0.0}, "encoder_lr_mult"),
    ({"encoder_layer_decay": 1.5}, "encoder_layer_decay"),
    ({"encoder_freeze_positions": 100, "audio_encoder_freeze_from_positions": 50}, "must come after"),
    ({"encoder_schedule_audio": "pretrained"}, "encoder_schedule_audio"),
])
def test_schedule_options_are_validated(override, message):
    with pytest.raises(ConfigError, match=message):
        tiny(multimodal=override)
