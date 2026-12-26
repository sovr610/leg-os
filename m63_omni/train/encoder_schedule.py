"""Stage-wise encoder freezing and encoder learning rates (``docs/RESEARCH_2026-12.md`` §6, Track E F11).

M63 trains its backbone from scratch next to pretrained encoders (PE-L/14 vision, optionally AuT audio). A
random backbone pushes noisy gradients into pretrained features, so peers freeze the towers first and train
only the adapters (Qwen3-Omni stage S1; Nemotron 3 Nano Omni's projector warm-ups), then unfreeze at a lower
learning rate, and Nemotron freezes the audio encoder again for its long-context stage. The schedule:

* positions ``< encoder_freeze_positions``: the ViT (``multimodal.vision``) and the audio encoder
  (``multimodal.audio`` except M63's own byte-level CTC head) are frozen; projectors, resampler, temporal
  aggregator and the backbone train;
* afterwards both towers train with LR x ``encoder_lr_mult`` (research: 0.1-0.2) and a layer-wise decay
  ``encoder_layer_decay`` (the top layer gets the full encoder LR, each layer below x decay, the patch or
  mel front end the most decayed);
* positions ``>= audio_encoder_freeze_from_positions`` (when > 0): the audio encoder is frozen again
  (research: Stages C-D, i.e. from 4.25T positions under the default curriculum).

Everything is a pure function of the cumulative training positions, so a resumed run re-derives the same
phase. Frozen parameters get ``requires_grad = False``: their weights, gradients and AdamW moments do not
move and their backward pass is skipped. The trainer's hook is :meth:`EncoderSchedule.apply`, and
:func:`encoder_lr_multipliers` puts encoder parameters in their own optimizer groups (``lr_mult``).
With every option at its default the schedule is inactive and the trainer behaves exactly as before.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from ..config import M63Config

__all__ = ["VISION_PREFIX", "AUDIO_PREFIX", "ALWAYS_TRAINED", "EncoderPhase", "EncoderSchedule",
           "encoder_lr_multipliers", "encoder_of"]

VISION_PREFIX = "multimodal.vision."
AUDIO_PREFIX = "multimodal.audio."
#: Parameters inside the encoders that are M63's own heads and keep training whatever the phase.
ALWAYS_TRAINED = ("multimodal.audio.ctc_head.",)


def encoder_of(name: str) -> Optional[str]:
    """``"vision"``, ``"audio"`` or ``None`` (not a frozen-able encoder parameter)."""
    if name.startswith(ALWAYS_TRAINED):
        return None
    if name.startswith(VISION_PREFIX):
        return "vision"
    if name.startswith(AUDIO_PREFIX):
        return "audio"
    return None


def _layer_depth(name: str, prefix: str, n_layers: int) -> int:
    """Distance from the top of the encoder: ``ln_post`` 0, last layer 0, ..., the front end ``n_layers``."""
    rest = name[len(prefix):]
    if rest.startswith("layers."):
        return n_layers - 1 - int(rest.split(".")[1])
    if rest.startswith("ln_post."):
        return 0
    return n_layers  # patch embed, positions, mel front end, convolutions, pool


def encoder_lr_multipliers(model: torch.nn.Module, cfg: M63Config) -> dict[str, float]:
    """LR multiplier per encoder parameter name; ``{}`` when the schedule is inactive (one optimizer group pair)."""
    if not EncoderSchedule.active(cfg):
        return {}
    mm = cfg.multimodal
    out: dict[str, float] = {}
    for name, _ in model.named_parameters():
        enc = encoder_of(name)
        if enc is None:
            continue
        prefix, n = (VISION_PREFIX, mm.vision_layers) if enc == "vision" else (AUDIO_PREFIX, mm.audio_layers)
        out[name] = mm.encoder_lr_mult * mm.encoder_layer_decay ** _layer_depth(name, prefix, n)
    return out


@dataclass(frozen=True)
class EncoderPhase:
    vision_frozen: bool
    audio_frozen: bool

    @property
    def name(self) -> str:
        if self.vision_frozen and self.audio_frozen:
            return "encoders_frozen"
        if self.audio_frozen:
            return "audio_frozen"
        if self.vision_frozen:
            return "vision_frozen"
        return "encoders_training"


class EncoderSchedule:
    """The freeze/unfreeze schedule of one config (see the module docstring)."""

    def __init__(self, cfg: M63Config) -> None:
        self.cfg = cfg
        mm = cfg.multimodal
        self.freeze_until = mm.encoder_freeze_positions
        self.audio_freeze_from = mm.audio_encoder_freeze_from_positions

    @staticmethod
    def active(cfg: M63Config) -> bool:
        mm = cfg.multimodal
        return mm.enabled and (mm.encoder_freeze_positions > 0 or mm.audio_encoder_freeze_from_positions > 0
                               or mm.encoder_lr_mult != 1.0 or mm.encoder_layer_decay != 1.0)

    def phase(self, positions: int) -> EncoderPhase:
        early = positions < self.freeze_until
        late_audio = 0 < self.audio_freeze_from <= positions
        return EncoderPhase(vision_frozen=early, audio_frozen=early or late_audio)

    def apply(self, model: torch.nn.Module, positions: int) -> EncoderPhase:
        """Set ``requires_grad`` on encoder parameters for the phase at ``positions``; returns the phase."""
        ph = self.phase(positions)
        frozen = {"vision": ph.vision_frozen, "audio": ph.audio_frozen}
        for name, p in model.named_parameters():
            enc = encoder_of(name)
            if enc is not None:
                p.requires_grad_(not frozen[enc])
                if frozen[enc]:
                    p.grad = None
        return ph
