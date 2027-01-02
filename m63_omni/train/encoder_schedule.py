"""Stage-wise encoder freezing and encoder learning rates (``docs/RESEARCH_2026-12.md`` §6, Track E F11).

M63 trains its backbone from scratch next to pretrained encoders (PE-L/14 vision, optionally AuT audio). A
random backbone pushes noisy gradients into pretrained features, so peers freeze the towers first and train
only the adapters (Qwen3-Omni stage S1; Nemotron 3 Nano Omni's projector warm-ups), then unfreeze at a lower
learning rate, and Nemotron freezes the audio encoder again for its long-context stage. The schedule:

* the first ``encoder_freeze_positions`` positions *after media first appears* (``media_start_positions``;
  a text-only warm-up such as the default Stage A's 0.35T holds no media and does not count, see
  :func:`first_media_position`): the ViT (``multimodal.vision``) and a pretrained audio encoder
  (``multimodal.audio``) are frozen; projectors, resampler, temporal aggregator and the backbone train;
* afterwards the towers train with LR x ``encoder_lr_mult`` (research: 0.1-0.2) and a layer-wise decay
  ``encoder_layer_decay`` (the top layer gets the full encoder LR, each layer below x decay, the patch or
  mel front end the most decayed);
* positions ``>= audio_encoder_freeze_from_positions`` (absolute, when > 0): the audio encoder is frozen
  again (research: Stages C-D, i.e. from 4.25T positions under the default curriculum). It must come after the
  early freeze ends (``media_start + encoder_freeze_positions``), or :class:`EncoderSchedule` raises; config
  validation, which does not know the media start, only checks it against ``encoder_freeze_positions``.

The warm-up (freeze, LR multiplier, layer decay) protects *pretrained* features, so the audio tower takes
part only when it is pretrained: ``encoder_schedule_audio: auto`` (default) includes it when ``audio_init``
loads weights and leaves a from-scratch tower (``audio_init: none``) training with the backbone at the full
LR; ``on`` / ``off`` force the choice. The late audio freeze is a stage decision and applies either way. The
vision tower is always scheduled: the freeze assumes PE-L/14 weights are loaded (the repository has no PE
loader yet). Parameters no init path loads stay trainable at the full LR in every phase
(:data:`ALWAYS_TRAINED`: M63's byte-level CTC head and the learned 2x pool of the AuT front end).

Everything is a pure function of the cumulative training positions, so a resumed run re-derives the same
phase. Frozen parameters get ``requires_grad = False``: their weights, gradients and AdamW moments do not
move and their backward pass is skipped. The trainer's hook is :meth:`EncoderSchedule.apply`, and
:func:`encoder_lr_multipliers` puts encoder parameters in their own optimizer groups (``lr_mult``).
With every option at its default the schedule is inactive and the trainer behaves exactly as before.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch

from ..config import M63Config

__all__ = ["VISION_PREFIX", "AUDIO_PREFIX", "ALWAYS_TRAINED", "EncoderPhase", "EncoderSchedule",
           "encoder_lr_multipliers", "encoder_of", "audio_scheduled", "first_media_position"]

VISION_PREFIX = "multimodal.vision."
AUDIO_PREFIX = "multimodal.audio."
#: Parameters inside the encoders that no pretrained checkpoint provides (M63's own CTC head, the learned 2x
#: pool after the AuT front end: ``aut_init.AuTLoadReport.fresh``); they train at the full LR whatever the phase.
ALWAYS_TRAINED = ("multimodal.audio.ctc_head.", "multimodal.audio.pool.")


def encoder_of(name: str) -> Optional[str]:
    """``"vision"``, ``"audio"`` or ``None`` (not a frozen-able encoder parameter)."""
    if name.startswith(ALWAYS_TRAINED):
        return None
    if name.startswith(VISION_PREFIX):
        return "vision"
    if name.startswith(AUDIO_PREFIX):
        return "audio"
    return None


def audio_scheduled(cfg: M63Config) -> bool:
    """Whether the audio tower takes part in the warm-up (early freeze, ``encoder_lr_mult``, layer decay)."""
    mode = cfg.multimodal.encoder_schedule_audio
    return mode == "on" or (mode == "auto" and cfg.multimodal.audio_init != "none")


def first_media_position(stages: Optional[Sequence] = None) -> int:
    """Cumulative positions before the curriculum first samples any media (``data.mixture`` stages).

    The default curriculum opens Stage A with a 0.35T text-only warm-up, so media starts at 0.35T; the
    blueprint table (``BLUEPRINT_STAGES``) has media from step 0. Pass the result to :class:`EncoderSchedule`
    (``Trainer(media_start_positions=...)``) so the encoder freeze covers positions that carry media.
    """
    if stages is None:
        from ..data.mixture import STAGES

        stages = STAGES
    start = 0
    for st in stages:
        warm = min(int(getattr(st, "warmup_positions", 0)), int(st.positions))
        segments = ((warm, getattr(st, "warmup_percent", {})), (int(st.positions) - warm, st.sampling_percent))
        for positions, percent in segments:
            if positions and any(v > 0 for k, v in percent.items() if k != "text_code"):
                return start
            start += positions
    return start


def _layer_depth(name: str, prefix: str, n_layers: int) -> int:
    """Distance from the top of the encoder: ``ln_post`` 0, last layer 0, ..., the front end ``n_layers``."""
    rest = name[len(prefix):]
    if rest.startswith("layers."):
        return n_layers - 1 - int(rest.split(".")[1])
    if rest.startswith("ln_post."):
        return 0
    return n_layers  # patch embed, positions, mel front end, convolutions


def encoder_lr_multipliers(model: torch.nn.Module, cfg: M63Config) -> dict[str, float]:
    """LR multiplier per encoder parameter name; ``{}`` when the schedule is inactive (one optimizer group pair).

    A from-scratch audio tower (see :func:`audio_scheduled`) and :data:`ALWAYS_TRAINED` parameters get no entry:
    they train at the backbone LR.
    """
    if not EncoderSchedule.active(cfg):
        return {}
    mm = cfg.multimodal
    with_audio = audio_scheduled(cfg)
    out: dict[str, float] = {}
    for name, _ in model.named_parameters():
        enc = encoder_of(name)
        if enc is None or (enc == "audio" and not with_audio):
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
    """The freeze/unfreeze schedule of one config (see the module docstring).

    ``media_start_positions`` is where the run's curriculum first samples media (:func:`first_media_position`;
    0 for a run with media from step 0): the early freeze covers ``[0, media_start + encoder_freeze_positions)``.
    A late audio freeze (``audio_encoder_freeze_from_positions`` > 0) inside that range is a ``ValueError``.
    """

    def __init__(self, cfg: M63Config, media_start_positions: int = 0) -> None:
        if media_start_positions < 0:
            raise ValueError("media_start_positions must be >= 0")
        self.cfg = cfg
        mm = cfg.multimodal
        self.media_start = int(media_start_positions)
        self.freeze_until = self.media_start + mm.encoder_freeze_positions if mm.encoder_freeze_positions > 0 else 0
        self.audio_freeze_from = mm.audio_encoder_freeze_from_positions
        self.audio_warmup = audio_scheduled(cfg)
        # config validation can only compare the late freeze with the media-relative encoder_freeze_positions; on the
        # absolute timeline the early freeze ends at media_start + encoder_freeze_positions, and a late freeze from
        # before then would leave a pretrained audio tower frozen for the whole run
        if 0 < self.audio_freeze_from <= self.freeze_until:
            raise ValueError(f"multimodal.audio_encoder_freeze_from_positions={self.audio_freeze_from} (absolute) must "
                             f"come after the early encoder freeze, which ends at {self.freeze_until} (first media "
                             f"position {self.media_start} + encoder_freeze_positions {mm.encoder_freeze_positions})")

    @staticmethod
    def active(cfg: M63Config) -> bool:
        mm = cfg.multimodal
        return mm.enabled and (mm.encoder_freeze_positions > 0 or mm.audio_encoder_freeze_from_positions > 0
                               or mm.encoder_lr_mult != 1.0 or mm.encoder_layer_decay != 1.0)

    def phase(self, positions: int) -> EncoderPhase:
        early = positions < self.freeze_until
        late_audio = 0 < self.audio_freeze_from <= positions
        return EncoderPhase(vision_frozen=early, audio_frozen=(early and self.audio_warmup) or late_audio)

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
