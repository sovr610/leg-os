"""Learning-rate and batch-size schedules (blueprint §9; docs/RESEARCH_2026-12.md §5).

Warmup–stable–decay (WSD) allows intermediate evaluation and continuation:
linear warmup over ``warmup_positions``, a constant plateau, then a decay
to ``min_lr_ratio * peak`` over the final ``decay_fraction`` of the stage.
The decay shape is ``linear`` (blueprint) or ``minus_sqrt``
(``lr = peak + (floor - peak) * sqrt(f)`` for decay progress ``f``; Hägele et
al. 2024, Nemotron 3 Super over the final 20%), which drops quickly at first
and flattens near the floor.

``schedule: cosine`` is the control arm the research asks for (Kimi K3 found
cosine ahead of WSD once each had its own tuned LR and batch): the same warmup,
then a half-cosine from peak to floor over the rest of the stage.

A *cooldown branch* (``decay_start`` passed explicitly) decays from the
learning rate reached at ``decay_start`` to the floor by ``total_positions``.
It is how a stable-phase checkpoint is turned into an end-of-decay readout
without restarting the run (the tournament compares candidates only there).
A cooldown never raises the learning rate: if the warmup has not reached the
floor by ``decay_start``, the branch holds the rate reached there, and the run
does not end at the floor (so it is not an end-of-decay readout).
A step's learning rate is set at its start, so a decay's first step trains at
the rate the decay starts from: a k-step cooldown lowers k - 1 steps
(:func:`lowered_steps`), and the tournament's end-of-decay readout needs 2.

``decay_fraction`` keeps its blueprint default of 0.1 whatever the shape, so
``configs/full.yaml`` is unchanged. The research's schedule is a minus-sqrt
decay over the final 20%: set ``decay_shape: minus_sqrt`` together with
``decay_fraction: 0.2`` (as ``configs/recommended.yaml`` does).

Global batch size ramps linearly from 2M to 8M positions.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

from ..config import TrainingConfig


def decay_progress_shape(frac: float, shape: str) -> float:
    """Fraction of the way from peak to floor after decay progress ``frac`` in [0, 1]."""
    if shape == "linear":
        return frac
    if shape == "minus_sqrt":
        return math.sqrt(frac)
    raise ValueError(f"unknown decay shape {shape!r}")


def wsd_decay_start(total_positions: float, cfg: TrainingConfig) -> float:
    """Where a WSD run's decay starts: ``total_positions * (1 - decay_fraction)``.

    Float rounding can put a start that lies on a whole position a few ulps off it (320 x (1 - 0.8) gives
    63.99999999999999); such a start is snapped to the whole position, so a decay that starts on a step boundary
    trains its first step at the peak whatever its shape. A start with a real fractional part is kept.
    """
    start = total_positions * (1.0 - cfg.decay_fraction)
    whole = round(start)
    if whole != start and abs(start - whole) <= 4 * (math.ulp(total_positions) + math.ulp(start)):
        return float(whole)
    return start


def wsd_lr(positions: float, total_positions: float, cfg: TrainingConfig, peak_lr: float | None = None) -> float:
    peak = cfg.peak_lr if peak_lr is None else peak_lr
    floor = peak * cfg.min_lr_ratio
    if positions < cfg.warmup_positions:
        return peak * (positions + 1) / cfg.warmup_positions
    decay_start = wsd_decay_start(total_positions, cfg)
    if positions < decay_start:
        return peak
    frac = min(1.0, (positions - decay_start) / max(total_positions - decay_start, 1.0))
    return peak + (floor - peak) * decay_progress_shape(frac, cfg.decay_shape)


def cosine_lr(positions: float, total_positions: float, cfg: TrainingConfig, peak_lr: float | None = None) -> float:
    """Linear warmup, then a half-cosine from peak to ``min_lr_ratio * peak`` at ``total_positions``."""
    peak = cfg.peak_lr if peak_lr is None else peak_lr
    floor = peak * cfg.min_lr_ratio
    if positions < cfg.warmup_positions:
        return peak * (positions + 1) / cfg.warmup_positions
    frac = min(1.0, (positions - cfg.warmup_positions) / max(total_positions - cfg.warmup_positions, 1.0))
    return floor + (peak - floor) * 0.5 * (1.0 + math.cos(math.pi * frac))


def lr_at(positions: float, total_positions: float, cfg: TrainingConfig, *, peak_lr: float | None = None,
          decay_start: Optional[float] = None) -> float:
    """Learning rate under ``cfg.schedule``.

    ``decay_start`` (WSD only) overrides ``decay_fraction``: the plateau lasts until ``decay_start`` and a
    cooldown of ``cfg.decay_shape`` runs from the learning rate reached there (the peak, unless the warmup is
    longer than the plateau) to the floor at ``total_positions``. If the rate reached at ``decay_start`` is
    already below the floor (a cooldown starting early in the warmup), it is held there: a cooldown never raises
    the learning rate. Without ``decay_start`` this is :func:`wsd_lr` or :func:`cosine_lr`, unchanged.
    """
    if cfg.schedule == "cosine":
        if decay_start is not None:
            raise ValueError("a cooldown branch (decay_start) needs schedule: warmup_stable_decay; cosine decays throughout")
        return cosine_lr(positions, total_positions, cfg, peak_lr)
    if decay_start is None:
        return wsd_lr(positions, total_positions, cfg, peak_lr)
    peak = cfg.peak_lr if peak_lr is None else peak_lr
    floor = peak * cfg.min_lr_ratio

    def warm(p: float) -> float:
        return peak * min(1.0, (p + 1) / cfg.warmup_positions) if cfg.warmup_positions > 0 else peak

    if positions < decay_start:
        return warm(positions)
    start = warm(decay_start)
    end = min(floor, start)  # never rise towards the floor from below it
    frac = min(1.0, (positions - decay_start) / max(total_positions - decay_start, 1.0))
    return start + (end - start) * decay_progress_shape(frac, cfg.decay_shape)


def decay_begins(total_positions: float, cfg: TrainingConfig, *, decay_start: Optional[float] = None) -> float:
    """First position at which :func:`lr_at` follows the decay rather than the warmup or the plateau.

    A step's learning rate is set at its start, so a step taken there trains at the rate the decay starts from: a
    k-step decay trains at progress 0, 1/k, ..., (k-1)/k and reaches the floor only after its last step.
    """
    if cfg.schedule == "cosine":
        return cfg.warmup_positions
    if decay_start is not None:
        return decay_start
    return max(cfg.warmup_positions, wsd_decay_start(total_positions, cfg))


def decay_start_lr(total_positions: float, cfg: TrainingConfig, *, peak_lr: float | None = None,
                   decay_start: Optional[float] = None) -> float:
    """The learning rate the decay starts from (decay progress 0).

    That is the peak for WSD and cosine, and for a cooldown branch the rate reached at ``decay_start`` (below the
    peak when the warmup outlasts the plateau). It is computed by the expression :func:`lr_at` evaluates at
    progress 0, so a step taken exactly there compares equal to it.
    """
    if cfg.schedule == "cosine":
        return cosine_lr(cfg.warmup_positions, total_positions, cfg, peak_lr)
    if decay_start is not None:
        return lr_at(decay_start, total_positions, cfg, peak_lr=peak_lr, decay_start=decay_start)
    return cfg.peak_lr if peak_lr is None else peak_lr


def lowered_steps(step_starts: Sequence[float], total_positions: float, cfg: TrainingConfig, *,
                  peak_lr: float | None = None, decay_start: Optional[float] = None) -> list[bool]:
    """For steps starting at ``step_starts``: whether each trained in the decay at a rate below the one it starts from.

    A step's learning rate is set at its start, so a decay that begins on a step boundary trains its first step at the
    starting rate (:func:`decay_start_lr`): a k-step cooldown lowers k - 1 of its steps. A decay window that begins
    inside a step lowers every step in it, and so does a WSD window that overlaps the warmup. Steps in the warmup
    or on the plateau are never counted, nor is any step of a decay that cannot go lower (a cooldown held below
    the floor, or ``min_lr_ratio`` 1). The proxy tournament compares candidates at the end of a decay only when at
    least 2 trained steps were lowered.
    """
    begins = decay_begins(total_positions, cfg, decay_start=decay_start)
    start = decay_start_lr(total_positions, cfg, peak_lr=peak_lr, decay_start=decay_start)
    return [p >= begins and lr_at(p, total_positions, cfg, peak_lr=peak_lr, decay_start=decay_start) < start
            for p in step_starts]


def batch_tokens(positions: float, cfg: TrainingConfig) -> int:
    """Global batch size in positions, rounded down to a multiple of ``seq_len``."""
    start, end = cfg.batch_ramp_start_tokens, cfg.global_batch_tokens
    frac = min(1.0, positions / max(cfg.batch_ramp_positions, 1))
    tokens = start + (end - start) * frac
    return max(cfg.seq_len, int(tokens) // cfg.seq_len * cfg.seq_len)


# Long-context stages use a lower peak (§9): 2e-5 .. 5e-5.
LONG_CONTEXT_PEAK_RANGE = (2e-5, 5e-5)
