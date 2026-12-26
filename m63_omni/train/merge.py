"""Checkpoint-merging readouts (docs/RESEARCH_2026-12.md §5; Track B §1.7).

A merge readout averages the weights of the last ``k`` checkpoints instead of
reading the raw final one. Nemotron 3 Super's merges beat raw stable-phase
checkpoints by 2-4 benchmark points and replaced decay probes worth about 16%
of its pretraining FLOPs; *Signal and Noise* found averaging the final
checkpoints raised decision accuracy by 2.4 points.

Weights (oldest checkpoint first, newest last), all summing to 1:

* ``uniform``: ``1/k`` each;
* ``ema``: proportional to ``decay**(k-1-i)``, an exponential moving average
  over the window with its bias removed;
* ``minus_sqrt``: emulates a minus-sqrt cooldown over the window (WSM, Ling
  2025). Merging checkpoints ``theta_i = theta_0 + sum_{j<=i} delta_j`` with
  weights ``w_i`` applies update ``delta_j`` with multiplier
  ``sum_{i>=j} w_i``; uniform weights therefore emulate a linear decay to zero,
  and ``w_i = m(i) - m(i+1)`` with ``m(i) = 1 - sqrt(i / k)`` emulates the
  minus-sqrt shape.

Floating-point tensors are averaged in FP32 and cast back. Integer and boolean
buffers (counters, masks) are not averageable: they must agree across the
window, else the newest checkpoint's value is used and the key is reported.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Optional, Sequence

import torch

MERGE_METHODS = ("uniform", "ema", "minus_sqrt")


def merge_weights(k: int, method: str = "uniform", *, ema_decay: float = 0.9) -> list[float]:
    """Weights for the last ``k`` checkpoints, oldest first."""
    if k < 1:
        raise ValueError("merge window must hold at least one checkpoint")
    if method == "uniform":
        return [1.0 / k] * k
    if method == "ema":
        if not 0.0 < ema_decay < 1.0:
            raise ValueError("ema_decay must be in (0, 1)")
        raw = [ema_decay ** (k - 1 - i) for i in range(k)]
    elif method == "minus_sqrt":
        m = [1.0 - math.sqrt(i / k) for i in range(k + 1)]  # multiplier of the update entering checkpoint i
        raw = [m[i] - m[i + 1] for i in range(k)]
    else:
        raise ValueError(f"merge method must be one of {MERGE_METHODS}")
    total = sum(raw)
    return [w / total for w in raw]


def emulated_lr_multipliers(weights: Sequence[float]) -> list[float]:
    """LR multiplier each update inside the window receives under a merge with ``weights`` (``sum_{i>=j} w_i``)."""
    out, acc = [], 0.0
    for w in reversed(weights):
        acc += w
        out.append(acc)
    return out[::-1]


def merge_state_dicts(state_dicts: Sequence[Mapping[str, torch.Tensor]], weights: Optional[Sequence[float]] = None,
                      *, mismatched: Optional[list[str]] = None) -> dict[str, torch.Tensor]:
    """Weighted average of model state dicts (oldest first). ``weights`` defaults to uniform."""
    if not state_dicts:
        raise ValueError("nothing to merge")
    k = len(state_dicts)
    w = list(weights) if weights is not None else merge_weights(k)
    if len(w) != k:
        raise ValueError(f"{k} state dicts but {len(w)} weights")
    if any(x < 0 for x in w) or abs(sum(w) - 1.0) > 1e-6:
        raise ValueError("merge weights must be non-negative and sum to 1")
    keys = list(state_dicts[-1].keys())
    for sd in state_dicts:
        if set(sd) != set(keys):
            raise ValueError("state dicts come from different architectures (keys differ)")
    out: dict[str, torch.Tensor] = {}
    for key in keys:
        newest = state_dicts[-1][key]
        if any(sd[key].shape != newest.shape for sd in state_dicts):
            raise ValueError(f"{key}: shapes differ across checkpoints")
        if newest.is_floating_point():
            acc = torch.zeros(newest.shape, dtype=torch.float32, device=newest.device)
            for wi, sd in zip(w, state_dicts):
                acc += wi * sd[key].to(device=newest.device, dtype=torch.float32)
            out[key] = acc.to(newest.dtype)
        else:
            if mismatched is not None and any(not torch.equal(sd[key], newest) for sd in state_dicts):
                mismatched.append(key)
            out[key] = newest.clone()
    return out


def merge_checkpoints(paths: Sequence[str | Path], method: str = "uniform", *, ema_decay: float = 0.9,
                      mismatched: Optional[list[str]] = None) -> dict[str, torch.Tensor]:
    """Merge the ``model`` weights of checkpoint files written by :mod:`m63_omni.train.checkpoint` (oldest first).

    Typical use: ``merge_checkpoints(CheckpointManager(dir).milestones()[-k:])`` for a readout over the last
    ``k`` milestones; load the result with ``model.load_state_dict``.
    """
    payloads = [torch.load(Path(p), map_location="cpu", weights_only=False) for p in paths]
    sds = [pl["model"] for pl in payloads]
    if len({pl.get("config_fingerprint") for pl in payloads}) > 1:
        raise ValueError("checkpoints come from different configurations (fingerprints differ)")
    return merge_state_dicts(sds, merge_weights(len(sds), method, ema_decay=ema_decay), mismatched=mismatched)
