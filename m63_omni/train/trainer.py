"""Single-process reference training loop (blueprint §7, §9, §12).

This loop is the numerical reference for the distributed implementation: same
objective, schedule, router-bias update, gradient clipping, numerics guards,
and checkpoint contents. Data order is a pure function of the data cursor, so
resume reproduces the uninterrupted run exactly on CPU.
"""

from __future__ import annotations

import contextlib
import copy
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import torch

from ..config import M63Config
from ..model.m63 import IGNORE_INDEX, M63Omni
from ..model.sparse_attention import indexer_parameters
from .checkpoint import CheckpointManager, load_checkpoint
from .encoder_schedule import EncoderSchedule, encoder_lr_multipliers
from .monitor import DEFAULT_WINDOW_TOKENS, RouterMonitor, SpikeDetector, check_finite
from .muon import build_muon, no_weight_decay
from .objectives import compute_loss
from .schedule import lr_at


@dataclass
class Batch:
    input_ids: torch.Tensor
    labels: torch.Tensor
    segment_ids: Optional[torch.Tensor] = None
    position_ids: Optional[torch.Tensor] = None
    reset_mask: Optional[torch.Tensor] = None
    modality_ids: Optional[torch.Tensor] = None
    trust_ids: Optional[torch.Tensor] = None  # per-position trust rank (model/trust.py); None = all USER


def as_batch(obj: Any) -> Batch:
    """Accept a :class:`Batch`, a ``data.packing.PackedBatch``, or a dict with the same fields."""
    get = (lambda k: obj.get(k)) if isinstance(obj, dict) else (lambda k: getattr(obj, k, None))
    return Batch(get("input_ids"), get("labels"), get("segment_ids"), get("position_ids"), get("reset_mask"), get("modality_ids"),
                 get("trust_ids"))


def build_optimizer(model: torch.nn.Module, cfg: M63Config) -> torch.optim.Optimizer:
    """AdamW; no weight decay on norms, biases, embeddings, decay parameters, or memory initial state.

    ``training.optimizer: muon`` returns :class:`~m63_omni.train.muon.Muon` instead: Muon for hidden weight
    matrices (per expert, per Q/K/V head), AdamW with these same decay rules for everything else.

    With an encoder schedule (``multimodal.encoder_lr_mult`` / ``encoder_layer_decay``, see
    :mod:`.encoder_schedule`) encoder parameters go to extra groups carrying an ``lr_mult``, for either optimizer.
    """
    mult = encoder_lr_multipliers(model, cfg)
    if cfg.training.optimizer == "muon":
        return build_muon(model, cfg, lr_mult=mult)
    decay, no_decay = [], []
    extra: dict[tuple[float, bool], list] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        nd = no_weight_decay(name, p)  # one rule for both optimizers (train/muon.py)
        if name in mult:
            extra.setdefault((mult[name], nd), []).append(p)
        elif nd:
            no_decay.append(p)
        else:
            decay.append(p)
    t = cfg.training
    groups = [{"params": decay, "weight_decay": t.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    for (m, nd), ps in sorted(extra.items(), key=lambda kv: (-kv[0][0], kv[0][1])):
        groups.append({"params": ps, "weight_decay": 0.0 if nd else t.weight_decay, "lr_mult": m})
    return torch.optim.AdamW(groups, lr=t.peak_lr, betas=tuple(t.betas), eps=t.eps)


def synthetic_batch(cfg: M63Config, cursor: int, batch_size: int, seq_len: int, seed: int = 0,
                    untrusted_fraction: float = 0.15) -> Batch:
    """Deterministic, learnable packed batch (documents of modular arithmetic progressions).

    Each row packs several documents; labels never cross document boundaries and
    RoPE positions restart per document — the same contract as ``data.packing``.
    ``untrusted_fraction`` of the documents (drawn from a separate generator, so the
    token stream does not depend on it) carry UNTRUSTED trust ids, the rest USER, so
    trust-conditioned candidates learn to read rotated spans (docs/RESEARCH_2026-12.md §9).
    """
    g = torch.Generator().manual_seed(seed * 1_000_003 + cursor)
    V = cfg.model.vocab_size - cfg.model.special_tokens
    ids = torch.empty(batch_size, seq_len, dtype=torch.long)
    seg = torch.empty_like(ids)
    pos = torch.empty_like(ids)
    for b in range(batch_size):
        t, d = 0, 0
        while t < seq_len:
            n = int(torch.randint(seq_len // 4, seq_len + 1, (1,), generator=g))
            n = min(n, seq_len - t)
            start = int(torch.randint(0, V, (1,), generator=g))
            step = int(torch.randint(1, 7, (1,), generator=g))
            ids[b, t : t + n] = (start + step * torch.arange(n)) % V
            seg[b, t : t + n] = d
            pos[b, t : t + n] = torch.arange(n)
            t, d = t + n, d + 1
    labels = torch.cat([ids[:, 1:], torch.full((batch_size, 1), IGNORE_INDEX)], dim=1)
    same = torch.cat([seg[:, 1:] == seg[:, :-1], torch.zeros(batch_size, 1, dtype=torch.bool)], dim=1)
    labels = labels.masked_fill(~same, IGNORE_INDEX)
    reset = torch.cat([torch.ones(batch_size, 1, dtype=torch.bool), seg[:, 1:] != seg[:, :-1]], dim=1)
    from ..model.trust import UNTRUSTED_ID, USER_ID

    gt = torch.Generator().manual_seed(seed * 1_000_003 + cursor + 0x7457)
    untrusted_doc = torch.rand(batch_size, int(seg.max()) + 1, generator=gt) < untrusted_fraction
    trust = torch.where(untrusted_doc.gather(1, seg), UNTRUSTED_ID, USER_ID)
    return Batch(ids, labels, seg, pos, reset, None, trust)


def clip_groups(model: torch.nn.Module) -> list[list[torch.nn.Parameter]]:
    """``[non-indexer parameters, QSA indexer parameters]`` of ``model``, for :func:`clip_gradients`."""
    idx = {id(p) for p in indexer_parameters(model)}
    return [[p for p in model.parameters() if id(p) not in idx], [p for p in model.parameters() if id(p) in idx]]


def clip_gradients(groups: list[list[torch.nn.Parameter]], max_norm: float) -> dict[str, float]:
    """Clip gradients by norm, QSA indexers under their own norm (``groups`` from :func:`clip_groups`).

    The indexers train on their own detached KL, so a large indexer gradient (right after dense -> sparse conversion)
    must not shrink the LM update, nor the reverse. Used by :meth:`Trainer.train_step` and the post-SFT readout.
    Returns both norms when there are indexers; without them it is one global clip, as before, and returns ``{}``.
    """
    backbone, indexers = groups
    if not indexers:
        torch.nn.utils.clip_grad_norm_(backbone, max_norm)
        return {}
    return {"backbone_grad_norm": float(torch.nn.utils.clip_grad_norm_(backbone, max_norm)),
            "indexer_grad_norm": float(torch.nn.utils.clip_grad_norm_(indexers, max_norm))}


@dataclass
class TrainState:
    step: int = 0
    positions: int = 0
    cursor: int = 0
    last_step_positions: int = 0  # positions the last step trained (checkpointed: cooldown_branch's default step size)
    history: list[dict] = field(default_factory=list)  # metrics of the steps this trainer ran (not restored on resume)


class Trainer:
    def __init__(
        self,
        model: M63Omni,
        batch_fn: Callable[[int], Any],
        *,
        total_positions: int,
        checkpoints: Optional[CheckpointManager] = None,
        checkpoint_every: int = 0,
        segmented_memory: bool = False,
        autocast: Optional[bool] = None,
        decay_start_positions: Optional[int] = None,
        media_start_positions: int = 0,
        router_window_tokens: Optional[int] = None,
    ) -> None:
        """``decay_start_positions`` (WSD only): hold the plateau until here, then cool down to the floor by
        ``total_positions`` (see :meth:`cooldown_branch`). ``media_start_positions``: where the run's curriculum first
        samples media (``encoder_schedule.first_media_position``), so ``multimodal.encoder_freeze_positions`` counts
        positions that carry media. ``router_window_tokens``: the router monitor's window (dead-expert, overload and
        modality-skew alarms are evaluated once per window); default the monitor's own window
        (:data:`~m63_omni.train.monitor.DEFAULT_WINDOW_TOKENS`), or the whole run when ``total_positions`` is shorter.
        A partial window at the end of a run is evaluated only by ``trainer.monitor.flush()``."""
        self.model = model
        self.cfg = model.cfg
        self.batch_fn = batch_fn
        self.total_positions = total_positions
        # WSD only: hold the plateau until here, then cool down to the floor by total_positions (see cooldown_branch).
        self.decay_start_positions = decay_start_positions
        self.opt = build_optimizer(model, self.cfg)
        self.state = TrainState()
        self.ckpt = checkpoints
        self.checkpoint_every = checkpoint_every
        self.segmented_memory = segmented_memory
        device = next(model.parameters()).device
        self.autocast = (device.type == "cuda" and self.cfg.training.precision == "bf16") if autocast is None else autocast
        if router_window_tokens is None:
            router_window_tokens = max(1, min(DEFAULT_WINDOW_TOKENS, int(total_positions)))
        if router_window_tokens < 1:
            raise ValueError("router_window_tokens must be >= 1")
        self.monitor = RouterMonitor(len(model.moe_blocks), self.cfg.moe.routed_experts, window_tokens=router_window_tokens)
        self.spikes = SpikeDetector()
        self.media_start_positions = media_start_positions
        self.encoder_schedule = (EncoderSchedule(self.cfg, media_start_positions) if EncoderSchedule.active(self.cfg)
                                 else None)
        self._clip_groups = clip_groups(model)  # QSA indexers are clipped under their own norm (clip_gradients)

    def _ctx(self):
        if not self.autocast:
            return contextlib.nullcontext()
        dev = next(self.model.parameters()).device.type
        return torch.autocast(device_type=dev, dtype=torch.bfloat16)

    def loop_passes(self, step: int) -> int:
        """Pass count for ``step``: drawn from ``loop.train_pass_probabilities`` by a step-seeded RNG,
        so a resumed run repeats the same sequence of pass counts."""
        lp = self.cfg.loop
        if not lp.enabled:
            return 1
        if self.cfg.loop_always:
            return lp.max_passes
        rng = random.Random(self.cfg.training.seed * 1_000_003 + step)
        return rng.choices(range(1, lp.max_passes + 1), weights=lp.train_pass_probabilities)[0]

    def train_step(self) -> dict:
        self.model.train()
        batch = as_batch(self.batch_fn(self.state.cursor))
        passes = self.loop_passes(self.state.step)
        lr = self.lr_at(self.state.positions)
        for group in self.opt.param_groups:
            group["lr"] = lr * group.get("lr_mult", 1.0)
        phase = self.encoder_schedule.apply(self.model, self.state.positions) if self.encoder_schedule else None
        t0 = time.perf_counter()
        use_mtp = self.cfg.mtp.enabled
        with self._ctx():
            if self.segmented_memory:
                out = self.model.forward_segmented(batch.input_ids, batch.labels, compute_mtp=use_mtp, loop_passes=passes,
                                                   trust_ids=batch.trust_ids)
            else:
                out = self.model(batch.input_ids, labels=batch.labels, segment_ids=batch.segment_ids,
                                 position_ids=batch.position_ids, reset_mask=batch.reset_mask,
                                 modality_ids=batch.modality_ids, compute_mtp=use_mtp, loop_passes=passes,
                                 trust_ids=batch.trust_ids)
            losses = compute_loss(self.cfg, out)
        self.opt.zero_grad(set_to_none=True)
        losses.total.backward()
        grad_norm = check_finite(losses.total, self.model)
        clip_norms = clip_gradients(self._clip_groups, self.cfg.training.clip_grad_norm)
        self.opt.step()
        self.model.update_router_biases(out.router_stats)  # global-batch load (all-reduced in distributed runs)
        alarms = self.monitor.update([s.detach() for s in out.router_stats])
        n_pos = int(batch.input_ids.numel())
        self.state.step += 1
        self.state.positions += n_pos
        self.state.cursor += 1
        self.state.last_step_positions = n_pos
        metrics = {"step": self.state.step, "positions": self.state.positions, "lr": lr, "grad_norm": grad_norm,
                   "loop_passes": passes, **clip_norms,
                   "tokens_per_s": n_pos / max(time.perf_counter() - t0, 1e-9), **losses.terms,
                   **RouterMonitor.load_summary(out.router_stats)}
        if phase is not None:
            metrics["encoder_phase"] = phase.name
        metrics["loss_spike"] = self.spikes.update(self.state.step, losses.terms["lm"])
        metrics["alarms"] = [a.kind for a in alarms]
        self.state.history.append(metrics)
        if self.ckpt is not None and self.checkpoint_every and self.state.step % self.checkpoint_every == 0:
            self.save()
        return metrics

    def fit(self, steps: int) -> list[dict]:
        return [self.train_step() for _ in range(steps)]

    def lr_at(self, positions: float) -> float:
        return lr_at(positions, self.total_positions, self.cfg.training, decay_start=self.decay_start_positions)

    def snapshot(self) -> dict[str, torch.Tensor]:
        """A detached CPU copy of the model weights and buffers (for checkpoint-merge readouts)."""
        return {k: v.detach().to("cpu", copy=True) for k, v in self.model.state_dict().items()}

    def cooldown_branch(self, steps: int, positions_per_step: Optional[int] = None) -> "Trainer":
        """A copy of this trainer that cools the learning rate down to the floor over the next ``steps`` steps.

        The branch starts from the current weights, optimizer state, counters and data cursor; this trainer is
        left untouched and can keep training in its stable phase (docs/RESEARCH_2026-12.md §3, §5: compare
        candidates only at the end of a decay; decay probes branch off the plateau). ``positions_per_step``
        defaults to the last step's size (``state.last_step_positions``, restored by :meth:`resume`). Needs
        ``schedule: warmup_stable_decay``. The branch writes no checkpoints of its own. A branch taken while the
        warmup is still below the floor holds that learning rate instead of raising it
        (:func:`~m63_omni.train.schedule.lr_at`), so it does not end at the floor.
        """
        if self.cfg.training.schedule != "warmup_stable_decay":
            raise ValueError("a cooldown branch needs schedule: warmup_stable_decay (cosine decays throughout)")
        if steps < 1:
            raise ValueError("cooldown steps must be >= 1")
        if positions_per_step is None:
            if self.state.last_step_positions < 1:  # no step yet (or a checkpoint from before the field existed)
                raise ValueError("pass positions_per_step before the first training step")
            positions_per_step = self.state.last_step_positions
        start = self.state.positions
        model = copy.deepcopy(self.model)
        # The branch optimizer must hold exactly the parameters this one holds, or the state dict below cannot load: an
        # encoder frozen by the schedule since this trainer was built keeps its slots (the branch's own schedule
        # re-freezes it on its first step), and a parameter frozen before it was built (QSA warm-up's
        # freeze_all_but_indexers) gets none. Each parameter's own flag is restored afterwards.
        held = {id(p) for g in self.opt.param_groups for p in g["params"]}
        pairs = list(zip(self.model.parameters(), model.parameters()))
        flags = [q.requires_grad for _, q in pairs]
        for p, q in pairs:
            q.requires_grad_(id(p) in held)
        branch = Trainer(model, self.batch_fn, total_positions=start + steps * positions_per_step,
                         checkpoints=None, segmented_memory=self.segmented_memory, autocast=self.autocast,
                         decay_start_positions=start, media_start_positions=self.media_start_positions,
                         router_window_tokens=self.monitor.window_tokens)
        for (_, q), flag in zip(pairs, flags):
            q.requires_grad_(flag)
        branch.opt.load_state_dict(copy.deepcopy(self.opt.state_dict()))  # no aliasing of moment buffers
        branch.state = copy.deepcopy(self.state)
        branch.monitor = copy.deepcopy(self.monitor)
        branch.spikes = copy.deepcopy(self.spikes)
        return branch

    def save(self) -> list[Path]:
        if self.ckpt is None:
            raise RuntimeError("no checkpoint manager configured")
        return self.ckpt.save(model=self.model, optimizer=self.opt, config_fingerprint=self.cfg.fingerprint(),
                              step=self.state.step, positions=self.state.positions, data_cursor=self.state.cursor,
                              extra={"spikes": list(self.spikes.spikes), "spike_detector": self.spikes.state_dict(),
                                     "router_monitor": self.monitor.state_dict(),
                                     "last_step_positions": self.state.last_step_positions})

    def resume(self, path: str | Path) -> None:
        """Restore weights, optimizer, RNG, counters and the monitors' running state from a checkpoint.

        The loss-spike detector and the router monitor continue where the checkpoint left them, so alarms and spikes
        fire at the same steps as in the uninterrupted run. ``state.history`` (a log of this trainer's own steps) is
        not restored.
        """
        payload = load_checkpoint(path, model=self.model, optimizer=self.opt, config_fingerprint=self.cfg.fingerprint())
        self.state.step = payload["step"]
        self.state.positions = payload["positions"]
        self.state.cursor = payload["data_cursor"]
        extra = payload.get("extra") or {}
        self.state.last_step_positions = int(extra.get("last_step_positions", 0))
        if "spike_detector" in extra:
            self.spikes.load_state_dict(extra["spike_detector"])
        elif "spikes" in extra:  # older checkpoints kept only the spike list
            self.spikes.spikes = [int(s) for s in extra["spikes"]]
        if "router_monitor" in extra:
            self.monitor.load_state_dict(extra["router_monitor"])
