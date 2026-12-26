"""Short SFT readout before scoring (docs/RESEARCH_2026-12.md §3, protocol change 3).

Qwen documents architecture changes that looked neutral or positive in
pretraining and failed after post-training; CoT-SFT can destroy hybrid recall
("Attention Amnesia"). The tournament therefore accepts a ``post_sft`` hook: a
callable ``model -> model`` applied to every evaluated checkpoint before its
metrics are computed. :func:`make_sft_readout` builds the standard one.

The readout fine-tunes a *copy* of the model for a fixed number of steps on
(context, target) pairs with the loss on target tokens only (prompt masking),
using the candidate's own optimizer family (``training.optimizer``: the
research asks for comparisons under the main run's optimizer) at a constant
learning rate. Data order is a pure function of ``seed``, so every candidate
sees the same SFT stream. SFT pairs use the BPB item type
(:class:`~m63_omni.eval.bpb.BPBItem`), so one JSONL format serves both.
"""

from __future__ import annotations

import copy
import random
from typing import Callable, Optional, Sequence

import torch

from ..eval.bpb import BPBItem, fit_item
from ..model.m63 import IGNORE_INDEX
from .objectives import compute_loss
from .trainer import Batch, build_optimizer, clip_gradients, clip_groups


def sft_batch(items: Sequence[BPBItem], max_len: int) -> Batch:
    """Right-padded batch with labels on target tokens only."""
    seqs = [fit_item(it, max_len) for it in items]
    T = max(len(ids) for ids, _ in seqs)
    inp = torch.zeros(len(seqs), T, dtype=torch.long)
    labels = torch.full((len(seqs), T), IGNORE_INDEX, dtype=torch.long)
    for b, (ids, start) in enumerate(seqs):
        inp[b, : len(ids)] = torch.tensor(ids)
        labels[b, start - 1 : len(ids) - 1] = torch.tensor(ids[start:])
    return Batch(inp, labels)


def make_sft_readout(items: Sequence[BPBItem], *, steps: int = 20, batch_size: int = 8, lr: Optional[float] = None,
                     lr_scale: float = 0.1, seed: int = 0, max_len: Optional[int] = None) -> Callable:
    """A ``post_sft`` hook: ``steps`` SFT steps on ``items`` at ``lr`` (default ``lr_scale * training.peak_lr``)."""
    if not items:
        raise ValueError("the SFT readout needs at least one (context, target) item")
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch_size must be >= 1")
    items = list(items)

    def readout(model: torch.nn.Module) -> torch.nn.Module:
        m = copy.deepcopy(model)
        cfg = m.cfg
        L = max_len or max(cfg.model.context_targets)
        opt = build_optimizer(m, cfg)
        groups = clip_groups(m)  # QSA indexers under their own norm, as in Trainer.train_step
        step_lr = lr if lr is not None else lr_scale * cfg.training.peak_lr
        for g in opt.param_groups:
            g["lr"] = step_lr * g.get("lr_mult", 1.0)
        order = list(range(len(items)))
        rng = random.Random(seed)
        rng.shuffle(order)
        m.train()
        pos = 0
        for _ in range(steps):
            idx = [order[(pos + j) % len(order)] for j in range(batch_size)]
            pos += batch_size
            b = sft_batch([items[i] for i in idx], L)
            out = m(b.input_ids, labels=b.labels)
            loss = compute_loss(cfg, out).total
            opt.zero_grad(set_to_none=True)
            loss.backward()
            clip_gradients(groups, cfg.training.clip_grad_norm)
            opt.step()
            m.update_router_biases(out.router_stats)
        return m.eval()

    readout.description = (f"SFT readout: {steps} steps x {batch_size} items from {len(items)} pairs, "
                           f"lr {'%.2g' % lr if lr is not None else f'{lr_scale:g} x peak'}")
    return readout
