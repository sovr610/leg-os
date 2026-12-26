"""Post-SFT termination gate (endless-generation rate) for the NoPE global-layer ablation.

``docs/RESEARCH_2026-12.md`` §4.4 and Track A §1.6/§1.7: Qwen found NoPE global layers indistinguishable from RoPE
in pre-training but with a "substantially higher rate of endless generation after post-training". Kimi K3,
GLM-5.3 and Nemotron 3 Super ship NoPE globals; Qwen, Ling-3.2 and MiniMax M4 keep RoPE. So ``attention.rotary_dims:
0`` ("NoPE (gated)", roadmap §14 #21) is an ablation that may only be adopted after **this gate passes on both arms
after the same short SFT pass**, scored on the same prompts:

* a generation is **endless** if it reaches ``max_new_tokens`` without emitting the stop token;
* it **loops** if its tail is at least ``min_repeats`` copies of one short pattern (a degenerate repetition);
* the gate is paired and one-sided: ``pass`` when the upper 95% bootstrap bound of (candidate - control) endless
  rate is below ``margin``; ``fail`` when the point estimate is above it or the candidate's absolute endless rate
  exceeds ``max_endless_rate``; otherwise ``inconclusive`` (more prompts needed). Only ``pass`` passes.

Pre-training loss cannot show this failure, so the tournament marks NoPE candidates as pending this gate
(:func:`required_post_sft_gates`) and never lists them as winners on loss alone. Generations can come from any
serving stack (:func:`termination_stats` takes token lists); :func:`greedy_generations` produces them from a
reference model for small-scale smoke runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import torch

from ..config import M63Config
from .harness import paired_bootstrap_diff

POST_SFT_TERMINATION = "post_sft_termination"


def required_post_sft_gates(cfg: M63Config) -> list[str]:
    """Gates a config must pass after SFT before it can be adopted (pre-training metrics cannot decide them)."""
    return [POST_SFT_TERMINATION] if cfg.attention.rotary_dims == 0 else []


def is_looping(tokens: Sequence[int], *, max_period: int = 32, min_repeats: int = 4) -> bool:
    """True if the sequence ends with ``min_repeats`` or more back-to-back copies of a pattern of length <= max_period."""
    t = list(tokens)
    for p in range(1, max_period + 1):
        span = p * min_repeats
        if span > len(t):
            break
        tail = t[-span:]
        if all(tail[i] == tail[i % p] for i in range(span)):
            return True
    return False


@dataclass
class TerminationStats:
    endless: list[bool]  # per prompt: hit max_new_tokens without the stop token
    looping: list[bool]  # per prompt: degenerate repetition at the tail
    lengths: list[int]

    @property
    def n(self) -> int:
        return len(self.endless)

    @property
    def endless_rate(self) -> float:
        return sum(self.endless) / max(self.n, 1)

    @property
    def loop_rate(self) -> float:
        return sum(self.looping) / max(self.n, 1)

    @property
    def mean_length(self) -> float:
        return sum(self.lengths) / max(self.n, 1)


def termination_stats(generations: Sequence[Sequence[int]], *, eos_id: int, max_new_tokens: int,
                      max_period: int = 32, min_repeats: int = 4) -> TerminationStats:
    """Score generated continuations (prompt excluded). A continuation stops at its first ``eos_id``."""
    endless, looping, lengths = [], [], []
    for g in generations:
        g = list(g)
        if len(g) > max_new_tokens:
            raise ValueError(f"a generation has {len(g)} tokens, more than max_new_tokens={max_new_tokens}")
        stop = g.index(eos_id) if eos_id in g else None
        body = g if stop is None else g[:stop]
        endless.append(stop is None and len(g) == max_new_tokens)
        looping.append(is_looping(body, max_period=max_period, min_repeats=min_repeats))
        lengths.append(len(body))
    return TerminationStats(endless, looping, lengths)


@torch.no_grad()
def greedy_generations(model, prompts: Sequence[Sequence[int]], *, eos_id: int, max_new_tokens: int) -> list[list[int]]:
    """Greedy continuations from a reference model (stops at ``eos_id``); for smoke runs, not release evidence."""
    model.eval()
    dev = next(model.parameters()).device
    outs = []
    for p in prompts:
        out = model.prefill(torch.tensor([list(p)], device=dev))
        cache, gen = out.cache, []
        tok = out.logits[0, -1].argmax()
        while True:
            gen.append(int(tok))
            if int(tok) == eos_id or len(gen) >= max_new_tokens:
                break
            o = model.step(tok.view(1, 1), cache)
            cache, tok = o.cache, o.logits[0, -1].argmax()
        outs.append(gen)
    return outs


@dataclass
class TerminationVerdict:
    verdict: str  # "pass" | "fail" | "inconclusive"
    endless_rate_candidate: float
    endless_rate_control: float
    diff: float
    diff_upper: float
    loop_rate_candidate: float
    loop_rate_control: float
    reasons: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.verdict == "pass"


@dataclass(frozen=True)
class TerminationGate:
    """Paired non-inferiority on the endless-generation rate (a proposal to confirm at the pilot)."""

    margin: float = 0.02  # candidate may be at most 2 points worse than the RoPE control
    max_endless_rate: float = 0.05  # and never above 5% in absolute terms
    min_prompts: int = 200

    def evaluate(self, candidate: TerminationStats, control: TerminationStats, *, seed: int = 0,
                 n_boot: int = 2000) -> TerminationVerdict:
        if candidate.n != control.n:
            raise ValueError("the termination gate is paired: score both arms on the same prompts")
        if candidate.n == 0:
            raise ValueError("no generations")
        diff, _, hi = paired_bootstrap_diff([float(e) for e in candidate.endless], [float(e) for e in control.endless],
                                            alpha=0.10, n_boot=n_boot, seed=seed)  # 90% two-sided = 95% one-sided upper
        reasons = []
        if candidate.endless_rate > self.max_endless_rate:
            reasons.append(f"endless rate {candidate.endless_rate:.1%} > {self.max_endless_rate:.0%}")
        if diff > self.margin:
            reasons.append(f"endless rate +{diff:.1%} vs control > {self.margin:.0%}")
        if reasons:
            verdict = "fail"
        elif hi <= self.margin and candidate.n >= self.min_prompts:
            verdict = "pass"
        else:
            verdict = "inconclusive"
            if candidate.n < self.min_prompts:
                reasons.append(f"{candidate.n} prompts < {self.min_prompts}")
            if hi > self.margin:
                reasons.append(f"upper bound +{hi:.1%} > {self.margin:.0%}")
        return TerminationVerdict(verdict, candidate.endless_rate, control.endless_rate, diff, hi,
                                  candidate.loop_rate, control.loop_rate, reasons)


def gate_nope_candidate(cfg: M63Config, candidate: TerminationStats, control: TerminationStats,
                        gate: Optional[TerminationGate] = None) -> TerminationVerdict:
    """Evaluate the gate for a config that needs it (raises for one that does not, to avoid a vacuous pass)."""
    if POST_SFT_TERMINATION not in required_post_sft_gates(cfg):
        raise ValueError("this config does not need the post-SFT termination gate (RoPE global layers)")
    return (gate or TerminationGate()).evaluate(candidate, control)
