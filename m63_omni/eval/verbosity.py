"""Serving gates for precision and engine changes: output length and speculative acceptance (RESEARCH_2026-12.md §11).

**Verbosity gate.** Storing a hybrid's recurrent state in FP16 left Nemotron 3 Super's accuracy flat but made its
completions 37-40% longer (stochastic rounding fixed it). An accuracy gate cannot see that, so every state or
weight quantisation change, and every engine port, must also pass an output-length gate: on the same prompts,
the candidate's median completion length must stay within ±5% of the FP32 reference (Track G G2), per suite
(the action/JSON suite and a long-generation suite). :class:`VerbosityGate` is a paired test:

* ``pass`` when the bootstrap confidence interval of the median-length drift lies inside ±tolerance;
* ``fail`` when the point estimate is outside it (or accuracy dropped by more than ``max_accuracy_drop``), or
  when the candidate returned fewer of the reference items than ``min_coverage`` (default: all of them). An
  engine that times out or truncates exactly on the longest generations must not pass on the survivors;
* ``inconclusive`` otherwise, or with fewer than ``min_items`` prompts: more prompts are needed.

Lengths can come from any engine (:func:`load_samples` reads per-item JSONL); :func:`completion_lengths`
produces them from the reference model, optionally storing the recurrent state at reduced precision after every
step (:func:`round_state_`, round-to-nearest or stochastic rounding) to simulate an engine's state cache.

**Acceptance gate.** After quantisation, MTP drafts must still be accepted: mean acceptance length within 5% of
the BF16 reference, and non-zero (a GPTQ target paired with an unquantised MTP head was reported at 0%
acceptance because the draft weights were silently skipped; Track G G4).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

import numpy as np
import torch

from ..model.cache import GDNLayerState, HybridCache


@dataclass(frozen=True)
class LengthSample:
    """One prompt's completion length in tokens, and whether the completion was correct (if scored)."""

    tokens: int
    correct: Optional[bool] = None
    item_id: Optional[str] = None


@dataclass
class VerbosityResult:
    suite: str
    n: int
    median_reference: float
    median_candidate: float
    drift: float  # median_candidate / median_reference - 1
    ci: tuple[float, float]
    accuracy_reference: Optional[float]
    accuracy_candidate: Optional[float]
    verdict: str  # pass | fail | inconclusive
    reasons: list[str] = field(default_factory=list)
    missing: int = 0  # reference items the candidate did not return

    @property
    def coverage(self) -> float:
        total = self.n + self.missing
        return self.n / total if total else 1.0

    @property
    def equal_accuracy(self) -> Optional[bool]:
        if self.accuracy_reference is None or self.accuracy_candidate is None:
            return None
        return abs(self.accuracy_reference - self.accuracy_candidate) < 1e-12

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class VerbosityGate:
    max_relative_drift: float = 0.05  # |median length drift| allowed (Track G G2: within ±5% of FP32)
    max_accuracy_drop: Optional[float] = 0.02  # absolute accuracy drop allowed alongside; None = not checked
    min_items: int = 20
    confidence: float = 0.95
    bootstrap: int = 2000
    seed: int = 0
    min_coverage: float = 1.0  # share of the reference items the candidate must return

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_coverage <= 1.0:
            raise ValueError("min_coverage must be in [0, 1]")

    def evaluate(self, reference: Sequence[LengthSample], candidate: Sequence[LengthSample], *,
                 suite: str = "default", missing: int = 0) -> VerbosityResult:
        """Paired gate on aligned samples; ``missing`` counts reference items the candidate did not return
        (see :func:`pair_samples`)."""
        if missing < 0:
            raise ValueError("missing must be >= 0")
        if len(reference) != len(candidate):
            raise ValueError("the verbosity gate is paired: reference and candidate need the same prompts")
        ids_r = [s.item_id for s in reference]
        ids_c = [s.item_id for s in candidate]
        if any(i is not None for i in ids_r + ids_c) and ids_r != ids_c:
            raise ValueError("reference and candidate items are not in the same order")
        r = np.array([s.tokens for s in reference], dtype=float)
        c = np.array([s.tokens for s in candidate], dtype=float)
        n = len(r)
        acc_r = _accuracy(reference)
        acc_c = _accuracy(candidate)
        coverage = n / (n + missing) if n + missing else 1.0
        short = (f"candidate returned {n} of {n + missing} reference items (coverage {coverage:.1%} < "
                 f"{self.min_coverage:.1%}); missing items may be the longest generations") if coverage < self.min_coverage else None
        if n == 0:
            verdict = "fail" if short else "inconclusive"
            return VerbosityResult(suite, 0, 0.0, 0.0, 0.0, (0.0, 0.0), acc_r, acc_c, verdict,
                                   [short] if short else ["no items"], missing)
        mr, mc = float(np.median(r)), float(np.median(c))
        drift = _drift(mr, mc)
        rng = np.random.default_rng(self.seed)
        idx = rng.integers(0, n, size=(self.bootstrap, n))
        boots = np.array([_drift(float(np.median(r[i])), float(np.median(c[i]))) for i in idx])
        a = (1 - self.confidence) / 2
        lo, hi = float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a))
        tol = self.max_relative_drift
        eps = 1e-9  # a drift of exactly ±tol (21 vs 20 tokens at 5%) is inside, whatever the float rounding
        reasons: list[str] = []
        if abs(drift) > tol + eps:
            verdict = "fail"
            reasons.append(f"median completion length {mr:g} -> {mc:g} tokens ({drift:+.1%}), outside ±{tol:.0%}")
        elif n < self.min_items:
            verdict = "inconclusive"
            reasons.append(f"{n} items < min_items={self.min_items}")
        elif -tol - eps <= lo and hi <= tol + eps:
            verdict = "pass"
        else:
            verdict = "inconclusive"
            reasons.append(f"{self.confidence:.0%} CI of the drift [{lo:+.1%}, {hi:+.1%}] is not inside ±{tol:.0%}")
        scored_r = sum(s.correct is not None for s in reference)
        scored_c = sum(s.correct is not None for s in candidate)
        if self.max_accuracy_drop is not None and (acc_r is None or acc_c is None) and (scored_r or scored_c):
            # partly scored: the accuracy check cannot run, so the gate cannot pass on length alone
            if verdict == "pass":
                verdict = "inconclusive"
            reasons.append(f"accuracy is scored on {scored_r} reference and {scored_c} candidate items of {n}: the "
                           "accuracy check needs every item scored on both sides")
        if self.max_accuracy_drop is not None and acc_r is not None and acc_c is not None:
            if acc_r - acc_c > self.max_accuracy_drop:
                verdict = "fail"
                reasons.append(f"accuracy {acc_r:.3f} -> {acc_c:.3f} drops more than {self.max_accuracy_drop:.3f}")
            elif abs(acc_r - acc_c) > 1e-12:
                reasons.append(f"accuracy differs ({acc_r:.3f} vs {acc_c:.3f}): lengths are not compared at equal accuracy")
        if short:
            verdict = "fail"
            reasons.append(short)
        elif missing:
            reasons.append(f"candidate is missing {missing} of {n + missing} reference items")
        return VerbosityResult(suite, n, mr, mc, drift, (lo, hi), acc_r, acc_c, verdict, reasons, missing)


def _drift(mr: float, mc: float) -> float:
    if mr == 0:
        return 0.0 if mc == 0 else math.inf
    return mc / mr - 1.0


def _accuracy(samples: Sequence[LengthSample]) -> Optional[float]:
    scored = [s.correct for s in samples if s.correct is not None]
    if not scored or len(scored) != len(samples):
        return None
    return sum(bool(x) for x in scored) / len(scored)


@dataclass
class VerbosityReport:
    results: list[VerbosityResult]

    @property
    def verdict(self) -> str:
        verdicts = {r.verdict for r in self.results}
        if not verdicts:
            return "inconclusive"
        return "fail" if "fail" in verdicts else "inconclusive" if "inconclusive" in verdicts else "pass"

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "results": [r.to_dict() for r in self.results]}

    def to_markdown(self) -> str:
        lines = [f"**Verbosity gate: {self.verdict.upper()}**", "",
                 "| suite | n | missing | median ref | median cand | drift (95% CI) | accuracy ref/cand | verdict |",
                 "|---|---:|---:|---:|---:|---|---|---|"]
        for r in self.results:
            acc = " / ".join("—" if a is None else f"{a:.3f}" for a in (r.accuracy_reference, r.accuracy_candidate))
            lines.append(f"| {r.suite} | {r.n} | {r.missing} | {r.median_reference:g} | {r.median_candidate:g} | "
                         f"{r.drift:+.1%} ({r.ci[0]:+.1%}, {r.ci[1]:+.1%}) | {acc} | {r.verdict} |")
        for r in self.results:
            lines += [f"- {r.suite}: {why}" for why in r.reasons]
        return "\n".join(lines)


def evaluate_verbosity(suites: Mapping[str, "tuple[Sequence[LengthSample], Sequence[LengthSample]] | SamplePairing"],
                       gate: VerbosityGate = VerbosityGate()) -> VerbosityReport:
    """Run the gate on every suite (``name -> (reference, candidate)`` or a :class:`SamplePairing`, whose missing
    items count against coverage); any failure fails the report."""
    results = []
    for name, pair in suites.items():
        if isinstance(pair, SamplePairing):
            results.append(gate.evaluate(pair.reference, pair.candidate, suite=name, missing=len(pair.missing)))
        else:
            ref, cand = pair
            results.append(gate.evaluate(ref, cand, suite=name))
    return VerbosityReport(results)


def load_samples(path: str | Path) -> dict[str, list[LengthSample]]:
    """Read per-item lengths from JSONL: ``{"suite": ..., "id": ..., "completion_tokens": int, "correct": bool?}``.

    Items keep file order within each suite; pair reference and candidate files by ``id``.
    """
    out: dict[str, list[LengthSample]] = {}
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        tokens = rec.get("completion_tokens")
        if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens < 0:
            raise ValueError(f"{path}:{n}: completion_tokens must be a non-negative integer")
        correct = rec.get("correct")
        if correct is not None and not isinstance(correct, bool):
            raise ValueError(f"{path}:{n}: correct must be true, false or absent")
        out.setdefault(str(rec.get("suite", "default")), []).append(
            LengthSample(tokens, correct, None if rec.get("id") is None else str(rec["id"])))
    return out


@dataclass(frozen=True)
class SamplePairing:
    """Reference and candidate samples aligned on ``item_id``, with what could not be paired."""

    reference: list[LengthSample]
    candidate: list[LengthSample]
    missing: list[str]  # reference IDs the candidate did not return
    extra: list[str]  # candidate IDs absent from the reference

    @property
    def coverage(self) -> float:
        total = len(self.reference) + len(self.missing)
        return len(self.reference) / total if total else 1.0


def pair_samples(reference: Sequence[LengthSample], candidate: Sequence[LengthSample]) -> SamplePairing:
    """Align two sample lists on ``item_id``, keeping count of unmatched items (they are not silently dropped).

    Raises ``ValueError`` when an item has no ID or an ID repeats on either side (one would overwrite another)."""
    for side, samples in (("reference", reference), ("candidate", candidate)):
        ids = [s.item_id for s in samples]
        if any(i is None for i in ids):
            raise ValueError(f"every {side} item needs an id to pair by id")
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            raise ValueError(f"duplicate {side} item ids: {dup[:5]}")
    by = {s.item_id: s for s in candidate}
    ref = [s for s in reference if s.item_id in by]
    ref_ids = {s.item_id for s in reference}
    return SamplePairing(ref, [by[s.item_id] for s in ref], [str(s.item_id) for s in reference if s.item_id not in by],
                         [str(s.item_id) for s in candidate if s.item_id not in ref_ids])


def pair_by_id(reference: Sequence[LengthSample], candidate: Sequence[LengthSample]
               ) -> tuple[list[LengthSample], list[LengthSample]]:
    """Align two sample lists on ``item_id``; unmatched items are dropped (use :func:`pair_samples` to count them,
    as the gate does). Raises ``ValueError`` on missing or duplicate IDs."""
    p = pair_samples(reference, candidate)
    return p.reference, p.candidate


# ============================================================ state precision
def round_to(x: torch.Tensor, dtype: torch.dtype, *, stochastic: bool = False,
             generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """``x`` rounded to ``dtype`` precision (returned in ``x``'s dtype): nearest-even, or stochastic rounding.

    Stochastic rounding picks the neighbouring representable value on the far side with probability equal to
    the distance to it over the gap, so the rounding error is zero in expectation (Nemotron 3 Super's fix)."""
    y = x.to(dtype)
    if not stochastic:
        return y.to(x.dtype)
    yf = y.to(x.dtype)
    toward = torch.where(yf > x, torch.full_like(y, -math.inf), torch.full_like(y, math.inf))
    other = torch.nextafter(y, toward).to(x.dtype)
    gap = (other - yf).abs()
    p = torch.where(gap > 0, (x - yf).abs() / gap.clamp(min=torch.finfo(x.dtype).tiny), torch.zeros_like(x))
    u = torch.rand(x.shape, generator=generator, dtype=x.dtype, device=x.device)
    out = torch.where((u < p) & torch.isfinite(other), other, yf)
    return torch.where(torch.isfinite(x), out, x)


def round_state_(cache: HybridCache, dtype: torch.dtype, *, stochastic: bool = False,
                 generator: Optional[torch.Generator] = None, include_conv: bool = False) -> HybridCache:
    """Store every recurrent (GDN/KDA) state at ``dtype`` precision, in place; computation stays FP32."""
    for i, s in enumerate(cache.layers):
        if isinstance(s, GDNLayerState):
            rec = round_to(s.recurrent, dtype, stochastic=stochastic, generator=generator)
            conv = round_to(s.conv, dtype, stochastic=stochastic, generator=generator) if include_conv else s.conv
            cache.layers[i] = GDNLayerState(conv, rec)
    return cache


@torch.no_grad()
def completion_lengths(model, prompts: Sequence[Sequence[int]], *, max_new_tokens: int, eos_id: Optional[int] = None,
                       stop: Optional[Callable[[list[int]], bool]] = None, state_dtype: Optional[torch.dtype] = None,
                       stochastic: bool = False, temperature: float = 0.0, seed: int = 0,
                       score: Optional[Callable[[int, list[int]], bool]] = None) -> list[LengthSample]:
    """Decode each prompt and return its completion length (tokens up to and including EOS / ``stop``).

    ``state_dtype`` stores the recurrent state at that precision after every forward pass (an engine's state
    cache); ``score(i, tokens)`` marks correctness for the equal-accuracy check.
    """
    model.eval()
    dev = model.embed.weight.device
    gen = torch.Generator().manual_seed(seed)
    out = []
    for i, p in enumerate(prompts):
        o = model.prefill(torch.tensor([list(p)], dtype=torch.long, device=dev))
        cache = o.cache
        if state_dtype is not None:
            round_state_(cache, state_dtype, stochastic=stochastic, generator=gen)
        logits = o.logits[0, -1]
        produced: list[int] = []
        for _ in range(max_new_tokens):
            if temperature > 0:
                tok = int(torch.multinomial(torch.softmax(logits.float() / temperature, -1), 1, generator=gen))
            else:
                tok = int(logits.argmax())
            produced.append(tok)
            if (eos_id is not None and tok == eos_id) or (stop is not None and stop(produced)):
                break
            o = model.step(torch.tensor([[tok]], device=dev), cache)
            cache = o.cache
            if state_dtype is not None:
                round_state_(cache, state_dtype, stochastic=stochastic, generator=gen)
            logits = o.logits[0, -1]
        out.append(LengthSample(len(produced), None if score is None else bool(score(i, produced)), str(i)))
    return out


# ============================================================ acceptance gate
@dataclass
class AcceptanceResult:
    reference_length: float
    candidate_length: float
    candidate_acceptance_rate: float
    relative_change: float
    passed: bool
    reasons: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class AcceptanceGate:
    """Post-quantisation MTP gate: mean acceptance length within ``max_relative_drop`` of the reference, and > 0."""

    max_relative_drop: float = 0.05

    def evaluate(self, reference: Sequence, candidate: Sequence) -> AcceptanceResult:
        """``reference`` / ``candidate``: :class:`~m63_omni.runtime.speculative.SpecStats` from the same prompts."""
        ref_len, _ = _pooled(reference)
        cand_len, cand_rate = _pooled(candidate)
        change = cand_len / ref_len - 1.0 if ref_len > 0 else 0.0
        reasons = []
        if ref_len <= 0:
            reasons.append("the reference has no speculative steps: there is nothing to compare against")
        if cand_rate <= 0:
            reasons.append("no draft was ever accepted (are the MTP weights loaded for this precision?)")
        if change < -self.max_relative_drop:
            reasons.append(f"mean acceptance length {ref_len:.3f} -> {cand_len:.3f} ({change:+.1%}), "
                           f"beyond -{self.max_relative_drop:.0%}")
        return AcceptanceResult(ref_len, cand_len, cand_rate, change, not reasons, reasons)


def _pooled(stats: Sequence) -> tuple[float, float]:
    steps = sum(s.steps for s in stats)
    accepted = sum(s.accepted for s in stats)
    drafted = sum(s.drafted for s in stats)
    return ((accepted + steps) / steps if steps else 0.0), (accepted / drafted if drafted else 0.0)


__all__ = ["LengthSample", "VerbosityGate", "VerbosityResult", "VerbosityReport", "evaluate_verbosity", "load_samples",
           "pair_by_id", "pair_samples", "SamplePairing", "round_to", "round_state_", "completion_lengths", "AcceptanceGate", "AcceptanceResult"]
