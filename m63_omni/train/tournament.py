"""Proxy tournament runner (blueprint §12, step 6).

Trains every candidate under **matched conditions** — same base shape, data
order, tokenizer/vocabulary, optimizer settings, and either the same number of
positions or the same active-parameter FLOPs — then evaluates each on held-out
batches and on systems metrics. Winners must clear systems gates *and* sit on
the quality/latency/memory Pareto front; a single average score never decides.

Variant files (``configs/tournament/*.yaml``) are small overrides of the proxy
config. The runner applies each variant's overrides to a chosen *base* (the
1.3B proxy on real hardware, ``configs/tiny.yaml`` for a CPU smoke run), and
re-fits memory anchors so they always sit on attention layers of the variant's
hybrid pattern. A variant with ``tournament: {match_active: <variant>}`` has its
expert width re-solved on the chosen base so its active parameters match that
variant's (iso-active arms stay iso-active on any base), and a candidate whose
re-fitted config and rows per step are identical to an earlier one's is skipped as a duplicate.
A variant's ``scale:`` section is applied to that base too, so shape changes
written as ratios (``moe.routed_experts: 2``) keep their meaning on every base.
Absolute values do not: when a variant changes backbone or active parameters, KV
bytes or recurrent state by a clearly different amount on the run base than on
the base it ``extends`` (:func:`candidate_calibration`), the report notes it,
because the same overrides are then a different experiment.

The runner trains on text batches with the multimodal front end disabled, so a
variant that only changes ``multimodal`` settings (timestamp mode, AV window)
cannot differ from its base here: it is reported as *skipped* with the reason,
never ranked as a tie. Mixed variants run, with a note that their multimodal
overrides were not exercised; score those on media data. Likewise, memory
overrides other than ``enabled`` only act in ``--segmented-memory`` mode.
Trust-conditioning arms (``model.trust_conditioning``) see the per-document
trust labels of the synthetic batches (15% untrusted), so they measure
capability parity on rotated spans; a custom ``batch_fn`` must return
``trust_ids`` for them to differ from their base. An always-on loop
(``loop.mode: always``) is scored at its single pass count, and its FLOPs budget
charges every pass.

Noise and decision grade: with ``seeds > 1`` every candidate is trained once per
seed (training seed and data order change, the held-out batches do not), and
the dominance tolerance becomes the larger of the bootstrap half-width and the
seed-to-seed standard deviation. A report is *decision-grade* only when it used
real held-out data (a custom ``batch_fn``) and at least two seeds; synthetic
batches make it a smoke test (``docs/RESEARCH_2026-12.md`` §3). Proxies should
also keep the target's MoE sparsity and recurrent width (``configs/proxy_faithful.yaml``).

December 2026 protocol (``docs/RESEARCH_2026-12.md`` §3, Track H §3.C), every part opt-in so default runs and
their outputs are unchanged:

* **BPB vector** (``bpb_suite``): rank on bits-per-byte of gold targets per held-out category
  (:mod:`m63_omni.eval.bpb`) instead of one LM loss; ``eval_loss`` is still reported. Bytes do not depend on
  the tokenizer, so a per-candidate suite (``cfg -> BPBSuite``) lets candidates with different vocabularies
  compete (the tokenizer tournament of §10.3).
* **Noise model**: each ranked metric gets a noise band ``max(95% bootstrap half-width over eval items,
  checkpoint sigma over the last checkpoint_window checkpoints, seed sigma)`` reported as its CI; the
  dominance tolerance per metric is the largest of the per-component medians across candidates, so a
  candidate wins only by a margin beyond noise.
* **SNR**: ``snr`` is the spread across candidates (max - min) divided by that tolerance, and metrics below
  ``snr_threshold`` (default 2, this implementation's choice; the research gives no number) are flagged as
  not decision-grade. This deliberately deviates from *Signal and Noise* (Track H §1.1), whose SNR divides
  the spread by checkpoint-to-checkpoint noise alone: the tolerance is at least the checkpoint sigma, so
  this SNR is never larger (conservative), and with ``checkpoint_window=1`` it is the spread over the
  bootstrap half-width. With ``checkpoint_window >= 2`` the paper's ratio (spread / median checkpoint
  sigma) is reported as well, as ``snr_checkpoint``; it is not used for the flag.
* **End of decay** (``cooldown_fraction``): WSD candidates train a stable phase, then a cooldown branch
  (:meth:`~m63_omni.train.trainer.Trainer.cooldown_branch`) over the final fraction of their steps, and are
  compared there; cosine candidates decay over the whole run. The cooldown length replaces each WSD
  candidate's own ``training.decay_fraction`` (the report notes candidates that override it); without
  ``cooldown_fraction`` the plain schedule decays over each candidate's ``decay_fraction`` and also ends at the
  floor once the run outlasts the warmup. A step's learning rate is set at its start, so a k-step decay trains at
  progress 0, 1/k, ..., (k-1)/k and its first step trains at the rate the decay starts from. A readout counts as the
  end of a decay only when the rate after its last step is the floor and >= 2 trained steps ran below that starting
  rate (:func:`~m63_omni.train.schedule.lowered_steps`), so a cooldown takes >= 3 steps after >= 1 stable step. A
  shorter candidate, or a plain run whose decay lowers fewer than 2 steps, is reported as not compared there, and
  evaluated checkpoints count as inside the decay only from the first lowered step on. Readouts can be a checkpoint
  merge (``readout="merge"``, :mod:`m63_omni.train.merge`) over the evaluated checkpoints.
* **Post-SFT readout** (``post_sft``): a hook applied to every evaluated model before scoring
  (:func:`~m63_omni.train.sft_readout.make_sft_readout`).
* **Non-inferiority floors** (``floor_metrics``): a candidate that loses more than the tolerance to the
  reference on a floor metric (orchestrator BPB, IFEval-gold BPB) fails its gates.
* **Training variants**: a variant may override ``training`` (optimizer, schedule, decay shape, Muon
  settings). Scale-dependent keys (``SCALE_RELATIVE_TRAINING``: peak LR, batch tokens, ramp and warmup
  lengths) are read relative to the config the variant extends and that ratio is applied to the base, so "2x batch,
  1.5x LR" means the same on the proxy and on ``tiny`` (a factor in a ``scale: {training: ...}`` section is such a
  ratio already); a batch ratio changes the rows per step at a matched position budget. (Before December 2026 these keys were absolute values; each result records the
  ratios applied, ``scales``, and the values used, ``training_effective``.) When ``steps x batch`` is not a
  multiple of a batch arm's rows, its position budget cannot be matched exactly: the report records the
  difference (``budget_mismatch``, a protocol gap). ``checkpoint_every`` counts *base* steps (steps of
  ``batch`` rows) and is converted per candidate, so checkpoint windows cover the same positions; a
  candidate with too few steps for the window evaluates fewer checkpoints, with a note. The runner trains
  with fixed rows per step, so ``training.batch_ramp_*`` overrides are never exercised (noted).

``protocol_gaps`` lists which of these a report did not use; ``decision_grade`` keeps its original meaning
(real data and >= 2 seeds).
"""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch

from ..config import (GATED_GQA, ConfigError, M63Config, _deep_merge, _read, from_dict, load_config, match_active_reference,
                      merge_overrides, tournament_directives)
from ..eval.bpb import BPBScores, BPBSuite, score_suite
from ..eval.efficiency import measure
from ..eval.harness import bootstrap_ci
from ..eval.termination import required_post_sft_gates
from ..model.m63 import M63Omni
from ..model.manifest import build_manifest
from ..runtime.capacity import gdn_state_bytes, kv_bytes_per_token
from .merge import MERGE_METHODS, merge_state_dicts, merge_weights
from .schedule import decay_begins, lowered_steps
from .trainer import Trainer, as_batch, synthetic_batch

BatchFn = Callable[[M63Config, int, int, int, int], Any]  # (cfg, cursor, batch, seq_len, seed) -> batch


@dataclass
class Candidate:
    name: str
    cfg: M63Config
    overrides: dict
    scales: dict = field(default_factory=dict)  # scale-relative training overrides: key -> ratio applied to the base
    fits: list[str] = field(default_factory=list)  # settings re-fitted to the base (e.g. iso-active expert width)
    extends: Optional[str] = None  # the base the variant file was written for (its resolved ``extends``)
    base: Optional[M63Config] = None  # the base it was applied to (build_candidates)
    matched: Optional[str] = None  # the ``match_active`` reference whose active parameters this candidate was fitted to

    @property
    def batch_scale(self) -> float:
        return float(self.scales.get("global_batch_tokens", 1.0))


@dataclass
class CandidateResult:
    name: str
    overrides: dict
    resident_params: int
    active_params: float
    steps: int
    positions: int
    train_flops: float
    first_loss: float
    final_loss: float
    eval_loss: float
    eval_ci: tuple[float, float]
    train_tokens_per_s: float
    prefill_tok_s: float
    tpot_ms: float
    kv_bytes_per_token: float
    recurrent_bytes: int
    router_max_over_mean: float
    alarms: list[str] = field(default_factory=list)
    systems_pass: bool = True
    gate_failures: list[str] = field(default_factory=list)
    pareto: bool = False
    loop_eval: dict = field(default_factory=dict)  # eval loss per loop pass count, on the table's readout (seed mean)
    seed_losses: list = field(default_factory=list)  # mean held-out loss per training seed
    seed_std: float = 0.0  # sample std of seed_losses (0 with one seed)
    # December 2026 protocol (all empty / neutral unless enabled)
    metrics: dict = field(default_factory=dict)  # ranked metric -> value (eval_loss, or bpb/<category>)
    metric_ci: dict = field(default_factory=dict)  # metric -> (value - band, value + band)
    noise: dict = field(default_factory=dict)  # metric -> {bootstrap_half, checkpoint_std, seed_std, band}
    metrics_pre_sft: dict = field(default_factory=dict)  # readout metrics before the post-SFT hook
    checkpoint_steps: list = field(default_factory=list)  # steps whose checkpoints were evaluated (first seed)
    checkpoint_metrics: list = field(default_factory=list)  # their metrics (first seed)
    batch_rows: int = 0  # sequences per step (the runner's batch times the variant's batch ratio)
    schedule: dict = field(default_factory=dict)  # stable/cooldown steps, peak and final LR, end_of_decay
    scales: dict = field(default_factory=dict)  # scale-relative training key -> ratio (to its parent, or its scale: factor)
    training_effective: dict = field(default_factory=dict)  # those keys' values as trained (the ratio times the base)
    pending_gates: list = field(default_factory=list)  # post-SFT gates loss cannot decide (e.g. NoPE termination)


@dataclass
class TournamentReport:
    base_fingerprint: str
    budget: str
    results: list[CandidateResult]
    tolerances: dict = field(default_factory=dict)
    mode: str = "packed"  # "packed" (memory reads M0 only) or "segmented memory" (memory updates happen)
    skipped: dict[str, str] = field(default_factory=dict)  # candidates this runner cannot distinguish, with the reason
    notes: dict[str, list[str]] = field(default_factory=dict)  # overrides a candidate carried but this run did not exercise
    data: str = "synthetic"  # "synthetic" (the default batch_fn) or "custom" (caller-supplied held-out data)
    seeds: int = 1
    # December 2026 protocol
    metric_names: list = field(default_factory=lambda: ["eval_loss"])  # the quality axes of the Pareto front
    snr: dict = field(default_factory=dict)  # metric -> (max - min across candidates) / tolerance
    snr_threshold: float = 2.0
    readout: str = "final"  # "final" checkpoint or "merge:<method>" over the evaluated checkpoints
    checkpoint_window: int = 1
    cooldown_fraction: float = 0.0
    post_sft: str = ""  # description of the post-SFT hook, "" when none
    bpb_suite: str = ""  # suite name, "" when ranking on eval loss
    bpb_synthetic: bool = False
    floor_metrics: list = field(default_factory=list)
    not_end_of_decay: list = field(default_factory=list)  # candidates whose readout was not at the end of a decay
    window_outside_decay: list = field(default_factory=list)  # candidates with evaluated checkpoints before the decay
    budget_mismatch: dict = field(default_factory=dict)  # candidate -> relative difference from its matched budget
    snr_checkpoint: dict = field(default_factory=dict)  # metric -> spread / median checkpoint sigma (checkpoint_window >= 2)
    fits: dict[str, list[str]] = field(default_factory=dict)  # settings build_candidates re-fitted to this base

    @property
    def winners(self) -> list[str]:
        """Pareto-optimal candidates that passed the systems gates and have no pending post-SFT gate."""
        return [r.name for r in self.results if r.pareto and r.systems_pass and not r.pending_gates]

    @property
    def not_decision_grade_reasons(self) -> list[str]:
        out = []
        if self.data == "synthetic":
            out.append("synthetic batches, not real held-out data (pass a batch_fn)")
        if self.seeds < 2:
            out.append("one training seed, so seed and data-order noise is unmeasured (use seeds >= 2)")
        return out

    @property
    def decision_grade(self) -> bool:
        return not self.not_decision_grade_reasons

    @property
    def low_snr_metrics(self) -> list[str]:
        """Ranked metrics whose spread across candidates is under ``snr_threshold`` tolerances: not decision-grade."""
        return [m for m in self.metric_names if self.snr.get(m, 0.0) < self.snr_threshold]

    @property
    def protocol_gaps(self) -> list[str]:
        """Parts of the docs/RESEARCH_2026-12.md §3 protocol this report did not use (independent of decision_grade)."""
        out = []
        if not self.bpb_suite:
            out.append("ranked on one held-out LM loss, not a bits-per-byte vector on gold answers (pass bpb_suite)")
        elif self.bpb_synthetic:
            out.append("the BPB suite is synthetic fixtures, not real held-out gold answers")
        if self.checkpoint_window < 2:
            out.append("no checkpoint noise: only the final checkpoint was evaluated (checkpoint_window >= 2; the "
                       "research uses the last 5-10 checkpoints of the decay)")
        if self.not_end_of_decay:
            out.append("not compared at the end of a learning-rate decay: " + ", ".join(self.not_end_of_decay)
                       + " (use cooldown_fraction with >= 4 steps per candidate, or enough steps past the warmup that "
                       "the decay_fraction window trains >= 2 steps below the peak)")
        if self.window_outside_decay:
            out.append("evaluated checkpoints start before the decay: " + ", ".join(self.window_outside_decay))
        if self.budget_mismatch:
            out.append("position budget not matched (steps x batch is not a multiple of the rows per step): "
                       + ", ".join(f"{n} {v:+.0%}" for n, v in sorted(self.budget_mismatch.items())))
        if not self.post_sft:
            out.append("no post-SFT readout (post_sft): pretraining-only rankings can flip after SFT")
        return out

    def to_dict(self) -> dict:
        return {"base_fingerprint": self.base_fingerprint, "budget": self.budget, "mode": self.mode, "winners": self.winners,
                "tolerances": self.tolerances, "results": [asdict(r) for r in self.results], "skipped": self.skipped,
                "notes": self.notes, "data": self.data, "seeds": self.seeds, "decision_grade": self.decision_grade,
                "not_decision_grade_reasons": self.not_decision_grade_reasons,
                "metric_names": self.metric_names, "snr_threshold": self.snr_threshold,
                "snr": {m: (v if math.isfinite(v) else None) for m, v in self.snr.items()},  # None: zero tolerance
                "low_snr_metrics": self.low_snr_metrics, "readout": self.readout,
                "checkpoint_window": self.checkpoint_window, "cooldown_fraction": self.cooldown_fraction,
                "post_sft": self.post_sft, "bpb_suite": self.bpb_suite, "bpb_synthetic": self.bpb_synthetic,
                "floor_metrics": self.floor_metrics, "protocol_gaps": self.protocol_gaps,
                "budget_mismatch": self.budget_mismatch,
                "snr_checkpoint": {m: (v if math.isfinite(v) else None) for m, v in self.snr_checkpoint.items()},
                "fits": self.fits}

    def to_markdown(self) -> str:
        lines = [f"# Proxy tournament ({self.budget}-matched, {self.mode} training)", ""]
        if not self.decision_grade:
            lines += ["**Not decision-grade:** " + "; ".join(self.not_decision_grade_reasons) + ". Treat the ranking as a "
                      "smoke test, not as evidence for or against a variant.", ""]
        if self.protocol_gaps:
            lines += ["Protocol gaps (docs/RESEARCH_2026-12.md §3): " + "; ".join(self.protocol_gaps) + ".", ""]
        lines += ["| candidate | resident | active | steps | eval loss (95% CI) | TPOT ms | KV B/token | state B | load max/mean | systems | Pareto |",
                 "|---|---:|---:|---:|---|---:|---:|---:|---:|---|---|"]
        for r in sorted(self.results, key=lambda r: r.eval_loss):
            lines.append(
                f"| {r.name} | {r.resident_params / 1e6:.2f}M | {r.active_params / 1e6:.2f}M | {r.steps} | "
                f"{r.eval_loss:.4f} ({r.eval_ci[0]:.4f}–{r.eval_ci[1]:.4f}) | {r.tpot_ms:.2f} | {r.kv_bytes_per_token:.0f} | "
                f"{r.recurrent_bytes} | {r.router_max_over_mean:.2f} | {'pass' if r.systems_pass else 'FAIL: ' + '; '.join(r.gate_failures)} | "
                f"{'★' if r.pareto else ''} |")
        tol = self.tolerances
        lines += self._metric_table()
        axes = "eval loss" if self.metric_names == ["eval_loss"] else ", ".join(self.metric_names)
        lines += ["", f"Winners (systems gates passed and Pareto-optimal on {axes}, TPOT, KV bytes): "
                      f"{', '.join(self.winners) or 'none'}",
                  f"Dominance tolerances: eval loss ±{tol.get('eval_loss', 0):.4f}, TPOT ±{100 * tol.get('tpot_relative', 0):.0f}%"
                  + (f" (seeds: {self.seeds}; median seed std {tol.get('seed_std_median', 0):.4f})." if self.seeds > 1 else ".")]
        if self.skipped:
            lines += ["", "Skipped (not distinguishable by this runner):"]
            lines += [f"- {name}: {why}" for name, why in sorted(self.skipped.items())]
        looped = [r for r in self.results if r.loop_eval]
        if looped:
            lines += ["", "Eval loss by loop pass count (the table uses the default count):"]
            lines += [f"- {r.name}: " + ", ".join(f"{p} pass(es) {v:.4f}" for p, v in sorted(r.loop_eval.items()))
                      for r in looped]
        pending = [r for r in self.results if r.pending_gates]
        if pending:
            lines += ["", "Pending post-SFT gates (never a winner on pre-training loss; see m63_omni.eval.termination):"]
            lines += [f"- {r.name}: {', '.join(r.pending_gates)}" for r in pending]
        if self.fits:
            lines += ["", "Re-fitted to this base:"]
            lines += [f"- {name}: {'; '.join(n)}" for name, n in sorted(self.fits.items())]
        if self.notes:
            lines += ["", "Not exercised as intended (or not matched) by this run:"]
            lines += [f"- {name}: {'; '.join(n)}" for name, n in sorted(self.notes.items())]
        scaled = [r for r in self.results if r.scales]
        if scaled:
            lines += ["", "Training overrides read relative to the config each variant extends (ratio -> value trained):"]
            lines += [f"- {r.name}: " + ", ".join(f"{k} x{v:g} -> {r.training_effective.get(k, float('nan')):g}"
                                                  for k, v in sorted(r.scales.items())) + f" ({r.batch_rows} rows per step)"
                      for r in scaled]
        lines += ["", "Small-scale results select candidates for the pilot; they are not capability claims."]
        return "\n".join(lines)

    def _metric_table(self) -> list[str]:
        """The ranked-metric vector with noise bands; empty for a default (eval-loss, final-checkpoint) report."""
        if self.metric_names == ["eval_loss"] and self.checkpoint_window < 2 and not self.post_sft:
            return []
        names = self.metric_names
        out = ["", f"Ranked metrics ({self.readout} readout" + (f", after {self.post_sft}" if self.post_sft else "")
               + "; value ± noise band = max(95% bootstrap half-width, checkpoint σ, seed σ); lower is better):", "",
               "| candidate | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
        for r in self.results:
            cells = [f"{r.metrics[m]:.4f} ± {r.noise[m]['band']:.4f}" for m in names]
            out.append(f"| {r.name} | " + " | ".join(cells) + " |")
        out.append("| *tolerance* | " + " | ".join(f"{self.tolerances.get(m, 0.0):.4f}" for m in names) + " |")
        out.append("| *SNR* | " + " | ".join(f"{self.snr.get(m, 0.0):.2f}" for m in names) + " |")
        if self.snr_checkpoint:
            out.append("| *SNR vs checkpoint σ* | " + " | ".join(f"{self.snr_checkpoint.get(m, 0.0):.2f}" for m in names)
                       + " |")
        out += ["", "SNR = spread across candidates (max - min) / tolerance; with the default tolerances (the largest "
                    "median noise component) it is never above the *Signal and Noise* ratio spread / checkpoint σ"
                + (" (next row)" if self.snr_checkpoint else ", which needs checkpoint_window >= 2") + "."]
        if self.low_snr_metrics:
            out += ["", f"Not decision-grade metrics (SNR < {self.snr_threshold:g}): " + ", ".join(self.low_snr_metrics)
                    + ". Their differences are within noise at this scale."]
        return out


#: An end-of-decay readout needs this many trained steps below the rate its decay starts from (a decay's first step
#: trains at that rate, so a cooldown takes one step more).
_END_OF_DECAY_STEPS = 2
_MIN_COOLDOWN_STEPS = _END_OF_DECAY_STEPS + 1


# ----------------------------------------------------------------- candidates
#: A re-fitted iso-active arm further than this from its reference is reported as not iso-active.
ISOACTIVE_TOLERANCE = 0.01


def variant_overrides(path: str | Path) -> dict:
    data = _read(Path(path))
    data.pop("extends", None)
    data.pop("tournament", None)
    return data


def variant_directives(path: str | Path) -> dict:
    """The variant's ``tournament:`` directives (``config.TOURNAMENT_DIRECTIVES``, validated by
    :func:`~m63_omni.config.tournament_directives` as ``load_config`` does; ``{}`` when it has none).
    ``match_active: <variant>`` re-fits the expert width (:func:`fit_isoactive`)."""
    return tournament_directives(_read(Path(path)), path)


def fit_anchors(cfg_dict: dict) -> dict:
    """Keep memory anchors that are attention layers of the pattern; else use the last attention layer."""
    m, mem = cfg_dict["model"], cfg_dict["memory"]
    pat = m["hybrid_pattern"]
    attn = [i + 1 for i in range(m["layers"]) if pat[i % len(pat)] == GATED_GQA]
    if mem.get("enabled", True) and attn:
        kept = [a for a in mem["anchors"] if a in attn]
        mem["anchors"] = kept or [attn[-1]]
    return cfg_dict


def fit_loop(cfg_dict: dict) -> dict:
    """Keep a variant's loop range if it fits the base; else loop the middle half of the hybrid groups."""
    lp, m = cfg_dict.get("loop", {}), cfg_dict["model"]
    if not lp.get("enabled"):
        return cfg_dict
    P, L = len(m["hybrid_pattern"]), m["layers"]
    first, last = lp.get("first_layer", 1), lp.get("last_layer", L)
    if not (1 <= first <= last <= L and (first - 1) % P == 0 and last % P == 0):
        groups = L // P
        g0, n = groups // 4, max(1, groups // 2)
        lp["first_layer"], lp["last_layer"] = g0 * P + 1, (g0 + n) * P
    return cfg_dict


#: Training keys whose absolute value only makes sense at one scale. A variant's value is read relative to the
#: config it ``extends`` (its ratio to the parent's value) and that ratio is applied to the tournament base.
SCALE_RELATIVE_TRAINING = ("peak_lr", "global_batch_tokens", "batch_ramp_start_tokens", "batch_ramp_positions",
                           "warmup_positions")
#: Of those, the keys for which 0 is a valid setting (no warmup, no batch ramp): a 0 stays 0 (ratio 0) on every base.
ZERO_OK = ("warmup_positions", "batch_ramp_positions")


def _relative_training(path: Path, overrides: dict, base: M63Config) -> tuple[dict, dict]:
    """Rewrite scale-relative training overrides onto ``base``; returns (effective overrides, key -> ratio)."""
    tr = overrides.get("training")
    keys = [k for k in SCALE_RELATIVE_TRAINING if isinstance(tr, dict) and k in tr]
    if not keys:
        return overrides, {}
    parent = _read(path).get("extends")
    ref = load_config(path.parent / parent).training if parent is not None else base.training
    new_tr, scales = dict(tr), {}
    for k in keys:
        v = tr[k]
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not (v > 0 or (k in ZERO_OK and v == 0)):
            raise ValueError(f"{path.name}: training.{k} must be a positive number" + (" or 0" if k in ZERO_OK else ""))
        if v == 0:  # off on every base (ratio 0), whatever the parent's value
            new_tr[k], scales[k] = 0, 0.0
            continue
        parent_value = getattr(ref, k)
        if not parent_value > 0:
            raise ValueError(f"{path.name}: training.{k} is read relative to the config it extends "
                             f"({parent or 'the tournament base'}), whose {k} is {parent_value}; a ratio needs a "
                             "positive parent value")
        ratio = float(tr[k]) / float(parent_value)
        value = getattr(base.training, k) * ratio
        new_tr[k] = int(round(value)) if isinstance(getattr(base.training, k), int) else value
        scales[k] = ratio
    return {**overrides, "training": new_tr}, scales


def fit_recurrent_width(cfg_dict: dict) -> dict:
    """Set ``gdn.inner_width`` to the merged value heads x ``value_dim`` (a no-op when already consistent).

    Width variants are written for the proxy (128-dim value heads); on a base with other head dims (``tiny``)
    the head counts are kept and the width follows them, as ``fit_anchors``/``fit_loop`` re-fit their settings.
    Grouped ``value_heads`` must be a multiple of the key heads, so on a base with more key heads than the arm
    was written for they are rounded up to the next multiple (``build_candidates`` reports it). ``value_heads``
    equal to ``heads`` is the plain layout and is normalised to 0, so an arm that is the base's own width on this
    base is recognised as a duplicate.
    """
    g = cfg_dict["gdn"]
    if g.get("value_heads"):
        g["value_heads"] = -(-g["value_heads"] // g["heads"]) * g["heads"]
    if g.get("value_heads") == g["heads"]:
        g["value_heads"] = 0
    g["inner_width"] = (g.get("value_heads") or g["heads"]) * g["value_dim"]
    return cfg_dict


def fit_mtp_rotary(cfg_dict: dict, base: M63Config, overrides: dict) -> dict:
    """Position-encoding variants ablate the backbone's global layers only.

    A variant that changes ``attention.rotary_dims`` (e.g. ``nope_globals``), explicitly or through its ``scale:``
    section, without naming ``mtp.rotary_dims`` keeps the MTP draft layer's RoPE as it is on the base, so the arm's
    MTP loss and draft acceptance are not confounded (and both spellings of an arm build the same config).
    """
    touched = _touched(overrides)
    if "rotary_dims" not in touched.get("attention", set()) or "rotary_dims" in touched.get("mtp", set()):
        return cfg_dict
    keep = base.mtp.attention_rotary_dims(base.attention)
    cfg_dict["mtp"]["rotary_dims"] = -1 if keep == cfg_dict["attention"]["rotary_dims"] else keep
    return cfg_dict


def _active(cfg_dict: dict) -> float:
    return build_manifest(from_dict(cfg_dict)).active_excl_head


def fit_isoactive(cfg_dict: dict, target_active: float, align: int = 8) -> tuple[dict, float]:
    """Re-fit ``moe.expert_hidden`` (routed and shared experts) so active parameters excl. head match ``target_active``.

    Active parameters are exactly affine in ``expert_hidden`` (every routed and shared expert matrix scales with
    it), so two manifests give the exact solution, which is rounded to a multiple of ``align`` (falling back to a
    whole number when that misses by more than :data:`ISOACTIVE_TOLERANCE`, as on tiny bases). When even 1-wide
    experts are too many (a wide arm on a tiny base) the narrowest experts are used and the residual says how far
    off the arm is. Returns ``(cfg_dict, relative residual)``.
    """
    h0 = cfg_dict["moe"]["expert_hidden"]
    a0 = _active(cfg_dict)
    slope = (_active(_deep_merge(cfg_dict, {"moe": {"expert_hidden": h0 + align}})) - a0) / align
    exact = max(1.0, h0 + (target_active - a0) / slope)
    best = None
    for h in (max(align, round(exact / align) * align), max(1, round(exact))):
        resid = (a0 + slope * (h - h0) - target_active) / target_active
        if best is None or (abs(best[1]) > ISOACTIVE_TOLERANCE and abs(resid) < abs(best[1])):
            best = (h, resid)
    h, resid = best
    return _deep_merge(cfg_dict, {"moe": {"expert_hidden": h}}), resid


def _fit(base: M63Config, overrides: dict, where: str = "scale") -> dict:
    """Apply a variant body (its ``scale:`` section first, then explicit keys) to ``base`` and re-fit it."""
    merged = fit_mtp_rotary(merge_overrides(base.to_dict(), overrides, where=where), base, overrides)
    return fit_recurrent_width(fit_loop(fit_anchors(merged)))


#: A variant's effect on the footprint (relative change vs its base) may differ by this much, in absolute terms
#: and relative to the intended effect, between the run base and the base the variant was written for before the
#: report notes that the same overrides are a different experiment there (:func:`candidate_calibration`).
CALIBRATION_ABS_TOLERANCE = 0.05
CALIBRATION_REL_TOLERANCE = 0.5


def _footprint(cfg: M63Config, manifest=None) -> dict[str, float]:
    """Backbone parameters (embedding / head and encoders excluded: vocabulary and front-end shares differ by base),
    active parameters per token, KV bytes per token and recurrent state."""
    man = manifest if manifest is not None else build_manifest(cfg)
    return {"backbone parameters": float(man.total - man.resident["embedding"] - man.resident["multimodal"]),
            "active parameters per token": man.per_token_active(cfg, include_head=False),
            "KV bytes per token": kv_bytes_per_token(cfg), "recurrent state bytes": gdn_state_bytes(cfg)}


def _change(new: float, old: float) -> float:
    return new / old - 1.0 if old else (0.0 if new == old else math.inf)


def candidate_calibration(c: Candidate, cache: Optional[dict] = None, manifest=None) -> list[str]:
    """Where candidate ``c`` (a variant applied to the run base) changes the footprint differently from the same
    variant on the base it ``extends``: one note, or none when the bases are the same config, the variant is
    expressed as ratios that carry over (``scale:``), or every change agrees within the tolerances. A
    ``match_active`` arm is compared on KV bytes and recurrent state only (its parameters are re-fitted per base).

    Example: ``residual_gated_r128`` (rank 128, written for d = 1024) on the tiny base (d = 64) adds 454% active
    parameters instead of 16.5%.
    """
    if c.base is None:
        return []
    cache = {} if cache is None else cache
    where = Path(c.extends).name if c.extends else "the reference config"
    try:
        intended_base = load_config(c.extends) if c.extends else from_dict({})
        intended = from_dict(merge_overrides(intended_base.to_dict(), c.overrides, where=f"{c.name}: scale"))
    except ConfigError as e:
        return [f"does not validate on {where}, the base it was written for ({e})"]
    if intended_base.fingerprint() == c.base.fingerprint():
        return []

    def fp(cfg: M63Config, man=None) -> dict[str, float]:
        key = cfg.fingerprint()
        if key not in cache:
            cache[key] = _footprint(cfg, man)
        return cache[key]

    want_b, want_v, got_b, got_v = fp(intended_base), fp(intended), fp(c.base), fp(c.cfg, manifest)
    diff = []
    # An iso-active arm's expert width is re-solved on every base, so its parameter counts are fitted, not written.
    axes = [k for k in want_b if not (c.matched and "parameters" in k)]
    for k in axes:
        dw, dg = _change(want_v[k], want_b[k]), _change(got_v[k], got_b[k])
        gap = abs(dg - dw) if math.isfinite(dw) and math.isfinite(dg) else (0.0 if dw == dg else math.inf)
        if gap > CALIBRATION_ABS_TOLERANCE and gap > CALIBRATION_REL_TOLERANCE * abs(dw):
            diff.append(f"{k} {100 * dg:+.1f}% here vs {100 * dw:+.1f}% there")
    if not diff:
        return []
    return [f"written for {where}, where its effect differs: " + "; ".join(diff) + ". Its absolute values make a "
            "different experiment on this base; rank it on its own base (--base)"]


def _set_explicit(overrides: dict, section: str, key: str, value: Any) -> dict:
    """``overrides`` with ``section.key`` set explicitly (and dropped from its ``scale:`` section, if scaled there)."""
    out = _deep_merge(overrides, {section: {key: value}})
    scale = out.get("scale")
    if isinstance(scale, dict) and isinstance(scale.get(section), dict) and key in scale[section]:
        sec = {k: v for k, v in scale[section].items() if k != key}
        out["scale"] = {**{k: v for k, v in scale.items() if k != section}, **({section: sec} if sec else {})}
        if not out["scale"]:
            del out["scale"]
    return out


def build_candidates(base: M63Config, variants: Sequence[str | Path]) -> list[Candidate]:
    out = []
    targets: dict[str, float] = {}  # match_active reference -> its active parameters on this base
    for v in variants:
        ov = variant_overrides(v)
        parent = _read(Path(v)).get("extends")
        where = f"{Path(v).name}: scale"
        eff, scales = _relative_training(Path(v), ov, base)
        merged = _fit(base, eff, where)
        # a scale: section's training factors are ratios to this base already (_fit applied the section to it), so a
        # batch ratio written there sets the rows per step like one read relative to the parent
        scales.update({k: float(f) for k, f in (((ov.get("scale") or {}).get("training")) or {}).items()
                       if k in SCALE_RELATIVE_TRAINING})
        fits: list[str] = []
        asked, g = None, merged["gdn"]
        if "value_heads" in _touched(ov).get("gdn", set()):  # explicitly or through the scale: section
            asked = merge_overrides(base.to_dict(), eff, where=where)["gdn"]["value_heads"]
        if asked and (g["value_heads"] or g["heads"]) != asked:
            fits.append(f"gdn.value_heads {asked} -> {g['value_heads'] or g['heads']} (a multiple of this base's "
                        f"{g['heads']} key heads)")
        ref_name = variant_directives(v).get("match_active")
        if ref_name:
            ref_path = match_active_reference(v)  # exists and is not itself an iso-active arm (as validate-configs checks)
            if ref_name not in targets:
                targets[ref_name] = _active(_fit(base, variant_overrides(ref_path)))
            target = targets[ref_name]
            before = merged["moe"]["expert_hidden"]
            merged, resid = fit_isoactive(merged, target)
            after = merged["moe"]["expert_hidden"]
            ov = _set_explicit(ov, "moe", "expert_hidden", after)  # report what actually ran
            fits.append(f"moe.expert_hidden {before} -> {after} to match {ref_name}'s {target / 1e6:.2f}M active "
                        f"parameters ({resid:+.2%})")
            if abs(resid) > ISOACTIVE_TOLERANCE:
                fits.append(f"NOT iso-active: {resid:+.1%} from {ref_name} even after re-fitting (the expert width "
                            "cannot absorb the difference on this base)")
        out.append(Candidate(Path(v).stem, from_dict(merged), ov, scales=scales, fits=fits,
                             extends=str((Path(v).parent / parent).resolve()) if parent else None, base=base,
                             matched=ref_name or None))
    return out


#: Sections the text tournament never exercises (the multimodal front end is disabled).
TEXT_INERT_SECTIONS = frozenset({"multimodal"})
#: Memory settings that only act when memory updates happen (``segmented_memory=True``).
PACKED_INERT_MEMORY = frozenset({"decay_target", "max_eta", "max_theta", "max_alpha", "grad_clip", "update_segment_tokens"})
#: Decode-time settings (planning, compaction, adaptive drafting): training and held-out loss cannot see them, so
#: variants that change only these are scored on the agent and session suites (eval.compaction, eval.verbosity).
DECODE_ONLY = {
    "runtime": frozenset({"compaction", "compaction_context_tokens", "compaction_trigger_fraction",
                          "compaction_target_fraction", "compaction_tail_events", "compactor", "reasoning_budget_tokens"}),
    "mtp": frozenset({"adaptive_draft", "adaptive_min_draft"}),
}


def _touched(overrides: dict) -> dict[str, set]:
    """Section -> keys a variant changes, explicitly or through its ``scale:`` section."""
    out: dict[str, set] = {}
    for sec, keys in [(k, v) for k, v in overrides.items() if k != "scale"] + list((overrides.get("scale") or {}).items()):
        out.setdefault(sec, set()).update(keys if isinstance(keys, dict) else ())
    return out


def _decode_only_keys(overrides: dict) -> list[str]:
    touched = _touched(overrides)
    return [f"{sec}.{k}" for sec, keys in DECODE_ONLY.items() for k in sorted(touched.get(sec, set()) & keys)]


def _only_decode_time(overrides: dict) -> bool:
    touched = _touched(overrides)
    return bool(touched) and all(sec in DECODE_ONLY and keys <= DECODE_ONLY[sec] for sec, keys in touched.items())


#: Training keys the runner never reads: it trains with fixed rows per step (the batch ratio sets them).
FIXED_ROWS_INERT_TRAINING = ("batch_ramp_start_tokens", "batch_ramp_positions")


def _unexercised(overrides: dict, segmented_memory: bool, cooldown_fraction: float = 0.0,
                 schedule: str = "warmup_stable_decay") -> list[str]:
    touched = _touched(overrides)
    out = [f"{sec} overrides (needs media data)" for sec in sorted(TEXT_INERT_SECTIONS & set(touched))]
    mem = touched.get("memory", set())
    if not segmented_memory and PACKED_INERT_MEMORY & mem:
        out.append(f"memory.{', memory.'.join(sorted(PACKED_INERT_MEMORY & mem))} (needs --segmented-memory)")
    tr = touched.get("training", set())
    if "decay_fraction" in tr and schedule == "cosine":
        out.append("training.decay_fraction (unused by schedule: cosine)")
    elif "decay_fraction" in tr and cooldown_fraction > 0:
        out.append(f"training.decay_fraction (replaced by cooldown_fraction={cooldown_fraction:g}; run without "
                   "--cooldown-fraction to decay over each candidate's own fraction)")
    ramp = [k for k in FIXED_ROWS_INERT_TRAINING if k in tr]
    if ramp:
        out.append(f"training.{', training.'.join(ramp)} (the runner trains with fixed rows per step)")
    decode = _decode_only_keys(overrides)
    if decode:
        out.append(f"{', '.join(decode)} (decode-time: score on the agent/session suites)")
    return out


def _default_batch(cfg: M63Config, cursor: int, batch: int, seq_len: int, seed: int):
    return synthetic_batch(cfg, cursor, batch, seq_len, seed)


# -------------------------------------------------------------------- running
def _pareto(rows: list[CandidateResult], loss_tol: float, tpot_rel_tol: float,
            metric_tols: Optional[dict[str, float]] = None) -> None:
    """Noise-aware Pareto front on (quality metrics, TPOT, KV bytes/token).

    Quality is ``eval_loss`` with tolerance ``loss_tol``, or, when ``metric_tols`` is given, each named entry of
    ``r.metrics`` with its own tolerance (all lower-is-better). ``j`` dominates ``i`` only if it is no worse on
    every metric (within tolerance) and better than ``i`` by more than the tolerance on at least one — so
    measurement noise cannot pick a winner.
    A candidate with a pending post-SFT gate (e.g. NoPE) never dominates one without: it cannot be
    adopted on pre-training loss, so it must not knock adoptable candidates off the front either.
    """
    names = list(metric_tols) if metric_tols is not None else None

    def point(r: CandidateResult) -> tuple:
        q = (r.eval_loss,) if names is None else tuple(r.metrics[m] for m in names)
        return q + (r.tpot_ms, r.kv_bytes_per_token)

    def tols(r: CandidateResult) -> tuple:
        q = (loss_tol,) if names is None else tuple(metric_tols[m] for m in names)
        return q + (tpot_rel_tol * r.tpot_ms, 0.0)

    pts = [point(r) for r in rows]
    for i, r in enumerate(rows):
        t = tols(r)
        r.pareto = r.systems_pass and not any(
            rows[j].systems_pass
            and (not rows[j].pending_gates or bool(r.pending_gates))
            and all(a <= b + tk for a, b, tk in zip(pts[j], pts[i], t))
            and any(a < b - tk for a, b, tk in zip(pts[j], pts[i], t))
            for j in range(len(rows)) if j != i)


def _apply_floors(rows: list[CandidateResult], reference: str, floor_metrics: Sequence[str], tol: dict[str, float]) -> None:
    """Non-inferiority floors: fail any candidate worse than ``reference`` by more than the tolerance on a floor metric."""
    if not floor_metrics:
        return
    ref_row = next(r for r in rows if r.name == reference)
    for r in rows:
        for m in floor_metrics:
            delta = r.metrics[m] - ref_row.metrics[m]
            if r is not ref_row and delta > tol[m]:
                r.gate_failures.append(f"non-inferiority: {m} {delta:+.4f} vs {reference} beyond noise {tol[m]:.4f}")
                r.systems_pass = False


def _median(xs: Sequence[float]) -> float:
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else 0.0


def _std(xs: Sequence[float]) -> float:
    return float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0


@dataclass
class _Measurement:
    losses: list  # mean LM loss per held-out batch
    bpb: Optional[BPBScores]
    loop_eval: dict = field(default_factory=dict)  # pass count -> mean eval loss (looped candidates' readouts)

    def metrics(self) -> dict[str, float]:
        out = {"eval_loss": float(np.mean(self.losses))}
        if self.bpb is not None:
            out.update({f"bpb/{c}": v for c, v in self.bpb.bpb.items()})
        return out


def run_tournament(
    candidates: Sequence[Candidate],
    *,
    steps: int = 50,
    batch: int = 4,
    seq_len: Optional[int] = None,
    seed: int = 0,
    eval_batches: int = 8,
    budget: str = "positions",
    reference: Optional[str] = None,
    max_kv_bytes_per_token: Optional[float] = None,
    max_tpot_ms: Optional[float] = None,
    batch_fn: BatchFn = _default_batch,
    segmented_memory: bool = False,
    loss_tolerance: Optional[float] = None,
    tpot_rel_tolerance: float = 0.15,
    timing_repeats: int = 3,
    seeds: int = 1,
    log: Optional[Callable[[str], None]] = None,
    bpb_suite: Optional[BPBSuite | Callable[[M63Config], BPBSuite]] = None,
    checkpoint_window: int = 1,
    checkpoint_every: int = 1,
    readout: str = "final",
    merge_method: str = "uniform",
    cooldown_fraction: float = 0.0,
    post_sft: Optional[Callable[[M63Omni], M63Omni]] = None,
    floor_metrics: Sequence[str] = (),
    snr_threshold: float = 2.0,
    bootstrap_samples: int = 1000,
) -> TournamentReport:
    """Run the tournament.

    ``segmented_memory=True`` trains and evaluates every candidate segment by segment so
    neural-memory updates actually happen (required for memory ablations such as
    ``decay_target``; packed training only ever reads the initial memory). Pareto dominance
    uses ``loss_tolerance`` (default: the median bootstrap CI half-width, or the median
    seed-to-seed standard deviation when ``seeds > 1`` and that is larger) and a relative TPOT
    tolerance, with TPOT the median of ``timing_repeats`` measurements. ``seeds`` trains each
    candidate with seeds ``seed .. seed + seeds - 1`` on the same held-out batches.

    Research protocol options (module docstring; all off by default): ``bpb_suite`` ranks on its per-category
    BPB vector (a callable ``cfg -> BPBSuite`` tokenizes the same gold texts per candidate, which lifts the
    shared-vocabulary requirement for a tokenizer tournament; ``eval_loss`` is then per token of different
    vocabularies and only reported; with ``segmented_memory`` the suite is scored segment by segment too);
    ``checkpoint_window`` evaluates the last k checkpoints, ``checkpoint_every`` base steps (steps of ``batch``
    rows; converted per candidate by its batch ratio) apart, for checkpoint noise; ``readout="merge"`` scores a
    ``merge_method`` average of those checkpoints;
    ``cooldown_fraction`` compares WSD candidates after a cooldown branch over that final fraction of their
    steps; ``post_sft`` is applied to every evaluated model first; ``floor_metrics`` are non-inferiority gates
    against ``reference``; metrics with SNR below ``snr_threshold`` are flagged.
    """
    if budget not in ("positions", "flops"):
        raise ValueError("budget must be 'positions' or 'flops'")
    if seeds < 1:
        raise ValueError("seeds must be >= 1")
    if checkpoint_window < 1 or checkpoint_every < 1:
        raise ValueError("checkpoint_window and checkpoint_every must be >= 1")
    if readout not in ("final", "merge"):
        raise ValueError("readout must be 'final' or 'merge'")
    if readout == "merge" and checkpoint_window < 2:
        raise ValueError("a merge readout needs checkpoint_window >= 2")
    if merge_method not in MERGE_METHODS:
        raise ValueError(f"merge_method must be one of {MERGE_METHODS}")
    if not 0.0 <= cooldown_fraction < 1.0:
        raise ValueError("cooldown_fraction must be in [0, 1)")
    if (checkpoint_window - 1) * checkpoint_every >= steps:
        raise ValueError(f"checkpoint_window x checkpoint_every exceeds the {steps} steps of the budget")
    skipped: dict[str, str] = {}
    notes: dict[str, list[str]] = {}
    runnable = []
    seen: dict[tuple, str] = {}  # (config fingerprint, rows per step) -> first candidate with it
    twin: dict[str, str] = {}  # skipped duplicate -> the candidate that runs in its place
    for c in candidates:
        if c.overrides and set(_touched(c.overrides)) <= TEXT_INERT_SECTIONS:
            skipped[c.name] = ("only changes " + ", ".join(sorted(_touched(c.overrides))) + "; this runner trains text "
                               "with the front end disabled, so it would tie its base. Score it on media data.")
            continue
        if _only_decode_time(c.overrides):
            skipped[c.name] = ("only changes decode-time settings (" + ", ".join(_decode_only_keys(c.overrides)) + "); "
                               "training and held-out loss would tie its base. Score it on the agent and session "
                               "suites (eval.compaction, reasoning-budget arms, eval.verbosity).")
            continue
        fp = (c.cfg.fingerprint(), max(1, round(batch * c.batch_scale)))  # equal configs at other rows train differently
        if fp in seen:  # e.g. kda_width_half on proxy_faithful, whose base already runs 0.5x recurrent width
            skipped[c.name] = (f"identical to {seen[fp]} on this base (same configuration after re-fitting), so "
                               "ranking both would only measure noise")
            twin[c.name] = seen[fp]
            continue
        seen[fp] = c.name
        unexercised = _unexercised(c.overrides, segmented_memory, cooldown_fraction, c.cfg.training.schedule)
        if unexercised:
            notes[c.name] = unexercised
        runnable.append(c)
    candidates = runnable
    if not candidates:
        raise ValueError("no candidates" + (f" this runner can distinguish (skipped: {sorted(skipped)})" if skipped else ""))
    # the reference sets the FLOPs budget and the non-inferiority floors, so it must be ranked: a duplicate falls back to
    # its twin, any other skipped or unknown name is an error before any training
    ref = twin.get(reference, reference) if reference else None
    if ref is not None and ref not in {c.name for c in candidates}:
        raise ValueError(f"reference {reference!r} is not a ranked candidate "
                         + (f"(skipped: {skipped[reference]})" if reference in skipped
                            else f"(not among the candidates: {', '.join(sorted({c.name for c in candidates} | set(skipped)))})"))
    per_candidate_suite = callable(bpb_suite)  # cfg -> BPBSuite: each candidate tokenizes the same gold texts
    vocab = {c.cfg.model.vocab_size for c in candidates}
    if len(vocab) != 1 and not per_candidate_suite:
        raise ValueError("candidates must share a vocabulary (matched tokenizer); a tokenizer tournament needs a "
                         "per-candidate bpb_suite (callable cfg -> BPBSuite) so it ranks on bits per byte")
    suites: dict[str, BPBSuite] = {}
    if bpb_suite is not None:
        for c in candidates:
            suites[c.name] = bpb_suite(c.cfg) if per_candidate_suite else bpb_suite
            suites[c.name].check(c.cfg.model.vocab_size)

        def signature(st: BPBSuite) -> list:
            return [(it.category, it.target_bytes, it.target_digest) for it in st.items]

        sig = signature(suites[candidates[0].name])
        if any(signature(st) != sig for st in suites.values()):
            raise ValueError("per-candidate BPB suites must score the same gold targets (same categories and target "
                             "bytes, in the same order)")
    first_suite = suites.get(candidates[0].name)
    metric_names = ["eval_loss"] if first_suite is None else [f"bpb/{c}" for c in first_suite.categories()]
    for m in floor_metrics:
        if m not in metric_names:
            raise ValueError(f"floor metric {m!r} is not a ranked metric ({metric_names})")
    manifests = {c.name: build_manifest(c.cfg) for c in candidates}
    footprints: dict = {}
    for c in candidates:  # variants written for another base whose absolute values change the experiment here
        calibration = candidate_calibration(c, footprints, manifests[c.name])
        if calibration:
            notes[c.name] = notes.get(c.name, []) + calibration

    def train_active(c: Candidate) -> float:  # expected active parameters per position, extra loop passes included
        return manifests[c.name].active_excl_head + (c.cfg.expected_train_passes() - 1) * manifests[c.name].loop_extra_active(c.cfg)

    ref = ref or candidates[0].name
    ref_active = train_active(next(c for c in candidates if c.name == ref))
    results: list[CandidateResult] = []
    not_end_of_decay: list[str] = []
    window_outside_decay: list[str] = []
    budget_mismatch: dict[str, float] = {}
    ck_eval: dict[str, float] = {}  # eval-loss checkpoint sigma per candidate (also when eval_loss is not ranked)
    eval_seed = seed + 1  # held-out batches are identical for every candidate and every training seed
    for c in candidates:
        man = manifests[c.name]
        S = seq_len or c.cfg.training.seq_len
        rows = max(1, round(batch * c.batch_scale))
        base_steps = steps if budget == "positions" else steps * ref_active / train_active(c)
        # a batch ratio keeps the position budget: rows x steps stays batch x base_steps
        n_steps = steps if (budget == "positions" and rows == batch) else max(1, round(base_steps * batch / rows))
        cfg = c.cfg.replace(multimodal={"enabled": False})
        suite = suites.get(c.name)
        tcfg = cfg.training
        cosine = tcfg.schedule == "cosine"
        cand_notes: list[str] = []
        # matched budget: rows x steps should equal batch x base_steps (rounding to whole steps is all a candidate at
        # the base batch can be off by under a FLOPs budget; under a positions budget it must match exactly)
        target_rows = base_steps * batch
        if abs(n_steps * rows - target_rows) > (0.0 if budget == "positions" else 0.5 * batch) + 1e-9:
            budget_mismatch[c.name] = n_steps * rows / target_rows - 1
            hint = f" (use steps divisible by {rows // math.gcd(rows, batch)})" if budget == "positions" else ""
            cand_notes.append(f"position budget: {n_steps} steps x {rows} rows = {n_steps * rows * S} positions, "
                              f"{budget_mismatch[c.name]:+.0%} vs the matched {target_rows * S:.0f}{hint}")
        n_cool = 0
        # >= 1 stable step before the branch and a cooldown that lowers >= _END_OF_DECAY_STEPS steps: a k-step decay
        # trains at progress 0, 1/k, ..., (k-1)/k (decay_begins), so its first step trains at the rate it starts from
        no_room_for_cooldown = cooldown_fraction > 0 and not cosine and n_steps < 1 + _MIN_COOLDOWN_STEPS
        if cooldown_fraction > 0 and not cosine and not no_room_for_cooldown:
            n_cool = min(n_steps - 1, max(_MIN_COOLDOWN_STEPS, round(cooldown_fraction * n_steps)))
        if no_room_for_cooldown:
            why = ("1 step leaves no stable phase to branch from" if n_steps == 1 else
                   f"{n_steps} steps cannot hold a stable step and a cooldown of >= {_MIN_COOLDOWN_STEPS} steps: a "
                   f"cooldown's first step trains at the rate it starts from, and the readout needs "
                   f"{_END_OF_DECAY_STEPS} steps below it")
            cand_notes.append(f"cooldown_fraction ({why}; not an end-of-decay readout)")
        n_stable = n_steps - n_cool
        # checkpoint_every counts base steps (steps of `batch` rows): convert so windows cover the same positions
        spacing_exact = checkpoint_every * batch / rows
        spacing = max(1, round(spacing_exact))
        window = min(checkpoint_window, 1 + (n_steps - 1) // spacing)
        snap_steps = sorted({n_steps - j * spacing for j in range(window)})
        if checkpoint_window > 1 and spacing != spacing_exact:
            cand_notes.append(f"checkpoint spacing: every {spacing} of its steps = {spacing * rows / batch:g} base steps, "
                              f"not checkpoint_every={checkpoint_every} (its batch is {rows / batch:g}x the base)")
        if window < checkpoint_window:
            cand_notes.append(f"checkpoint window: {window} of {checkpoint_window} checkpoints (it trains {n_steps} "
                              "steps), so its checkpoint noise is under-measured")
        if cand_notes:
            notes.setdefault(c.name, []).extend(cand_notes)
        pps = rows * S
        # the planned schedule (the trainer's below): a checkpoint is inside the decay once it has trained a lowered
        # step, the same rule as the end-of-decay readout
        planned = lowered_steps([i * pps for i in range(n_steps)], n_steps * pps, tcfg,
                                decay_start=n_stable * pps if n_cool else None)
        first_lowered = planned.index(True) if any(planned) else n_steps
        if len(snap_steps) > 1 and snap_steps[0] <= first_lowered:
            window_outside_decay.append(c.name)

        def train_one(train_seed: int, cfg=cfg, S=S, n_steps=n_steps, rows=rows, n_cool=n_cool, n_stable=n_stable,
                      snap_steps=snap_steps):
            torch.manual_seed(train_seed)
            model = M63Omni(cfg)
            bf = lambda cur: batch_fn(cfg, cur, rows, S, train_seed)  # noqa: E731
            pos = rows * S
            snaps: list[dict] = []
            hist: list[dict] = []
            want = set(snap_steps) if (checkpoint_window > 1) else set()  # a clipped window may hold only the final step

            def run(tr: Trainer, k: int) -> None:
                for _ in range(k):
                    hist.append(tr.train_step())
                    if len(hist) in want:
                        snaps.append(tr.snapshot())

            t0 = time.perf_counter()
            # one router-monitor window spans the whole run (the branch inherits the stable phase's monitor), and the
            # tail that did not fill a window is evaluated after training, so the dead-expert gate sees every step
            window = n_steps * pos
            if n_cool:  # stable phase, then a cooldown branch from its last state
                trainer = Trainer(model, bf, total_positions=n_stable * pos, decay_start_positions=n_stable * pos,
                                  segmented_memory=segmented_memory, router_window_tokens=window)
                run(trainer, n_stable)  # n_stable >= 1 whenever there is a cooldown
                trainer = trainer.cooldown_branch(n_cool, pos)
                run(trainer, n_cool)
            else:
                trainer = Trainer(model, bf, total_positions=n_steps * pos, segmented_memory=segmented_memory,
                                  router_window_tokens=window)
                run(trainer, n_steps)
            train_s = time.perf_counter() - t0
            tail = [a.kind for a in trainer.monitor.flush()]
            trainer.model.eval()
            return trainer.model, trainer, hist, train_s, snaps, tail

        def eval_losses(model, passes: Optional[int] = None, cfg=cfg, S=S) -> list[float]:
            out_losses = []
            with torch.no_grad():
                for j in range(eval_batches):
                    b = as_batch(batch_fn(cfg, 10**7 + j, batch, S, eval_seed))
                    if segmented_memory:
                        out = model.forward_segmented(b.input_ids, b.labels, loop_passes=passes, trust_ids=b.trust_ids)
                    else:
                        out = model(b.input_ids, labels=b.labels, segment_ids=b.segment_ids, position_ids=b.position_ids,
                                    reset_mask=b.reset_mask, loop_passes=passes, trust_ids=b.trust_ids)
                    out_losses.append(float(out.lm_loss))
            return out_losses

        def measure_model(model, sft: bool = True, suite=suite, loop: bool = False, cfg=cfg) -> _Measurement:
            """Eval loss (and BPB) of ``model`` after the post-SFT hook; ``loop``: also the loss at each pass count."""
            m = post_sft(copy.deepcopy(model)).eval() if (sft and post_sft is not None) else model
            by_passes = {p: float(np.mean(eval_losses(m, p))) for p in cfg.loop_pass_counts()} if loop else {}
            return _Measurement(eval_losses(m),
                                score_suite(m, suite, segmented=segmented_memory) if suite is not None else None,
                                by_passes)

        def evaluate_seed(model, snaps: list[dict]):
            """(readout measurement, per-checkpoint metrics, pre-SFT readout metrics)."""
            scratch = copy.deepcopy(model) if snaps else None
            readout_model = model
            if readout == "merge":
                scratch.load_state_dict(merge_state_dicts(snaps, merge_weights(len(snaps), merge_method)))
                readout_model = copy.deepcopy(scratch)
            meas = measure_model(readout_model, loop=cfg.loop.enabled)  # the pass-count losses read the same model
            ckpt = []
            for k, sd in enumerate(snaps):
                if readout == "final" and k == len(snaps) - 1:
                    ckpt.append(meas.metrics())  # the last checkpoint is the final model
                    continue
                scratch.load_state_dict(sd)
                ckpt.append(measure_model(scratch).metrics())
            pre = measure_model(readout_model, sft=False).metrics() if post_sft is not None else {}
            return meas, ckpt, pre

        per_seed: list[_Measurement] = []
        ckpt_per_seed: list[list[dict]] = []
        pre_per_seed: list[dict] = []
        alarm_set: set = set()
        model = trainer = hist = None
        train_s = 0.0
        for k in range(seeds):
            m_k, tr_k, h_k, t_k, snaps, tail = train_one(seed + k)
            meas, ckpt, pre = evaluate_seed(m_k, snaps)
            per_seed.append(meas)
            ckpt_per_seed.append(ckpt)
            pre_per_seed.append(pre)
            alarm_set |= {a for h in h_k for a in h["alarms"]} | set(tail)
            if k == 0:
                model, trainer, hist, train_s = m_k, tr_k, h_k, t_k
        losses = [x for meas in per_seed for x in meas.losses]
        seed_losses = [float(np.mean(meas.losses)) for meas in per_seed]
        # per pass count, on the readout the table scores (merge / post-SFT), averaged over seeds like the table
        loop_eval = {p: float(np.mean([meas.loop_eval[p] for meas in per_seed])) for p in per_seed[0].loop_eval}
        mean, lo, hi = bootstrap_ci(losses, seed=seed)
        if seeds > 1:
            mean = float(np.mean(seed_losses))  # each seed weighs the same
        # ranked metrics and their noise components
        seed_metrics = [meas.metrics() for meas in per_seed]
        values = {m: float(np.mean([sm[m] for sm in seed_metrics])) for m in seed_metrics[0]}
        values["eval_loss"] = mean
        boot = {"eval_loss": (hi - lo) / 2}
        if suite is not None:
            pooled = BPBScores({cat: [i + s * len(suite.items) for s in range(seeds) for i in ix]
                                for cat, ix in suite.by_category().items()},
                               np.concatenate([meas.bpb.nll for meas in per_seed]),
                               np.concatenate([meas.bpb.nbytes for meas in per_seed]),
                               np.concatenate([meas.bpb.ntokens for meas in per_seed]))
            for cat, (b_lo, b_hi) in pooled.bootstrap(n_boot=bootstrap_samples, seed=seed).items():
                boot[f"bpb/{cat}"] = (b_hi - b_lo) / 2
        noise, metric_ci = {}, {}
        for m in values:
            ck = float(np.mean([_std([cm[m] for cm in ckpts]) for ckpts in ckpt_per_seed]))
            sd = _std([sm[m] for sm in seed_metrics])
            band = max(boot[m], ck, sd)
            noise[m] = {"bootstrap_half": boot[m], "checkpoint_std": ck, "seed_std": sd, "band": band}
            metric_ci[m] = (values[m] - band, values[m] + band)
        ck_eval[c.name] = noise["eval_loss"]["checkpoint_std"]
        effs = [measure(model, prompt_tokens=min(64, max(cfg.model.context_targets) - 16), new_tokens=8, seed=seed)
                for _ in range(max(1, timing_repeats))]
        eff = sorted(effs, key=lambda e: e.tpot_ms)[len(effs) // 2]
        alarms = sorted(alarm_set)
        peak = tcfg.peak_lr
        end_lr = trainer.lr_at(trainer.state.positions)  # the rate a next step would use: the floor after any decay
        # what was trained: the steps taken in the decay (decay_begins), and of those the steps that ran below the rate
        # it starts from (a decay's first step trains at that rate). end_lr is the floor even when the decay lowered one
        # step or none (a decay_fraction window of 1-2 steps starting on a step boundary, or min_lr_ratio 1)
        starts = [0] + [h["positions"] for h in hist[:-1]]
        sched = dict(decay_start=trainer.decay_start_positions)
        begins = decay_begins(trainer.total_positions, tcfg, **sched)
        decay_steps = sum(1 for start in starts if start >= begins)
        below = sum(lowered_steps(starts, trainer.total_positions, tcfg, **sched))
        at_floor = abs(end_lr - peak * tcfg.min_lr_ratio) <= 1e-9 * max(peak, 1e-12) and not no_room_for_cooldown
        end_of_decay = at_floor and below >= _END_OF_DECAY_STEPS
        if at_floor and not end_of_decay:
            notes.setdefault(c.name, []).append(
                f"{below} of its {n_steps} steps trained below the rate its learning-rate decay starts from, which "
                f"needs >= {_END_OF_DECAY_STEPS} (a step's rate is set at its start, so a decay's first step trains at "
                "the starting rate); not an end-of-decay readout")
        if not end_of_decay:
            not_end_of_decay.append(c.name)
        r = CandidateResult(
            name=c.name, overrides=c.overrides, resident_params=man.total,
            active_params=man.per_token_active(c.cfg, include_head=False),
            steps=n_steps, positions=trainer.state.positions, train_flops=6.0 * train_active(c) * trainer.state.positions,
            first_loss=hist[0]["lm"], final_loss=hist[-1]["lm"], eval_loss=mean, eval_ci=(min(lo, mean), max(hi, mean)),
            train_tokens_per_s=trainer.state.positions / max(train_s, 1e-9), prefill_tok_s=eff.prefill_tok_s,
            tpot_ms=eff.tpot_ms, kv_bytes_per_token=eff.kv_bytes_per_token_measured, recurrent_bytes=eff.recurrent_bytes,
            router_max_over_mean=hist[-1]["max_over_mean"], alarms=alarms, loop_eval=loop_eval,
            seed_losses=seed_losses, seed_std=float(np.std(seed_losses, ddof=1)) if seeds > 1 else 0.0,
            metrics={m: values[m] for m in metric_names}, metric_ci={m: metric_ci[m] for m in metric_names},
            noise={m: noise[m] for m in metric_names},
            metrics_pre_sft={m: float(np.mean([p[m] for p in pre_per_seed])) for m in pre_per_seed[0]} if post_sft else {},
            checkpoint_steps=snap_steps if checkpoint_window > 1 else [], checkpoint_metrics=ckpt_per_seed[0],
            batch_rows=rows,
            schedule={"schedule": tcfg.schedule, "decay_shape": tcfg.decay_shape, "stable_steps": n_stable,
                      "cooldown_steps": n_cool, "decay_steps": decay_steps, "steps_below_decay_start": below,
                      "peak_lr": peak, "final_lr": end_lr,
                      "end_of_decay": end_of_decay, "optimizer": tcfg.optimizer},
            scales=dict(c.scales), training_effective={k: getattr(tcfg, k) for k in c.scales},
            pending_gates=required_post_sft_gates(c.cfg),
        )
        if not math.isfinite(r.eval_loss):
            r.gate_failures.append("non-finite eval loss")
        if max_kv_bytes_per_token is not None and r.kv_bytes_per_token > max_kv_bytes_per_token:
            r.gate_failures.append(f"KV {r.kv_bytes_per_token:.0f} B/token > {max_kv_bytes_per_token:.0f}")
        if max_tpot_ms is not None and r.tpot_ms > max_tpot_ms:
            r.gate_failures.append(f"TPOT {r.tpot_ms:.2f} ms > {max_tpot_ms:.2f}")
        if "dead_expert" in alarms:
            r.gate_failures.append("dead experts")
        r.systems_pass = not r.gate_failures
        results.append(r)
        if log:
            extra = "" if suite is None else " " + " ".join(f"{m} {values[m]:.4f}" for m in metric_names)
            log(f"{c.name}: eval {mean:.4f} [{lo:.4f}, {hi:.4f}] tpot {r.tpot_ms:.2f} ms kv {r.kv_bytes_per_token:.0f} B/tok"
                + extra)
    seed_std_median = 0.0
    if seeds > 1:
        stds = sorted(r.seed_std for r in results)
        seed_std_median = stds[len(stds) // 2]
    ckpt_std_median = {m: _median([r.noise[m]["checkpoint_std"] for r in results]) for m in metric_names}
    ckpt_std_median["eval_loss"] = _median([ck_eval[r.name] for r in results])  # reported even when not ranked
    if loss_tolerance is None:
        halves = sorted((r.eval_ci[1] - r.eval_ci[0]) / 2 for r in results)
        loss_tolerance = max(halves[len(halves) // 2], seed_std_median, ckpt_std_median["eval_loss"])
    tolerances: dict = {"eval_loss": loss_tolerance, "tpot_relative": tpot_rel_tolerance}
    metric_tols = None
    if first_suite is not None:
        metric_tols = {m: max(_median([r.noise[m][k] for r in results]) for k in ("bootstrap_half", "checkpoint_std", "seed_std"))
                       for m in metric_names}
        tolerances.update(metric_tols)
    tol_of = {"eval_loss": loss_tolerance, **(metric_tols or {})}
    _apply_floors(results, ref, floor_metrics, tol_of)
    _pareto(results, loss_tolerance, tpot_rel_tolerance, metric_tols)

    def ratio(spread: float, noise: float) -> float:
        return spread / noise if noise > 0 else (math.inf if spread > 0 else 0.0)

    snr, snr_checkpoint = {}, {}  # see the module docstring: spread / tolerance, and spread / checkpoint sigma
    for m in metric_names:
        vals = [r.metrics[m] for r in results]
        spread = max(vals) - min(vals)
        snr[m] = ratio(spread, tol_of[m])
        if checkpoint_window > 1:
            snr_checkpoint[m] = ratio(spread, ckpt_std_median[m])
    base = candidates[0].cfg
    rep = TournamentReport(base.fingerprint(), budget, results, mode="segmented memory" if segmented_memory else "packed",
                           skipped=skipped, notes=notes, data="synthetic" if batch_fn is _default_batch else "custom",
                           seeds=seeds, metric_names=metric_names, snr=snr, snr_threshold=snr_threshold,
                           readout="final" if readout == "final" else f"merge:{merge_method}",
                           checkpoint_window=checkpoint_window, cooldown_fraction=cooldown_fraction,
                           post_sft="" if post_sft is None else getattr(post_sft, "description", "post-SFT hook"),
                           bpb_suite="" if first_suite is None else first_suite.name,
                           bpb_synthetic=bool(first_suite is not None and first_suite.synthetic),
                           floor_metrics=list(floor_metrics), not_end_of_decay=not_end_of_decay,
                           window_outside_decay=window_outside_decay, budget_mismatch=budget_mismatch,
                           snr_checkpoint=snr_checkpoint, fits={c.name: list(c.fits) for c in candidates if c.fits})
    rep.tolerances = tolerances
    if seeds > 1:
        rep.tolerances["seed_std_median"] = seed_std_median
    if checkpoint_window > 1:
        rep.tolerances["checkpoint_std_median"] = ckpt_std_median
    return rep


def write_report(rep: TournamentReport, json_path: Optional[str] = None, md_path: Optional[str] = None) -> None:
    if json_path:
        Path(json_path).write_text(json.dumps(rep.to_dict(), indent=2, default=float) + "\n")
    if md_path:
        Path(md_path).write_text(rep.to_markdown() + "\n")
