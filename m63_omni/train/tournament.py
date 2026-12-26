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
re-fitted config is identical to an earlier one is skipped as a duplicate.

The runner trains on text batches with the multimodal front end disabled, so a
variant that only changes ``multimodal`` settings (timestamp mode, AV window)
cannot differ from its base here: it is reported as *skipped* with the reason,
never ranked as a tie. Mixed variants run, with a note that their multimodal
overrides were not exercised; score those on media data. Likewise, memory
overrides other than ``enabled`` only act in ``--segmented-memory`` mode.

Noise and decision grade: with ``seeds > 1`` every candidate is trained once per
seed (training seed and data order change, the held-out batches do not), and
the dominance tolerance becomes the larger of the bootstrap half-width and the
seed-to-seed standard deviation. A report is *decision-grade* only when it used
real held-out data (a custom ``batch_fn``) and at least two seeds; synthetic
batches make it a smoke test (``docs/RESEARCH_2026-12.md`` §3). Proxies should
also keep the target's MoE sparsity and recurrent width (``configs/proxy_faithful.yaml``).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch

from ..config import GATED_GQA, M63Config, _deep_merge, _read, from_dict
from ..eval.efficiency import measure
from ..eval.harness import bootstrap_ci
from ..eval.termination import required_post_sft_gates
from ..model.m63 import M63Omni
from ..model.manifest import build_manifest
from .trainer import Trainer, as_batch, synthetic_batch

BatchFn = Callable[[M63Config, int, int, int, int], Any]  # (cfg, cursor, batch, seq_len, seed) -> batch


@dataclass
class Candidate:
    name: str
    cfg: M63Config
    overrides: dict
    fits: list[str] = field(default_factory=list)  # settings re-fitted to the base (e.g. iso-active expert width)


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
    loop_eval: dict = field(default_factory=dict)  # eval loss at each loop pass count (looped candidates)
    seed_losses: list = field(default_factory=list)  # mean held-out loss per training seed
    seed_std: float = 0.0  # sample std of seed_losses (0 with one seed)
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

    def to_dict(self) -> dict:
        return {"base_fingerprint": self.base_fingerprint, "budget": self.budget, "mode": self.mode, "winners": self.winners,
                "tolerances": self.tolerances, "results": [asdict(r) for r in self.results], "skipped": self.skipped,
                "notes": self.notes, "data": self.data, "seeds": self.seeds, "decision_grade": self.decision_grade,
                "not_decision_grade_reasons": self.not_decision_grade_reasons, "fits": self.fits}

    def to_markdown(self) -> str:
        lines = [f"# Proxy tournament ({self.budget}-matched, {self.mode} training)", ""]
        if not self.decision_grade:
            lines += ["**Not decision-grade:** " + "; ".join(self.not_decision_grade_reasons) + ". Treat the ranking as a "
                      "smoke test, not as evidence for or against a variant.", ""]
        lines += ["| candidate | resident | active | steps | eval loss (95% CI) | TPOT ms | KV B/token | state B | load max/mean | systems | Pareto |",
                 "|---|---:|---:|---:|---|---:|---:|---:|---:|---|---|"]
        for r in sorted(self.results, key=lambda r: r.eval_loss):
            lines.append(
                f"| {r.name} | {r.resident_params / 1e6:.2f}M | {r.active_params / 1e6:.2f}M | {r.steps} | "
                f"{r.eval_loss:.4f} ({r.eval_ci[0]:.4f}–{r.eval_ci[1]:.4f}) | {r.tpot_ms:.2f} | {r.kv_bytes_per_token:.0f} | "
                f"{r.recurrent_bytes} | {r.router_max_over_mean:.2f} | {'pass' if r.systems_pass else 'FAIL: ' + '; '.join(r.gate_failures)} | "
                f"{'★' if r.pareto else ''} |")
        tol = self.tolerances
        lines += ["", f"Winners (systems gates passed and Pareto-optimal on eval loss, TPOT, KV bytes): "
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
            lines += ["", "Not exercised by this run:"]
            lines += [f"- {name}: {'; '.join(n)}" for name, n in sorted(self.notes.items())]
        lines += ["", "Small-scale results select candidates for the pilot; they are not capability claims."]
        return "\n".join(lines)


# ----------------------------------------------------------------- candidates
#: Keys of a variant's top-level ``tournament:`` mapping (runner directives; ``load_config`` ignores the mapping).
#: ``match_active: <variant>`` re-fits ``moe.expert_hidden`` on the current base so the candidate's active parameters
#: (excluding the head) match that sibling variant's on the same base (:func:`fit_isoactive`).
TOURNAMENT_DIRECTIVES = frozenset({"match_active"})
#: A re-fitted iso-active arm further than this from its reference is reported as not iso-active.
ISOACTIVE_TOLERANCE = 0.01


def variant_overrides(path: str | Path) -> dict:
    data = _read(Path(path))
    data.pop("extends", None)
    data.pop("tournament", None)
    return data


def variant_directives(path: str | Path) -> dict:
    """The variant's ``tournament:`` directives (validated; ``{}`` when it has none)."""
    d = _read(Path(path)).get("tournament") or {}
    if not isinstance(d, dict) or set(d) - TOURNAMENT_DIRECTIVES:
        raise ValueError(f"{path}: tournament directives must be a mapping with keys in {sorted(TOURNAMENT_DIRECTIVES)}")
    if "match_active" in d and not (isinstance(d["match_active"], str) and d["match_active"]):
        raise ValueError(f"{path}: tournament.match_active must name a sibling variant file (without .yaml)")
    return d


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

    A variant that sets ``attention.rotary_dims`` (e.g. ``nope_globals``) without naming ``mtp.rotary_dims`` keeps
    the MTP draft layer's RoPE as it is on the base, so the arm's MTP loss and draft acceptance are not confounded.
    """
    if "rotary_dims" not in (overrides.get("attention") or {}) or "rotary_dims" in (overrides.get("mtp") or {}):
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


def _fit(base: M63Config, overrides: dict) -> dict:
    merged = fit_mtp_rotary(_deep_merge(base.to_dict(), overrides), base, overrides)
    return fit_recurrent_width(fit_loop(fit_anchors(merged)))


def build_candidates(base: M63Config, variants: Sequence[str | Path]) -> list[Candidate]:
    out = []
    targets: dict[str, float] = {}  # match_active reference -> its active parameters on this base
    for v in variants:
        ov = variant_overrides(v)
        merged = _fit(base, ov)
        fits: list[str] = []
        asked, g = (ov.get("gdn") or {}).get("value_heads"), merged["gdn"]
        if asked and (g["value_heads"] or g["heads"]) != asked:
            fits.append(f"gdn.value_heads {asked} -> {g['value_heads'] or g['heads']} (a multiple of this base's "
                        f"{g['heads']} key heads)")
        ref_name = variant_directives(v).get("match_active")
        if ref_name:
            ref_path = Path(v).parent / f"{ref_name}.yaml"
            if not ref_path.is_file():
                raise ValueError(f"{v}: tournament.match_active names {ref_name!r}, but {ref_path} does not exist")
            if variant_directives(ref_path).get("match_active"):
                raise ValueError(f"{v}: match_active reference {ref_name!r} must not itself use match_active")
            if ref_name not in targets:
                targets[ref_name] = _active(_fit(base, variant_overrides(ref_path)))
            target = targets[ref_name]
            before = merged["moe"]["expert_hidden"]
            merged, resid = fit_isoactive(merged, target)
            after = merged["moe"]["expert_hidden"]
            ov = _deep_merge(ov, {"moe": {"expert_hidden": after}})  # report what actually ran
            fits.append(f"moe.expert_hidden {before} -> {after} to match {ref_name}'s {target / 1e6:.2f}M active "
                        f"parameters ({resid:+.2%})")
            if abs(resid) > ISOACTIVE_TOLERANCE:
                fits.append(f"NOT iso-active: {resid:+.1%} from {ref_name} even after re-fitting (the expert width "
                            "cannot absorb the difference on this base)")
        out.append(Candidate(Path(v).stem, from_dict(merged), ov, fits))
    return out


#: Sections the text tournament never exercises (the multimodal front end is disabled).
TEXT_INERT_SECTIONS = frozenset({"multimodal"})
#: Memory settings that only act when memory updates happen (``segmented_memory=True``).
PACKED_INERT_MEMORY = frozenset({"decay_target", "max_eta", "max_theta", "max_alpha", "grad_clip", "update_segment_tokens"})


def _unexercised(overrides: dict, segmented_memory: bool) -> list[str]:
    out = [f"{sec} overrides (needs media data)" for sec in sorted(TEXT_INERT_SECTIONS & set(overrides))]
    mem = overrides.get("memory") or {}
    if not segmented_memory and isinstance(mem, dict) and PACKED_INERT_MEMORY & set(mem):
        out.append(f"memory.{', memory.'.join(sorted(PACKED_INERT_MEMORY & set(mem)))} (needs --segmented-memory)")
    return out


def _default_batch(cfg: M63Config, cursor: int, batch: int, seq_len: int, seed: int):
    return synthetic_batch(cfg, cursor, batch, seq_len, seed)


# -------------------------------------------------------------------- running
def _pareto(rows: list[CandidateResult], loss_tol: float, tpot_rel_tol: float) -> None:
    """Noise-aware Pareto front on (eval loss, TPOT, KV bytes/token).

    ``j`` dominates ``i`` only if it is no worse on every metric (within tolerance) and better than
    ``i`` by more than the tolerance on at least one — so measurement noise cannot pick a winner.
    A candidate with a pending post-SFT gate (e.g. NoPE) never dominates one without: it cannot be
    adopted on pre-training loss, so it must not knock adoptable candidates off the front either.
    """
    def tols(r: CandidateResult) -> tuple[float, float, float]:
        return (loss_tol, tpot_rel_tol * r.tpot_ms, 0.0)

    pts = [(r.eval_loss, r.tpot_ms, r.kv_bytes_per_token) for r in rows]
    for i, r in enumerate(rows):
        t = tols(r)
        r.pareto = r.systems_pass and not any(
            rows[j].systems_pass
            and (not rows[j].pending_gates or bool(r.pending_gates))
            and all(a <= b + tk for a, b, tk in zip(pts[j], pts[i], t))
            and any(a < b - tk for a, b, tk in zip(pts[j], pts[i], t))
            for j in range(len(rows)) if j != i)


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
) -> TournamentReport:
    """Run the tournament.

    ``segmented_memory=True`` trains and evaluates every candidate segment by segment so
    neural-memory updates actually happen (required for memory ablations such as
    ``decay_target``; packed training only ever reads the initial memory). Pareto dominance
    uses ``loss_tolerance`` (default: the median bootstrap CI half-width, or the median
    seed-to-seed standard deviation when ``seeds > 1`` and that is larger) and a relative TPOT
    tolerance, with TPOT the median of ``timing_repeats`` measurements. ``seeds`` trains each
    candidate with seeds ``seed .. seed + seeds - 1`` on the same held-out batches.
    """
    if budget not in ("positions", "flops"):
        raise ValueError("budget must be 'positions' or 'flops'")
    if seeds < 1:
        raise ValueError("seeds must be >= 1")
    skipped: dict[str, str] = {}
    notes: dict[str, list[str]] = {}
    runnable = []
    seen: dict[str, str] = {}  # config fingerprint -> first candidate with it
    twin: dict[str, str] = {}  # skipped duplicate -> the candidate that runs in its place
    for c in candidates:
        if c.overrides and set(c.overrides) <= TEXT_INERT_SECTIONS:
            skipped[c.name] = ("only changes " + ", ".join(sorted(c.overrides)) + "; this runner trains text with the "
                               "front end disabled, so it would tie its base. Score it on media data.")
            continue
        fp = c.cfg.fingerprint()
        if fp in seen:  # e.g. kda_width_half on proxy_faithful, whose base already runs 0.5x recurrent width
            skipped[c.name] = (f"identical to {seen[fp]} on this base (same configuration after re-fitting), so "
                               "ranking both would only measure noise")
            twin[c.name] = seen[fp]
            continue
        seen[fp] = c.name
        unexercised = _unexercised(c.overrides, segmented_memory)
        if unexercised:
            notes[c.name] = unexercised
        runnable.append(c)
    candidates = runnable
    if not candidates:
        raise ValueError("no candidates" + (f" this runner can distinguish (skipped: {sorted(skipped)})" if skipped else ""))
    vocab = {c.cfg.model.vocab_size for c in candidates}
    if len(vocab) != 1:
        raise ValueError("candidates must share a vocabulary (matched tokenizer)")
    manifests = {c.name: build_manifest(c.cfg) for c in candidates}

    def train_active(c: Candidate) -> float:  # expected active parameters per position, extra loop passes included
        return manifests[c.name].active_excl_head + (c.cfg.expected_train_passes() - 1) * manifests[c.name].loop_extra_active(c.cfg)

    ref = twin.get(reference, reference) or candidates[0].name
    ref_active = train_active(next(c for c in candidates if c.name == ref))
    results: list[CandidateResult] = []
    eval_seed = seed + 1  # held-out batches are identical for every candidate and every training seed
    for c in candidates:
        man = manifests[c.name]
        S = seq_len or c.cfg.training.seq_len
        n_steps = steps if budget == "positions" else max(1, round(steps * ref_active / train_active(c)))
        cfg = c.cfg.replace(multimodal={"enabled": False})

        def train_one(train_seed: int, cfg=cfg, S=S, n_steps=n_steps):
            torch.manual_seed(train_seed)
            model = M63Omni(cfg)
            trainer = Trainer(model, lambda cur: batch_fn(cfg, cur, batch, S, train_seed), total_positions=n_steps * batch * S,
                              segmented_memory=segmented_memory)
            t0 = time.perf_counter()
            hist = trainer.fit(n_steps)
            model.eval()
            return model, trainer, hist, time.perf_counter() - t0

        def eval_losses(model, passes: Optional[int] = None, cfg=cfg, S=S) -> list[float]:
            out_losses = []
            with torch.no_grad():
                for j in range(eval_batches):
                    b = as_batch(batch_fn(cfg, 10**7 + j, batch, S, eval_seed))
                    if segmented_memory:
                        out = model.forward_segmented(b.input_ids, b.labels, loop_passes=passes)
                    else:
                        out = model(b.input_ids, labels=b.labels, segment_ids=b.segment_ids, position_ids=b.position_ids,
                                    reset_mask=b.reset_mask, loop_passes=passes)
                    out_losses.append(float(out.lm_loss))
            return out_losses

        model, trainer, hist, train_s = train_one(seed)
        losses = eval_losses(model)
        seed_losses = [float(np.mean(losses))]
        alarm_set = {a for h in hist for a in h["alarms"]}
        for extra in range(1, seeds):
            m2, _, h2, _ = train_one(seed + extra)
            more = eval_losses(m2)
            losses += more
            seed_losses.append(float(np.mean(more)))
            alarm_set |= {a for h in h2 for a in h["alarms"]}
        loop_eval = {}
        if cfg.loop.enabled:
            loop_eval = {p: float(np.mean(eval_losses(model, p))) for p in range(1, cfg.loop.max_passes + 1)}
        mean, lo, hi = bootstrap_ci(losses, seed=seed)
        if seeds > 1:
            mean = float(np.mean(seed_losses))  # each seed weighs the same
        effs = [measure(model, prompt_tokens=min(64, max(cfg.model.context_targets) - 16), new_tokens=8, seed=seed)
                for _ in range(max(1, timing_repeats))]
        eff = sorted(effs, key=lambda e: e.tpot_ms)[len(effs) // 2]
        alarms = sorted(alarm_set)
        r = CandidateResult(
            name=c.name, overrides=c.overrides, resident_params=man.total, active_params=man.active_excl_head,
            steps=n_steps, positions=trainer.state.positions, train_flops=6.0 * train_active(c) * trainer.state.positions,
            first_loss=hist[0]["lm"], final_loss=hist[-1]["lm"], eval_loss=mean, eval_ci=(min(lo, mean), max(hi, mean)),
            train_tokens_per_s=trainer.state.positions / max(train_s, 1e-9), prefill_tok_s=eff.prefill_tok_s,
            tpot_ms=eff.tpot_ms, kv_bytes_per_token=eff.kv_bytes_per_token_measured, recurrent_bytes=eff.recurrent_bytes,
            router_max_over_mean=hist[-1]["max_over_mean"], alarms=alarms, loop_eval=loop_eval,
            seed_losses=seed_losses, seed_std=float(np.std(seed_losses, ddof=1)) if seeds > 1 else 0.0,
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
            log(f"{c.name}: eval {mean:.4f} [{lo:.4f}, {hi:.4f}] tpot {r.tpot_ms:.2f} ms kv {r.kv_bytes_per_token:.0f} B/tok")
    seed_std_median = 0.0
    if seeds > 1:
        stds = sorted(r.seed_std for r in results)
        seed_std_median = stds[len(stds) // 2]
    if loss_tolerance is None:
        halves = sorted((r.eval_ci[1] - r.eval_ci[0]) / 2 for r in results)
        loss_tolerance = max(halves[len(halves) // 2], seed_std_median)
    _pareto(results, loss_tolerance, tpot_rel_tolerance)
    base = candidates[0].cfg
    rep = TournamentReport(base.fingerprint(), budget, results, mode="segmented memory" if segmented_memory else "packed",
                           skipped=skipped, notes=notes, data="synthetic" if batch_fn is _default_batch else "custom",
                           seeds=seeds, fits={c.name: list(c.fits) for c in candidates if c.fits})
    rep.tolerances = {"eval_loss": loss_tolerance, "tpot_relative": tpot_rel_tolerance}
    if seeds > 1:
        rep.tolerances["seed_std_median"] = seed_std_median
    return rep


def write_report(rep: TournamentReport, json_path: Optional[str] = None, md_path: Optional[str] = None) -> None:
    if json_path:
        Path(json_path).write_text(json.dumps(rep.to_dict(), indent=2, default=float) + "\n")
    if md_path:
        Path(md_path).write_text(rep.to_markdown() + "\n")
