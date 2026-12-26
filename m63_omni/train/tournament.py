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
hybrid pattern. A variant's ``scale:`` section is applied to that base too, so
shape changes written as ratios (``moe.routed_experts: 2``) keep their meaning on
every base. Absolute values do not: when a variant changes backbone or active
parameters, KV bytes or recurrent state by a clearly different amount on the run
base than on the base it ``extends`` (:func:`candidate_calibration`), the report
notes it, because the same overrides are then a different experiment.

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

from ..config import GATED_GQA, ConfigError, M63Config, _read, from_dict, load_config, merge_overrides
from ..eval.efficiency import measure
from ..eval.harness import bootstrap_ci
from ..model.m63 import M63Omni
from ..model.manifest import build_manifest
from ..runtime.capacity import gdn_state_bytes, kv_bytes_per_token
from .trainer import Trainer, as_batch, synthetic_batch

BatchFn = Callable[[M63Config, int, int, int, int], Any]  # (cfg, cursor, batch, seq_len, seed) -> batch


@dataclass
class Candidate:
    name: str
    cfg: M63Config
    overrides: dict
    extends: Optional[str] = None  # the base the variant file was written for (its resolved ``extends``)
    base: Optional[M63Config] = None  # the base it was applied to (build_candidates)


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

    @property
    def winners(self) -> list[str]:
        return [r.name for r in self.results if r.pareto and r.systems_pass]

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
                "not_decision_grade_reasons": self.not_decision_grade_reasons}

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
        if self.notes:
            lines += ["", "Not exercised as intended by this run:"]
            lines += [f"- {name}: {'; '.join(n)}" for name, n in sorted(self.notes.items())]
        lines += ["", "Small-scale results select candidates for the pilot; they are not capability claims."]
        return "\n".join(lines)


# ----------------------------------------------------------------- candidates
def variant_overrides(path: str | Path) -> dict:
    data = _read(Path(path))
    data.pop("extends", None)
    return data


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
    expressed as ratios that carry over (``scale:``), or every change agrees within the tolerances.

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
    for k in want_b:
        dw, dg = _change(want_v[k], want_b[k]), _change(got_v[k], got_b[k])
        gap = abs(dg - dw) if math.isfinite(dw) and math.isfinite(dg) else (0.0 if dw == dg else math.inf)
        if gap > CALIBRATION_ABS_TOLERANCE and gap > CALIBRATION_REL_TOLERANCE * abs(dw):
            diff.append(f"{k} {100 * dg:+.1f}% here vs {100 * dw:+.1f}% there")
    if not diff:
        return []
    return [f"written for {where}, where its effect differs: " + "; ".join(diff) + ". Its absolute values make a "
            "different experiment on this base; rank it on its own base (--base)"]


def build_candidates(base: M63Config, variants: Sequence[str | Path]) -> list[Candidate]:
    out = []
    for v in variants:
        ov = _read(Path(v))
        parent = ov.pop("extends", None)
        merged = fit_loop(fit_anchors(merge_overrides(base.to_dict(), ov, where=f"{Path(v).name}: scale")))
        out.append(Candidate(Path(v).stem, from_dict(merged), ov,
                             extends=str((Path(v).parent / parent).resolve()) if parent else None, base=base))
    return out


#: Sections the text tournament never exercises (the multimodal front end is disabled).
TEXT_INERT_SECTIONS = frozenset({"multimodal"})
#: Memory settings that only act when memory updates happen (``segmented_memory=True``).
PACKED_INERT_MEMORY = frozenset({"decay_target", "max_eta", "max_theta", "max_alpha", "grad_clip", "update_segment_tokens"})


def _touched(overrides: dict) -> dict[str, set]:
    """Section -> keys a variant changes, explicitly or through its ``scale:`` section."""
    out: dict[str, set] = {}
    for sec, keys in [(k, v) for k, v in overrides.items() if k != "scale"] + list((overrides.get("scale") or {}).items()):
        out.setdefault(sec, set()).update(keys if isinstance(keys, dict) else ())
    return out


def _unexercised(overrides: dict, segmented_memory: bool) -> list[str]:
    touched = _touched(overrides)
    out = [f"{sec} overrides (needs media data)" for sec in sorted(TEXT_INERT_SECTIONS & set(touched))]
    mem = touched.get("memory", set())
    if not segmented_memory and PACKED_INERT_MEMORY & mem:
        out.append(f"memory.{', memory.'.join(sorted(PACKED_INERT_MEMORY & mem))} (needs --segmented-memory)")
    return out


def _default_batch(cfg: M63Config, cursor: int, batch: int, seq_len: int, seed: int):
    return synthetic_batch(cfg, cursor, batch, seq_len, seed)


# -------------------------------------------------------------------- running
def _pareto(rows: list[CandidateResult], loss_tol: float, tpot_rel_tol: float) -> None:
    """Noise-aware Pareto front on (eval loss, TPOT, KV bytes/token).

    ``j`` dominates ``i`` only if it is no worse on every metric (within tolerance) and better than
    ``i`` by more than the tolerance on at least one — so measurement noise cannot pick a winner.
    """
    def tols(r: CandidateResult) -> tuple[float, float, float]:
        return (loss_tol, tpot_rel_tol * r.tpot_ms, 0.0)

    pts = [(r.eval_loss, r.tpot_ms, r.kv_bytes_per_token) for r in rows]
    for i, r in enumerate(rows):
        t = tols(r)
        r.pareto = r.systems_pass and not any(
            rows[j].systems_pass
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
    for c in candidates:
        if c.overrides and set(_touched(c.overrides)) <= TEXT_INERT_SECTIONS:
            skipped[c.name] = ("only changes " + ", ".join(sorted(_touched(c.overrides))) + "; this runner trains text "
                               "with the front end disabled, so it would tie its base. Score it on media data.")
            continue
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
    footprints: dict = {}
    for c in candidates:  # variants written for another base whose absolute values change the experiment here
        calibration = candidate_calibration(c, footprints, manifests[c.name])
        if calibration:
            notes[c.name] = notes.get(c.name, []) + calibration

    def train_active(c: Candidate) -> float:  # expected active parameters per position, extra loop passes included
        return manifests[c.name].active_excl_head + (c.cfg.expected_train_passes() - 1) * manifests[c.name].loop_extra_active(c.cfg)

    ref = reference or candidates[0].name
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
                        out = model.forward_segmented(b.input_ids, b.labels, loop_passes=passes, trust_ids=b.trust_ids)
                    else:
                        out = model(b.input_ids, labels=b.labels, segment_ids=b.segment_ids, position_ids=b.position_ids,
                                    reset_mask=b.reset_mask, loop_passes=passes, trust_ids=b.trust_ids)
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
            loop_eval = {p: float(np.mean(eval_losses(model, p))) for p in cfg.loop_pass_counts()}
        mean, lo, hi = bootstrap_ci(losses, seed=seed)
        if seeds > 1:
            mean = float(np.mean(seed_losses))  # each seed weighs the same
        effs = [measure(model, prompt_tokens=min(64, max(cfg.model.context_targets) - 16), new_tokens=8, seed=seed)
                for _ in range(max(1, timing_repeats))]
        eff = sorted(effs, key=lambda e: e.tpot_ms)[len(effs) // 2]
        alarms = sorted(alarm_set)
        r = CandidateResult(
            name=c.name, overrides=c.overrides, resident_params=man.total,
            active_params=man.per_token_active(c.cfg, include_head=False),
            steps=n_steps, positions=trainer.state.positions, train_flops=6.0 * train_active(c) * trainer.state.positions,
            first_loss=hist[0]["lm"], final_loss=hist[-1]["lm"], eval_loss=mean, eval_ci=(min(lo, mean), max(hi, mean)),
            train_tokens_per_s=trainer.state.positions / max(train_s, 1e-9), prefill_tok_s=eff.prefill_tok_s,
            tpot_ms=eff.tpot_ms, kv_bytes_per_token=eff.kv_bytes_per_token_measured, recurrent_bytes=eff.recurrent_bytes,
            router_max_over_mean=hist[-1]["max_over_mean"], alarms=alarms, loop_eval=loop_eval,
            seed_losses=seed_losses, seed_std=float(np.std(seed_losses, ddof=1)) if seeds > 1 else 0.0,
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
                           seeds=seeds)
    rep.tolerances = {"eval_loss": loss_tolerance, "tpot_relative": tpot_rel_tolerance}
    if seeds > 1:
        rep.tolerances["seed_std_median"] = seed_std_median
    return rep


def write_report(rep: TournamentReport, json_path: Optional[str] = None, md_path: Optional[str] = None) -> None:
    if json_path:
        Path(json_path).write_text(json.dumps(rep.to_dict(), indent=2, default=float) + "\n")
    if md_path:
        Path(md_path).write_text(rep.to_markdown() + "\n")
