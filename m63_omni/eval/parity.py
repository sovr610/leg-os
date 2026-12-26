"""Instruction-following parity gate: the omni model vs a text-only control (docs/IMPROVEMENTS.md §1, §4).

Peer omni models regressed on instruction following after multimodal training
(IFEval −3.7 to −7.2 points), and instruction following and tool calling are
this orchestrator's core skills. The gate compares a *candidate* (the
multimodal model) with a *text-only control* — the same configuration with the
multimodal front end disabled, trained on the candidate's text/code stream —
on the same IFEval prompts and BFCL items, scored by the same scorers.

It is a paired **non-inferiority** test. For each metric the difference
``candidate − control`` (in points) gets a one-sided lower confidence bound by
bootstrap over items, and the verdict is:

* ``pass`` — the lower bound is above ``−margin``: the candidate is shown to be
  no more than ``margin`` points worse;
* ``fail`` — the point estimate is already below ``−margin``;
* ``inconclusive`` — neither: the evidence is too thin to decide (more prompts,
  or several sampled responses per prompt, are needed). Only ``pass`` passes.

Metrics: IFEval prompt-level strict (bootstrap over prompts), IFEval
instruction-level strict (cluster bootstrap over prompts), and BFCL overall
(unweighted mean of category accuracies, bootstrap stratified by category). In
addition no single BFCL category may drop by more than ``bfcl_category_points``
(point estimate), so an aggregate cannot hide, e.g., a collapse in declining
irrelevant calls. Both scorers must pass their self-tests first.

The margins are this project's proposal, to be confirmed after the pilot like
the other product gates. At the official set sizes (541 IFEval prompts, ~1,700
BFCL AST items) a 2-point margin needs low disagreement between the two models
to resolve; ``inconclusive`` says so instead of guessing.

**Agentic and editing evals** (``docs/RESEARCH_2026-12.md`` §7.4, §14 #5) join
the same paired machinery when their evidence is supplied; IFEval and BFCL stay
the only required evidence unless ``required`` names more:

* BFCL executable categories count as single-turn categories; BFCL multi-turn
  results get their own metric, "BFCL multi-turn (mean of categories)", and the
  per-category floor covers every category;
* τ²-bench: pass^k per task (``k`` in ``tau2_k``, default 1), paired by task,
  stratified by domain (mean of domain means); a note says when the arms' results
  record different user simulators or agent harnesses, or record none;
* Timeline-Bench: per-task resolve rate, paired by task;
* FrontierCutBench: the L1 (deterministic) tier's per-task resolve rate is the
  gated metric; L2/L3 mean-score differences are reported as notes (tracked);
* EditGround: the share of edit points within ±1 frame after snapping, paired
  by item (and mean temporal IoU for span items).

Their margins (5 points for τ²-bench, Timeline-Bench and FrontierCutBench L1,
whose official sets have 50-225 tasks; 2 points for BFCL multi-turn and
EditGround) are proposals [D] like the others. Without enough tasks or trials
these metrics come out ``inconclusive``, which blocks a release that supplies
them, so supply them once the sets are large enough to decide.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from . import bfcl, ifeval

VERDICTS = ("pass", "inconclusive", "fail")
EVALS = ("ifeval", "bfcl", "tau2", "timeline_bench", "frontiercut", "editground")
DEFAULT_REQUIRED = ("ifeval", "bfcl")


@dataclass(frozen=True)
class ParityMargins:
    ifeval_prompt_strict: float = 2.0  # points
    ifeval_instruction_strict: float = 2.0
    bfcl_overall: float = 2.0
    bfcl_category_points: float = 5.0  # largest allowed point-estimate drop in any single BFCL category
    confidence: float = 0.95  # one-sided
    bfcl_multi_turn: float = 2.0
    tau2_pass_k: float = 5.0
    timeline_bench: float = 5.0
    frontiercut_l1: float = 5.0
    editground_within_1_frame: float = 2.0


@dataclass
class ParityMetric:
    name: str
    candidate: float  # points
    control: float
    diff: float  # candidate - control
    lower: float  # one-sided lower confidence bound on diff
    margin: float
    n: int
    verdict: str = ""

    def __post_init__(self) -> None:
        if not self.verdict:
            if self.lower >= -self.margin:
                self.verdict = "pass"
            elif self.diff < -self.margin:
                self.verdict = "fail"
            else:
                self.verdict = "inconclusive"


@dataclass
class ParityReport:
    metrics: list[ParityMetric] = field(default_factory=list)
    category_diffs: dict[str, float] = field(default_factory=dict)  # BFCL per-category diff, points
    failures: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    margins: dict = field(default_factory=dict)

    @property
    def verdict(self) -> str:
        if self.failures or any(m.verdict == "fail" for m in self.metrics):
            return "fail"
        if any(m.verdict == "inconclusive" for m in self.metrics):
            return "inconclusive"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.verdict == "pass"

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "passed": self.passed, "metrics": [asdict(m) for m in self.metrics],
                "category_diffs": self.category_diffs, "failures": self.failures, "notes": self.notes,
                "margins": self.margins}

    @classmethod
    def from_dict(cls, d: dict) -> "ParityReport":
        return cls([ParityMetric(**m) for m in d["metrics"]], dict(d.get("category_diffs", {})),
                   list(d.get("failures", [])), list(d.get("notes", [])), dict(d.get("margins", {})))

    def to_markdown(self) -> str:
        lines = [f"# Instruction-following parity vs text-only control — {self.verdict.upper()}", "",
                 "| metric | n | candidate | control | diff | one-sided bound | margin | verdict |",
                 "|---|---:|---:|---:|---:|---:|---:|---|"]
        for m in self.metrics:
            lines.append(f"| {m.name} | {m.n} | {m.candidate:.1f} | {m.control:.1f} | {m.diff:+.1f} | {m.lower:+.1f} | "
                         f"-{m.margin:.1f} | {m.verdict} |")
        if self.category_diffs:
            lines += ["", "BFCL per category (candidate − control, points): "
                      + ", ".join(f"{c} {d:+.1f}" for c, d in sorted(self.category_diffs.items()))]
        lines += [f"- FAIL: {f}" for f in self.failures] + [f"- note: {n}" for n in self.notes]
        if self.verdict == "inconclusive":
            lines.append("- inconclusive: the evidence cannot yet show the drop is within the margin; add prompts or "
                         "sample several responses per prompt, then rerun")
        return "\n".join(lines)


# ------------------------------------------------------------------ bootstrap
def _lower_bound(boot: np.ndarray, confidence: float) -> float:
    return float(np.quantile(boot, 1.0 - confidence))


def _paired_mean(a: np.ndarray, b: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, np.ndarray]:
    d = a - b
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    return float(d.mean()), d[idx].mean(axis=1)


def _paired_ratio(num_a: np.ndarray, num_b: np.ndarray, den: np.ndarray, n_boot: int,
                  rng: np.random.Generator) -> tuple[float, np.ndarray]:
    """(sum a - sum b) / sum den with prompts (clusters) resampled together."""
    idx = rng.integers(0, den.size, size=(n_boot, den.size))
    boot = (num_a[idx].sum(1) - num_b[idx].sum(1)) / den[idx].sum(1)
    return float((num_a.sum() - num_b.sum()) / den.sum()), boot


def _stratified_mean_of_means(groups: dict[str, tuple[np.ndarray, np.ndarray]], n_boot: int,
                              rng: np.random.Generator) -> tuple[float, np.ndarray]:
    point, boot = [], np.zeros(n_boot)
    for a, b in groups.values():
        p, bs = _paired_mean(a, b, n_boot, rng)
        point.append(p)
        boot += bs
    return float(np.mean(point)), boot / len(groups)


# ----------------------------------------------------------------------- gate
class InstructionParityGate:
    def __init__(self, margins: ParityMargins = ParityMargins(), *, n_boot: int = 4000, seed: int = 0,
                 run_self_tests: bool = True, required: Sequence[str] = DEFAULT_REQUIRED,
                 tau2_k: Sequence[int] = (1,)) -> None:
        self.margins, self.n_boot, self.seed, self.run_self_tests = margins, n_boot, seed, run_self_tests
        unknown = sorted(set(required) - set(EVALS))
        if unknown:
            raise ValueError(f"unknown parity evals {unknown}; choose from {EVALS}")
        if not tau2_k or any(int(k) < 1 for k in tau2_k):
            raise ValueError("tau2_k must list integers >= 1")
        self.required, self.tau2_k = tuple(required), tuple(int(k) for k in tau2_k)

    def evaluate(
        self,
        *,
        ifeval_candidate: Optional[Sequence[ifeval.IFEvalResult]] = None,
        ifeval_control: Optional[Sequence[ifeval.IFEvalResult]] = None,
        bfcl_candidate: Optional[Sequence[bfcl.BFCLResult]] = None,
        bfcl_control: Optional[Sequence[bfcl.BFCLResult]] = None,
        tau2_candidate: Optional[Sequence[Any]] = None,
        tau2_control: Optional[Sequence[Any]] = None,
        timeline_bench_candidate: Optional[Mapping[str, float]] = None,
        timeline_bench_control: Optional[Mapping[str, float]] = None,
        frontiercut_candidate: Optional[Mapping[str, tuple[str, float, float]]] = None,
        frontiercut_control: Optional[Mapping[str, tuple[str, float, float]]] = None,
        editground_candidate: Optional[Sequence[Any]] = None,
        editground_control: Optional[Sequence[Any]] = None,
    ) -> ParityReport:
        """Score every benchmark with evidence for both arms. Missing evidence for a required one fails the gate.

        ``tau2_*`` are :class:`~m63_omni.eval.tau2.Tau2Trial` lists, ``timeline_bench_*`` per-task resolve
        rates (:func:`~m63_omni.eval.editbench.tb_task_outcomes`), ``frontiercut_*`` per-task
        ``(tier, resolve rate, mean score)`` (:func:`~m63_omni.eval.editbench.fc_task_outcomes`) and
        ``editground_*`` :class:`~m63_omni.eval.editground.EGResult` lists.
        """
        mg = self.margins
        rep = ParityReport(margins=asdict(mg))
        evidence = {
            "ifeval": (ifeval_candidate, ifeval_control, "IFEval", self._ifeval),
            "bfcl": (bfcl_candidate, bfcl_control, "BFCL", self._bfcl),
            "tau2": (tau2_candidate, tau2_control, "τ²-bench", self._tau2),
            "timeline_bench": (timeline_bench_candidate, timeline_bench_control, "Timeline-Bench", self._timeline_bench),
            "frontiercut": (frontiercut_candidate, frontiercut_control, "FrontierCutBench", self._frontiercut),
            "editground": (editground_candidate, editground_control, "EditGround", self._editground),
        }
        if self.run_self_tests:
            ifeval.self_test()
            bfcl.self_test()
            self._self_test_supplied({k for k, (c, k2, _, _) in evidence.items() if c and k2})
        rng = np.random.default_rng(self.seed)
        not_evaluated = []
        for key, (cand, ctrl, label, fn) in evidence.items():
            if cand and ctrl:
                fn(rep, cand, ctrl, rng)
            elif key in self.required:
                rep.failures.append(f"no {label} evidence for both candidate and control")
            else:
                not_evaluated.append(label)
        if not_evaluated:
            rep.notes.append(f"optional evals not evaluated: {', '.join(not_evaluated)}")
        return rep

    @staticmethod
    def _self_test_supplied(keys: set[str]) -> None:
        if "tau2" in keys:
            from . import tau2

            tau2.self_test()
        if keys & {"timeline_bench", "frontiercut"}:
            from . import editbench

            editbench.self_test()
        if "editground" in keys:
            from . import editground

            editground.self_test()

    def _ifeval(self, rep: ParityReport, cand, ctrl, rng) -> None:
        mg = self.margins
        c, k = ifeval.by_key(cand), ifeval.by_key(ctrl)
        if set(c) != set(k):
            raise ValueError(f"IFEval prompts differ between candidate and control ({len(set(c) ^ set(k))} unmatched); "
                             "the comparison must be paired")
        keys = sorted(c)
        for key in keys:
            if c[key].instruction_ids != k[key].instruction_ids:
                raise ValueError(f"IFEval prompt {key} has different instructions in the two arms")
        a = np.array([c[x].prompt_strict for x in keys], dtype=np.float64)
        b = np.array([k[x].prompt_strict for x in keys], dtype=np.float64)
        diff, boot = _paired_mean(a, b, self.n_boot, rng)
        rep.metrics.append(ParityMetric("IFEval prompt-level strict", 100 * a.mean(), 100 * b.mean(), 100 * diff,
                                        100 * _lower_bound(boot, mg.confidence), mg.ifeval_prompt_strict, len(keys)))
        na = np.array([sum(c[x].strict) for x in keys], dtype=np.float64)
        nb = np.array([sum(k[x].strict) for x in keys], dtype=np.float64)
        den = np.array([len(c[x].strict) for x in keys], dtype=np.float64)
        diff, boot = _paired_ratio(na, nb, den, self.n_boot, rng)
        rep.metrics.append(ParityMetric("IFEval instruction-level strict", 100 * na.sum() / den.sum(),
                                        100 * nb.sum() / den.sum(), 100 * diff, 100 * _lower_bound(boot, mg.confidence),
                                        mg.ifeval_instruction_strict, int(den.sum())))
        miss = sum(r.missing_response for r in cand)
        if miss:
            rep.notes.append(f"{miss} IFEval prompt(s) had no candidate response and count as failures")

    def _bfcl(self, rep: ParityReport, cand, ctrl, rng) -> None:
        mg = self.margins
        c = {r.id: r for r in cand}
        k = {r.id: r for r in ctrl}
        if len(c) != len(cand) or len(k) != len(ctrl):
            raise ValueError("duplicate BFCL item IDs")
        if set(c) != set(k):
            raise ValueError(f"BFCL items differ between candidate and control ({len(set(c) ^ set(k))} unmatched); "
                             "the comparison must be paired")
        groups: dict[str, tuple[list[float], list[float]]] = {}
        for i in sorted(c):
            if c[i].category != k[i].category:
                raise ValueError(f"BFCL item {i} has different categories in the two arms")
            ga, gb = groups.setdefault(c[i].category, ([], []))
            ga.append(float(c[i].correct))
            gb.append(float(k[i].correct))
        arrays = {cat: (np.array(a), np.array(b)) for cat, (a, b) in groups.items()}
        single = {cat: v for cat, v in arrays.items() if cat not in bfcl.MULTI_TURN_CATEGORIES}
        multi = {cat: v for cat, v in arrays.items() if cat in bfcl.MULTI_TURN_CATEGORIES}
        for name, part, margin in (("BFCL overall (mean of categories)", single, mg.bfcl_overall),
                                   ("BFCL multi-turn (mean of categories)", multi, mg.bfcl_multi_turn)):
            if not part:
                continue
            diff, boot = _stratified_mean_of_means(part, self.n_boot, rng)
            cand_overall = float(np.mean([a.mean() for a, _ in part.values()]))
            ctrl_overall = float(np.mean([b.mean() for _, b in part.values()]))
            rep.metrics.append(ParityMetric(name, 100 * cand_overall, 100 * ctrl_overall, 100 * diff,
                                            100 * _lower_bound(boot, mg.confidence), margin,
                                            sum(a.size for a, _ in part.values())))
        if not single:
            rep.failures.append("no single-turn BFCL evidence (only multi-turn results were supplied)")
        for cat, (a, b) in sorted(arrays.items()):
            d = 100 * float(a.mean() - b.mean())
            rep.category_diffs[cat] = d
            if d < -mg.bfcl_category_points:
                rep.failures.append(f"BFCL {cat} dropped {-d:.1f} points (limit {mg.bfcl_category_points:.1f})")
        missing = set(bfcl.CATEGORIES) - set(arrays)
        if missing:
            rep.notes.append(f"BFCL categories not evaluated: {sorted(missing)}")
        if multi or set(arrays) & set(bfcl.EXEC_CATEGORIES):
            try:  # bucketing reads BFCL item IDs; results with other IDs just get no coverage note
                cov = bfcl.summarize_v4(list(cand))["v4_weight_evaluated"]
                rep.notes.append(f"BFCL v4 weight covered by the evaluated buckets: {100 * cov:.0f}%")
            except bfcl.BFCLError:
                pass

    # ------------------------------------------------------------ agentic/editing
    @staticmethod
    def _paired_keys(name: str, c: Mapping, k: Mapping) -> list:
        if set(c) != set(k):
            raise ValueError(f"{name} items differ between candidate and control ({len(set(c) ^ set(k))} unmatched); "
                             "the comparison must be paired")
        if not c:
            raise ValueError(f"no {name} items")
        return sorted(c)

    def _tau2(self, rep: ParityReport, cand, ctrl, rng) -> None:
        from .tau2 import per_task_pass_k

        mg = self.margins
        for kk in self.tau2_k:
            c, k = per_task_pass_k(cand, kk), per_task_pass_k(ctrl, kk)
            keys = self._paired_keys("τ²-bench", c, k)
            groups: dict[str, tuple[list[float], list[float]]] = {}
            for key in keys:
                ga, gb = groups.setdefault(key[0], ([], []))
                ga.append(c[key])
                gb.append(k[key])
            arrays = {d: (np.array(a), np.array(b)) for d, (a, b) in groups.items()}
            diff, boot = _stratified_mean_of_means(arrays, self.n_boot, rng)
            rep.metrics.append(ParityMetric(
                f"τ²-bench pass^{kk} (mean of domains)", 100 * float(np.mean([a.mean() for a, _ in arrays.values()])),
                100 * float(np.mean([b.mean() for _, b in arrays.values()])), 100 * diff,
                100 * _lower_bound(boot, mg.confidence), mg.tau2_pass_k, len(keys)))

    def _simple_paired(self, rep: ParityReport, name: str, c: Mapping[str, float], k: Mapping[str, float], margin: float,
                       rng) -> None:
        keys = self._paired_keys(name, c, k)
        a = np.array([float(c[x]) for x in keys])
        b = np.array([float(k[x]) for x in keys])
        diff, boot = _paired_mean(a, b, self.n_boot, rng)
        rep.metrics.append(ParityMetric(name, 100 * a.mean(), 100 * b.mean(), 100 * diff,
                                        100 * _lower_bound(boot, self.margins.confidence), margin, len(keys)))

    def _timeline_bench(self, rep: ParityReport, cand, ctrl, rng) -> None:
        self._simple_paired(rep, "Timeline-Bench resolve rate", cand, ctrl, self.margins.timeline_bench, rng)

    def _frontiercut(self, rep: ParityReport, cand, ctrl, rng) -> None:
        self._paired_keys("FrontierCutBench", cand, ctrl)
        for t, v in cand.items():
            if ctrl[t][0] != v[0]:
                raise ValueError(f"FrontierCutBench task {t} has different tiers in the two arms")
        l1c = {t: v[1] for t, v in cand.items() if v[0] == "L1"}
        l1k = {t: v[1] for t, v in ctrl.items() if v[0] == "L1"}
        if l1c:
            self._simple_paired(rep, "FrontierCutBench L1 resolve rate", l1c, l1k, self.margins.frontiercut_l1, rng)
        else:
            rep.failures.append("FrontierCutBench evidence has no L1 (deterministic) tasks")
        for tier in ("L2", "L3"):
            ts = [t for t, v in cand.items() if v[0] == tier]
            if ts:
                d = sum(cand[t][2] - ctrl[t][2] for t in ts) / len(ts)
                rep.notes.append(f"FrontierCutBench {tier} mean score (tracked, not gated): {d:+.1f} points over {len(ts)} tasks")

    def _editground(self, rep: ParityReport, cand, ctrl, rng) -> None:
        if len({r.id for r in cand}) != len(cand) or len({r.id for r in ctrl}) != len(ctrl):
            raise ValueError("duplicate EditGround item IDs")
        m = self.margins.editground_within_1_frame
        c = {r.id: float(r.within_1_frame) for r in cand if not r.is_span}
        k = {r.id: float(r.within_1_frame) for r in ctrl if not r.is_span}
        if c or k:
            self._simple_paired(rep, "EditGround within ±1 frame (post-snap)", c, k, m, rng)
        cs = {r.id: float(r.tiou or 0.0) for r in cand if r.is_span}
        ks = {r.id: float(r.tiou or 0.0) for r in ctrl if r.is_span}
        if cs or ks:
            self._simple_paired(rep, "EditGround span tIoU (mean)", cs, ks, m, rng)


def run_parity(
    *,
    ifeval_data: str | Path,
    ifeval_candidate: str | Path,
    ifeval_control: str | Path,
    bfcl_questions: Sequence[str | Path],
    bfcl_answers: Sequence[Optional[str | Path]],
    bfcl_candidate: str | Path,
    bfcl_control: str | Path,
    margins: ParityMargins = ParityMargins(),
    seed: int = 0,
    bfcl_exec_functions: Optional[str] = None,
    bfcl_backends: Sequence[str] = (),
    tau2_candidate: Sequence[str | Path] = (),
    tau2_control: Sequence[str | Path] = (),
    tau2_k: Sequence[int] = (1,),
    timeline_bench_tasks: Optional[str | Path] = None,
    timeline_bench_candidate: Optional[str | Path] = None,
    timeline_bench_control: Optional[str | Path] = None,
    frontiercut_tasks: Optional[str | Path] = None,
    frontiercut_candidate: Optional[str | Path] = None,
    frontiercut_control: Optional[str | Path] = None,
    editground_items: Optional[str | Path] = None,
    editground_candidate: Optional[str | Path] = None,
    editground_control: Optional[str | Path] = None,
    required: Sequence[str] = DEFAULT_REQUIRED,
) -> ParityReport:
    """Score official-format response files for both arms and run the gate.

    BFCL question files may be single-turn, executable or multi-turn (``bfcl_exec_functions``:
    ``"module[:attr]"`` for the executable registry; ``bfcl_backends``: ``"module:Class"`` for
    multi-turn backends beyond the in-repo ones). The agentic and editing files are optional.
    """
    items, skipped = ifeval.load_ifeval(ifeval_data, skip_unsupported=True)
    b_items = [it for q, a in zip(bfcl_questions, bfcl_answers) for it in bfcl.load_bfcl(q, a)]
    backends = bfcl.load_backends(*bfcl_backends)

    def score_bfcl(path: str | Path) -> list[bfcl.BFCLResult]:  # a fresh registry per arm: same call counters
        fns = bfcl.load_exec_functions(bfcl_exec_functions) if bfcl_exec_functions else None
        return bfcl.score_bfcl(b_items, bfcl.load_outputs(path), exec_functions=fns, backends=backends)

    kw: dict[str, Any] = {}
    notes: list[str] = []
    if tau2_candidate and tau2_control:
        from .tau2 import load_tau2_results

        kw["tau2_candidate"] = [t for p in tau2_candidate for t in load_tau2_results(p)]
        kw["tau2_control"] = [t for p in tau2_control for t in load_tau2_results(p)]
        notes += _tau2_meta_notes(kw["tau2_candidate"], kw["tau2_control"])
    if timeline_bench_tasks and timeline_bench_candidate and timeline_bench_control:
        from . import editbench as eb

        tasks = eb.load_timeline_bench_tasks(timeline_bench_tasks)
        rc, rk = eb.load_timeline_bench_runs(timeline_bench_candidate), eb.load_timeline_bench_runs(timeline_bench_control)
        kw["timeline_bench_candidate"], kw["timeline_bench_control"] = eb.tb_task_outcomes(tasks, rc), eb.tb_task_outcomes(tasks, rk)
        notes += _meta_notes("Timeline-Bench", rc, rk)
    if frontiercut_tasks and frontiercut_candidate and frontiercut_control:
        from . import editbench as eb

        tasks = eb.load_frontiercut_tasks(frontiercut_tasks)
        rc, rk = eb.load_frontiercut_runs(frontiercut_candidate), eb.load_frontiercut_runs(frontiercut_control)
        kw["frontiercut_candidate"], kw["frontiercut_control"] = eb.fc_task_outcomes(tasks, rc), eb.fc_task_outcomes(tasks, rk)
        notes += _meta_notes("FrontierCutBench", rc, rk)
    if editground_items and editground_candidate and editground_control:
        from . import editground as eg

        eitems = eg.load_items(editground_items)
        kw["editground_candidate"] = eg.score_editground(eitems, eg.load_predictions(editground_candidate))
        kw["editground_control"] = eg.score_editground(eitems, eg.load_predictions(editground_control))
    rep = InstructionParityGate(margins, seed=seed, required=required, tau2_k=tau2_k).evaluate(
        ifeval_candidate=ifeval.score_ifeval(items, ifeval.load_responses(ifeval_candidate)),
        ifeval_control=ifeval.score_ifeval(items, ifeval.load_responses(ifeval_control)),
        bfcl_candidate=score_bfcl(bfcl_candidate),
        bfcl_control=score_bfcl(bfcl_control),
        **kw,
    )
    if skipped:
        rep.notes.append(f"{len(skipped)} IFEval prompt(s) skipped in both arms (unsupported instruction types)")
    rep.notes.extend(notes)
    return rep


def _meta_notes(name: str, cand_runs: Sequence[Any], ctrl_runs: Sequence[Any]) -> list[str]:
    """Agent scores move with the harness, scaffold, context policy and judge: say when the arms differ."""
    out = []
    for f in ("harness", "scaffold", "context_policy", "judge_model"):
        a = sorted({getattr(r.meta, f) for r in cand_runs})
        b = sorted({getattr(r.meta, f) for r in ctrl_runs})
        if a != b:
            out.append(f"{name}: {f} differs between arms ({a} vs {b}); the comparison may not be like for like")
        elif a == [""]:
            out.append(f"{name}: runs do not record {f}")
    return out


def _tau2_meta_notes(cand: Sequence[Any], ctrl: Sequence[Any]) -> list[str]:
    """τ² scores move with the user simulator and the agent harness (the agent LLM differs between arms by design)."""
    out = []
    for f, what in (("user_llm", "user-simulator LLM"), ("user", "user-simulator implementation"),
                    ("agent", "agent implementation (harness)")):
        a = sorted({getattr(t.meta, f) for t in cand})
        b = sorted({getattr(t.meta, f) for t in ctrl})
        if a != b:
            out.append(f"τ²-bench: {what} differs between arms ({a} vs {b}); the comparison may not be like for like")
        elif a == [""]:
            out.append(f"τ²-bench: results do not record the {what}")
    return out


def write_report(rep: ParityReport, json_path: Optional[str] = None, md_path: Optional[str] = None) -> None:
    if json_path:
        Path(json_path).write_text(json.dumps(rep.to_dict(), indent=2) + "\n")
    if md_path:
        Path(md_path).write_text(rep.to_markdown() + "\n")


def load_report(path: str | Path) -> ParityReport:
    return ParityReport.from_dict(json.loads(Path(path).read_text()))
