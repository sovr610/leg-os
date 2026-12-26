"""Video-editing agent benchmarks: Timeline-Bench and FrontierCutBench adapters, plus deterministic timeline checks.

**Timeline-Bench** (arXiv 2609.35143, Sep 2026): 56 raw-footage → final-cut
tasks. Each task has tests in four kinds — *delivery*, *content*, *brief* and a
*calibrated quality* test (a judge panel calibrated on 2,582 blind editor
judgments). A run is **resolved** only when every test passes; the best agent
resolved 26.8%, and 562 of 771 unresolved runs failed *only* the quality test.
**FrontierCutBench** (arXiv 2612.29424, Dec 2026): 225 tasks in 9 categories and
three determinacy tiers (L1 deterministic, L2, L3), scored 0-100; no agent
reaches 60/100, and failures are tagged as signal or collateral defects,
temporal boundary errors and narrative omissions (``docs/research/2026-12/
E_multimodal.md`` F9, §4.4).

Neither benchmark's data is redistributable here (Timeline-Bench uses purchased
EditStock packages; FrontierCutBench's licence is unchecked), and their release
file layouts were not available offline. This module therefore defines a
documented local JSONL format that carries what the papers describe; convert
the official task files and verifier outputs into it:

* Timeline-Bench tasks: ``{"task_id", "skills": [...], "brief": str, "tests":
  [{"test_id", "kind": "delivery"|"content"|"brief"|"quality", "check": {...}?}]}``;
  runs: ``{"task_id", "run_id", "verdicts": {test_id: bool}, "meta": {"agent",
  "harness", "scaffold", "context_policy", "judge_model"}}``.
* FrontierCutBench tasks: ``{"task_id", "category", "tier": "L1"|"L2"|"L3",
  "pass_score": 100.0?}``; runs: ``{"task_id", "run_id", "score": 0-100,
  "failure_tags": [...], "meta": {...}}``.

A missing verdict fails its test (never a skip); a verdict must be a JSON boolean
(a string such as ``"false"`` or ``"fail"`` is rejected, never read as a pass);
every report carries the run metadata (harness, scaffold, context policy, judge model), because agent scores
move with them (§7.4).

For the in-house editing-workflow suite, which copies Timeline-Bench's test
taxonomy, :func:`run_checks` evaluates deterministic ``check`` specs directly on
an M63 timeline (:mod:`m63_omni.agent.timeline`), and :func:`calibrated_quality`
implements a z-scored judge panel with a tie margin: each judge's scores are
standardised with that judge's calibration mean and standard deviation, and
the candidate passes when its mean z-score is at least the reference edit's
minus the tie margin (this module's reading of the protocol; fit the margin to
human win-or-tie rates).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from ..agent.timeline import Timeline, TimelineError, validate_timeline

__all__ = [
    "TB_TEST_KINDS", "FC_CATEGORIES", "FC_TIERS", "FC_FAILURE_TAGS", "EditBenchError", "RunMeta", "TBTest", "TBTask",
    "TBRun", "score_timeline_bench", "load_timeline_bench_tasks", "load_timeline_bench_runs", "FCTask", "FCRun",
    "score_frontiercut", "load_frontiercut_tasks", "load_frontiercut_runs", "CHECKS", "run_checks",
    "calibrated_quality", "temporal_iou", "synthetic_timeline_bench", "synthetic_frontiercut", "write_jsonl",
    "self_test",
]

TB_TEST_KINDS = ("delivery", "content", "brief", "quality")
FC_CATEGORIES = ("highlight_extraction", "interview_fine_cut", "music_beat_editing", "multi_camera_directing",
                 "long_form_summarisation", "restoration", "matting", "motion_graphics_replication", "doc_to_video")
FC_TIERS = ("L1", "L2", "L3")
FC_FAILURE_TAGS = ("signal_defect", "collateral_defect", "temporal_boundary", "narrative_omission")


class EditBenchError(ValueError):
    pass


@dataclass(frozen=True)
class RunMeta:
    """What every agent-eval report must record (``docs/RESEARCH_2026-12.md`` §7.4)."""

    agent: str = ""
    harness: str = ""
    scaffold: str = ""
    context_policy: str = ""
    judge_model: str = ""

    @classmethod
    def from_dict(cls, d: Optional[Mapping[str, Any]]) -> "RunMeta":
        d = d or {}
        return cls(*(str(d.get(k, "")) for k in ("agent", "harness", "scaffold", "context_policy", "judge_model")))

    def to_dict(self) -> dict[str, str]:
        return {"agent": self.agent, "harness": self.harness, "scaffold": self.scaffold,
                "context_policy": self.context_policy, "judge_model": self.judge_model}


def _meta_summary(metas: Iterable[RunMeta]) -> dict[str, list[str]]:
    out: dict[str, set[str]] = {}
    for m in metas:
        for k, v in m.to_dict().items():
            out.setdefault(k, set()).add(v)
    return {k: sorted(v) for k, v in out.items()}


def _jsonl(path: str | Path, what: str, hint: str) -> list[dict]:
    p = Path(path)
    if not p.exists():
        raise EditBenchError(f"{what} file not found: {p}. {hint}")
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(rows: Iterable[Mapping[str, Any]], path: str | Path) -> None:
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


# ================================================================ Timeline-Bench
_TB_HINT = ("Timeline-Bench tasks and verifier outputs are not redistributed here; convert the released tasks, "
            "verifier and per-run results (arXiv 2609.35143) to the format in m63_omni/eval/editbench.py.")


@dataclass(frozen=True)
class TBTest:
    test_id: str
    kind: str
    check: Optional[Mapping[str, Any]] = None  # deterministic spec for run_checks (in-house tasks)

    def __post_init__(self) -> None:
        if self.kind not in TB_TEST_KINDS:
            raise EditBenchError(f"test {self.test_id}: kind must be one of {TB_TEST_KINDS}, got {self.kind!r}")
        if self.check is not None and self.check.get("type") not in CHECKS:
            raise EditBenchError(f"test {self.test_id}: unknown check type {self.check.get('type')!r}")


@dataclass(frozen=True)
class TBTask:
    task_id: str
    tests: tuple[TBTest, ...]
    skills: tuple[str, ...] = ()
    brief: str = ""

    def __post_init__(self) -> None:
        if not self.tests:
            raise EditBenchError(f"task {self.task_id}: no tests")
        ids = [t.test_id for t in self.tests]
        if len(set(ids)) != len(ids):
            raise EditBenchError(f"task {self.task_id}: duplicate test IDs")


@dataclass(frozen=True)
class TBRun:
    task_id: str
    run_id: str
    verdicts: Mapping[str, bool]
    meta: RunMeta = RunMeta()

    def __post_init__(self) -> None:
        bad = {k: v for k, v in self.verdicts.items() if not isinstance(v, bool)}
        if bad:
            k, v = next(iter(bad.items()))
            raise EditBenchError(f"task {self.task_id}, run {self.run_id}: verdict for test {k!r} is {v!r}; verdicts "
                                 f"must be JSON booleans (true/false), so convert the verifier's output first "
                                 f"({len(bad)} non-boolean verdict(s) in this run)")


def _tb_task(d: Mapping[str, Any]) -> TBTask:
    return TBTask(str(d["task_id"]), tuple(TBTest(str(t["test_id"]), t["kind"], t.get("check")) for t in d["tests"]),
                  tuple(d.get("skills", ())), str(d.get("brief", "")))


def load_timeline_bench_tasks(path: str | Path) -> list[TBTask]:
    return [_tb_task(d) for d in _jsonl(path, "Timeline-Bench task", _TB_HINT)]


def load_timeline_bench_runs(path: str | Path) -> list[TBRun]:
    rows = _jsonl(path, "Timeline-Bench run", _TB_HINT)
    return [TBRun(str(r["task_id"]), str(r.get("run_id", i)), {str(k): v for k, v in r["verdicts"].items()},
                  RunMeta.from_dict(r.get("meta"))) for i, r in enumerate(rows)]


def tb_resolved(task: TBTask, run: TBRun) -> tuple[bool, list[str]]:
    """``(resolved, failed test kinds)``; a test with no verdict fails."""
    failed = [t.kind for t in task.tests if not run.verdicts.get(t.test_id, False)]
    return not failed, failed


def score_timeline_bench(tasks: Sequence[TBTask], runs: Sequence[TBRun]) -> dict[str, Any]:
    """Resolve rate (all tests pass), failure shares per test kind, "fails only quality", per-skill rates."""
    by_id = {t.task_id: t for t in tasks}
    if len(by_id) != len(tasks):
        raise EditBenchError("duplicate Timeline-Bench task IDs")
    if not runs:
        raise EditBenchError("no Timeline-Bench runs")
    unknown = sorted({r.task_id for r in runs} - set(by_id))
    if unknown:
        raise EditBenchError(f"runs for unknown tasks: {unknown[:5]}")
    resolved = 0
    kind_fail = {k: 0 for k in TB_TEST_KINDS}
    only_quality = 0
    per_task: dict[str, list[bool]] = {}
    per_skill: dict[str, list[bool]] = {}
    for r in runs:
        task = by_id[r.task_id]
        ok, failed = tb_resolved(task, r)
        resolved += ok
        for k in set(failed):
            kind_fail[k] += 1
        only_quality += bool(failed) and set(failed) == {"quality"}
        per_task.setdefault(r.task_id, []).append(ok)
        for s in task.skills:
            per_skill.setdefault(s, []).append(ok)
    n = len(runs)
    unresolved = n - resolved
    return {
        "runs": n, "tasks_run": len(per_task), "tasks_total": len(tasks), "resolved": resolved,
        "resolve_rate": resolved / n,
        "task_resolve_rate": sum(sum(v) / len(v) for v in per_task.values()) / len(per_task),
        "failure_rate_by_kind": {k: v / n for k, v in kind_fail.items()},
        "unresolved": unresolved, "fail_only_quality": only_quality,
        "fail_only_quality_share": only_quality / unresolved if unresolved else 0.0,
        "resolve_rate_by_skill": {s: sum(v) / len(v) for s, v in sorted(per_skill.items())},
        "tasks_not_run": sorted(set(by_id) - set(per_task)),
        "meta": _meta_summary(r.meta for r in runs),
    }


def tb_task_outcomes(tasks: Sequence[TBTask], runs: Sequence[TBRun]) -> dict[str, float]:
    """Per-task resolve fraction (for paired comparisons)."""
    by_id = {t.task_id: t for t in tasks}
    per: dict[str, list[bool]] = {}
    for r in runs:
        if r.task_id not in by_id:
            raise EditBenchError(f"run for unknown task {r.task_id}")
        per.setdefault(r.task_id, []).append(tb_resolved(by_id[r.task_id], r)[0])
    return {k: sum(v) / len(v) for k, v in per.items()}


# ============================================================== FrontierCutBench
_FC_HINT = ("FrontierCutBench data is not bundled (licence unchecked); convert its tasks and per-run scores "
            "(arXiv 2612.29424) to the format in m63_omni/eval/editbench.py.")


@dataclass(frozen=True)
class FCTask:
    task_id: str
    category: str
    tier: str
    pass_score: float = 100.0  # a run resolves the task at or above this score

    def __post_init__(self) -> None:
        if self.category not in FC_CATEGORIES:
            raise EditBenchError(f"task {self.task_id}: category must be one of {FC_CATEGORIES}, got {self.category!r}")
        if self.tier not in FC_TIERS:
            raise EditBenchError(f"task {self.task_id}: tier must be one of {FC_TIERS}, got {self.tier!r}")
        if not 0.0 < self.pass_score <= 100.0:
            raise EditBenchError(f"task {self.task_id}: pass_score must be in (0, 100]")


@dataclass(frozen=True)
class FCRun:
    task_id: str
    run_id: str
    score: float
    failure_tags: tuple[str, ...] = ()
    meta: RunMeta = RunMeta()

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 100.0 or math.isnan(self.score):
            raise EditBenchError(f"run {self.run_id}: score must be in [0, 100]")
        bad = [t for t in self.failure_tags if t not in FC_FAILURE_TAGS]
        if bad:
            raise EditBenchError(f"run {self.run_id}: unknown failure tags {bad}")


def load_frontiercut_tasks(path: str | Path) -> list[FCTask]:
    return [FCTask(str(d["task_id"]), d["category"], d["tier"], float(d.get("pass_score", 100.0)))
            for d in _jsonl(path, "FrontierCutBench task", _FC_HINT)]


def load_frontiercut_runs(path: str | Path) -> list[FCRun]:
    return [FCRun(str(r["task_id"]), str(r.get("run_id", i)), float(r["score"]), tuple(r.get("failure_tags", ())),
                  RunMeta.from_dict(r.get("meta"))) for i, r in enumerate(_jsonl(path, "FrontierCutBench run", _FC_HINT))]


def score_frontiercut(tasks: Sequence[FCTask], runs: Sequence[FCRun]) -> dict[str, Any]:
    """Mean score and resolve rate overall, per tier and per category; failure-tag shares; L1 regressions list."""
    by_id = {t.task_id: t for t in tasks}
    if len(by_id) != len(tasks):
        raise EditBenchError("duplicate FrontierCutBench task IDs")
    if not runs:
        raise EditBenchError("no FrontierCutBench runs")
    unknown = sorted({r.task_id for r in runs} - set(by_id))
    if unknown:
        raise EditBenchError(f"runs for unknown tasks: {unknown[:5]}")

    def agg(rs: Sequence[FCRun]) -> dict[str, float]:
        return {"runs": len(rs), "mean_score": sum(r.score for r in rs) / len(rs),
                "resolve_rate": sum(r.score >= by_id[r.task_id].pass_score for r in rs) / len(rs)}

    tiers: dict[str, list[FCRun]] = {}
    cats: dict[str, list[FCRun]] = {}
    for r in runs:
        tiers.setdefault(by_id[r.task_id].tier, []).append(r)
        cats.setdefault(by_id[r.task_id].category, []).append(r)
    failing = [r for r in runs if r.score < by_id[r.task_id].pass_score]
    tags = {t: sum(t in r.failure_tags for r in failing) / len(failing) if failing else 0.0 for t in FC_FAILURE_TAGS}
    l1_fail = sorted({r.task_id for r in tiers.get("L1", []) if r.score < by_id[r.task_id].pass_score})
    return {**agg(runs), "by_tier": {t: agg(v) for t, v in sorted(tiers.items())},
            "by_category": {c: agg(v) for c, v in sorted(cats.items())}, "failure_tag_share": tags,
            "l1_unresolved_tasks": l1_fail, "tasks_not_run": sorted(set(by_id) - {r.task_id for r in runs}),
            "meta": _meta_summary(r.meta for r in runs)}


def fc_task_outcomes(tasks: Sequence[FCTask], runs: Sequence[FCRun]) -> dict[str, tuple[str, float, float]]:
    """``task_id -> (tier, resolve fraction, mean score)`` for paired comparisons."""
    by_id = {t.task_id: t for t in tasks}
    per: dict[str, list[FCRun]] = {}
    for r in runs:
        if r.task_id not in by_id:
            raise EditBenchError(f"run for unknown task {r.task_id}")
        per.setdefault(r.task_id, []).append(r)
    return {k: (by_id[k].tier, sum(r.score >= by_id[k].pass_score for r in v) / len(v), sum(r.score for r in v) / len(v))
            for k, v in per.items()}


# ===================================================== deterministic timeline checks
def temporal_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over union of two ``[start, end)`` intervals (0 when either is empty)."""
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def _tl(content: Mapping[str, Any]) -> Timeline:
    try:
        return Timeline.from_dict(content)
    except TimelineError as e:
        raise EditBenchError(f"not a timeline: {e}") from None


def _check_valid(tl: Timeline, spec: Mapping[str, Any]) -> bool:
    return not validate_timeline(tl)


def _check_duration(tl: Timeline, spec: Mapping[str, Any]) -> bool:
    return spec.get("min_ms", 0) <= tl.duration_ms <= spec.get("max_ms", math.inf)


def _check_clip_count(tl: Timeline, spec: Mapping[str, Any]) -> bool:
    return spec.get("min", 0) <= len(tl.clips) <= spec.get("max", math.inf)


def _check_includes_assets(tl: Timeline, spec: Mapping[str, Any]) -> bool:
    used = {c.asset_id for c in tl.clips}
    return set(spec["assets"]) <= used


def _check_excludes_assets(tl: Timeline, spec: Mapping[str, Any]) -> bool:
    return not ({c.asset_id for c in tl.clips} & set(spec["assets"]))


def _check_covers_segments(tl: Timeline, spec: Mapping[str, Any]) -> bool:
    """Every reference source segment ``[asset_id, start_ms, end_ms]`` is matched by a clip with tIoU >= threshold."""
    thr = float(spec.get("min_tiou", 0.5))
    return all(any(c.asset_id == a and temporal_iou((c.start_ms, c.end_ms), (s, e)) >= thr for c in tl.clips)
               for a, s, e in spec["segments"])


def _check_cuts_on_grid(tl: Timeline, spec: Mapping[str, Any]) -> bool:
    """Every cut (each clip's record-out point except the last) lies within ``tolerance_ms`` of a grid point (beats)."""
    grid, tol = sorted(spec["grid_ms"]), float(spec.get("tolerance_ms", 40))
    cuts = [int(x["record_out_ms"]) for x in tl.layout()[:-1]]
    return all(any(abs(c - g) <= tol for g in grid) for c in cuts)


def _check_transition_kinds(tl: Timeline, spec: Mapping[str, Any]) -> bool:
    return all(t.kind in spec["allowed"] for t in tl.transitions)


def _check_asset_order(tl: Timeline, spec: Mapping[str, Any]) -> bool:
    """The listed assets first appear in this order on the timeline."""
    first: dict[str, int] = {}
    for i, c in enumerate(tl.clips):
        first.setdefault(c.asset_id, i)
    pos = [first.get(a) for a in spec["assets"]]
    return None not in pos and pos == sorted(pos)


CHECKS: dict[str, Callable[[Timeline, Mapping[str, Any]], bool]] = {
    "valid_timeline": _check_valid,
    "duration_between": _check_duration,
    "clip_count_between": _check_clip_count,
    "includes_assets": _check_includes_assets,
    "excludes_assets": _check_excludes_assets,
    "covers_segments": _check_covers_segments,
    "cuts_on_grid": _check_cuts_on_grid,
    "transition_kinds": _check_transition_kinds,
    "asset_order": _check_asset_order,
}


def run_checks(task: TBTask, timeline: Mapping[str, Any]) -> dict[str, bool]:
    """Verdicts for every test with a deterministic ``check``; an invalid timeline fails them all."""
    try:
        tl = _tl(timeline)
    except EditBenchError:
        return {t.test_id: False for t in task.tests if t.check is not None}
    return {t.test_id: bool(CHECKS[t.check["type"]](tl, t.check)) for t in task.tests if t.check is not None}


def calibrated_quality(candidate: Mapping[str, float], reference: Mapping[str, float],
                       calibration: Mapping[str, tuple[float, float]], *, tie_margin: float = 0.25) -> bool:
    """z-scored judge panel: pass when mean z(candidate) >= mean z(reference) - ``tie_margin``.

    ``candidate``/``reference`` map judge name to that judge's score of the edit;
    ``calibration`` maps judge name to the judge's (mean, std) over the calibration
    set. Judges missing from either edit or from the calibration are an error.
    """
    judges = sorted(calibration)
    if not judges or set(candidate) != set(judges) or set(reference) != set(judges):
        raise EditBenchError("every calibrated judge must score both the candidate and the reference edit")
    zs = []
    for j in judges:
        mu, sd = calibration[j]
        if sd <= 0:
            raise EditBenchError(f"judge {j}: calibration std must be > 0")
        zs.append(((candidate[j] - mu) / sd, (reference[j] - mu) / sd))
    return sum(c for c, _ in zs) / len(zs) >= sum(r for _, r in zs) / len(zs) - tie_margin


# ================================================================ fixtures
def synthetic_timeline_bench() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Two in-house tasks in the local format (with deterministic checks) and four runs."""
    tasks = [
        {"task_id": "tb_interview_cut", "skills": ["selection", "pacing"], "brief": "60-90 s cut of the interview",
         "tests": [{"test_id": "valid", "kind": "delivery", "check": {"type": "valid_timeline"}},
                   {"test_id": "length", "kind": "delivery", "check": {"type": "duration_between", "min_ms": 20000,
                                                                       "max_ms": 40000}},
                   {"test_id": "answer", "kind": "content", "check": {"type": "covers_segments",
                                                                      "segments": [["a1", 10000, 30000]], "min_tiou": 0.6}},
                   {"test_id": "no_slate", "kind": "brief", "check": {"type": "excludes_assets", "assets": ["slate"]}},
                   {"test_id": "craft", "kind": "quality"}]},
        {"task_id": "tb_music_cut", "skills": ["rhythm"], "brief": "cut on the beat",
         "tests": [{"test_id": "beats", "kind": "content", "check": {"type": "cuts_on_grid", "grid_ms": [8000, 16000],
                                                                     "tolerance_ms": 40}},
                   {"test_id": "craft", "kind": "quality"}]},
    ]
    meta = {"agent": "m63-test", "harness": "m63-orchestrator", "scaffold": "none", "context_policy": "full",
            "judge_model": "panel-v0"}
    runs = [
        {"task_id": "tb_interview_cut", "run_id": "r0", "meta": meta,
         "verdicts": {"valid": True, "length": True, "answer": True, "no_slate": True, "craft": True}},
        {"task_id": "tb_interview_cut", "run_id": "r1", "meta": meta,
         "verdicts": {"valid": True, "length": True, "answer": True, "no_slate": True, "craft": False}},
        {"task_id": "tb_music_cut", "run_id": "r0", "meta": meta, "verdicts": {"beats": False, "craft": True}},
        {"task_id": "tb_music_cut", "run_id": "r1", "meta": meta, "verdicts": {"beats": True}},  # missing verdict
    ]
    return tasks, runs


def synthetic_frontiercut() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tasks = [{"task_id": "fc_hl_1", "category": "highlight_extraction", "tier": "L1"},
             {"task_id": "fc_beat_1", "category": "music_beat_editing", "tier": "L1"},
             {"task_id": "fc_doc_1", "category": "doc_to_video", "tier": "L3", "pass_score": 60.0}]
    runs = [{"task_id": "fc_hl_1", "run_id": "r0", "score": 100.0},
            {"task_id": "fc_beat_1", "run_id": "r0", "score": 70.0, "failure_tags": ["temporal_boundary"]},
            {"task_id": "fc_doc_1", "run_id": "r0", "score": 55.0, "failure_tags": ["narrative_omission", "signal_defect"]},
            {"task_id": "fc_doc_1", "run_id": "r1", "score": 65.0}]
    return tasks, runs


def self_test() -> None:
    """Resolution, failure accounting and the deterministic checks on known timelines."""
    from ..agent.timeline import Clip
    from .harness import ScorerSelfTestError

    traw, rraw = synthetic_timeline_bench()
    tasks = [_tb_task(t) for t in traw]
    runs = [TBRun(r["task_id"], r["run_id"], r["verdicts"], RunMeta.from_dict(r["meta"])) for r in rraw]
    s = score_timeline_bench(tasks, runs)
    if s["resolved"] != 1 or s["fail_only_quality"] != 2 or s["unresolved"] != 3:  # a missing verdict fails
        raise ScorerSelfTestError(f"Timeline-Bench resolution accounting is wrong: {s}")
    good = Timeline("t", (Clip("c1", "a1", 10000, 30000), Clip("c2", "a0", 0, 8000)), (), {"a0": 9000, "a1": 60000}).to_dict()
    bad = Timeline("t", (Clip("c1", "slate", 0, 1000), Clip("c2", "a1", 0, 5000)), (), {"slate": 2000, "a1": 60000}).to_dict()
    v_good, v_bad = run_checks(tasks[0], good), run_checks(tasks[0], bad)
    if not all(v_good.values()) or any(v_bad[k] for k in ("length", "answer", "no_slate")):
        raise ScorerSelfTestError(f"Timeline-Bench deterministic checks are wrong: {v_good} {v_bad}")
    fraw, frun = synthetic_frontiercut()
    f = score_frontiercut([FCTask(**t) for t in fraw], [FCRun(r["task_id"], r["run_id"], r["score"],
                                                               tuple(r.get("failure_tags", ()))) for r in frun])
    if f["l1_unresolved_tasks"] != ["fc_beat_1"] or abs(f["resolve_rate"] - 0.5) > 1e-12:
        raise ScorerSelfTestError(f"FrontierCutBench scoring is wrong: {f}")
    cal = {"j1": (5.0, 1.0), "j2": (50.0, 10.0)}
    if not calibrated_quality({"j1": 5.0, "j2": 48.0}, {"j1": 5.2, "j2": 50.0}, cal) or \
            calibrated_quality({"j1": 3.0, "j2": 30.0}, {"j1": 5.2, "j2": 50.0}, cal):
        raise ScorerSelfTestError("calibrated quality test is wrong")
