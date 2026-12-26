"""Timeline-Bench and FrontierCutBench adapters, deterministic timeline checks, calibrated quality."""

import pytest

from m63_omni.agent.timeline import Clip, Timeline, Transition
from m63_omni.eval import editbench as eb


def _tb(tmp_path):
    tasks, runs = eb.synthetic_timeline_bench()
    eb.write_jsonl(tasks, tmp_path / "tasks.jsonl")
    eb.write_jsonl(runs, tmp_path / "runs.jsonl")
    return eb.load_timeline_bench_tasks(tmp_path / "tasks.jsonl"), eb.load_timeline_bench_runs(tmp_path / "runs.jsonl")


def test_timeline_bench_resolution_and_failure_accounting(tmp_path):
    tasks, runs = _tb(tmp_path)
    s = eb.score_timeline_bench(tasks, runs)
    assert s["resolved"] == 1 and s["resolve_rate"] == 0.25 and s["unresolved"] == 3
    assert s["fail_only_quality"] == 2  # a failed and a missing quality verdict
    assert s["failure_rate_by_kind"] == {"delivery": 0.0, "content": 0.25, "brief": 0.0, "quality": 0.5}
    assert s["resolve_rate_by_skill"] == {"pacing": 0.5, "rhythm": 0.0, "selection": 0.5}
    assert s["meta"]["harness"] == ["m63-orchestrator"]
    assert eb.tb_task_outcomes(tasks, runs) == {"tb_interview_cut": 0.5, "tb_music_cut": 0.0}
    with pytest.raises(eb.EditBenchError, match="unknown tasks"):
        eb.score_timeline_bench(tasks[:1], runs)
    with pytest.raises(eb.EditBenchError, match="not found"):
        eb.load_timeline_bench_tasks(tmp_path / "missing.jsonl")
    with pytest.raises(eb.EditBenchError, match="kind"):
        eb.TBTest("x", "vibes")
    with pytest.raises(eb.EditBenchError, match="check type"):
        eb.TBTest("x", "content", {"type": "telepathy"})


def test_deterministic_checks_on_timelines():
    tl = Timeline("t", (Clip("c1", "a1", 10000, 30000), Clip("c2", "a0", 0, 8000), Clip("c3", "a2", 0, 4000)),
                  (Transition("c1", "dissolve", 500),), {"a0": 9000, "a1": 60000, "a2": 5000})
    t = tl.to_dict()
    assert tl.layout()[0]["record_out_ms"] == 20000 and tl.layout()[1]["record_out_ms"] == 27500

    def ok(spec):
        task = eb.TBTask("x", (eb.TBTest("t", "content", spec),))
        return eb.run_checks(task, t)["t"]

    assert ok({"type": "valid_timeline"})
    assert ok({"type": "duration_between", "min_ms": 31000, "max_ms": 32000})  # 20000 + 8000 + 4000 - 500
    assert not ok({"type": "duration_between", "max_ms": 30000})
    assert ok({"type": "clip_count_between", "min": 3, "max": 3}) and not ok({"type": "clip_count_between", "max": 2})
    assert ok({"type": "includes_assets", "assets": ["a0", "a1"]}) and not ok({"type": "includes_assets", "assets": ["zz"]})
    assert ok({"type": "excludes_assets", "assets": ["slate"]}) and not ok({"type": "excludes_assets", "assets": ["a2"]})
    assert ok({"type": "covers_segments", "segments": [["a1", 12000, 30000]], "min_tiou": 0.8})
    assert not ok({"type": "covers_segments", "segments": [["a1", 40000, 50000]]})
    assert ok({"type": "cuts_on_grid", "grid_ms": [19980, 27520], "tolerance_ms": 40})
    assert not ok({"type": "cuts_on_grid", "grid_ms": [20000], "tolerance_ms": 40})
    assert ok({"type": "transition_kinds", "allowed": ["dissolve", "cut"]}) and not ok({"type": "transition_kinds", "allowed": ["cut"]})
    assert ok({"type": "asset_order", "assets": ["a1", "a0", "a2"]}) and not ok({"type": "asset_order", "assets": ["a0", "a1"]})
    task = eb.TBTask("x", (eb.TBTest("v", "delivery", {"type": "valid_timeline"}), eb.TBTest("q", "quality")))
    assert eb.run_checks(task, {"not": "a timeline"}) == {"v": False}
    assert eb.temporal_iou((0, 10), (5, 15)) == pytest.approx(5 / 15) and eb.temporal_iou((0, 1), (2, 3)) == 0.0


def test_calibrated_quality_panel():
    cal = {"j1": (5.0, 1.0), "j2": (50.0, 10.0)}
    assert eb.calibrated_quality({"j1": 5.0, "j2": 50.0}, {"j1": 5.0, "j2": 50.0}, cal)
    assert eb.calibrated_quality({"j1": 4.8, "j2": 48.0}, {"j1": 5.0, "j2": 50.0}, cal, tie_margin=0.25)
    assert not eb.calibrated_quality({"j1": 4.8, "j2": 48.0}, {"j1": 5.0, "j2": 50.0}, cal, tie_margin=0.1)
    with pytest.raises(eb.EditBenchError, match="every calibrated judge"):
        eb.calibrated_quality({"j1": 5.0}, {"j1": 5.0, "j2": 50.0}, cal)
    with pytest.raises(eb.EditBenchError, match="std"):
        eb.calibrated_quality({"j": 1.0}, {"j": 1.0}, {"j": (1.0, 0.0)})


def test_frontiercut_scoring_tiers_and_validation(tmp_path):
    tasks, runs = eb.synthetic_frontiercut()
    eb.write_jsonl(tasks, tmp_path / "t.jsonl")
    eb.write_jsonl(runs, tmp_path / "r.jsonl")
    ts, rs = eb.load_frontiercut_tasks(tmp_path / "t.jsonl"), eb.load_frontiercut_runs(tmp_path / "r.jsonl")
    s = eb.score_frontiercut(ts, rs)
    assert s["mean_score"] == pytest.approx(72.5) and s["resolve_rate"] == 0.5
    assert s["by_tier"]["L1"]["resolve_rate"] == 0.5 and s["by_tier"]["L3"]["resolve_rate"] == 0.5
    assert s["l1_unresolved_tasks"] == ["fc_beat_1"]
    assert s["failure_tag_share"]["temporal_boundary"] == 0.5 and s["failure_tag_share"]["narrative_omission"] == 0.5
    assert eb.fc_task_outcomes(ts, rs)["fc_doc_1"] == ("L3", 0.5, 60.0)
    with pytest.raises(eb.EditBenchError, match="category"):
        eb.FCTask("x", "karaoke", "L1")
    with pytest.raises(eb.EditBenchError, match="tier"):
        eb.FCTask("x", "matting", "L4")
    with pytest.raises(eb.EditBenchError, match="score"):
        eb.FCRun("x", "r", 101.0)
    with pytest.raises(eb.EditBenchError, match="failure tags"):
        eb.FCRun("x", "r", 50.0, ("bad_vibes",))
    eb.self_test()
