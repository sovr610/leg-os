"""Timeline-Bench run verdicts must be JSON booleans: a string such as "false" or "fail" never reads as a pass."""

import json

import pytest

from m63_omni.eval import editbench as eb


@pytest.mark.parametrize("verdict", ["false", "fail", "pass", "true", 1, 0, None])
def test_non_boolean_verdicts_are_rejected_with_the_task_and_test(tmp_path, verdict):
    path = tmp_path / "runs.jsonl"
    path.write_text(json.dumps({"task_id": "tb_music_cut", "run_id": "r7", "verdicts": {"beats": True, "craft": verdict}}) + "\n")
    with pytest.raises(eb.EditBenchError, match=r"task tb_music_cut, run r7: verdict for test 'craft'"):
        eb.load_timeline_bench_runs(path)
    with pytest.raises(eb.EditBenchError, match="JSON booleans"):
        eb.TBRun("t", "r", {"x": verdict})


def test_boolean_verdicts_score_as_before(tmp_path):
    tasks, runs = eb.synthetic_timeline_bench()
    tp, rp = tmp_path / "t.jsonl", tmp_path / "r.jsonl"
    eb.write_jsonl(tasks, tp)
    eb.write_jsonl(runs, rp)
    loaded = eb.load_timeline_bench_runs(rp)
    assert all(isinstance(v, bool) for r in loaded for v in r.verdicts.values())
    assert eb.score_timeline_bench(eb.load_timeline_bench_tasks(tp), loaded)["resolve_rate"] == 0.25
