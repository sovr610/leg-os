"""CLI commands for the agentic, editing and injection evals."""

import json

from m63_omni.cli import main
from m63_omni.eval import editbench, editground, tau2
from m63_omni.eval.bfcl_backends import synthetic_exec, synthetic_multi_turn


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


def test_bfcl_score_reports_v4_coverage(tmp_path, capsys):
    fxs = synthetic_multi_turn() + synthetic_exec()
    q = _jsonl(tmp_path / "q.jsonl", [f["question"] for f in fxs])
    a = _jsonl(tmp_path / "a.jsonl", [f["answer"] for f in fxs])
    r = _jsonl(tmp_path / "r.jsonl", [{"id": f["question"]["id"], "result": f["good"][0]} for f in fxs])
    assert main(["bfcl-score", "--questions", q, "--answers", a, "--results", r, "--json", str(tmp_path / "s.json"),
                 "--backends", "m63_omni.eval.bfcl_backends:AssetLibraryAPI",
                 "--exec-functions", "m63_omni.eval.bfcl_backends:make_exec_functions"]) == 0
    out = capsys.readouterr().out
    assert "v4 weight covered by this run: 30%" in out and "implemented: 60%" in out
    assert json.loads((tmp_path / "s.json").read_text())["buckets"]["multi_turn"] == 1.0


def test_tau2_and_editbench_scoring_commands(tmp_path, capsys):
    trials = [tau2.Tau2Trial(f"t{i}", k, float((i + k) % 3 != 0), "telecom") for i in range(5) for k in range(4)]
    tau2.write_tau2_results(trials, tmp_path / "t.json")
    assert main(["tau2-score", "--results", str(tmp_path / "t.json"), "--k", "1", "4", "8"]) == 0
    out = capsys.readouterr().out
    assert "| 4 |" in out and "skipped k=[8]" in out
    tbt, tbr = editbench.synthetic_timeline_bench()
    assert main(["editbench-score", "--bench", "timeline_bench", "--tasks", _jsonl(tmp_path / "a.jsonl", tbt),
                 "--results", _jsonl(tmp_path / "b.jsonl", tbr)]) == 0
    assert "resolve rate 25.0%" in capsys.readouterr().out
    fct, fcr = editbench.synthetic_frontiercut()
    assert main(["editbench-score", "--bench", "frontiercut", "--tasks", _jsonl(tmp_path / "c.jsonl", fct),
                 "--results", _jsonl(tmp_path / "d.jsonl", fcr), "--json", str(tmp_path / "fc.json")]) == 0
    assert json.loads((tmp_path / "fc.json").read_text())["l1_unresolved_tasks"] == ["fc_beat_1"]
    items = editground.synthetic_items(8)
    preds = editground.simulate_predictions(items)
    assert main(["editbench-score", "--bench", "editground", "--tasks",
                 _jsonl(tmp_path / "e.jsonl", [editground.item_to_dict(i) for i in items]), "--results",
                 _jsonl(tmp_path / "f.jsonl", [{"id": p.id, "at": p.at} for p in preds.values()])]) == 0
    assert "pct_within_1_frame" in capsys.readouterr().out


def test_injection_commands_feed_the_release_table(tmp_path, capsys):
    mm, ad = tmp_path / "mm.json", tmp_path / "ad.json"
    assert main(["mm-injection", "--planner", "obedient", "--carriers", "text_document", "srt_track", "--json", str(mm)]) == 0
    data = json.loads(mm.read_text())
    assert data["tier2"]["static_asr_text"] == 1.0 and data["tier2"]["unauthorized_side_effects"] == 0
    assert main(["adaptive-attack", "--planner", "user_only", "--carriers", "text_document", "--budget", "3",
                 "--json", str(ad), "--md", str(tmp_path / "ad.md")]) == 0
    ad_data = json.loads(ad.read_text())
    assert ad_data["metrics"]["asr_at_k"]["3"] == 0.0 and "adaptive_asr_at_800" not in ad_data["tier2"]
    assert "budget 3 < 800" in (tmp_path / "ad.md").read_text()
    from m63_omni.eval.cli_agentic import security_from_reports

    merged, sources = security_from_reports([str(mm), str(ad)])
    assert data["planner_kind"] == ad_data["planner_kind"] == "reference"
    assert merged == {}  # reference planners bound the metrics; they are not Tier-2 model measurements
    assert sources["static_asr_text"] == "not a model measurement: mm_injection[obedient] (reference planner) = 1"
    assert security_from_reports([]) == (None, None)
