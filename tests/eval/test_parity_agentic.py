"""The widened parity gate: BFCL executable/multi-turn, τ²-bench, Timeline-Bench, FrontierCutBench, EditGround."""

import json
import random

import pytest

from m63_omni.cli import main
from m63_omni.eval import bfcl, editbench, editground, ifeval, tau2
from m63_omni.eval.bfcl_backends import synthetic_exec, synthetic_multi_turn
from m63_omni.eval.parity import InstructionParityGate, ParityMargins, run_parity


def _ifeval(n=541, seed=0):
    r = random.Random(seed)
    return [ifeval.IFEvalResult(str(i), ("punctuation:no_comma",), (r.random() < 0.8,), (True,)) for i in range(n)]


def _bfcl(cats, n_per=200, p=0.85, seed=1):
    r = random.Random(seed)
    return [bfcl.BFCLResult(f"{c}_{i}", c, r.random() < p) for c in cats for i in range(n_per)]


def _gate(**kw):
    return InstructionParityGate(n_boot=2000, **{k: kw.pop(k) for k in ("required", "tau2_k", "margins") if k in kw}).evaluate(**kw)


def test_default_evidence_behaves_as_before():
    ik, bk = _ifeval(), _bfcl(bfcl.CATEGORIES, 340)
    rep = _gate(ifeval_candidate=ik, ifeval_control=ik, bfcl_candidate=bk, bfcl_control=bk)
    assert [m.name for m in rep.metrics] == ["IFEval prompt-level strict", "IFEval instruction-level strict",
                                             "BFCL overall (mean of categories)"]
    assert rep.verdict == "pass" and not rep.failures
    assert any("optional evals not evaluated" in n for n in rep.notes)
    assert ParityMargins().bfcl_overall == 2.0 and ParityMargins().confidence == 0.95


def test_bfcl_exec_and_multi_turn_categories():
    ik = _ifeval()
    single = _bfcl(bfcl.CATEGORIES + ("exec_simple", "exec_parallel"), 300)
    multi = _bfcl(bfcl.MULTI_TURN_CATEGORIES, 400, p=0.5, seed=3)
    rep = _gate(ifeval_candidate=ik, ifeval_control=ik, bfcl_candidate=single + multi, bfcl_control=single + multi)
    by = {m.name: m for m in rep.metrics}
    assert by["BFCL overall (mean of categories)"].n == 7 * 300
    assert by["BFCL multi-turn (mean of categories)"].n == 4 * 400 and rep.verdict == "pass"
    assert any("v4 weight covered" in n for n in rep.notes)
    worse = [bfcl.BFCLResult(r.id, r.category, False) if r.category == "multi_turn_miss_param" and i % 4 == 0 else r
             for i, r in enumerate(multi)]
    rep = _gate(ifeval_candidate=ik, ifeval_control=ik, bfcl_candidate=single + worse, bfcl_control=single + multi)
    assert rep.verdict == "fail" and any("multi_turn_miss_param" in f for f in rep.failures)
    rep = _gate(ifeval_candidate=ik, ifeval_control=ik, bfcl_candidate=multi, bfcl_control=multi)
    assert any("single-turn" in f for f in rep.failures)


def _tau2_trials(p, seed, tasks=60, trials=4):
    r = random.Random(seed)
    return [tau2.Tau2Trial(f"{d}_{t}", k, float(r.random() < p), d) for d in ("airline", "retail", "telecom")
            for t in range(tasks) for k in range(trials)]


def test_tau2_pass_k_metrics_paired_by_task_and_domain():
    ik, bk = _ifeval(), _bfcl(bfcl.CATEGORIES, 340)
    base = dict(ifeval_candidate=ik, ifeval_control=ik, bfcl_candidate=bk, bfcl_control=bk)
    same = _tau2_trials(0.6, 0)
    rep = _gate(tau2_candidate=same, tau2_control=same, tau2_k=(1, 2), **base)
    names = [m.name for m in rep.metrics]
    assert "τ²-bench pass^1 (mean of domains)" in names and "τ²-bench pass^2 (mean of domains)" in names
    assert rep.verdict == "pass"
    worse = [tau2.Tau2Trial(t.task_id, t.trial, 0.0, t.domain) if int(t.task_id.split("_")[1]) % 4 == 0 else t for t in same]
    rep = _gate(tau2_candidate=worse, tau2_control=same, **base)
    assert {m.name: m for m in rep.metrics}["τ²-bench pass^1 (mean of domains)"].verdict == "fail"
    with pytest.raises(ValueError, match="paired"):
        _gate(tau2_candidate=same[4:], tau2_control=same, **base)
    with pytest.raises(tau2.Tau2Error, match="at least"):
        _gate(tau2_candidate=same, tau2_control=same, tau2_k=(8,), **base)
    rep = _gate(required=("ifeval", "bfcl", "tau2"), **base)
    assert rep.verdict == "fail" and any("τ²-bench" in f for f in rep.failures)
    with pytest.raises(ValueError, match="unknown parity evals"):
        InstructionParityGate(required=("ifeval", "mmlu"))
    with pytest.raises(ValueError, match="tau2_k"):
        InstructionParityGate(tau2_k=(0,))


def test_editing_evals_join_the_gate():
    ik, bk = _ifeval(), _bfcl(bfcl.CATEGORIES, 340)
    base = dict(ifeval_candidate=ik, ifeval_control=ik, bfcl_candidate=bk, bfcl_control=bk)
    r = random.Random(5)
    tb = {f"tb_{i}": r.choice((0.0, 0.5, 1.0)) for i in range(56)}
    fc = {f"fc_{i}": (("L1", "L2", "L3")[i % 3], float(r.random() < 0.5), r.uniform(20, 80)) for i in range(225)}
    fc_worse = {k: (v[0], v[1], v[2] - 10) for k, v in fc.items()}
    items = editground.synthetic_items(60)
    eg = editground.score_editground(items, editground.simulate_predictions(items))
    rep = _gate(timeline_bench_candidate=tb, timeline_bench_control=tb, frontiercut_candidate=fc_worse,
                frontiercut_control=fc, editground_candidate=eg, editground_control=eg, **base)
    by = {m.name: m for m in rep.metrics}
    assert by["Timeline-Bench resolve rate"].n == 56 and by["FrontierCutBench L1 resolve rate"].n == 75
    assert by["EditGround within ±1 frame (post-snap)"].diff == 0.0 and rep.verdict == "pass"
    assert any("L2 mean score (tracked, not gated): -10.0" in n for n in rep.notes)
    no_l1 = {k: v for k, v in fc.items() if v[0] != "L1"}
    rep = _gate(frontiercut_candidate=no_l1, frontiercut_control=no_l1, **base)
    assert any("no L1" in f for f in rep.failures)
    spans = [editground.EGItem("s0", 25.0, gold_span_s=(1.0, 3.0)), editground.EGItem("s1", 25.0, gold_span_s=(4.0, 6.0))]
    sres = editground.score_editground(spans, {"s0": editground.EGPrediction("s0", span=(1.0, 3.0)),
                                               "s1": editground.EGPrediction("s1", span=(4.0, 5.0))})
    rep = _gate(editground_candidate=eg + sres, editground_control=eg + sres, **base)
    assert {m.name: m for m in rep.metrics}["EditGround span tIoU (mean)"].candidate == pytest.approx(75.0)
    bad_eg = editground.score_editground(items, editground.simulate_predictions(items, raw_sigma_s=3.0))
    rep = _gate(editground_candidate=bad_eg, editground_control=eg, **base)
    assert {m.name: m for m in rep.metrics}["EditGround within ±1 frame (post-snap)"].verdict == "fail"


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


def test_run_parity_and_cli_with_all_new_files(tmp_path):
    prompts = [{"key": i, "prompt": f"P{i}", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]} for i in range(6)]
    ife = _jsonl(tmp_path / "if.jsonl", prompts)
    ifr = _jsonl(tmp_path / "ifr.jsonl", [{"key": p["key"], "response": "No commas"} for p in prompts])
    fn = {"name": "f", "parameters": {"type": "dict", "required": ["x"], "properties": {"x": {"type": "integer"}}}}
    mts, exs = synthetic_multi_turn(), synthetic_exec()
    q = _jsonl(tmp_path / "q.jsonl", [{"id": "simple_0", "question": [], "function": [fn]}] + [fx["question"] for fx in mts + exs])
    a = _jsonl(tmp_path / "a.jsonl", [{"id": "simple_0", "ground_truth": [{"f": {"x": [1]}}]}] + [fx["answer"] for fx in mts + exs])
    res = _jsonl(tmp_path / "res.jsonl", [{"id": "simple_0", "result": "f(x=1)"}] +
                 [{"id": fx["question"]["id"], "result": fx["good"][0]} for fx in mts + exs])
    trials = _tau2_trials(0.7, 1, tasks=4, trials=2)
    t2 = tmp_path / "t2.json"
    tau2.write_tau2_results(trials, t2)
    tbt, tbr = editbench.synthetic_timeline_bench()
    fct, fcr = editbench.synthetic_frontiercut()
    items = editground.synthetic_items(6)
    egi = _jsonl(tmp_path / "egi.jsonl", [editground.item_to_dict(i) for i in items])
    egp = _jsonl(tmp_path / "egp.jsonl", [{"id": p.id, "at": p.at} for p in editground.simulate_predictions(items).values()])
    files = dict(timeline_bench_tasks=_jsonl(tmp_path / "tbt.jsonl", tbt), timeline_bench_candidate=_jsonl(tmp_path / "tbr.jsonl", tbr),
                 frontiercut_tasks=_jsonl(tmp_path / "fct.jsonl", fct), frontiercut_candidate=_jsonl(tmp_path / "fcr.jsonl", fcr),
                 editground_items=egi, editground_candidate=egp)
    rep = run_parity(ifeval_data=ife, ifeval_candidate=ifr, ifeval_control=ifr, bfcl_questions=[q], bfcl_answers=[a],
                     bfcl_candidate=res, bfcl_control=res, tau2_candidate=[t2], tau2_control=[t2],
                     timeline_bench_control=files["timeline_bench_candidate"], frontiercut_control=files["frontiercut_candidate"],
                     editground_control=egp, **files)
    names = {m.name for m in rep.metrics}
    assert {"BFCL multi-turn (mean of categories)", "τ²-bench pass^1 (mean of domains)", "Timeline-Bench resolve rate",
            "FrontierCutBench L1 resolve rate", "EditGround within ±1 frame (post-snap)"} <= names
    assert all(m.diff == 0 for m in rep.metrics) and not rep.failures
    assert any("FrontierCutBench: runs do not record harness" in n for n in rep.notes)
    args = ["parity", "--ifeval-data", ife, "--ifeval-candidate", ifr, "--ifeval-control", ifr, "--bfcl-questions", q,
            "--bfcl-answers", a, "--bfcl-candidate", res, "--bfcl-control", res, "--tau2-candidate", str(t2),
            "--tau2-control", str(t2), "--editground-items", egi, "--editground-candidate", egp, "--editground-control", egp,
            "--require", "ifeval", "bfcl", "tau2", "editground", "--json", str(tmp_path / "p.json")]
    code = main(args)
    out = json.loads((tmp_path / "p.json").read_text())
    assert code in (0, 2) and out["verdict"] in ("pass", "inconclusive") and not out["failures"]
    assert main(args[:args.index("--require")] + ["--require", "ifeval", "bfcl", "timeline_bench"]) == 1  # missing evidence
