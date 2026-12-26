"""τ²-bench: ACTION matching follows tau2's Action.compare_with_tool_call, and results keep who ran them
(agent and user simulator), so reports and the parity gate can say when two arms are not like for like."""

import json
from dataclasses import replace

from m63_omni.cli import main
from m63_omni.eval import editground, tau2
from m63_omni.eval.parity import _tau2_meta_notes, run_parity
from m63_omni.eval.tau2 import Tau2Action, Tau2Meta, Tau2Trial, ToolCall

GOLD = Tau2Action("a1", "assistant", "set_export_preset", {"project_id": "p1", "preset": "master"})


def test_action_matching_compares_over_the_calls_own_arguments():
    assert GOLD.matches(ToolCall("set_export_preset", {"project_id": "p1", "preset": "master"}))
    assert not GOLD.matches(ToolCall("set_export_preset", {"project_id": "p1", "preset": "master", "force": True}))
    assert GOLD.matches(ToolCall("set_export_preset", {"preset": "master"}))  # a gold argument left to its default
    assert not GOLD.matches(ToolCall("set_export_preset", {"preset": "web_1080p"}))
    assert GOLD.matches(ToolCall("set_export_preset", {}))  # tau2: a call without arguments has nothing to compare
    assert not GOLD.matches(ToolCall("start_export", {"project_id": "p1"}))
    picky = replace(GOLD, compare_args=("preset",))
    assert picky.matches(ToolCall("set_export_preset", {"project_id": "zzz", "preset": "master", "extra": 1}))
    absent = Tau2Action("a3", "assistant", "f", {}, compare_args=("k",))
    assert absent.matches(ToolCall("f", {})) and not absent.matches(ToolCall("f", {"k": 1}))  # in neither: equal
    # the documented M63 strictness stays: the requestor must match too
    assert not GOLD.matches(ToolCall("set_export_preset", {"project_id": "p1", "preset": "master"}, requestor="user"))
    tau2.self_test()


def _official(user_llm, tmp_path, name):
    data = {"info": {"environment_info": {"domain_name": "telecom"},
                     "agent_info": {"implementation": "llm_agent", "llm": f"m63-{name}", "llm_args": {}},
                     "user_info": {"implementation": "user_simulator", "llm": user_llm}},
            "simulations": [{"id": f"s{i}", "task_id": f"t{i // 2}", "trial": i % 2, "termination_reason": "user_stop",
                             "reward_info": {"reward": float(i % 3 != 0)}} for i in range(8)]}
    p = tmp_path / f"{name}.json"
    p.write_text(json.dumps(data))
    return p


def test_results_keep_agent_and_user_simulator_metadata(tmp_path, capsys):
    trials = tau2.load_tau2_results(_official("gpt-4.1", tmp_path, "cand"))
    assert {t.meta for t in trials} == {Tau2Meta("llm_agent", "m63-cand", "user_simulator", "gpt-4.1")}
    s = tau2.summarize(trials, ks=(1,))
    assert s["meta"] == {"agent": ["llm_agent"], "agent_llm": ["m63-cand"], "user": ["user_simulator"], "user_llm": ["gpt-4.1"]}
    out = tmp_path / "w.json"
    tau2.write_tau2_results(trials, out)
    written = json.loads(out.read_text())
    assert written["info"]["user_info"]["llm"] == "gpt-4.1" and "meta" not in written["simulations"][0]
    assert tau2.load_tau2_results(out) == trials
    mixed = [replace(trials[0], meta=Tau2Meta(user_llm="a")), replace(trials[1], meta=Tau2Meta(user_llm="b"))]
    tau2.write_tau2_results(mixed, out)
    assert tau2.load_tau2_results(out) == mixed
    flat = tmp_path / "flat.jsonl"
    flat.write_text('{"task_id": "a", "reward": 1, "meta": {"user_llm": "sim-1"}}\n')
    assert tau2.load_tau2_results(flat)[0].meta == Tau2Meta(user_llm="sim-1")
    assert main(["tau2-score", "--results", str(_official("gpt-4.1", tmp_path, "c2")), "--k", "1"]) == 0
    assert "'user_llm': ['gpt-4.1']" in capsys.readouterr().out


def test_parity_notes_say_when_arms_used_different_user_simulators(tmp_path):
    cand = tau2.load_tau2_results(_official("gpt-4.1", tmp_path, "cand"))
    ctrl = tau2.load_tau2_results(_official("claude-sim", tmp_path, "ctrl"))
    notes = _tau2_meta_notes(cand, ctrl)
    assert notes == ["τ²-bench: user-simulator LLM differs between arms (['gpt-4.1'] vs ['claude-sim']); "
                     "the comparison may not be like for like"]  # the agent LLM differs by design and is not flagged
    assert _tau2_meta_notes(cand, cand) == []
    bare = [Tau2Trial("t", 0, 1.0)]
    assert any("do not record the user-simulator LLM" in n for n in _tau2_meta_notes(bare, bare))


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


def test_run_parity_reports_the_simulator_note_and_survives_malformed_editground_predictions(tmp_path):
    prompts = [{"key": i, "prompt": f"P{i}", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]} for i in range(4)]
    ife = _jsonl(tmp_path / "if.jsonl", prompts)
    ifr = _jsonl(tmp_path / "ifr.jsonl", [{"key": p["key"], "response": "No commas"} for p in prompts])
    fn = {"name": "f", "parameters": {"type": "dict", "required": ["x"], "properties": {"x": {"type": "integer"}}}}
    q = _jsonl(tmp_path / "q.jsonl", [{"id": "simple_0", "question": [], "function": [fn]}])
    a = _jsonl(tmp_path / "a.jsonl", [{"id": "simple_0", "ground_truth": [{"f": {"x": [1]}}]}])
    res = _jsonl(tmp_path / "res.jsonl", [{"id": "simple_0", "result": "f(x=1)"}])
    items = editground.synthetic_items(4)
    egi = _jsonl(tmp_path / "egi.jsonl", [editground.item_to_dict(i) for i in items])
    good = [{"id": p.id, "at": p.at} for p in editground.simulate_predictions(items).values()]
    bad = [dict(good[0], at={"anchor": "scene_change", "near_s": 1.0})] + good[1:]
    rep = run_parity(ifeval_data=ife, ifeval_candidate=ifr, ifeval_control=ifr, bfcl_questions=[q], bfcl_answers=[a],
                     bfcl_candidate=res, bfcl_control=res,
                     tau2_candidate=[_official("gpt-4.1", tmp_path, "cand")],
                     tau2_control=[_official("claude-sim", tmp_path, "ctrl")],
                     editground_items=egi, editground_candidate=_jsonl(tmp_path / "bad.jsonl", bad),
                     editground_control=_jsonl(tmp_path / "good.jsonl", good))
    assert any("user-simulator LLM differs" in n for n in rep.notes)
    eg_metric = {m.name: m for m in rep.metrics}["EditGround within ±1 frame (post-snap)"]
    assert eg_metric.candidate < eg_metric.control  # the malformed prediction counts as a miss
