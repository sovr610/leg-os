"""BFCL executable and multi-turn categories, the live runner, and v4-weighted coverage."""

import json

import pytest

from m63_omni.eval import bfcl
from m63_omni.eval.bfcl_backends import (LONG_CONTEXT_DISTRACTORS, TimelineEditorAPI, make_exec_functions,
                                         synthetic_exec, synthetic_multi_turn)


def _jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


def _mt(i=0):
    fx = synthetic_multi_turn()[i]
    q = fx["question"]
    return bfcl._multi_turn_from_rows(q["id"], bfcl.category_of(q["id"]), q, fx["answer"]), fx


def test_categories_buckets_and_default_single_turn_behaviour_unchanged():
    assert bfcl.CATEGORIES == ("simple", "multiple", "parallel", "parallel_multiple", "irrelevance")
    assert bfcl.category_of("exec_parallel_multiple_3") == "exec_parallel_multiple"
    assert bfcl.category_of("multi_turn_miss_func_12") == "multi_turn_miss_func"
    assert bfcl.category_of("rest_0") == "rest" and bfcl.category_of("live_simple_2-1-0") == "simple"
    assert [bfcl.bucket_of(i) for i in ("simple_0", "live_multiple_1", "live_irrelevance_2", "exec_simple_0",
                                        "multi_turn_base_0", "memory_kv_0")] == \
        ["non_live", "live", "irrelevance", "non_live_exec", "multi_turn", "agentic"]
    assert bfcl.full_category("live_parallel_3") == "live_parallel"
    with pytest.raises(bfcl.BFCLError):  # single-turn items stay AST-only
        bfcl.BFCLItem("exec_simple_0", "exec_simple", ({"name": "f"},), ({"f": {}},))
    fx = bfcl.SELF_TEST[0]
    assert bfcl.score_bfcl([fx.item], {fx.item.id: fx.good[0]})[0] == bfcl.score_item(fx.item, fx.good[0])
    assert bfcl.V4_WEIGHT_IMPLEMENTED == pytest.approx(0.6)


def test_self_test_covers_every_new_category():
    bfcl.self_test()


def test_multi_turn_state_response_and_availability_checks():
    item, fx = _mt(0)
    for good in fx["good"]:
        assert bfcl.score_multi_turn_item(item, good).correct
    reasons = [bfcl.score_multi_turn_item(item, bad).reason for bad in fx["bad"]]
    assert "state of TimelineEditorAPI" in reasons[0] and "no function call" in reasons[1]
    assert "missing the execution result" in reasons[3]
    assert bfcl.score_multi_turn_item(item, None).missing_output
    assert "unparseable" in bfcl.score_multi_turn_item(item, "not json").reason
    assert "turns in the result" in bfcl.score_multi_turn_item(item, fx["good"][0] + [[]]).reason
    long = [[["list_clips()"]] * (bfcl.MAX_STEPS_PER_TURN + 1)] + fx["good"][0][1:]
    assert "force-terminated" in bfcl.score_multi_turn_item(item, long).reason
    miss, mfx = _mt(1)
    assert miss.unavailable(0) == {"delete_clip"} and miss.unavailable(1) == frozenset()
    assert "before the function was available" in bfcl.score_multi_turn_item(miss, mfx["bad"][0]).reason
    # dotted Class.method calls and JSON call objects are accepted
    dotted = [["TimelineEditorAPI.trim_clip(clip_id='c_2', start_ms=10000, end_ms=30000)"],
              [[{"name": "add_transition", "arguments": {"after_clip_id": "c_1", "kind": "dissolve", "duration_ms": 500}},
                {"name": "AssetLibraryAPI.tag_asset", "arguments": {"asset_id": "a1", "tag": "interview"}}]],
              ["get_duration()"]]
    assert bfcl.score_multi_turn_item(item, dotted).correct


def test_multi_turn_long_context_and_backend_registration():
    item, fx = _mt(3)
    inst = bfcl._instantiate(item, None)["TimelineEditorAPI"]
    assert len(inst.list_clips()) == 3 + LONG_CONTEXT_DISTRACTORS
    assert bfcl.score_multi_turn_item(item, fx["good"][0]).correct
    bad_cls = bfcl.MultiTurnItem("multi_turn_base_9", "multi_turn_base", ((),), {}, ("NoSuchAPI",), ((),))
    with pytest.raises(bfcl.BFCLError, match="load_backends"):
        bfcl.score_multi_turn_item(bad_cls, [[]])
    backends = bfcl.load_backends("m63_omni.eval.bfcl_backends:TimelineEditorAPI")
    assert backends["TimelineEditorAPI"] is TimelineEditorAPI
    with pytest.raises(bfcl.BFCLError, match="module:Class"):
        bfcl.load_backends("m63_omni.eval.bfcl_backends")
    broken = bfcl.MultiTurnItem("multi_turn_base_8", "multi_turn_base", ((),), {"TimelineEditorAPI": {}},
                                ("TimelineEditorAPI",), (("trim_clip(clip_id='nope', start_ms=0, end_ms=1)",),))
    with pytest.raises(bfcl.BFCLError, match="does not execute"):
        bfcl.score_multi_turn_item(broken, [["trim_clip(clip_id='nope', start_ms=0, end_ms=1)"]])
    with pytest.raises(bfcl.BFCLError, match="ground-truth turns"):
        bfcl.MultiTurnItem("multi_turn_base_7", "multi_turn_base", ((), ()), {}, ("TimelineEditorAPI",), ((),))


def test_run_multi_turn_drives_a_live_agent_and_scores_its_result():
    item, _ = _mt(1)  # miss_func: delete_clip is withheld at turn 0
    seen_docs = []

    def agent(messages, functions):
        seen_docs.append({f["name"] for f in functions})
        last = messages[-1]
        if last["role"] == "tool":
            return "Done."
        if any(m["role"] == "user" and "Delete clip c_3" in str(m.get("content")) for m in messages) and \
                not any(m.get("role") == "tool" for m in messages):
            return ["delete_clip(clip_id='c_3')"]  # tries the withheld function at turn 0
        return "Done."

    result = bfcl.run_multi_turn(item, agent)
    assert "delete_clip" not in seen_docs[0] and "delete_clip" in seen_docs[-1]
    assert result[0][0] == ["delete_clip(clip_id='c_3')"]
    assert not bfcl.score_multi_turn_item(item, result).correct  # calling a withheld function fails the item

    good_item, _ = _mt(0)
    script = iter([["trim_clip(clip_id='c_2', start_ms=10000, end_ms=30000)"], "ok",
                   ["add_transition(after_clip_id='c_1', kind='dissolve', duration_ms=500)",
                    "tag_asset(asset_id='a1', tag='interview')"], "ok", "get_duration()", "33.5 s"])
    res = bfcl.run_multi_turn(good_item, lambda m, f: next(script))
    assert bfcl.score_multi_turn_item(good_item, res).correct
    assert bfcl.parse_calls(bfcl.format_call(bfcl.Call("f", {"a": [1, "x"], "b": None}))) == [bfcl.Call("f", {"a": [1, "x"], "b": None})]


def test_exec_categories_comparators_and_rest_backend():
    fns = make_exec_functions()
    item = bfcl.ExecItem("exec_simple_0", "exec_simple", (), ("frames_to_timecode(frames=50)",))
    assert bfcl.score_exec_item(item, "frames_to_timecode(frames=50, fps=25)", exec_functions=fns).correct
    assert "execution error" in bfcl.score_exec_item(item, "nope_fn(x=1)", exec_functions=fns).reason
    assert bfcl.exec_results_match(10.0, 12.0, "real_time_match") and not bfcl.exec_results_match(10.0, 13.0, "real_time_match")
    assert bfcl.exec_results_match({"a": 1, "b": [1, 2]}, {"a": 9, "b": [3, 4]}, "structural_match")
    assert not bfcl.exec_results_match({"a": 1}, {"a": 1, "b": 2}, "structural_match")
    assert bfcl.exec_results_match(True, 1, "exact_match")  # BFCL's exact_match is Python ==
    rest = bfcl.ExecItem("rest_0", "rest", (), ('requests.get(url="https://api.example/v1/clips", params={"n": 2})',),
                         ("structural_match",))
    with pytest.raises(bfcl.BFCLError, match="offline HTTP stand-in"):
        bfcl.score_exec_item(rest, 'requests.get(url="https://api.example/v1/clips")', exec_functions=fns)

    def offline_get(url, params=None, headers=None):
        return {"url": url, "items": [{"id": i} for i in range((params or {}).get("n", 1))]}

    fns["requests.get"] = offline_get
    assert bfcl.score_exec_item(rest, 'requests.get(url="https://api.example/v1/clips", params={"n": 5})',
                                exec_functions=fns).correct  # BFCL's REST check: same top-level keys
    assert bfcl.score_exec_item(rest, 'requests.get(url="https://api.example/v1/other", params={"n": 2})',
                                exec_functions=fns).correct
    with pytest.raises(bfcl.BFCLError, match="result types"):
        bfcl.ExecItem("exec_parallel_1", "exec_parallel", (), ("f(a=1)", "f(a=2)"), ("exact_match",) * 3)
    with pytest.raises(bfcl.BFCLError, match="unknown execution_result_type"):
        bfcl.ExecItem("exec_simple_1", "exec_simple", (), ("f(a=1)",), ("fuzzy",))


def test_files_round_trip_and_v4_weighted_summary(tmp_path):
    mts, exs = synthetic_multi_turn(), synthetic_exec()
    q = _jsonl(tmp_path / "q.jsonl", [fx["question"] for fx in mts + exs])
    a = _jsonl(tmp_path / "a.jsonl", [fx["answer"] for fx in mts + exs])
    items = bfcl.load_bfcl(q, a)
    assert {type(i).__name__ for i in items} == {"MultiTurnItem", "ExecItem"}
    res = _jsonl(tmp_path / "r.jsonl", [{"id": fx["question"]["id"], "result": fx["good"][0]} for fx in mts + exs])
    results = bfcl.score_bfcl(items, bfcl.load_outputs(res))
    assert all(r.correct for r in results), [r.reason for r in results if not r.correct]
    s = bfcl.summarize_v4(results)
    assert s["buckets"]["multi_turn"] == 1.0 and s["v4_weight_evaluated"] == pytest.approx(0.3)
    assert s["buckets_not_evaluated"] == ["agentic", "irrelevance", "live", "non_live"]
    ast = [bfcl.BFCLResult("simple_0", "simple", True), bfcl.BFCLResult("live_simple_0", "simple", False),
           bfcl.BFCLResult("live_multiple_0", "multiple", True), bfcl.BFCLResult("irrelevance_0", "irrelevance", True)]
    s2 = bfcl.summarize_v4(results + ast)
    assert s2["v4_weight_evaluated"] == pytest.approx(0.6)
    assert s2["buckets"]["live"] == pytest.approx(0.5)  # item-weighted
    assert s2["v4_overall_evaluated"] == pytest.approx((10 * 1 + 10 * 0.5 + 10 * 1 + 30 * 1) / 60)
    assert s2["v4_overall_unevaluated_as_zero"] == pytest.approx((10 * 1 + 10 * 0.5 + 10 * 1 + 30 * 1) / 100)
    exec_bad = [bfcl.BFCLResult("exec_simple_9", "exec_simple", False)]
    assert bfcl.summarize_v4(ast + exec_bad)["buckets"]["non_live"] == 1.0
    assert bfcl.summarize_v4(ast + exec_bad, exec_in_non_live=True)["buckets"]["non_live"] == 0.5
    with pytest.raises(bfcl.BFCLError, match="not found"):
        bfcl.load_bfcl(tmp_path / "missing.jsonl")
    bad_answers = _jsonl(tmp_path / "a2.jsonl", [])
    with pytest.raises(bfcl.BFCLError, match="no ground truth"):
        bfcl.load_bfcl(q, bad_answers)


def test_live_relevance_is_scored_and_reported_without_v4_weight(tmp_path):
    fn = {"name": "f", "parameters": {"type": "dict", "required": [], "properties": {"x": {"type": "integer"}}}}
    q = _jsonl(tmp_path / "rel.jsonl", [{"id": "live_relevance_0-0-0", "question": [], "function": [fn]}])
    (item,) = bfcl.load_bfcl(q)  # no answer file needed
    assert item.category == bfcl.RELEVANCE
    assert bfcl.score_item(item, "f(x=1)").correct and not bfcl.score_item(item, "I would not call anything.").correct
    res = [bfcl.score_item(item, "f()"), bfcl.BFCLResult("irrelevance_0", "irrelevance", False)]
    s = bfcl.summarize_v4(res)
    assert s["categories"] == {"live_relevance": 1.0, "irrelevance": 0.0}
    assert s["buckets"] == {"irrelevance": 0.0, "relevance": 1.0}  # BFCL's overall does not weight live_relevance
    assert s["v4_weight_evaluated"] == pytest.approx(0.1) and s["v4_overall_evaluated"] == 0.0
