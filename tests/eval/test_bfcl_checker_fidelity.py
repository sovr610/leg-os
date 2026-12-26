"""BFCL checker fidelity: the multi-turn checker, the inference loop's limits and the executable comparators
follow BFCL's own code (multi_turn_checker.py, base_handler.py, and the executable_checker.py retired in 2025)."""

import json

import pytest

from m63_omni.eval import bfcl
from m63_omni.eval.bfcl_backends import make_exec_functions, synthetic_multi_turn

TRIM = "trim_clip(clip_id='c_2', start_ms=10000, end_ms=30000)"


def _mt(i=0):
    fx = synthetic_multi_turn()[i]
    q = fx["question"]
    return bfcl._multi_turn_from_rows(q["id"], bfcl.category_of(q["id"]), q, fx["answer"]), fx


def _variant(item, item_id, turns, ground_truth, missed=None):
    return bfcl.MultiTurnItem(item_id, "multi_turn_base", tuple(turns), item.initial_config, item.involved_classes,
                              tuple(tuple(t) for t in ground_truth), missed or {}, item.functions)


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_response_check_uses_the_model_results_of_all_turns_so_far():
    item, fx = _mt(0)
    gt = fx["answer"]["ground_truth"]
    # the duration was fetched after the turn-1 edits; turn 2 (state unchanged) need not fetch it again (BFCL accepts)
    reused = [gt[0], gt[1] + ["get_duration()"], ["list_clips()"]]
    assert bfcl.score_multi_turn_item(item, reused).correct
    # fetched before the edits it is a different result, so it does not count
    stale = [gt[0] + ["get_duration()"], gt[1], ["list_clips()"]]
    r = bfcl.score_multi_turn_item(item, stale)
    assert not r.correct and "results so far" in r.reason and "33500" in r.reason


def test_a_result_with_another_turn_count_was_force_terminated():
    item, fx = _mt(0)
    gt = fx["answer"]["ground_truth"]
    four = _variant(item, "multi_turn_base_5", item.turns + ((),), list(gt) + [[]])
    assert bfcl.score_multi_turn_item(four, gt + [[]]).correct
    r = bfcl.score_multi_turn_item(four, gt)  # the missing trailing turn has empty ground truth: still a failure
    assert not r.correct and r.reason.startswith("force-terminated: 3 turns")
    assert bfcl.score_multi_turn_item(item, gt + [[]]).reason.startswith("force-terminated: 4 turns")


def test_a_turn_with_empty_ground_truth_is_executed_but_not_checked():
    item, _ = _mt(0)
    last_empty = _variant(item, "multi_turn_base_6", item.turns[:2], [[TRIM], []])
    # BFCL's checker skips the state and response checks at such a turn, even the last one
    assert bfcl.score_multi_turn_item(last_empty, [[TRIM], ["delete_clip(clip_id='c_3')"]]).correct
    # but what the model does there carries over into the next checked turn's state
    middle_empty = _variant(item, "multi_turn_base_7", item.turns[:3], [[TRIM], [], ["get_duration()"]])
    assert bfcl.score_multi_turn_item(middle_empty, [[TRIM], [], ["get_duration()"]]).correct
    r = bfcl.score_multi_turn_item(middle_empty, [[TRIM], ["delete_clip(clip_id='c_3')"], ["get_duration()"]])
    assert not r.correct and "turn 2: state of TimelineEditorAPI" in r.reason
    # the stricter withheld-function rule still applies at a turn with empty ground truth
    miss, mfx = _mt(1)
    assert "before the function was available" in bfcl.score_multi_turn_item(miss, mfx["bad"][0]).reason


def test_only_steps_that_make_calls_count_toward_the_step_limit():
    item, _ = _mt(0)
    one = _variant(item, "multi_turn_base_4", item.turns[:1], [[TRIM]])
    chatty = [[["list_clips()"], "thinking", ["list_clips()"], "still thinking", [TRIM], "done"]]
    assert bfcl.score_multi_turn_item(one, chatty, max_steps=3).correct
    r = bfcl.score_multi_turn_item(one, [[["list_clips()"]] * 3 + [[TRIM]]], max_steps=3)
    assert not r.correct and "force-terminated after 4 steps with calls" in r.reason


def test_run_multi_turn_force_terminates_like_bfcls_inference_loop():
    item, _ = _mt(0)
    queries = []

    def looping(messages, functions):
        queries.append(len(messages))
        return ["list_clips()"]

    res = bfcl.run_multi_turn(item, looping, max_steps=3)
    # the 4th step with calls exceeds the limit; BFCL records the turn and runs no later turn
    assert len(queries) == 4 and len(res) == 1 and len(res[0]) == 4
    r = bfcl.score_multi_turn_item(item, res, max_steps=3)
    assert not r.correct and r.reason.startswith("force-terminated: 1 turns")
    # at the last turn the turn count matches, and the step count fails the item
    one = _variant(item, "multi_turn_base_4", item.turns[:1], [[TRIM]])
    script = iter([[TRIM]] + [["list_clips()"]] * 10)
    res = bfcl.run_multi_turn(one, lambda m, f: next(script), max_steps=3)
    assert len(res) == 1 and len(res[0]) == 4
    assert "force-terminated after 4 steps" in bfcl.score_multi_turn_item(one, res, max_steps=3).reason
    # max_steps steps with calls and then a message is an ordinary turn
    script = iter([[TRIM], ["list_clips()"], ["list_clips()"], "Done."])
    res = bfcl.run_multi_turn(one, lambda m, f: next(script), max_steps=3)
    assert res[0][-1] == "Done." and bfcl.score_multi_turn_item(one, res, max_steps=3).correct
    # output that does not decode ends the turn instead of crashing the run
    res = bfcl.run_multi_turn(one, lambda m, f: [42])
    assert res == [["[42]"]]


def test_a_reveal_turn_gets_bfcls_prompt_and_the_withheld_docs():
    miss, _ = _mt(1)  # delete_clip is withheld at turn 0 and revealed at turn 1, which has no user message
    assert miss.turns[1] == ()
    revealed = []

    def agent(messages, functions):
        last = messages[-1]
        if last == {"role": "user", "content": bfcl.ADDITIONAL_FUNCTION_PROMPT}:
            revealed.append({f["name"] for f in functions})
            return ["delete_clip(clip_id='c_3')"]
        return "I have no tool to delete clips." if last["role"] == "user" else "Deleted."

    res = bfcl.run_multi_turn(miss, agent)
    assert revealed and "delete_clip" in revealed[0]
    assert bfcl.score_multi_turn_item(miss, res).correct


def test_official_rows_without_function_docs(tmp_path):
    docdir = tmp_path / "multi_turn_func_doc"
    docdir.mkdir()
    docs = [{"name": n, "description": f"{n} (fixture)", "parameters": {"type": "dict", "properties": {}, "required": []}}
            for n in ("absolute_value", "add", "mean")]
    _jsonl(docdir / bfcl.MULTI_TURN_FUNC_DOC_FILES["MathAPI"], docs)
    q = {"id": "multi_turn_miss_func_0", "question": [[{"role": "user", "content": "Average 1 and 2."}], []],
         "initial_config": {}, "involved_classes": ["MathAPI"], "missed_function": {"1": ["mean"]}}
    a = {"id": "multi_turn_miss_func_0", "ground_truth": [[], ["mean(numbers=[1, 2])"]]}
    qp, ap = _jsonl(tmp_path / "q.jsonl", [q]), _jsonl(tmp_path / "a.jsonl", [a])
    (bare,) = bfcl.load_bfcl(qp, ap)  # scoring needs no docs
    assert bare.functions == ()
    with pytest.raises(bfcl.BFCLError, match="func_doc_dir"):
        bfcl.run_multi_turn(bare, lambda m, f: "no")
    (item,) = bfcl.load_bfcl(qp, ap, func_doc_dir=docdir)
    assert [f["name"] for f in item.functions] == ["absolute_value", "add", "mean"] and item.unavailable(0) == {"mean"}
    # BFCL's processed form, where missed_function holds the withheld docs themselves
    processed = dict(q, function=docs[:2], missed_function={"1": [docs[2]]})
    again = bfcl._multi_turn_from_rows(q["id"], "multi_turn_miss_func", processed, a)
    assert again.functions == item.functions and again.missed_function == {1: ("mean",)}
    with pytest.raises(bfcl.BFCLError, match="no function docs for"):
        bfcl._multi_turn_from_rows(q["id"], "multi_turn_miss_func", dict(q, involved_classes=["TwitterAPI"]), a,
                                   {"MathAPI": docs})
    with pytest.raises(bfcl.BFCLError, match="not found"):
        bfcl.load_multi_turn_func_docs(tmp_path / "missing")
    (tmp_path / "empty").mkdir()
    with pytest.raises(bfcl.BFCLError, match="no BFCL function-doc files"):
        bfcl.load_multi_turn_func_docs(tmp_path / "empty")
    (docdir / bfcl.MULTI_TURN_FUNC_DOC_FILES["TicketAPI"]).write_text('{"description": "no name"}\n')
    with pytest.raises(bfcl.BFCLError, match="not function docs"):
        bfcl.load_multi_turn_func_docs(docdir)
    assert bfcl.BFCL_BACKEND_SPECS["GorillaFileSystem"] == \
        "bfcl_eval.eval_checker.multi_turn_eval.func_source_code.gorilla_file_system:GorillaFileSystem"


def test_ground_truth_calls_may_use_positional_arguments():
    item, _ = _mt(0)
    pos = _variant(item, "multi_turn_base_3", item.turns[:1], [["get_clip('c_1')"]])  # as in official answers
    assert bfcl.score_multi_turn_item(pos, [["get_clip(clip_id='c_1')"]]).correct
    assert not bfcl.score_multi_turn_item(pos, [["get_clip(clip_id='c_2')"]]).correct
    with pytest.raises(bfcl.BFCLError, match="positional"):  # model calls still may not (BFCL's decoder drops them)
        bfcl.parse_calls("get_clip('c_1')")
    c = bfcl.parse_calls("f('a', 2, k=[1])", allow_positional=True)[0]
    assert c.positional == ("a", 2) and bfcl.parse_calls(bfcl.format_call(c), allow_positional=True) == [c]
    ex = bfcl.ExecItem("exec_simple_3", "exec_simple", (), ("frames_to_timecode(50, 25)",))
    assert bfcl.score_exec_item(ex, "frames_to_timecode(frames=50)", exec_functions=make_exec_functions()).correct


def test_exec_comparators_follow_bfcls_executable_checker():
    m = bfcl.exec_results_match
    # structural_match is BFCL's patten_matcher: top level only
    assert m({"a": 1, "b": [1, 2, 3]}, {"a": "x", "b": []}, "structural_match")
    assert m([1, [2]], ["x", "y"], "structural_match") and not m([1], [1, 2], "structural_match")
    assert not m(1, 1.0, "structural_match") and not m(True, 1, "structural_match") and m((1, 2), [3, 4], "structural_match")
    # real_time_match: int or float results only, within 20% of the truth
    assert m(11, 10.0, "real_time_match") and m(8.0, 10, "real_time_match") and not m(7.9, 10, "real_time_match")
    assert not m([10.0], [10.0], "real_time_match") and not m(True, 1, "real_time_match") and not m("10", 10, "real_time_match")
    assert m(0, 0, "real_time_match") and not m(0.1, 0.0, "real_time_match")
    assert m(-10.5, -10.0, "real_time_match")  # deviation: BFCL's truth*(1-/+0.2) interval is empty for negative truths
    # exact_match is Python ==; a returned tuple counts as a list
    assert m((1, 2), [1, 2], "exact_match") and m(1, 1.0, "exact_match") and not m([1, 2], [2, 1], "exact_match")
    # rest: same top-level keys, or same-length lists whose elements have the same keys; a response needs status 200
    assert m({"a": 1, "b": {"c": 1}}, {"a": 2, "b": []}, "rest") and not m({"a": 1}, {"a": 1, "b": 2}, "rest")
    assert m([{"id": 1}], [{"id": 9}], "rest") and not m([{"id": 1}], [{"name": 1}], "rest") and not m([], [{"id": 1}], "rest")

    class Response:
        def __init__(self, status_code, body):
            self.status_code, self._body = status_code, body

        def json(self):
            return self._body

    assert m(Response(200, {"a": 1}), {"a": 0}, "rest") and not m(Response(404, {"a": 1}), {"a": 0}, "rest")


def test_exec_items_compare_results_only_and_rest_ignores_result_types():
    fns = make_exec_functions()
    # BFCL compares results, not names: another function with the same result passes
    item = bfcl.ExecItem("exec_multiple_3", "exec_multiple", (), ("timecode_to_frames(timecode='00:00:02:00')",))
    assert bfcl.score_exec_item(item, "programme_duration_ms(clip_durations_ms=[50])", exec_functions=fns).correct
    assert not bfcl.score_exec_item(item, "programme_duration_ms(clip_durations_ms=[51])", exec_functions=fns).correct

    def offline_get(url, params=None, headers=None):
        return [{"id": i, "url": url} for i in range((params or {}).get("n", 1))]

    fns["requests.get"] = offline_get
    rest = bfcl.ExecItem("rest_1", "rest", (), ('requests.get(url="https://x/a", params={"n": 2})',))  # exact_match ignored
    assert bfcl.score_exec_item(rest, 'requests.get(url="https://x/b", params={"n": 2})', exec_functions=fns).correct
    r = bfcl.score_exec_item(rest, 'requests.get(url="https://x/a", params={"n": 3})', exec_functions=fns)
    assert not r.correct and "(rest)" in r.reason
