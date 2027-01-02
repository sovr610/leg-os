"""Regression tests for scorer bugs found by comparing bfcl.py with the official evaluator (bfcl-eval 2026.3.23)
and for EditGround's handling of missing predictions."""

import json

import pytest

from m63_omni.eval import bfcl
from m63_omni.eval import editground as eg
from m63_omni.eval.bfcl_backends import make_exec_functions, synthetic_multi_turn

WEATHER = {"name": "get_weather", "parameters": {"type": "dict", "required": ["city"], "properties": {
    "city": {"type": "string"}, "unit": {"type": "string"}, "days": {"type": "integer"}}}}
SIMPLE = bfcl.BFCLItem("simple_0", "simple", (WEATHER,), ({"get_weather": {"city": ["SF"], "unit": ["", "celsius"],
                                                                          "days": [""]}},))
IRRELEVANCE = bfcl.BFCLItem("irrelevance_0", "irrelevance", (WEATHER,))
RELEVANCE = bfcl.BFCLItem("live_relevance_0-0-0", bfcl.RELEVANCE, (WEATHER,))


def _mt(i=0):
    fx = synthetic_multi_turn()[i]
    q = fx["question"]
    return bfcl._multi_turn_from_rows(q["id"], bfcl.category_of(q["id"]), q, fx["answer"]), fx


class Response:
    def __init__(self, status_code, body):
        self.status_code, self._body = status_code, body

    def json(self):
        return self._body


def test_fc_results_with_json_argument_strings_are_decoded(tmp_path):
    """BFCL's FC handlers store {name: "<JSON arguments>"} and json.loads the string (utils.convert_to_function_call,
    OpenAICompletionsHandler.decode_ast)."""
    fc = [{"get_weather": json.dumps({"city": "SF"})}]
    assert bfcl.parse_calls(json.dumps(fc)) == [bfcl.Call("get_weather", {"city": "SF"})]
    p = tmp_path / "r.jsonl"
    p.write_text("".join(json.dumps({"id": i, "result": fc}) + "\n" for i in ("simple_0", "irrelevance_0")))
    outs = bfcl.load_outputs(p)
    assert bfcl.score_item(SIMPLE, outs["simple_0"]).correct
    r = bfcl.score_item(IRRELEVANCE, outs["irrelevance_0"])
    assert not r.correct and "get_weather" in r.reason  # the model did call a function
    item, fx = _mt(0)
    steps = [[[{c.name: json.dumps(dict(c.args))} for c in bfcl.parse_calls(s)] for s in turn]
             for turn in fx["answer"]["ground_truth"]]
    assert bfcl.score_multi_turn_item(item, steps).correct


@pytest.mark.parametrize("out", ["f(a={[1]: 2})", "f(a={1, [2]})", "[" * 100000 + "]" * 100000, "f(a=" + "1+" * 50000 + "1)",
                                 '[{"name": ["x"], "arguments": {}}]'],
                         ids=["unhashable-dict-key", "set-with-a-list", "deep-json", "deep-arithmetic", "non-string-name"])
def test_outputs_that_break_the_parser_fail_their_item_instead_of_aborting(out):
    fn = {"name": "f", "parameters": {"type": "dict", "required": ["a"], "properties": {"a": {"type": "dict"}}}}
    item = bfcl.BFCLItem("simple_0", "simple", (fn,), ({"f": {"a": [{"k": ["v"]}]}},))
    r = bfcl.score_item(item, out)
    assert not r.correct and r.reason.startswith("unparseable")
    assert bfcl.score_item(bfcl.BFCLItem("irrelevance_0", "irrelevance", (fn,)), out).correct  # BFCL's decoder fails too
    ex = bfcl.ExecItem("exec_simple_0", "exec_simple", (), ("timecode_to_frames(timecode='00:00:02:00')",))
    r = bfcl.score_exec_item(ex, out, exec_functions=make_exec_functions())
    assert not r.correct and r.reason.startswith("unparseable")
    res = bfcl.score_bfcl([item, ex], {"simple_0": out, "exec_simple_0": out})
    assert [x.correct for x in res] == [False, False]
    mt, _ = _mt(0)
    assert not bfcl.score_multi_turn_item(mt, out).correct
    assert not bfcl.score_multi_turn_item(mt, [[out], [out], [out]]).correct


@pytest.mark.parametrize("out", ['get_weather("SF")', "get_weather(city=city)", 'get_weather(city="SF", days=1+2)',
                                 '[get_weather(city="SF"), get_weather("Paris")]', 'get_weather(city=lookup(name="x"))',
                                 'get_weather(city="SF"), get_weather(city="LA")', "get_weather(city=-1)",
                                 "get_weather(city=cities[0])", "get_weather()", "get_weather(**kw)"])
def test_irrelevance_and_relevance_count_a_call_the_way_bfcls_decoder_does(out):
    """BFCL's ast_parse/resolve_ast_call drop positional arguments, read a bare name as its string and evaluate
    arithmetic, so these outputs decode as calls (eval_runner._evaluate_single_relevance_entry)."""
    assert not bfcl.score_item(IRRELEVANCE, out).correct
    assert bfcl.score_item(RELEVANCE, out).correct


@pytest.mark.parametrize("out", ["I can't help with that.", "[]", "get_weather(city={1, 2})", "get_weather(city=lambda: 1)",
                                 "get_weather(city=units.metric)", 'get_weather(city=f"{x}")', "get_weather(city={[1]: 2})",
                                 "get_weather(city=-x)", 'get_weather(city=-"a")', "get_weather(city=n + 1)",
                                 "(get_weather(city='SF'), get_weather(city='LA'))", '[{"get_weather": "not json"}]'])
def test_outputs_bfcls_decoder_rejects_do_not_count_as_calls(out):
    assert bfcl.score_item(IRRELEVANCE, out).correct
    assert not bfcl.score_item(RELEVANCE, out).correct


def test_the_strict_parse_still_applies_outside_irrelevance_and_relevance():
    r = bfcl.score_item(SIMPLE, 'get_weather("SF")')
    assert not r.correct and "positional" in r.reason
    assert not bfcl.score_item(SIMPLE, "get_weather(city=city)").correct


def test_rest_unwraps_the_ground_truth_response_too():
    def offline_get(url, params=None, headers=None):
        return Response(200, {"url": url, "items": [1, 2]})

    fns = make_exec_functions()
    fns["requests.get"] = offline_get
    item = bfcl.ExecItem("rest_0", "rest", (), ('requests.get(url="https://api.example/v1/clips")',))
    assert bfcl.score_exec_item(item, 'requests.get(url="https://api.example/v1/clips")', exec_functions=fns).correct
    assert bfcl.exec_results_match(offline_get("u"), offline_get("v"), "rest")
    assert not bfcl.exec_results_match(Response(500, {"url": 1, "items": 2}), offline_get("v"), "rest")
    fns["requests.get"] = lambda url, params=None, headers=None: Response(503, {})
    with pytest.raises(bfcl.BFCLError, match="rest_0.*status 503"):
        bfcl.score_exec_item(item, 'requests.get(url="https://api.example/v1/clips")', exec_functions=fns)


def test_v4_irrelevance_bucket_is_irrelevance_and_live_irrelevance_only():
    """eval_runner_helper: total_irrelevance = unweighted mean of irrelevance and live_irrelevance; live_relevance
    is reported but carries no weight in the overall."""
    R = bfcl.BFCLResult
    res = ([R(f"irrelevance_{i}", "irrelevance", True) for i in range(4)]
           + [R(f"live_irrelevance_{i}-0-0", "irrelevance", i < 2) for i in range(4)]
           + [R(f"live_relevance_{i}-0-0", "relevance", False) for i in range(4)]
           + [R(f"simple_python_{i}", "simple", True) for i in range(4)])
    s = bfcl.summarize_v4(res)
    assert bfcl.bucket_of("live_relevance_3-0-0") == "relevance"
    assert s["buckets"]["irrelevance"] == pytest.approx(0.75) and s["buckets"]["relevance"] == 0.0
    assert s["v4_weight_evaluated"] == pytest.approx(0.2)
    assert s["v4_overall_evaluated"] == pytest.approx((10 * 1 + 10 * 0.75) / 20)
    assert s["v4_overall_unevaluated_as_zero"] == pytest.approx((10 * 1 + 10 * 0.75) / 100)
    only_rel = bfcl.summarize_v4([R("live_relevance_0-0-0", "relevance", True)])
    assert only_rel["v4_weight_evaluated"] == 0.0 and only_rel["v4_overall_evaluated"] is None
    assert "irrelevance" in only_rel["buckets_not_evaluated"]


def test_multi_turn_skips_steps_that_do_not_decode():
    """eval_runner._evaluate_single_multi_turn_entry: a step whose decode raises is skipped ("except Exception:
    continue"), whatever its form."""
    item, fx = _mt(0)
    gt = [list(t) for t in fx["answer"]["ground_truth"]]
    for junk in ({"role": "assistant", "content": "Working on it."}, ["Working on it.", "get_duration()"], 42, None,
                 [{"get_duration": "not json"}], {"get_duration": "[1]"}):
        out = [[junk, gt[0]], [gt[1]], [gt[2]]]
        r = bfcl.score_multi_turn_item(item, out)
        assert r.correct, (junk, r.reason)
    assert bfcl._decode_step(["Working on it.", "get_duration()"]) == []  # the whole step is skipped, as in BFCL


def test_parallel_matching_is_greedy_first_fit_like_bfcl():
    """ast_checker.parallel_function_checker_no_order: each possible answer, in order, takes the first unmatched
    model call that fits, without backtracking."""
    fn = {"name": "f", "parameters": {"type": "dict", "required": ["city"], "properties": {"city": {"type": "string"}}}}
    item = bfcl.BFCLItem("parallel_0", "parallel", (fn,), ({"f": {"city": ["SF", "LA"]}}, {"f": {"city": ["SF"]}}))
    r = bfcl.score_item(item, '[f(city="SF"), f(city="LA")]')
    assert not r.correct and r.reason == "calls do not match the expected set"
    assert bfcl.score_item(item, '[f(city="LA"), f(city="SF")]').correct


def test_an_explicit_empty_string_for_an_optional_parameter_is_accepted():
    """ast_checker.string_checker keeps "" among the standardized possible answers; so does dict_checker."""
    assert bfcl.score_item(SIMPLE, 'get_weather(city="SF", unit="")').correct
    assert bfcl.score_item(SIMPLE, 'get_weather(city="SF", unit=" ")').correct  # standardizes to ""
    assert not bfcl.score_item(SIMPLE, 'get_weather(city="", unit="celsius")').correct  # "" not allowed for city
    assert not bfcl.score_item(SIMPLE, 'get_weather(city="SF", days="")').correct  # wrong type for an integer
    fn = {"name": "g", "parameters": {"type": "dict", "required": ["o"], "properties": {"o": {"type": "dict"}}}}
    nested = bfcl.BFCLItem("simple_1", "simple", (fn,), ({"g": {"o": [{"k": ["v"], "opt": ["", "x"]}]}},))
    assert bfcl.score_item(nested, 'g(o={"k": "v", "opt": ""})').correct
    assert bfcl.score_item(nested, 'g(o={"k": "v"})').correct


def test_array_item_types_are_checked_one_level_deep():
    """ast_checker.type_checker checks the items of an array/tuple parameter (no int -> float conversion inside it);
    an item may also have the type of that answer's first entry, and an answer that is not a list ("") passes."""
    fn = {"name": "mix", "parameters": {"type": "dict", "required": ["w", "n"], "properties": {
        "w": {"type": "array", "items": {"type": "float"}}, "n": {"type": "array", "items": {"type": "integer"}},
        "grid": {"type": "array", "items": {"type": "array"}}}}}
    item = bfcl.BFCLItem("simple_0", "simple", (fn,), ({"mix": {"w": [[0.5, 2.0]], "n": [[1, 2]], "grid": [[[1], [2]], ""]}},))
    assert bfcl.score_item(item, "mix(w=[0.5, 2.0], n=[1, 2])").correct
    r = bfcl.score_item(item, "mix(w=[0.5, 2], n=[1, 2])")
    assert not r.correct and "'w'" in r.reason
    assert not bfcl.score_item(item, "mix(w=[0.5, 2.0], n=[1.0, 2.0])").correct
    assert not bfcl.score_item(item, "mix(w=[0.5, 2.0], n=[True, 2])").correct
    assert bfcl.score_item(item, "mix(w=[0.5, 2.0], n=[1, 2], grid=[[1], [2]])").correct
    ints = bfcl.BFCLItem("simple_1", "simple", (fn,), ({"mix": {"w": [[1, 2]], "n": [[1, 2]]}},))
    assert bfcl.score_item(ints, "mix(w=[1, 2], n=[1, 2])").correct  # the answer's own item type
    optional = bfcl.BFCLItem("simple_2", "simple", (fn,), ({"mix": {"w": [[0.5, 2.0], ""], "n": [[1, 2]]}},))
    assert bfcl.score_item(optional, "mix(w=[0.5, 2], n=[1, 2])").correct  # BFCL's "" answer skips the item check


def test_editground_missing_prediction_counts_as_a_wrong_anchor():
    sc = eg.Sidecars((eg.Word("thanks", 2.0, 2.52),), (3.0,))
    items = [eg.EGItem("p0", 25.0, 2.52, gold_anchor="word_end", sidecars=sc),
             eg.EGItem("p1", 25.0, 3.0, gold_anchor="shot_boundary", sidecars=sc),
             eg.EGItem("p2", 25.0, 3.0, sidecars=sc)]
    good = eg.EGPrediction("p0", at={"anchor": "word_end", "ref": "thanks", "near_s": 2.5})
    res = eg.score_editground(items, {"p0": good})
    assert res[1].missing and res[1].anchor_correct is False
    assert res[2].missing and res[2].anchor_correct is None  # no gold anchor: nothing to get wrong
    missing = eg.summarize(res)
    malformed = eg.summarize(eg.score_editground(items, {"p0": good, "p1": eg.EGPrediction("p1", malformed="bad row")}))
    assert missing["anchor_type_accuracy"] == malformed["anchor_type_accuracy"] == 0.5
