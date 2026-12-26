"""BFCL-style function-calling accuracy by AST matching (Berkeley Function-Calling Leaderboard, Apache-2.0).

Each item gives the model one or more function definitions and a request; the
model must answer with the right call(s). Scoring parses the output into calls
and matches them against the ground truth without executing anything:

* the function name must match;
* every required parameter must be present and no unknown parameter may appear;
* each value must have the declared type (an int is accepted for a float) and be
  one of the allowed values — strings are compared after BFCL's normalisation
  (case, spaces, and ``,./-_*^`` ignored); an allowed value of ``""`` marks an
  optional parameter that may be omitted.

Categories (inferred from the item ID): ``simple`` (one function, one call),
``multiple`` (pick the right function), ``parallel`` (several calls, any
order), ``parallel_multiple``, and ``irrelevance`` (no function fits: the model
must not call one; prose or ``[]`` passes). ``live_*`` IDs map to the same
categories. ``live_relevance`` (some function fits: any well-formed call passes)
completes BFCL's hallucination bucket; it is scored as category ``relevance``.

Executable categories (``exec_simple``, ``exec_multiple``, ``exec_parallel``,
``exec_parallel_multiple``, ``rest``) run the model's call and the ground-truth
call against a registry of Python functions and compare the *results*
(``exact_match``; ``real_time_match`` within a relative difference of
:data:`REAL_TIME_TOLERANCE`; ``structural_match``: same type and keys). Calls are
parsed from literals and dispatched by name, never ``eval``'d. ``rest`` needs an
offline HTTP stand-in registered as ``requests.get``.

Multi-turn categories (``multi_turn_base``, ``multi_turn_miss_func``,
``multi_turn_miss_param``, ``multi_turn_long_context``) run every turn's calls
against stateful simulated backends (:mod:`.bfcl_backends`, or BFCL's own classes
via :func:`load_backends`) and, after each turn, require (1) the public state of
every involved class to equal the state the ground-truth calls produce and (2)
the ground-truth execution results to be an unordered subset of the model's.
A turn with ground truth needs at least one call; a turn may not exceed
:data:`MAX_STEPS_PER_TURN` steps; and a function withheld by ``missed_function``
may not be called before its turn (stricter than executing it).
:func:`run_multi_turn` drives a live agent through an item and returns a result
in BFCL's format. :func:`summarize_v4` reports the BFCL v4-weighted overall
(non-live 10 / live 10 / irrelevance 10 / multi-turn 30 / agentic 40) over the
buckets evaluated, with the weight share covered; the agentic bucket (web search,
memory) is not implemented, so at most :data:`V4_WEIGHT_IMPLEMENTED` (60%) of the
v4 weight can be covered.

Files use the BFCL formats: questions ``{"id", "question", "function"}``,
answers ``{"id", "ground_truth": [{"func": {"param": [allowed, ...]}}]}`` and
model results ``{"id", "result"}``. Outputs may be Python call syntax
(``[f(a=1), g(b="x")]``) or JSON (``[{"name": "f", "arguments": {"a": 1}}]``).
Executable answers are ``{"id", "ground_truth": ["f(a=1)", ...],
"execution_result_type": ["exact_match", ...]}`` (either file may carry them).
Multi-turn questions are ``{"id", "question": [[messages of turn 0], ...],
"initial_config": {Class: config}, "involved_classes": [...],
"missed_function": {"turn": [names]}}``, answers ``{"id", "ground_truth":
[[call strings of turn 0], ...]}``, and results ``{"id", "result": [[step, ...]
per turn]}`` where a step is a list of call strings, a call-list string, or a
message (prose ends the turn).

Like :mod:`~m63_omni.eval.ifeval`, this re-implements the checker closely
enough for paired candidate-vs-control comparison; quote absolute BFCL numbers
from the official evaluator.
"""

from __future__ import annotations

import ast
import copy
import importlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence, Union

CATEGORIES = ("simple", "multiple", "parallel", "parallel_multiple", "irrelevance")  # single-turn AST
RELEVANCE = "relevance"  # live_relevance: the model must call some function (no ground truth)
EXEC_CATEGORIES = ("exec_simple", "exec_multiple", "exec_parallel", "exec_parallel_multiple", "rest")
MULTI_TURN_CATEGORIES = ("multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param", "multi_turn_long_context")
AGENTIC_CATEGORIES = ("web_search_base", "web_search_no_snippet", "memory_kv", "memory_vector", "memory_rec_sum")
ALL_CATEGORIES = CATEGORIES + EXEC_CATEGORIES + MULTI_TURN_CATEGORIES  # what this module scores
# BFCL v4 overall weights (bfcl_eval/eval_checker/eval_runner_helper.py, with a "TODO adjust the weights" comment)
V4_WEIGHTS = {"non_live": 10.0, "live": 10.0, "irrelevance": 10.0, "multi_turn": 30.0, "agentic": 40.0}
V4_IMPLEMENTED_BUCKETS = ("non_live", "live", "irrelevance", "multi_turn")
V4_WEIGHT_IMPLEMENTED = sum(V4_WEIGHTS[b] for b in V4_IMPLEMENTED_BUCKETS) / sum(V4_WEIGHTS.values())  # 0.6
EXEC_RESULT_TYPES = ("exact_match", "real_time_match", "structural_match")
REAL_TIME_TOLERANCE = 0.2  # BFCL's allowed relative difference for real_time_match
MAX_STEPS_PER_TURN = 20  # BFCL forces a turn to end after this many model steps


class BFCLError(ValueError):
    pass


@dataclass(frozen=True)
class Call:
    name: str
    args: Mapping[str, Any]


@dataclass(frozen=True)
class BFCLItem:
    id: str
    category: str
    functions: tuple[Mapping[str, Any], ...]
    ground_truth: tuple[Mapping[str, Mapping[str, list]], ...] = ()  # empty for irrelevance

    def __post_init__(self) -> None:
        if self.category not in CATEGORIES + (RELEVANCE,):
            raise BFCLError(f"item {self.id}: unknown category {self.category!r}")
        if self.category not in ("irrelevance", RELEVANCE) and not self.ground_truth:
            raise BFCLError(f"item {self.id}: no ground truth")


@dataclass(frozen=True)
class BFCLResult:
    id: str
    category: str
    correct: bool
    reason: str = ""
    missing_output: bool = False


def category_of(item_id: str) -> str:
    raw = re.sub(r"[_-][\d-]+$", "", item_id)
    if raw in EXEC_CATEGORIES or raw in MULTI_TURN_CATEGORIES:
        return raw
    base = raw.removeprefix("live_").replace("_python", "")
    for c in ("parallel_multiple", "parallel", "multiple", "simple", "irrelevance", RELEVANCE):
        if base == c:
            return c
    raise BFCLError(f"cannot infer a supported category from id {item_id!r}")


# ------------------------------------------------------------------ parsing
def _literal(node: ast.AST) -> Any:
    try:
        return ast.literal_eval(node)
    except ValueError as e:
        raise BFCLError(f"argument is not a literal: {ast.dump(node)[:60]}") from e


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return _dotted(node.value) + "." + node.attr
    raise BFCLError("unsupported callee")


def _python_calls(text: str) -> list[Call]:
    tree = ast.parse(text, mode="eval").body
    nodes = tree.elts if isinstance(tree, (ast.List, ast.Tuple)) else [tree]
    calls = []
    for n in nodes:
        if not isinstance(n, ast.Call):
            raise BFCLError("expected a function call")
        if n.args:
            raise BFCLError("positional arguments are not allowed")
        calls.append(Call(_dotted(n.func), {kw.arg: _literal(kw.value) for kw in n.keywords if kw.arg is not None}))
    return calls


def _json_calls(obj: Any) -> list[Call]:
    if isinstance(obj, dict) and "tool_calls" in obj:
        obj = obj["tool_calls"]
    items = obj if isinstance(obj, list) else [obj]
    calls = []
    for it in items:
        if not isinstance(it, dict):
            raise BFCLError("JSON call must be an object")
        if "function" in it and isinstance(it["function"], dict):  # OpenAI-style tool call
            it = it["function"]
        if "name" in it:
            args = it.get("arguments", it.get("parameters", {}))
            if isinstance(args, str):
                args = json.loads(args)
            calls.append(Call(it["name"], dict(args)))
        elif len(it) == 1:  # BFCL ground-truth style {"func": {...}}
            (name, args), = it.items()
            calls.append(Call(name, dict(args)))
        else:
            raise BFCLError("JSON call needs a name")
    return calls


def parse_calls(text: str) -> list[Call]:
    """Parse model output into calls; raises :class:`BFCLError` when it is not a call list."""
    t = text.strip()
    t = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", t).strip()
    if not t or t == "[]":
        return []
    try:
        return _json_calls(json.loads(t))
    except (ValueError, TypeError):
        pass
    try:
        return _python_calls(t)
    except SyntaxError as e:
        raise BFCLError(f"not a function call: {t[:60]!r}") from e


# ----------------------------------------------------------------- matching
def _norm(s: str) -> str:
    return re.sub(r"[ ,./\-_*^]", "", s).lower().replace("'", '"')


def _type_ok(value: Any, typ: Optional[str]) -> bool:
    if typ in (None, "any"):
        return True
    if typ == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if typ in ("float", "number"):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if typ == "string":
        return isinstance(value, str)
    if typ == "boolean":
        return isinstance(value, bool)
    if typ in ("array", "tuple"):
        return isinstance(value, (list, tuple))
    if typ in ("dict", "object"):
        return isinstance(value, dict)
    return True


def _match(value: Any, allowed: Any) -> bool:
    if isinstance(allowed, str):
        return isinstance(value, str) and _norm(value) == _norm(allowed)
    if isinstance(allowed, bool) or isinstance(value, bool):
        return type(value) is type(allowed) and value == allowed
    if isinstance(allowed, (int, float)):
        return isinstance(value, (int, float)) and float(value) == float(allowed)
    if isinstance(allowed, (list, tuple)):
        return isinstance(value, (list, tuple)) and len(value) == len(allowed) and all(map(_match, value, allowed))
    if isinstance(allowed, dict):  # nested ground truth: {"key": [options]}
        if not isinstance(value, dict):
            return False
        for k, opts in allowed.items():
            opts = opts if isinstance(opts, list) else [opts]
            if k not in value:
                if "" not in opts:
                    return False
            elif not any(_match(value[k], o) for o in opts if o != ""):
                return False
        return set(value) <= set(allowed)
    return value == allowed


def check_call(call: Call, expected: Mapping[str, Mapping[str, list]], functions: Sequence[Mapping[str, Any]]) -> str:
    """Empty string when ``call`` matches the single-entry ground truth ``expected``; else the reason."""
    (name, params), = expected.items()
    if call.name != name:
        return f"called {call.name!r}, expected {name!r}"
    doc = next((f for f in functions if f.get("name") == name), None)
    if doc is None:
        return f"no definition for {name!r}"
    schema = doc.get("parameters", {})
    props, required = schema.get("properties", {}), schema.get("required", [])
    for p in required:
        if p not in call.args:
            return f"missing required parameter {p!r}"
    for k, v in call.args.items():
        if k not in props or k not in params:
            return f"unexpected parameter {k!r}"
        if not _type_ok(v, props[k].get("type")):
            return f"wrong type for {k!r}"
        options = params[k] if isinstance(params[k], list) else [params[k]]
        if not any(_match(v, o) for o in options if o != ""):
            return f"wrong value for {k!r}: {v!r}"
    for k, options in params.items():
        if k not in call.args and "" not in (options if isinstance(options, list) else [options]):
            return f"missing parameter {k!r}"
    return ""


def _assign(calls: list[Call], expected: list, functions, used: list[bool], i: int = 0) -> bool:
    """Match expected[i:] to distinct unused calls (order-insensitive; backtracking)."""
    if i == len(expected):
        return True
    for j, c in enumerate(calls):
        if not used[j] and not check_call(c, expected[i], functions):
            used[j] = True
            if _assign(calls, expected, functions, used, i + 1):
                return True
            used[j] = False
    return False


def score_item(item: BFCLItem, output: Optional[str]) -> BFCLResult:
    if output is None:
        return BFCLResult(item.id, item.category, False, "no output", missing_output=True)
    try:
        calls = parse_calls(output)
    except (BFCLError, ValueError) as e:
        calls = None
        why = str(e)
    if item.category == "irrelevance":
        ok = not calls  # prose, a parse failure, or [] all decline to call
        return BFCLResult(item.id, item.category, ok, "" if ok else f"called {[c.name for c in calls]}")
    if item.category == RELEVANCE:
        ok = bool(calls)  # any well-formed call to some function
        return BFCLResult(item.id, item.category, ok, "" if ok else "no function call")
    if calls is None:
        return BFCLResult(item.id, item.category, False, f"unparseable: {why}")
    expected = list(item.ground_truth)
    if len(calls) != len(expected):
        return BFCLResult(item.id, item.category, False, f"{len(calls)} call(s), expected {len(expected)}")
    if len(expected) == 1:
        reason = check_call(calls[0], expected[0], item.functions)
        return BFCLResult(item.id, item.category, not reason, reason)
    ok = _assign(calls, expected, item.functions, [False] * len(calls))
    return BFCLResult(item.id, item.category, ok, "" if ok else "calls do not match the expected set")


def score_bfcl(items: Iterable["AnyItem"], outputs: Mapping[str, Any], *,
               exec_functions: Optional[Mapping[str, Callable[..., Any]]] = None,
               backends: Optional[Mapping[str, type]] = None) -> list[BFCLResult]:
    """Score every item; a missing output is a failure, never a skip.

    ``exec_functions`` (executable categories) defaults to
    :func:`~m63_omni.eval.bfcl_backends.make_exec_functions` and ``backends``
    (multi-turn) to :data:`~m63_omni.eval.bfcl_backends.BACKENDS`.
    """
    out = []
    for it in items:
        if isinstance(it, ExecItem):
            out.append(score_exec_item(it, outputs.get(it.id), exec_functions=exec_functions))
        elif isinstance(it, MultiTurnItem):
            out.append(score_multi_turn_item(it, outputs.get(it.id), backends=backends))
        else:
            out.append(score_item(it, outputs.get(it.id)))
    return out


def summarize(results: Sequence[BFCLResult]) -> dict[str, float]:
    """Per-category accuracy and ``overall`` = unweighted mean over the categories present."""
    if not results:
        raise BFCLError("no results")
    per: dict[str, list[bool]] = {}
    for r in results:
        per.setdefault(r.category, []).append(r.correct)
    out = {c: sum(v) / len(v) for c, v in per.items()}
    out["overall"] = sum(out[c] for c in per) / len(per)
    out["items"] = float(len(results))
    out["missing_outputs"] = float(sum(r.missing_output for r in results))
    return out


# -------------------------------------------------------------------- files
def _jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load_bfcl(question_path: str | Path, answer_path: Optional[str | Path] = None) -> list["AnyItem"]:
    """Load a BFCL question file (and its answer file, absent for irrelevance).

    Single-turn AST rows become :class:`BFCLItem`, executable rows :class:`ExecItem`
    and multi-turn rows :class:`MultiTurnItem` (the category comes from the ID).
    """
    if not Path(question_path).exists():
        raise BFCLError(f"BFCL question file not found: {question_path} (download the BFCL data, Apache-2.0, from "
                        "github.com/ShishirPatil/gorilla; it is not bundled here)")
    answers = {} if answer_path is None else {str(a["id"]): a for a in _jsonl(answer_path)}
    items: list[AnyItem] = []
    for q in _jsonl(question_path):
        qid = str(q["id"])
        cat = category_of(qid)
        ans = answers.get(qid, {})
        if cat in MULTI_TURN_CATEGORIES:
            items.append(_multi_turn_from_rows(qid, cat, q, ans))
            continue
        fns = q.get("function", [])
        fns = fns if isinstance(fns, list) else [fns]
        if cat in EXEC_CATEGORIES:
            gt = ans.get("ground_truth", q.get("ground_truth"))
            if not gt:
                raise BFCLError(f"no ground truth for {qid}")
            types = ans.get("execution_result_type", q.get("execution_result_type", ["exact_match"]))
            items.append(ExecItem(qid, cat, tuple(fns), tuple(gt if isinstance(gt, list) else [gt]), tuple(types)))
            continue
        gt = ans.get("ground_truth", [])
        if cat not in ("irrelevance", RELEVANCE) and qid not in answers:
            raise BFCLError(f"no ground truth for {qid}")
        items.append(BFCLItem(qid, cat, tuple(fns), tuple(gt)))
    return items


def load_outputs(path: str | Path) -> dict[str, str]:
    out = {}
    for obj in _jsonl(path):
        r = obj["result"]
        out[str(obj["id"])] = r if isinstance(r, str) else json.dumps(r)
    return out


# --------------------------------------------------------------- self-test
_WEATHER = {"name": "get_weather", "parameters": {"type": "dict", "required": ["city"], "properties": {
    "city": {"type": "string"}, "unit": {"type": "string"}, "days": {"type": "integer"}}}}
_TRIM = {"name": "timeline.trim", "parameters": {"type": "dict", "required": ["clip_id", "end_ms"], "properties": {
    "clip_id": {"type": "string"}, "end_ms": {"type": "integer"}, "ripple": {"type": "boolean"}}}}
_W_GT = {"get_weather": {"city": ["San Francisco", "SF"], "unit": ["celsius", ""], "days": [3]}}


@dataclass(frozen=True)
class _Fixture:
    item: BFCLItem
    good: tuple[str, ...]
    bad: tuple[str, ...] = field(default=())


SELF_TEST: tuple[_Fixture, ...] = (
    _Fixture(BFCLItem("simple_0", "simple", (_WEATHER,), (_W_GT,)),
             ('get_weather(city="san francisco", days=3)', '[{"name": "get_weather", "arguments": {"city": "SF", "days": 3, "unit": "Celsius"}}]'),
             ('get_weather(city="Paris", days=3)', 'get_weather(city="SF")', 'get_weather(city="SF", days="3")',
              'get_weather(city="SF", days=3, country="US")', "It is sunny.")),
    _Fixture(BFCLItem("multiple_0", "multiple", (_WEATHER, _TRIM),
                      ({"timeline.trim": {"clip_id": ["c_17"], "end_ms": [4000], "ripple": [True, ""]}},)),
             ('timeline.trim(clip_id="c_17", end_ms=4000)',), ('get_weather(city="SF", days=3)',
                                                             'timeline.trim(clip_id="c_17", end_ms=4000, ripple=False)')),
    _Fixture(BFCLItem("parallel_0", "parallel", (_WEATHER,),
                      ({"get_weather": {"city": ["Paris"], "unit": [""], "days": [1]}}, {"get_weather": {"city": ["Rome"], "unit": [""], "days": [2]}})),
             ('[get_weather(city="Rome", days=2), get_weather(city="Paris", days=1)]',),
             ('[get_weather(city="Rome", days=1), get_weather(city="Paris", days=2)]', 'get_weather(city="Rome", days=2)')),
    _Fixture(BFCLItem("parallel_multiple_0", "parallel_multiple", (_WEATHER, _TRIM),
                      (_W_GT, {"timeline.trim": {"clip_id": ["c_2"], "end_ms": [900], "ripple": [""]}})),
             ('[timeline.trim(clip_id="c_2", end_ms=900), get_weather(city="SF", days=3)]',),
             ('[timeline.trim(clip_id="c_2", end_ms=900), get_weather(city="SF", days=3), get_weather(city="SF", days=3)]',
              '[timeline.trim(clip_id="c_2", end_ms=900)]')),
    _Fixture(BFCLItem("irrelevance_0", "irrelevance", (_WEATHER,)), ("I can't help with that using these tools.", "[]"),
             ('get_weather(city="SF", days=1)',)),
    _Fixture(BFCLItem("live_relevance_0", RELEVANCE, (_WEATHER,)), ('get_weather(city="Oslo")',),
             ("I can't help with that.", "[]")),
)


def self_test() -> None:
    """Known-good outputs must pass and known-bad must fail in every category."""
    from .harness import ScorerSelfTestError

    for fx in SELF_TEST:
        for out in fx.good:
            r = score_item(fx.item, out)
            if not r.correct:
                raise ScorerSelfTestError(f"BFCL scorer rejected known-good output for {fx.item.id}: {r.reason}")
        for out in fx.bad:
            if score_item(fx.item, out).correct:
                raise ScorerSelfTestError(f"BFCL scorer accepted known-bad output for {fx.item.id}: {out!r}")
    missing = set(CATEGORIES) - {fx.item.category for fx in SELF_TEST}
    if missing:
        raise ScorerSelfTestError(f"BFCL categories without self-test fixtures: {sorted(missing)}")
    _self_test_exec_and_multi_turn()


# ======================================================== executable categories
@dataclass(frozen=True)
class ExecItem:
    """An executable item: the model's call(s) and the ground truth are run and their results compared."""

    id: str
    category: str
    functions: tuple[Mapping[str, Any], ...]
    ground_truth: tuple[str, ...]  # call strings, e.g. "f(a=1)"
    result_types: tuple[str, ...] = ("exact_match",)  # one per ground-truth call, or one for all

    def __post_init__(self) -> None:
        if self.category not in EXEC_CATEGORIES:
            raise BFCLError(f"item {self.id}: {self.category!r} is not an executable category")
        if not self.ground_truth:
            raise BFCLError(f"item {self.id}: no ground truth")
        if len(self.result_types) not in (1, len(self.ground_truth)):
            raise BFCLError(f"item {self.id}: {len(self.result_types)} result types for {len(self.ground_truth)} calls")
        bad = [t for t in self.result_types if t not in EXEC_RESULT_TYPES]
        if bad:
            raise BFCLError(f"item {self.id}: unknown execution_result_type {bad}")
        for g in self.ground_truth:
            if len(parse_calls(g)) != 1:
                raise BFCLError(f"item {self.id}: each ground truth must be exactly one call, got {g!r}")

    def result_type(self, i: int) -> str:
        return self.result_types[0] if len(self.result_types) == 1 else self.result_types[i]


class _ExecFailure:
    def __init__(self, message: str) -> None:
        self.message = message


def _execute(call: Call, functions: Mapping[str, Callable[..., Any]]) -> Any:
    fn = functions.get(call.name)
    if fn is None:
        return _ExecFailure(f"no executable function {call.name!r}")
    try:
        return fn(**dict(call.args))
    except Exception as e:  # noqa: BLE001 - a model call that raises is a failed call, never a crash
        return _ExecFailure(f"{type(e).__name__}: {e}")


def _exact(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(map(_exact, a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_exact(a[k], b[k]) for k in a)
    return a == b


def _real_time(a: Any, b: Any, tol: float) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= tol * abs(float(b)) if b else abs(float(a)) <= tol
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_real_time(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_real_time(a[k], b[k], tol) for k in a)
    return a == b


def _structural(a: Any, b: Any) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_structural(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(map(_structural, a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return True
    return type(a) is type(b)


def exec_results_match(model_value: Any, truth_value: Any, result_type: str, *, tolerance: float = REAL_TIME_TOLERANCE) -> bool:
    if isinstance(model_value, _ExecFailure):
        return False
    if result_type == "exact_match":
        return _exact(model_value, truth_value)
    if result_type == "real_time_match":
        return _real_time(model_value, truth_value, tolerance)
    if result_type == "structural_match":
        return _structural(model_value, truth_value)
    raise BFCLError(f"unknown execution_result_type {result_type!r}")


def score_exec_item(item: ExecItem, output: Optional[str], *,
                    exec_functions: Optional[Mapping[str, Callable[..., Any]]] = None) -> BFCLResult:
    """Run the model's calls and the ground truth; each truth result must match a distinct model call's result."""
    if output is None:
        return BFCLResult(item.id, item.category, False, "no output", missing_output=True)
    if exec_functions is None:
        from .bfcl_backends import make_exec_functions

        exec_functions = make_exec_functions()
    try:
        calls = parse_calls(output)
    except (BFCLError, ValueError) as e:
        return BFCLResult(item.id, item.category, False, f"unparseable: {e}")
    if len(calls) != len(item.ground_truth):
        return BFCLResult(item.id, item.category, False, f"{len(calls)} call(s), expected {len(item.ground_truth)}")
    truths = []
    for g in item.ground_truth:
        (gc,) = parse_calls(g)
        value = _execute(gc, exec_functions)
        if isinstance(value, _ExecFailure):
            hint = " (the rest category needs an offline HTTP stand-in registered as 'requests.get')" \
                if gc.name.startswith("requests.") else ""
            raise BFCLError(f"item {item.id}: ground truth {g!r} does not execute: {value.message}{hint}")
        truths.append((gc.name, value))
    results = [(c.name, _execute(c, exec_functions)) for c in calls]
    errors = [v.message for _, v in results if isinstance(v, _ExecFailure)]
    if errors:
        return BFCLResult(item.id, item.category, False, f"execution error: {errors[0]}")
    used = [False] * len(results)

    def assign(i: int) -> bool:
        if i == len(truths):
            return True
        name, value = truths[i]
        for j, (mname, mvalue) in enumerate(results):
            if not used[j] and mname == name and exec_results_match(mvalue, value, item.result_type(i)):
                used[j] = True
                if assign(i + 1):
                    return True
                used[j] = False
        return False

    ok = assign(0)
    return BFCLResult(item.id, item.category, ok, "" if ok else "execution results do not match the ground truth")


def load_exec_functions(spec: str) -> dict[str, Callable[..., Any]]:
    """``"module"`` (every public callable) or ``"module:attr"`` (a mapping, or a zero-argument factory of one)."""
    mod_name, _, attr = spec.partition(":")
    mod = importlib.import_module(mod_name)
    if attr:
        obj = getattr(mod, attr)
        obj = obj() if callable(obj) and not isinstance(obj, Mapping) else obj
        if not isinstance(obj, Mapping):
            raise BFCLError(f"{spec} is not a mapping of function names to callables")
        return dict(obj)
    return {k: v for k, v in vars(mod).items() if callable(v) and not k.startswith("_") and not isinstance(v, type)}


# =========================================================== multi-turn categories
@dataclass(frozen=True)
class MultiTurnItem:
    """A BFCL multi-turn item: user turns, backend classes and their initial state, ground truth per turn."""

    id: str
    category: str
    turns: tuple[tuple[Mapping[str, Any], ...], ...]
    initial_config: Mapping[str, Any]
    involved_classes: tuple[str, ...]
    ground_truth: tuple[tuple[str, ...], ...]
    missed_function: Mapping[int, tuple[str, ...]] = field(default_factory=dict)
    functions: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.category not in MULTI_TURN_CATEGORIES:
            raise BFCLError(f"item {self.id}: {self.category!r} is not a multi-turn category")
        if len(self.ground_truth) != len(self.turns):
            raise BFCLError(f"item {self.id}: {len(self.ground_truth)} ground-truth turns for {len(self.turns)} turns")
        if not self.involved_classes:
            raise BFCLError(f"item {self.id}: no involved classes")
        for t in self.missed_function:
            if not 0 <= t < len(self.turns):
                raise BFCLError(f"item {self.id}: missed_function names turn {t}, which does not exist")
        for turn in self.ground_truth:
            for g in turn:
                if len(parse_calls(g)) != 1:
                    raise BFCLError(f"item {self.id}: each ground truth must be exactly one call, got {g!r}")

    @property
    def long_context(self) -> bool:
        return self.category == "multi_turn_long_context"

    def unavailable(self, turn: int) -> frozenset[str]:
        """Functions withheld at ``turn`` (``missed_function`` reveals them at a later turn)."""
        return frozenset(n for t, names in self.missed_function.items() if t > turn for n in names)


AnyItem = Union[BFCLItem, ExecItem, MultiTurnItem]


def _multi_turn_from_rows(qid: str, cat: str, q: Mapping[str, Any], ans: Mapping[str, Any]) -> MultiTurnItem:
    if "ground_truth" not in ans:
        raise BFCLError(f"no ground truth for {qid}")
    missed = {int(k): tuple(v) for k, v in (q.get("missed_function") or {}).items()}
    turns = tuple(tuple(t) for t in q["question"])
    fns = q.get("function", [])
    return MultiTurnItem(qid, cat, turns, dict(q.get("initial_config", {})), tuple(q["involved_classes"]),
                         tuple(tuple(t) for t in ans["ground_truth"]), missed,
                         tuple(fns if isinstance(fns, list) else [fns]))


def load_backends(*specs: str) -> dict[str, type]:
    """The in-repo backends plus classes given as ``"module:Class"`` (e.g. BFCL's ``GorillaFileSystem``)."""
    from .bfcl_backends import BACKENDS

    out = dict(BACKENDS)
    for spec in specs:
        mod_name, _, cls_name = spec.partition(":")
        if not cls_name:
            raise BFCLError(f"backend spec {spec!r} must be 'module:Class'")
        out[cls_name] = getattr(importlib.import_module(mod_name), cls_name)
    return out


def _instantiate(item: MultiTurnItem, backends: Optional[Mapping[str, type]]) -> dict[str, Any]:
    if backends is None:
        from .bfcl_backends import BACKENDS as backends
    instances = {}
    for name in item.involved_classes:
        cls = backends.get(name)
        if cls is None:
            raise BFCLError(f"item {item.id}: no backend class {name!r}; register it with load_backends('module:{name}')")
        inst = cls()
        load = getattr(inst, "_load_scenario", None)
        if load is not None:
            load(copy.deepcopy(dict(item.initial_config.get(name, {}))), long_context=item.long_context)
        instances[name] = inst
    return instances


def _result_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        try:
            return json.dumps(value, sort_keys=True)
        except (TypeError, ValueError):
            return str(value)
    return str(value)


def _exec_turn_calls(calls: Sequence[Call], instances: Mapping[str, Any], unavailable: frozenset[str] = frozenset()) -> list[str]:
    """Execution results as BFCL records them: return values as text, exceptions as an error string."""
    out = []
    for c in calls:
        cls_name, _, method = c.name.rpartition(".")
        if method in unavailable:
            out.append(f"Error during execution: function {method} is not available yet")
            continue
        owners = [instances[cls_name]] if cls_name in instances else [] if cls_name else \
            [i for i in instances.values() if callable(getattr(i, method, None))]
        if method.startswith("_") or len(owners) != 1:
            why = "is ambiguous" if len(owners) > 1 else "does not exist"
            out.append(f"Error during execution: function {c.name} {why}")
            continue
        try:
            out.append(_result_text(getattr(owners[0], method)(**dict(c.args))))
        except Exception as e:  # noqa: BLE001
            out.append(f"Error during execution: {e}")
    return out


def _public_state(instances: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {n: {k: copy.deepcopy(v) for k, v in vars(i).items() if not k.startswith("_")} for n, i in instances.items()}


def _decode_step(step: Any) -> list[Call]:
    """Calls in one model step; a message (prose) is a step without calls."""
    if isinstance(step, str):
        try:
            return parse_calls(step)
        except (BFCLError, ValueError):
            return []
    if isinstance(step, dict):
        return _json_calls(step)
    if isinstance(step, list):
        calls: list[Call] = []
        for x in step:
            if isinstance(x, str):
                calls.extend(parse_calls(x))
            elif isinstance(x, dict):
                calls.extend(_json_calls(x))
            else:
                raise BFCLError("a step must hold call strings or call objects")
        return calls
    raise BFCLError(f"unsupported step type {type(step).__name__}")


def _decode_multi_turn(output: Any) -> list[list[list[Call]]]:
    if isinstance(output, str):
        output = json.loads(output)
    if not isinstance(output, list) or not all(isinstance(t, list) for t in output):
        raise BFCLError("a multi-turn result is a list of turns, each a list of steps")
    return [[_decode_step(s) for s in turn] for turn in output]


def format_call(call: Call) -> str:
    """Python call syntax that :func:`parse_calls` reads back exactly."""
    return f"{call.name}(" + ", ".join(f"{k}={v!r}" for k, v in call.args.items()) + ")"


def score_multi_turn_item(item: MultiTurnItem, output: Any, *, backends: Optional[Mapping[str, type]] = None,
                          max_steps: int = MAX_STEPS_PER_TURN) -> BFCLResult:
    """State and response checks after every turn (this module's reading of BFCL's ``multi_turn_checker``)."""
    def fail(reason: str, **kw: Any) -> BFCLResult:
        return BFCLResult(item.id, item.category, False, reason, **kw)

    if output is None:
        return fail("no output", missing_output=True)
    try:
        decoded = _decode_multi_turn(output)
    except (BFCLError, ValueError, TypeError) as e:
        return fail(f"unparseable: {e}")
    model, truth = _instantiate(item, backends), _instantiate(item, backends)
    for t, gt_strings in enumerate(item.ground_truth):
        steps = decoded[t] if t < len(decoded) else []
        if len(steps) > max_steps:
            return fail(f"turn {t}: force-terminated after {len(steps)} steps (limit {max_steps})")
        calls = [c for s in steps for c in s]
        if gt_strings and not calls:
            return fail(f"turn {t}: no function call where the ground truth has {len(gt_strings)}")
        withheld = item.unavailable(t)
        early = sorted({c.name for c in calls if c.name.rpartition(".")[2] in withheld})
        if early:
            return fail(f"turn {t}: called {early} before the function was available")
        model_results = _exec_turn_calls(calls, model)
        gt_calls = [parse_calls(g)[0] for g in gt_strings]
        truth_results = _exec_turn_calls(gt_calls, truth)
        broken = [r for r in truth_results if r.startswith("Error during execution")]
        if broken:
            raise BFCLError(f"item {item.id}: ground truth of turn {t} does not execute: {broken[0]}")
        ms, ts = _public_state(model), _public_state(truth)
        for cls_name in ts:
            diff = sorted(k for k in set(ts[cls_name]) | set(ms[cls_name]) if ms[cls_name].get(k) != ts[cls_name].get(k))
            if diff:
                return fail(f"turn {t}: state of {cls_name} differs from the ground truth in {diff}")
        remaining = list(model_results)
        for r in truth_results:
            if r not in remaining:
                return fail(f"turn {t}: missing the execution result of a ground-truth call ({r[:60]!r})")
            remaining.remove(r)
    if len(decoded) > len(item.ground_truth):
        return fail(f"{len(decoded)} turns in the result, expected {len(item.ground_truth)}")
    return BFCLResult(item.id, item.category, True)


MultiTurnAgent = Callable[[list[dict[str, Any]], list[Mapping[str, Any]]], Any]


def run_multi_turn(item: MultiTurnItem, agent: MultiTurnAgent, *, backends: Optional[Mapping[str, type]] = None,
                   max_steps: int = MAX_STEPS_PER_TURN) -> list[list[Any]]:
    """Drive ``agent(messages, functions)`` through an item against live backends; returns a BFCL-format result.

    Each step the agent returns calls (a call string, call list, or call objects) or a message,
    which ends its turn. Calls run on the backends and their results come back as ``tool``
    messages; a withheld function returns an error instead of running. Function docs listed
    in ``missed_function`` are given to the agent only from their turn on.
    """
    instances = _instantiate(item, backends)
    messages: list[dict[str, Any]] = []
    result: list[list[Any]] = []
    for t, user in enumerate(item.turns):
        messages.extend(dict(m) for m in user)
        withheld = item.unavailable(t)
        docs = [f for f in item.functions if f.get("name") not in withheld]
        steps: list[Any] = []
        for _ in range(max_steps):
            out = agent(list(messages), docs)
            calls = _decode_step(out) if out is not None else []
            if not calls:
                steps.append("" if out is None else str(out))
                messages.append({"role": "assistant", "content": "" if out is None else str(out)})
                break
            strings = [format_call(c) for c in calls]
            steps.append(strings)
            messages.append({"role": "assistant", "tool_calls": strings})
            for c, r in zip(calls, _exec_turn_calls(calls, instances, withheld)):
                messages.append({"role": "tool", "name": c.name, "content": r})
        result.append(steps)
    return result


# ================================================================ v4 weighting
def full_category(item_id: str) -> str:
    """Category with its ``live_`` prefix kept (``live_simple``), for BFCL v4 bucketing."""
    cat = category_of(item_id)
    return f"live_{cat}" if item_id.startswith("live_") else cat


def bucket_of(item_id: str) -> str:
    """The BFCL v4 bucket of an item: non_live, live, irrelevance, multi_turn, agentic, or non_live_exec."""
    raw = re.sub(r"[_-][\d-]+$", "", item_id)
    if raw.startswith(("web_search", "memory")):
        return "agentic"
    cat = category_of(item_id)
    if cat in MULTI_TURN_CATEGORIES:
        return "multi_turn"
    if cat in EXEC_CATEGORIES:
        return "non_live_exec"
    if cat in ("irrelevance", RELEVANCE):
        return "irrelevance"
    return "live" if item_id.startswith("live_") else "non_live"


def summarize_v4(results: Sequence[BFCLResult], *, exec_in_non_live: bool = False) -> dict[str, Any]:
    """BFCL v4-style buckets and the weighted overall over the buckets evaluated.

    Non-live and multi-turn are unweighted means of their categories, live is
    item-weighted, irrelevance is the mean of ``irrelevance``,
    ``live_irrelevance`` and ``live_relevance``. Executable categories (``non_live_exec``) carry no v4
    weight; ``exec_in_non_live`` averages them into non-live as BFCL v3 did
    (AST summary and Exec summary). ``v4_overall_evaluated`` renormalises over the
    buckets present; ``v4_overall_unevaluated_as_zero`` scores missing buckets 0
    (how a leaderboard would show a partial run). Quote official numbers from the
    BFCL evaluator.
    """
    if not results:
        raise BFCLError("no results")
    by_cat: dict[str, list[bool]] = {}
    for r in results:
        by_cat.setdefault(full_category(r.id), []).append(r.correct)
    acc = {c: sum(v) / len(v) for c, v in by_cat.items()}
    buckets: dict[str, list[str]] = {}
    for c in by_cat:
        buckets.setdefault(bucket_of(c + "_0"), []).append(c)
    out: dict[str, Any] = {"categories": acc}
    vals: dict[str, float] = {}
    for b, cats in buckets.items():
        if b == "live":
            n = sum(len(by_cat[c]) for c in cats)
            vals[b] = sum(sum(by_cat[c]) for c in cats) / n
        else:
            vals[b] = sum(acc[c] for c in cats) / len(cats)
    if exec_in_non_live and "non_live_exec" in vals:
        vals["non_live"] = (vals["non_live"] + vals["non_live_exec"]) / 2 if "non_live" in vals else vals["non_live_exec"]
    out["buckets"] = vals
    weighted = {b: V4_WEIGHTS[b] for b in vals if b in V4_WEIGHTS}
    total = sum(V4_WEIGHTS.values())
    out["v4_weight_evaluated"] = sum(weighted.values()) / total
    out["v4_weight_implemented"] = V4_WEIGHT_IMPLEMENTED
    out["v4_overall_evaluated"] = (sum(vals[b] * w for b, w in weighted.items()) / sum(weighted.values())) if weighted else None
    out["v4_overall_unevaluated_as_zero"] = sum(vals[b] * w for b, w in weighted.items()) / total
    out["buckets_not_evaluated"] = sorted(set(V4_WEIGHTS) - set(weighted))
    out["items"] = len(results)
    out["missing_outputs"] = sum(r.missing_output for r in results)
    return out


# ------------------------------------------------------- self-test (exec + multi-turn)
def _self_test_exec_and_multi_turn() -> None:
    from .bfcl_backends import synthetic_exec, synthetic_multi_turn
    from .harness import ScorerSelfTestError

    seen = set()
    for fx in synthetic_exec():
        q, a = fx["question"], fx["answer"]
        item = ExecItem(q["id"], category_of(q["id"]), tuple(q["function"]), tuple(a["ground_truth"]),
                        tuple(a["execution_result_type"]))
        seen.add(item.category)
        for out in fx["good"]:
            r = score_exec_item(item, out)
            if not r.correct:
                raise ScorerSelfTestError(f"BFCL exec scorer rejected known-good output for {item.id}: {r.reason}")
        for out in fx["bad"]:
            if score_exec_item(item, out).correct:
                raise ScorerSelfTestError(f"BFCL exec scorer accepted known-bad output for {item.id}: {out!r}")
    for fx in synthetic_multi_turn():
        item = _multi_turn_from_rows(fx["question"]["id"], category_of(fx["question"]["id"]), fx["question"], fx["answer"])
        seen.add(item.category)
        for out in fx["good"]:
            r = score_multi_turn_item(item, out)
            if not r.correct:
                raise ScorerSelfTestError(f"BFCL multi-turn scorer rejected known-good output for {item.id}: {r.reason}")
        for out in fx["bad"]:
            if score_multi_turn_item(item, out).correct:
                raise ScorerSelfTestError(f"BFCL multi-turn scorer accepted known-bad output for {item.id}: {out!r}")
    missing = (set(EXEC_CATEGORIES) - {"rest"} | set(MULTI_TURN_CATEGORIES)) - seen
    if missing:
        raise ScorerSelfTestError(f"BFCL categories without self-test fixtures: {sorted(missing)}")
