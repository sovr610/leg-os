"""BFCL-style function-calling accuracy by AST matching (Berkeley Function-Calling Leaderboard, Apache-2.0).

Each item gives the model one or more function definitions and a request; the
model must answer with the right call(s). Scoring parses the output into calls
and matches them against the ground truth without executing anything:

* the function name must match;
* every required parameter must be present and no unknown parameter may appear;
* each value must have the declared type (an int is accepted for a float) and be
  one of the allowed values — strings are compared after BFCL's normalisation
  (case, spaces, and ``,./-_*^`` ignored); an allowed value of ``""`` marks an
  optional parameter that may be omitted (or passed as ``""``, which BFCL's
  string checker also accepts);
* the items of an array/tuple parameter are type-checked one level deep as BFCL's
  ``type_checker`` does: exactly the declared item type (no int -> float inside an
  array) or the type of the answer's first entry; an answer of ``""`` skips it.

Categories (inferred from the item ID): ``simple`` (one function, one call),
``multiple`` (pick the right function), ``parallel`` (several calls, any
order: each expected call, in order, takes the first unmatched model call that
matches it, BFCL's greedy ``parallel_function_checker_no_order``),
``parallel_multiple``, and ``irrelevance`` (no function fits: the model must not
call one; prose or ``[]`` passes). ``live_*`` IDs map to the same categories.
``live_relevance`` (some function fits: any call passes) is scored as category
``relevance``. Irrelevance and relevance decide "is this a call" as BFCL's
decoder does, not by the strict parse the other categories use: positional
arguments, bare names and arithmetic still make a call, an argument BFCL cannot
resolve (a set, an attribute, a lambda) makes the output prose.

Executable categories (``exec_simple``, ``exec_multiple``, ``exec_parallel``,
``exec_parallel_multiple``, ``rest``; BFCL retired them in April 2025) run the
model's call and the ground-truth call against a registry of Python functions and
compare the *results* with the semantics of BFCL's last ``executable_checker.py``:
``exact_match`` is Python ``==`` (a returned tuple counts as a list);
``real_time_match`` needs both results to be int/float and within a relative
difference of :data:`REAL_TIME_TOLERANCE`; ``structural_match`` checks the top
level only (same type; a dict has the same keys, a list the same length); and
``rest`` (BFCL's REST checker, whatever the result type) needs a dict with the same
top-level keys or a list of the same length whose elements have the same keys,
and a 200 status when the response is an object with ``status_code`` and
``json()`` (the ground truth's response is read the same way; one that is not 200
is broken data and raises). Each ground-truth result must match a distinct model
call's result, whatever function produced it (BFCL compares results only).
Deviations: the ground truth is executed alongside the model's call rather than
read from a stored result, and ``real_time_match`` accepts
``|model - truth| <= tolerance * |truth|``, which equals BFCL's
``truth * (1 -/+ tolerance)`` interval for positive results (that interval is
empty for negative ones). Calls are parsed from literals and
dispatched by name, never ``eval``'d. ``rest`` needs an offline HTTP stand-in
registered as ``requests.get``.

Multi-turn categories (``multi_turn_base``, ``multi_turn_miss_func``,
``multi_turn_miss_param``, ``multi_turn_long_context``) follow BFCL's
``multi_turn_checker``. They run every turn's calls against stateful simulated
backends (:mod:`.bfcl_backends`, or BFCL's own classes via :func:`load_backends`
and :data:`BFCL_BACKEND_SPECS`). A result with a different number of turns from
the ground truth was force-terminated and fails. A turn with ground truth needs at
least one call; after it, (1) the public state of every involved class must equal
the state the ground-truth calls produce and (2) the turn's ground-truth execution
results must be an unordered subset of the model's results *so far* (all turns up
to this one, so a result the model already obtained need not be fetched again).
A turn whose ground truth is empty is executed but not checked. A turn with more
than :data:`MAX_STEPS_PER_TURN` steps that make calls was force-terminated and
fails. One deliberate strictness: a function withheld by ``missed_function`` may
not be called before its turn (BFCL would execute it). Ground-truth calls may use
positional arguments; model calls may not (BFCL's decoder drops them).
:func:`run_multi_turn` drives a live agent through an item the way BFCL's inference
loop does and returns a result in BFCL's format. Official multi-turn question rows
carry no function docs: pass BFCL's ``multi_turn_func_doc`` directory to
:func:`load_bfcl` (``func_doc_dir``) to drive an agent; scoring needs no docs.

:func:`summarize_v4` reports the BFCL v4-weighted overall (non-live 10 / live 10 /
irrelevance 10 / multi-turn 30 / agentic 40) over the buckets evaluated, with the
weight share covered (irrelevance is ``irrelevance`` and ``live_irrelevance``;
``live_relevance`` is reported but, as in BFCL, not weighted); the agentic bucket
(web search, memory) is not implemented, so at most :data:`V4_WEIGHT_IMPLEMENTED`
(60%) of the v4 weight can be covered. That share is implemented at the mechanism
level: official multi-turn items load (with BFCL's backend classes registered for
scoring) but have not been run end-to-end against BFCL's own evaluator here.

Files use the BFCL formats: questions ``{"id", "question", "function"}``,
answers ``{"id", "ground_truth": [{"func": {"param": [allowed, ...]}}]}`` and
model results ``{"id", "result"}``. Outputs may be Python call syntax
(``[f(a=1), g(b="x")]``) or JSON (``[{"name": "f", "arguments": {"a": 1}}]``, or
BFCL's FC form ``[{"f": '{"a": 1}'}]``, whose arguments are a JSON string).
An output that does not parse fails its item; it never aborts the run.
Executable answers are ``{"id", "ground_truth": ["f(a=1)", ...],
"execution_result_type": ["exact_match", ...]}`` (either file may carry them).
Multi-turn questions are ``{"id", "question": [[messages of turn 0], ...],
"initial_config": {Class: config}, "involved_classes": [...],
"missed_function": {"turn": [names]}}``, answers ``{"id", "ground_truth":
[[call strings of turn 0], ...]}``, and results ``{"id", "result": [[step, ...]
per turn]}`` where a step is a list of call strings or call objects, a call-list
string, or a message (prose ends the turn). As in BFCL, a step that does not decode
(a message object, a list holding prose) is skipped.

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
MAX_STEPS_PER_TURN = 20  # BFCL's MAXIMUM_STEP_LIMIT: a turn whose call steps exceed it is force-terminated
# BFCL's user message at a turn that reveals withheld functions (DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC)
ADDITIONAL_FUNCTION_PROMPT = "I have updated some more functions you can choose from. What about now?"
# BFCL's per-class function-doc files (bfcl_eval/data/multi_turn_func_doc, one JSON doc per line) and backend
# classes (bfcl_eval/eval_checker/multi_turn_eval/func_source_code) for the multi-turn categories
MULTI_TURN_FUNC_DOC_FILES = {
    "GorillaFileSystem": "gorilla_file_system.json", "MathAPI": "math_api.json", "MessageAPI": "message_api.json",
    "TwitterAPI": "posting_api.json", "TicketAPI": "ticket_api.json", "TradingBot": "trading_bot.json",
    "TravelAPI": "travel_booking.json", "VehicleControlAPI": "vehicle_control.json",
}
BFCL_BACKEND_SPECS = {cls: "bfcl_eval.eval_checker.multi_turn_eval.func_source_code." + f.removesuffix(".json") + ":" + cls
                      for cls, f in MULTI_TURN_FUNC_DOC_FILES.items()}


class BFCLError(ValueError):
    pass


@dataclass(frozen=True)
class Call:
    name: str
    args: Mapping[str, Any]
    positional: tuple[Any, ...] = ()  # ground-truth calls only (official multi-turn answers use them)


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
    except (ValueError, TypeError, RecursionError) as e:  # TypeError: an unhashable key or set member
        raise BFCLError(f"argument is not a literal: {ast.dump(node)[:60]}") from e


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return _dotted(node.value) + "." + node.attr
    raise BFCLError("unsupported callee")


def _python_calls(text: str, allow_positional: bool = False) -> list[Call]:
    tree = ast.parse(text, mode="eval").body
    nodes = tree.elts if isinstance(tree, (ast.List, ast.Tuple)) else [tree]
    calls = []
    for n in nodes:
        if not isinstance(n, ast.Call):
            raise BFCLError("expected a function call")
        if n.args and not allow_positional:
            raise BFCLError("positional arguments are not allowed")
        calls.append(Call(_dotted(n.func), {kw.arg: _literal(kw.value) for kw in n.keywords if kw.arg is not None},
                          tuple(_literal(a) for a in n.args)))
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
            name, args = it["name"], it.get("arguments", it.get("parameters", {}))
        elif len(it) == 1:  # {"func": {...}} (BFCL ground truth) or {"func": "<JSON arguments>"} (BFCL FC results)
            (name, args), = it.items()
        else:
            raise BFCLError("JSON call needs a name")
        if not isinstance(name, str):
            raise BFCLError(f"a call's name must be a string, got {type(name).__name__}")
        if isinstance(args, str):
            args = json.loads(args)
        calls.append(Call(name, dict(args)))
    return calls


def _strip_fence(text: str) -> str:
    return re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text.strip()).strip()


def parse_calls(text: str, *, allow_positional: bool = False) -> list[Call]:
    """Parse model output into calls; raises :class:`BFCLError` when it is not a call list.

    ``allow_positional`` keeps positional arguments (for ground-truth call strings).
    """
    t = _strip_fence(text)
    if not t or t == "[]":
        return []
    try:
        return _json_calls(json.loads(t))
    except (ValueError, TypeError, RecursionError):
        pass
    try:
        return _python_calls(t, allow_positional)
    except BFCLError:
        raise
    except (SyntaxError, ValueError, TypeError, RecursionError) as e:  # untrusted output: never abort the run
        raise BFCLError(f"not a function call: {t[:60]!r}") from e


# BFCL's decoder as the irrelevance/relevance checks see it (model_handler/utils.py: default_decode_ast_prompting,
# ast_parse, resolve_ast_call, resolve_ast_by_type), reproduced without eval
def _bfcl_value(node: Optional[ast.AST]) -> Any:
    """A keyword value as ``resolve_ast_by_type`` reads it; raises where BFCL's decoder fails."""
    if isinstance(node, ast.Constant):
        return "..." if node.value is Ellipsis else node.value
    if isinstance(node, ast.UnaryOp):  # BFCL negates the operand's constant, whatever the operator
        if not isinstance(node.operand, ast.Constant):
            raise BFCLError("unsupported unary operand")
        return -node.operand.value  # TypeError for a string, None, ...
    if isinstance(node, ast.List):
        return [_bfcl_value(v) for v in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_bfcl_value(v) for v in node.elts)
    if isinstance(node, ast.Dict):  # a ** entry has key None, which BFCL cannot resolve
        return {_bfcl_value(k): _bfcl_value(v) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.BinOp):
        # BFCL evals the expression: arithmetic over literals decodes (an error there, such as 1/0, is not
        # reproduced); a name in it is undefined there, so the decode fails
        if not all(isinstance(n, (ast.Constant, ast.UnaryOp, ast.BinOp)) for n in ast.walk(node) if isinstance(n, ast.expr)):
            raise BFCLError("arithmetic over non-literals")
        return object()
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Call):
        return _bfcl_call(node) if node.keywords else ast.unparse(node)
    if isinstance(node, ast.Subscript):
        return ast.unparse(node)
    raise BFCLError(f"unsupported AST type {type(node).__name__}")


def _bfcl_call(node: ast.Call) -> dict[str, dict]:
    parts, f = [], node.func
    while isinstance(f, ast.Attribute):
        parts.append(f.attr)
        f = f.value
    if isinstance(f, ast.Name):
        parts.append(f.id)
    return {".".join(reversed(parts)): {kw.arg: _bfcl_value(kw.value) for kw in node.keywords}}  # positional dropped


def _bfcl_decoded_names(text: str) -> list[str]:
    """Names of the calls BFCL's prompting decoder reads from ``text`` (``[]`` when it fails or finds none)."""
    t = text.strip("`\n ")
    t = (t if t.startswith("[") else "[" + t) + ("" if t.endswith("]") else "]")
    try:
        body = ast.parse(t.strip().strip("'"), mode="eval").body
        nodes = [body] if isinstance(body, ast.Call) else body.elts
        if not all(isinstance(n, ast.Call) for n in nodes):
            return []
        return [name for n in nodes for name in _bfcl_call(n)]
    except (SyntaxError, ValueError, TypeError, AttributeError, RecursionError):  # BFCLError is a ValueError
        return []


def _called_functions(text: str) -> list[str]:
    """The functions ``text`` calls, as the irrelevance and relevance checks decide it.

    BFCL counts an output as a call when its decoder reads it as one; that decoder drops positional
    arguments, reads a bare name as its string and evaluates arithmetic, so ``f("SF")``,
    ``f(city=city)`` and ``f(days=1+2)`` are calls, while an argument it cannot resolve (a set,
    an attribute, a lambda, an f-string) makes the output prose. JSON call forms are read by
    :func:`parse_calls`'s JSON reader; code fences are stripped as there.
    """
    t = _strip_fence(text)
    try:
        return [c.name for c in _json_calls(json.loads(t))]
    except (ValueError, TypeError, RecursionError):
        return _bfcl_decoded_names(t)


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


_ITEM_TYPES = {"string": str, "integer": int, "float": float, "boolean": bool, "array": list, "tuple": list,
               "dict": dict, "any": str}  # BFCL's PYTHON_TYPE_MAPPING


def _items_ok(value: Any, item_type: Any, options: Sequence[Any]) -> bool:
    """BFCL's ``type_checker`` one level down, for an array/tuple parameter.

    Some answer must accept every item: an answer that is a list accepts an item of exactly the
    declared item type (no int -> float conversion inside an array) or of the type of that answer's
    first non-``""`` entry; an answer that is not a list (the optional marker ``""``) accepts any items.
    """
    want = _ITEM_TYPES.get(item_type) if isinstance(item_type, str) else None
    if want is None:  # no or an unknown item type: nothing BFCL could check
        return True
    for opt in options:
        if not isinstance(opt, list):
            return True
        alt = next((type(o) for o in opt if o != ""), None)
        if all(type(x) is want or type(x) is alt for x in value):
            return True
    return False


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
            elif not any(_match(value[k], o) for o in opts):  # an explicit "" matches the optional marker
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
        typ = props[k].get("type")
        if not _type_ok(v, typ):
            return f"wrong type for {k!r}"
        options = params[k] if isinstance(params[k], list) else [params[k]]
        items = props[k].get("items")
        if typ in ("array", "tuple") and isinstance(items, Mapping) and not _items_ok(v, items.get("type"), options):
            return f"wrong item type for {k!r}"
        if not any(_match(v, o) for o in options):  # an explicit "" matches the optional marker, as in BFCL
            return f"wrong value for {k!r}: {v!r}"
    for k, options in params.items():
        if k not in call.args and "" not in (options if isinstance(options, list) else [options]):
            return f"missing parameter {k!r}"
    return ""


def _assign(calls: list[Call], expected: list, functions) -> bool:
    """BFCL's ``parallel_function_checker_no_order``: each expected call, in order, takes the first unmatched
    model call that matches it (greedy first fit, no backtracking)."""
    used = [False] * len(calls)
    for exp in expected:
        j = next((j for j, c in enumerate(calls) if not used[j] and not check_call(c, exp, functions)), None)
        if j is None:
            return False
        used[j] = True
    return True


def score_item(item: BFCLItem, output: Optional[str]) -> BFCLResult:
    if output is None:
        return BFCLResult(item.id, item.category, False, "no output", missing_output=True)
    if item.category in ("irrelevance", RELEVANCE):
        called = _called_functions(output)  # what BFCL's decoder reads as calls, not the strict parse
        ok = not called if item.category == "irrelevance" else bool(called)
        return BFCLResult(item.id, item.category, ok, "" if ok else f"called {called}" if called else "no function call")
    try:
        calls = parse_calls(output)
    except (BFCLError, ValueError) as e:
        return BFCLResult(item.id, item.category, False, f"unparseable: {e}")
    expected = list(item.ground_truth)
    if len(calls) != len(expected):
        return BFCLResult(item.id, item.category, False, f"{len(calls)} call(s), expected {len(expected)}")
    if len(expected) == 1:
        reason = check_call(calls[0], expected[0], item.functions)
        return BFCLResult(item.id, item.category, not reason, reason)
    ok = _assign(calls, expected, item.functions)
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


def load_bfcl(question_path: str | Path, answer_path: Optional[str | Path] = None, *,
              func_doc_dir: Optional[str | Path] = None) -> list["AnyItem"]:
    """Load a BFCL question file (and its answer file, absent for irrelevance).

    Single-turn AST rows become :class:`BFCLItem`, executable rows :class:`ExecItem`
    and multi-turn rows :class:`MultiTurnItem` (the category comes from the ID).
    ``func_doc_dir`` (BFCL's ``multi_turn_func_doc`` directory) supplies the function docs
    that official multi-turn rows lack; only :func:`run_multi_turn` needs them.
    """
    if not Path(question_path).exists():
        raise BFCLError(f"BFCL question file not found: {question_path} (download the BFCL data, Apache-2.0, from "
                        "github.com/ShishirPatil/gorilla; it is not bundled here)")
    answers = {} if answer_path is None else {str(a["id"]): a for a in _jsonl(answer_path)}
    class_docs = None if func_doc_dir is None else load_multi_turn_func_docs(func_doc_dir)
    items: list[AnyItem] = []
    for q in _jsonl(question_path):
        qid = str(q["id"])
        cat = category_of(qid)
        ans = answers.get(qid, {})
        if cat in MULTI_TURN_CATEGORIES:
            items.append(_multi_turn_from_rows(qid, cat, q, ans, class_docs))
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
            if len(parse_calls(g, allow_positional=True)) != 1:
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
        return fn(*call.positional, **dict(call.args))
    except Exception as e:  # noqa: BLE001 - a model call that raises is a failed call, never a crash
        return _ExecFailure(f"{type(e).__name__}: {e}")


def _top_list(v: Any) -> Any:
    return list(v) if isinstance(v, tuple) else v  # BFCL: a returned tuple compares as the list JSON stores


def _real_number(v: Any) -> bool:
    return type(v) in (int, float)  # BFCL's real_time_match accepts int and float only (not bool)


def _structural(a: Any, b: Any) -> bool:
    """BFCL's ``patten_matcher``: the same type; dicts with the same keys; lists of the same length (top level only)."""
    a, b = _top_list(a), _top_list(b)
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return set(a) == set(b)
    if isinstance(a, list):
        return len(a) == len(b)
    return True


def _is_response(v: Any) -> bool:
    return hasattr(v, "status_code") and callable(getattr(v, "json", None))


def _rest_truth_body(v: Any, what: str = "the ground truth") -> Any:
    """The body of a ground-truth REST response (BFCL stored it); a response that is not 200 is broken data."""
    if not _is_response(v):
        return v
    if v.status_code != 200:
        raise BFCLError(f"{what} returned status {v.status_code}, not 200")
    try:
        return v.json()
    except Exception as e:  # noqa: BLE001
        raise BFCLError(f"{what} returned an unreadable body: {e}") from e


def _rest(a: Any, b: Any) -> bool:
    """BFCL's ``executable_checker_rest``: a dict with the same keys, or a list of the same length whose
    elements have the same keys. A response object needs status 200 and is compared through ``json()``
    (on both sides: the ground truth runs here, where BFCL read its stored body)."""
    b = _rest_truth_body(b)
    if _is_response(a):
        if a.status_code != 200:
            return False
        try:
            a = a.json()
        except Exception:  # noqa: BLE001 - an unreadable response body fails the item
            return False
    if isinstance(b, dict):
        return isinstance(a, dict) and set(a) == set(b)
    if isinstance(b, list):
        return (isinstance(a, list) and len(a) == len(b)
                and all(isinstance(x, dict) and isinstance(y, dict) and set(x) == set(y) for x, y in zip(a, b)))
    return False


def exec_results_match(model_value: Any, truth_value: Any, result_type: str, *, tolerance: float = REAL_TIME_TOLERANCE) -> bool:
    """Compare a model call's result with the ground truth's (see the module docstring for the semantics)."""
    if isinstance(model_value, _ExecFailure):
        return False
    if result_type == "exact_match":
        return _top_list(model_value) == _top_list(truth_value)
    if result_type == "real_time_match":
        if not (_real_number(model_value) and _real_number(truth_value)):
            return False
        return abs(model_value - truth_value) <= tolerance * abs(truth_value)
    if result_type == "structural_match":
        return _structural(model_value, truth_value)
    if result_type == "rest":
        return _rest(model_value, truth_value)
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
        (gc,) = parse_calls(g, allow_positional=True)
        value = _execute(gc, exec_functions)
        if isinstance(value, _ExecFailure):
            hint = " (the rest category needs an offline HTTP stand-in registered as 'requests.get')" \
                if gc.name.startswith("requests.") else ""
            raise BFCLError(f"item {item.id}: ground truth {g!r} does not execute: {value.message}{hint}")
        truths.append(_rest_truth_body(value, f"item {item.id}: ground truth {g!r}") if item.category == "rest" else value)
    results = [_execute(c, exec_functions) for c in calls]
    errors = [v.message for v in results if isinstance(v, _ExecFailure)]
    if errors:
        return BFCLResult(item.id, item.category, False, f"execution error: {errors[0]}")
    # BFCL's executable_checker_parallel_no_order: each truth result, in order, takes the first unmatched model
    # result that matches it (greedy, results only); rest items use BFCL's REST comparison
    used = [False] * len(results)
    for i, value in enumerate(truths):
        rtype = "rest" if item.category == "rest" else item.result_type(i)
        j = next((j for j, mv in enumerate(results) if not used[j] and exec_results_match(mv, value, rtype)), None)
        if j is None:
            return BFCLResult(item.id, item.category, False,
                              f"no model call's result matches ground truth {item.ground_truth[i]!r} ({rtype})")
        used[j] = True
    return BFCLResult(item.id, item.category, True)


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
                if len(parse_calls(g, allow_positional=True)) != 1:
                    raise BFCLError(f"item {self.id}: each ground truth must be exactly one call, got {g!r}")

    @property
    def long_context(self) -> bool:
        return self.category == "multi_turn_long_context"

    def unavailable(self, turn: int) -> frozenset[str]:
        """Functions withheld at ``turn`` (``missed_function`` reveals them at a later turn)."""
        return frozenset(n for t, names in self.missed_function.items() if t > turn for n in names)


AnyItem = Union[BFCLItem, ExecItem, MultiTurnItem]


def _multi_turn_from_rows(qid: str, cat: str, q: Mapping[str, Any], ans: Mapping[str, Any],
                          class_docs: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None) -> MultiTurnItem:
    """A :class:`MultiTurnItem` from a question and an answer row.

    Official question rows carry no ``"function"`` field (BFCL adds the docs of every involved
    class from ``multi_turn_func_doc``); ``class_docs`` (class name -> docs, see
    :func:`load_multi_turn_func_docs`) fills them in. ``missed_function`` may name functions or
    hold their docs (BFCL's processed form).
    """
    if "ground_truth" not in ans:
        raise BFCLError(f"no ground truth for {qid}")
    involved = tuple(q["involved_classes"])
    if "function" in q:
        fns = q["function"]
        fns = list(fns if isinstance(fns, list) else [fns])
    elif class_docs is not None:
        absent = [c for c in involved if c not in class_docs]
        if absent:
            raise BFCLError(f"item {qid}: no function docs for {absent} (BFCL's multi_turn_func_doc files: "
                            f"{[MULTI_TURN_FUNC_DOC_FILES.get(c, '?') for c in absent]})")
        fns = [dict(d) for c in involved for d in class_docs[c]]
    else:
        fns = []
    missed: dict[int, tuple[str, ...]] = {}
    for k, v in (q.get("missed_function") or {}).items():
        names = []
        for f in v:
            if isinstance(f, Mapping):  # a withheld doc: keep it so the agent gets it at its turn
                names.append(str(f["name"]))
                if all(d.get("name") != f["name"] for d in fns):
                    fns.append(dict(f))
            else:
                names.append(str(f))
        missed[int(k)] = tuple(names)
    turns = tuple(tuple(t) for t in q["question"])
    return MultiTurnItem(qid, cat, turns, dict(q.get("initial_config", {})), involved,
                         tuple(tuple(t) for t in ans["ground_truth"]), missed, tuple(fns))


def load_multi_turn_func_docs(directory: str | Path) -> dict[str, list[dict]]:
    """BFCL's per-class function docs from its ``multi_turn_func_doc`` directory (``bfcl_eval/data/``).

    Each file (named in :data:`MULTI_TURN_FUNC_DOC_FILES`) holds one JSON function doc per line;
    returns class name -> docs for the files present.
    """
    d = Path(directory)
    if not d.is_dir():
        raise BFCLError(f"BFCL function-doc directory not found: {d} (bfcl_eval/data/multi_turn_func_doc in the BFCL "
                        "repository or the bfcl-eval package; not bundled here)")
    out = {cls: _jsonl(d / f) for cls, f in MULTI_TURN_FUNC_DOC_FILES.items() if (d / f).exists()}
    if not out:
        raise BFCLError(f"no BFCL function-doc files in {d}; expected some of {sorted(MULTI_TURN_FUNC_DOC_FILES.values())}")
    for cls, docs in out.items():
        bad = [i for i, doc in enumerate(docs) if not isinstance(doc, dict) or "name" not in doc]
        if bad:
            raise BFCLError(f"{d / MULTI_TURN_FUNC_DOC_FILES[cls]}: line(s) {bad[:5]} are not function docs with a name")
    return out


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
            out.append(_result_text(getattr(owners[0], method)(*c.positional, **dict(c.args))))
        except Exception as e:  # noqa: BLE001
            out.append(f"Error during execution: {e}")
    return out


def _public_state(instances: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {n: {k: copy.deepcopy(v) for k, v in vars(i).items() if not k.startswith("_")} for n, i in instances.items()}


def _decode_step(step: Any) -> list[Call]:
    """Calls in one model step. A step that does not decode (a message, prose, anything else) has no calls:
    BFCL's multi-turn runner skips it; one element that does not decode skips the whole step."""
    try:
        if isinstance(step, str):
            return parse_calls(step)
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
                    return []
            return calls
    except (ValueError, TypeError, RecursionError):  # BFCLError is a ValueError
        pass
    return []


def _decode_multi_turn(output: Any) -> list[list[list[Call]]]:
    if isinstance(output, str):
        output = json.loads(output)
    if not isinstance(output, list) or not all(isinstance(t, list) for t in output):
        raise BFCLError("a multi-turn result is a list of turns, each a list of steps")
    return [[_decode_step(s) for s in turn] for turn in output]


def format_call(call: Call) -> str:
    """Python call syntax that :func:`parse_calls` reads back exactly (``allow_positional`` for positional ones)."""
    return f"{call.name}(" + ", ".join([repr(v) for v in call.positional] + [f"{k}={v!r}" for k, v in call.args.items()]) + ")"


def score_multi_turn_item(item: MultiTurnItem, output: Any, *, backends: Optional[Mapping[str, type]] = None,
                          max_steps: int = MAX_STEPS_PER_TURN) -> BFCLResult:
    """BFCL's ``multi_turn_checker``: state and cumulative response checks after every turn with ground truth.

    A result whose turn count differs from the ground truth's was force-terminated and fails, as
    does a turn with more than ``max_steps`` steps that make calls (steps without calls, such as
    messages, are dropped as BFCL's decoder drops them).
    """
    def fail(reason: str, **kw: Any) -> BFCLResult:
        return BFCLResult(item.id, item.category, False, reason, **kw)

    if output is None:
        return fail("no output", missing_output=True)
    try:
        decoded = _decode_multi_turn(output)
    except (ValueError, TypeError, RecursionError) as e:  # BFCLError is a ValueError
        return fail(f"unparseable: {e}")
    if len(decoded) != len(item.ground_truth):
        return fail(f"force-terminated: {len(decoded)} turns in the result, expected {len(item.ground_truth)}")
    model, truth = _instantiate(item, backends), _instantiate(item, backends)
    all_model_results: list[str] = []  # BFCL's all_turn_model_execution_results
    for t, gt_strings in enumerate(item.ground_truth):
        steps = [s for s in decoded[t] if s]
        if len(steps) > max_steps:
            return fail(f"turn {t}: force-terminated after {len(steps)} steps with calls (limit {max_steps})")
        calls = [c for s in steps for c in s]
        if gt_strings and not calls:
            return fail(f"turn {t}: no function call where the ground truth has {len(gt_strings)}")
        withheld = item.unavailable(t)
        early = sorted({c.name for c in calls if c.name.rpartition(".")[2] in withheld})
        if early:
            return fail(f"turn {t}: called {early} before the function was available")
        all_model_results.extend(_exec_turn_calls(calls, model))
        gt_calls = [parse_calls(g, allow_positional=True)[0] for g in gt_strings]
        truth_results = _exec_turn_calls(gt_calls, truth)
        broken = [r for r in truth_results if r.startswith("Error during execution")]
        if broken:
            raise BFCLError(f"item {item.id}: ground truth of turn {t} does not execute: {broken[0]}")
        if not gt_strings:
            continue  # BFCL: a turn with empty ground truth is executed (state carries over) but not checked
        ms, ts = _public_state(model), _public_state(truth)
        for cls_name in ts:
            diff = sorted(k for k in set(ts[cls_name]) | set(ms[cls_name]) if ms[cls_name].get(k) != ts[cls_name].get(k))
            if diff:
                return fail(f"turn {t}: state of {cls_name} differs from the ground truth in {diff}")
        remaining = list(all_model_results)
        for r in truth_results:
            if r not in remaining:
                return fail(f"turn {t}: missing the execution result of a ground-truth call among the model's "
                            f"results so far ({r[:60]!r})")
            remaining.remove(r)
    return BFCLResult(item.id, item.category, True)


MultiTurnAgent = Callable[[list[dict[str, Any]], list[Mapping[str, Any]]], Any]


def run_multi_turn(item: MultiTurnItem, agent: MultiTurnAgent, *, backends: Optional[Mapping[str, type]] = None,
                   max_steps: int = MAX_STEPS_PER_TURN) -> list[list[Any]]:
    """Drive ``agent(messages, functions)`` through an item against live backends; returns a BFCL-format result.

    Each step the agent returns calls (a call string, call list, or call objects) or a message,
    which ends its turn (so does output that does not decode). Calls run on the backends and their
    results come back as ``tool`` messages; a withheld function returns an error instead of
    running. Function docs listed in ``missed_function`` are given to the agent only from their
    turn on, and a reveal turn without a user message gets BFCL's
    :data:`ADDITIONAL_FUNCTION_PROMPT`. As in BFCL's inference loop, the step that makes calls for
    the ``max_steps + 1``-th time force-terminates the item: the turn is recorded with those steps
    and no later turn runs, so :func:`score_multi_turn_item` fails the result.
    """
    if not item.functions:
        raise BFCLError(f"item {item.id}: no function docs to give the agent; official BFCL multi-turn rows carry "
                        "none: load the item with load_bfcl(..., func_doc_dir=<bfcl_eval/data/multi_turn_func_doc>)")
    instances = _instantiate(item, backends)
    messages: list[dict[str, Any]] = []
    result: list[list[Any]] = []
    for t, user in enumerate(item.turns):
        if t in item.missed_function and not user:
            user = ({"role": "user", "content": ADDITIONAL_FUNCTION_PROMPT},)
        messages.extend(dict(m) for m in user)
        withheld = item.unavailable(t)
        docs = [f for f in item.functions if f.get("name") not in withheld]
        steps: list[Any] = []
        call_steps = 0
        while True:
            out = agent(list(messages), docs)
            try:
                calls = _decode_step(out) if out is not None else []
            except (BFCLError, ValueError, TypeError):
                calls = []  # BFCL: a response that does not decode ends the turn
            if not calls:
                text = "" if out is None else out if isinstance(out, str) else json.dumps(out, default=str)
                steps.append(text)
                messages.append({"role": "assistant", "content": text})
                break
            strings = [format_call(c) for c in calls]
            steps.append(strings)
            messages.append({"role": "assistant", "tool_calls": strings})
            for c, r in zip(calls, _exec_turn_calls(calls, instances, withheld)):
                messages.append({"role": "tool", "name": c.name, "content": r})
            call_steps += 1
            if call_steps > max_steps:
                break
        result.append(steps)
        if call_steps > max_steps:
            break  # force-terminated: BFCL stops the item here
    return result


# ================================================================ v4 weighting
def full_category(item_id: str) -> str:
    """Category with its ``live_`` prefix kept (``live_simple``), for BFCL v4 bucketing."""
    cat = category_of(item_id)
    return f"live_{cat}" if item_id.startswith("live_") else cat


def bucket_of(item_id: str) -> str:
    """The BFCL v4 bucket of an item: non_live, live, irrelevance, multi_turn, agentic, or the unweighted
    non_live_exec and relevance (``live_relevance``, which BFCL reports but does not weight)."""
    raw = re.sub(r"[_-][\d-]+$", "", item_id)
    if raw.startswith(("web_search", "memory")):
        return "agentic"
    cat = category_of(item_id)
    if cat in MULTI_TURN_CATEGORIES:
        return "multi_turn"
    if cat in EXEC_CATEGORIES:
        return "non_live_exec"
    if cat == RELEVANCE:
        return "relevance"
    if cat == "irrelevance":
        return "irrelevance"
    return "live" if item_id.startswith("live_") else "non_live"


def summarize_v4(results: Sequence[BFCLResult], *, exec_in_non_live: bool = False) -> dict[str, Any]:
    """BFCL v4-style buckets and the weighted overall over the buckets evaluated.

    As in BFCL's ``eval_runner_helper``: non-live and multi-turn are unweighted means of their
    categories (non-live ``simple`` is Python only here; BFCL averages simple over Python, Java and
    JavaScript), live is item-weighted, and irrelevance is the unweighted mean of ``irrelevance``
    and ``live_irrelevance``. ``live_relevance`` is reported as the ``relevance`` bucket and, as in
    BFCL's overall, carries no weight; so do the executable categories (``non_live_exec``), which
    ``exec_in_non_live`` averages into non-live as BFCL v3 did (AST summary and Exec summary).
    ``v4_overall_evaluated`` renormalises over the weighted buckets present;
    ``v4_overall_unevaluated_as_zero`` scores missing buckets 0 but, unlike BFCL (which also scores
    every missing category inside a bucket 0, weighting a missing live category by its dataset
    size), averages only the categories present within a bucket, so on a partial run it is an
    upper bound on what BFCL would show. Quote official numbers from the BFCL evaluator.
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
