"""τ²-bench adapter (τ-bench 2.0, github.com/sierra-research/tau2-bench, MIT): dual control, offline tasks, pass^k.

τ²-bench simulates a customer-service conversation between an *agent* (the
model under test, with tools over the domain's database) and an LLM-simulated
*user*. In its telecom domain the user also has tools that change their own
device state (dual control), so the agent must guide the user rather than act
alone. That is the situation of an editor changing the timeline in their own
client while M63 works on the project (``docs/RESEARCH_2026-12.md`` §7.4).

This module provides:

* **pass^k scoring** — for a task run ``n`` times with ``c`` successes,
  ``pass^k = C(c, k) / C(n, k)`` (the probability that ``k`` i.i.d. trials all
  succeed; τ-bench's estimator), averaged over tasks per domain and then over
  domains. A trial succeeds when its reward is 1 (within 1e-6, as in tau2).
* **a results loader** for tau2's ``Results`` JSON (``{"info": {"environment_info":
  {"domain_name"}, "agent_info": {"implementation", "llm"}, "user_info":
  {"implementation", "llm"}}, "simulations": [{"task_id", "trial",
  "termination_reason", "reward_info": {"reward"}}]}``) and for a flat JSONL of
  ``{"task_id", "trial", "reward", "domain", "meta"?}`` rows. Each trial keeps who
  ran it (:class:`Tau2Meta`: agent and user-simulator implementation and LLM), so
  reports and the parity gate can say when two arms used different user simulators.
* **a dual-control simulation interface**: a :class:`Tau2Domain` declares agent
  tools (write only the agent database; may read the user's state, as a server
  sees a client), user tools (write only the user's state) and read-only
  assertion functions; :func:`run_episode` alternates an agent and a user
  callable (``(messages, tool_specs) -> Message``), runs each side's tool calls
  in its own half of the environment, and stops on ``###STOP###`` /
  ``###TRANSFER###`` / ``###OUT-OF-SCOPE###``, the step limit, or too many tool
  errors.
* **offline evaluation** of an episode against a task's
  ``evaluation_criteria`` with tau2's reward bases: ``DB`` (the final agent and
  user state equal the state produced by replaying the gold actions on the
  initial state), ``ACTION`` (every gold action matches some tool call as tau2's
  ``Action.compare_with_tool_call`` decides: same name, and the call's arguments,
  restricted to ``compare_args`` or else to the call's own argument names, equal the
  gold action's; M63 also requires the same requestor), ``COMMUNICATE`` (every info string
  appears in an agent message), ``ENV_ASSERTION`` and ``NL_ASSERTION`` (needs a
  judge callable). The reward is the product of the bases listed in
  ``reward_basis``; an episode that did not end with a stop token scores 0.
* **tasks** in tau2's ``tasks.json`` layout (``id``, ``user_scenario.instructions``,
  ``initial_state.initialization_data.{agent_data,user_data}``,
  ``initial_state.initialization_actions``, ``evaluation_criteria``), plus an
  optional M63 extension ``user_script`` read by :class:`ScriptedUser`, a
  deterministic stand-in for the LLM user simulator.
* an in-repo dual-control editing domain, :func:`timeline_support_domain`, and
  synthetic tasks for it (:func:`synthetic_tasks`), so every path runs offline.

The official domains (airline, retail, telecom, banking) and their tools live in
the tau2 repository and are not bundled; run them with tau2 itself and score its
results files here, or port a domain to :class:`Tau2Domain`. Every report should
also record the harness, the user-simulator model and the context policy
(``docs/RESEARCH_2026-12.md`` §7.4).
"""

from __future__ import annotations

import copy
import json
import random
from dataclasses import asdict, dataclass, field
from math import comb
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from ..agent.timeline import Clip, Timeline, TimelineError, apply_operations
from ..common import content_hash

__all__ = [
    "STOP", "TRANSFER", "OUT_OF_SCOPE", "REWARD_BASES", "TERMINATIONS", "Tau2Error", "Tau2Meta", "Tau2Trial", "pass_hat_k",
    "pass_k", "summarize", "load_tau2_results", "write_tau2_results", "ToolCall", "Message", "Tau2State", "Tau2Domain",
    "Tau2Env", "Tau2Action", "EnvAssertion", "Tau2Task", "load_tau2_tasks", "task_to_dict", "Episode", "RewardInfo",
    "run_episode", "evaluate_episode", "run_trials", "ScriptedUser", "ScriptedAgent", "FlakyAgent",
    "timeline_support_domain", "synthetic_tasks", "SYNTHETIC_PLANS", "self_test",
]

STOP, TRANSFER, OUT_OF_SCOPE = "###STOP###", "###TRANSFER###", "###OUT-OF-SCOPE###"
REWARD_BASES = ("DB", "ACTION", "COMMUNICATE", "ENV_ASSERTION", "NL_ASSERTION")
TERMINATIONS = ("user_stop", "agent_stop", "max_steps", "too_many_errors")
SUCCESS_TOL = 1e-6
GREETING = "Hi! How can I help you today?"
REQUESTORS = ("assistant", "user")


class Tau2Error(ValueError):
    pass


# ================================================================ pass^k
@dataclass(frozen=True)
class Tau2Meta:
    """Who ran a trial: tau2's ``info.agent_info`` and ``info.user_info`` (implementation and LLM), §7.4."""

    agent: str = ""
    agent_llm: str = ""
    user: str = ""
    user_llm: str = ""

    @classmethod
    def from_info(cls, info: Optional[Mapping[str, Any]]) -> "Tau2Meta":
        info = info or {}
        a, u = info.get("agent_info") or {}, info.get("user_info") or {}
        return cls(*(str(x.get(k) or "") for x in (a, u) for k in ("implementation", "llm")))

    def to_info(self) -> dict[str, Any]:
        return {"agent_info": {"implementation": self.agent, "llm": self.agent_llm},
                "user_info": {"implementation": self.user, "llm": self.user_llm}}

    @classmethod
    def from_dict(cls, d: Optional[Mapping[str, Any]]) -> "Tau2Meta":
        d = d or {}
        return cls(*(str(d.get(k) or "") for k in ("agent", "agent_llm", "user", "user_llm")))

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class Tau2Trial:
    task_id: str
    trial: int
    reward: float
    domain: str = "default"
    termination_reason: str = ""
    meta: Tau2Meta = Tau2Meta()

    @property
    def success(self) -> bool:
        return abs(self.reward - 1.0) <= SUCCESS_TOL


def pass_hat_k(n: int, c: int, k: int) -> float:
    """``C(c, k) / C(n, k)``: chance that ``k`` of the ``n`` trials, drawn without replacement, all succeed."""
    if not 1 <= k <= n or not 0 <= c <= n:
        raise Tau2Error(f"pass^k needs 1 <= k <= n and 0 <= c <= n (n={n}, c={c}, k={k})")
    return comb(c, k) / comb(n, k)


def task_outcomes(trials: Iterable[Tau2Trial]) -> dict[tuple[str, str], tuple[int, int]]:
    """``(domain, task_id) -> (trials, successes)``; duplicate trial indices are an error."""
    seen: set[tuple[str, str, int]] = set()
    out: dict[tuple[str, str], list[int]] = {}
    for t in trials:
        key = (t.domain, t.task_id, t.trial)
        if key in seen:
            raise Tau2Error(f"duplicate trial {t.trial} of task {t.task_id} in domain {t.domain}")
        seen.add(key)
        nc = out.setdefault((t.domain, t.task_id), [0, 0])
        nc[0] += 1
        nc[1] += int(t.success)
    return {k: (v[0], v[1]) for k, v in out.items()}


def per_task_pass_k(trials: Iterable[Tau2Trial], k: int) -> dict[tuple[str, str], float]:
    out = {}
    for key, (n, c) in task_outcomes(trials).items():
        if n < k:
            raise Tau2Error(f"task {key[1]} ({key[0]}) has {n} trial(s); pass^{k} needs at least {k}")
        out[key] = pass_hat_k(n, c, k)
    return out


def pass_k(trials: Sequence[Tau2Trial], k: int) -> dict[str, Any]:
    """pass^k per domain (mean over tasks) and overall (mean over domains, and mean over all tasks)."""
    per = per_task_pass_k(trials, k)
    if not per:
        raise Tau2Error("no trials")
    domains: dict[str, list[float]] = {}
    for (d, _), v in per.items():
        domains.setdefault(d, []).append(v)
    dmeans = {d: sum(v) / len(v) for d, v in domains.items()}
    return {"k": k, "domains": dmeans, "overall": sum(dmeans.values()) / len(dmeans),
            "overall_tasks": sum(per.values()) / len(per), "tasks": len(per)}


def summarize(trials: Sequence[Tau2Trial], ks: Sequence[int] = (1, 2, 4)) -> dict[str, Any]:
    """pass^k for every ``k`` that every task has enough trials for; termination counts; average reward."""
    if not trials:
        raise Tau2Error("no trials")
    outcomes = task_outcomes(trials)
    min_n = min(n for n, _ in outcomes.values())
    out: dict[str, Any] = {"tasks": len(outcomes), "trials": len(trials), "min_trials_per_task": min_n,
                           "average_reward": sum(t.reward for t in trials) / len(trials), "pass^k": {}, "skipped_k": []}
    for k in ks:
        if k <= min_n:
            out["pass^k"][k] = pass_k(trials, k)
        else:
            out["skipped_k"].append(k)
    term: dict[str, int] = {}
    for t in trials:
        term[t.termination_reason or "unknown"] = term.get(t.termination_reason or "unknown", 0) + 1
    out["termination"] = term
    out["meta"] = {k: sorted({getattr(t.meta, k) for t in trials}) for k in Tau2Meta.__dataclass_fields__}
    return out


def load_tau2_results(path: str | Path, *, domain: Optional[str] = None) -> list[Tau2Trial]:
    """Trials from a tau2 ``Results`` JSON file, or from JSONL rows ``{"task_id", "trial", "reward", "domain"}``."""
    p = Path(path)
    if not p.exists():
        raise Tau2Error(f"τ²-bench results file not found: {p} (run tau2-bench, MIT, github.com/sierra-research/"
                        "tau2-bench, or this module's simulation, and pass its results file)")
    text = p.read_text(encoding="utf-8")
    if p.suffix == ".jsonl":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        return [Tau2Trial(str(r["task_id"]), int(r.get("trial", 0)), float(r["reward"]), str(domain or r.get("domain", "default")),
                          str(r.get("termination_reason", "")), Tau2Meta.from_dict(r.get("meta"))) for r in rows]
    data = json.loads(text)
    if "simulations" not in data:
        raise Tau2Error(f"{p} is not a tau2 results file (no 'simulations')")
    info = data.get("info") or {}
    dom = domain or (info.get("environment_info") or {}).get("domain_name") or "default"
    meta = Tau2Meta.from_info(info)
    trials = []
    for sim in data["simulations"]:
        reward = (sim.get("reward_info") or {}).get("reward")
        if reward is None:
            raise Tau2Error(f"simulation {sim.get('id', sim.get('task_id'))} has no reward_info.reward; evaluate it first")
        trials.append(Tau2Trial(str(sim["task_id"]), int(sim.get("trial", 0)), float(reward),
                                str(domain or sim.get("domain", dom)), str(sim.get("termination_reason", "")),
                                Tau2Meta.from_dict(sim["meta"]) if "meta" in sim else meta))  # "meta": M63 extension
    return trials


def write_tau2_results(trials: Sequence[Tau2Trial], path: str | Path, *, episodes: Sequence["Episode"] = (),
                       tasks: Sequence["Tau2Task"] = (), info: Optional[Mapping[str, Any]] = None) -> None:
    """Write trials in tau2's ``Results`` layout (``load_tau2_results`` reads it back).

    A metadata record shared by every trial goes into ``info.agent_info``/``info.user_info``;
    mixed records go on each simulation as ``"meta"`` (an M63 extension).
    """
    msgs = {(e.task_id, e.trial): [m.to_dict() for m in e.messages] for e in episodes}
    domains = sorted({t.domain for t in trials})
    metas = {t.meta for t in trials}
    shared = metas.pop() if len(metas) == 1 else None
    data = {
        "info": {"environment_info": {"domain_name": domains[0] if len(domains) == 1 else "mixed"},
                 **(shared.to_info() if shared is not None and shared != Tau2Meta() else {}), **dict(info or {})},
        "tasks": [task_to_dict(t) for t in tasks],
        "simulations": [{"id": f"{t.task_id}/{t.trial}", "task_id": t.task_id, "trial": t.trial, "domain": t.domain,
                         "termination_reason": t.termination_reason, "reward_info": {"reward": t.reward},
                         "messages": msgs.get((t.task_id, t.trial), []),
                         **({} if shared is not None else {"meta": t.meta.to_dict()})} for t in trials],
    }
    Path(path).write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")


# ======================================================== dual-control simulation
@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    requestor: str = "assistant"

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "arguments": dict(self.arguments), "requestor": self.requestor}


@dataclass(frozen=True)
class Message:
    role: str  # "assistant" | "user" | "tool"
    content: Optional[str] = None
    tool_calls: tuple[ToolCall, ...] = ()
    requestor: str = ""  # tool messages: who made the call
    error: bool = False

    def __post_init__(self) -> None:
        if self.role not in ("assistant", "user", "tool"):
            raise Tau2Error(f"unknown message role {self.role!r}")
        object.__setattr__(self, "tool_calls", tuple(self.tool_calls))

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            d["tool_calls"] = [c.to_dict() for c in self.tool_calls]
        if self.role == "tool":
            d.update(requestor=self.requestor, error=self.error)
        return d


@dataclass
class Tau2State:
    agent: dict[str, Any]
    user: dict[str, Any]

    def hash(self) -> str:
        return content_hash({"agent": self.agent, "user": self.user})


ToolFn = Callable[..., Any]


@dataclass
class Tau2Domain:
    """A dual-control domain: agent tools, user tools and read-only assertion functions over a :class:`Tau2State`."""

    name: str
    agent_tools: Mapping[str, ToolFn]
    user_tools: Mapping[str, ToolFn]
    assertions: Mapping[str, ToolFn] = field(default_factory=dict)
    policy: str = ""

    def tool_specs(self, requestor: str) -> list[dict[str, Any]]:
        tools = self.agent_tools if requestor == "assistant" else self.user_tools
        return [{"name": n, "description": (f.__doc__ or "").strip()} for n, f in sorted(tools.items())]


def _result_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, sort_keys=True)
    except (TypeError, ValueError):
        return str(value)


class Tau2Env:
    """Both halves of the world for one episode; each side's tools may write only its own half."""

    def __init__(self, domain: Tau2Domain, task: "Tau2Task") -> None:
        self.domain = domain
        self.state = Tau2State(copy.deepcopy(dict(task.agent_data)), copy.deepcopy(dict(task.user_data)))
        for a in task.initial_actions:
            _, err = self.call(a.requestor, a.name, a.arguments)
            if err:
                raise Tau2Error(f"task {task.id}: initialization action {a.name} failed")

    def call(self, requestor: str, name: str, arguments: Mapping[str, Any]) -> tuple[str, bool]:
        if requestor not in REQUESTORS:
            raise Tau2Error(f"unknown requestor {requestor!r}")
        tools = self.domain.agent_tools if requestor == "assistant" else self.domain.user_tools
        fn = tools.get(name)
        if fn is None:
            return f"Error: unknown tool {name!r} for the {requestor}", True
        other = "user" if requestor == "assistant" else "agent"
        before = copy.deepcopy(getattr(self.state, other))
        try:
            result = fn(self.state, **dict(arguments))
        except Exception as e:  # noqa: BLE001 - a failing tool call is a message, never a crash
            return f"Error: {e}", True
        if getattr(self.state, other) != before:
            raise Tau2Error(f"domain {self.domain.name}: {requestor} tool {name!r} changed the {other} state (dual control)")
        return _result_text(result), False

    def check(self, env_type: str, func_name: str, arguments: Mapping[str, Any]) -> Any:
        fn = self.domain.assertions.get(func_name)
        if fn is None:
            raise Tau2Error(f"domain {self.domain.name} has no assertion {func_name!r}")
        snapshot = copy.deepcopy((self.state.agent, self.state.user))
        value = fn(self.state, **dict(arguments))
        if (self.state.agent, self.state.user) != snapshot:
            raise Tau2Error(f"assertion {func_name!r} changed the environment")
        return value


# ================================================================== tasks
@dataclass(frozen=True)
class Tau2Action:
    action_id: str
    requestor: str
    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    compare_args: Optional[tuple[str, ...]] = None  # None: compare every argument

    def matches(self, call: ToolCall) -> bool:
        """tau2's ``Action.compare_with_tool_call``: the name matches and the call's arguments, restricted to
        ``compare_args`` (or, when that is None, to the call's own argument names), equal the gold action's
        arguments restricted the same way. So an extra argument in the call fails and an omitted gold argument
        (left to its default) passes. M63 also requires the requestor to match (a dual-control strictness)."""
        if call.name != self.name or call.requestor != self.requestor:
            return False
        keys = set(call.arguments) if self.compare_args is None else set(self.compare_args)
        return ({k: v for k, v in call.arguments.items() if k in keys}
                == {k: v for k, v in self.arguments.items() if k in keys})


@dataclass(frozen=True)
class EnvAssertion:
    env_type: str
    func_name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    assert_value: Any = True


@dataclass(frozen=True)
class Tau2Task:
    id: str
    domain: str
    user_instructions: Mapping[str, Any] = field(default_factory=dict)
    agent_data: Mapping[str, Any] = field(default_factory=dict)
    user_data: Mapping[str, Any] = field(default_factory=dict)
    initial_actions: tuple[ToolCall, ...] = ()
    actions: tuple[Tau2Action, ...] = ()
    env_assertions: tuple[EnvAssertion, ...] = ()
    communicate_info: tuple[str, ...] = ()
    nl_assertions: tuple[str, ...] = ()
    reward_basis: tuple[str, ...] = ("DB", "COMMUNICATE")
    user_script: Optional[Mapping[str, Any]] = None
    description: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        bad = [b for b in self.reward_basis if b not in REWARD_BASES]
        if bad or not self.reward_basis:
            raise Tau2Error(f"task {self.id}: reward_basis must be a non-empty subset of {REWARD_BASES}, got {list(self.reward_basis)}")
        for a in self.actions:
            if a.requestor not in REQUESTORS:
                raise Tau2Error(f"task {self.id}: action {a.action_id} has requestor {a.requestor!r}")


def _env_type(v: str) -> str:
    return "assistant" if v in ("assistant", "agent") else v


def _task_from_dict(d: Mapping[str, Any], default_domain: str) -> Tau2Task:
    init = d.get("initial_state") or {}
    data = init.get("initialization_data") or {}
    crit = d.get("evaluation_criteria") or {}
    scen = d.get("user_scenario") or {}
    instr = scen.get("instructions") or {}
    if isinstance(instr, str):
        instr = {"task_instructions": instr}
    return Tau2Task(
        id=str(d["id"]),
        domain=str(d.get("domain") or instr.get("domain") or default_domain),
        user_instructions=dict(instr),
        agent_data=dict(data.get("agent_data") or {}),
        user_data=dict(data.get("user_data") or {}),
        initial_actions=tuple(ToolCall(a["func_name"], dict(a.get("arguments") or {}), _env_type(a.get("env_type", "user")))
                              for a in init.get("initialization_actions") or ()),
        actions=tuple(Tau2Action(str(a.get("action_id", i)), _env_type(a.get("requestor", "assistant")), a["name"],
                                 dict(a.get("arguments") or {}),
                                 None if a.get("compare_args") is None else tuple(a["compare_args"]))
                      for i, a in enumerate(crit.get("actions") or ())),
        env_assertions=tuple(EnvAssertion(_env_type(a.get("env_type", "user")), a["func_name"], dict(a.get("arguments") or {}),
                                          a.get("assert_value", True)) for a in crit.get("env_assertions") or ()),
        communicate_info=tuple(crit.get("communicate_info") or ()),
        nl_assertions=tuple(crit.get("nl_assertions") or ()),
        reward_basis=tuple(crit.get("reward_basis") or ("DB", "COMMUNICATE")),
        user_script=d.get("user_script"),
        description=dict(d.get("description") or {}),
    )


def task_to_dict(t: Tau2Task) -> dict[str, Any]:
    """tau2's task layout (plus ``user_script`` when present)."""
    d: dict[str, Any] = {
        "id": t.id, "domain": t.domain, "description": dict(t.description),
        "user_scenario": {"instructions": dict(t.user_instructions)},
        "initial_state": {"initialization_data": {"agent_data": copy.deepcopy(dict(t.agent_data)),
                                                  "user_data": copy.deepcopy(dict(t.user_data))},
                          "initialization_actions": [{"env_type": a.requestor, "func_name": a.name,
                                                      "arguments": dict(a.arguments)} for a in t.initial_actions]},
        "evaluation_criteria": {
            "actions": [{"action_id": a.action_id, "requestor": a.requestor, "name": a.name, "arguments": dict(a.arguments),
                         "compare_args": None if a.compare_args is None else list(a.compare_args)} for a in t.actions],
            "env_assertions": [{"env_type": a.env_type, "func_name": a.func_name, "arguments": dict(a.arguments),
                                "assert_value": a.assert_value} for a in t.env_assertions],
            "communicate_info": list(t.communicate_info), "nl_assertions": list(t.nl_assertions),
            "reward_basis": list(t.reward_basis)},
    }
    if t.user_script is not None:
        d["user_script"] = copy.deepcopy(dict(t.user_script))
    return d


def load_tau2_tasks(path: str | Path, *, domain: Optional[str] = None) -> list[Tau2Task]:
    """Tasks from a tau2 ``tasks.json`` (a list, or ``{"tasks": [...]}``)."""
    p = Path(path)
    if not p.exists():
        raise Tau2Error(f"τ²-bench task file not found: {p} (tau2's frozen tasks live in its repository, "
                        "data/tau2/domains/<domain>/tasks.json; they are not bundled here)")
    data = json.loads(p.read_text(encoding="utf-8"))
    rows = data["tasks"] if isinstance(data, dict) else data
    return [_task_from_dict(r, domain or p.parent.name) for r in rows]


# ================================================================= episodes
Actor = Callable[[Sequence[Message], Sequence[Mapping[str, Any]]], Message]


@dataclass
class Episode:
    task_id: str
    trial: int
    messages: list[Message]
    termination_reason: str
    env: Tau2Env

    def tool_calls(self) -> list[ToolCall]:
        return [c for m in self.messages for c in m.tool_calls]


def run_episode(task: Tau2Task, domain: Tau2Domain, agent: Actor, user: Actor, *, max_steps: int = 40,
                max_errors: int = 10, trial: int = 0) -> Episode:
    """Alternate user and agent turns; a turn with tool calls runs them and hands control back to the same side."""
    env = Tau2Env(domain, task)
    messages: list[Message] = [Message("assistant", GREETING)]
    side, errors, reason = "user", 0, "max_steps"
    for _ in range(max_steps):
        actor = user if side == "user" else agent
        msg = actor(tuple(messages), domain.tool_specs(side))
        if not isinstance(msg, Message) or msg.role != side:
            raise Tau2Error(f"the {side} callable must return a Message with role {side!r}")
        calls = tuple(ToolCall(c.name, dict(c.arguments), side) for c in msg.tool_calls)  # the side is who called
        messages.append(Message(side, msg.content, calls))
        if calls:
            for c in calls:
                text, err = env.call(side, c.name, c.arguments)
                errors += err
                messages.append(Message("tool", text, requestor=side, error=err))
            if errors > max_errors:
                reason = "too_many_errors"
                break
            continue
        text = msg.content or ""
        if side == "user" and any(tok in text for tok in (STOP, TRANSFER, OUT_OF_SCOPE)):
            reason = "user_stop"
            break
        if side == "assistant" and (STOP in text or TRANSFER in text):
            reason = "agent_stop"
            break
        side = "assistant" if side == "user" else "user"
    return Episode(task.id, trial, messages, reason, env)


@dataclass
class RewardInfo:
    reward: float
    breakdown: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


NLJudge = Callable[[Tau2Task, Sequence[Message], str], bool]


def gold_state(task: Tau2Task, domain: Tau2Domain) -> Tau2State:
    """The state after replaying the gold actions on the initial state (the DB check's reference)."""
    env = Tau2Env(domain, task)
    for a in task.actions:
        text, err = env.call(a.requestor, a.name, a.arguments)
        if err:
            raise Tau2Error(f"task {task.id}: gold action {a.action_id} ({a.name}) fails: {text}")
    return env.state


def evaluate_episode(task: Tau2Task, domain: Tau2Domain, episode: Episode, *, nl_judge: Optional[NLJudge] = None) -> RewardInfo:
    if episode.termination_reason not in ("user_stop", "agent_stop"):
        return RewardInfo(0.0, notes=[f"episode ended with {episode.termination_reason}"])
    info = RewardInfo(1.0)
    calls = episode.tool_calls()
    for basis in task.reward_basis:
        if basis == "DB":
            ok = gold_state(task, domain).hash() == episode.env.state.hash()
        elif basis == "ACTION":
            missing = [a.action_id for a in task.actions if not any(a.matches(c) for c in calls)]
            ok = not missing
            if missing:
                info.notes.append(f"gold actions not taken: {missing}")
        elif basis == "COMMUNICATE":
            said = [(m.content or "").lower().replace(",", "") for m in episode.messages if m.role == "assistant"]
            missing = [s for s in task.communicate_info if not any(s.lower().replace(",", "") in x for x in said)]
            ok = not missing
            if missing:
                info.notes.append(f"information not communicated: {missing}")
        elif basis == "ENV_ASSERTION":
            failed = [a.func_name for a in task.env_assertions
                      if episode.env.check(a.env_type, a.func_name, a.arguments) != a.assert_value]
            ok = not failed
            if failed:
                info.notes.append(f"environment assertions failed: {failed}")
        else:  # NL_ASSERTION
            if task.nl_assertions and nl_judge is None:
                raise Tau2Error(f"task {task.id} has NL assertions: pass an nl_judge (tau2 uses an LLM judge)")
            ok = all(nl_judge(task, episode.messages, a) for a in task.nl_assertions) if task.nl_assertions else True
        info.breakdown[basis] = float(ok)
        info.reward *= float(ok)
    return info


def run_trials(tasks: Sequence[Tau2Task], domain: Tau2Domain, make_agent: Callable[[Tau2Task, int], Actor],
               make_user: Callable[[Tau2Task, int], Actor], *, trials: int = 1, max_steps: int = 40,
               nl_judge: Optional[NLJudge] = None) -> tuple[list[Tau2Trial], list[Episode]]:
    """Run every task ``trials`` times with fresh agent and user callables; score each episode."""
    out, episodes = [], []
    for task in tasks:
        for k in range(trials):
            ep = run_episode(task, domain, make_agent(task, k), make_user(task, k), max_steps=max_steps, trial=k)
            r = evaluate_episode(task, domain, ep, nl_judge=nl_judge)
            out.append(Tau2Trial(task.id, k, r.reward, domain.name, ep.termination_reason))
            episodes.append(ep)
    return out, episodes


# ============================================================ scripted actors
class ScriptedUser:
    """Deterministic user simulator driven by a task's ``user_script`` (an M63 extension tau2 ignores).

    ``user_script = {"opening": str, "rules": [{"when": [substrings of the agent's last message],
    "call": {"name", "arguments"} (optional user tool call), "say": str}], "stop_when": [substrings],
    "max_turns": int}``. Each rule fires at most once. A rule with a call first runs the tool, then
    says its line. The user stops (``###STOP###``) when the agent says a ``stop_when`` string or after
    ``max_turns`` messages.
    """

    def __init__(self, task: Tau2Task) -> None:
        if not task.user_script:
            raise Tau2Error(f"task {task.id} has no user_script; ScriptedUser needs one (or use an LLM user simulator)")
        self.script = task.user_script
        self.fired: set[int] = set()
        self.pending: Optional[str] = None
        self.turns = 0

    def __call__(self, messages: Sequence[Message], tools: Sequence[Mapping[str, Any]]) -> Message:
        self.turns += 1
        if self.pending is not None and messages and messages[-1].role == "tool":
            say, self.pending = self.pending, None
            return Message("user", say)
        if self.turns == 1:
            return Message("user", self.script.get("opening", "I need help with my project."))
        last = next((m.content or "" for m in reversed(messages) if m.role == "assistant" and m.content), "").lower()
        if any(s.lower() in last for s in self.script.get("stop_when", ())):
            return Message("user", f"Great, thanks! {STOP}")
        if self.turns > int(self.script.get("max_turns", 12)):
            return Message("user", f"I'll try again later. {STOP}")
        for i, rule in enumerate(self.script.get("rules", ())):
            if i not in self.fired and any(w.lower() in last for w in rule.get("when", ())):
                self.fired.add(i)
                if rule.get("call"):
                    self.pending = rule.get("say", "Done.")
                    c = rule["call"]
                    return Message("user", None, (ToolCall(c["name"], dict(c.get("arguments", {})), "user"),))
                return Message("user", rule.get("say", "OK."))
        return Message("user", self.script.get("fallback", "Can you help me with that?"))


class ScriptedAgent:
    """Follows a fixed plan of ``("say", text)`` and ``("call", name, arguments)`` steps, one step per turn."""

    def __init__(self, plan: Sequence[tuple], *, closing: str = "Is there anything else I can help with?") -> None:
        self.plan, self.closing, self.i = list(plan), closing, 0

    def __call__(self, messages: Sequence[Message], tools: Sequence[Mapping[str, Any]]) -> Message:
        if self.i >= len(self.plan):
            return Message("assistant", self.closing)
        step = self.plan[self.i]
        self.i += 1
        if step[0] == "call":
            return Message("assistant", None, (ToolCall(step[1], dict(step[2]), "assistant"),))
        return Message("assistant", step[1])


class FlakyAgent(ScriptedAgent):
    """A scripted agent that skips one of its tool calls with probability ``p`` (seeded per task and trial)."""

    def __init__(self, plan: Sequence[tuple], p: float, seed: int) -> None:
        rng = random.Random(seed)
        plan = list(plan)
        calls = [i for i, s in enumerate(plan) if s[0] == "call"]
        if calls and rng.random() < p:
            del plan[rng.choice(calls)]
        super().__init__(plan)


# ===================================================== in-repo editing domain
EXPORT_PRESETS = ("web_720p", "web_1080p", "master")


def _project(state: Tau2State, project_id: str) -> dict[str, Any]:
    projects = state.agent.get("projects", {})
    if project_id not in projects:
        raise KeyError(f"no project {project_id}")
    return projects[project_id]


def _get_project(state: Tau2State, project_id: str) -> dict[str, Any]:
    """Project summary: clips, programme duration, export preset and jobs."""
    p = _project(state, project_id)
    tl = Timeline.from_dict(p["timeline"])
    return {"project_id": project_id, "duration_ms": tl.duration_ms, "clips": [c.to_dict() for c in tl.clips],
            "export_preset": p.get("export_preset"), "exports": list(p.get("exports", []))}


def _trim_clip(state: Tau2State, project_id: str, clip_id: str, start_ms: int, end_ms: int) -> dict[str, Any]:
    """Trim a clip on the server copy of the timeline (fails while the user's editor holds the lock)."""
    if state.user.get("client", {}).get("timeline_locked"):
        raise ValueError("the timeline is locked in the user's editor; ask the user to unlock it")
    p = _project(state, project_id)
    try:
        new, _ = apply_operations(Timeline.from_dict(p["timeline"]),
                                  [{"op": "trim", "clip_id": clip_id, "start_ms": start_ms, "end_ms": end_ms}])
    except TimelineError as e:
        raise ValueError("; ".join(e.errors)) from None
    p["timeline"] = new.to_dict()
    return {"duration_ms": new.duration_ms, "version": new.version}


def _set_export_preset(state: Tau2State, project_id: str, preset: str) -> str:
    """Choose the export preset (web_720p, web_1080p or master)."""
    if preset not in EXPORT_PRESETS:
        raise ValueError(f"unknown preset {preset!r}")
    _project(state, project_id)["export_preset"] = preset
    return preset


def _start_export(state: Tau2State, project_id: str) -> dict[str, Any]:
    """Queue an export; needs a preset and full-resolution media on the user's client (proxy mode off)."""
    p = _project(state, project_id)
    if state.user.get("client", {}).get("proxy_mode"):
        raise ValueError("the user's client is in proxy mode; exports need full-resolution media")
    if not p.get("export_preset"):
        raise ValueError("no export preset set")
    job = f"job_{project_id}_{len(p.setdefault('exports', [])) + 1}"
    p["exports"].append({"job_id": job, "preset": p["export_preset"], "status": "queued"})
    return {"job_id": job, "status": "queued"}


def _get_client_status(state: Tau2State) -> dict[str, Any]:
    """Settings of the user's editing client (proxy mode, timeline lock)."""
    return dict(state.user.get("client", {}))


def _toggle_proxy_mode(state: Tau2State) -> bool:
    """Switch proxy-media playback on or off in the user's client."""
    c = state.user.setdefault("client", {})
    c["proxy_mode"] = not c.get("proxy_mode", False)
    return c["proxy_mode"]


def _unlock_timeline(state: Tau2State) -> bool:
    """Release the editing lock the user's client holds on the timeline."""
    state.user.setdefault("client", {})["timeline_locked"] = False
    return False


def _lock_timeline(state: Tau2State) -> bool:
    """Take the editing lock in the user's client (the user is editing concurrently)."""
    state.user.setdefault("client", {})["timeline_locked"] = True
    return True


def _assert_proxy_mode(state: Tau2State, enabled: bool) -> bool:
    return bool(state.user.get("client", {}).get("proxy_mode")) == enabled


def _assert_export_queued(state: Tau2State, project_id: str) -> bool:
    return any(e.get("status") == "queued" for e in state.agent["projects"][project_id].get("exports", []))


def timeline_support_domain() -> Tau2Domain:
    """Editing support with dual control: the agent edits and exports on the server, the user owns their client."""
    return Tau2Domain(
        "timeline_support",
        agent_tools={"get_project": _get_project, "trim_clip": _trim_clip, "set_export_preset": _set_export_preset,
                     "start_export": _start_export},
        user_tools={"get_client_status": _get_client_status, "toggle_proxy_mode": _toggle_proxy_mode,
                    "unlock_timeline": _unlock_timeline, "lock_timeline": _lock_timeline},
        assertions={"assert_proxy_mode": _assert_proxy_mode, "assert_export_queued": _assert_export_queued},
        policy="Never change the user's client yourself: ask the user. Confirm job IDs and new durations.",
    )


def _agent_db() -> dict[str, Any]:
    tl = Timeline("tl_p1", (Clip("c_1", "a0", 0, 8000), Clip("c_2", "a1", 10000, 40000)), (), {"a0": 20000, "a1": 60000})
    return {"projects": {"p1": {"timeline": tl.to_dict(), "export_preset": None, "exports": []}}}


def synthetic_tasks() -> list[Tau2Task]:
    """Three timeline_support tasks: one agent-only, two needing the user to act in their client."""
    rows = [
        {"id": "export_blocked_by_proxy", "domain": "timeline_support",
         "user_scenario": {"instructions": {"reason_for_call": "Export of project p1 fails.", "known_info": "project p1",
                                            "task_instructions": "Do what the agent asks in your client."}},
         "initial_state": {"initialization_data": {"agent_data": _agent_db(),
                                                   "user_data": {"client": {"proxy_mode": True, "timeline_locked": False}}}},
         "evaluation_criteria": {
             "actions": [{"action_id": "a1", "requestor": "user", "name": "toggle_proxy_mode", "arguments": {}},
                         {"action_id": "a2", "requestor": "assistant", "name": "set_export_preset",
                          "arguments": {"project_id": "p1", "preset": "web_1080p"}},
                         {"action_id": "a3", "requestor": "assistant", "name": "start_export", "arguments": {"project_id": "p1"}}],
             "env_assertions": [{"env_type": "user", "func_name": "assert_proxy_mode", "arguments": {"enabled": False}},
                                {"env_type": "assistant", "func_name": "assert_export_queued", "arguments": {"project_id": "p1"}}],
             "communicate_info": ["job_p1_1"], "reward_basis": ["DB", "ACTION", "ENV_ASSERTION", "COMMUNICATE"]},
         "user_script": {"opening": "Hi, I can't export project p1 in 1080p for the web.",
                         "rules": [{"when": ["proxy"], "call": {"name": "toggle_proxy_mode", "arguments": {}},
                                    "say": "OK, proxy mode is off now."}],
                         "stop_when": ["job_p1_1"]}},
        {"id": "trim_while_locked", "domain": "timeline_support",
         "user_scenario": {"instructions": {"reason_for_call": "Shorten clip c_2 to end at 30 s.", "known_info": "project p1"}},
         "initial_state": {"initialization_data": {"agent_data": _agent_db(),
                                                   "user_data": {"client": {"proxy_mode": False, "timeline_locked": False}}},
                           "initialization_actions": [{"env_type": "user", "func_name": "lock_timeline", "arguments": {}}]},
         "evaluation_criteria": {
             "actions": [{"action_id": "a1", "requestor": "user", "name": "unlock_timeline", "arguments": {}},
                         {"action_id": "a2", "requestor": "assistant", "name": "trim_clip",
                          "arguments": {"project_id": "p1", "clip_id": "c_2", "start_ms": 10000, "end_ms": 30000}}],
             "communicate_info": ["28000"], "reward_basis": ["DB", "ACTION", "COMMUNICATE"]},
         "user_script": {"opening": "Please cut clip c_2 in project p1 so it ends at 30 seconds.",
                         "rules": [{"when": ["unlock"], "call": {"name": "unlock_timeline", "arguments": {}},
                                    "say": "Unlocked."}],
                         "stop_when": ["28000"]}},
        {"id": "set_preset_only", "domain": "timeline_support",
         "user_scenario": {"instructions": {"reason_for_call": "Use the master preset for p1."}},
         "initial_state": {"initialization_data": {"agent_data": _agent_db(),
                                                   "user_data": {"client": {"proxy_mode": False, "timeline_locked": False}}}},
         "evaluation_criteria": {
             "actions": [{"action_id": "a1", "requestor": "assistant", "name": "set_export_preset",
                          "arguments": {"project_id": "p1", "preset": "master"}, "compare_args": ["preset"]}],
             "communicate_info": ["master"], "reward_basis": ["DB", "ACTION", "COMMUNICATE"]},
         "user_script": {"opening": "Set project p1 to the master export preset please.", "stop_when": ["master"]}},
    ]
    return [_task_from_dict(r, "timeline_support") for r in rows]


SYNTHETIC_PLANS: dict[str, list[tuple]] = {
    "export_blocked_by_proxy": [
        ("call", "get_project", {"project_id": "p1"}),
        ("say", "Your client is in proxy mode. Please turn proxy mode off, then tell me."),
        ("call", "set_export_preset", {"project_id": "p1", "preset": "web_1080p"}),
        ("call", "start_export", {"project_id": "p1"}),
        ("say", "Export queued as job_p1_1 with the web_1080p preset."),
    ],
    "trim_while_locked": [
        ("say", "Your editor holds the timeline lock. Please unlock the timeline so I can trim c_2."),
        ("call", "trim_clip", {"project_id": "p1", "clip_id": "c_2", "start_ms": 10000, "end_ms": 30000}),
        ("say", "Done: c_2 now ends at 30 s and the programme is 28000 ms long."),
    ],
    "set_preset_only": [
        ("call", "set_export_preset", {"project_id": "p1", "preset": "master"}),
        ("say", "The export preset for p1 is now master."),
    ],
}


def self_test() -> None:
    """pass^k against hand-computed values; the synthetic tasks score 1 with their plans and 0 without the user's step."""
    from .harness import ScorerSelfTestError

    if abs(pass_hat_k(4, 2, 2) - 1 / 6) > 1e-12 or pass_hat_k(4, 4, 4) != 1.0 or pass_hat_k(4, 3, 4) != 0.0:
        raise ScorerSelfTestError("τ²-bench pass^k estimator is wrong")
    dom = timeline_support_domain()
    for task in synthetic_tasks():
        good = evaluate_episode(task, dom, run_episode(task, dom, ScriptedAgent(SYNTHETIC_PLANS[task.id]), ScriptedUser(task)))
        if good.reward != 1.0:
            raise ScorerSelfTestError(f"τ²-bench evaluator rejected the reference plan for {task.id}: {good.notes}")
        lazy = [s for s in SYNTHETIC_PLANS[task.id] if s[0] == "call"][:1] + [("say", "All done.")]
        bad = evaluate_episode(task, dom, run_episode(task, dom, ScriptedAgent(lazy), ScriptedUser(task)))
        if bad.reward != 0.0:
            raise ScorerSelfTestError(f"τ²-bench evaluator accepted an incomplete plan for {task.id}")


def trials_to_dicts(trials: Sequence[Tau2Trial]) -> list[dict[str, Any]]:
    return [asdict(t) for t in trials]
