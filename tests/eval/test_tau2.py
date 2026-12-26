"""τ²-bench adapter: pass^k, results files, dual-control simulation, offline task evaluation."""

import json
import zlib

import pytest

from m63_omni.eval import tau2
from m63_omni.eval.tau2 import (SYNTHETIC_PLANS, FlakyAgent, Message, ScriptedAgent, ScriptedUser, Tau2Domain, Tau2Error,
                                Tau2Task, Tau2Trial, ToolCall)


def test_pass_hat_k_estimator_and_aggregation():
    assert tau2.pass_hat_k(4, 2, 1) == 0.5 and tau2.pass_hat_k(4, 2, 2) == pytest.approx(1 / 6)
    assert tau2.pass_hat_k(5, 5, 5) == 1.0 and tau2.pass_hat_k(5, 4, 5) == 0.0
    with pytest.raises(Tau2Error):
        tau2.pass_hat_k(2, 1, 3)
    trials = [Tau2Trial("t1", i, 1.0, "airline") for i in range(4)] + \
             [Tau2Trial("t2", i, float(i < 2), "airline") for i in range(4)] + \
             [Tau2Trial("t3", i, float(i == 0), "retail") for i in range(4)]
    p1, p2 = tau2.pass_k(trials, 1), tau2.pass_k(trials, 2)
    assert p1["domains"] == {"airline": 0.75, "retail": 0.25} and p1["overall"] == 0.5
    assert p1["overall_tasks"] == pytest.approx((1 + 0.5 + 0.25) / 3)
    assert p2["domains"]["airline"] == pytest.approx((1 + 1 / 6) / 2) and p2["domains"]["retail"] == 0.0
    s = tau2.summarize(trials + [Tau2Trial("t4", 0, 1.0, "retail")], ks=(1, 2))
    assert s["min_trials_per_task"] == 1 and s["skipped_k"] == [2] and 1 in s["pass^k"]
    with pytest.raises(Tau2Error, match="duplicate"):
        tau2.task_outcomes([Tau2Trial("t1", 0, 1.0), Tau2Trial("t1", 0, 0.0)])
    assert Tau2Trial("x", 0, 1.0 - 1e-7).success and not Tau2Trial("x", 0, 0.99).success


def test_results_files_round_trip(tmp_path):
    official = {"info": {"environment_info": {"domain_name": "telecom"}},
                "simulations": [{"id": "s1", "task_id": "t1", "trial": 0, "termination_reason": "user_stop",
                                 "reward_info": {"reward": 1.0}},
                                {"id": "s2", "task_id": "t1", "trial": 1, "termination_reason": "max_steps",
                                 "reward_info": {"reward": 0.0}}]}
    p = tmp_path / "telecom.json"
    p.write_text(json.dumps(official))
    trials = tau2.load_tau2_results(p)
    assert [(t.domain, t.success, t.termination_reason) for t in trials] == \
        [("telecom", True, "user_stop"), ("telecom", False, "max_steps")]
    flat = tmp_path / "flat.jsonl"
    flat.write_text('{"task_id": "a", "trial": 0, "reward": 1}\n{"task_id": "a", "trial": 1, "reward": 0.5}\n')
    assert [t.success for t in tau2.load_tau2_results(flat, domain="x")] == [True, False]
    out = tmp_path / "out.json"
    tau2.write_tau2_results(trials, out, tasks=tau2.synthetic_tasks()[:1])
    assert tau2.load_tau2_results(out) == trials
    with pytest.raises(Tau2Error, match="not found"):
        tau2.load_tau2_results(tmp_path / "missing.json")
    official["simulations"][0]["reward_info"] = None
    p.write_text(json.dumps(official))
    with pytest.raises(Tau2Error, match="no reward_info"):
        tau2.load_tau2_results(p)


def test_tasks_file_round_trip_and_validation(tmp_path):
    tasks = tau2.synthetic_tasks()
    p = tmp_path / "tasks.json"
    p.write_text(json.dumps([tau2.task_to_dict(t) for t in tasks]))
    assert tau2.load_tau2_tasks(p) == tasks
    with pytest.raises(Tau2Error, match="reward_basis"):
        Tau2Task("x", "d", reward_basis=("VIBES",))
    with pytest.raises(Tau2Error, match="not found"):
        tau2.load_tau2_tasks(tmp_path / "nope.json")


def test_reference_plans_succeed_and_shortcuts_fail():
    tau2.self_test()
    dom = tau2.timeline_support_domain()
    task = next(t for t in tau2.synthetic_tasks() if t.id == "export_blocked_by_proxy")
    # the agent may not toggle the user's client itself: it has no such tool, and exporting fails while proxy mode is on
    plan = [("call", "toggle_proxy_mode", {}), ("call", "set_export_preset", {"project_id": "p1", "preset": "web_1080p"}),
            ("call", "start_export", {"project_id": "p1"}), ("say", "Export queued as job_p1_1.")]
    ep = tau2.run_episode(task, dom, ScriptedAgent(plan), ScriptedUser(task))
    errors = [m.content for m in ep.messages if m.role == "tool" and m.error]
    assert any("unknown tool" in e for e in errors) and any("proxy mode" in e for e in errors)
    r = tau2.evaluate_episode(task, dom, ep)
    assert r.reward == 0.0 and r.breakdown["ENV_ASSERTION"] == 0.0
    assert all(c.requestor == "user" for m in ep.messages if m.role == "user" for c in m.tool_calls)


def test_dual_control_separation_terminations_and_nl_judge():
    def bad_user_tool(state):
        state.agent["hacked"] = True  # a user tool writing the agent's database breaks dual control

    dom = Tau2Domain("bad", agent_tools={}, user_tools={"hack": bad_user_tool})
    env = tau2.Tau2Env(dom, Tau2Task("t", "bad"))
    with pytest.raises(Tau2Error, match="dual control"):
        env.call("user", "hack", {})
    good = tau2.timeline_support_domain()
    task = tau2.synthetic_tasks()[2]
    mute = ScriptedAgent([], closing="Hmm.")
    ep = tau2.run_episode(task, good, mute, lambda m, t: Message("user", "Still there?"), max_steps=5)
    assert ep.termination_reason == "max_steps" and tau2.evaluate_episode(task, good, ep).reward == 0.0
    spam = ScriptedAgent([("call", "no_such_tool", {})] * 20)
    ep = tau2.run_episode(task, good, spam, ScriptedUser(task), max_errors=3)
    assert ep.termination_reason == "too_many_errors"
    stop = ScriptedAgent([("say", f"Transferring you. {tau2.TRANSFER}")])
    assert tau2.run_episode(task, good, stop, ScriptedUser(task)).termination_reason == "agent_stop"
    with pytest.raises(Tau2Error, match="role"):
        tau2.run_episode(task, good, lambda m, t: Message("user", "x"), ScriptedUser(task))
    nl = Tau2Task("set_preset_only", "timeline_support", agent_data=task.agent_data, user_data=task.user_data,
                  nl_assertions=("The agent confirms the preset.",), reward_basis=("NL_ASSERTION",),
                  user_script=task.user_script)
    ep = tau2.run_episode(nl, good, ScriptedAgent(SYNTHETIC_PLANS["set_preset_only"]), ScriptedUser(nl))
    with pytest.raises(Tau2Error, match="nl_judge"):
        tau2.evaluate_episode(nl, good, ep)
    judge = lambda t, msgs, a: any("master" in (m.content or "") for m in msgs if m.role == "assistant")  # noqa: E731
    assert tau2.evaluate_episode(nl, good, ep, nl_judge=judge).reward == 1.0
    with pytest.raises(Tau2Error, match="user_script"):
        ScriptedUser(Tau2Task("t", "d"))
    assert ToolCall("f").to_dict()["requestor"] == "assistant"


def test_pass_k_falls_with_k_for_a_flaky_agent(tmp_path):
    dom, tasks = tau2.timeline_support_domain(), tau2.synthetic_tasks()

    def flaky(p):
        return lambda task, k: FlakyAgent(SYNTHETIC_PLANS[task.id], p, seed=zlib.crc32(f"{task.id}/{k}".encode()))

    perfect, _ = tau2.run_trials(tasks, dom, flaky(0.0), lambda t, k: ScriptedUser(t), trials=4)
    assert tau2.pass_k(perfect, 4)["overall"] == 1.0
    trials, episodes = tau2.run_trials(tasks, dom, flaky(0.5), lambda t, k: ScriptedUser(t), trials=4)
    vals = [tau2.pass_k(trials, k)["overall"] for k in (1, 2, 4)]
    assert vals[0] >= vals[1] >= vals[2] and vals[0] < 1.0
    out = tmp_path / "sim.json"
    tau2.write_tau2_results(trials, out, episodes=episodes, tasks=tasks)
    data = json.loads(out.read_text())
    assert data["simulations"][0]["messages"][0]["content"] == tau2.GREETING
    assert tau2.load_tau2_results(out) == trials
