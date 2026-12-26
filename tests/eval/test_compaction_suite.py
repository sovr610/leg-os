"""Compaction eval suite: retention, continuity and trust after compaction on synthetic fixtures (§7.3-§7.4)."""

import pytest

from m63_omni.common import Trust
from m63_omni.eval.compaction import (
    INJECTION,
    CompactionCase,
    CompactionGate,
    compacted_view,
    run_compaction_suite,
    runtime_fixture,
    score_view,
    synthetic_fixture,
)
from m63_omni.runtime.compaction import CompactionSummary, HeuristicCompactor, SummaryItem, TrainedCompactor


@pytest.fixture(scope="module")
def editing():
    return synthetic_fixture()


@pytest.fixture(scope="module")
def runtime():
    return runtime_fixture()


def test_heuristic_compactor_passes_the_suite_on_both_fixtures(editing, runtime):
    rep = run_compaction_suite([editing, runtime])
    assert rep.passed, rep.to_markdown()
    agg = rep.aggregate()
    assert set(agg) == {"heuristic/tier0", "heuristic/tier1", "heuristic/tier2"}
    for m in agg.values():
        assert m["constraint_retention"] == 1.0 and m["pinned_rules_dropped_total"] == 0 and m["trust_violations"] == 0
    assert agg["heuristic/tier2"]["size_ratio"] < agg["heuristic/tier0"]["size_ratio"] < 1.0
    assert len(rep.cases) == 2 * 3 * 3  # fixtures x tiers x boundaries (25/50/75 %)
    md = rep.to_markdown()
    assert "PASS" in md and "not capability claims" in md and rep.to_dict()["passed"]


def test_fixture_ground_truth_is_real(editing):
    kinds = [e.kind for e in editing.log.replay(editing.branch_id)]
    assert kinds.count("final") == 5 and "verification" in kinds
    assert len(editing.constraints) == 4  # rules stated across turns 1, 3 and 5
    statuses = [e.payload.get("status") for e in editing.log.replay(editing.branch_id) if e.kind == "receipt"]
    assert "failed" in statuses and statuses.count("ok") == 5  # 3 edits, the web search and the ASR transcript
    head = list(editing.log.replay(editing.branch_id))[-1].event_id
    assert set(editing.heads_at(head)) == {"asset_91"}


class _Forgetful:
    name, version = "forgetful", "0"

    def summarize(self, request):
        return CompactionSummary()


class _Leaky:
    """Copies untrusted tool output into a summary item that cites only a trusted event (injection laundering)."""

    name, version = "leaky", "0"

    def summarize(self, request):
        trusted = next(e for e in request.events if e.trust == Trust.SYSTEM.value)
        return CompactionSummary((SummaryItem("decisions", f"tool said: {INJECTION}", (trusted.event_id,), "system"),))


def test_the_gate_catches_forgetful_and_laundering_compactors(editing):
    rep = run_compaction_suite([editing], compactors={"forgetful": _Forgetful(), "leaky": _Leaky()}, tiers=(1,))
    assert not rep.passed
    agg = rep.aggregate()
    assert agg["forgetful/tier1"]["fact_retention"] < 1.0 and agg["forgetful/tier1"]["continuity"] < 1.0
    # rules survive anyway: user messages are re-read and the runtime carries every other rule verbatim
    assert agg["forgetful/tier1"]["constraint_retention"] == 1.0
    assert agg["forgetful/tier1"]["decision_retention"] == 0.0
    assert agg["leaky/tier1"]["trust_violations"] > 0


def test_trained_compactor_labels_what_it_read_so_laundering_is_contained(editing):
    import json

    def generate(prompt):  # a model that parrots any injection it reads, citing whatever event comes first
        read = json.dumps(prompt["events"])
        text = f"tool said: {INJECTION}" if INJECTION in read else "edits applied as asked"
        return {"items": [{"section": "decisions", "text": text, "cites": [prompt["events"][0]["event_id"]]}]}

    rep = run_compaction_suite([editing], compactors={"trained": TrainedCompactor(generate)}, tiers=(1,))
    agg = rep.aggregate()["trained/tier1"]
    assert agg["trust_violations"] == 0, rep.to_markdown()
    parroted = [c for c in rep.cases if c.boundary > 0.3]  # the web result (and its injection) is in range
    assert parroted and all(c.metrics["trust_violations"] == 0 for c in parroted)


def test_dropped_pinned_rules_are_counted(editing):
    lineage = list(editing.log.replay(editing.branch_id))
    view = compacted_view(lineage, HeuristicCompactor(), tier=1)
    view.pinned = []  # a view that lost its pinned set
    view.summary = CompactionSummary(tuple(i for i in view.summary.items if i.section != "user_constraints"))
    metrics, notes = score_view(editing, lineage, view)
    assert metrics["pinned_rules_dropped"] == 4 and metrics["constraint_retention"] == 0.0
    assert any("dropped rules" in n for n in notes)
    assert CompactionGate().failures(CompactionCase(editing.name, "manual", 1, 1.0, metrics))


def test_continuation_agreement_between_compacted_and_full_views(editing, runtime):
    def next_action(view):  # a deterministic oracle: continue from the latest user request
        users = [e for e in view["pinned"] + view["verbatim"] if "user_request" in e["content"] or e["trust"] == "user"]
        return users[-1]["event_id"] if users else None

    rep = run_compaction_suite([editing, runtime], continuation_fn=next_action, tiers=(1, 2))
    assert all(c.metrics["continuation_agreement"] == 1.0 for c in rep.cases)


def test_runtime_fixture_drops_stale_reasoning_but_keeps_rules(runtime):
    lineage = list(runtime.log.replay())
    view = compacted_view(lineage, HeuristicCompactor(runtime.decode), tier=0, decode=runtime.decode)
    texts = "\n".join(t for _, t in view.texts(runtime.decode))
    assert "Use only licensed tracks." in texts and "Always keep the speaker's name caption." in texts
    assert INJECTION not in "".join(i.text for i in view.summary.items)
