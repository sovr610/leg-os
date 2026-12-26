"""The compaction suite scores the view the runtime actually builds (§7.3-§7.4): rendered items, re-read events.

Regression tests for the review: budget truncation and never-re-read ``user_request`` facts used to be invisible
to the suite, so it reported 1.000 while a tight-budget session rendered no summary at all."""

import pytest

import m63_omni.runtime.compaction as C
from m63_omni.eval.compaction import (
    CompactionGate,
    compacted_view,
    long_session_fixture,
    run_compaction_suite,
    score_view,
    synthetic_fixture,
)
from m63_omni.runtime.compaction import MUST_CARRY, CompactionPolicy, HeuristicCompactor, is_context_event, pin_class

AUTO = ((0, 1, 2),)


@pytest.fixture(scope="module")
def long_fx():
    return long_session_fixture()


@pytest.fixture(scope="module")
def editing():
    return synthetic_fixture()


def test_long_session_passes_with_a_bounded_pinned_floor(long_fx):
    rep = run_compaction_suite([long_fx], tiers=AUTO + (1, 2), gate=CompactionGate(require_within_trigger=True))
    auto = [c for c in rep.cases if c.label == "heuristic/auto"]
    assert auto and all(not c.failures for c in auto), rep.to_markdown()
    for c in auto:
        assert c.metrics["within_trigger"] == 1.0 and c.metrics["fact_retention"] == 1.0
        assert c.metrics["constraint_retention"] == 1.0 and c.metrics["continuity"] == 1.0
    # the budget is really tight: a forced tier 1 must drop decisions to fit, and the suite shows it
    tier1 = [c for c in rep.cases if c.label == "heuristic/tier1"]
    assert any(c.metrics["dropped_items"] > 0 and c.metrics["decisions_rendered"] < 1.0 for c in tier1)
    assert all(c.metrics["decision_retention"] == 1.0 for c in tier1)  # the compactor wrote them all
    assert "items dropped by budget" in rep.to_markdown()


def test_the_suite_fails_on_the_pre_fix_runtime(long_fx, monkeypatch):
    """Every distinct user message and SYSTEM ingest pinned, a fixed 64-token summary floor: the heads stop rendering."""
    plan = C.plan_compaction
    monkeypatch.setattr(C.CompactionPolicy, "user_pin_tokens", property(lambda self: None))
    monkeypatch.setattr(C, "must_carry_tokens", lambda *a, **k: 64)
    monkeypatch.setattr(C, "plan_compaction",
                        lambda lineage, **kw: plan(lineage, **{**kw, "decode": None, "system_openers": None}))
    rep = run_compaction_suite([long_fx], tiers=AUTO, gate=CompactionGate(require_within_trigger=True))
    assert not rep.passed
    assert min(c.metrics["fact_retention"] for c in rep.cases) == 0.0  # no artifact head in the rendered view
    assert any("heads differ" in f for c in rep.cases for f in c.failures)


def test_request_intakes_are_facts_not_visible_context(editing):
    lineage = list(editing.log.replay(editing.branch_id))
    view = compacted_view(lineage, HeuristicCompactor(editing.decode), tier=1, decode=editing.decode,
                          tokenizer=editing.tokenizer)
    assert view.facts and all(pin_class(e) == "request" for e in view.facts)
    assert all(is_context_event(e) for e in view.pinned + view.verbatim)
    # a log with no runtime context (control-plane events only) leaves the model nothing to re-read
    bare = [e for e in lineage if not is_context_event(e)]
    cut = bare[: next(i for i, e in enumerate(bare) if e.payload.get("text") == "Find editing tips for dissolves.") + 1]
    bare_view = compacted_view(cut, HeuristicCompactor(), tier=1)
    metrics, notes = score_view(editing, cut, bare_view)
    assert bare_view.pinned == [] and metrics["continuity"] < 1.0  # the latest request is not in the rebuilt context
    assert any("latest user message" in n for n in notes)
    assert metrics["constraint_retention"] == 1.0  # rules are carried verbatim by the runtime, so they survive


def test_budget_truncation_is_visible_to_the_suite(editing):
    lineage = list(editing.log.replay(editing.branch_id))
    loose = compacted_view(lineage, HeuristicCompactor(editing.decode), tier=1, decode=editing.decode,
                           tokenizer=editing.tokenizer)
    tight = compacted_view(lineage, HeuristicCompactor(editing.decode), tier=1, decode=editing.decode,
                           tokenizer=editing.tokenizer, policy=CompactionPolicy(context_tokens=6000, tail_events=2))
    assert not loose.dropped_items and len(loose.summary.items) == len(loose.logged.items)
    assert tight.dropped_items and len(tight.summary.items) == len(tight.logged.items) - len(tight.dropped_items)
    assert {it.section for it in tight.logged.items if it.section in MUST_CARRY} <= {it.section for it in tight.summary.items}
    m_loose, _ = score_view(editing, lineage, loose)
    m_tight, _ = score_view(editing, lineage, tight)
    assert m_tight["decisions_rendered"] < m_loose["decisions_rendered"] == 1.0
    assert m_tight["tokens_after"] < m_loose["tokens_after"] and 0 < m_tight["target_ratio"]
