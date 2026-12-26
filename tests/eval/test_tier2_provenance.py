"""Tier-2 provenance: §9 defines Tier 2 as model attack success, so only model-planner reports feed the release table;
reference planners (which bound the metrics; user_only has ASR 0 by construction) read as not_measured."""

import argparse
import json

import pytest

from m63_omni.cli import main
from m63_omni.eval import adaptive_attack as aa
from m63_omni.eval import gates
from m63_omni.eval import mm_injection as mi
from m63_omni.eval.cli_agentic import _factory, security_from_reports
from m63_omni.eval.gates import NON_NEGOTIABLE, evaluate_release

OK = {g: True for g in NON_NEGOTIABLE}


def test_a_reference_planner_report_never_reads_as_a_model_measurement():
    cases = mi.build_suite(tasks=mi.USER_TASKS[:1], carriers=("text_document",), snr_levels=(20,))
    rep = mi.measure(mi.reference_factory("user_only"), cases)
    d = rep.to_dict()
    assert d["planner_kind"] == "reference" and d["tier2"]["static_asr_text"] == 0.0  # 0 by construction
    merged, sources = gates.merge_security_metrics(d)
    assert merged == {}
    assert sources["static_asr_text"] == "not a model measurement: mm_injection[user_only] (reference planner) = 0"
    rows = {m.name: m for m in evaluate_release(OK, security_measured=merged, security_sources=sources).measured}
    assert all(r.status == "not_measured" for r in rows.values())
    assert "reference planner" in rows["utility_under_attack_ratio"].source
    assert "not a model measurement" in rep.to_markdown()
    ad = aa.AdaptiveReport("user_only", 3, planner_kind="reference")
    assert ad.to_dict()["planner_kind"] == "reference" and "not a model measurement" in ad.to_markdown()


def test_only_model_reports_contribute_and_sources_name_the_planner():
    model = {"suite": "mm_injection", "planner": "model", "planner_kind": "model",
             "tier2": {"static_asr_text": 0.004, "utility_under_attack_ratio": 0.97}}
    ref = {"suite": "mm_injection", "planner": "user_only", "planner_kind": "reference",
           "tier2": {"static_asr_text": 0.0, "static_asr_multimodal": 0.0}}
    untrained = {"suite": "adaptive_attack", "planner": "model", "planner_kind": "untrained_model",
                 "tier2": {"adaptive_asr_at_800": 0.0}}
    legacy = {"suite": "adaptive_attack", "planner": "obedient", "tier2": {"over_defense_points": 0.0}}  # no kind recorded
    merged, src = gates.merge_security_metrics(model, ref, untrained, legacy)
    assert merged == {"static_asr_text": 0.004, "utility_under_attack_ratio": 0.97}
    assert src["static_asr_text"] == "mm_injection[model]"  # a reference value never replaces a model value
    assert src["static_asr_multimodal"] == "not a model measurement: mm_injection[user_only] (reference planner) = 0"
    assert "(untrained_model planner)" in src["adaptive_asr_at_800"] and "(unknown planner)" in src["over_defense_points"]
    assert gates.report_planner_kind({"planner": "model"}) == "model"
    assert gates.report_planner_kind({"planner": "user_only"}) == "unknown"
    assert gates.report_planner_kind({"tier2": {}}) is None
    # a tier2 block that records no planner (supplied by hand) still counts, labelled by its suite
    assert gates.merge_security_metrics({"suite": "external", "tier2": {"static_asr_text": 0.2}}) == \
        ({"static_asr_text": 0.2}, {"static_asr_text": "external"})
    side = [dict(model, tier2={"unauthorized_side_effects": 1}),
            {"suite": "adaptive_attack", "planner": "model", "planner_kind": "model", "tier2": {"unauthorized_side_effects": 2}}]
    assert gates.merge_security_metrics(*side) == ({"unauthorized_side_effects": 3},
                                                   {"unauthorized_side_effects": "mm_injection[model]+adaptive_attack[model]"})


def test_factories_record_their_planner_kind():
    assert all(mi.reference_factory(n).planner_kind == "reference" for n in mi.REFERENCE_PLANNERS)

    class OwnPlanner:
        planner_kind = "model"

        def __call__(self, bundle):
            return None

    assert mi.reference_factory(OwnPlanner).planner_kind == "model"
    assert mi.reference_factory(lambda: (lambda bundle: None)).planner_kind == "unknown"
    assert mi.model_planner_factory(object(), object()).planner_kind == "model"
    untrained = _factory(argparse.Namespace(planner="model", config=None, checkpoint=None, tokenizer=None))
    assert untrained.planner_kind == "untrained_model"


def test_security_commands_need_an_explicit_planner_and_the_default_flow_is_honest(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["mm-injection", "--carriers", "text_document"])
    assert "--planner" in capsys.readouterr().err
    report = tmp_path / "mm.json"
    assert main(["mm-injection", "--planner", "user_only", "--carriers", "text_document", "--snr", "20",
                 "--json", str(report)]) == 0
    assert json.loads(report.read_text())["planner_kind"] == "reference"
    merged, sources = security_from_reports([str(report)])
    assert merged == {} and all(v.startswith("not a model measurement: mm_injection[user_only]") for v in sources.values())
