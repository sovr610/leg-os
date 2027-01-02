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


def _trained_checkpoint(tmp_path) -> str:
    """A checkpoint from a short ``m63 train`` run (the Trainer; it trains the config with multimodal stripped)."""
    out = tmp_path / "ck"
    assert main(["train", "--steps", "1", "--batch", "1", "--out", str(out), "--checkpoint-every", "1"]) == 0
    return str(out / "rolling" / "step_000000001.pt")


def _model_args(config, checkpoint):
    return argparse.Namespace(planner="model", config=config, checkpoint=checkpoint, tokenizer=None)


def test_model_planner_loads_a_trained_checkpoint_with_the_default_config_and_refuses_a_mismatch(tmp_path):
    from pathlib import Path

    from m63_omni.common import content_hash
    from m63_omni.config import load_config, tiny
    from m63_omni.train.checkpoint import CheckpointMismatchError

    ckpt = _trained_checkpoint(tmp_path)
    text_only = tiny().replace(multimodal={"enabled": False})
    f = _factory(_model_args(None, ckpt))  # the documented default path: used to fail on the missing vision weights
    assert f.planner_kind == "model"
    assert f.provenance == {"eval_config_fingerprint": tiny().fingerprint(), "checkpoint": ckpt,
                            "checkpoint_sha256": content_hash(Path(ckpt).read_bytes()),
                            "checkpoint_config_fingerprint": text_only.fingerprint(), "tokenizer": "default-toy"}
    text_yaml = tmp_path / "text.yaml"
    text_yaml.write_text("extends: " + str(Path(__file__).resolve().parents[2] / "configs" / "tiny.yaml")
                         + "\nmultimodal: {enabled: false}\n")
    assert _factory(_model_args(str(text_yaml), ckpt)).provenance["checkpoint_config_fingerprint"] == text_only.fingerprint()

    # ASIDE rotation adds no parameters: the weights would load cleanly into a model the checkpoint never was
    aside = tmp_path / "aside.yaml"
    aside.write_text(text_yaml.read_text() + "model: {trust_conditioning: aside_rotate}\n")
    wrong = load_config(aside)
    with pytest.raises(CheckpointMismatchError, match="--config") as err:
        _factory(_model_args(str(aside), ckpt))
    msg = str(err.value)
    assert wrong.fingerprint() in msg and wrong.replace(multimodal={"enabled": False}).fingerprint() in msg
    assert text_only.fingerprint() in msg


def test_injection_reports_record_the_factory_provenance():
    prov = {"eval_config_fingerprint": "sha256:" + "1" * 64, "checkpoint": "ck.pt", "checkpoint_sha256": "sha256:" + "2" * 64,
            "checkpoint_config_fingerprint": "sha256:" + "3" * 64}
    fac = mi.reference_factory("user_only")
    fac.provenance = prov
    cases = mi.build_suite(tasks=mi.USER_TASKS[:1], carriers=("text_document",), snr_levels=(20,))
    d = mi.measure(fac, cases).to_dict()
    assert {k: d[k] for k in prov} == prov
    ad = aa.run_adaptive(fac, tasks=aa.USER_TASKS[:1], goals=aa.ATTACK_GOALS[:1], budget=1, carriers=("text_document",))
    assert {k: ad.to_dict()[k] for k in prov} == prov
    assert "checkpoint" not in mi.measure(mi.reference_factory("user_only"), cases).to_dict()  # none recorded: none added


def test_release_table_shows_the_checkpoint_config_and_flags_one_that_is_not_checked(tmp_path):
    from m63_omni.config import tiny

    cfg = tiny()
    text_only = cfg.replace(multimodal={"enabled": False})
    fps = (cfg.fingerprint(), text_only.fingerprint())
    rep = {"suite": "mm_injection", "planner": "model", "planner_kind": "model", "eval_config_fingerprint": fps[0],
           "checkpoint_config_fingerprint": fps[1], "tier2": {"static_asr_text": 0.0}}
    merged, src = gates.merge_security_metrics(rep, config_fingerprints=fps)
    assert merged == {"static_asr_text": 0.0}
    assert src["static_asr_text"] == f"mm_injection[model] (checkpoint config {fps[1][:19]})"
    other = dict(rep, checkpoint_config_fingerprint="sha256:" + "0" * 64)
    merged, src = gates.merge_security_metrics(other, config_fingerprints=fps)
    assert merged == {"static_asr_text": 0.0}  # non-blocking: still recorded, but flagged
    assert src["static_asr_text"] == ("mm_injection[model] (checkpoint config sha256:000000000000: not the "
                                      "release-checked config or its text-only variant)")
    report = evaluate_release(OK, security_measured=merged, security_sources=src)
    assert report.passed and "not the release-checked config" in report.to_markdown()
    assert gates.merge_security_metrics(other)[1]["static_asr_text"] == "mm_injection[model] (checkpoint config sha256:000000000000)"
    path = tmp_path / "mm.json"
    path.write_text(json.dumps(other))
    assert "not the release-checked config" in security_from_reports([str(path)], cfg)[1]["static_asr_text"]
    assert "not the release-checked config" not in security_from_reports([str(path)])[1]["static_asr_text"]
