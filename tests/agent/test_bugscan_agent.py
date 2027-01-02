"""Regression tests for agent-side bugs found by the January 2027 bug scan: escalation on non-finite inputs, audio
detectors at rates that do not divide the hop, frame snapping past the asset end, deletes that drop a requested
transition, sparse frame-change series, JSON Schema equality / oneOf tags / ECMA anchors, and deep envelopes."""

import math

import numpy as np
import pytest

from m63_omni.agent.anchors import AnchorIndex, analyze_media, audio_envelope, detect_beats, detect_silences
from m63_omni.agent.escalation import EscalationContext, EscalationFeatures, EscalationRouter
from m63_omni.agent.jsonschema_lite import validate
from m63_omni.agent.schemas import EnvelopeError, parse_envelope
from m63_omni.agent.timeline import Clip, Timeline, TimelineError, apply_operations, validate_operations


# ------------------------------------------------------------------ escalation
@pytest.mark.parametrize("bad", [{"domain_shift": math.nan}, {"model_disagreement": math.inf}])
def test_a_non_finite_feature_fails_closed(bad):
    router = EscalationRouter()
    d = router.decide(EscalationContext(features=EscalationFeatures(**bad)))
    assert d.escalate and d.p_fail == 1.0 and d.non_finite == tuple(bad)
    assert any(r.startswith("non_finite_input:") for r in d.reasons) and d.to_dict()["non_finite"] == list(bad)


def test_a_non_finite_quality_gain_fails_closed_and_finite_inputs_are_unchanged():
    router = EscalationRouter()
    d = router.decide(EscalationContext(features=EscalationFeatures(), expected_quality_gain=math.nan))
    assert d.escalate and d.non_finite == ("expected_quality_gain",) and math.isfinite(d.expected_quality_gain)
    calm = router.decide(EscalationContext(features=EscalationFeatures()))
    assert calm.non_finite == () and calm.p_fail < 1.0


# ------------------------------------------------------------------ audio / frames
def _tone_then_silence(sr: int, tone_s: float, total_s: float) -> np.ndarray:
    t = np.arange(int(sr * total_s)) / sr
    w = 0.5 * np.sin(2 * np.pi * 440 * t)
    w[int(sr * tone_s):] = 0.0
    return w


@pytest.mark.parametrize("sr", [16000, 22050, 11025, 44100])
def test_audio_windows_sit_on_the_exact_time_grid(sr):
    w = _tone_then_silence(sr, 50.0, 60.0)
    env = audio_envelope(w, sr)
    assert len(env["rms_db"]) == 6000  # 60 s at 10 ms, whatever the rate
    assert detect_silences(w, sr) == [{"start_ms": 50000, "end_ms": 60000}]
    entry = analyze_media(60000, wave=w, sample_rate=sr)  # used to raise: a silence ended past the asset
    assert entry["silences"] == [{"start_ms": 50000, "end_ms": 60000}]


def test_beats_do_not_drift_at_22050_hz():
    sr = 22050
    w = np.zeros(sr * 60)
    for k in range(12):  # a click every 5 s
        i = int(k * 5 * sr)
        w[i:i + 200] = 0.9
    assert [b["t_ms"] for b in detect_beats(w, sr)] == [5000 * k for k in range(12)]


def test_frame_refs_past_the_asset_end_are_not_clamped():
    idx = AnchorIndex([], {"a": {"duration_ms": 60000, "frame_rate": [25, 1]}})
    assert idx.snap("a", 90000)[0] == 90000  # far past the end: left there, so the range check rejects it
    assert idx.snap("a", 59999)[0] == 60000  # inside the asset: the nearest boundary


def test_sparse_frame_change_series_keep_their_hop():
    frames = np.zeros((30, 4, 4))
    frames[10:] = 1.0  # a cut at 20 s
    entry = analyze_media(60000, frames=frames, frame_times_ms=[2000 * i for i in range(30)])
    fc = entry["frame_change"]
    assert fc["hop_ms"] == 1000 and len(fc["scores"]) == 60 and fc["scores"][20] == pytest.approx(1.0)


# ------------------------------------------------------------------ timeline
def _tl() -> Timeline:
    clips = (Clip("c_16", "a", 0, 1000), Clip("c_17", "a", 1000, 2000), Clip("c_18", "a", 2000, 3000))
    return Timeline("tl", clips, (), {"a": 10000}, 1)


def test_a_delete_cannot_drop_a_transition_the_same_batch_set():
    ops = [{"op": "transition", "after_clip_id": "c_17", "kind": "dissolve", "duration_ms": 200},
           {"op": "delete", "clip_id": "c_18"}]
    errs = validate_operations(_tl(), ops)
    assert errs and "drops the transition operations[0] set after clip c_17" in errs[0]
    with pytest.raises(TimelineError):
        apply_operations(_tl(), ops)
    own = [{"op": "transition", "after_clip_id": "c_16", "kind": "dissolve", "duration_ms": 200},
           {"op": "delete", "clip_id": "c_16"}]
    assert validate_operations(_tl(), own)  # refused (as a conflict) before it is applied
    # deleting a middle clip keeps a transition requested before it (it now leads into the next clip)
    fine = [{"op": "transition", "after_clip_id": "c_16", "kind": "dissolve", "duration_ms": 200},
            {"op": "delete", "clip_id": "c_17"}]
    new, _ = apply_operations(_tl(), fine)
    assert [t.after_clip_id for t in new.transitions] == ["c_16"]


# ------------------------------------------------------------------ JSON Schema
def test_numbers_compare_by_value_in_enum_const_and_unique_items():
    assert validate(2.0, {"enum": [1, 2, 3]}) == []
    assert validate({"a": 1.0}, {"const": {"a": 1}}) == []
    assert validate(True, {"enum": [1]}) != []  # booleans never equal numbers
    assert validate([1, 1.0], {"type": "array", "uniqueItems": True}) == ["$[1]: duplicate item"]
    assert validate([1, True], {"type": "array", "uniqueItems": True}) == []


def test_one_of_with_a_shared_tag_validates_every_branch():
    schema = {"oneOf": [
        {"type": "object", "required": ["kind", "x"], "properties": {"kind": {"const": "a"}, "x": {"type": "string"}}},
        {"type": "object", "required": ["kind", "x"], "properties": {"kind": {"const": "a"}, "x": {"type": "integer"}}},
    ]}
    assert validate({"kind": "a", "x": 1}, schema) == []
    assert validate({"kind": "a", "x": 1.5}, schema) != []


def test_patterns_use_ecma_anchors_and_ascii_classes():
    pat = {"type": "string", "pattern": r"^[a-z]+$"}
    assert validate("abc", pat) == [] and validate("abc\n", pat) != []
    assert validate("a$b", {"type": "string", "pattern": r"^a[$]b$"}) == []  # $ in a class stays literal
    assert validate("٣", {"type": "string", "pattern": r"^\d$"}) != []  # \d is ASCII, as in ECMA-262


def _envelope(arguments):
    return {"schema_version": "m63.actions/v1", "plan_id": "p/1", "assistant_message": None,
            "calls": [{"tool": "timeline.apply_edit@2", "arguments": arguments, "idempotency_key": "p/1/a",
                       "timeout_class": "interactive", "verify": []}],
            "budget": {"max_calls": 1, "max_repair_attempts": 0}, "escalation": {"required": False, "reason": None}}


def test_a_trailing_newline_in_an_id_is_rejected():
    env = _envelope({})
    env["plan_id"] = "p/1\n"
    with pytest.raises(EnvelopeError):
        parse_envelope(env)


def test_deep_envelopes_are_envelope_errors_not_recursion_errors():
    deep: dict = {}
    node = deep
    for _ in range(3000):
        node["x"] = {}
        node = node["x"]
    with pytest.raises(EnvelopeError):
        parse_envelope(_envelope(deep))
    with pytest.raises(EnvelopeError):
        parse_envelope("[" * 100000 + "]" * 100000)
