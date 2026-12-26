"""Anchored edit points: anchors from a media index, deterministic resolution and snapping, timeline.apply_edit@3 and
the anchor_snap verifier (RESEARCH_2026-12 §6, Track E F4)."""

from __future__ import annotations

import copy
import dataclasses

import numpy as np
import pytest
from agent_helpers import FAST_TIMEOUTS, SECRET, make_timeline, single_call_envelope

from m63_omni.agent import (
    ANCHOR_KINDS,
    AnchorError,
    ControlPlane,
    ErrorClass,
    Principal,
    Timeline,
    anchored_edit_tool,
    apply_anchored_operations,
    apply_edit_tool,
    apply_operations,
    build_media_index_entry,
    default_tool_registry,
    default_verifier_registry,
    detect_anchors,
    parse_envelope,
    resolve_time_ref,
    validate_media_index,
)
from m63_omni.agent.anchors import (
    analyze_media,
    detect_beats,
    detect_shot_boundaries,
    detect_silences,
    frame_of,
    frame_time,
    words_from_segments,
)
from m63_omni.agent.verifiers import VerificationContext
from m63_omni.common import Trust

FPS = (25, 1)
SECRET_WORD = "zyzzogeton"  # a ref that must never be echoed in control-plane text


def _index() -> dict:
    a1 = build_media_index_entry(
        60000, frame_rate=FPS,
        words=[{"text": "Hello,", "start_ms": 12010, "end_ms": 12390}, {"text": "world", "start_ms": 12400, "end_ms": 12820},
               {"text": "again", "start_ms": 26790, "end_ms": 27200}, {"text": SECRET_WORD, "start_ms": 40000, "end_ms": 40500}],
        shots=[{"t_ms": 26800, "transition": "hard_cut"}, {"t_ms": 45000, "transition": "dissolve"}],
        beats=[{"t_ms": t, "downbeat": t % 2000 == 0} for t in range(10000, 30001, 500)],
        silences=[{"start_ms": 30000, "end_ms": 31000}],
        sfx=[{"t_ms": 33333, "label": "door slam"}],
        ocr=[{"t_ms": 12500, "text": "LOWER THIRD"}],
    )
    return {"assets": {"a1": a1, "a2": build_media_index_entry(30000, words=[{"text": "hi", "start_ms": 5003, "end_ms": 5300}])}}


@pytest.fixture
def plane():
    cp = ControlPlane(default_tool_registry(), secret=SECRET, timeout_classes=FAST_TIMEOUTS, clock=lambda: 1_700_000_000.0)
    editor = Principal("alice", "acme", frozenset({"timeline:write", "media:read"}))
    s = cp.open_session(editor, "session_anchor")
    cp.ingest_artifact(s, "asset_91", "timeline", make_timeline().to_dict())
    cp.ingest_artifact(s, "idx_1", "media_index", _index())
    return cp, s


def _edit(cp, s, ops, *, key="p1", verify=("render_probe",)):
    env = parse_envelope(single_call_envelope(key, "timeline.apply_edit@3",
                                              {"timeline_id": "asset_91", "media_index_id": "idx_1", "operations": ops},
                                              timeout_class="standard_media_edit", verify=verify))
    return cp.execute_call(s, env.calls[0], plan_id=env.plan_id)


WORD_START = {"by": "anchor", "anchor": "word_start", "ref": "hello", "near_ms": 11000, "window_ms": 1500}
SHOT = {"by": "anchor", "anchor": "shot_boundary", "ref": None, "near_ms": 27500, "window_ms": 1500}


# ------------------------------------------------------------------ anchors
def test_anchors_are_deterministic_frame_snapped_and_typed():
    idx = detect_anchors(_index())
    again = detect_anchors(copy.deepcopy({"assets": dict(reversed(list(_index()["assets"].items())))}))
    assert [a.to_dict() for a in idx.anchors("a1")] == [a.to_dict() for a in again.anchors("a1")]
    kinds = {a.kind for a in idx.anchors("a1")}
    assert kinds == set(ANCHOR_KINDS)
    for a in idx.anchors("a1"):
        assert a.t_ms == frame_time(a.frame, FPS) and abs(a.t_ms - a.raw_ms) <= 20  # half a 40 ms frame
        assert a.anchor_id.startswith(f"a1:{a.kind}:{a.t_ms}")
    hello = idx.nearest("a1", 12000, 100, "word_start", "HELLO")
    assert hello is not None and hello.t_ms == 12000 and hello.raw_ms == 12010 and hello.frame == 300
    assert idx.anchors("a2")[0].frame is None and idx.anchors("a2")[0].t_ms == 5003  # no frame rate: sidecar time


def test_colliding_anchors_get_suffixed_ids():
    e = build_media_index_entry(10000, frame_rate=FPS, words=[{"text": "a", "start_ms": 100, "end_ms": 395},
                                                              {"text": "b", "start_ms": 396, "end_ms": 410}])
    ids = [a.anchor_id for a in detect_anchors({"assets": {"x": e}}).anchors("x") if a.kind == "word_end"]
    assert ids == ["x:word_end:400", "x:word_end:400.1"]


def test_media_index_validation():
    good = _index()
    assert validate_media_index(good) == []
    bad = copy.deepcopy(good)
    bad["assets"]["a1"]["words"][0]["end_ms"] = 99999
    assert any("words[0]" in e for e in validate_media_index(bad))
    bad = copy.deepcopy(good)
    bad["assets"]["a1"]["frame_rate"] = [1000, 1]
    assert any("frame_rate" in e for e in validate_media_index(bad))
    assert validate_media_index({"assets": {"a1": {"duration_ms": 10, "extra": 1}}})
    with pytest.raises(ValueError):
        detect_anchors(bad)
    assert frame_of(frame_time(299, (30000, 1001)), (30000, 1001)) == 299


# --------------------------------------------------------------- resolution
def test_every_reference_form_resolves():
    idx = detect_anchors(_index())
    r = resolve_time_ref(idx, "a1", WORD_START)
    assert (r.by, r.t_ms, r.frame, r.anchor_kind, r.requested_ms, r.delta_ms) == ("anchor", 12000, 300, "word_start", 11000, 1000)
    r2 = resolve_time_ref(idx, "a1", {"by": "anchor_id", "anchor_id": r.anchor_id})
    assert r2.t_ms == 12000 and r2.anchor_id == r.anchor_id
    snap = resolve_time_ref(idx, "a1", {"by": "snap", "near_ms": 30990, "tolerance_ms": 200, "fallback": "reject"})
    assert snap.anchor_kind == "silence_end" and snap.t_ms == 31000
    tie = resolve_time_ref(idx, "a1", {"by": "anchor", "anchor": "beat", "ref": None, "near_ms": 10250, "window_ms": 300})
    assert tie.t_ms == 10000  # equidistant beats: the earlier wins
    free = resolve_time_ref(idx, "a1", {"by": "snap", "near_ms": 50013, "tolerance_ms": 100, "fallback": "frame"})
    assert free.anchor_id is None and free.t_ms == 50000 and free.frame == 1250
    frame = resolve_time_ref(idx, "a1", {"by": "frame", "t_ms": 734})
    assert (frame.t_ms, frame.frame, frame.delta_ms) == (720, 18, -14)
    assert resolve_time_ref(None, "a1", {"by": "frame", "t_ms": 734}).t_ms == 734  # no index: exact ms


def test_unresolvable_references_never_quote_text():
    idx = detect_anchors(_index())
    cases = [
        ({"by": "anchor", "anchor": "word_end", "ref": SECRET_WORD + "x", "near_ms": 40500, "window_ms": 1000}, "matching"),
        ({"by": "anchor", "anchor": "sfx_onset", "ref": None, "near_ms": 1000, "window_ms": 1000}, "no sfx_onset"),
        ({"by": "snap", "near_ms": 55000, "tolerance_ms": 100, "fallback": "reject"}, "no anchor within"),
        ({"by": "anchor_id", "anchor_id": "a2:word_start:5003"}, "of this asset"),
        ({"by": "anchor", "anchor": "beat", "ref": None, "near_ms": 1, "window_ms": 10001}, "maximum"),
    ]
    for ref, msg in cases:
        with pytest.raises(AnchorError, match=msg) as exc:
            resolve_time_ref(idx, "a1", ref)
        assert SECRET_WORD not in str(exc.value)
    with pytest.raises(AnchorError, match="media index"):
        resolve_time_ref(None, "a1", WORD_START)
    with pytest.raises(AnchorError, match="not in the media index"):
        resolve_time_ref(idx, "a9", WORD_START)


def test_pure_anchored_edit_matches_the_plain_edit():
    tl, idx = make_timeline(), detect_anchors(_index())
    ops = [{"op": "trim_at", "clip_id": "c_17", "start": WORD_START, "end": SHOT},
           {"op": "transition", "after_clip_id": "c_17", "kind": "dissolve", "duration_ms": 400}]
    new, h, resolved = apply_anchored_operations(tl, ops, idx)
    ref, ref_h = apply_operations(tl, [{"op": "trim", "clip_id": "c_17", "start_ms": 12000, "end_ms": 26800}, ops[1]])
    assert h == ref_h and new == ref
    assert [(r["field"], r["t_ms"]) for r in resolved] == [("start", 12000), ("end", 26800)]
    # insert_at uses the inserted asset's anchors, and a later trim_at of the new clip resolves on it too
    ops2 = [{"op": "insert_at", "clip_id": "c_new", "asset_id": "a2", "after_clip_id": "c_18",
             "start": {"by": "anchor", "anchor": "word_start", "ref": "hi", "near_ms": 5000, "window_ms": 500},
             "end": {"by": "frame", "t_ms": 9000}}]
    new2, _, res2 = apply_anchored_operations(tl, ops2, idx)
    assert new2.clip("c_new").start_ms == 5003 and res2[0]["anchor_kind"] == "word_start"


# ------------------------------------------------------------- end to end
def test_apply_edit_v3_resolves_verifies_and_reports_frames(plane):
    cp, s = plane
    cp.delegate(s, "idx_1")  # the user vouches for this index version: the timeline keeps verified trust
    out = _edit(cp, s, [{"op": "trim_at", "clip_id": "c_17", "start": WORD_START, "end": SHOT}])
    assert out.receipt.ok and out.succeeded, [v.to_dict() for v in out.verifications]
    assert [v.probe for v in out.verifications] == ["timeline_schema", "anchor_snap", "render_probe"]
    snap = next(v for v in out.verifications if v.probe == "anchor_snap")
    assert snap.evidence["references"] == 2 and snap.evidence["anchored"] == 2 and snap.evidence["report_matches"]
    res = out.receipt.output["resolved"]
    assert [(r["anchor_kind"], r["t_ms"], r["frame"]) for r in res] == [("word_start", 12000, 300), ("shot_boundary", 26800, 670)]
    tl = Timeline.from_dict(cp.store.get(s.tenant_id, cp.artifacts(s)["asset_91"].hash)[1])
    assert (tl.clip("c_17").start_ms, tl.clip("c_17").end_ms) == (12000, 26800)
    assert out.receipt.trust == Trust.TOOL_VERIFIED.value


def test_an_untrusted_index_lowers_the_timeline_trust(plane):
    cp, s = plane
    out = _edit(cp, s, [{"op": "trim_at", "clip_id": "c_17", "start": WORD_START, "end": SHOT}])
    assert out.succeeded
    assert out.receipt.trust == Trust.UNTRUSTED.value  # trust only goes down (§9 rule 3)
    assert cp.artifacts(s)["asset_91"].trust == Trust.UNTRUSTED.value


def test_unresolvable_references_are_rejected_before_execution(plane):
    cp, s = plane
    bad = {"by": "anchor", "anchor": "word_end", "ref": SECRET_WORD + "x", "near_ms": 40500, "window_ms": 1000}
    out = _edit(cp, s, [{"op": "trim_at", "clip_id": "c_17", "start": WORD_START, "end": bad}], key="p_bad")
    assert not out.receipt.ok and out.receipt.error_class == ErrorClass.PRECONDITION_FAILED.value
    assert "withheld" in out.receipt.error_message  # the index is untrusted: no details at all
    cp.delegate(s, "idx_1")
    out = _edit(cp, s, [{"op": "trim_at", "clip_id": "c_17", "start": WORD_START, "end": bad}], key="p_bad2")
    assert "no word_end anchor matching the requested ref within 1000 ms" in out.receipt.error_message
    assert SECRET_WORD not in out.receipt.error_message
    out = _edit(cp, s, [{"op": "trim_at", "clip_id": "c_17", "start": SHOT, "end": WORD_START}], key="p_order")
    assert out.receipt.error_class == ErrorClass.PRECONDITION_FAILED.value  # end before start, as in version 2


def test_version_2_is_unchanged_and_ignores_anchors(plane):
    cp, s = plane
    v2 = apply_edit_tool()
    assert "media_index_id" not in v2.argument_schema["properties"] and v2.default_verifiers == ("timeline_schema",)
    env = parse_envelope(single_call_envelope("p2", "timeline.apply_edit@2", {"timeline_id": "asset_91", "operations": [
        {"op": "trim", "clip_id": "c_17", "start_ms": 12400, "end_ms": 26800}]}, timeout_class="standard_media_edit"))
    out = cp.execute_call(s, env.calls[0], plan_id=env.plan_id)
    assert out.succeeded and out.receipt.trust == Trust.TOOL_VERIFIED.value  # no index read: user trust kept
    v3 = anchored_edit_tool()
    assert v3.action_class == "reversible_local" and set(v3.reads) == {"timeline_id", "media_index_id"}
    # plain version-2 operations work unchanged through version 3, with or without a media index
    out = _edit(cp, s, [{"op": "trim", "clip_id": "c_17", "start_ms": 12000, "end_ms": 26000}], key="p3")
    assert out.succeeded and out.receipt.output["resolved"] == []


def test_anchor_snap_catches_a_lying_or_drifting_tool(plane):
    cp, s = plane
    cp.delegate(s, "idx_1")
    args = {"timeline_id": "asset_91", "media_index_id": "idx_1",
            "operations": [{"op": "trim_at", "clip_id": "c_17", "start": WORD_START, "end": SHOT}]}
    out = _edit(cp, s, args["operations"])
    reg = default_verifier_registry()
    before = make_timeline().to_dict()
    after = cp.store.get(s.tenant_id, cp.artifacts(s)["asset_91"].hash)[1]
    ctx = VerificationContext(receipt=out.receipt, spec=anchored_edit_tool(), arguments=args,
                              inputs={"asset_91": before, "idx_1": _index()},
                              input_kinds={"asset_91": "timeline", "idx_1": "media_index"},
                              outputs={"asset_91": after}, output_kinds={"asset_91": "timeline"},
                              output_data=dict(out.receipt.output))
    ok, _ = reg.get("anchor_snap").fn(ctx)
    assert ok
    lying = copy.deepcopy(dict(out.receipt.output))
    lying["resolved"][0]["t_ms"] = 12400
    ok, ev = reg.get("anchor_snap").fn(dataclasses.replace(ctx, output_data=lying))
    assert not ok and not ev["report_matches"]
    drift = copy.deepcopy(after)
    next(c for c in drift["clips"] if c["clip_id"] == "c_17")["start_ms"] = 12040  # one frame late
    ok, ev = reg.get("anchor_snap").fn(dataclasses.replace(ctx, outputs={"asset_91": drift}))
    assert not ok and any("committed clip" in i for i in ev["issues"])
    ok, _ = reg.get("timeline_schema").fn(dataclasses.replace(ctx, outputs={"asset_91": drift}))
    assert not ok  # the replay of the resolved batch catches it too
    ok, ev = reg.get("anchor_snap").fn(dataclasses.replace(ctx, spec=apply_edit_tool()))
    assert not ok and "not an anchored edit" in ev["reason"]  # fail-closed outside version 3


# --------------------------------------------------------- reference sidecars
def test_reference_detectors_find_cuts_silences_and_beats():
    rng = np.random.default_rng(0)
    frames = np.concatenate([np.full((10, 8, 8, 3), 40.0), np.full((10, 8, 8, 3), 210.0)]) + rng.normal(0, 3, (20, 8, 8, 3))
    times = [i * 40 for i in range(20)]
    assert detect_shot_boundaries(frames, times) == [{"t_ms": 400, "transition": "hard_cut"}]
    sr = 16000
    t = np.arange(sr * 3) / sr
    wave = 0.5 * np.sin(2 * np.pi * 440 * t)
    wave[sr: 2 * sr] = 0.0
    (sil,) = detect_silences(wave, sr)
    assert abs(sil["start_ms"] - 1000) <= 10 and abs(sil["end_ms"] - 2000) <= 10
    clicks = np.zeros(sr * 4)
    for k in range(8):
        clicks[k * sr // 2: k * sr // 2 + 80] = 1.0
    beats = detect_beats(clicks, sr, beats_per_bar=4)
    assert [round(b["t_ms"] / 500) for b in beats] == list(range(8)) and all(abs(b["t_ms"] % 500) <= 20 for b in beats)
    assert sum(b["downbeat"] for b in beats) == 2
    entry = analyze_media(4000, frames=frames, frame_times_ms=times, frame_rate=FPS, wave=clicks, sample_rate=sr, beats_per_bar=4,
                          words=words_from_segments([{"text": "go", "start_ms": 100, "end_ms": 300, "kind": "word"},
                                                     {"text": "whole sentence", "start_ms": 0, "end_ms": 4000,
                                                      "kind": "transcript"}]))
    idx = detect_anchors({"assets": {"clip": entry}})
    assert {a.kind for a in idx.anchors("clip")} >= {"shot_boundary", "beat", "downbeat", "word_start", "word_end"}
    assert len(entry["words"]) == 1  # segment-level transcripts carry no word boundaries


def test_frame_snaps_near_the_asset_end_share_the_anchor_convention():
    """A length that is not a whole number of frames (10025 ms at 30 fps): anchors, free cuts and snap fallbacks all
    clamp the boundary past the end to duration_ms, so the edit stays inside the asset."""
    from m63_omni.agent import Clip

    rate, dur = (30, 1), 10_025
    entry = build_media_index_entry(dur, frame_rate=rate, words=[{"text": "end", "start_ms": 9900, "end_ms": dur}])
    idx = detect_anchors({"assets": {"e": entry}})
    we = next(a for a in idx.anchors("e") if a.kind == "word_end")
    assert (we.t_ms, we.frame) == (dur, 301) and frame_time(301, rate) > dur
    for ref in ({"by": "frame", "t_ms": 10_024},
                {"by": "snap", "near_ms": 10_024, "tolerance_ms": 0, "fallback": "frame"}):
        r = resolve_time_ref(idx, "e", ref)
        assert (r.t_ms, r.frame) == (dur, 301)
        assert r.t_ms == min(frame_time(r.frame, rate), dur)  # the anchor_snap verifier's frame check
    assert idx.snap("e", 5_010) == (frame_time(150, rate), 150)  # away from the end nothing changes
    tl = Timeline("t", (Clip("c", "e", 0, 5000),), (), {"e": dur})
    new, _, resolved = apply_anchored_operations(tl, [{"op": "trim_at", "clip_id": "c", "start": {"by": "frame", "t_ms": 0},
                                                       "end": {"by": "frame", "t_ms": 10_024}}], idx)
    assert new.clip("c").end_ms == dur and resolved[1]["frame"] == 301
