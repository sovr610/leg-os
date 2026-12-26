"""EditGround: anchor resolution, frame snapping, point and span scoring, the anchored-vs-raw contract."""

import json

import pytest

from m63_omni.eval import editground as eg

SC = eg.Sidecars((eg.Word("hello", 1.0, 1.4), eg.Word("Thanks,", 2.0, 2.52), eg.Word("thanks", 5.0, 5.5)),
                 shots=(3.0, 6.0), beats=(0.5, 1.0, 1.5, 2.0), downbeats=(0.52, 2.52), silences=((2.6, 2.9),),
                 sfx=(("door_slam", 4.04), ("clap", 4.5)))


def test_anchor_resolution_per_type_window_and_ties():
    r = eg.resolve_anchor
    assert r({"anchor": "word_end", "ref": "thanks", "near_s": 3.0}, SC, 25) == pytest.approx(2.52)
    assert r({"anchor": "word_end", "ref": "THANKS", "near_s": 4.4}, SC, 25) == pytest.approx(5.52)  # nearest match
    assert r({"anchor": "word_start", "ref": "hello", "near_s": 1.2}, SC, 25) == 1.0
    assert r({"anchor": "shot_boundary", "near_s": 4.4}, SC, 25) == 3.0  # 1.4 s away, inside the default 1.5 s window
    assert r({"anchor": "shot_boundary", "near_s": 4.5, "window_s": 1.4}, SC, 25) is None
    assert r({"anchor": "beat", "near_s": 1.25}, SC, 25) == 1.0  # tie between 1.0 and 1.5 -> earlier
    assert r({"anchor": "downbeat", "near_s": 2.4}, SC, 25) == 2.52
    assert r({"anchor": "silence_start", "near_s": 2.0}, SC, 25) == 2.6
    assert r({"anchor": "sfx_onset", "ref": "clap", "near_s": 4.0}, SC, 25) == 4.52  # 4.5 s: half a frame, rounds up
    assert r({"anchor": "sfx_onset", "ref": "door_slam", "near_s": 4.4}, SC, 25) == 4.04
    assert eg.snap_to_frame(4.5, 25) == 4.52 and eg.snap_to_frame(4.49, 25) == 4.48 and eg.snap_to_frame(1 / 24, 24) == 1 / 24
    with pytest.raises(eg.EditGroundError, match="anchor type"):
        r({"anchor": "vibe", "near_s": 1.0}, SC, 25)
    with pytest.raises(eg.EditGroundError, match="near_s"):
        r({"anchor": "beat"}, SC, 25)
    with pytest.raises(eg.EditGroundError, match="window_s"):
        r({"anchor": "beat", "near_s": 1.0, "window_s": 0}, SC, 25)


def test_point_and_span_scoring_and_summary():
    items = [eg.EGItem("p0", 25.0, 2.52, gold_anchor="word_end", sidecars=SC, split="ev1"),
             eg.EGItem("p1", 25.0, 3.0, gold_anchor="shot_boundary", sidecars=SC, split="ev2"),
             eg.EGItem("p2", 25.0, 1.0, gold_anchor="word_start", sidecars=SC),
             eg.EGItem("p3", 25.0, 2.0, sidecars=SC),
             eg.EGItem("s0", 25.0, gold_span_s=(1.0, 2.52), sidecars=SC)]
    preds = {"p0": eg.EGPrediction("p0", at={"anchor": "word_end", "ref": "thanks", "near_s": 3.4}),
             "p1": eg.EGPrediction("p1", at={"anchor": "beat", "near_s": 3.0, "window_s": 0.5}),  # wrong type, nothing in window
             "p2": eg.EGPrediction("p2", t_s=1.03),  # raw time, snaps to 1.04: one frame off
             "s0": eg.EGPrediction("s0", span=({"anchor": "word_start", "ref": "hello", "near_s": 1.6}, 2.36))}
    res = eg.score_editground(items, preds)
    by = {r.id: r for r in res}
    assert by["p0"].within_1_frame and by["p0"].raw_error_s == pytest.approx(0.88) and by["p0"].anchor_correct
    assert not by["p1"].resolved and not by["p1"].within_1_frame and by["p1"].anchor_correct is False
    assert by["p2"].within_1_frame and by["p2"].post_snap_error_frames == pytest.approx(1.0) and by["p2"].anchor_type == "free"
    assert by["p3"].missing and not by["p3"].within_1_frame
    assert by["s0"].resolved and by["s0"].tiou == pytest.approx((2.36 - 1.0) / 1.52, abs=1e-6)
    s = eg.summarize(res)
    assert s["points"] == 4 and s["spans"] == 1 and s["missing"] == 1
    assert s["pct_within_1_frame"] == 0.5 and s["anchor_type_accuracy"] == pytest.approx(1 / 3)
    assert s["unresolved_rate"] == pytest.approx(1 / 3) and not s["release_target_met"]
    assert s["within_1_frame_by_split"]["ev1"] == 1.0 and s["R@0.7"] == 1.0
    bad_kind = eg.score_editground(items[-1:], {"s0": eg.EGPrediction("s0", t_s=1.0)})[0]  # a model error, not an abort
    assert bad_kind.malformed and bad_kind.tiou == 0.0 and "span" in bad_kind.reason
    with pytest.raises(eg.EditGroundError, match="exactly one"):
        eg.EGItem("x", 25.0)
    with pytest.raises(eg.EditGroundError, match="exactly one"):
        eg.EGPrediction("x", t_s=1.0, at={"anchor": "beat", "near_s": 1.0})
    with pytest.raises(eg.EditGroundError, match="duplicate"):
        eg.score_editground(items[:1] * 2, preds)
    eg.self_test()


def test_anchors_turn_second_level_model_error_into_frame_accuracy():
    """The research's contract (E_multimodal F4): with ~0.4 s raw model error, anchored references still
    land within ±1 frame almost always, raw timestamps almost never."""
    items = eg.synthetic_items(70, seed=1)
    anchored = eg.summarize(eg.score_editground(items, eg.simulate_predictions(items, raw_sigma_s=0.4, seed=1)))
    raw = eg.summarize(eg.score_editground(items, eg.simulate_predictions(items, raw_sigma_s=0.4, anchored=False, seed=1)))
    assert anchored["pct_within_1_frame"] >= 0.8 > 0.2 >= raw["pct_within_1_frame"]
    assert abs(anchored["raw_error_s"]["mean"] - raw["raw_error_s"]["mean"]) < 0.1  # same model error before snapping
    wrong = eg.summarize(eg.score_editground(items, eg.simulate_predictions(items, anchor_accuracy=0.0, seed=1)))
    assert wrong["anchor_type_accuracy"] == 0.0 and wrong["pct_within_1_frame"] < anchored["pct_within_1_frame"]


def test_files_round_trip(tmp_path):
    items = eg.synthetic_items(5)
    (tmp_path / "items.jsonl").write_text("".join(json.dumps(eg.item_to_dict(i)) + "\n" for i in items))
    preds = eg.simulate_predictions(items)
    (tmp_path / "preds.jsonl").write_text("".join(json.dumps({"id": p.id, "at": p.at}) + "\n" for p in preds.values()))
    assert eg.load_items(tmp_path / "items.jsonl") == items
    assert eg.load_predictions(tmp_path / "preds.jsonl") == preds
    with pytest.raises(eg.EditGroundError, match="not found"):
        eg.load_items(tmp_path / "nope.jsonl")
