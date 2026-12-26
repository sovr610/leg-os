"""EditGround: a malformed model prediction scores as a failure; it never aborts the eval (or the parity gate)."""

import json
import math

import pytest

from m63_omni.eval import editground as eg

SC = eg.Sidecars((eg.Word("hello", 1.0, 1.4), eg.Word("thanks", 2.0, 2.52)), shots=(3.0,), beats=(0.5, 1.0))


def _items():
    return [eg.EGItem("p0", 25.0, 2.52, gold_anchor="word_end", sidecars=SC),
            eg.EGItem("p1", 25.0, 3.0, gold_anchor="shot_boundary", sidecars=SC),
            eg.EGItem("p2", 25.0, 1.0, sidecars=SC),
            eg.EGItem("s0", 25.0, gold_span_s=(1.0, 2.52), sidecars=SC),
            eg.EGItem("s1", 25.0, gold_span_s=(1.0, 2.52), sidecars=SC)]


def test_malformed_predictions_fail_instead_of_aborting():
    items = _items()
    preds = {"p0": eg.EGPrediction("p0", at={"anchor": "scene_change", "near_s": 2.5}),  # hallucinated anchor type
             "p1": eg.EGPrediction("p1", at={"anchor": "shot_boundary"}),  # near_s dropped
             "p2": eg.EGPrediction("p2", span=(1.0, 2.0)),  # a span for a point item
             "s0": eg.EGPrediction("s0", t_s=1.0),  # a point for a span item
             "s1": eg.EGPrediction("s1", span=(1.0, "the end"))}
    res = {r.id: r for r in eg.score_editground(items, preds)}
    assert all(r.malformed and not r.resolved and not r.within_1_frame and not r.within_tolerance for r in res.values())
    assert "unknown anchor type 'scene_change'" in res["p0"].reason and "near_s" in res["p1"].reason
    assert res["p0"].anchor_correct is False and res["p1"].anchor_correct is False  # a wrong anchor choice
    assert res["p2"].anchor_correct is None and res["p2"].anchor_type == eg.MALFORMED  # no gold anchor to judge
    assert res["s0"].tiou == 0.0 and res["s1"].raw_tiou == 0.0 and "span" in res["s0"].reason
    s = eg.summarize(list(res.values()))
    assert s["malformed"] == 5 and s["missing"] == 0 and s["pct_within_1_frame"] == 0.0
    assert s["anchor_type_accuracy"] == 0.0 and s["unresolved_rate"] == 1.0 and s["mIoU"] == 0.0
    assert s["within_1_frame_by_anchor"] == {eg.MALFORMED: 0.0}


@pytest.mark.parametrize("pred", [
    {"at": {"anchor": "beat", "near_s": 1.0, "window_s": 0}},
    {"at": {"anchor": "beat", "near_s": math.nan}},
    {"at": {"anchor": "beat", "near_s": True}},
    {"at": "beat at 1 s"},
    {"t_s": math.inf},
])
def test_each_kind_of_bad_point_prediction_is_malformed(pred):
    item = eg.EGItem("p", 25.0, 1.0, gold_anchor="beat", sidecars=SC)
    (r,) = eg.score_editground([item], {"p": eg.EGPrediction("p", **pred)})
    assert r.malformed and r.anchor_correct is False and r.raw_error_s is None


def test_good_predictions_beside_malformed_ones_still_score_and_gold_errors_still_raise():
    items = _items()[:2]
    preds = {"p0": eg.EGPrediction("p0", at={"anchor": "word_end", "ref": "thanks", "near_s": 2.9}),
             "p1": eg.EGPrediction("p1", at={"anchor": "vibe", "near_s": 3.0})}
    res = eg.score_editground(items, preds)
    assert res[0].within_1_frame and not res[0].malformed and res[1].malformed
    assert eg.summarize(res)["pct_within_1_frame"] == 0.5
    with pytest.raises(eg.EditGroundError, match="gold anchor"):
        eg.EGItem("x", 25.0, 1.0, gold_anchor="scene_change")
    with pytest.raises(eg.EditGroundError, match="duplicate"):
        eg.score_editground(items * 2, preds)


def test_prediction_rows_that_do_not_parse_load_as_malformed(tmp_path):
    items = _items()
    rows = [{"id": "p0", "at": {"anchor": "word_end", "ref": "thanks", "near_s": 2.9}},
            {"id": "p1", "t_s": 3.0, "at": {"anchor": "shot_boundary", "near_s": 3.0}},  # two answers
            {"id": "p2", "t_s": "soon"},
            {"id": "s0", "span": [1.0]},
            {"id": "s1"}]  # no answer at all
    path = tmp_path / "preds.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    preds = eg.load_predictions(path)
    assert not preds["p0"].malformed and all(preds[i].malformed for i in ("p1", "p2", "s0", "s1"))
    s = eg.summarize(eg.score_editground(items, preds))
    assert s["malformed"] == 4 and s["pct_within_1_frame"] == pytest.approx(1 / 3)
    path.write_text('{"t_s": 1.0}\n')
    with pytest.raises(eg.EditGroundError, match="needs an id"):
        eg.load_predictions(path)
