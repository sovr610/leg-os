"""EditGround: instruction-specified edit-point localisation, scored before and after anchor resolution.

Track E (``docs/research/2026-12/E_multimodal.md`` F4, §4.4) found that the best
open models localise moments to about 1-2 s (mIoU ~0.55), more than an order of
magnitude looser than a ±1-frame cut (33-42 ms). The proposed timing contract has
the model emit an **anchored** reference — ``{"anchor": "word_end", "ref":
"thanks", "near_s": 734.2, "window_s": 1.5}`` — that deterministic sidecars
(aligner words, shot list, beat grid, silences, sound events) resolve to an
exact time inside the window, snapped to the frame grid; raw ``t_s`` stays for
free cuts. EditGround measures both halves:

* (a) **anchor-type accuracy** — the model chose the anchor type of the gold edit
  point;
* (b) **raw error** (s) — the model's own time (``near_s`` or ``t_s``) against
  the gold time;
* (c) **post-snap error** (frames) and the share **within ±1 frame** after
  resolution and snapping (release target ≥95%, a [D] proposal);
* for span items (``"gold": {"span_s": [s, e]}``), temporal IoU, mIoU and
  R@{0.3, 0.5, 0.7}.

An anchor with no candidate in its window is *unresolved*: the control plane
would reject it, so it never counts as within ±1 frame or within tolerance (its
post-snap error is still reported from the snapped ``near_s``).

A *malformed* prediction (an anchor type outside :data:`ANCHOR_TYPES`, a missing or
non-finite ``near_s``, ``window_s <= 0``, a non-finite ``t_s``, a span for a point
item or the reverse, a prediction row that does not parse) comes from the model
under test, so it scores as a failure rather than aborting the eval: unresolved,
not within ±1 frame or tolerance, a wrong anchor choice where the item has a gold
anchor, tIoU 0 for spans; :func:`summarize` counts them. A *missing* prediction
fails too: not within ±1 frame or tolerance, a wrong anchor choice where the item
has a gold anchor, tIoU 0 for spans. Malformed *items* (gold data) still raise
:class:`EditGroundError`.

Local file formats (JSONL; the in-house set is ≥1,000 points on licensed
footage, split by source event, and is not bundled):

* items: ``{"id", "fps", "gold": {"t_s": x} | {"span_s": [s, e]}, "gold_anchor":
  type?, "instruction"?, "split"?, "sidecars": {"words": [{"text", "start_s",
  "end_s"}], "shots": [t], "beats": [t], "downbeats": [t], "silences": [[s, e]],
  "sfx": [{"label", "onset_s"}]}}``;
* predictions: ``{"id", "at": {anchor reference}}``, ``{"id", "t_s": x}``, or
  ``{"id", "span": [endpoint, endpoint]}`` where an endpoint is a number or an
  anchor reference.
"""

from __future__ import annotations

import json
import math
import random
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

__all__ = [
    "ANCHOR_TYPES", "FREE", "MALFORMED", "RELEASE_TARGET_WITHIN_1_FRAME", "EditGroundError", "Word", "Sidecars", "EGItem",
    "EGPrediction", "EGResult", "snap_to_frame", "resolve_anchor", "temporal_iou", "score_editground", "summarize",
    "load_items", "load_predictions", "synthetic_items", "simulate_predictions", "item_to_dict", "self_test",
]

ANCHOR_TYPES = ("word_start", "word_end", "shot_boundary", "beat", "downbeat", "silence_start", "sfx_onset")
FREE = "free"
MALFORMED = "malformed"  # anchor_type of a point prediction that could not be scored
DEFAULT_WINDOW_S = 1.5
RELEASE_TARGET_WITHIN_1_FRAME = 0.95  # E_multimodal §4.4 [D target]
_EPS = 1e-9


class EditGroundError(ValueError):
    pass


@dataclass(frozen=True)
class Word:
    text: str
    start_s: float
    end_s: float


@dataclass(frozen=True)
class Sidecars:
    words: tuple[Word, ...] = ()
    shots: tuple[float, ...] = ()
    beats: tuple[float, ...] = ()
    downbeats: tuple[float, ...] = ()
    silences: tuple[tuple[float, float], ...] = ()
    sfx: tuple[tuple[str, float], ...] = ()  # (label, onset_s)

    @classmethod
    def from_dict(cls, d: Optional[Mapping[str, Any]]) -> "Sidecars":
        d = d or {}
        return cls(tuple(Word(str(w["text"]), float(w["start_s"]), float(w["end_s"])) for w in d.get("words", ())),
                   tuple(float(t) for t in d.get("shots", ())), tuple(float(t) for t in d.get("beats", ())),
                   tuple(float(t) for t in d.get("downbeats", ())),
                   tuple((float(s), float(e)) for s, e in d.get("silences", ())),
                   tuple((str(x["label"]), float(x["onset_s"])) for x in d.get("sfx", ())))

    def to_dict(self) -> dict[str, Any]:
        return {"words": [{"text": w.text, "start_s": w.start_s, "end_s": w.end_s} for w in self.words],
                "shots": list(self.shots), "beats": list(self.beats), "downbeats": list(self.downbeats),
                "silences": [list(s) for s in self.silences], "sfx": [{"label": a, "onset_s": t} for a, t in self.sfx]}


@dataclass(frozen=True)
class EGItem:
    id: str
    fps: float
    gold_t_s: Optional[float] = None
    gold_span_s: Optional[tuple[float, float]] = None
    gold_anchor: Optional[str] = None
    sidecars: Sidecars = field(default_factory=Sidecars)
    instruction: str = ""
    split: str = ""

    def __post_init__(self) -> None:
        if not self.fps > 0:
            raise EditGroundError(f"item {self.id}: fps must be > 0")
        if (self.gold_t_s is None) == (self.gold_span_s is None):
            raise EditGroundError(f"item {self.id}: give exactly one of gold t_s or span_s")
        if self.gold_span_s is not None and not self.gold_span_s[1] > self.gold_span_s[0]:
            raise EditGroundError(f"item {self.id}: gold span must have end > start")
        if self.gold_anchor is not None and self.gold_anchor not in ANCHOR_TYPES + (FREE,):
            raise EditGroundError(f"item {self.id}: unknown gold anchor {self.gold_anchor!r}")

    @property
    def is_span(self) -> bool:
        return self.gold_span_s is not None


Endpoint = Any  # float (raw seconds) or an anchor-reference mapping


@dataclass(frozen=True)
class EGPrediction:
    id: str
    at: Optional[Mapping[str, Any]] = None
    t_s: Optional[float] = None
    span: Optional[tuple[Endpoint, Endpoint]] = None
    malformed: str = ""  # why a prediction row could not be read (set by load_predictions; scores as a failure)

    def __post_init__(self) -> None:
        if not self.malformed and sum(x is not None for x in (self.at, self.t_s, self.span)) != 1:
            raise EditGroundError(f"prediction {self.id}: give exactly one of at, t_s or span")

    @property
    def anchor_type(self) -> str:
        if self.malformed or (self.at is not None and not isinstance(self.at, Mapping)):
            return MALFORMED
        return str(self.at.get("anchor")) if self.at is not None else FREE


@dataclass(frozen=True)
class EGResult:
    id: str
    is_span: bool
    missing: bool = False
    anchor_type: Optional[str] = None
    anchor_correct: Optional[bool] = None
    resolved: bool = False
    raw_error_s: Optional[float] = None
    post_snap_error_frames: Optional[float] = None
    within_1_frame: bool = False
    within_tolerance: bool = False
    tiou: Optional[float] = None
    raw_tiou: Optional[float] = None
    split: str = ""
    malformed: bool = False  # the prediction could not be scored (counted as a failure)
    reason: str = ""


def snap_to_frame(t_s: float, fps: float) -> float:
    """Nearest frame time; an exact half frame rounds up (not to even)."""
    return math.floor(t_s * fps + 0.5 + 1e-9) / fps


def _norm(s: str) -> str:
    return re.sub(r"[^\w']", "", s.lower())


def _check_ref(at: Mapping[str, Any]) -> tuple[str, float, float, Optional[str]]:
    anchor = at.get("anchor")
    if anchor not in ANCHOR_TYPES:
        raise EditGroundError(f"unknown anchor type {anchor!r}; expected one of {ANCHOR_TYPES}")
    near = at.get("near_s")
    if not isinstance(near, (int, float)) or isinstance(near, bool) or not math.isfinite(near):
        raise EditGroundError("an anchor reference needs a finite near_s")
    window = at.get("window_s", DEFAULT_WINDOW_S)
    if not isinstance(window, (int, float)) or not window > 0:
        raise EditGroundError("window_s must be > 0")
    ref = at.get("ref")
    return anchor, float(near), float(window), None if ref is None else str(ref)


def resolve_anchor(at: Mapping[str, Any], sidecars: Sidecars, fps: float) -> Optional[float]:
    """Resolve an anchored reference to the nearest matching sidecar event inside its window, snapped to a frame.

    Words match ``ref`` after lower-casing and dropping punctuation; sound events match
    their label; ties go to the earlier event. ``None`` when nothing qualifies.
    """
    anchor, near, window, ref = _check_ref(at)
    sc = sidecars
    if anchor in ("word_start", "word_end"):
        words = [w for w in sc.words if ref is None or _norm(w.text) == _norm(ref)]
        cands = [w.start_s if anchor == "word_start" else w.end_s for w in words]
    elif anchor == "shot_boundary":
        cands = list(sc.shots)
    elif anchor == "beat":
        cands = list(sc.beats)
    elif anchor == "downbeat":
        cands = list(sc.downbeats)
    elif anchor == "silence_start":
        cands = [s for s, _ in sc.silences]
    else:  # sfx_onset
        cands = [t for label, t in sc.sfx if ref is None or _norm(label) == _norm(ref)]
    inside = [t for t in cands if abs(t - near) <= window + _EPS]
    if not inside:
        return None
    best = min(inside, key=lambda t: (abs(t - near), t))
    return snap_to_frame(best, fps)


def temporal_iou(a: Sequence[float], b: Sequence[float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def _endpoint(ep: Endpoint, sc: Sidecars, fps: float) -> tuple[Optional[float], float]:
    """(resolved snapped time or None, raw time)."""
    if isinstance(ep, Mapping):
        _, near, _, _ = _check_ref(ep)
        return resolve_anchor(ep, sc, fps), near
    if isinstance(ep, (int, float)) and not isinstance(ep, bool):
        return snap_to_frame(float(ep), fps), float(ep)
    raise EditGroundError(f"a span endpoint must be a number or an anchor reference, got {ep!r}")


def _finite_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _prediction_problem(item: EGItem, pred: EGPrediction) -> str:
    """Why a model prediction cannot be scored against ``item`` (``""`` when it can)."""
    if pred.malformed:
        return pred.malformed
    try:
        if item.is_span:
            if pred.span is None:
                raise EditGroundError(f"item {item.id} is a span item; its prediction needs a span")
            if isinstance(pred.span, (str, bytes)) or not isinstance(pred.span, Sequence) or len(pred.span) != 2:
                raise EditGroundError(f"item {item.id}: a span prediction needs exactly two endpoints")
            for ep in pred.span:
                if isinstance(ep, Mapping):
                    _check_ref(ep)
                elif not _finite_number(ep):
                    raise EditGroundError(f"a span endpoint must be a finite number or an anchor reference, got {ep!r}")
        elif pred.span is not None:
            raise EditGroundError(f"item {item.id} is a point item; its prediction needs at or t_s")
        elif pred.at is not None:
            if not isinstance(pred.at, Mapping):
                raise EditGroundError(f"an anchor reference must be an object, got {pred.at!r}")
            _check_ref(pred.at)
        elif not _finite_number(pred.t_s):
            raise EditGroundError(f"t_s must be a finite number, got {pred.t_s!r}")
    except EditGroundError as e:
        return str(e)
    return ""


def _malformed_result(item: EGItem, reason: str) -> EGResult:
    span = item.is_span
    return EGResult(item.id, span, anchor_type=None if span else MALFORMED,
                    anchor_correct=None if span or item.gold_anchor is None else False,
                    tiou=0.0 if span else None, raw_tiou=0.0 if span else None, split=item.split,
                    malformed=True, reason=reason)


def _score_one(item: EGItem, pred: Optional[EGPrediction], tolerance_s: float) -> EGResult:
    if pred is None:  # a failure, like a malformed prediction: a wrong anchor choice where the item has a gold anchor
        return EGResult(item.id, item.is_span, missing=True, split=item.split,
                        anchor_correct=None if item.is_span or item.gold_anchor is None else False)
    problem = _prediction_problem(item, pred)
    if problem:
        return _malformed_result(item, problem)
    if item.is_span:
        (s, rs), (e, re_) = (_endpoint(x, item.sidecars, item.fps) for x in pred.span)
        gold = item.gold_span_s
        raw = temporal_iou((rs, re_), gold) if re_ > rs else 0.0
        resolved = s is not None and e is not None
        tiou = temporal_iou((s, e), gold) if resolved and e > s else 0.0
        return EGResult(item.id, True, resolved=resolved, tiou=tiou, raw_tiou=raw, split=item.split)
    gold = float(item.gold_t_s)
    if pred.at is not None:
        _, near, _, _ = _check_ref(pred.at)
        r = resolve_anchor(pred.at, item.sidecars, item.fps)
        resolved, raw_t = r is not None, near
        final = r if r is not None else snap_to_frame(near, item.fps)
    else:
        raw_t = float(pred.t_s)
        resolved, final = True, snap_to_frame(raw_t, item.fps)
    frames = abs(final - gold) * item.fps
    anchor_ok = None if item.gold_anchor is None else pred.anchor_type == item.gold_anchor
    return EGResult(item.id, False, anchor_type=pred.anchor_type, anchor_correct=anchor_ok, resolved=resolved,
                    raw_error_s=abs(raw_t - gold), post_snap_error_frames=frames,
                    within_1_frame=resolved and frames <= 1 + 1e-6,
                    within_tolerance=resolved and abs(final - gold) <= tolerance_s + _EPS, split=item.split)


def score_editground(items: Sequence[EGItem], predictions: Mapping[str, EGPrediction], *,
                     tolerance_s: float = 0.5) -> list[EGResult]:
    """Score every item; a missing or malformed prediction fails (never a skip, never an abort)."""
    ids = [i.id for i in items]
    if len(set(ids)) != len(ids):
        raise EditGroundError("duplicate EditGround item IDs")
    return [_score_one(it, predictions.get(it.id), tolerance_s) for it in items]


def _stats(xs: Sequence[float]) -> Optional[dict[str, float]]:
    return {"mean": sum(xs) / len(xs), "median": statistics.median(xs)} if xs else None


def summarize(results: Sequence[EGResult]) -> dict[str, Any]:
    if not results:
        raise EditGroundError("no results")
    pts = [r for r in results if not r.is_span]
    spans = [r for r in results if r.is_span]
    out: dict[str, Any] = {"items": len(results), "points": len(pts), "spans": len(spans),
                           "missing": sum(r.missing for r in results), "malformed": sum(r.malformed for r in results),
                           "release_target_within_1_frame": RELEASE_TARGET_WITHIN_1_FRAME}
    if pts:
        anchored = [r for r in pts if r.anchor_correct is not None]
        out["anchor_type_accuracy"] = sum(bool(r.anchor_correct) for r in anchored) / len(anchored) if anchored else None
        out["raw_error_s"] = _stats([r.raw_error_s for r in pts if r.raw_error_s is not None])
        out["post_snap_error_frames"] = _stats([r.post_snap_error_frames for r in pts if r.post_snap_error_frames is not None])
        out["pct_within_1_frame"] = sum(r.within_1_frame for r in pts) / len(pts)
        out["pct_within_tolerance"] = sum(r.within_tolerance for r in pts) / len(pts)
        answered = [r for r in pts if not r.missing]
        out["unresolved_rate"] = sum(not r.resolved for r in answered) / len(answered) if answered else None
        out["release_target_met"] = out["pct_within_1_frame"] >= RELEASE_TARGET_WITHIN_1_FRAME
        by: dict[str, list[bool]] = {}
        for r in pts:
            by.setdefault(r.anchor_type or "missing", []).append(r.within_1_frame)
        out["within_1_frame_by_anchor"] = {k: sum(v) / len(v) for k, v in sorted(by.items())}
        splits: dict[str, list[bool]] = {}
        for r in pts:
            splits.setdefault(r.split or "all", []).append(r.within_1_frame)
        out["within_1_frame_by_split"] = {k: sum(v) / len(v) for k, v in sorted(splits.items())}
    if spans:
        tious = [r.tiou or 0.0 for r in spans]
        out["mIoU"] = sum(tious) / len(tious)
        out["raw_mIoU"] = sum(r.raw_tiou or 0.0 for r in spans) / len(spans)
        for thr in (0.3, 0.5, 0.7):
            out[f"R@{thr}"] = sum(t >= thr for t in tious) / len(tious)
    return out


# ------------------------------------------------------------------ files
def _item(d: Mapping[str, Any]) -> EGItem:
    gold = d.get("gold") or {}
    span = gold.get("span_s")
    return EGItem(str(d["id"]), float(d["fps"]), None if gold.get("t_s") is None else float(gold["t_s"]),
                  None if span is None else (float(span[0]), float(span[1])), d.get("gold_anchor"),
                  Sidecars.from_dict(d.get("sidecars")), str(d.get("instruction", "")), str(d.get("split", "")))


def item_to_dict(it: EGItem) -> dict[str, Any]:
    gold = {"t_s": it.gold_t_s} if it.gold_t_s is not None else {"span_s": list(it.gold_span_s)}
    return {"id": it.id, "fps": it.fps, "gold": gold, "gold_anchor": it.gold_anchor, "instruction": it.instruction,
            "split": it.split, "sidecars": it.sidecars.to_dict()}


def _rows(path: str | Path, what: str) -> list[dict]:
    p = Path(path)
    if not p.exists():
        raise EditGroundError(f"EditGround {what} file not found: {p} (the in-house set is built on licensed footage "
                              "and is not bundled; see m63_omni/eval/editground.py for the format)")
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_items(path: str | Path) -> list[EGItem]:
    return [_item(d) for d in _rows(path, "item")]


def load_predictions(path: str | Path) -> dict[str, EGPrediction]:
    """Prediction rows by ID; a row that does not form a prediction is kept as malformed (scored as a failure)."""
    out = {}
    for d in _rows(path, "prediction"):
        if not isinstance(d, Mapping) or "id" not in d:
            raise EditGroundError(f"every prediction row needs an id, got {str(d)[:80]!r}")
        pid = str(d["id"])
        span, t_s = d.get("span"), d.get("t_s")
        try:
            if span is not None and (isinstance(span, (str, bytes)) or not isinstance(span, Sequence) or len(span) != 2):
                raise EditGroundError(f"prediction {pid}: span must hold two endpoints, got {span!r}")
            if t_s is not None and not _finite_number(t_s):
                raise EditGroundError(f"prediction {pid}: t_s must be a finite number, got {t_s!r}")
            out[pid] = EGPrediction(pid, d.get("at"), None if t_s is None else float(t_s),
                                    None if span is None else (span[0], span[1]))
        except EditGroundError as e:
            out[pid] = EGPrediction(pid, malformed=str(e))
    return out


# --------------------------------------------------------------- fixtures
def synthetic_items(n: int = 40, *, seed: int = 0, fps: float = 25.0) -> list[EGItem]:
    """Point items whose gold edit points sit on sidecar events (words, shots, beats, silences, sound events)."""
    rng = random.Random(seed)
    vocab = ["thanks", "so", "today", "we", "cut", "here", "music", "again", "okay", "right"]
    items = []
    for i in range(n):
        t, words = 0.3, []
        for _ in range(40):
            dur = rng.uniform(0.15, 0.6)
            words.append(Word(rng.choice(vocab), round(t, 3), round(t + dur, 3)))
            t += dur + rng.uniform(0.05, 0.4)
        length = t
        shots = tuple(sorted(round(rng.uniform(1, length - 1), 3) for _ in range(6)))
        beats = tuple(round(0.5 * k + 0.01, 3) for k in range(int(length / 0.5)))
        downbeats = beats[::4]
        silences = tuple((round(w.end_s + 0.01, 3), round(w.end_s + 0.04, 3)) for w in words[5::9])
        sfx = (("door_slam", round(rng.uniform(2, length - 2), 3)),)
        sc = Sidecars(tuple(words), shots, beats, downbeats, silences, sfx)
        anchor = ANCHOR_TYPES[i % len(ANCHOR_TYPES)]
        if anchor in ("word_start", "word_end"):
            w = words[rng.randrange(5, 35)]
            gold = w.start_s if anchor == "word_start" else w.end_s
            ref: Optional[str] = w.text
        else:
            pool = {"shot_boundary": shots, "beat": beats, "downbeat": downbeats,
                    "silence_start": tuple(s for s, _ in silences), "sfx_onset": tuple(t for _, t in sfx)}[anchor]
            gold = rng.choice(pool[1:-1] if len(pool) > 2 else pool)
            ref = "door_slam" if anchor == "sfx_onset" else None
        items.append(EGItem(f"eg_{i}", fps, snap_to_frame(gold, fps), None, anchor, sc,
                            instruction=f"cut at the {anchor.replace('_', ' ')}" + (f" '{ref}'" if ref else ""),
                            split=f"event_{i % 4}"))
    return items


def simulate_predictions(items: Sequence[EGItem], *, raw_sigma_s: float = 0.4, anchor_accuracy: float = 1.0,
                         anchored: bool = True, window_s: float = DEFAULT_WINDOW_S, seed: int = 0) -> dict[str, EGPrediction]:
    """A stand-in model: picks the gold anchor type with probability ``anchor_accuracy`` and a time with
    Gaussian error ``raw_sigma_s``; ``anchored=False`` emits raw ``t_s`` instead (the ±160 ms contract)."""
    rng = random.Random(seed)
    out = {}
    for it in items:
        near = float(it.gold_t_s) + rng.gauss(0.0, raw_sigma_s)
        if not anchored:
            out[it.id] = EGPrediction(it.id, t_s=near)
            continue
        anchor = it.gold_anchor if rng.random() < anchor_accuracy else rng.choice([a for a in ANCHOR_TYPES if a != it.gold_anchor])
        ref = None
        m = re.search(r"'([^']+)'", it.instruction)
        if m and anchor in ("word_start", "word_end", "sfx_onset"):
            ref = m.group(1)
        at = {"anchor": anchor, "near_s": round(near, 3), "window_s": window_s}
        if ref is not None:
            at["ref"] = ref
        out[it.id] = EGPrediction(it.id, at=at)
    return out


def self_test() -> None:
    """Exact anchors resolve to ±1 frame; wrong refs, far windows and off raw times do not."""
    from .harness import ScorerSelfTestError

    sc = Sidecars((Word("hello", 1.0, 1.4), Word("thanks", 2.0, 2.52)), (3.0,), (0.5, 1.0, 1.5), (0.5,), ((2.6, 2.9),),
                  (("door_slam", 4.04),))
    items = [EGItem("p0", 25.0, 2.52, gold_anchor="word_end", sidecars=sc),
             EGItem("p1", 25.0, 3.0, gold_anchor="shot_boundary", sidecars=sc),
             EGItem("s0", 25.0, gold_span_s=(1.0, 2.52), sidecars=sc)]
    good = {"p0": EGPrediction("p0", at={"anchor": "word_end", "ref": "Thanks!", "near_s": 3.3, "window_s": 1.5}),
            "p1": EGPrediction("p1", at={"anchor": "shot_boundary", "near_s": 2.2}),
            "s0": EGPrediction("s0", span=({"anchor": "word_start", "ref": "hello", "near_s": 1.6},
                                           {"anchor": "word_end", "ref": "thanks", "near_s": 2.0}))}
    s = summarize(score_editground(items, good))
    if s["pct_within_1_frame"] != 1.0 or s["anchor_type_accuracy"] != 1.0 or abs(s["mIoU"] - 1.0) > 1e-9:
        raise ScorerSelfTestError(f"EditGround rejected exact anchors: {s}")
    bad = {"p0": EGPrediction("p0", at={"anchor": "word_end", "ref": "hello", "near_s": 2.5, "window_s": 1.5}),
           "p1": EGPrediction("p1", at={"anchor": "shot_boundary", "near_s": 0.5, "window_s": 1.0}),
           "s0": EGPrediction("s0", span=(0.0, 1.2))}
    r = score_editground(items, bad)
    if any(x.within_1_frame for x in r[:2]) or r[1].resolved or (r[2].tiou or 0) > 0.2:
        raise ScorerSelfTestError("EditGround accepted wrong anchors")
    if score_editground(items[:1], {"p0": EGPrediction("p0", t_s=2.6)})[0].within_1_frame:
        raise ScorerSelfTestError("EditGround accepted a raw time two frames off")
