"""Anchored edit points: the model names *what* to cut on, the control plane finds *where* (``RESEARCH_2026-12.md`` §6).

Model-side temporal grounding is accurate to about 1-2 s (best open 8B model: mIoU 55.2 on re-annotated
Charades), an order of magnitude looser than the ±160 ms the original timing contract assumed, while
sidecars are now frame-accurate (Qwen3-ForcedAligner: 32.4 ms mean word-boundary error). So an edit point
is an *anchor reference* — a word boundary, shot boundary, beat, silence or sound-effect onset plus an
approximate time and a search window — and the control plane resolves it deterministically against the
asset's media index, snapped to a frame, and reports the resolved frame back to the model.

Data
----
A ``media_index`` artifact holds per-asset sidecar analysis (:data:`MEDIA_INDEX_SCHEMA`)::

    {"assets": {"<asset_id>": {
        "duration_ms": 60000, "frame_rate": [30000, 1001],          # optional rational fps
        "words":    [{"text": "hello", "start_ms": 1200, "end_ms": 1480}, ...],   # forced aligner
        "shots":    [{"t_ms": 4004, "transition": "hard_cut"}, ...],               # shot detector
        "beats":    [{"t_ms": 500, "downbeat": true}, ...],                         # beat tracker
        "silences": [{"start_ms": 9000, "end_ms": 9600}, ...],
        "sfx":      [{"t_ms": 12000, "label": "door slam"}, ...],
        "ocr":      [{"t_ms": 3000, "text": "LOWER THIRD"}, ...],                   # on-screen text samples
        "audio_envelope": {"hop_ms": 10, "rms_db": [...]},                          # for media.inspect
        "frame_change":   {"hop_ms": 40, "scores": [...]}}}}                        # visual change, 0..1

:func:`analyze_media` builds an entry from raw arrays with simple deterministic reference detectors
(histogram-difference hard cuts, spectral-flux beats, RMS silences); production sidecars (TransNetV2 /
OmniShotCut, Beat This!, Qwen3-ForcedAligner, PE-A-Frame for sound events) emit the same format.
Free text in the index (words, OCR, sound labels) is third-party content: the index is ingested
``UNTRUSTED`` by default, and tools that return it list those fields in ``untrusted_output_fields``.

Anchors
-------
:func:`detect_anchors` derives a deterministic :class:`AnchorIndex`: ``word_start`` / ``word_end`` per word,
``shot_boundary`` per shot, ``beat`` per beat (plus ``downbeat``), ``silence_start`` / ``silence_end`` per
silence, ``sfx_onset`` per sound event. Each anchor's time is snapped to the nearest frame when the frame
rate is known, and its ID is ``<asset_id>:<kind>:<t_ms>`` (``.1``, ``.2`` ... on a collision), computed
here and never read from the index. Every snap clamps to the asset's end: a frame boundary past
``duration_ms`` (a length that is not a whole number of frames) resolves to ``duration_ms``, the end of the
partial last frame, keeping the boundary's frame index.

Time references (:data:`TIME_REF_SCHEMA`, discriminated by ``by``):

* ``{"by": "anchor_id", "anchor_id": ...}`` — exactly that anchor (e.g. one ``media.inspect`` returned);
* ``{"by": "anchor", "anchor": "word_end", "ref": "hello", "near_ms": 734200, "window_ms": 1500}`` — the
  nearest anchor of that kind (and text, if ``ref`` is not null) within the window: the research's
  ``{"anchor", "ref", "near_s", "window_s"}`` in integer milliseconds;
* ``{"by": "snap", "near_ms": ..., "tolerance_ms": ..., "fallback": "frame" | "reject"}`` — the nearest
  anchor of any kind within the tolerance, else the nearest frame (``fallback: frame``) or an error;
* ``{"by": "frame", "t_ms": ...}`` — a free cut, snapped to the nearest frame.

Ties go to the earlier time, then the kind order of :data:`ANCHOR_KINDS`, then the anchor ID. Error messages
never quote index text or ``ref``.
"""

from __future__ import annotations

import bisect
import math
import unicodedata
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np

from .jsonschema_lite import check_schema, validate

__all__ = [
    "MEDIA_INDEX_KIND",
    "ANCHOR_KINDS",
    "SHOT_TRANSITIONS",
    "DEFAULT_ANCHOR_WINDOW_MS",
    "MAX_ANCHOR_WINDOW_MS",
    "MEDIA_INDEX_SCHEMA",
    "ANCHOR_ID_SCHEMA",
    "TIME_REF_SCHEMAS",
    "TIME_REF_SCHEMA",
    "AnchorError",
    "Anchor",
    "AnchorIndex",
    "Resolution",
    "frame_of",
    "frame_time",
    "validate_media_index",
    "detect_anchors",
    "resolve_time_ref",
    "build_media_index_entry",
    "analyze_media",
    "visual_change_scores",
    "detect_shot_boundaries",
    "audio_envelope",
    "detect_silences",
    "onset_strength",
    "detect_beats",
    "words_from_segments",
]

MEDIA_INDEX_KIND = "media_index"
ANCHOR_KINDS = ("word_start", "word_end", "shot_boundary", "beat", "downbeat", "silence_start", "silence_end", "sfx_onset")
_KIND_ORDER = {k: i for i, k in enumerate(ANCHOR_KINDS)}
SHOT_TRANSITIONS = ("hard_cut", "jump_cut", "dissolve", "fade", "wipe", "other")
#: A model's raw edit time is off by about 1-2 s; 1.5 s is the research's example window.
DEFAULT_ANCHOR_WINDOW_MS = 1500
MAX_ANCHOR_WINDOW_MS = 10_000
MAX_SOURCE_MS = 24 * 3600 * 1000
MAX_INDEX_ITEMS = 50_000
MAX_SERIES = 1_000_000  # samples per envelope (2.8 h at a 10 ms hop; use a coarser hop for longer assets)
MAX_FRAME_RATE = 240
MAX_TEXT = 200

_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.:\-]*$"
_ID = {"type": "string", "minLength": 1, "maxLength": 128, "pattern": _ID_PATTERN}
ANCHOR_ID_SCHEMA: dict[str, Any] = {"type": "string", "minLength": 1, "maxLength": 200, "pattern": _ID_PATTERN}
_MS = {"type": "integer", "minimum": 0, "maximum": MAX_SOURCE_MS}
_TEXT = {"type": "string", "minLength": 1, "maxLength": MAX_TEXT}


def _items(props: dict[str, Any]) -> dict[str, Any]:
    return {"type": "array", "maxItems": MAX_INDEX_ITEMS,
            "items": {"type": "object", "additionalProperties": False, "required": sorted(props), "properties": props}}


def _series(name: str, minimum: float, maximum: float) -> dict[str, Any]:
    return {"type": "object", "additionalProperties": False, "required": ["hop_ms", name],
            "properties": {"hop_ms": {"type": "integer", "minimum": 1, "maximum": 1000},
                           name: {"type": "array", "maxItems": MAX_SERIES,
                                  "items": {"type": "number", "minimum": minimum, "maximum": maximum}}}}


_ENTRY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["duration_ms"],
    "properties": {
        "duration_ms": {"type": "integer", "minimum": 1, "maximum": MAX_SOURCE_MS},
        "frame_rate": {"type": "array", "minItems": 2, "maxItems": 2,
                       "items": {"type": "integer", "minimum": 1, "maximum": 1_000_000}},
        "words": _items({"text": _TEXT, "start_ms": _MS, "end_ms": _MS}),
        "shots": _items({"t_ms": _MS, "transition": {"enum": list(SHOT_TRANSITIONS)}}),
        "beats": _items({"t_ms": _MS, "downbeat": {"type": "boolean"}}),
        "silences": _items({"start_ms": _MS, "end_ms": _MS}),
        "sfx": _items({"t_ms": _MS, "label": _TEXT}),
        "ocr": _items({"t_ms": _MS, "text": _TEXT}),
        "audio_envelope": _series("rms_db", -200.0, 50.0),
        "frame_change": _series("scores", 0.0, 1.0),
    },
}
MEDIA_INDEX_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["assets"],
    "properties": {"assets": {"type": "object", "maxProperties": 1024, "propertyNames": _ID,
                              "additionalProperties": _ENTRY_SCHEMA}},
}

_NEAR = {"type": "integer", "minimum": 0, "maximum": MAX_SOURCE_MS}
_WINDOW = {"type": "integer", "minimum": 0, "maximum": MAX_ANCHOR_WINDOW_MS}


def _ref_branch(by: str, props: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "additionalProperties": False, "required": ["by", *props],
            "properties": {"by": {"const": by}, **props}}


TIME_REF_SCHEMAS: dict[str, dict[str, Any]] = {
    "anchor_id": _ref_branch("anchor_id", {"anchor_id": ANCHOR_ID_SCHEMA}),
    "anchor": _ref_branch("anchor", {"anchor": {"enum": list(ANCHOR_KINDS)},
                                     "ref": {"type": ["string", "null"], "minLength": 1, "maxLength": MAX_TEXT},
                                     "near_ms": _NEAR, "window_ms": _WINDOW}),
    "snap": _ref_branch("snap", {"near_ms": _NEAR, "tolerance_ms": _WINDOW, "fallback": {"enum": ["frame", "reject"]}}),
    "frame": _ref_branch("frame", {"t_ms": _NEAR}),
}
TIME_REF_SCHEMA: dict[str, Any] = {"oneOf": [TIME_REF_SCHEMAS[k] for k in ("anchor_id", "anchor", "snap", "frame")]}
for _s in (MEDIA_INDEX_SCHEMA, TIME_REF_SCHEMA):
    check_schema(_s)


class AnchorError(ValueError):
    """A time reference cannot be resolved (the message never quotes index text or the model's ``ref``)."""


# ------------------------------------------------------------------ frames
def frame_of(ms: int, rate: Sequence[int]) -> int:
    """Nearest frame index to ``ms`` at ``rate = (num, den)`` frames per second (ties round up)."""
    num, den = int(rate[0]), int(rate[1])
    return (2 * int(ms) * num + 1000 * den) // (2000 * den)


def frame_time(frame: int, rate: Sequence[int]) -> int:
    """Start of ``frame`` in whole milliseconds (nearest; ties round up)."""
    num, den = int(rate[0]), int(rate[1])
    return (2 * int(frame) * 1000 * den + num) // (2 * num)


# -------------------------------------------------------------- validation
def _entry_problems(i: int, e: Mapping[str, Any]) -> list[str]:
    where = f"asset #{i}"
    dur = e["duration_ms"]
    out: list[str] = []
    rate = e.get("frame_rate")
    if rate is not None and rate[0] > MAX_FRAME_RATE * rate[1]:
        out.append(f"{where}: frame_rate above {MAX_FRAME_RATE} fps")
    for name, lo, hi in (("words", "start_ms", "end_ms"), ("silences", "start_ms", "end_ms")):
        for j, it in enumerate(e.get(name, ())):
            if not it[lo] < it[hi] <= dur:
                out.append(f"{where}: {name}[{j}] needs {lo} < {hi} <= duration_ms")
    for name in ("shots", "beats", "sfx", "ocr"):
        for j, it in enumerate(e.get(name, ())):
            if it["t_ms"] > dur:
                out.append(f"{where}: {name}[{j}].t_ms exceeds duration_ms")
    return out[:50]


def validate_media_index(content: Any) -> list[str]:
    """Schema and range problems of a ``media_index`` artifact (``[]`` = valid)."""
    errors = validate(content, MEDIA_INDEX_SCHEMA)
    if errors:
        return errors[:50]
    out: list[str] = []
    for i, aid in enumerate(sorted(content["assets"])):
        out.extend(_entry_problems(i, content["assets"][aid]))
    return out


def _norm(text: Optional[str]) -> Optional[str]:
    """Matching form of a word or label: NFKC, case-folded, punctuation and spaces trimmed at both ends."""
    if text is None:
        return None
    t = unicodedata.normalize("NFKC", text).casefold()
    lo, hi = 0, len(t)
    while lo < hi and (t[lo].isspace() or unicodedata.category(t[lo]).startswith("P")):
        lo += 1
    while hi > lo and (t[hi - 1].isspace() or unicodedata.category(t[hi - 1]).startswith("P")):
        hi -= 1
    return t[lo:hi]


# ----------------------------------------------------------------- anchors
@dataclass(frozen=True)
class Anchor:
    anchor_id: str
    asset_id: str
    kind: str
    t_ms: int  # frame-snapped when the frame rate is known
    raw_ms: int  # the sidecar's time
    frame: Optional[int] = None
    ref: Optional[str] = None  # word text, transition type or sound label (third-party text)

    def to_dict(self, *, include_ref: bool = True) -> dict[str, Any]:
        d: dict[str, Any] = {"anchor_id": self.anchor_id, "kind": self.kind, "t_ms": self.t_ms, "frame": self.frame}
        if include_ref:
            d["ref"] = self.ref
        return d


class AnchorIndex:
    """Anchors of every asset of a media index, sorted by time; lookups are deterministic."""

    def __init__(self, anchors: Iterable[Anchor], entries: Mapping[str, Mapping[str, Any]]) -> None:
        self._entries = {k: dict(v) for k, v in entries.items()}
        self._by_id: dict[str, Anchor] = {}
        self._by_asset: dict[str, list[Anchor]] = {k: [] for k in self._entries}
        for a in anchors:
            self._by_id[a.anchor_id] = a
            self._by_asset.setdefault(a.asset_id, []).append(a)
        for lst in self._by_asset.values():
            lst.sort(key=lambda a: (a.t_ms, _KIND_ORDER[a.kind], a.anchor_id))
        self._times = {k: [a.t_ms for a in v] for k, v in self._by_asset.items()}

    @classmethod
    def from_content(cls, content: Any) -> "AnchorIndex":
        return detect_anchors(content)

    def __len__(self) -> int:
        return len(self._by_id)

    def __contains__(self, asset_id: object) -> bool:
        return asset_id in self._entries

    @property
    def assets(self) -> tuple[str, ...]:
        return tuple(sorted(self._entries))

    def entry(self, asset_id: str) -> Mapping[str, Any]:
        return self._entries[asset_id]

    def get(self, anchor_id: str) -> Optional[Anchor]:
        return self._by_id.get(anchor_id)

    def anchors(self, asset_id: str) -> list[Anchor]:
        return list(self._by_asset.get(asset_id, ()))

    def frame_rate(self, asset_id: str) -> Optional[tuple[int, int]]:
        rate = self._entries.get(asset_id, {}).get("frame_rate")
        return (int(rate[0]), int(rate[1])) if rate else None

    def duration(self, asset_id: str) -> Optional[int]:
        e = self._entries.get(asset_id)
        return None if e is None else int(e["duration_ms"])

    def snap(self, asset_id: str, ms: int) -> tuple[int, Optional[int]]:
        """``(time, frame)``: ``ms`` snapped to the nearest frame boundary, or unchanged without a frame rate.

        The same end-of-asset convention as :func:`detect_anchors`: a boundary past ``duration_ms`` (an asset whose
        length is not a whole number of frames) resolves to ``duration_ms``, the end of the partial last frame, with
        the index of the boundary that would follow it.
        """
        rate = self.frame_rate(asset_id)
        if rate is None:
            return int(ms), None
        f = frame_of(ms, rate)
        t = frame_time(f, rate)
        dur = self.duration(asset_id)
        # only the partial last frame is clamped: a time past the asset stays past it, so the range check rejects it
        return (t if dur is None or ms > dur else min(t, dur)), f

    def window(self, asset_id: str, t0: int, t1: int, kinds: Optional[Iterable[str]] = None) -> list[Anchor]:
        """Anchors with ``t0 <= t_ms < t1`` in time order."""
        times = self._times.get(asset_id, [])
        lst = self._by_asset.get(asset_id, [])
        want = None if kinds is None else set(kinds)
        return [a for a in lst[bisect.bisect_left(times, t0):bisect.bisect_left(times, t1)] if want is None or a.kind in want]

    def nearest(self, asset_id: str, near_ms: int, window_ms: int, kind: Optional[str] = None,
                ref: Optional[str] = None) -> Optional[Anchor]:
        """The anchor closest to ``near_ms`` within ``±window_ms`` (of ``kind`` and matching ``ref`` when given)."""
        times = self._times.get(asset_id, [])
        lst = self._by_asset.get(asset_id, [])
        lo = bisect.bisect_left(times, near_ms - window_ms)
        hi = bisect.bisect_right(times, near_ms + window_ms)
        want = _norm(ref)
        best: Optional[Anchor] = None
        for a in lst[lo:hi]:
            if kind is not None and a.kind != kind:
                continue
            if want is not None and _norm(a.ref) != want:
                continue
            key = (abs(a.t_ms - near_ms), a.t_ms, _KIND_ORDER[a.kind], a.anchor_id)
            if best is None or key < (abs(best.t_ms - near_ms), best.t_ms, _KIND_ORDER[best.kind], best.anchor_id):
                best = a
        return best


def detect_anchors(content: Any) -> AnchorIndex:
    """Deterministic anchors of a media index (raises ``ValueError`` listing problems if it is invalid)."""
    problems = validate_media_index(content)
    if problems:
        raise ValueError("invalid media index: " + "; ".join(problems[:10]))
    anchors: list[Anchor] = []
    for asset_id in sorted(content["assets"]):
        e = content["assets"][asset_id]
        rate = e.get("frame_rate")
        dur = int(e["duration_ms"])
        raw: list[tuple[str, int, Optional[str]]] = []
        for w in e.get("words", ()):
            raw += [("word_start", w["start_ms"], w["text"]), ("word_end", w["end_ms"], w["text"])]
        raw += [("shot_boundary", s["t_ms"], s["transition"]) for s in e.get("shots", ())]
        for b in e.get("beats", ()):
            raw.append(("beat", b["t_ms"], None))
            if b["downbeat"]:
                raw.append(("downbeat", b["t_ms"], None))
        for s in e.get("silences", ()):
            raw += [("silence_start", s["start_ms"], None), ("silence_end", s["end_ms"], None)]
        raw += [("sfx_onset", s["t_ms"], s["label"]) for s in e.get("sfx", ())]
        snapped = []
        for kind, t, ref in raw:
            frame = frame_of(t, rate) if rate else None
            ts = min(frame_time(frame, rate), dur) if rate else int(t)
            snapped.append((ts, _KIND_ORDER[kind], int(t), ref or "", kind, frame, ref))
        snapped.sort()
        seen: dict[str, int] = {}
        for ts, _, t, _, kind, frame, ref in snapped:
            base = f"{asset_id}:{kind}:{ts}"
            n = seen.get(base, 0)
            seen[base] = n + 1
            anchors.append(Anchor(base if n == 0 else f"{base}.{n}", asset_id, kind, ts, t, frame, ref))
    return AnchorIndex(anchors, content["assets"])


# -------------------------------------------------------------- resolution
@dataclass(frozen=True)
class Resolution:
    """Where a time reference landed: what the control plane cut on and how far it moved."""

    by: str
    t_ms: int
    frame: Optional[int] = None
    anchor_id: Optional[str] = None
    anchor_kind: Optional[str] = None
    requested_ms: Optional[int] = None
    delta_ms: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        return {"by": self.by, "t_ms": self.t_ms, "frame": self.frame, "anchor_id": self.anchor_id,
                "anchor_kind": self.anchor_kind, "requested_ms": self.requested_ms, "delta_ms": self.delta_ms}


def _need(index: Optional[AnchorIndex], asset_id: str) -> AnchorIndex:
    if index is None:
        raise AnchorError("anchored references need a media index (pass media_index_id)")
    if asset_id not in index:
        raise AnchorError("the asset is not in the media index")
    return index


def resolve_time_ref(index: Optional[AnchorIndex], asset_id: str, ref: Mapping[str, Any]) -> Resolution:
    """Resolve one :data:`TIME_REF_SCHEMA` value against ``asset_id``'s anchors (raises :class:`AnchorError`)."""
    errs = validate(ref, TIME_REF_SCHEMA)
    if errs:
        raise AnchorError("; ".join(errs[:3]))
    by = ref["by"]
    if by == "anchor_id":
        a = _need(index, asset_id).get(ref["anchor_id"])
        if a is None or a.asset_id != asset_id:
            raise AnchorError("anchor_id does not name an anchor of this asset")
        return Resolution("anchor_id", a.t_ms, a.frame, a.anchor_id, a.kind)
    if by == "anchor":
        near, win = int(ref["near_ms"]), int(ref["window_ms"])
        a = _need(index, asset_id).nearest(asset_id, near, win, ref["anchor"], ref["ref"])
        if a is None:
            which = " matching the requested ref" if ref["ref"] is not None else ""
            raise AnchorError(f"no {ref['anchor']} anchor{which} within {win} ms of {near} ms")
        return Resolution("anchor", a.t_ms, a.frame, a.anchor_id, a.kind, near, a.t_ms - near)
    if by == "snap":
        near, tol = int(ref["near_ms"]), int(ref["tolerance_ms"])
        idx = _need(index, asset_id)
        a = idx.nearest(asset_id, near, tol)
        if a is not None:
            return Resolution("snap", a.t_ms, a.frame, a.anchor_id, a.kind, near, a.t_ms - near)
        if ref["fallback"] == "reject":
            raise AnchorError(f"no anchor within {tol} ms of {near} ms")
        t, f = idx.snap(asset_id, near)
        return Resolution("snap", t, f, None, None, near, t - near)
    t_req = int(ref["t_ms"])  # "frame": a free cut
    if index is not None and asset_id in index:
        t, f = index.snap(asset_id, t_req)
    else:
        t, f = t_req, None
    return Resolution("frame", t, f, None, None, t_req, t - t_req)


# ------------------------------------------------------ building an index
def _sorted_items(items: Iterable[Mapping[str, Any]], keys: Sequence[str]) -> list[dict[str, Any]]:
    return sorted((dict(it) for it in items), key=lambda d: tuple(d[k] for k in keys))


def build_media_index_entry(
    duration_ms: int,
    *,
    frame_rate: Optional[Sequence[int]] = None,
    words: Iterable[Mapping[str, Any]] = (),
    shots: Iterable[Mapping[str, Any]] = (),
    beats: Iterable[Mapping[str, Any]] = (),
    silences: Iterable[Mapping[str, Any]] = (),
    sfx: Iterable[Mapping[str, Any]] = (),
    ocr: Iterable[Mapping[str, Any]] = (),
    audio_envelope: Optional[Mapping[str, Any]] = None,
    frame_change: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """One asset's entry, sorted by time and validated (raises ``ValueError`` listing every problem)."""
    e: dict[str, Any] = {"duration_ms": int(duration_ms)}
    if frame_rate is not None:
        e["frame_rate"] = [int(frame_rate[0]), int(frame_rate[1])]
    for name, items, keys in (("words", words, ("start_ms", "end_ms", "text")), ("shots", shots, ("t_ms",)),
                              ("beats", beats, ("t_ms",)), ("silences", silences, ("start_ms", "end_ms")),
                              ("sfx", sfx, ("t_ms", "label")), ("ocr", ocr, ("t_ms", "text"))):
        lst = _sorted_items(items, keys)
        if lst:
            e[name] = lst
    if audio_envelope is not None:
        e["audio_envelope"] = {"hop_ms": int(audio_envelope["hop_ms"]), "rms_db": [float(v) for v in audio_envelope["rms_db"]]}
    if frame_change is not None:
        e["frame_change"] = {"hop_ms": int(frame_change["hop_ms"]), "scores": [float(v) for v in frame_change["scores"]]}
    problems = validate_media_index({"assets": {"asset": e}})
    if problems:
        raise ValueError("invalid media index entry: " + "; ".join(problems[:10]))
    return e


def words_from_segments(segments: Iterable[Any]) -> list[dict[str, Any]]:
    """Word timings from aligner output: ``TimedSegment``-like objects or dicts of kind ``"word"``.

    Segment-level transcripts (kind ``"transcript"``) carry no word boundaries and are skipped: anchors need
    a forced aligner, not evenly spread guesses.
    """
    out = []
    for s in segments:
        get = s.get if isinstance(s, Mapping) else (lambda k, _s=s: getattr(_s, k, None))
        if (get("kind") or "word") != "word":
            continue
        text = (get("text") or "").strip()
        if text:
            out.append({"text": text[:MAX_TEXT], "start_ms": int(get("start_ms")), "end_ms": int(get("end_ms"))})
    return out


# ------------------------------------------- reference sidecar detectors
def _to_unit(frames: np.ndarray) -> np.ndarray:
    x = np.asarray(frames, dtype=np.float64)
    if x.ndim == 3:
        x = x[..., None]
    if x.ndim != 4:
        raise ValueError("frames must be [F, H, W] or [F, H, W, C]")
    if x.size and x.max() > 1.0:
        x = x / 255.0
    return np.clip(x, 0.0, 1.0)


def visual_change_scores(frames: np.ndarray, *, bins: int = 16) -> np.ndarray:
    """Per-frame change in [0, 1]: half the L1 distance between consecutive per-channel colour histograms."""
    x = _to_unit(frames)
    F, C = x.shape[0], x.shape[-1]
    hist = np.zeros((F, C, bins))
    for c in range(C):
        idx = np.minimum((x[..., c] * bins).astype(np.int64), bins - 1).reshape(F, -1)
        for f in range(F):
            hist[f, c] = np.bincount(idx[f], minlength=bins) / max(idx.shape[1], 1)
    scores = np.zeros(F)
    if F > 1:
        scores[1:] = 0.5 * np.abs(hist[1:] - hist[:-1]).sum(axis=(1, 2)) / C
    return scores


def detect_shot_boundaries(frames: np.ndarray, frame_times_ms: Sequence[int], *, threshold: float = 0.35,
                           min_gap_ms: int = 500, bins: int = 16) -> list[dict[str, Any]]:
    """Hard cuts: frames whose histogram change exceeds ``threshold``, at least ``min_gap_ms`` apart.

    A reference detector for the format, not a substitute for TransNetV2 / OmniShotCut (gradual transitions
    such as dissolves are not detected here).
    """
    times = [int(t) for t in frame_times_ms]
    scores = visual_change_scores(frames, bins=bins)
    if len(times) != len(scores):
        raise ValueError("frame_times_ms must align with frames")
    out: list[dict[str, Any]] = []
    last = -math.inf
    for t, s in zip(times[1:], scores[1:]):
        if s > threshold and t - last >= min_gap_ms:
            out.append({"t_ms": t, "transition": "hard_cut"})
            last = t
    return out


def _hop_bounds(n_samples: int, sample_rate: int, hop_ms: int) -> np.ndarray:
    """Sample boundaries of the whole ``hop_ms`` windows in ``n_samples``: window i is samples
    ``[b[i], b[i + 1])`` with ``b[i] = i * hop_ms * sample_rate // 1000``, so it starts at exactly ``i * hop_ms``
    whatever the rate (22.05 kHz gives 220- and 221-sample windows instead of drifting 2.3 ms a second)."""
    if sample_rate <= 0 or hop_ms <= 0:
        raise ValueError("sample_rate and hop_ms must be positive")
    n = n_samples * 1000 // (hop_ms * sample_rate)
    return np.arange(n + 1, dtype=np.int64) * (hop_ms * sample_rate) // 1000


def _frames_rms(wave: np.ndarray, sample_rate: int, hop_ms: int) -> np.ndarray:
    w = np.asarray(wave, dtype=np.float64).reshape(-1)
    b = _hop_bounds(len(w), sample_rate, hop_ms)
    if len(b) < 2:
        return np.zeros(0)
    sizes = np.diff(b)
    if np.any(sizes == 0):
        raise ValueError(f"a {hop_ms} ms hop at {sample_rate} Hz holds no sample")
    return np.sqrt(np.add.reduceat(w[: b[-1]] ** 2, b[:-1]) / sizes)


def audio_envelope(wave: np.ndarray, sample_rate: int, *, hop_ms: int = 10) -> dict[str, Any]:
    """RMS level per ``hop_ms`` (dBFS for samples in [-1, 1], floored at -120 dB, one decimal); entry i covers
    ``[i * hop_ms, (i + 1) * hop_ms)`` exactly at any sample rate."""
    db = 20.0 * np.log10(np.maximum(_frames_rms(wave, sample_rate, hop_ms), 1e-6))
    return {"hop_ms": int(hop_ms), "rms_db": [round(float(v), 1) for v in np.maximum(db, -120.0)]}


def detect_silences(wave: np.ndarray, sample_rate: int, *, threshold_db: float = -40.0, min_ms: int = 300,
                    hop_ms: int = 10) -> list[dict[str, Any]]:
    """Runs of at least ``min_ms`` whose RMS stays below ``threshold_db`` dBFS."""
    env = audio_envelope(wave, sample_rate, hop_ms=hop_ms)["rms_db"]
    out, start = [], None
    for i, v in enumerate([*env, math.inf]):
        if v < threshold_db and start is None:
            start = i
        elif v >= threshold_db and start is not None:
            if (i - start) * hop_ms >= min_ms:
                out.append({"start_ms": start * hop_ms, "end_ms": i * hop_ms})
            start = None
    return out


def onset_strength(wave: np.ndarray, sample_rate: int, *, hop_ms: int = 10) -> np.ndarray:
    """Spectral flux per hop: summed positive change of the log-magnitude spectrum (Hann window of 2 hops
    ending where hop i ends, on the exact ``i * hop_ms`` grid); the stream is taken to start from silence, so a
    sound at 0 ms is an onset."""
    hop = max(1, int(round(sample_rate * hop_ms / 1000)))
    win = 2 * hop
    w = np.asarray(wave, dtype=np.float64).reshape(-1)
    ends = _hop_bounds(len(w), sample_rate, hop_ms)[1:]
    n = len(ends)
    if n < 1:
        return np.zeros(0)
    padded = np.concatenate([np.zeros(win), w[: ends[-1]]])
    frames = np.stack([padded[e: e + win] for e in ends]) * np.hanning(win)
    mag = np.log1p(100.0 * np.abs(np.fft.rfft(frames, axis=1)))
    prev = np.concatenate([np.zeros((1, mag.shape[1])), mag[:-1]])
    return np.maximum(mag - prev, 0.0).sum(axis=1)


def detect_beats(wave: np.ndarray, sample_rate: int, *, hop_ms: int = 10, min_interval_ms: int = 250,
                 threshold: float = 1.0, beats_per_bar: int = 0) -> list[dict[str, Any]]:
    """Onset peaks as beats: local maxima of :func:`onset_strength` above ``mean + threshold * std``, at least
    ``min_interval_ms`` apart. With ``beats_per_bar`` > 0 every n-th beat is a downbeat, phased on the
    strongest onset among the first n. A reference for the format; Beat This! (MIT) is the production sidecar.
    """
    flux = onset_strength(wave, sample_rate, hop_ms=hop_ms)
    if flux.size < 3 or not np.any(flux > 0):
        return []
    level = flux.mean() + threshold * flux.std()
    radius = max(1, min_interval_ms // (2 * hop_ms))
    peaks: list[int] = []
    for i in range(len(flux)):
        lo, hi = max(0, i - radius), min(len(flux), i + radius + 1)
        if flux[i] >= level and flux[i] == flux[lo:hi].max() and (not peaks or (i - peaks[-1]) * hop_ms >= min_interval_ms):
            peaks.append(i)
    phase = 0
    if beats_per_bar > 0 and peaks:
        head = peaks[:beats_per_bar]
        phase = int(np.argmax([flux[p] for p in head]))
    return [{"t_ms": p * hop_ms, "downbeat": beats_per_bar > 0 and (k - phase) % beats_per_bar == 0}
            for k, p in enumerate(peaks)]


def analyze_media(
    duration_ms: int,
    *,
    frames: Optional[np.ndarray] = None,
    frame_times_ms: Optional[Sequence[int]] = None,
    frame_rate: Optional[Sequence[int]] = None,
    wave: Optional[np.ndarray] = None,
    sample_rate: Optional[int] = None,
    words: Iterable[Mapping[str, Any]] = (),
    sfx: Iterable[Mapping[str, Any]] = (),
    ocr: Iterable[Mapping[str, Any]] = (),
    beats_per_bar: int = 0,
) -> dict[str, Any]:
    """A media-index entry from raw arrays using the reference detectors above (deterministic).

    ``frames`` ([F, H, W(, C)]) with ``frame_times_ms`` give shots and per-frame change; ``wave`` (mono,
    [-1, 1]) with ``sample_rate`` gives the RMS envelope, silences and beats. Words, sound events and OCR come
    from their own sidecars and are passed through.
    """
    shots: list[dict[str, Any]] = []
    change = None
    if frames is not None:
        if frame_times_ms is None:
            raise ValueError("frames need frame_times_ms")
        shots = detect_shot_boundaries(frames, frame_times_ms)
        times = [int(t) for t in frame_times_ms]
        hop = int(np.median(np.diff(times))) if len(times) > 1 else 40
        scores = visual_change_scores(frames)
        step = max(1, min(hop, 1000))  # the series' hop is the grid it is sampled on
        change = {"hop_ms": step,
                  "scores": [round(float(s), 4) for s in np.interp(np.arange(0, duration_ms, step), times, scores)]}
    env = beats = silences = None
    if wave is not None:
        if not sample_rate:
            raise ValueError("wave needs sample_rate")
        env = audio_envelope(wave, sample_rate)
        silences = detect_silences(wave, sample_rate)
        beats = detect_beats(wave, sample_rate, beats_per_bar=beats_per_bar)
    return build_media_index_entry(duration_ms, frame_rate=frame_rate, words=words, shots=shots, beats=beats or (),
                                   silences=silences or (), sfx=sfx, ocr=ocr, audio_envelope=env, frame_change=change)
