"""``media.inspect``: the glance-then-zoom tool (``docs/RESEARCH_2026-12.md`` §6, Track E F3).

The global pass sees footage at the lean inference rate (about 8 video positions/s, audio at 6.25 Hz),
which misses small on-screen text and exact boundaries. Agents that fetch spans on demand did better at
about half the tokens (Qwen3.8-Omni: LVOmniBench 63.3 -> 73.6, -45.7% tokens per query). ``media.inspect``
returns, for one asset and a window ``[t0_ms, t1_ms)``:

* ``frames`` — frame times sampled at ``fps`` (snapped to source frames when the frame rate is known)
  with the visual change score at each;
* ``words`` and ``ocr`` — transcript words and on-screen text samples in the window;
* ``anchors`` — the window's anchored edit points (:mod:`.anchors`), whose ``anchor_id`` the planner can
  pass straight to ``timeline.apply_edit@3``;
* ``audio`` — the RMS envelope resampled to the inspection audio rate (80 ms at 12.5 Hz, 160 ms at 6.25 Hz)
  with a positive-difference onset curve;
* ``encode`` — the re-encode request (frame times, tokens per frame, audio rate and the media positions
  it costs) that the model runtime turns into an AV part at a higher rate
  (``model.interleave.inspection_part``); decoding the frames is the media service's job.

Security contract (``docs/IMPLEMENTATION.md`` decision 20): read-only and ``reversible_local`` (allowed
after untrusted content, never gated), output labelled ``TOOL_VERIFIED`` because it is a deterministic
function of the media index, with every free-text field — ``words[].text``, ``ocr[].text`` and
``anchors[].ref`` — in ``untrusted_output_fields``. The media index itself is ingested ``UNTRUSTED``
by default, so the receipt is untrusted unless the user delegates that index version (trust only goes down).
Error messages never quote index text.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from ..common import Trust
from .anchors import MEDIA_INDEX_KIND, AnchorIndex, frame_of, frame_time
from .tools import ToolContext, ToolInputError, ToolRegistry, ToolResult, ToolSpec

__all__ = ["INSPECT_ARGS_SCHEMA", "INSPECT_OUTPUT_SCHEMA", "MAX_INSPECT_WINDOW_MS", "MAX_INSPECT_FRAMES",
           "inspect_media", "media_inspect_tool", "default_tool_registry"]

MAX_INSPECT_WINDOW_MS = 60_000  # zoom spans are 10-30 s in the research; one call stays short
MAX_INSPECT_FRAMES = 240
DEFAULT_FPS = 2
DEFAULT_TOKENS_PER_FRAME = 64
#: Audio positions per second of the inspection re-encode (12.5 Hz high fidelity, 6.25 Hz otherwise).
AUDIO_RATES = {True: 12.5, False: 6.25}

_ID = {"type": "string", "minLength": 1, "maxLength": 128, "pattern": r"^[A-Za-z0-9][A-Za-z0-9_.:\-]*$"}
_MS = {"type": "integer", "minimum": 0, "maximum": 24 * 3600 * 1000}
_TEXT = {"type": "string", "maxLength": 200}
_OBJ = {"type": "object", "additionalProperties": False}

INSPECT_ARGS_SCHEMA: dict[str, Any] = {
    **_OBJ,
    "required": ["media_index_id", "asset_id", "t0_ms", "t1_ms"],
    "properties": {
        "media_index_id": _ID,
        "asset_id": _ID,
        "t0_ms": _MS,
        "t1_ms": _MS,
        "fps": {"type": "integer", "minimum": 1, "maximum": 30},
        "tokens_per_frame": {"type": "integer", "minimum": 1, "maximum": 256},
        "high_fidelity_audio": {"type": "boolean"},
    },
}
_NUM_LIST = {"type": "array", "items": {"type": "number"}}
INSPECT_OUTPUT_SCHEMA: dict[str, Any] = {
    **_OBJ,
    "required": ["asset_id", "t0_ms", "t1_ms", "frame_rate", "frames", "words", "ocr", "anchors", "audio", "encode"],
    "properties": {
        "asset_id": _ID,
        "t0_ms": _MS,
        "t1_ms": _MS,
        "frame_rate": {"anyOf": [{"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                                 {"type": "null"}]},
        "frames": {"type": "array", "maxItems": MAX_INSPECT_FRAMES, "items": {
            **_OBJ, "required": ["t_ms", "frame", "change"],
            "properties": {"t_ms": _MS, "frame": {"type": ["integer", "null"]}, "change": {"type": ["number", "null"]}}}},
        "words": {"type": "array", "items": {
            **_OBJ, "required": ["text", "start_ms", "end_ms"], "properties": {"text": _TEXT, "start_ms": _MS, "end_ms": _MS}}},
        "ocr": {"type": "array", "items": {**_OBJ, "required": ["t_ms", "text"], "properties": {"t_ms": _MS, "text": _TEXT}}},
        "anchors": {"type": "array", "items": {
            **_OBJ, "required": ["anchor_id", "kind", "t_ms", "frame", "ref"],
            "properties": {"anchor_id": {"type": "string"}, "kind": {"type": "string"}, "t_ms": _MS,
                           "frame": {"type": ["integer", "null"]}, "ref": {"type": ["string", "null"]}}}},
        "audio": {"anyOf": [{**_OBJ, "required": ["hop_ms", "start_ms", "rms_db", "onset"],
                             "properties": {"hop_ms": {"type": "integer"}, "start_ms": _MS, "rms_db": _NUM_LIST,
                                            "onset": _NUM_LIST}},
                            {"type": "null"}]},
        "encode": {**_OBJ, "required": ["asset_id", "t0_ms", "t1_ms", "frame_times_ms", "tokens_per_frame",
                                        "high_fidelity_audio", "video_positions", "audio_positions"],
                   "properties": {"asset_id": _ID, "t0_ms": _MS, "t1_ms": _MS,
                                  "frame_times_ms": {"type": "array", "items": _MS},
                                  "tokens_per_frame": {"type": "integer"}, "high_fidelity_audio": {"type": "boolean"},
                                  "video_positions": {"type": "integer"}, "audio_positions": {"type": "integer"}}},
    },
}


def _window_problems(index: AnchorIndex, args: Mapping[str, Any]) -> list[str]:
    asset = args["asset_id"]
    if asset not in index:
        return ["the asset is not in the media index"]
    t0, t1, dur = int(args["t0_ms"]), int(args["t1_ms"]), index.duration(asset) or 0
    fps = int(args.get("fps", DEFAULT_FPS))
    out = []
    if not t0 < t1:
        out.append("t1_ms must be greater than t0_ms")
    if t1 > dur:
        out.append(f"t1_ms ({t1}) exceeds the asset duration ({dur})")
    if t1 - t0 > MAX_INSPECT_WINDOW_MS:
        out.append(f"window of {t1 - t0} ms exceeds {MAX_INSPECT_WINDOW_MS} ms; inspect shorter spans")
    if (t1 - t0) * fps > MAX_INSPECT_FRAMES * 1000:
        out.append(f"window x fps exceeds {MAX_INSPECT_FRAMES} frames; lower fps or shorten the window")
    return out


def _sample_frames(index: AnchorIndex, asset: str, t0: int, t1: int, fps: int) -> list[tuple[int, Optional[int]]]:
    """Times ``j / fps`` in ``[t0, t1)``, snapped to source frames (deduplicated) when the frame rate is known."""
    rate = index.frame_rate(asset)
    j0, j1 = -(-t0 * fps // 1000), -(-t1 * fps // 1000)
    out: list[tuple[int, Optional[int]]] = []
    seen: set[int] = set()
    for j in range(j0, j1):
        t = (j * 1000 + fps // 2) // fps
        f = None
        if rate is not None:
            f = frame_of(t, rate)
            t = frame_time(f, rate)
            if f in seen or not t0 <= t < t1:
                continue
            seen.add(f)
        if t0 <= t < t1:
            out.append((t, f))
    return out


def _series_at(series: Optional[Mapping[str, Any]], key: str, t: int) -> Optional[float]:
    if not series:
        return None
    vals = series[key]
    i = t // int(series["hop_ms"])
    return round(float(vals[i]), 4) if 0 <= i < len(vals) else None


def _audio(entry: Mapping[str, Any], t0: int, t1: int, hop_ms: int) -> Optional[dict[str, Any]]:
    env = entry.get("audio_envelope")
    if not env:
        return None
    src_hop, vals = int(env["hop_ms"]), env["rms_db"]
    rms: list[float] = []
    for s in range(t0, t1, hop_ms):
        lo, hi = s // src_hop, max(s // src_hop + 1, -(-min(s + hop_ms, t1) // src_hop))
        chunk = vals[lo:hi]
        if not chunk:
            break
        rms.append(round(sum(chunk) / len(chunk), 1))
    onset = [0.0] + [round(max(b - a, 0.0), 1) for a, b in zip(rms, rms[1:])] if rms else []
    return {"hop_ms": hop_ms, "start_ms": t0, "rms_db": rms, "onset": onset}


def inspect_media(content: Any, args: Mapping[str, Any]) -> dict[str, Any]:
    """The ``media.inspect`` result for a media-index ``content`` (raises ``ToolInputError`` on bad input)."""
    try:
        index = AnchorIndex.from_content(content)
    except ValueError:
        raise ToolInputError("the media index is invalid") from None
    problems = _window_problems(index, args)
    if problems:
        raise ToolInputError("; ".join(problems))
    asset, t0, t1 = args["asset_id"], int(args["t0_ms"]), int(args["t1_ms"])
    fps = int(args.get("fps", DEFAULT_FPS))
    tpf = int(args.get("tokens_per_frame", DEFAULT_TOKENS_PER_FRAME))
    hifi = bool(args.get("high_fidelity_audio", True))
    entry = index.entry(asset)
    frames = [{"t_ms": t, "frame": f, "change": _series_at(entry.get("frame_change"), "scores", t)}
              for t, f in _sample_frames(index, asset, t0, t1, fps)]
    words = [dict(w) for w in entry.get("words", ()) if w["end_ms"] > t0 and w["start_ms"] < t1]
    ocr = [dict(o) for o in entry.get("ocr", ()) if t0 <= o["t_ms"] < t1]
    anchors = [a.to_dict() for a in index.window(asset, t0, t1)]
    rate = AUDIO_RATES[hifi]
    audio_positions = -(-(t1 - t0) * int(rate * 100) // 100_000) if entry.get("audio_envelope") else 0
    return {
        "asset_id": asset, "t0_ms": t0, "t1_ms": t1,
        "frame_rate": list(index.frame_rate(asset)) if index.frame_rate(asset) else None,
        "frames": frames, "words": words, "ocr": ocr, "anchors": anchors,
        "audio": _audio(entry, t0, t1, int(round(1000 / rate))),
        "encode": {"asset_id": asset, "t0_ms": t0, "t1_ms": t1, "frame_times_ms": [f["t_ms"] for f in frames],
                   "tokens_per_frame": tpf, "high_fidelity_audio": hifi,
                   "video_positions": len(frames) * tpf, "audio_positions": audio_positions},
    }


def _read(args: Mapping[str, Any], ctx: ToolContext) -> Any:
    mid = args["media_index_id"]
    content = ctx.read_artifact(mid)
    if ctx.artifact_kind(mid) not in (None, MEDIA_INDEX_KIND):
        raise ToolInputError("media_index_id does not name a media index")
    return content


def _precheck(args: dict, ctx: ToolContext) -> list[str]:
    try:
        index = AnchorIndex.from_content(_read(args, ctx))
    except ToolInputError as exc:
        return [str(exc)]
    except ValueError:
        return ["the media index is invalid"]
    return _window_problems(index, args)


def _handler(args: dict, ctx: ToolContext) -> ToolResult:
    data = inspect_media(_read(args, ctx), args)
    return ToolResult(data=data, metrics={"frames": float(len(data["frames"])), "anchors": float(len(data["anchors"])),
                                          "video_positions": float(data["encode"]["video_positions"])})


def media_inspect_tool(*, cost: float = 1.0) -> ToolSpec:
    """The ``media.inspect@1`` tool spec (read-only, ``reversible_local``; free text marked untrusted)."""
    return ToolSpec(
        name="media.inspect",
        version=1,
        argument_schema=INSPECT_ARGS_SCHEMA,
        handler=_handler,
        permissions=frozenset({"media:read"}),
        timeout_class="interactive",
        side_effect=False,
        output_trust=Trust.TOOL_VERIFIED,
        reads=("media_index_id",),
        precheck=_precheck,
        output_schema=INSPECT_OUTPUT_SCHEMA,
        cost=cost,
        action_class="reversible_local",
        untrusted_output_fields=("words[].text", "ocr[].text", "anchors[].ref"),
        description=("Zoom into one asset between t0_ms and t1_ms: sampled frame times with visual change, transcript "
                     "words, on-screen text, anchored edit points and the audio envelope, plus a request to re-encode "
                     "the span at a higher frame and audio rate."),
    )


def default_tool_registry() -> ToolRegistry:
    """The first-party editing tools: ``timeline.apply_edit@2`` and ``@3`` (anchored) and ``media.inspect@1``."""
    from .timeline import anchored_edit_tool, apply_edit_tool

    reg = ToolRegistry()
    for spec in (apply_edit_tool(), anchored_edit_tool(), media_inspect_tool()):
        reg.register(spec)
    return reg
