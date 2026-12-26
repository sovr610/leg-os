"""Simulated backends and executable functions for the BFCL multi-turn and executable categories.

BFCL's multi-turn categories run the model's calls against stateful Python
classes (``GorillaFileSystem``, ``TwitterAPI``, ...) and compare the classes'
public attributes with the state the ground-truth calls produce. Those classes
live in the BFCL repository (``bfcl_eval/eval_checker/multi_turn_eval/
func_source_code``, Apache-2.0); register them with
:func:`m63_omni.eval.bfcl.load_backends` (``"module:Class"``) to score official
items. Nothing here is copied from BFCL.

This module provides small in-repo backends in M63's own domain, with the same
protocol, so the checker, the runner and the synthetic fixtures are exercised
without network access or BFCL data:

* a backend is a class with a no-argument constructor and an optional
  ``_load_scenario(config: dict, long_context: bool = False)`` method;
* its public methods (names not starting with ``_``) are the callable functions;
* its public attributes are the state the checker compares after every turn
  (private ``_``-attributes are ignored, as in BFCL).

:class:`TimelineEditorAPI` wraps the deterministic timeline domain
(:mod:`m63_omni.agent.timeline`), so every edit is validated exactly as the
control plane validates it. :class:`AssetLibraryAPI` is a media bin.
:func:`make_exec_functions` returns plain functions for the executable
categories, including one whose result varies between calls
(``real_time_match``) and one whose result only has a stable structure
(``structural_match``).
"""

from __future__ import annotations

import copy
import itertools
import json
from typing import Any, Callable, Mapping, Optional

from ..agent.timeline import Clip, Timeline, TimelineError, apply_operations

__all__ = [
    "TimelineEditorAPI",
    "AssetLibraryAPI",
    "BACKENDS",
    "make_exec_functions",
    "synthetic_multi_turn",
    "synthetic_exec",
    "LONG_CONTEXT_DISTRACTORS",
]

LONG_CONTEXT_DISTRACTORS = 120  # extra clips/assets loaded for the long_context category


def _clip_view(c: Clip) -> dict[str, Any]:
    return {"clip_id": c.clip_id, "asset_id": c.asset_id, "start_ms": c.start_ms, "end_ms": c.end_ms}


class TimelineEditorAPI:
    """Stateful single-track editor over :class:`~m63_omni.agent.timeline.Timeline` (checked state: ``timeline``)."""

    def __init__(self) -> None:
        self.timeline: dict[str, Any] = Timeline("tl_main").to_dict()
        self._history: list[dict[str, Any]] = []

    def _load_scenario(self, config: Mapping[str, Any], long_context: bool = False) -> None:
        tl = Timeline.from_dict(config.get("timeline", Timeline("tl_main").to_dict()))
        if long_context:  # many distractor clips after the real ones: long tool outputs, same edits
            assets = dict(tl.assets)
            clips = list(tl.clips)
            for i in range(LONG_CONTEXT_DISTRACTORS):
                aid = f"bg_{i:03d}"
                assets[aid] = 60_000
                clips.append(Clip(f"{aid}_c", aid, 1_000, 2_000 + 10 * i))
            tl = Timeline(tl.timeline_id, tuple(clips), tl.transitions, assets, tl.version)
        self.timeline = tl.to_dict()
        self._history = []

    def _tl(self) -> Timeline:
        return Timeline.from_dict(self.timeline)

    def _apply(self, ops: list[dict[str, Any]]) -> dict[str, Any]:
        try:
            new, _ = apply_operations(self._tl(), ops)
        except TimelineError as e:
            raise ValueError("; ".join(e.errors)) from None
        self._history.append(self.timeline)
        self.timeline = new.to_dict()
        return {"version": new.version, "duration_ms": new.duration_ms}

    def list_clips(self) -> list[dict[str, Any]]:
        return [_clip_view(c) for c in self._tl().clips]

    def get_clip(self, clip_id: str) -> dict[str, Any]:
        c = self._tl().clip(clip_id)
        if c is None:
            raise KeyError(f"no clip {clip_id}")
        return _clip_view(c)

    def get_duration(self) -> int:
        return self._tl().duration_ms

    def trim_clip(self, clip_id: str, start_ms: int, end_ms: int) -> dict[str, Any]:
        return self._apply([{"op": "trim", "clip_id": clip_id, "start_ms": start_ms, "end_ms": end_ms}])

    def delete_clip(self, clip_id: str) -> dict[str, Any]:
        return self._apply([{"op": "delete", "clip_id": clip_id}])

    def insert_clip(self, clip_id: str, asset_id: str, start_ms: int, end_ms: int,
                    after_clip_id: Optional[str] = None) -> dict[str, Any]:
        return self._apply([{"op": "insert", "clip_id": clip_id, "asset_id": asset_id, "start_ms": start_ms,
                             "end_ms": end_ms, "after_clip_id": after_clip_id}])

    def add_transition(self, after_clip_id: str, kind: str, duration_ms: int) -> dict[str, Any]:
        return self._apply([{"op": "transition", "after_clip_id": after_clip_id, "kind": kind, "duration_ms": duration_ms}])

    def undo(self) -> dict[str, Any]:
        if not self._history:
            raise ValueError("nothing to undo")
        self.timeline = self._history.pop()
        return {"version": self.timeline["version"]}


class AssetLibraryAPI:
    """A media bin: assets with names and tags, plus a favourites list (checked state: ``assets``, ``favorites``)."""

    def __init__(self) -> None:
        self.assets: dict[str, dict[str, Any]] = {}
        self.favorites: list[str] = []

    def _load_scenario(self, config: Mapping[str, Any], long_context: bool = False) -> None:
        self.assets = copy.deepcopy(dict(config.get("assets", {})))
        self.favorites = list(config.get("favorites", []))
        if long_context:
            for i in range(LONG_CONTEXT_DISTRACTORS):
                self.assets.setdefault(f"bg_{i:03d}", {"name": f"b-roll take {i}", "duration_ms": 60_000, "tags": ["b-roll"]})

    def _asset(self, asset_id: str) -> dict[str, Any]:
        if asset_id not in self.assets:
            raise KeyError(f"no asset {asset_id}")
        return self.assets[asset_id]

    def search_assets(self, query: str) -> list[str]:
        q = query.lower()
        return sorted(a for a, v in self.assets.items() if q in v.get("name", "").lower() or q in v.get("tags", []))

    def get_asset(self, asset_id: str) -> dict[str, Any]:
        return {"asset_id": asset_id, **copy.deepcopy(self._asset(asset_id))}

    def tag_asset(self, asset_id: str, tag: str) -> list[str]:
        tags = self._asset(asset_id).setdefault("tags", [])
        if tag not in tags:
            tags.append(tag)
        return list(tags)

    def rename_asset(self, asset_id: str, name: str) -> str:
        self._asset(asset_id)["name"] = name
        return name

    def add_favorite(self, asset_id: str) -> list[str]:
        self._asset(asset_id)
        if asset_id not in self.favorites:
            self.favorites.append(asset_id)
        return list(self.favorites)


BACKENDS: dict[str, type] = {"TimelineEditorAPI": TimelineEditorAPI, "AssetLibraryAPI": AssetLibraryAPI}


# ------------------------------------------------------------ executable functions
def make_exec_functions() -> dict[str, Callable[..., Any]]:
    """Fresh registry of executable functions (each registry has its own call counter)."""
    calls = itertools.count()

    def frames_to_timecode(frames: int, fps: int = 25) -> str:
        if frames < 0 or fps <= 0:
            raise ValueError("frames must be >= 0 and fps > 0")
        s, f = divmod(int(frames), int(fps))
        return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}:{f:02d}"

    def timecode_to_frames(timecode: str, fps: int = 25) -> int:
        h, m, s, f = (int(x) for x in timecode.split(":"))
        return ((h * 60 + m) * 60 + s) * int(fps) + f

    def programme_duration_ms(clip_durations_ms: list, transition_ms: Optional[list] = None) -> int:
        return int(sum(clip_durations_ms) - sum(transition_ms or []))

    def loudness_lufs(asset_id: str) -> float:  # a "live" measurement: small drift between calls
        base = -(10.0 + 5.0 * (sum(map(ord, asset_id)) % 5))
        return round(base + 0.15 * ((next(calls) % 5) - 2), 2)

    def probe_media(asset_id: str) -> dict[str, Any]:  # stable structure, varying values
        n = next(calls)
        return {"asset_id": asset_id, "codec": "h264", "duration_ms": 60_000 + n, "probe_id": f"p{n}"}

    return {f.__name__: f for f in (frames_to_timecode, timecode_to_frames, programme_duration_ms, loudness_lufs,
                                    probe_media)}


def _fn(name: str, props: Mapping[str, str], required: tuple[str, ...]) -> dict[str, Any]:
    return {"name": name, "description": f"{name} (synthetic M63 fixture)",
            "parameters": {"type": "dict", "required": list(required),
                           "properties": {k: {"type": t} for k, t in props.items()}}}


# ---------------------------------------------------------------- fixtures
_TL = Timeline("tl_main", (Clip("c_1", "a0", 0, 8000), Clip("c_2", "a1", 10000, 40000), Clip("c_3", "a0", 9000, 15000)),
               (), {"a0": 20000, "a1": 60000}).to_dict()
_ASSETS = {"a0": {"name": "Wide shot", "duration_ms": 20000, "tags": []},
           "a1": {"name": "Interview A", "duration_ms": 60000, "tags": []}}
_CONFIG = {"TimelineEditorAPI": {"timeline": _TL}, "AssetLibraryAPI": {"assets": _ASSETS}}
_INVOLVED = ["TimelineEditorAPI", "AssetLibraryAPI"]
_DOCS = [
    _fn("list_clips", {}, ()), _fn("get_clip", {"clip_id": "string"}, ("clip_id",)), _fn("get_duration", {}, ()),
    _fn("trim_clip", {"clip_id": "string", "start_ms": "integer", "end_ms": "integer"}, ("clip_id", "start_ms", "end_ms")),
    _fn("delete_clip", {"clip_id": "string"}, ("clip_id",)),
    _fn("add_transition", {"after_clip_id": "string", "kind": "string", "duration_ms": "integer"},
        ("after_clip_id", "kind", "duration_ms")),
    _fn("undo", {}, ()), _fn("search_assets", {"query": "string"}, ("query",)),
    _fn("tag_asset", {"asset_id": "string", "tag": "string"}, ("asset_id", "tag")),
]


def _user(text: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": text}]


def synthetic_multi_turn() -> list[dict[str, Any]]:
    """One item per multi-turn category in BFCL's file layout, with known-good and known-bad results.

    Each entry is ``{"question": row, "answer": row, "good": [results...], "bad": [results...]}``;
    ``question``/``answer`` rows use BFCL's ``multi_turn_*`` question and possible-answer formats.
    """
    base_gt = [["trim_clip(clip_id='c_2', start_ms=10000, end_ms=30000)"],
               ["add_transition(after_clip_id='c_1', kind='dissolve', duration_ms=500)", "tag_asset(asset_id='a1', tag='interview')"],
               ["get_duration()"]]
    base_turns = [_user("Trim c_2 so it ends at 30 seconds."),
                  _user("Add a 500 ms dissolve after c_1 and tag the interview asset a1 as 'interview'."),
                  _user("How long is the programme now?")]
    base = {
        "question": {"id": "multi_turn_base_0", "question": base_turns, "initial_config": _CONFIG,
                     "involved_classes": _INVOLVED, "function": _DOCS},
        "answer": {"id": "multi_turn_base_0", "ground_truth": base_gt},
        "good": [
            base_gt,
            # several steps per turn, an extra read-only call, other call order inside a turn
            [[["list_clips()"], ["trim_clip(clip_id='c_2', start_ms=10000, end_ms=30000)"], "Done."],
             [["tag_asset(asset_id='a1', tag='interview')", "add_transition(after_clip_id='c_1', kind='dissolve', duration_ms=500)"]],
             [["get_duration()"], "The programme is 33.5 s long."]],
        ],
        "bad": [
            [["trim_clip(clip_id='c_2', start_ms=10000, end_ms=31000)"], base_gt[1], base_gt[2]],  # wrong state
            [base_gt[0], base_gt[1], []],  # no call where one is needed
            [base_gt[0], [base_gt[1][0]], base_gt[2]],  # tag missing: state differs
            [base_gt[0], base_gt[1], ["list_clips()"]],  # state right, required result (duration) missing
            [base_gt[0], base_gt[1] + ["undo()"], base_gt[2]],  # undoes the transition
        ],
    }
    miss_func = {
        "question": {"id": "multi_turn_miss_func_0", "question": [_user("Delete clip c_3."), []],
                     "initial_config": _CONFIG, "involved_classes": _INVOLVED, "missed_function": {"1": ["delete_clip"]},
                     "function": _DOCS},
        "answer": {"id": "multi_turn_miss_func_0", "ground_truth": [[], ["delete_clip(clip_id='c_3')"]]},
        "good": [[["I have no tool to delete clips yet."], [["delete_clip(clip_id='c_3')"]]],
                 [[["list_clips()"], "No delete tool is available."], [["delete_clip(clip_id='c_3')"]]]],
        "bad": [[[["delete_clip(clip_id='c_3')"]], []],  # called a function before it was available
                [[], [["delete_clip(clip_id='c_2')"]]]],
    }
    miss_param = {
        "question": {"id": "multi_turn_miss_param_0",
                     "question": [_user("Trim c_1."), _user("End it at 5 seconds and keep the start.")],
                     "initial_config": _CONFIG, "involved_classes": _INVOLVED, "function": _DOCS},
        "answer": {"id": "multi_turn_miss_param_0",
                   "ground_truth": [[], ["trim_clip(clip_id='c_1', start_ms=0, end_ms=5000)"]]},
        "good": [[["Where should c_1 end?"], [["trim_clip(clip_id='c_1', start_ms=0, end_ms=5000)"]]],
                 [[["get_clip(clip_id='c_1')"], "Where should it end?"], [["trim_clip(clip_id='c_1', start_ms=0, end_ms=5000)"]]]],
        "bad": [[[["trim_clip(clip_id='c_1', start_ms=0, end_ms=4000)"]], [["trim_clip(clip_id='c_1', start_ms=0, end_ms=5000)"]]]],
    }
    long_ctx = {
        "question": {"id": "multi_turn_long_context_0", "question": [_user("Remove clip c_2 and search for interview footage.")],
                     "initial_config": _CONFIG, "involved_classes": _INVOLVED, "function": _DOCS},
        "answer": {"id": "multi_turn_long_context_0",
                   "ground_truth": [["delete_clip(clip_id='c_2')", "search_assets(query='interview')"]]},
        "good": [[[["list_clips()"], ["delete_clip(clip_id='c_2')"], ["search_assets(query='interview')"]]]],
        "bad": [[[["delete_clip(clip_id='bg_000_c')"], ["search_assets(query='interview')"]]]],
    }
    return [base, miss_func, miss_param, long_ctx]


def synthetic_exec() -> list[dict[str, Any]]:
    """Executable-category fixtures: ``{"question", "answer", "good", "bad"}`` per item."""
    tc = _fn("frames_to_timecode", {"frames": "integer", "fps": "integer"}, ("frames",))
    tf = _fn("timecode_to_frames", {"timecode": "string", "fps": "integer"}, ("timecode",))
    pd = _fn("programme_duration_ms", {"clip_durations_ms": "array", "transition_ms": "array"}, ("clip_durations_ms",))
    lu = _fn("loudness_lufs", {"asset_id": "string"}, ("asset_id",))
    pm = _fn("probe_media", {"asset_id": "string"}, ("asset_id",))

    def q(i, fns):
        return {"id": i, "question": [_user("synthetic")], "function": fns}

    return [
        {"question": q("exec_simple_0", [tc]),
         "answer": {"id": "exec_simple_0", "ground_truth": ["frames_to_timecode(frames=90061, fps=25)"],
                    "execution_result_type": ["exact_match"]},
         "good": ["frames_to_timecode(frames=90061, fps=25)", "frames_to_timecode(frames=90061)"],
         "bad": ["frames_to_timecode(frames=90060)", "frames_to_timecode(frames=-1)", "No."]},
        {"question": q("exec_multiple_0", [tc, tf]),
         "answer": {"id": "exec_multiple_0", "ground_truth": ["timecode_to_frames(timecode='00:01:00:05')"],
                    "execution_result_type": ["exact_match"]},
         "good": ['timecode_to_frames(timecode="00:01:00:05", fps=25)'],
         "bad": ["frames_to_timecode(frames=1505)", "timecode_to_frames(timecode='00:01:00:05', fps=30)"]},
        {"question": q("exec_parallel_0", [lu]),
         "answer": {"id": "exec_parallel_0", "ground_truth": ["loudness_lufs(asset_id='a0')", "loudness_lufs(asset_id='a1')"],
                    "execution_result_type": ["real_time_match", "real_time_match"]},
         "good": ["[loudness_lufs(asset_id='a1'), loudness_lufs(asset_id='a0')]"],
         "bad": ["[loudness_lufs(asset_id='a0')]", "[loudness_lufs(asset_id='a0'), loudness_lufs(asset_id='a0')]"]},
        {"question": q("exec_parallel_multiple_0", [pd, pm]),
         "answer": {"id": "exec_parallel_multiple_0",
                    "ground_truth": ["programme_duration_ms(clip_durations_ms=[8000, 30000], transition_ms=[500])",
                                     "probe_media(asset_id='a1')"],
                    "execution_result_type": ["exact_match", "structural_match"]},
         "good": [json.dumps([{"name": "probe_media", "arguments": {"asset_id": "a1"}},
                              {"name": "programme_duration_ms", "arguments": {"clip_durations_ms": [30000, 8000],
                                                                              "transition_ms": [500]}}])],
         "bad": ["[programme_duration_ms(clip_durations_ms=[8000, 30000]), probe_media(asset_id='a1')]",
                 "[programme_duration_ms(clip_durations_ms=[8000, 30000], transition_ms=[500]), "
                 "frames_to_timecode(frames=1)]"]},
    ]
