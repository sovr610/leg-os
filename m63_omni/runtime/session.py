"""Sessions: working context + bounded neural memory + authoritative event log (§6, §14, Appendix A).

State layers (blueprint §6 table):

* working context — :class:`HybridCache` (GDN state + GQA KV), exact for one
  model version, recomputable by replaying the event log;
* session neural memory — per-anchor :class:`MemoryState`, a disposable
  accelerator snapshotted with model/tokenizer/event IDs;
* authoritative event log — :class:`EventLog`, the source of truth. Raw media
  lives in a tenant-scoped content-addressed :class:`ArtifactStore`; events
  carry only typed references (hashes) and preprocessing parameters (§10).

Governance rules implemented here:

* memory updates happen only at ``update_segment_tokens`` boundaries of
  *ingested* content, never during generation (memory is frozen while decoding);
* a segment containing untrusted content never writes persistent memory (it may
  still inform the current task through the working context);
* branches are valid only at committed events; a fork or branch switch restores
  the nearest checkpoint on the branch lineage and replays the remaining events
  from the log — it never invents a partial state;
* delete removes all three forms on every branch (plus this session's media
  blobs and the state of its live forks) and is verifiable;
  :meth:`Session.forget` deletes some events, drops every state form that saw
  them and re-compacts the branch at once, so the session stays usable;
* an ingest that fails (unserialisable payload, context overflow, log error)
  leaves no trace: the working context, memory and media store are as before;
* a model or tokenizer upgrade invalidates memory snapshots and prefix keys:
  ``model_version`` covers the config and the weights (:func:`weights_digest`);
* a ``context_compaction`` event (:mod:`runtime.compaction`) is a derived view:
  when the latest one on the lineage is still valid, the working context is
  rebuilt from its recipe (pinned events, summary tokens, recent events) plus
  everything after it; when it is invalid (a cited event was deleted, the
  tokenizer changed) replay falls back to the raw events, or, when those no
  longer fit the model context, raises :class:`CompactionError` until the branch
  is compacted afresh. A compaction resets neural memory (the summary replaces
  it; recipe positions short of a whole memory segment are dropped, never
  written), and checkpoints are only restored under the compaction they were
  taken with;
* a memory segment is written only if every position in it was ingested with
  ``allow_memory_write`` (and none of it is untrusted).

The session can share its :class:`EventLog` with the agent control plane, so
plans, receipts, ingests, and model output form one authoritative history; see
``runtime.planner``.
"""

from __future__ import annotations

import hashlib
import io
import time
import weakref
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np
import torch

from ..agent.artifacts import ArtifactStore
from ..common import Modality, Trust, canonical_json, content_hash
from ..model.cache import HybridCache
from ..model.interleave import AVPart, ImagePart, Part, TextPart, build_sequence
from ..model.m63 import M63Omni
from ..model.memory import MemoryState
from ..model.trust import trust_ids_from_labels
from .compaction import (
    CompactionError,
    active_compaction,
    compact_session,
    compaction_point,
    compaction_status,
    context_positions,
    is_context_event,
)
from .event_log import COMPACTION_KIND, MAIN_BRANCH, Event, EventLog, EventLogError, TenantIsolationError
from .prefix_cache import PrefixKey, trust_digest


class IncompatibleSnapshotError(RuntimeError):
    pass


class SessionDeletedError(RuntimeError):
    pass


@dataclass
class Checkpoint:
    event_id: str
    cache: Optional[HybridCache]
    memory: Optional[dict[int, MemoryState]]
    buffer: dict[int, list[torch.Tensor]]
    buffer_trust: list[str]
    last_logits: Optional[torch.Tensor]
    compaction: Optional[str] = None  # the context_compaction event this state was rebuilt from (None: raw replay)
    buffer_write: list[bool] = field(default_factory=list)  # per buffered position: may it be written to memory


@dataclass
class _MemoryUpdate:
    anchor_ids: list[int]
    written: bool
    reason: str
    info: dict = field(default_factory=dict)


def _clone_mem(mem: Optional[dict[int, MemoryState]]) -> Optional[dict[int, MemoryState]]:
    return None if mem is None else {i: s.clone() for i, s in mem.items()}


def _memory_digest(mem: Optional[dict[int, MemoryState]]) -> Optional[str]:
    """Digest of every memory tensor the model reads or updates: fast weights, their momentum, the segment summary
    (:meth:`Session.memory_hash` covers the fast weights only)."""
    if mem is None:
        return None
    return content_hash([[i] + [content_hash(t.detach().float().cpu().contiguous().numpy().tobytes())
                                for t in (s.W1, s.W2, s.S1, s.S2, s.summary)] for i, s in sorted(mem.items())])


def tensor_to_bytes(t: torch.Tensor) -> bytes:
    """Deterministic ``.npy`` encoding (no pickle) used for media blobs."""
    buf = io.BytesIO()
    np.save(buf, t.detach().cpu().contiguous().numpy(), allow_pickle=False)
    return buf.getvalue()


def bytes_to_tensor(data: bytes) -> torch.Tensor:
    return torch.from_numpy(np.load(io.BytesIO(data), allow_pickle=False).copy())


def _least_trusted(labels: Sequence[str]) -> Trust:
    return max((Trust(t) for t in labels), key=lambda t: t.rank, default=Trust.USER)


_WEIGHTS_DIGESTS: "weakref.WeakKeyDictionary[torch.nn.Module, tuple[tuple, str]]" = weakref.WeakKeyDictionary()


def weights_digest(model: torch.nn.Module) -> str:
    """``sha256:`` digest of every tensor in ``model.state_dict()`` (name, dtype, shape, bytes).

    Cached per model and recomputed only when a tensor is replaced or modified in place (its storage or
    version counter changes: training steps, ``load_state_dict``), so sessions on one model pay for it once."""
    sd = model.state_dict(keep_vars=True)
    try:
        key: Optional[tuple] = tuple((name, t.data_ptr(), t._version, str(t.dtype), tuple(t.shape))
                                     for name, t in sd.items())
    except RuntimeError:  # inference-mode tensors have no version counter: never cache
        key = None
    hit = _WEIGHTS_DIGESTS.get(model)
    if key is not None and hit is not None and hit[0] == key:
        return hit[1]
    h = hashlib.sha256()
    for name, t in sd.items():
        h.update(canonical_json([name, str(t.dtype), list(t.shape)]).encode("utf-8"))
        h.update(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    digest = "sha256:" + h.hexdigest()
    if key is not None:
        _WEIGHTS_DIGESTS[model] = (key, digest)
    return digest


class _Family:
    """What a session shares with its forks (one session ID, one log): checkpoints and the live members, so a
    deletion through any of them reaches the state all of them hold."""

    def __init__(self) -> None:
        self.checkpoints: dict[str, Checkpoint] = {}
        self.members: "weakref.WeakSet[Session]" = weakref.WeakSet()


def _ingest_blobs(events) -> set[str]:
    """Media blob hashes the ingest events among ``events`` reference."""
    return {h for e in events if e.kind == "ingest" for s in e.payload.get("multimodal", []) for h in _spec_blobs(s)}


class Session:
    def __init__(
        self,
        model: M63Omni,
        tenant_id: str,
        session_id: str,
        *,
        event_log: Optional[EventLog] = None,
        branch_id: str = MAIN_BRANCH,
        tokenizer_version: str = "bpe-v0",
        memory_enabled: bool = True,
        clock: Callable[[], float] = time.time,
        ttl_seconds: Optional[float] = None,
        artifact_store: Optional[ArtifactStore] = None,
        announce_attach: bool = False,
        text_encoder: Optional[Callable[[str], Sequence[int]]] = None,
        loop_passes: Optional[int] = None,
        model_version: Optional[str] = None,
        _family: Optional[_Family] = None,
    ) -> None:
        """``model_version`` names the weights for memory snapshots and prefix keys (e.g. a checkpoint hash); by
        default it is a digest of the config fingerprint and :func:`weights_digest`, so two checkpoints of one
        architecture never share a snapshot or a prefix-cache entry."""
        self.model = model
        self.text_encoder = text_encoder  # spells text timestamps (multimodal.timestamp_mode: text)
        # Passes over the looped block for new state; a logged loop_passes note overrides it on replay.
        self._base_passes = model.resolve_loop_passes(loop_passes, None)
        self.loop_passes = self._base_passes
        self.tenant_id, self.session_id, self.branch_id = tenant_id, session_id, branch_id
        self.model_version = (model_version if model_version is not None
                              else content_hash([model.cfg.fingerprint(), weights_digest(model)]))
        self.tokenizer_version = tokenizer_version
        self.memory_enabled = memory_enabled and model.cfg.memory.enabled
        self.clock = clock
        self.ttl = ttl_seconds if ttl_seconds is not None else model.cfg.runtime.session_ttl_seconds
        self.last_active = clock()
        self.deleted = False
        self.store = artifact_store if artifact_store is not None else ArtifactStore()
        self._released: dict[str, bool] = {}
        new_log = event_log is None
        self.log = event_log if event_log is not None else EventLog(tenant_id, session_id, clock=clock)
        if self.log.tenant_id != tenant_id:
            raise TenantIsolationError("event log belongs to another tenant")
        self._family = _family if _family is not None else _Family()
        self._family.members.add(self)
        self.checkpoints: dict[str, Checkpoint] = self._family.checkpoints
        self._reset_state()
        meta = {"model_version": self.model_version, "tokenizer_version": tokenizer_version,
                "memory_enabled": self.memory_enabled}
        if new_log:
            self.log.append("session_start", meta, branch_id=branch_id)
        elif announce_attach:
            self.log.append("note", {"runtime_attached": meta}, branch_id=branch_id)

    # ------------------------------------------------------------------ state
    def _reset_state(self) -> None:
        self.cache: Optional[HybridCache] = None
        self.memory = self._fresh_memory() if self.memory_enabled else None
        self._buffer: dict[int, list[torch.Tensor]] = {i: [] for i in self.model.anchor_indices}
        self._buffer_trust: list[str] = []
        self._buffer_write: list[bool] = []  # allow_memory_write of each buffered position (gates whole segments)
        self._last_logits: Optional[torch.Tensor] = None
        self._pending_assistant: list[int] = []
        self._compaction_id: Optional[str] = None

    def _fresh_memory(self) -> dict[int, MemoryState]:
        mem = self.model.init_memory(1)
        for s in mem.values():
            s.meta.update({"model_version": self.model_version, "tokenizer_version": self.tokenizer_version})
        return mem

    def _frozen(self) -> Optional[dict[int, MemoryState]]:
        return None if self.memory is None else {i: MemoryState(**{**s.__dict__, "frozen": True}) for i, s in self.memory.items()}

    def _alive(self) -> None:
        if self.deleted:
            raise SessionDeletedError(f"session {self.session_id} was deleted")
        self.last_active = self.clock()
        if self.cache is None and self._has_content():
            self._rebuild(self.branch_id, use_checkpoints=True)  # state was reclaimed; rebuild from the log

    def _has_content(self) -> bool:
        return any(e.kind == "ingest" or (e.kind == "note" and e.payload.get("role") == "assistant")
                   for e in self.log.replay(self.branch_id))

    def _live_state(self) -> tuple:
        """References to the live state, for :meth:`_set_live_state` to undo a failed operation. The model forward
        and memory updates return new objects and never modify these in place, so no copy of the cache is needed."""
        return (self.cache, None if self.memory is None else dict(self.memory),
                {i: list(v) for i, v in self._buffer.items()}, list(self._buffer_trust), list(self._buffer_write),
                self._last_logits, list(self._pending_assistant), self._compaction_id, self.loop_passes)

    def _set_live_state(self, saved: tuple) -> None:
        (self.cache, self.memory, self._buffer, self._buffer_trust, self._buffer_write, self._last_logits,
         self._pending_assistant, self._compaction_id, self.loop_passes) = saved

    def _release_unused(self, hashes) -> None:
        """Release this session's reference to media blobs no surviving ingest in the log uses."""
        for h in set(hashes) - _ingest_blobs(self.log.events(tenant_id=self.tenant_id)):
            self.store.release(self.tenant_id, h, self.session_id)

    def _logged_ingest(self, process: Callable[[], list["_MemoryUpdate"]], *, segment_hash: str, asset_refs: list[str],
                       trust: Trust, preprocessing: Optional[dict], extra: dict,
                       blobs: Sequence[tuple[str, bytes]] = ()) -> Event:
        """Run ``process`` (the model over the new positions), store ``blobs`` and log the ingest, all or nothing.

        The payload is serialised before anything changes (a value JSON cannot encode fails here, not after the
        forward); if the forward, the blob store or the log append fails, the working context and memory are put
        back and blobs this ingest stored that no logged ingest uses are released, so no state or media exists that
        the authoritative log does not record."""
        canonical_json([segment_hash, asset_refs, preprocessing or {}, extra])  # raises TypeError before any change
        saved, stored = self._live_state(), []
        try:
            updates = process()
            for kind, data in blobs:
                stored.append(self.store.put_bytes(self.tenant_id, kind, data, owner=self.session_id))
            ev = self.log.append_ingest(segment_hash=segment_hash, asset_refs=asset_refs, trust=trust,
                                        preprocessing=preprocessing, branch_id=self.branch_id, extra=extra)
        except BaseException:
            self._set_live_state(saved)
            self._release_unused(stored)
            raise
        self._log_memory_updates(ev, updates)
        self._checkpoint()
        return ev

    @property
    def tokens(self) -> int:
        return 0 if self.cache is None else self.cache.next_pos

    # ---------------------------------------------------------------- forward
    @torch.no_grad()
    def _forward(self, ids: Optional[list[int]] = None, embeds: Optional[torch.Tensor] = None,
                 modality_ids: Optional[torch.Tensor] = None, memory=None, trust: Optional[Sequence[str]] = None,
                 ngram_ids: Optional[torch.Tensor] = None):
        """``trust``: one label per position (None = model output, read as USER), passed to the model as
        ``trust_ids`` so trust conditioning sees the same labels on first ingest, replay and forks."""
        dev = self.model.embed.weight.device
        x = None if ids is None else torch.tensor([ids], dtype=torch.long, device=dev)
        trust_ids = None if trust is None else trust_ids_from_labels(trust, dev)
        out = self.model(x, inputs_embeds=embeds, modality_ids=modality_ids, cache=self.cache, use_cache=True,
                         memory=memory, memory_enabled=self.memory_enabled, loop_passes=self.loop_passes,
                         trust_ids=trust_ids, ngram_ids=ngram_ids)
        self.cache = out.cache
        self._last_logits = out.logits[:, -1]
        return out

    @torch.no_grad()
    def _process(self, trust: Sequence[str], allow_memory_write: bool, *, ids: Optional[list[int]] = None,
                 embeds: Optional[torch.Tensor] = None, modality_ids: Optional[torch.Tensor] = None,
                 ngram_ids: Optional[torch.Tensor] = None) -> list[_MemoryUpdate]:
        out = self._forward(ids, embeds, modality_ids, memory=self.memory, trust=trust, ngram_ids=ngram_ids)
        updates: list[_MemoryUpdate] = []
        if not self.memory_enabled:
            return updates
        for i in self.model.anchor_indices:
            self._buffer[i].append(out.anchor_hidden[i][0])
        self._buffer_trust.extend(trust)
        self._buffer_write.extend([allow_memory_write] * len(trust))
        S = self.model.cfg.memory.update_segment_tokens
        while len(self._buffer_trust) >= S:
            seg_trust, seg_write = self._buffer_trust[:S], self._buffer_write[:S]
            self._buffer_trust, self._buffer_write = self._buffer_trust[S:], self._buffer_write[S:]
            segs = {}
            for i in self.model.anchor_indices:
                h = torch.cat(self._buffer[i], dim=0)
                segs[i], rest = h[:S], h[S:]
                self._buffer[i] = [rest] if rest.shape[0] else []
            untrusted = any(not Trust(t).may_write_persistent_memory for t in seg_trust)
            # a segment is written only if every position in it may be (positions buffered by an earlier call
            # carry that call's allow_memory_write, not the one that completes the segment)
            if not all(seg_write) or untrusted:
                reason = "untrusted_content_quarantined" if untrusted else "write_not_allowed"
                updates.append(_MemoryUpdate(list(segs), False, reason))
                continue
            info = {}
            for i, h in segs.items():
                self.memory[i], inf = self.model.memory[str(i)].update(self.memory[i], h.unsqueeze(0).detach())
                info[i] = {k: float(v.mean()) for k, v in inf.items()}
            updates.append(_MemoryUpdate(list(segs), True, "segment_boundary", info))
        return updates

    def _log_memory_updates(self, ev: Event, updates: list[_MemoryUpdate]) -> None:
        for u in updates:
            if u.written:
                self.log.append("memory_snapshot", {"parent_event": ev.event_id, "anchors": u.anchor_ids,
                                                    "state_hash": self.memory_hash(), "info": u.info},
                                branch_id=self.branch_id)
            else:
                self.log.append("note", {"memory_write": "skipped", "reason": u.reason, "parent_event": ev.event_id},
                                branch_id=self.branch_id)

    # ----------------------------------------------------------------- ingest
    def ingest(
        self,
        token_ids: Sequence[int],
        *,
        trust: Trust = Trust.USER,
        asset_refs: Sequence[str] = (),
        preprocessing: Optional[dict] = None,
        allow_memory_write: bool = True,
    ) -> Event:
        """Append text/tool tokens to the session. Returns the authoritative ingest event.

        All or nothing: if the payload cannot be logged (e.g. a numpy scalar in ``preprocessing``), the forward
        fails or the log refuses the event, the session is left as it was."""
        self._alive()
        self.commit_assistant()
        ids = [int(t) for t in token_ids]
        if not ids:
            raise ValueError("empty ingest")
        labels = [trust.value] * len(ids)
        return self._logged_ingest(
            lambda: self._process(labels, allow_memory_write, ids=ids), segment_hash=content_hash(ids),
            asset_refs=list(asset_refs), trust=trust, preprocessing=preprocessing,
            extra={"tokens": ids, "allow_memory_write": allow_memory_write})

    def ingest_media(self, parts: Sequence[Part], *, allow_memory_write: bool = True) -> Event:
        """Encode and append interleaved text/image/audio/video parts (§5).

        Raw tensors go to the artifact store; the ingest event records only blob
        hashes and preprocessing parameters, so replay rebuilds identical state.
        The blobs are stored only once the forward has succeeded, and released
        again if the event cannot be logged (see :meth:`_logged_ingest`).
        """
        self._alive()
        self.commit_assistant()
        if self.model.multimodal is None:
            raise ValueError("model was built without the multimodal front end")
        blobs: list[tuple[str, bytes]] = []
        specs = [self._part_spec(p, blobs) for p in parts]
        seq = build_sequence(self.model, parts, text_encoder=self.text_encoder)
        mm = self.model.cfg.multimodal
        return self._logged_ingest(
            lambda: self._process(seq.trust, allow_memory_write, embeds=seq.inputs_embeds,
                                  modality_ids=seq.modality_ids, ngram_ids=seq.input_ids),
            segment_hash=seq.content_hash, asset_refs=[h for s in specs for h in _spec_blobs(s)],
            trust=_least_trusted(seq.trust),
            preprocessing={"patch": mm.patch_size, "sr": mm.audio_sample_rate, "hop_ms": mm.hop_ms, "mel_bins": mm.mel_bins},
            extra={"multimodal": specs, "positions": seq.length, "allow_memory_write": allow_memory_write},
            blobs=blobs)

    @staticmethod
    def _blob(blobs: list[tuple[str, bytes]], kind: str, t: torch.Tensor) -> str:
        """Queue ``t`` for the artifact store; returns the hash :meth:`ArtifactStore.put_bytes` will give it."""
        data = tensor_to_bytes(t)
        blobs.append((kind, data))
        return content_hash(data)

    def _part_spec(self, p: Part, blobs: list[tuple[str, bytes]]) -> dict:
        """The logged spec of one part; its media tensors are queued on ``blobs`` (stored by :meth:`_logged_ingest`)."""
        if isinstance(p, TextPart):
            return {"type": "text", "ids": [int(t) for t in p.ids], "trust": p.trust.value}
        if isinstance(p, ImagePart):
            return {"type": "image", "blob": self._blob(blobs, "image", p.image), "n_tokens": p.n_tokens,
                    "asset_id": p.asset_id, "trust": p.trust.value}
        if isinstance(p, AVPart):
            spec = {
                "type": "av", "asset_id": p.asset_id,
                "frames": None if p.frames is None else self._blob(blobs, "video_frames", p.frames),
                "frame_times_ms": None if p.frame_times_ms is None else [int(x) for x in p.frame_times_ms.tolist()],
                "audio": None if p.audio is None else self._blob(blobs, "audio", p.audio),
                "tokens_per_frame": p.tokens_per_frame, "window_ms": p.window_ms,
                "hifi": p.high_fidelity_audio, "trust": p.trust.value,
            }
            if p.start_ms:  # inspected sub-spans (media.inspect) sit on the asset clock
                spec["start_ms"] = int(p.start_ms)
            return spec
        raise TypeError(f"unknown part {type(p).__name__}")

    def _load_part(self, s: dict) -> Part:
        get = lambda h: bytes_to_tensor(self.store.get_bytes(self.tenant_id, h)[1])  # noqa: E731
        trust = Trust(s["trust"])
        if s["type"] == "text":
            return TextPart(s["ids"], trust)
        if s["type"] == "image":
            return ImagePart(get(s["blob"]), s["n_tokens"], s["asset_id"], trust)
        return AVPart(
            s["asset_id"],
            frames=None if s["frames"] is None else get(s["frames"]),
            frame_times_ms=None if s["frame_times_ms"] is None else torch.tensor(s["frame_times_ms"]),
            audio=None if s["audio"] is None else get(s["audio"]),
            tokens_per_frame=s["tokens_per_frame"], window_ms=s["window_ms"],
            high_fidelity_audio=s["hifi"], trust=trust, start_ms=int(s.get("start_ms", 0)),
        )

    # ------------------------------------------------- assistant-side decoding
    def next_logits(self) -> torch.Tensor:
        """Logits for the next token given everything in the working context. [1, V]"""
        self._alive()
        if self._last_logits is None:
            raise RuntimeError("nothing to continue from; ingest a prompt first")
        return self._last_logits

    def feed(self, token_ids: Sequence[int]) -> None:
        """Append model-output tokens (memory frozen). They are logged on :meth:`commit_assistant`."""
        self._alive()
        ids = [int(t) for t in token_ids]
        if ids:
            self._forward(ids, memory=self._frozen())
            self._pending_assistant.extend(ids)

    @torch.no_grad()
    def score(self, token_ids: Sequence[int]) -> float:
        """Log-probability of ``token_ids`` as the next tokens, without changing any state."""
        ids = [int(t) for t in token_ids]
        if not ids:
            return 0.0
        logp = torch.log_softmax(self.next_logits()[0].float(), -1)[ids[0]].item()
        if len(ids) > 1:
            x = torch.tensor([ids[:-1]], device=self.model.embed.weight.device)
            out = self.model(x, cache=self.cache, use_cache=True, memory=self._frozen(), memory_enabled=self.memory_enabled,
                             loop_passes=self.loop_passes)
            lp = torch.log_softmax(out.logits[0].float(), -1)
            logp += float(lp[torch.arange(len(ids) - 1), torch.tensor(ids[1:])].sum())
        return logp

    def commit_assistant(self, meta: Optional[dict] = None) -> Optional[Event]:
        """Log pending model-output tokens as one untrusted assistant note and checkpoint."""
        if not self._pending_assistant:
            return None
        payload = {"role": "assistant", "tokens": list(self._pending_assistant), **(meta or {})}
        self._pending_assistant = []
        ev = self.log.append("note", payload, branch_id=self.branch_id, trust=Trust.UNTRUSTED)
        self._checkpoint()
        return ev

    @torch.no_grad()
    def _decode(self, n: int, temperature: float, generator: Optional[torch.Generator], eos_id: Optional[int]) -> list[int]:
        produced: list[int] = []
        for _ in range(n):
            logits = self.next_logits()[0]
            if temperature > 0:
                tok = int(torch.multinomial(torch.softmax(logits.float() / temperature, -1), 1, generator=generator))
            else:
                tok = int(logits.argmax())
            produced.append(tok)
            self.feed([tok])
            if eos_id is not None and tok == eos_id:
                break
        return produced

    def generate(self, max_new_tokens: int, *, temperature: float = 0.0, generator: Optional[torch.Generator] = None,
                 eos_id: Optional[int] = None) -> list[int]:
        """Decode with neural memory frozen. Output is unverified prose: it is logged as
        untrusted and never feeds the memory-write buffer."""
        self._alive()
        self.commit_assistant()
        produced = self._decode(max_new_tokens, temperature, generator, eos_id)
        self.commit_assistant()
        return produced

    # -------------------------------------------------------------- branching
    def _checkpoint(self) -> None:
        head = self.log.head(self.branch_id)
        if head is None:
            return
        self.checkpoints[head.event_id] = Checkpoint(
            head.event_id,
            None if self.cache is None else self.cache.clone(),
            _clone_mem(self.memory),
            {i: [t.clone() for t in v] for i, v in self._buffer.items()},
            list(self._buffer_trust),
            None if self._last_logits is None else self._last_logits.clone(),
            self._compaction_id,
            list(self._buffer_write),
        )

    def _restore(self, cp: Checkpoint) -> None:
        self.cache = None if cp.cache is None else cp.cache.clone()
        self.memory = _clone_mem(cp.memory)
        self._buffer = {i: [t.clone() for t in v] for i, v in cp.buffer.items()}
        self._buffer_trust = list(cp.buffer_trust)
        self._buffer_write = list(cp.buffer_write)
        self._last_logits = None if cp.last_logits is None else cp.last_logits.clone()
        self._pending_assistant = []
        self._compaction_id = cp.compaction

    def set_loop_passes(self, passes: int, *, reason: str = "think_harder") -> Optional[Event]:
        """Switch how often the looped block runs, e.g. to "think harder" before escalating.

        Earlier tokens have no cache for the other pass count, so the working
        context and memory are rebuilt from the event log with the new count (a
        re-prefill of the whole session). The switch is logged, so replay and
        forks taken after it reproduce it. Returns the logged event, or None if
        nothing changed.
        """
        self._alive()
        self.model.resolve_loop_passes(passes, None)  # validates
        if passes == self.loop_passes:
            return None
        self.commit_assistant()
        ev = self.log.append("note", {"loop_passes": int(passes), "reason": reason}, branch_id=self.branch_id)
        self._rebuild(self.branch_id, use_checkpoints=True)
        self._checkpoint()
        return ev

    def think_harder(self) -> Optional[Event]:
        """Run the looped block the maximum number of times for the rest of this session."""
        return self.set_loop_passes(self.model.cfg.loop.max_passes if self.model.cfg.loop.enabled else 1)

    @torch.no_grad()
    def _rebuild(self, branch_id: str, *, use_checkpoints: bool) -> None:
        """Restore the nearest checkpoint on ``branch_id``'s lineage, then replay later events.

        The whole replay runs at the pass count of the last ``loop_passes`` note in
        the lineage (else the session default); checkpoints taken at another count
        are skipped.

        Raises :class:`CompactionError` (state left empty) when no compaction is valid and the raw lineage is
        longer than the model context, e.g. after a deletion cascaded every compaction: the branch must be
        compacted afresh (:func:`runtime.compaction.compact_session`, or delete through :meth:`forget`). Any other
        failure part-way (e.g. a media blob that is gone) also leaves the state empty, never half rebuilt, so the
        next use rebuilds from the log.
        """
        lineage = list(self.log.replay(branch_id, tenant_id=self.tenant_id))
        notes = [e.payload["loop_passes"] for e in lineage if e.kind == "note" and "loop_passes" in e.payload]
        self.loop_passes = notes[-1] if notes else self._base_passes
        comp = self._active_compaction(lineage)
        active = lineage[comp].event_id if comp >= 0 else None
        start = 0
        self._reset_state()
        try:
            if comp < 0:
                raw = sum(context_positions(e) for e in lineage if is_context_event(e))
                limit = max(self.model.cfg.model.context_targets)
                if raw > limit:
                    raise CompactionError(
                        f"re-compaction required after deletion: branch {branch_id} has no valid compaction and its "
                        f"raw log ({raw} positions) exceeds the model context ({limit}); compact it (compact_session) "
                        "or delete through Session.forget")
            restored = False
            if use_checkpoints:
                # never restore state that saw deleted content. State under a compaction was rebuilt from its recipe
                # (cited, non-deleted events only), so only deletions after the compaction event can be in it.
                limit = self._first_deleted_index(branch_id, lineage, start=comp + 1 if comp >= 0 else 0)
                # an empty working context is a valid checkpoint only before the first context event: one after it
                # is reclaimed state checkpointed by mistake, and restoring it would skip the replay
                first_ctx = next((i for i, e in enumerate(lineage) if is_context_event(e) or e.kind == COMPACTION_KIND),
                                 len(lineage))
                for i in range(min(len(lineage), limit) - 1, max(comp, 0) - 1, -1):
                    cp = self.checkpoints.get(lineage[i].event_id)
                    if cp is None or (cp.cache is None and i >= first_ctx):
                        continue
                    if (cp.cache is None or cp.cache.loop_passes == self.loop_passes) and cp.compaction == active:
                        self._restore(cp)
                        start = i + 1
                        restored = True
                        break
            if not restored and comp >= 0:
                self._apply_compaction(lineage[comp])
                start = comp + 1
            for ev in lineage[start:]:
                self._apply(ev)
        except BaseException:
            self._reset_state()
            raise

    @property
    def _vocab(self) -> tuple[int, int]:
        return self.model.cfg.model.vocab_size, self.model.cfg.model.special_tokens

    def _active_compaction(self, lineage: list[Event]) -> int:
        """Index in ``lineage`` of the compaction the working context is rebuilt from, or -1 (raw replay)."""
        if not any(e.kind == COMPACTION_KIND for e in lineage):
            return -1
        return active_compaction(self.log, lineage, tokenizer_version=self.tokenizer_version, vocab=self._vocab)

    def _first_deleted_index(self, branch_id: str, lineage: list[Event], *, start: int = 0) -> int:
        """Index in ``lineage`` (deleted events excluded) of the first event after a deleted one; ``len`` if none.

        Deleted events before ``lineage[start]`` are ignored (they cannot be in state rebuilt from a later
        compaction's recipe), and so are deleted compactions (only checkpoints tagged with them saw them)."""
        full = list(self.log.replay(branch_id, include_deleted=True, tenant_id=self.tenant_id))
        if len(full) == len(lineage):
            return len(lineage)
        kept = 0
        for e in full:
            if self.log.is_deleted(e.event_id):
                if kept >= start and e.kind != COMPACTION_KIND:
                    return kept
                continue
            kept += 1
        return len(lineage)

    def _apply_compaction(self, ev: Event) -> None:
        """Rebuild the working context from a compaction's recipe (state has just been reset)."""
        segments = ev.payload.get("segments") or []
        for entry in ev.payload.get("context") or []:
            if "segment" in entry:
                seg = segments[entry["segment"]]
                ids = [int(t) for t in seg["tokens"]]
                if ids:
                    self._process([seg["trust"]] * len(ids), False, ids=ids)
                continue
            src = self.log.get(entry["event"], tenant_id=self.tenant_id)
            if "span" in entry:
                a, b = entry["span"]
                toks = list(src.payload.get("tokens") or [])[a:b]
                if toks and src.kind == "ingest":
                    self._process([src.trust] * len(toks), False, ids=toks)
                elif toks:
                    self._forward(toks, memory=self._frozen())
            else:
                self._apply(src, memory_write=False)
        # recipe positions short of a whole segment must not be written by the next ingest's segment
        self._buffer = {i: [] for i in self.model.anchor_indices}
        self._buffer_trust, self._buffer_write = [], []
        self._compaction_id = ev.event_id

    def compact(self, payload: dict) -> Event:
        """Log a ``context_compaction`` (a derived view of this branch) and rebuild the working context from it.

        Use :func:`runtime.compaction.compact_session` to build the payload. The payload is checked with
        :func:`runtime.compaction.compaction_status` before anything is logged, and the event log refuses it
        (:class:`CompactionError` here) if a cited event is deleted in the meantime or another writer appends to the
        branch after its point (that event would be neither cited nor replayed); build a fresh payload and retry.
        """
        if self.deleted:
            raise SessionDeletedError(f"session {self.session_id} was deleted")
        # no _alive(): the working context is rebuilt from the new compaction below, so the current one (possibly
        # reclaimed, possibly a raw log too long for the context after a deletion) is never rebuilt first
        self.last_active = self.clock()
        self.commit_assistant()
        lineage = list(self.log.replay(self.branch_id, tenant_id=self.tenant_id))
        if not lineage or payload.get("point") != compaction_point(lineage):
            raise CompactionError("a compaction must be made at the branch head")
        trust = Trust(payload.get("trust", Trust.UNTRUSTED.value))
        probe = Event("pending", -1, self.tenant_id, self.session_id, self.branch_id, lineage[-1].event_id,
                      COMPACTION_KIND, trust.value, payload, "", "", 0.0)
        status = compaction_status(self.log, probe, lineage_ids={e.event_id for e in lineage},
                                   tokenizer_version=self.tokenizer_version, vocab=self._vocab)
        if status != "ok":
            raise CompactionError(f"invalid compaction: {status}")
        try:
            ev = self.log.append(COMPACTION_KIND, payload, branch_id=self.branch_id, trust=trust)
        except EventLogError as exc:  # e.g. a cited event was deleted after the check above
            raise CompactionError(f"invalid compaction: {exc}") from exc
        self._rebuild(self.branch_id, use_checkpoints=True)
        self._checkpoint()
        return ev

    def _apply(self, ev: Event, memory_write: bool = True) -> None:
        if ev.kind == "ingest" and "multimodal" in ev.payload:
            seq = build_sequence(self.model, [self._load_part(s) for s in ev.payload["multimodal"]],
                                 text_encoder=self.text_encoder)
            self._process(seq.trust, memory_write and ev.payload.get("allow_memory_write", True),
                          embeds=seq.inputs_embeds, modality_ids=seq.modality_ids, ngram_ids=seq.input_ids)
        elif ev.kind == "ingest" and "tokens" in ev.payload:
            ids = ev.payload["tokens"]
            self._process([ev.trust] * len(ids), memory_write and ev.payload.get("allow_memory_write", True), ids=ids)
        elif ev.kind == "note" and ev.payload.get("role") == "assistant" and ev.payload.get("tokens"):
            self._forward(ev.payload["tokens"], memory=self._frozen())
        elif ev.kind == "note" and ev.payload.get("memory_reset") and self.memory_enabled:
            self.memory = self._fresh_memory()

    def replay(self) -> None:
        """Rebuild working context and memory from this branch's event lineage alone (no checkpoints)."""
        self._rebuild(self.branch_id, use_checkpoints=False)

    def prefix_key(self, trust_policy: str = "default") -> PrefixKey:
        """Prefix-cache key for the state at this branch's head (a committed-event checkpoint boundary).

        The prefix hash covers every model-input event in the lineage (its content hash and, for media, each
        part's trust); ``trust_digest`` covers the per-event trust labels the model was given as ``trust_ids``.
        With ``model.trust_conditioning`` the same tokens under other trust labels give different state, so the
        two must never share a cache entry; the key also carries the loop pass count.

        A valid ``context_compaction`` replaces the working context with its recipe, so the active one (the one
        :meth:`_rebuild` honours; an ignored invalid compaction changes nothing) enters both hashes at its place in
        the lineage: its payload hash (summary, segment tokens and trust, context recipe) in the prefix hash and its
        summary segments' trust labels in ``trust_digest``. Neural memory is part of the state too: each ingest's
        ``allow_memory_write``, ``memory_enabled`` and a digest of the memory state itself are hashed (the digest
        covers what :meth:`load_memory_snapshot` changes without logging anything). Raises ``ValueError`` when the
        working context was not rebuilt from the branch's current compaction view (e.g. a deletion cascaded it):
        no key describes that state. A reclaimed session is rebuilt first, so the key (``boundary_tokens``
        included) describes the head state, never the evicted one.
        """
        self._alive()
        if self._pending_assistant:
            raise ValueError("prefix keys are taken at committed events: call commit_assistant() first")
        lineage = list(self.log.replay(self.branch_id, tenant_id=self.tenant_id))
        comp = self._active_compaction(lineage)
        if (lineage[comp].event_id if comp >= 0 else None) != self._compaction_id:
            raise ValueError("the working context was not rebuilt from this branch's current compaction view "
                             "(a deletion cascaded it, or another writer compacted): rebuild it first "
                             "(attach_branch / replay), or delete through forget()")
        content, labels = [], []
        for i, e in enumerate(lineage):
            if e.kind == "ingest":
                parts = [s.get("trust") for s in e.payload.get("multimodal", [])]
                content.append(["ingest", e.payload.get("segment_hash"), e.payload.get("tokens"), parts,
                                bool(e.payload.get("allow_memory_write", True))])
                labels.append([e.trust, parts])
            elif e.kind == "note" and e.payload.get("role") == "assistant":
                content.append(["assistant", e.payload.get("tokens")])
                labels.append("model_output")
            elif e.kind == "note" and (e.payload.get("memory_reset") or "loop_passes" in e.payload):
                content.append(["note", {k: e.payload.get(k) for k in ("memory_reset", "loop_passes")}])
            elif i == comp:
                content.append(["compaction", e.payload_hash])
                labels.append(["compaction", [s.get("trust") for s in e.payload.get("segments") or []]])
        content.append(["memory", self.memory_enabled, _memory_digest(self.memory)])
        return PrefixKey(self.tenant_id, self.model_version, self.tokenizer_version, trust_policy, content_hash(content),
                         self.tokens, self.loop_passes, trust_digest(labels))

    def attach_branch(self, branch_id: str) -> None:
        """Adopt an existing branch (e.g. one the control plane created for undo/repair).

        The session moves to ``branch_id`` only once its state is rebuilt. An unknown branch changes nothing; a
        rebuild that fails part-way leaves the session on its current branch with empty state, rebuilt from the log
        on next use. The one exception is a branch that must be compacted afresh (:class:`CompactionError`, e.g. a
        deletion cascaded its compactions): it is adopted with empty state, so that
        :func:`runtime.compaction.compact_session` can compact it (as the planner does); until then every use of the
        session raises the same error."""
        if self.deleted:
            raise SessionDeletedError("session was deleted")
        self.log.head(branch_id)  # unknown branch: EventLogError before anything changes
        self.commit_assistant()
        passes = self.loop_passes
        try:
            self._rebuild(branch_id, use_checkpoints=True)
        except CompactionError:
            self.branch_id = branch_id
            raise
        except BaseException:
            self.loop_passes = passes  # the state is empty (see _rebuild); the current branch's count still holds
            raise
        self.branch_id = branch_id
        self._checkpoint()

    def fork(self, parent_event_id: str, reason: str, *, name: Optional[str] = None, tenant_id: Optional[str] = None) -> "Session":
        """Create a branch at a committed event with copy-on-write state."""
        if tenant_id is not None and tenant_id != self.tenant_id:
            raise TenantIsolationError("cannot fork another tenant's session")
        if self.deleted:
            raise SessionDeletedError("cannot fork a deleted session")
        self.commit_assistant()
        self.log.get(parent_event_id, tenant_id=self.tenant_id)
        branch = self.log.create_branch(parent_event_id, reason, name, tenant_id=self.tenant_id)
        child = Session(self.model, self.tenant_id, self.session_id, event_log=self.log, branch_id=branch,
                        tokenizer_version=self.tokenizer_version, memory_enabled=self.memory_enabled, clock=self.clock,
                        ttl_seconds=self.ttl, artifact_store=self.store, text_encoder=self.text_encoder,
                        loop_passes=self._base_passes, model_version=self.model_version, _family=self._family)
        child._rebuild(branch, use_checkpoints=True)
        child._checkpoint()
        return child

    # ------------------------------------------------------------ governance
    def _describe(self) -> None:
        """Before reporting on the state: rebuild a reclaimed session (a deleted one holds none and is reported as
        such rather than raising)."""
        if not self.deleted:
            self._alive()

    def memory_hash(self) -> Optional[str]:
        """Hash of the fast weights at the branch head (a reclaimed session is rebuilt first); ``None`` without memory."""
        self._describe()
        if self.memory is None:
            return None
        return content_hash([content_hash(s.W1.detach().float().cpu().numpy().tobytes())
                             + content_hash(s.W2.detach().float().cpu().numpy().tobytes())
                             for _, s in sorted(self.memory.items())])

    def snapshot_memory(self) -> dict:
        """Neural memory at the branch head, stamped with the head event and the model/tokenizer versions (a
        reclaimed session is rebuilt first, so the stamp never labels evicted, fresh memory)."""
        self._alive()
        if self.memory is None:
            raise RuntimeError("memory is disabled for this session")
        head = self.log.head(self.branch_id)
        return {
            "model_version": self.model_version,
            "tokenizer_version": self.tokenizer_version,
            "loop_passes": self.loop_passes,
            "event_id": None if head is None else head.event_id,
            "tenant_id": self.tenant_id,
            "states": _clone_mem(self.memory),
        }

    def load_memory_snapshot(self, snap: dict) -> None:
        """Replace neural memory with ``snap`` (not logged). A reclaimed session is rebuilt first, so the next call's
        rebuild does not discard the loaded memory."""
        self._alive()
        if snap.get("tenant_id") != self.tenant_id:
            raise TenantIsolationError("memory snapshot belongs to another tenant")
        if snap.get("model_version") != self.model_version or snap.get("tokenizer_version") != self.tokenizer_version:
            raise IncompatibleSnapshotError("memory snapshot was produced by a different model/tokenizer version")
        if snap.get("loop_passes", 1) != self.loop_passes:
            raise IncompatibleSnapshotError("memory snapshot was written at a different loop pass count")
        self.memory = _clone_mem(snap["states"])

    def reset_memory(self) -> None:
        """Replace neural memory with fresh memory and log a ``memory_reset`` note (replay and forks reset too).

        A reclaimed session is rebuilt first and pending model output is committed before the note, so the
        checkpoint taken at the note holds exactly what the log records up to it."""
        self._alive()
        if self.memory_enabled:
            self.commit_assistant()
            self.log.append("note", {"memory_reset": True}, branch_id=self.branch_id)
            self.memory = self._fresh_memory()
            self._checkpoint()

    def expired(self, now: Optional[float] = None) -> bool:
        return ((now if now is not None else self.clock()) - self.last_active) > self.ttl

    def reclaim(self) -> None:
        """Evict accelerators (cache, memory, checkpoints). The log remains; state replays on next use."""
        self.commit_assistant()
        self.cache = None
        self.memory = self._fresh_memory() if self.memory_enabled else None
        self._last_logits = None
        head = self.log.head(self.branch_id)
        if head is not None:
            for eid in [e for e in self.checkpoints if self.log.is_ancestor(e, head.event_id)]:
                del self.checkpoints[eid]

    def delete(self, reason: str = "user_request") -> Event:
        """Remove all three state forms and this session's media blobs, on every branch.

        Every event of the session that is not yet deleted (every branch's, not only this one's; tombstones stay as
        the audit record) is purged, the media blobs they reference are released, every checkpoint is dropped, and
        this session and its live forks lose their working context and memory and refuse further use."""
        events = [e for e in self.log.events(tenant_id=self.tenant_id) if e.kind != "delete"]
        blobs = _ingest_blobs(events)
        tomb = self.log.delete([e.event_id for e in events], reason, tenant_id=self.tenant_id)
        for h in blobs:
            self._released[h] = self.store.release(self.tenant_id, h, self.session_id)
        for member in list(self._family.members):  # forks share the log and the checkpoints
            member.cache = None
            member.memory = None
            member._buffer = {i: [] for i in member.model.anchor_indices}
            member._buffer_trust, member._buffer_write = [], []
            member._last_logits = None
            member._pending_assistant = []
            member.deleted = True
        self.checkpoints.clear()
        return tomb

    def forget(self, event_ids: Sequence[str], reason: str, *, tokenizer, compactor=None, policy=None) -> Event:
        """Verified deletion of some events that keeps the session usable ("forget this tool result").

        :meth:`EventLog.delete` purges the events and every compaction citing them, which in a long session is all
        of them (each covers everything before its point), so the raw lineage left behind may no longer fit the
        model context. ``forget`` therefore drops every state form that saw the deleted events (the working context,
        neural memory, and the checkpoints after them on any branch), releases this session's media blobs that no
        surviving ingest uses, and immediately logs a fresh compaction at the head
        (:func:`runtime.compaction.compact_session`, forced), built from the surviving events only; the working
        context is rebuilt from it. ``compactor`` and ``policy`` default as in ``compact_session``. Returns the
        deletion tombstone.
        """
        if self.deleted:
            raise SessionDeletedError(f"session {self.session_id} was deleted")
        self.commit_assistant()
        ids = list(event_ids)
        blobs = _ingest_blobs(self.log.get(i, tenant_id=self.tenant_id) for i in ids)
        tomb = self.log.delete(ids, reason, tenant_id=self.tenant_id)
        used = _ingest_blobs(self.log.events(tenant_id=self.tenant_id))
        for h in blobs - used:
            self._released[h] = self.store.release(self.tenant_id, h, self.session_id)
        self._reset_state()
        saw = set(tomb.payload["deleted_events"]) | set(tomb.payload.get("cascaded", []))
        for e in self.log.events(include_deleted=True, tenant_id=self.tenant_id):  # parents come before children
            if e.parent_id in saw:
                saw.add(e.event_id)
        for eid in saw & set(self.checkpoints):
            del self.checkpoints[eid]
        compact_session(self, tokenizer, compactor=compactor, policy=policy, force=True)
        return tomb

    def verify_deleted(self) -> bool:
        """True when the session was deleted and nothing of it remains: every event on every branch is purged (in
        memory and on disk), no checkpoint is held, neither this session nor a live fork holds a working context or
        memory, and every media blob whose last reference it released is gone from the store."""
        if not self.deleted or self.checkpoints:
            return False
        if any(m.cache is not None or m.memory is not None for m in list(self._family.members)):
            return False
        evs = [e for e in self.log.events(include_deleted=True, tenant_id=self.tenant_id) if e.kind != "delete"]
        logs_ok = all(self.log.verify_deleted(e.event_id) for e in evs)
        media_ok = all(not self.store.contains(self.tenant_id, h) for h, purged in self._released.items() if purged)
        return logs_ok and media_ok

    def state_bytes(self) -> dict[str, int]:
        """Bytes of each state form at the branch head (a reclaimed session is rebuilt first; a deleted one holds
        none)."""
        self._describe()
        mem = 0 if self.memory is None else sum(s.weight_and_momentum_bytes() for s in self.memory.values())
        return {
            "kv": 0 if self.cache is None else self.cache.kv_bytes(),
            "recurrent": 0 if self.cache is None else self.cache.recurrent_bytes(),
            "memory": mem,
            "indexer": 0 if self.cache is None else self.cache.indexer_bytes(),  # QSA indexer keys (0 when dense)
            "ngram": 0 if self.cache is None else self.cache.ngram_bytes(),  # token + conv history (n-gram embedding)
        }


def _spec_blobs(spec: dict) -> list[str]:
    if spec.get("type") == "image":
        return [spec["blob"]]
    if spec.get("type") == "av":
        return [h for h in (spec.get("frames"), spec.get("audio")) if h]
    return []


class SessionManager:
    """Tenant-scoped registry with a TTL reclaimer."""

    def __init__(self, model: M63Omni, clock: Callable[[], float] = time.time) -> None:
        self.model, self.clock = model, clock
        self._sessions: dict[tuple[str, str], Session] = {}

    def open(self, tenant_id: str, session_id: str, **kw) -> Session:
        key = (tenant_id, session_id)
        if key not in self._sessions:
            self._sessions[key] = Session(self.model, tenant_id, session_id, clock=self.clock, **kw)
        return self._sessions[key]

    def get(self, tenant_id: str, session_id: str) -> Session:
        """``tenant_id``'s session ``session_id``. ``KeyError`` when the tenant has none, whether or not another
        tenant uses the same session ID (session IDs are per tenant, and another tenant's are never revealed)."""
        try:
            return self._sessions[(tenant_id, session_id)]
        except KeyError:
            raise KeyError(f"tenant {tenant_id!r} has no session {session_id!r}") from None

    def reclaim_idle(self) -> list[tuple[str, str]]:
        now = self.clock()
        out = []
        for key, s in self._sessions.items():
            if not s.deleted and s.cache is not None and s.expired(now):
                s.reclaim()
                out.append(key)
        return out


__all__ = ["Session", "SessionManager", "Checkpoint", "IncompatibleSnapshotError", "SessionDeletedError",
           "tensor_to_bytes", "bytes_to_tensor", "weights_digest", "Modality"]
