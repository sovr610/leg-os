"""Regression tests from the runtime bug scan: sessions, the event log, compaction validity and paged KV.

Each test reproduces a confirmed bug: reads and governance actions on a reclaimed session describing the evicted
state; a deletion that left fork branches (events, checkpoints, live forks) behind; ingests whose side effects
outlived a failure; an on-disk edit that deleted an event without a tombstone; a model version blind to the
weights; a compaction whose point was not the last event before it; a malformed compaction crashing every replay;
the session manager refusing a tenant its own session; and paged-KV forks and appends that leaked or half-applied.
"""

import copy
import json

import numpy as np
import pytest
import torch

import m63_omni.runtime.session as runtime_session
from m63_omni.common import Trust, content_hash
from m63_omni.config import tiny
from m63_omni.data.tokenizer import train_bpe
from m63_omni.model.interleave import ImagePart, TextPart
from m63_omni.model.m63 import M63Omni
from m63_omni.runtime.compaction import (
    CompactionError,
    CompactionPolicy,
    CompactionSummary,
    compact_session,
    compaction_status,
)
from m63_omni.runtime.event_log import COMPACTION_KIND, DELETED_PAYLOAD, Event, EventLog, EventLogError
from m63_omni.runtime.paged_kv import PageAllocatorError, PagedKVStore
from m63_omni.runtime.prefix_cache import PrefixCache
from m63_omni.runtime.session import IncompatibleSnapshotError, Session, SessionDeletedError, SessionManager

CORPUS = ["trim clip c_17 then add a dissolve transition", "render probe verified the cut",
          "Captions must stay in English."] * 6


def _toks(cfg, n, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, cfg.model.vocab_size - cfg.model.special_tokens, (n,), generator=g).tolist()


def _replayed(model, s):
    f = Session(model, s.tenant_id, s.session_id, event_log=s.log, branch_id=s.branch_id, artifact_store=s.store)
    f.replay()
    return f


def _clocked(model, **kw):
    clock = [0.0]
    return Session(model, "t", "s", clock=lambda: clock[0], ttl_seconds=10, **kw), clock


@pytest.fixture(scope="module")
def tok():
    c = tiny()
    return train_bpe(CORPUS, c.model.vocab_size, c.model.special_tokens)


@pytest.fixture(scope="module")
def lm():
    torch.manual_seed(0)
    return M63Omni(tiny(multimodal={"enabled": False})).eval()


def _say(s, tok, text, trust):
    opener = {Trust.USER: "<|user|>", Trust.SYSTEM: "<|system|>"}.get(trust, "<|tool_result|>")
    return s.ingest([tok.special_id(opener)] + tok.encode_ordinary(text), trust=trust)


def _history(lm, tok):
    s = Session(lm, "t", "s")
    _say(s, tok, "tools: timeline.apply_edit", Trust.SYSTEM)
    _say(s, tok, "Trim c_17. Captions must stay in English.", Trust.USER)
    for i in range(3):
        _say(s, tok, f"result {i}: render probe verified the cut", Trust.TOOL_VERIFIED)
    return s


# ============================================================== 1. reclaimed state behind read/governance APIs
def test_reset_memory_after_reclaim_keeps_the_working_context(model, cfg):
    """Regression: reset_memory skipped _alive(), checkpointed the empty reclaimed state at the head, and the next
    rebuild restored it instead of replaying: the whole working context was silently lost."""
    s, clock = _clocked(model)
    s.ingest(_toks(cfg, 20, 0))
    clock[0] = 100.0
    s.reclaim()
    s.reset_memory()
    s.ingest(_toks(cfg, 5, 1))
    ref = Session(model, "t", "ref")
    ref.ingest(_toks(cfg, 20, 0))
    ref.reset_memory()
    ref.ingest(_toks(cfg, 5, 1))
    assert s.tokens == ref.tokens == 25
    torch.testing.assert_close(s.next_logits(), _replayed(model, s).next_logits(), atol=1e-5, rtol=1e-5)


def test_reads_after_reclaim_describe_the_head_state(model, cfg):
    """Regression: snapshot_memory/memory_hash/prefix_key/state_bytes skipped _alive(), so after a reclaim they
    exported fresh memory stamped with the head event and a key with ``boundary_tokens=0``."""
    S = cfg.memory.update_segment_tokens
    s, clock = _clocked(model)
    s.ingest(_toks(cfg, 2 * S, 0))
    h, key, snap, sizes = s.memory_hash(), s.prefix_key(), s.snapshot_memory(), s.state_bytes()
    for read in ("snapshot_memory", "memory_hash", "prefix_key", "state_bytes"):
        clock[0] += 100.0
        s.reclaim()
        out = getattr(s, read)()
        if read == "snapshot_memory":
            assert out["event_id"] == snap["event_id"]
            assert all(torch.equal(out["states"][i].W1, snap["states"][i].W1) for i in snap["states"])
        else:
            assert out == {"memory_hash": h, "prefix_key": key, "state_bytes": sizes}[read]
    assert key.boundary_tokens == 2 * S


def test_a_snapshot_loaded_after_reclaim_survives_the_next_call(model, cfg):
    """Regression: load_memory_snapshot on a reclaimed session set memory that the next call's rebuild dropped."""
    S = cfg.memory.update_segment_tokens
    donor = Session(model, "t", "donor")
    donor.ingest(_toks(cfg, 2 * S, 5))
    snap = donor.snapshot_memory()
    s, clock = _clocked(model)
    s.ingest(_toks(cfg, 2 * S, 0))
    own = s.memory_hash()
    clock[0] = 100.0
    s.reclaim()
    s.load_memory_snapshot(snap)
    s.ingest(_toks(cfg, 3, 9))  # too short to write a segment: memory is still the loaded snapshot
    live = Session(model, "t", "live")
    live.ingest(_toks(cfg, 2 * S, 0))
    live.load_memory_snapshot(snap)
    live.ingest(_toks(cfg, 3, 9))
    assert s.memory_hash() == live.memory_hash() == donor.memory_hash() != own


def test_reset_memory_commits_pending_output_before_its_note(model, cfg):
    """Regression: the checkpoint at the memory_reset note held model output the log records only after the note,
    so a fork at the note restored a state replay cannot reproduce."""
    s = Session(model, "t", "s")
    s.ingest(_toks(cfg, 10, 0))
    s.feed(_toks(cfg, 4, 1))
    s.reset_memory()
    note = s.log.head()
    assert note.payload == {"memory_reset": True}
    assert [e.payload.get("role") for e in s.log.replay()][-2] == "assistant"
    child = s.fork(note.event_id, "from the reset")
    fresh = Session(model, "t", "s", event_log=s.log, branch_id=child.branch_id)
    fresh.replay()
    assert child.tokens == fresh.tokens == 14


def test_an_empty_checkpoint_after_a_context_event_is_never_restored(model, cfg):
    """Defence in depth: a checkpoint holding no working context, taken after the lineage has context (reclaimed
    state checkpointed by mistake), must not replace the replay."""
    s = Session(model, "t", "s")
    s.ingest(_toks(cfg, 12, 0))
    s.reclaim()
    s._checkpoint()  # what reset_memory used to do on a reclaimed session
    assert s.checkpoints[s.log.head().event_id].cache is None
    s.ingest(_toks(cfg, 3, 1))
    assert s.tokens == 15
    torch.testing.assert_close(s.next_logits(), _replayed(model, s).next_logits(), atol=1e-5, rtol=1e-5)


# ============================================================== 2. delete covers every branch
def test_delete_purges_every_branch_and_the_state_of_live_forks(model, cfg):
    """Regression: delete() purged only the current branch's lineage: a fork's events stayed readable and the shared
    checkpoints kept KV/recurrent state of deleted content, yet verify_deleted() was True."""
    s = Session(model, "t", "s")
    secret = s.ingest(_toks(cfg, 12, 0))
    child = s.fork(secret.event_id, "what-if")
    fork_ev = child.ingest(_toks(cfg, 6, 1))
    s.delete("user_request")
    assert all(e.kind == "delete" for e in s.log.events())
    assert s.log.get(fork_ev.event_id).payload == DELETED_PAYLOAD
    assert not s.checkpoints
    assert child.deleted and child.cache is None and child.memory is None
    with pytest.raises(SessionDeletedError):
        child.ingest([1, 2])
    assert s.verify_deleted() and child.verify_deleted() and s.log.verify_chain()


def test_verify_deleted_sees_content_on_other_branches(model, cfg):
    s = Session(model, "t", "s")
    e = s.ingest(_toks(cfg, 4, 0))
    branch = s.log.create_branch(e.event_id, "alt")
    s.delete()
    s.log.append("note", {"left": "behind"}, branch_id=branch)  # a writer outside the session family
    assert not s.verify_deleted()


def test_a_tombstone_cannot_be_deleted():
    log = EventLog("t", "s")
    a = log.append("note", {"x": 1})
    tomb = log.delete([a.event_id], "forget")
    with pytest.raises(EventLogError, match="tombstone"):
        log.delete([tomb.event_id], "again")
    assert log.verify_chain() and tomb.payload["deleted_events"] == [a.event_id]


# ============================================================== 3. a failed ingest leaves no trace
def test_an_unserialisable_ingest_leaves_no_trace(model, cfg):
    """Regression: the model ran before the log append; a payload the log could not encode (a numpy scalar) left
    tokens in the working context that the authoritative log never recorded."""
    s = Session(model, "t", "s")
    s.ingest(_toks(cfg, 5, 0))
    before, n = s.next_logits().clone(), len(s.log)
    with pytest.raises(TypeError, match="int64"):
        s.ingest(_toks(cfg, 7, 1), preprocessing={"sample_rate": np.int64(16000)})
    assert len(s.log) == n and s.tokens == 5
    torch.testing.assert_close(s.next_logits(), before)
    s.ingest(_toks(cfg, 3, 2))
    r = _replayed(model, s)
    assert s.tokens == r.tokens == 8
    torch.testing.assert_close(s.next_logits(), r.next_logits(), atol=1e-5, rtol=1e-5)


def test_a_refused_log_append_rolls_the_ingest_back(model, cfg, monkeypatch):
    S = cfg.memory.update_segment_tokens
    s = Session(model, "t", "s")
    s.ingest(_toks(cfg, S - 2, 0))  # buffered positions that the next ingest would complete into a segment
    state = (s.tokens, s.memory_hash(), list(s._buffer_trust), s.next_logits().clone())

    def refuse(**kw):
        raise EventLogError("disk full")

    monkeypatch.setattr(s.log, "append_ingest", refuse)
    with pytest.raises(EventLogError, match="disk full"):
        s.ingest(_toks(cfg, S, 1))
    monkeypatch.undo()
    assert (s.tokens, s.memory_hash(), s._buffer_trust) == state[:3]
    torch.testing.assert_close(s.next_logits(), state[3])
    s.ingest(_toks(cfg, S, 1))
    r = _replayed(model, s)
    assert r.memory_hash() == s.memory_hash()
    torch.testing.assert_close(s.next_logits(), r.next_logits(), atol=1e-5, rtol=1e-5)


def _img(seed):
    return torch.randn(3, 16, 16, generator=torch.Generator().manual_seed(seed))


def test_a_failed_media_ingest_stores_no_blob():
    """Regression: ingest_media stored the blobs before the forward; when the forward failed (context overflow) the
    bytes stayed in the store, referenced by no event, and survived a verified delete()."""
    torch.manual_seed(0)
    m = M63Omni(tiny(model={"context_targets": [64]})).eval()
    s = Session(m, "t", "s")
    s.ingest(list(range(10, 60)))
    with pytest.raises(ValueError, match="context"):
        s.ingest_media([TextPart([5, 6]), ImagePart(_img(1), 16, "img_private")])
    assert not [k for k in s.store._bytes if k[0] == "t"]
    s.delete()
    assert s.verify_deleted() and not [k for k in s.store._bytes if k[0] == "t"]


def test_a_refused_media_append_releases_only_the_new_blobs(mm_model, monkeypatch):
    s = Session(mm_model, "t", "s")
    kept = s.ingest_media([TextPart([5, 6]), ImagePart(_img(1), 4, "a")])
    (old_blob,) = kept.payload["asset_refs"]
    tokens = s.tokens

    def refuse(**kw):
        raise EventLogError("disk full")

    monkeypatch.setattr(s.log, "append_ingest", refuse)
    with pytest.raises(EventLogError):
        s.ingest_media([ImagePart(_img(1), 4, "a"), ImagePart(_img(2), 4, "b")])  # one blob already in use
    monkeypatch.undo()
    assert s.tokens == tokens
    assert [k[1] for k in s.store._bytes if k[0] == "t"] == [old_blob]  # the new blob is gone, the used one stays
    torch.testing.assert_close(s.next_logits(), _replayed(mm_model, s).next_logits(), atol=1e-5, rtol=1e-5)


def test_attaching_an_unknown_branch_changes_nothing(model, cfg):
    """Regression: attach_branch set branch_id before rebuilding, so a typo left the session on a branch that does
    not exist while it held the old state; the next ingest ran the model and then failed to log."""
    s = Session(model, "t", "s")
    s.ingest(_toks(cfg, 8, 0))
    with pytest.raises(EventLogError, match="unknown branch"):
        s.attach_branch("typo-branch")
    assert s.branch_id == "main" and s.tokens == 8
    s.ingest(_toks(cfg, 3, 1))
    assert sum(e.kind == "ingest" for e in s.log.replay("main")) == 2
    torch.testing.assert_close(s.next_logits(), _replayed(model, s).next_logits(), atol=1e-5, rtol=1e-5)


def test_a_rebuild_that_fails_part_way_leaves_empty_state(mm_model):
    s = Session(mm_model, "t", "s")
    ev = s.ingest_media([TextPart([5, 6]), ImagePart(_img(1), 4, "a")])
    other = s.fork(ev.event_id, "alt")
    other.ingest([7, 8])
    s.store._bytes.clear()  # the blob is gone: replaying the media ingest fails
    s.checkpoints.clear()
    with pytest.raises(Exception, match="not found"):
        s.attach_branch(other.branch_id)
    assert s.branch_id == "main" and s.cache is None  # never a half-rebuilt copy of the other branch


# ============================================================== 4. deletions on disk must match the tombstones
def _edited_log(tmp_path, edit):
    path = tmp_path / "log.jsonl"
    log = EventLog("t", "s", path=path)
    log.append("session_start", {})
    victim = log.append("receipt", {"tool": "payments.refund@1", "status": "ok", "amount": 500})
    log.append("note", {"x": 1})
    other = log.append("note", {"y": 2})
    log.delete([other.event_id], "forget")
    assert EventLog("t", "s", path=path).verify_chain()  # an honest deletion reloads
    recs = [json.loads(line) for line in path.read_text().splitlines()]
    for rec in recs:
        edit(rec, victim.event_id, other.event_id)
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return path


@pytest.mark.parametrize("edit", [
    # flagged deleted, payload altered, no tombstone
    lambda r, v, o: r.update(deleted=True, payload={"tool": "payments.refund@1", "status": "ok", "amount": 5})
    if r.get("event_id") == v else None,
    # flagged deleted with the purged payload, no tombstone
    lambda r, v, o: r.update(deleted=True, payload=dict(DELETED_PAYLOAD)) if r.get("event_id") == v else None,
    # the purged payload without the flag
    lambda r, v, o: r.update(payload=dict(DELETED_PAYLOAD)) if r.get("event_id") == v else None,
    # a tombstoned event restored from a copy of its payload (its tombstone now names an intact event)
    lambda r, v, o: r.update(deleted=False, payload={"y": 2}) if r.get("event_id") == o else None,
], ids=["flag+forged payload", "flag+purged payload", "purged payload", "tombstoned event restored"])
def test_a_deletion_without_its_tombstone_fails_to_load(tmp_path, edit):
    """Regression: a record marked deleted with no tombstone passed verify_chain(), silently dropped out of replay,
    and get() returned its (forged) payload."""
    path = _edited_log(tmp_path, edit)
    with pytest.raises(EventLogError, match="verification failed"):
        EventLog("t", "s", path=path)


def test_the_deleted_payload_is_reserved():
    log = EventLog("t", "s")
    with pytest.raises(EventLogError, match="reserved"):
        log.append("note", dict(DELETED_PAYLOAD))


# ============================================================== 5. model_version covers the weights
def test_model_version_tells_checkpoints_of_one_config_apart():
    """Regression: model_version was the config fingerprint only, so two checkpoints of one architecture shared
    prefix-cache keys and memory snapshots crossed a weight upgrade unchecked."""
    cfg = tiny(multimodal={"enabled": False})
    torch.manual_seed(0)
    old = M63Omni(cfg).eval()
    torch.manual_seed(1)
    new = M63Omni(cfg).eval()
    torch.manual_seed(0)
    twin = M63Omni(cfg).eval()
    ids = _toks(cfg, 2 * cfg.memory.update_segment_tokens, 0)
    a, b, c = Session(old, "t", "a"), Session(new, "t", "b"), Session(twin, "t", "c")
    for s in (a, b, c):
        s.ingest(ids)
    assert a.model_version != b.model_version and a.model_version == c.model_version  # deterministic
    with pytest.raises(IncompatibleSnapshotError):
        b.load_memory_snapshot(a.snapshot_memory())
    c.load_memory_snapshot(a.snapshot_memory())
    pc = PrefixCache()
    a2, b2 = Session(old, "t", "a2", memory_enabled=False), Session(new, "t", "b2", memory_enabled=False)
    for s in (a2, b2):
        s.ingest(ids)
    pc.put(a2.prefix_key(), a2.cache)
    assert pc.get(b2.prefix_key()) is None and pc.get(a2.prefix_key()) is a2.cache
    with torch.no_grad():
        twin.embed.weight.add_(1.0)  # weights changed in place: later sessions get a new version
    assert Session(twin, "t", "d").model_version != c.model_version
    assert Session(old, "t", "e", model_version="release-7").model_version == "release-7"
    assert a.fork(a.log.head().event_id, "x").model_version == a.model_version


# ============================================================== 12. compaction point race
def test_an_event_appended_after_the_point_refuses_the_compaction(lm, tok, monkeypatch):
    """Regression: compact() checked point == head, then appended; an event another writer appended in between was
    neither cited nor replayed (it vanished from the context) and the compaction still counted as valid."""
    s = _history(lm, tok)
    other = Session(lm, "t", "s", event_log=s.log)  # a second writer on the same branch
    real = runtime_session.compaction_status

    def racing(*a, **k):
        out = real(*a, **k)
        monkeypatch.setattr(runtime_session, "compaction_status", real)
        _say(other, tok, "Now add a dissolve transition", Trust.USER)
        return out

    monkeypatch.setattr(runtime_session, "compaction_status", racing)
    with pytest.raises(CompactionError, match="point"):
        compact_session(s, tok, policy=CompactionPolicy(context_tokens=2000, tail_events=2), force=True)
    assert not any(e.kind == COMPACTION_KIND for e in s.log.events(include_deleted=True))
    late = s.log.head()
    assert late.kind == "ingest" and _replayed(lm, s).tokens == sum(len(e.payload["tokens"]) for e in s.log.replay()
                                                                   if e.kind == "ingest")


def test_a_compaction_whose_point_is_not_the_last_event_before_it_is_invalid(lm, tok):
    s = _history(lm, tok)
    ev = compact_session(s, tok, policy=CompactionPolicy(context_tokens=2000, tail_events=2), force=True)
    assert compaction_status(s.log, ev) == "ok"
    late = _say(s, tok, "Now add a dissolve transition", Trust.USER)
    # the same compaction as if it had been logged after ``late`` (e.g. read back from a log written elsewhere)
    moved = Event(**{**ev.to_dict(), "event_id": "ev_moved", "parent_id": late.event_id})
    assert "point" in compaction_status(s.log, moved)


# ============================================================== 13. malformed compactions are ignored
@pytest.mark.parametrize("mutate", [
    lambda p: p["segments"][0].__setitem__("trust", "bogus"),
    lambda p: p["context"].append("oops"),
    lambda p: p["segments"].append(["x"]),
    lambda p: p["segments"][0].pop("tokens"),
    lambda p: p["context"].append({"event": ["not", "an", "id"]}),
    lambda p: p.__setitem__("covers", ["not", "a", "mapping"]),
    lambda p: p.__setitem__("point", [p["point"]]),
    lambda p: (p["summary"]["items"].append({"section": "decisions", "text": "x", "cites": [["x"]], "trust": "user"}),
               p.__setitem__("summary_hash", content_hash(CompactionSummary.from_dict(p["summary"]).to_dict()))),
], ids=["segment trust", "context entry", "segment", "segment tokens", "context event", "covers", "point",
        "summary cites"])
def test_a_malformed_compaction_is_ignored_by_replay(lm, tok, mutate):
    """Regression: compaction_status raised on some malformed payloads, so one bad context_compaction event in a
    shared log crashed every replay of the branch instead of being ignored like any invalid compaction."""
    s = _history(lm, tok)
    good = compact_session(s, tok, policy=CompactionPolicy(context_tokens=2000, tail_events=1), force=True)
    _say(s, tok, "add a dissolve", Trust.USER)
    want = _replayed(lm, s).tokens
    p = copy.deepcopy(good.payload)
    p["point"], p["point_chain_hash"] = s.log.head().event_id, s.log.head().chain_hash
    mutate(p)
    bad = s.log.append(COMPACTION_KIND, p, trust=p["trust"])
    assert compaction_status(s.log, bad).startswith("malformed")
    r = _replayed(lm, s)  # the earlier, valid compaction stays active
    assert r.tokens == want and r._compaction_id == good.event_id
    victim = next(e for e in good.payload["covers"]["event_ids"] if s.log.get(e).kind == "ingest")
    s.log.delete([victim], "forget")  # deletion still works with the malformed event in the log
    assert s.log.verify_chain()


# ============================================================== 14. session manager lookups are per tenant
def test_the_manager_returns_each_tenant_its_own_session(model):
    """Regression: get() refused a tenant its own session when another tenant used the same session ID (and
    revealed that the other one exists)."""
    mgr = SessionManager(model)
    a, b = mgr.open("tenant-a", "chat-1"), mgr.open("tenant-b", "chat-1")
    assert mgr.get("tenant-a", "chat-1") is a and mgr.get("tenant-b", "chat-1") is b
    with pytest.raises(KeyError):
        mgr.get("tenant-c", "chat-1")


# ============================================================== 15. paged KV
def _kv(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, n, 2, generator=g), torch.randn(1, n, 2, generator=g)


def test_paged_kv_fork_never_replaces_a_sequence():
    """Regression: fork() onto an existing sequence (or onto itself) leaked the replaced pages."""
    s = PagedKVStore(8, 4, 1, 2)
    s.create("a", "t")
    s.append("a", *_kv(8))
    s.create("b", "t")
    s.append("b", *_kv(4))
    for child in ("b", "a"):
        with pytest.raises(PageAllocatorError, match="exists"):
            s.fork("a", child, "t")
    s.fork("a", "c", "t")
    for q in list(s.seqs):
        s.free_seq(q)
    assert s.pages_in_use == 0 and len(s.free) == 8


@pytest.mark.parametrize("shared", [False, True])
def test_paged_kv_append_is_all_or_nothing(shared):
    """Regression: an append that ran out of pages half-applied (length advanced, then the exception)."""
    s = PagedKVStore(2, 4, 1, 2)
    s.create("x", "t")
    s.append("x", *_kv(2))
    if shared:  # the tail page is shared: the append needs a copy-on-write page first
        s.fork("x", "y", "t")
    before = (s.seqs["x"].length, list(s.seqs["x"].pages), list(s.refcount), list(s.free), s.copies)
    k, v = _kv(3 if shared else 10, 1)
    with pytest.raises(PageAllocatorError, match="out of KV pages"):
        s.append("x", k, v)
    assert (s.seqs["x"].length, list(s.seqs["x"].pages), list(s.refcount), list(s.free), s.copies) == before
    s.append("x", *_kv(2, 2))  # what fits still lands
    assert s.seqs["x"].length == 4
