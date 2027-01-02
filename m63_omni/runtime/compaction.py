"""Event-log-anchored context compaction (docs/RESEARCH_2026-12.md §7.3; Track C F3).

A long session's *working context* (the model's KV and recurrent state) is an
accelerator over the authoritative event log. When it outgrows its budget, this
module replaces it with a smaller one built from the log:

* **pinned** events are re-read verbatim, never paraphrased: the first copy of
  every distinct SYSTEM/DEVELOPER role block (tool manifest, permissions; control-
  plane call statuses ingested at SYSTEM trust inside ``<|tool_result|>`` are
  ordinary tool results), the brief (first USER message), the latest USER message,
  older USER messages that state rules (newest first, within a token cap:
  ``CompactionPolicy.user_pin_fraction`` of the target) and anything ingested with
  ``pin=True``; the control plane's ``user_request`` intakes are pinned as facts
  (cited, never re-read). The pinned floor therefore does not grow with every turn;
  rule sentences of user messages that are not re-read are copied verbatim into
  ``user_constraints`` (so it grows only with the number of distinct rules);
* the most recent ``tail_events`` non-pinned context events stay verbatim;
* everything older is *covered*: compacted into a structured summary whose
  items each cite the event IDs they came from.

Three tiers, tried in order until the result fits the target:

* **tier 0** (observation masking): older assistant actions stay verbatim; older
  tool results and media become references (event ID + content hash; media can be
  re-fetched by hash), plus current artifact heads, decisions, open issues and
  user constraints;
* **tier 1** (structured summary): artifact heads, decisions, open issues and user
  constraints, with media references;
* **tier 2** (discard and rebuild): only the current artifact heads, open issues
  and user constraints, rendered fresh from the log.

The summary always has room for its must-carry sections (artifact heads, user
constraints, open issues): the runtime reserves their tokens, lower-priority items
(decisions, references) are dropped first and listed in ``dropped_items``, and
:func:`compaction_status` rejects a compaction that logs must-carry items it does
not render.

The result is recorded as a ``context_compaction`` event, a **derived view**:

* it cites every event it covers, pins, keeps or re-reads, plus the chain hash at
  the compaction point; :func:`compaction_status` re-checks all of it;
* nothing that folds the log for state (control-plane artifacts, taint,
  receipts) reads it, and deleting any cited event deletes the compaction with it
  (``EventLog.delete`` cascades), after which replay falls back to the raw log, or
  asks for a re-compaction when the raw log no longer fits the model context
  (``Session.forget`` deletes and re-compacts in one step);
* it is branch-local: it sits on the branch where it was made, so a fork sees it
  only if the fork point comes after it;
* trust only goes down: each summary item's label is the lowest label of the
  events it cites (and, for a model-written item, of everything the compactor
  read, judged per field: a verified receipt's untrusted free-text fields count as
  untrusted input, see :func:`compactor_entries`). Items at ``UNTRUSTED`` are
  rendered in their own block inside ``<|trust_untrusted|> ... <|/trust_untrusted|>``;
  the rest are rendered at ``TOOL_VERIFIED`` at most, like any content-derived
  summary. The compaction's own label is the minimum over everything it cites
  (re-checked by :func:`compaction_status`). The deterministic compactor never
  paraphrases untrusted content: it references it by hash.

Replay needs neither the compactor nor the tokenizer: the event stores the
rendered summary tokens and the ordered context recipe. :class:`HeuristicCompactor`
is the deterministic baseline; :class:`TrainedCompactor` adapts a model-written
compactor (any ``prompt -> JSON`` callable) behind the same sanitising rules, and
:func:`export_compaction_pairs` turns logged compactions into training pairs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Collection, Mapping, Optional, Protocol, Sequence

from ..common import Trust, canonical_json, content_hash
from .event_log import COMPACTION_KIND, Event, EventLog, compaction_cited_ids

if TYPE_CHECKING:  # pragma: no cover
    from ..config import M63Config

POLICY_VERSION = "m63.compaction/v1"
SECTIONS = ("artifact_heads", "decisions", "open_issues", "user_constraints", "references")
#: Sections the runtime always derives from the log itself (never model-written).
RUNTIME_SECTIONS = ("artifact_heads", "references")
#: Every tier carries the user's rules: constraint sentences of user messages that are not re-read verbatim are
#: copied verbatim into ``user_constraints`` (the overflow of the pinned set, never paraphrased).
TIER_SECTIONS: dict[int, tuple[str, ...]] = {
    0: ("artifact_heads", "decisions", "open_issues", "user_constraints", "references"),
    1: ("artifact_heads", "decisions", "open_issues", "user_constraints", "references"),
    2: ("artifact_heads", "open_issues", "user_constraints"),
}
#: Sections a logged compaction must render (the runtime reserves the tokens for them; compaction_status checks it).
MUST_CARRY = ("artifact_heads", "user_constraints", "open_issues")
#: Rendering drops items from the end of this order first when the summary must shrink.
_PRIORITY = {"artifact_heads": 0, "user_constraints": 1, "open_issues": 2, "decisions": 3, "references": 4}
MAX_ITEM_CHARS = 400
_SKIP_KINDS = (COMPACTION_KIND, "delete")
_CONSTRAINT = re.compile(
    r"\b(must|never|always|only|don'?t|do not|avoid|keep|no more than|at most|at least|under|exactly|without|"
    r"should not|shouldn'?t|make sure|ensure|limit)\b", re.IGNORECASE)
_SENTENCE = re.compile(r"[^.!?\n;]+[.!?]?")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")

Decoder = Callable[[Sequence[int]], str]


class CompactionError(RuntimeError):
    pass


# ======================================================================= trust
def least_trusted(labels: Sequence[Trust | str], default: Trust = Trust.SYSTEM) -> Trust:
    """The lowest (least privileged) label; ``default`` when there is none."""
    return max((Trust(t) for t in labels), key=lambda t: t.rank, default=default)


def rendered_trust(t: Trust | str) -> Trust:
    """Label a summary block is ingested at: never above ``TOOL_VERIFIED`` (summaries are derived content)."""
    t = Trust(t)
    return t if t.rank >= Trust.TOOL_VERIFIED.rank else Trust.TOOL_VERIFIED


# ===================================================================== summary
@dataclass(frozen=True)
class SummaryItem:
    section: str
    text: str
    cites: tuple[str, ...]
    trust: str = Trust.UNTRUSTED.value
    data: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"section": self.section, "text": self.text, "cites": list(self.cites), "trust": self.trust}
        if self.data:
            out["data"] = dict(self.data)
        return out

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "SummaryItem":
        return cls(str(d["section"]), str(d["text"]), tuple(d.get("cites") or ()), str(d.get("trust", "untrusted")),
                   dict(d.get("data") or {}))


@dataclass(frozen=True)
class CompactionSummary:
    items: tuple[SummaryItem, ...] = ()

    def section(self, name: str) -> list[SummaryItem]:
        return [i for i in self.items if i.section == name]

    @property
    def trust(self) -> Trust:
        return least_trusted([i.trust for i in self.items])

    def to_dict(self) -> dict[str, Any]:
        return {"items": [i.to_dict() for i in self.items]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "CompactionSummary":
        return cls(tuple(SummaryItem.from_dict(i) for i in d.get("items") or ()))


# ============================================================ event classifiers
def is_context_event(ev: Event) -> bool:
    """Whether the event contributes positions to the runtime working context."""
    p = ev.payload
    if ev.kind == "ingest":
        return "tokens" in p or "multimodal" in p
    return ev.kind == "note" and p.get("role") == "assistant" and bool(p.get("tokens"))


def context_positions(ev: Event) -> int:
    p = ev.payload
    if ev.kind == "ingest" and "multimodal" in p:
        return int(p.get("positions", 0))
    return len(p.get("tokens") or [])


def is_reasoning(ev: Event) -> bool:
    return ev.kind == "note" and ev.payload.get("role") == "assistant" and "reasoning" in ev.payload


def pin_class(ev: Event) -> Optional[str]:
    """``system`` / ``user`` / ``explicit`` for pinned events (copied verbatim), ``request`` for pinned facts."""
    p, t = ev.payload, Trust(ev.trust)
    if ev.kind != "ingest":
        return None
    if "tokens" in p:
        if p.get("pin") is True:
            return "explicit"
        if t in (Trust.SYSTEM, Trust.DEVELOPER):
            return "system"
        if t is Trust.USER:
            return "user"
        return None
    if p.get("type") == "user_request" and t.at_least(Trust.USER):
        return "request"
    return None


# ======================================================================= plans
@dataclass(frozen=True)
class CompactionPlan:
    """Which events a compaction pins, keeps, re-reads and covers (all IDs; chronological)."""

    point: str  # the last event before the compaction (its chain hash is recorded)
    tier: int
    pinned: tuple[str, ...]  # every pinned event, context-bearing or fact-only
    prefix: tuple[str, ...]  # context-bearing pinned events older than the tail, re-read before the summary
    kept: tuple[str, ...]  # tier 0: older assistant actions kept verbatim
    recent: tuple[str, ...]  # the verbatim tail window
    covered: tuple[str, ...]  # everything else before the point: summarised, masked or dropped
    dropped_reasoning: tuple[str, ...]  # reasoning from an earlier user turn (only its opener is re-read)
    tail_k: int
    head: tuple[str, ...] = ()  # verbatim events before the summary, chronological (prefix, kept, older dropped)
    tail: tuple[str, ...] = ()  # verbatim events after the summary, chronological (the tail window)

    @property
    def cited(self) -> set[str]:
        return set(self.pinned) | set(self.kept) | set(self.recent) | set(self.covered) | set(self.dropped_reasoning)


def _usable(lineage: Sequence[Event]) -> list[Event]:
    return [e for e in lineage if e.kind not in _SKIP_KINDS]


def compaction_point(lineage: Sequence[Event]) -> Optional[str]:
    """The event a compaction at the head of ``lineage`` is anchored to: the last event that is not a deletion
    tombstone or another compaction (both may follow it, e.g. compacting right after a verified deletion)."""
    usable = _usable(lineage)
    return usable[-1].event_id if usable else None


def _user_text(ev: Event, decode: Optional[Decoder]) -> Optional[str]:
    """What a user said in ``ev`` (a ``user_request`` intake or a decoded USER token ingest), else ``None``."""
    c = pin_class(ev)
    if c == "request":
        return str(ev.payload.get("text", ""))
    if c == "user" and decode is not None:
        return decode(ev.payload["tokens"])
    return None


def plan_compaction(lineage: Sequence[Event], *, tier: int, tail_events: int,
                    tail_tokens: Optional[int] = None, user_pin_tokens: Optional[int] = None,
                    decode: Optional[Decoder] = None, system_openers: Optional[Collection[int]] = None) -> CompactionPlan:
    """Split ``lineage`` (root to head, deleted events excluded) for a compaction at its head.

    The tail window holds up to ``tail_events`` non-pinned context events, and stops growing once its
    non-pinned positions would pass ``tail_tokens`` (the newest event is always kept).

    USER messages outside the tail window: the brief (the first) and the latest are always re-read; older
    ones are re-read newest first while all of them together stay within ``user_pin_tokens`` positions
    (``None``: no cap). With ``decode`` only messages that state a rule (:func:`constraint_sentences`) are
    candidates; the others are covered (their runs are summarised, and they stay re-readable by event ID).
    Rule sentences of every user message that is not re-read reach the summary verbatim (``user_constraints``).

    With ``system_openers`` (the ``<|system|>`` / ``<|developer|>`` token IDs) only SYSTEM/DEVELOPER ingests that
    open a role block (tool manifest, permissions) are pinned; control-plane feedback ingested at SYSTEM trust
    inside ``<|tool_result|>`` (call statuses) is an ordinary tool result, so the pinned set does not grow with
    every step. Without it every SYSTEM/DEVELOPER token ingest is a candidate (first copy of each distinct one).
    """
    if tier not in TIER_SECTIONS:
        raise CompactionError(f"tier must be one of {sorted(TIER_SECTIONS)}")
    events = _usable(lineage)
    if not events:
        raise CompactionError("nothing to compact")
    openers = None if system_openers is None else set(system_openers)

    def kind(e: Event) -> Optional[str]:
        c = pin_class(e)
        if c == "system" and openers is not None and not (e.payload["tokens"] and e.payload["tokens"][0] in openers):
            return None  # SYSTEM-trust feedback, not a role block: an ordinary context event
        return c

    order = {e.event_id: i for i, e in enumerate(events)}
    ctx = [e for e in events if is_context_event(e)]
    user_pos = [order[e.event_id] for e in events if pin_class(e) in ("user", "request")]
    last_user = max(user_pos, default=-1)

    def stale(e: Event) -> bool:  # reasoning is kept within a user turn and dropped at the next user message
        return is_reasoning(e) and order[e.event_id] < last_user

    start, n, used_tokens = len(ctx), 0, 0
    if tail_events > 0:
        for i in range(len(ctx) - 1, -1, -1):
            counted = kind(ctx[i]) is None and not stale(ctx[i])
            if counted and n and tail_tokens is not None and used_tokens + context_positions(ctx[i]) > tail_tokens:
                break
            start = i
            if counted:
                n += 1
                used_tokens += context_positions(ctx[i])
                if n >= tail_events:
                    break
    older, window = ctx[:start], ctx[start:]
    window_ids = {e.event_id for e in window}
    # pinned set: the first copy of each distinct SYSTEM/DEVELOPER block (so the system block stays first and
    # repeated manifests are read once), a bounded set of USER messages (below), every USER message inside the tail
    # window (kept in place), explicit pins, and the control plane's user_request intakes (facts, never re-read)
    first: dict[str, str] = {}
    for e in events:
        if kind(e) == "system":
            first.setdefault(e.payload.get("segment_hash", e.event_id), e.event_id)
    keep_pinned = set(first.values())
    users = [e for e in events if pin_class(e) == "user"]
    if users:
        always = [users[0]] + ([users[-1]] if users[-1] is not users[0] else [])
        outside = [e for e in always if e.event_id not in window_ids]
        keep_pinned.update(e.event_id for e in always)
        shown = {e.payload.get("segment_hash", e.event_id) for e in always}
        shown |= {e.payload.get("segment_hash", e.event_id) for e in users if e.event_id in window_ids}
        used_tokens = sum(context_positions(e) for e in outside)
        candidates: list[Event] = []
        for e in users[1:-1]:  # first copy of each distinct older message not already re-read
            h = e.payload.get("segment_hash", e.event_id)
            if e.event_id in window_ids or h in shown:
                continue
            shown.add(h)
            if decode is None or constraint_sentences(decode(e.payload["tokens"])):
                candidates.append(e)
        for e in reversed(candidates):  # newest first, within the cap
            n_pos = context_positions(e)
            if user_pin_tokens is not None and used_tokens + n_pos > user_pin_tokens:
                continue
            keep_pinned.add(e.event_id)
            used_tokens += n_pos
    pinned = [e.event_id for e in events
              if pin_class(e) in ("explicit", "request") or e.event_id in keep_pinned
              or (pin_class(e) == "user" and e.event_id in window_ids)]
    pinned_set = set(pinned)
    # stale reasoning keeps only its opening token where the envelope after it is re-read verbatim
    dropped = [e.event_id for e in window if stale(e)]
    if tier == 0:
        dropped = [e.event_id for e in older if stale(e)] + dropped
    recent = [e.event_id for e in window if not stale(e) and (kind(e) is None or e.event_id in pinned_set)]
    prefix = [e.event_id for e in older if e.event_id in pinned_set]
    kept = [e.event_id for e in older if tier == 0 and e.kind == "note" and e.event_id not in pinned_set and not stale(e)]
    used = pinned_set | set(kept) | set(recent) | set(dropped)
    covered = [e.event_id for e in events if e.event_id not in used]
    head_ids = set(prefix) | set(kept) | (set(dropped) & {e.event_id for e in older})
    tail_ids = set(recent) | (set(dropped) & {e.event_id for e in window})
    return CompactionPlan(events[-1].event_id, tier, tuple(pinned), tuple(prefix), tuple(kept), tuple(recent),
                          tuple(covered), tuple(dropped), tail_events,
                          head=tuple(e.event_id for e in ctx if e.event_id in head_ids),
                          tail=tuple(e.event_id for e in ctx if e.event_id in tail_ids))


# ================================================================== compactors
@dataclass(frozen=True)
class CompactionRequest:
    """Everything a compactor may read: the lineage up to the compaction point and the plan."""

    events: tuple[Event, ...]
    plan: CompactionPlan
    sections: tuple[str, ...]
    decode: Optional[Decoder] = None

    def by_id(self) -> dict[str, Event]:
        return {e.event_id: e for e in self.events}

    def covered_events(self) -> list[Event]:
        cov = set(self.plan.covered)
        return [e for e in self.events if e.event_id in cov]


class Compactor(Protocol):
    name: str
    version: str

    def summarize(self, request: CompactionRequest) -> CompactionSummary: ...


def _clean(text: str, limit: int = MAX_ITEM_CHARS) -> str:
    return _CONTROL.sub(" ", text).strip()[:limit]


def _short(h: Any) -> str:
    return str(h)[:23] if h else "?"


def constraint_sentences(text: str) -> list[str]:
    """Sentences of a user message that state a rule (must, never, only, at most, ...), verbatim."""
    out = []
    for m in _SENTENCE.finditer(text or ""):
        s = m.group(0).strip()
        if s and _CONSTRAINT.search(s):
            out.append(s)
    return out


class HeuristicCompactor:
    """Deterministic rules over event payloads. Copies identifiers, enums and the user's own sentences;
    references everything else by event ID and hash."""

    name = "heuristic"
    version = "1"

    def __init__(self, decode: Optional[Decoder] = None) -> None:
        self.decode = decode

    # ------------------------------------------------------------- sections
    def summarize(self, request: CompactionRequest) -> CompactionSummary:
        items: list[SummaryItem] = []
        for section in request.sections:
            items += getattr(self, "_" + section)(request)
        return CompactionSummary(tuple(items))

    def _artifact_heads(self, req: CompactionRequest) -> list[SummaryItem]:
        return artifact_heads(req.events)

    def _decisions(self, req: CompactionRequest) -> list[SummaryItem]:
        out: list[SummaryItem] = []
        events = req.by_id()
        covered = set(req.plan.covered)
        for e in req.events:
            if e.event_id not in covered:
                continue
            p = e.payload
            if e.kind == "verification" and p.get("passed"):
                cites = [e.event_id] + ([p["receipt_event"]] if p.get("receipt_event") in events else [])
                labels = [events[c].trust for c in cites] + [c.get("trust", "untrusted") for c in p.get("committed") or []]
                done = ", ".join(f"{c.get('artifact_id')}@{_short(c.get('hash'))}" for c in p.get("committed") or [])
                out.append(SummaryItem("decisions", _clean(f"applied {p.get('tool')}" + (f" -> {done}" if done else "")),
                                       tuple(cites), least_trusted(labels).value,
                                       {"tool": p.get("tool"), "committed": [c.get("artifact_id") for c in p.get("committed") or []]}))
            elif e.kind == "final":
                out.append(SummaryItem("decisions", _clean(f"run {p.get('run_id')} finished: {p.get('status')}"),
                                       (e.event_id,), e.trust, {"status": p.get("status")}))
            elif e.kind == "escalation":
                out.append(SummaryItem("decisions", "escalated for flagship review", (e.event_id,), e.trust))
        return out

    def _open_issues(self, req: CompactionRequest) -> list[SummaryItem]:
        return open_issues(req.events)

    def _user_constraints(self, req: CompactionRequest) -> list[SummaryItem]:
        return user_constraints(req, self.decode)

    def _references(self, req: CompactionRequest) -> list[SummaryItem]:
        return references(req)


def user_constraints(req: CompactionRequest, decode: Optional[Decoder] = None) -> list[SummaryItem]:
    """Rule sentences the user stated that the rebuilt context does not re-read verbatim, copied verbatim.

    Sources are the control plane's ``user_request`` intakes (facts, never re-read) and USER token ingests the
    plan does not re-read (decoded with ``decode`` or ``req.decode``). A sentence already visible in a re-read USER
    message is skipped, so the summary carries exactly the overflow of the pinned set."""
    decode = decode or req.decode
    plan = req.plan
    reread = set(plan.prefix) | set(plan.kept) | set(plan.recent)
    seen: set[str] = set()
    for e in req.events:
        if e.event_id in reread and pin_class(e) == "user":
            seen.update(_clean(s) for s in constraint_sentences(_user_text(e, decode) or ""))
    out: list[SummaryItem] = []
    for e in req.events:
        if e.event_id in reread:
            continue
        for s in constraint_sentences(_user_text(e, decode) or ""):
            s = _clean(s)
            if s and s not in seen:
                seen.add(s)
                out.append(SummaryItem("user_constraints", s, (e.event_id,), e.trust))
    return out


def artifact_heads(events: Sequence[Event]) -> list[SummaryItem]:
    """Current version of every artifact, folded from ingests and committed verifications (as the control plane does)."""
    heads: dict[str, SummaryItem] = {}
    for e in events:
        p = e.payload
        if e.kind == "ingest" and "artifact_id" in p:
            aid = str(p["artifact_id"])
            heads[aid] = SummaryItem("artifact_heads", _clean(f"{aid} ({p.get('artifact_kind')}) at {_short(p.get('artifact_hash'))}"),
                                     (e.event_id,), e.trust,
                                     {"artifact_id": aid, "kind": p.get("artifact_kind"), "hash": p.get("artifact_hash")})
        elif e.kind == "verification" and p.get("passed"):
            for c in p.get("committed") or []:
                aid = str(c.get("artifact_id"))
                trust = least_trusted([e.trust, c.get("trust", Trust.UNTRUSTED.value)])
                heads[aid] = SummaryItem("artifact_heads", _clean(f"{aid} ({c.get('kind')}) at {_short(c.get('hash'))}"),
                                         (e.event_id,), trust.value,
                                         {"artifact_id": aid, "kind": c.get("kind"), "hash": c.get("hash")})
    return [heads[k] for k in sorted(heads)]


def open_issues(events: Sequence[Event]) -> list[SummaryItem]:
    """Failures after the last successful run. Built from status and error-class fields only (no free text)."""
    last_ok = max((i for i, e in enumerate(events) if e.kind == "final" and e.payload.get("status") == "succeeded"), default=-1)
    out: list[SummaryItem] = []
    for e in events[last_ok + 1:]:
        p = e.payload
        if e.kind == "receipt" and p.get("status") not in (None, "ok", "succeeded"):
            # a rejected call may name a tool the model made up: label it as untrusted-derived
            trust = Trust.UNTRUSTED.value if p.get("status") == "rejected" else e.trust
            out.append(SummaryItem("open_issues", _clean(f"{p.get('tool')} {p.get('status')} ({p.get('error_class')})"),
                                   (e.event_id,), trust, {"tool": p.get("tool"), "status": p.get("status"),
                                                          "error_class": p.get("error_class")}))
        elif e.kind == "verification" and p.get("passed") is False:
            failed = [r.get("probe") for r in p.get("results") or [] if not r.get("passed")]
            out.append(SummaryItem("open_issues", _clean(f"{p.get('tool')} failed verification: {', '.join(map(str, failed))}"),
                                   (e.event_id,), e.trust, {"tool": p.get("tool"), "failed_probes": failed}))
        elif e.kind == "plan" and p.get("parse_errors"):
            out.append(SummaryItem("open_issues", _clean(f"step {p.get('step')} plan rejected (unparseable)"),
                                   (e.event_id,), e.trust, {"step": p.get("step")}))
    return out


def references(req: CompactionRequest) -> list[SummaryItem]:
    """Masked context events (tool results, media) as hash references; tier 1 references media only."""
    out: list[SummaryItem] = []
    covered = set(req.plan.covered)
    for e in req.events:
        if e.event_id not in covered or not is_context_event(e) or e.kind != "ingest":
            continue
        p = e.payload
        if "multimodal" in p:
            assets = sorted({str(s.get("asset_id")) for s in p["multimodal"] if s.get("asset_id")})
            out.append(SummaryItem("references", _clean(f"media {', '.join(assets) or 'segment'}, {p.get('positions')} positions"),
                                   (e.event_id,), e.trust,
                                   {"event_id": e.event_id, "segment_hash": p.get("segment_hash"),
                                    "asset_refs": list(p.get("asset_refs") or []), "positions": p.get("positions")}))
        elif req.plan.tier == 0:
            out.append(SummaryItem("references", f"tool result, {len(p.get('tokens') or [])} tokens", (e.event_id,), e.trust,
                                   {"event_id": e.event_id, "segment_hash": p.get("segment_hash")}))
    return out


def render_event(ev: Event, decode: Optional[Decoder] = None, *, redact_reasoning: bool = False) -> dict[str, Any]:
    """A JSON-safe rendering of one event for model-written compactors, training pairs and evals.

    ``redact_reasoning`` replaces reasoning-slot text by its length (reasoning is redactable from exports)."""
    p = ev.payload
    out: dict[str, Any] = {"event_id": ev.event_id, "seq": ev.seq, "kind": ev.kind, "trust": ev.trust}
    if ev.kind == "ingest" and p.get("type") == "user_request":
        out["content"] = {"user_request": p.get("text")}
    elif ev.kind == "ingest" and "artifact_id" in p:
        out["content"] = {"artifact": {"artifact_id": p["artifact_id"], "kind": p.get("artifact_kind"), "hash": p.get("artifact_hash")}}
    elif ev.kind == "ingest" and "multimodal" in p:
        out["content"] = {"media": sorted({str(s.get("asset_id")) for s in p["multimodal"] if s.get("asset_id")}),
                          "positions": p.get("positions"), "segment_hash": p.get("segment_hash")}
    elif is_context_event(ev):
        toks = p.get("tokens") or []
        readable = decode is not None and not (redact_reasoning and is_reasoning(ev))
        body: dict[str, Any] = {"text": decode(toks)} if readable else {"tokens": len(toks), "segment_hash": content_hash(toks)}
        if ev.kind == "note":
            body["assistant"] = True
            body["reasoning"] = is_reasoning(ev)
        out["content"] = body
    elif ev.kind == "plan":
        env = p.get("envelope") or {}
        out["content"] = {"plan_id": env.get("plan_id"), "step": p.get("step"), "mode": p.get("mode"),
                          "calls": [c.get("tool") for c in env.get("calls") or []],
                          "assistant_message": env.get("assistant_message"), "parse_errors": len(p.get("parse_errors") or [])}
    elif ev.kind == "receipt":
        out["content"] = {"tool": p.get("tool"), "status": p.get("status"), "error_class": p.get("error_class"),
                          "artifact_refs": [{k: a.get(k) for k in ("artifact_id", "hash")} for a in p.get("artifact_refs") or []],
                          "output": p.get("output")}
    elif ev.kind == "verification":
        out["content"] = {"tool": p.get("tool"), "passed": p.get("passed"),
                          "committed": [{k: c.get(k) for k in ("artifact_id", "hash", "trust")} for c in p.get("committed") or []]}
    elif ev.kind == "final":
        out["content"] = {"status": p.get("status"), "unresolved_issues": list(p.get("unresolved_issues") or [])}
    else:
        out["content"] = {"type": p.get("type")} if isinstance(p, dict) else {}
    return out


def compactor_entries(events: Sequence[Event], decode: Optional[Decoder] = None, *,
                      redact_reasoning: bool = False) -> list[dict[str, Any]]:
    """Renderings of ``events`` for a model-written compactor, split by what each part may be trusted for.

    An event's label vouches for its structure, not for every string it carries (§9 rule 3, decision 20), so
    free text that stays untrusted whatever the event's label is moved into a separate entry labelled
    ``untrusted`` (same ``event_id``, so items can cite it), as the orchestrator does for observations:

    * a receipt's recorded ``security.untrusted_output_fields`` (transcripts, OCR, titles, tags) are stripped from
      its output; a receipt with no recorded security contract has its whole output moved (unknown fields are
      untrusted); a ``rejected`` receipt may name a tool the model made up, so all of it is untrusted;
    * a ``final`` event's ``unresolved_issues`` can quote rejected calls (made-up tool names, the model's
      arguments): the trusted part keeps only their count.

    Trusted and untrusted entries go to separate compactor calls (:class:`TrainedCompactor`), so text read from
    an untrusted entry can only produce untrusted items."""
    from ..agent.tools import extract_fields, strip_fields

    out: list[dict[str, Any]] = []
    for ev in events:
        entry = render_event(ev, decode, redact_reasoning=redact_reasoning)
        untrusted: Optional[dict[str, Any]] = None
        p = ev.payload if isinstance(ev.payload, dict) else {}
        if Trust(ev.trust) is not Trust.UNTRUSTED:
            if ev.kind == "receipt" and p.get("status") == "rejected":
                entry["trust"] = Trust.UNTRUSTED.value
            elif ev.kind == "receipt" and p.get("output"):
                output = p["output"]
                security = p.get("security")
                if not isinstance(security, Mapping):  # no recorded contract: the output's fields are unknown
                    entry["content"]["output"] = None
                    untrusted = {"output": output}
                else:
                    fields = [str(f) for f in security.get("untrusted_output_fields") or ()]
                    extracted = extract_fields(output, fields) if fields else {}
                    if fields:
                        entry["content"]["output"] = strip_fields(output, fields)
                    if extracted:
                        untrusted = {"untrusted_output_fields": extracted}
            elif ev.kind == "final" and p.get("unresolved_issues"):
                issues = list(p["unresolved_issues"])
                entry["content"]["unresolved_issues"] = len(issues)
                untrusted = {"unresolved_issues": issues}
        out.append(entry)
        if untrusted is not None:
            out.append({"event_id": ev.event_id, "seq": ev.seq, "kind": ev.kind, "trust": Trust.UNTRUSTED.value,
                        "content": untrusted})
    return out


class TrainedCompactor:
    """A model-written compactor behind the runtime's rules (the trained arm of the ablation).

    ``generate(prompt) -> str | dict`` returns ``{"items": [{"section", "text", "cites"}, ...]}`` for the
    narrative sections (decisions, open issues, user constraints); artifact heads and references always
    come from the log, and the runtime adds any user rule the model left out (:func:`runtime_summary`).
    The compactor reads trusted and untrusted inputs in **separate calls**, and every item from a call is
    labelled with the lowest trust among that call's inputs, whatever it cites: a summary written after
    reading untrusted content is untrusted (no injection laundering). Inputs are split per field, not per
    event (:func:`compactor_entries`): untrusted free text inside a verified receipt goes to the untrusted
    call only. Malformed output, unknown sections and citations outside the compacted range are dropped; if
    nothing usable is left, the ``fallback`` compactor's narrative is used and the fallback is recorded.
    """

    name = "trained"

    def __init__(self, generate: Callable[[dict], Any], *, version: str = "unversioned",
                 decode: Optional[Decoder] = None, fallback: Optional[Compactor] = None) -> None:
        self.generate = generate
        self.version = version
        self.decode = decode
        self.fallback = fallback if fallback is not None else HeuristicCompactor(decode)
        self.last_fallback: Optional[str] = None

    def summarize(self, request: CompactionRequest) -> CompactionSummary:
        self.last_fallback = None
        runtime = HeuristicCompactor(self.decode).summarize(
            CompactionRequest(request.events, request.plan, tuple(s for s in request.sections if s in RUNTIME_SECTIONS),
                              request.decode))
        narrative = tuple(s for s in request.sections if s not in RUNTIME_SECTIONS)
        if not narrative:
            return runtime
        entries = compactor_entries(request.covered_events(), self.decode)
        groups = [[r for r in entries if Trust(r["trust"]) is not Trust.UNTRUSTED],
                  [r for r in entries if Trust(r["trust"]) is Trust.UNTRUSTED]]
        items: list[SummaryItem] = []
        reason = None
        for group in groups:
            if not group:
                continue
            floor = least_trusted([r["trust"] for r in group])
            prompt = compactor_prompt(request, group, narrative, self.decode)
            try:
                out = self.generate(prompt)
            except Exception as exc:  # noqa: BLE001 - a failing compactor falls back, never breaks the session
                reason = f"generate raised {type(exc).__name__}"
                continue
            parsed, why = parse_model_items(out, narrative, {r["event_id"] for r in group})
            reason = reason or why
            items += [SummaryItem(i.section, i.text, i.cites, least_trusted([floor, i.trust]).value, i.data) for i in parsed]
        if not items:
            self.last_fallback = reason or "no usable items"
            fb = self.fallback.summarize(CompactionRequest(request.events, request.plan, narrative, request.decode))
            items = list(fb.items)
        return CompactionSummary(tuple(runtime.items) + tuple(items))


def compactor_prompt(request: CompactionRequest, events: Sequence[Event | Mapping[str, Any]], sections: Sequence[str],
                     decode: Optional[Decoder]) -> dict[str, Any]:
    """The input a model-written compactor sees for one call (the input side of an exported training pair).

    ``events`` are :func:`compactor_entries` renderings (raw events are rendered and split here)."""
    if all(isinstance(e, Event) for e in events):
        rendered = compactor_entries([e for e in events if isinstance(e, Event)], decode)
    else:
        rendered = [dict(e) for e in events if not isinstance(e, Event)]
    return {"task": POLICY_VERSION, "tier": request.plan.tier, "sections": list(sections),
            "events": rendered,
            "pinned_event_ids": list(request.plan.pinned),
            "instructions": "Summarise decisions and their reasons, unresolved issues and user constraints. "
                            "Cite the event_id of every source. Pinned events are kept verbatim: do not restate them."}


def parse_model_items(out: Any, sections: Sequence[str], allowed: Collection[str]) -> tuple[list[SummaryItem], Optional[str]]:
    """Parse and filter a model-written summary. Labels are assigned by the caller, never taken from the model."""
    import json

    data = out
    if isinstance(out, (str, bytes)):
        try:
            data = json.loads(out)
        except (ValueError, TypeError):
            return [], "output is not JSON"
    if not isinstance(data, Mapping) or not isinstance(data.get("items"), list):
        return [], "output has no items list"
    items, dropped = [], 0
    for raw in data["items"]:
        if not isinstance(raw, Mapping) or raw.get("section") not in sections or not isinstance(raw.get("text"), str):
            dropped += 1
            continue
        cites = raw.get("cites")
        if not isinstance(cites, list) or not cites or not all(isinstance(c, str) and c in allowed for c in cites):
            dropped += 1
            continue
        text = _clean(raw["text"])
        if text:
            items.append(SummaryItem(str(raw["section"]), text, tuple(dict.fromkeys(cites)), Trust.SYSTEM.value))
    return items, (f"dropped {dropped} malformed or uncited item(s)" if dropped else None)


def sanitize_summary(summary: CompactionSummary, request: CompactionRequest) -> CompactionSummary:
    """Keep items whose citations lie in the compaction's cited set; re-derive every label from the log.

    An item's label becomes the lowest of its declared label and its cited events' labels, so no compactor
    can raise a label; items with unknown sections, no citations or foreign citations are dropped.
    """
    events = request.by_id()
    allowed = request.plan.cited
    out = []
    for it in summary.items:
        if it.section not in SECTIONS or not it.cites or not all(c in allowed and c in events for c in it.cites):
            continue
        trust = least_trusted([it.trust] + [events[c].trust for c in it.cites])
        text = _clean(it.text)
        if text:
            out.append(SummaryItem(it.section, text, tuple(it.cites), trust.value, dict(it.data)))
    return CompactionSummary(tuple(out))


def runtime_summary(compactor: Compactor, request: CompactionRequest) -> CompactionSummary:
    """The summary the runtime logs: the compactor's output sanitised against the log, plus every user rule the
    compactor left out (rules belong to the pinned set: they are carried verbatim whatever the compactor writes)."""
    summary = sanitize_summary(compactor.summarize(request), request)
    if "user_constraints" not in request.sections:
        return summary
    have = {it.text for it in summary.section("user_constraints")}
    extra = tuple(it for it in user_constraints(request) if it.text not in have)
    return CompactionSummary(summary.items + extra) if extra else summary


# ================================================================== rendering
def _segment_body(items: Sequence[SummaryItem], tier: int, untrusted: bool) -> str:
    sections: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        entry: dict[str, Any] = {"text": it.text, "cites": list(it.cites)}
        sections.setdefault(it.section, []).append(entry)
    key = "context_compaction_untrusted" if untrusted else "context_compaction"
    # cited events stay in the log: they can be re-read by event ID (media re-fetched by hash)
    return canonical_json({key: {"tier": tier, **sections}})


def _segment_tokens(tokenizer, body: str, untrusted: bool) -> list[int]:
    from ..data.tokenizer import TRUST_TOKENS, UNTRUSTED_CLOSE_TOKEN

    ids = [tokenizer.special_id("<|tool_result|>")]
    if untrusted:
        ids.append(tokenizer.special_id(TRUST_TOKENS[Trust.UNTRUSTED]))
    ids += tokenizer.encode_ordinary(body)
    if untrusted:
        ids.append(tokenizer.special_id(UNTRUSTED_CLOSE_TOKEN))
    ids.append(tokenizer.special_id("<|/tool_result|>"))
    return ids


def render_segments(summary: CompactionSummary, tokenizer, *, tier: int, max_tokens: int) -> list[dict[str, Any]]:
    """Summary blocks as token segments: ``TOOL_VERIFIED``-capped items, then ``UNTRUSTED`` items in their own
    bracketed block. Lowest-priority items (oldest references, then decisions, ...) are dropped first until
    both blocks fit ``max_tokens``; every segment lists the item indices it renders."""
    indexed = list(enumerate(summary.items))
    keep = sorted(indexed, key=lambda p: (_PRIORITY.get(p[1].section, 9), -p[0]))  # most important, newest first

    def build(chosen: list[tuple[int, SummaryItem]]) -> list[dict[str, Any]]:
        chosen = sorted(chosen)
        segs = []
        for untrusted in (False, True):
            group = [(i, it) for i, it in chosen if (Trust(it.trust) is Trust.UNTRUSTED) == untrusted]
            if not group:
                continue
            trust = Trust.UNTRUSTED if untrusted else rendered_trust(least_trusted([it.trust for _, it in group]))
            toks = _segment_tokens(tokenizer, _segment_body([it for _, it in group], tier, untrusted), untrusted)
            segs.append({"trust": trust.value, "items": [i for i, _ in group], "tokens": toks})
        return segs

    def size(n: int) -> int:
        return sum(len(s["tokens"]) for s in build(keep[:n]))

    lo, hi = 0, len(keep)  # largest prefix of the priority order that fits (sizes grow with n)
    if size(hi) <= max_tokens:
        return build(keep)
    if size(0) > max_tokens:
        return []
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if size(mid) <= max_tokens else (lo, mid)
    return build(keep[:lo])


def must_carry_tokens(summary: CompactionSummary, tokenizer, *, tier: int) -> int:
    """Tokens the must-carry items (:data:`MUST_CARRY`) take rendered on their own.

    They come first in the rendering priority, so any budget of at least this many tokens renders all of them."""
    must = CompactionSummary(tuple(it for it in summary.items if it.section in MUST_CARRY))
    if not must.items:
        return 0
    return sum(len(s["tokens"]) for s in render_segments(must, tokenizer, tier=tier, max_tokens=1 << 62))


def rendered_items(segments: Sequence[Mapping[str, Any]]) -> set[int]:
    return {i for s in segments for i in s.get("items") or [] if isinstance(i, int)}


# ================================================================== payloads
@dataclass(frozen=True)
class CompactionPolicy:
    context_tokens: int
    trigger_fraction: float = 0.65
    target_fraction: float = 0.35
    tail_events: int = 4
    #: cap on re-read USER messages outside the tail window (the brief and the latest always stay), as a
    #: fraction of the target; older messages beyond it are covered and their rules carried verbatim
    user_pin_fraction: float = 0.25

    def __post_init__(self) -> None:
        if self.context_tokens <= 0:
            raise CompactionError("context_tokens must be > 0")
        if not 0 < self.target_fraction < self.trigger_fraction <= 1:
            raise CompactionError("need 0 < target_fraction < trigger_fraction <= 1")
        if self.tail_events < 0:
            raise CompactionError("tail_events must be >= 0")
        if not 0 <= self.user_pin_fraction <= 1:
            raise CompactionError("user_pin_fraction must be in [0, 1]")

    @classmethod
    def from_config(cls, cfg: "M63Config") -> "CompactionPolicy":
        rt = cfg.runtime
        return cls(rt.compaction_context_tokens or max(cfg.model.context_targets), rt.compaction_trigger_fraction,
                   rt.compaction_target_fraction, rt.compaction_tail_events)

    @property
    def trigger_tokens(self) -> int:
        return int(self.trigger_fraction * self.context_tokens)

    @property
    def target_tokens(self) -> int:
        return int(self.target_fraction * self.context_tokens)

    def to_dict(self) -> dict[str, Any]:
        return {"context_tokens": self.context_tokens, "trigger_fraction": self.trigger_fraction,
                "target_fraction": self.target_fraction, "tail_events": self.tail_events,
                "user_pin_fraction": self.user_pin_fraction}

    @property
    def user_pin_tokens(self) -> int:
        return int(self.user_pin_fraction * self.target_tokens)


def build_payload(request: CompactionRequest, summary: CompactionSummary, segments: Sequence[Mapping[str, Any]], *,
                  compactor: Compactor, model_version: str, tokenizer_version: str,
                  policy: Optional[CompactionPolicy], tokens_before: int, log: EventLog,
                  fallback: Optional[str] = None) -> dict[str, Any]:
    plan, events = request.plan, request.by_id()
    covered = [e for e in request.events if e.event_id in set(plan.covered)]
    seqs = [e.seq for e in covered] or [events[plan.point].seq]
    recipe = _recipe(request, segments)
    after = sum(len(s["tokens"]) for s in segments)
    for entry in recipe:
        if "event" in entry:
            ev = events[entry["event"]]
            after += (entry["span"][1] - entry["span"][0]) if "span" in entry else context_positions(ev)
    comp: dict[str, Any] = {"name": compactor.name, "version": getattr(compactor, "version", "")}
    if fallback:
        comp["fallback"] = fallback
    return {
        "type": "context_compaction",
        "policy_version": POLICY_VERSION,
        "tier": plan.tier,
        "point": plan.point,
        "point_chain_hash": log.get(plan.point).chain_hash,
        "covers": {"event_ids": list(plan.covered), "from_seq": min(seqs), "to_seq": max(seqs)},
        "pinned": list(plan.pinned),
        "pinned_hash": content_hash([events[e].payload_hash for e in plan.pinned]),
        "kept": list(plan.kept),
        "recent": list(plan.recent) + list(plan.dropped_reasoning),  # dropped reasoning: opener re-read only
        "dropped_reasoning": list(plan.dropped_reasoning),
        "retained_tail_k": plan.tail_k,
        "summary": summary.to_dict(),
        "summary_hash": content_hash(summary.to_dict()),
        "segments": [dict(s) for s in segments],
        # items logged but not rendered (lower-priority sections dropped to fit the budget); never must-carry
        "dropped_items": sorted(set(range(len(summary.items))) - rendered_items(segments)),
        "context": recipe,
        "compactor": comp,
        "model_version": model_version,
        "tokenizer_version": tokenizer_version,
        "policy": policy.to_dict() if policy else {},
        "context_tokens_before": int(tokens_before),
        "context_tokens_after": int(after),
        "trust": least_trusted([events[e].trust for e in plan.cited]).value,
    }


def _recipe(request: CompactionRequest, segments: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Ordered working context: older verbatim events (pins, kept actions), the summary, then the tail window.

    Reasoning from an earlier user turn is reduced to its opening token so the envelope after it keeps its
    ``<|assistant|>`` opener."""
    plan = request.plan
    dropped = set(plan.dropped_reasoning)

    def entry(e: str) -> dict[str, Any]:
        return {"event": e, "span": [0, 1]} if e in dropped else {"event": e}

    return [entry(e) for e in plan.head] + [{"segment": i} for i in range(len(segments))] + [entry(e) for e in plan.tail]


# ================================================================== validity
_TRUST_VALUES = frozenset(t.value for t in Trust)


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _str_list(x: Any) -> bool:
    return isinstance(x, list) and all(isinstance(i, str) for i in x)


def _malformed(p: Mapping[str, Any]) -> Optional[str]:
    """Why ``p`` is not shaped like a compaction payload the runtime can read, or ``None``.

    Everything :func:`compaction_status` and a rebuild from the recipe (``Session._apply_compaction``,
    :func:`rebuilt_positions`, ``Session.prefix_key``) index into is checked here, so a malformed event in a shared
    log is an invalid compaction that replay ignores, never an exception in every replay of the branch."""
    if not isinstance(p.get("point"), str):
        return "point is not an event id"
    covers = p.get("covers") or {}
    if not isinstance(covers, dict) or not _str_list(covers.get("event_ids") or []):
        return "covers is not a list of event ids"
    for key in ("pinned", "kept", "recent", "dropped_reasoning"):
        if not _str_list(p.get(key) or []):
            return f"{key} is not a list of event ids"
    if not isinstance(p.get("summary") or {}, dict):
        return "summary is not a mapping"
    segs = p.get("segments") or []
    if not isinstance(segs, list):
        return "segments is not a list"
    for s in segs:
        if (not isinstance(s, dict) or s.get("trust") not in _TRUST_VALUES or not isinstance(s.get("items") or [], list)
                or not isinstance(s.get("tokens"), list) or not all(_is_int(t) for t in s["tokens"])):
            return "segment is not {trust, items, tokens}"
    context = p.get("context") or []
    if not isinstance(context, list):
        return "context is not a list"
    for entry in context:
        if not isinstance(entry, dict):
            return "context entry is not a mapping"
        if "segment" in entry:
            if not _is_int(entry["segment"]):
                return "context segment index is not an integer"
        elif not isinstance(entry.get("event"), str):
            return "context entry names no event"
        elif "span" in entry and not (isinstance(entry["span"], list) and len(entry["span"]) == 2
                                      and all(_is_int(x) for x in entry["span"])):
            return "context span is malformed"
    return None


def compaction_status(log: EventLog, ev: Event, *, lineage_ids: Optional[Collection[str]] = None,
                      tokenizer_version: Optional[str] = None, vocab: Optional[tuple[int, int]] = None) -> str:
    """``"ok"`` when the compaction can stand in for the events it cites, else the reason it cannot.

    The compaction's ``point`` must be the last event before it on its lineage (:func:`compaction_point` of the
    events its parent link leads to, deleted events excluded): an event logged between the point and the compaction
    would be neither cited by it nor replayed after it. A malformed payload (``"malformed payload: ..."``) is
    invalid, never an exception.

    With ``vocab = (vocab_size, special_tokens)`` every summary segment must also be a bracketed tool result
    (``<|tool_result|> ... <|/tool_result|>``, with the untrusted markers inside when untrusted) whose body holds
    only ordinary in-vocabulary tokens, so a forged segment cannot open a role or tool-call span."""
    if ev.kind != COMPACTION_KIND:
        return "not a compaction"
    if log.is_deleted(ev.event_id):
        return "deleted"
    p = ev.payload
    if not isinstance(p, dict):
        return "malformed payload: not a mapping"
    if p.get("policy_version") != POLICY_VERSION:
        return "unknown policy version"
    if tokenizer_version is not None and p.get("tokenizer_version") != tokenizer_version:
        return "tokenizer changed (summary tokens are tokenizer-specific)"
    why = _malformed(p)
    if why:
        return f"malformed payload: {why}"
    cited = compaction_cited_ids(p) | {p["point"]}
    for eid in cited:
        if eid not in log:
            return f"cites unknown event {eid}"
        if log.is_deleted(eid):
            return f"cited event {eid} was deleted"
        if lineage_ids is not None and eid not in lineage_ids:
            return f"cited event {eid} is not on this lineage"
    if log.get(p["point"]).chain_hash != p.get("point_chain_hash"):
        return "chain hash at the compaction point does not match"
    if ev.parent_id is None or ev.parent_id not in log or _last_usable_before(log, ev.parent_id) != p["point"]:
        return "the compaction point is not the last event before the compaction"
    floor = least_trusted([log.get(c).trust for c in compaction_cited_ids(p)]).value
    if p.get("trust") != floor:
        return f"trust {p.get('trust')!r} is not the minimum of the cited events ({floor})"
    if ev.trust != floor:
        return "event label differs from the compaction's trust"
    try:
        summary = CompactionSummary.from_dict(p.get("summary") or {})
        for it in summary.items:
            Trust(it.trust)
            if not all(isinstance(c, str) for c in it.cites):
                raise TypeError("cites")
    except (KeyError, TypeError, ValueError, AttributeError):
        return "malformed summary"
    if content_hash(summary.to_dict()) != p.get("summary_hash"):
        return "summary hash mismatch"
    for it in summary.items:
        if not set(it.cites) <= cited:
            return "summary cites outside its range"
        floor = least_trusted([log.get(c).trust for c in it.cites])
        if Trust(it.trust).rank < floor.rank:
            return "summary item promoted above its sources"
    segs = p.get("segments") or []
    for s in segs:
        idx = s.get("items") or []
        if any(not _is_int(i) or not 0 <= i < len(summary.items) for i in idx):
            return "segment renders an unknown item"
        t = Trust(s["trust"])
        if t.rank < Trust.TOOL_VERIFIED.rank or any(Trust(summary.items[i].trust).rank > t.rank for i in idx):
            return "segment rendered above its items' trust"
    shown = rendered_items(segs)
    hidden = [i for i, it in enumerate(summary.items) if it.section in MUST_CARRY and i not in shown]
    if hidden:
        return f"must-carry item {hidden[0]} ({summary.items[hidden[0]].section}) is logged but not rendered"
    if vocab is not None:
        why = _segment_structure(segs, vocab)
        if why:
            return why
    for entry in p.get("context") or []:
        if "segment" in entry:
            if not 0 <= entry["segment"] < len(segs):
                return "context names an unknown segment"
        elif entry["event"] not in cited or not is_context_event(log.get(entry["event"])):
            return "context re-reads an event it does not cite"
        elif "span" in entry and not 0 <= entry["span"][0] < entry["span"][1]:
            return "context span is malformed"
    return "ok"


def _last_usable_before(log: EventLog, event_id: str) -> Optional[str]:
    """:func:`compaction_point` of the lineage ending at ``event_id`` (deleted events excluded), without copying it."""
    cur: Optional[str] = event_id
    while cur is not None:
        e = log.get(cur)
        if not log.is_deleted(cur) and e.kind not in _SKIP_KINDS:
            return cur
        cur = e.parent_id
    return None


def _segment_structure(segs: Sequence[Mapping[str, Any]], vocab: tuple[int, int]) -> Optional[str]:
    from ..data.tokenizer import UNTRUSTED_CLOSE_TOKEN, is_special_id, special_ids

    V, S = vocab
    try:
        ids = special_ids(V, S)
        open_, close = ids["<|tool_result|>"], ids["<|/tool_result|>"]
        u_open, u_close = ids["<|trust_untrusted|>"], ids[UNTRUSTED_CLOSE_TOKEN]
    except (KeyError, ValueError):
        return None  # a vocabulary without these specials: structure cannot be checked
    for s in segs:
        toks = s.get("tokens") or []
        unt = Trust(s.get("trust", Trust.UNTRUSTED.value)) is Trust.UNTRUSTED
        head = [open_] + ([u_open] if unt else [])
        tail = ([u_close] if unt else []) + [close]
        if len(toks) < len(head) + len(tail) or list(toks[:len(head)]) != head or list(toks[len(toks) - len(tail):]) != tail:
            return "segment is not a bracketed tool result"
        body = toks[len(head): len(toks) - len(tail)]
        if any(not isinstance(t, int) or isinstance(t, bool) or not 0 <= t < V or is_special_id(t, V, S) for t in body):
            return "segment body holds special or out-of-vocabulary tokens"
    return None


def active_compaction(log: EventLog, lineage: Sequence[Event], *, tokenizer_version: Optional[str] = None,
                      vocab: Optional[tuple[int, int]] = None) -> int:
    """Index in ``lineage`` of the latest compaction that is still valid, or -1."""
    for i in range(len(lineage) - 1, -1, -1):
        if lineage[i].kind == COMPACTION_KIND and compaction_status(
                log, lineage[i], lineage_ids={e.event_id for e in lineage[:i]}, tokenizer_version=tokenizer_version,
                vocab=vocab) == "ok":
            return i
    return -1


def rebuilt_positions(log: EventLog, lineage: Sequence[Event], *, tokenizer_version: Optional[str] = None,
                      vocab: Optional[tuple[int, int]] = None) -> int:
    """Positions the working context holds once rebuilt from ``lineage`` (root to head, deleted events excluded), as
    the runtime session rebuilds it: the active compaction's recipe plus every context event after it, or every
    context event when no compaction is valid."""
    comp = -1
    if any(e.kind == COMPACTION_KIND for e in lineage):
        comp = active_compaction(log, lineage, tokenizer_version=tokenizer_version, vocab=vocab)
    n = 0
    if comp >= 0:
        p = lineage[comp].payload
        segments = p.get("segments") or []
        for entry in p.get("context") or []:
            if "segment" in entry:
                n += len(segments[entry["segment"]].get("tokens") or [])
            elif "span" in entry:
                a, b = entry["span"]
                n += len(list(log.get(entry["event"]).payload.get("tokens") or [])[a:b])
            else:
                n += context_positions(log.get(entry["event"]))
    return n + sum(context_positions(e) for e in lineage[comp + 1:] if is_context_event(e))


# ============================================================ session driver
@dataclass(frozen=True)
class CompactionBuild:
    """A compaction as the runtime would log it, before it is logged (also what the eval suite scores)."""

    request: CompactionRequest
    summary: CompactionSummary
    segments: tuple[dict[str, Any], ...]
    verbatim_tokens: int  # positions of the events the rebuilt context re-reads
    floor_tokens: int  # tokens reserved for the must-carry items
    fallback: Optional[str] = None

    @property
    def tier(self) -> int:
        return self.request.plan.tier

    @property
    def tokens_after(self) -> int:
        return self.verbatim_tokens + sum(len(s["tokens"]) for s in self.segments)

    @property
    def rendered(self) -> CompactionSummary:
        """The items the model actually sees (dropped items are logged, never rendered)."""
        shown = rendered_items(self.segments)
        return CompactionSummary(tuple(it for i, it in enumerate(self.summary.items) if i in shown))

    @property
    def dropped(self) -> list[int]:
        return sorted(set(range(len(self.summary.items))) - rendered_items(self.segments))


def role_openers(tokenizer) -> Optional[set[int]]:
    """Token IDs that open a SYSTEM/DEVELOPER role block, or ``None`` when the tokenizer cannot say."""
    try:
        return {int(tokenizer.special_id(n)) for n in ("<|system|>", "<|developer|>")}
    except (AttributeError, KeyError, ValueError):
        return None


def build_compaction(lineage: Sequence[Event], tokenizer, *, policy: CompactionPolicy, compactor: Compactor,
                     decode: Optional[Decoder] = None, tiers: Sequence[int] = (0, 1, 2)) -> CompactionBuild:
    """Plan, summarise and render a compaction at the head of ``lineage`` (deleted events excluded).

    Tiers are tried in order; the first whose rebuilt context fits ``policy.target_tokens`` is used, else the
    smallest (on a tie, the one that drops fewer items). The summary gets ``target - verbatim`` tokens but never
    less than its must-carry items need, so artifact heads, user rules and open issues are always rendered;
    lower-priority items (decisions, references) are dropped first and listed in the payload's ``dropped_items``."""
    if not tiers:
        raise CompactionError("no tiers to try")
    best: Optional[CompactionBuild] = None
    openers = role_openers(tokenizer)
    for tier in tiers:
        plan = plan_compaction(lineage, tier=tier, tail_events=policy.tail_events, tail_tokens=policy.target_tokens // 2,
                               user_pin_tokens=policy.user_pin_tokens, decode=decode, system_openers=openers)
        req = CompactionRequest(tuple(_usable(lineage)), plan, TIER_SECTIONS[tier], decode)
        summary = runtime_summary(compactor, req)
        by = req.by_id()
        verbatim = sum(context_positions(by[e]) for e in plan.prefix + plan.kept + plan.recent)
        verbatim += len(plan.dropped_reasoning)  # their opening token only
        floor = must_carry_tokens(summary, tokenizer, tier=tier)
        segments = render_segments(summary, tokenizer, tier=tier, max_tokens=max(policy.target_tokens - verbatim, floor))
        cand = CompactionBuild(req, summary, tuple(segments), verbatim, floor, getattr(compactor, "last_fallback", None))
        if best is None or (cand.tokens_after, len(cand.dropped)) < (best.tokens_after, len(best.dropped)):
            best = cand  # on a tie, the tier that logs only what it renders
        if cand.tokens_after <= policy.target_tokens:
            best = cand
            break
    assert best is not None
    return best


def compact_session(session, tokenizer, *, compactor: Optional[Compactor] = None,
                    policy: Optional[CompactionPolicy] = None, force: bool = False,
                    tiers: Sequence[int] = (0, 1, 2)) -> Optional[Event]:
    """Compact ``session``'s working context when it exceeds ``policy.trigger_tokens`` (or always with ``force``).

    See :func:`build_compaction` for the tiers and the summary budget. Nothing is logged when compaction would
    not shrink the context. Returns the ``context_compaction`` event, or ``None``.

    A session without a working context (reclaimed, resumed, or reset because a deletion cascaded its compactions
    and the raw log no longer fits) is measured by the size it will have once rebuilt (:func:`rebuilt_positions`),
    so it is compacted before that rebuild overflows the model context.
    """
    policy = policy or CompactionPolicy.from_config(session.model.cfg)
    decode = _decoder(tokenizer)
    compactor = compactor or HeuristicCompactor(decode)
    before = session.tokens
    if session.cache is None:
        before = rebuilt_positions(session.log, list(session.log.replay(session.branch_id, tenant_id=session.tenant_id)),
                                   tokenizer_version=session.tokenizer_version, vocab=session._vocab)
    if not force and before <= policy.trigger_tokens:
        return None
    session.commit_assistant()
    lineage = list(session.log.replay(session.branch_id, tenant_id=session.tenant_id))
    build = build_compaction(lineage, tokenizer, policy=policy, compactor=compactor, decode=decode, tiers=tiers)
    if build.tokens_after >= before and not force:
        return None
    payload = build_payload(build.request, build.summary, build.segments, compactor=compactor,
                            model_version=session.model_version, tokenizer_version=session.tokenizer_version,
                            policy=policy, tokens_before=before, log=session.log, fallback=build.fallback)
    return session.compact(payload)


def _decoder(tokenizer) -> Optional[Decoder]:
    if tokenizer is None or not hasattr(tokenizer, "decode"):
        return None
    return lambda ids: tokenizer.decode([int(t) for t in ids], skip_special=True)


# ============================================================ training export
def export_compaction_pairs(log: EventLog, *, branch_id: Optional[str] = None, decode: Optional[Decoder] = None,
                            redact: Optional[Callable[[dict], dict]] = None,
                            redact_reasoning: bool = False) -> list[dict[str, Any]]:
    """Training pairs from logged, still-valid compactions (SFT input -> structured summary).

    Each pair carries the compactor input (the covered events as :func:`compactor_entries`: untrusted free text
    split into ``untrusted`` entries, so a trainer can rebuild the separate trusted and untrusted calls), the
    target summary with per-item trust labels, the pinned IDs (copied verbatim, never targets) and the pre- and
    post-compaction context recipes, so a trainer can add RECAP's self-distillation term (the same policy with
    the full history as teacher). The pair's trust is recomputed from the cited events, never read from the
    payload. Pairs are ``pending_review`` like trajectories.
    """
    branches = [branch_id] if branch_id else sorted(log.branches)
    out, seen = [], set()
    for b in branches:
        lineage = list(log.replay(b))
        ids_before: set[str] = set()
        for e in lineage:
            if e.kind == COMPACTION_KIND and e.event_id not in seen and compaction_status(log, e, lineage_ids=ids_before) == "ok":
                seen.add(e.event_id)
                p = e.payload
                events = [x for x in lineage if x.event_id in set(p["covers"]["event_ids"])]
                summary = CompactionSummary.from_dict(p["summary"])
                full_ctx = [x.event_id for x in lineage if x.event_id in ids_before and is_context_event(x)]
                trust = least_trusted([log.get(c).trust for c in compaction_cited_ids(p)])
                pair = {
                    "compaction_event_id": e.event_id,
                    "branch_id": b,
                    "tier": p["tier"],
                    "compactor": p["compactor"],
                    "input": {"task": POLICY_VERSION, "tier": p["tier"],
                              "events": compactor_entries(events, decode, redact_reasoning=redact_reasoning),
                              "pinned_event_ids": p["pinned"]},
                    "target": {"items": [{k: v for k, v in it.to_dict().items() if k != "data"} for it in summary.items
                                         if it.section not in RUNTIME_SECTIONS]},
                    "runtime_items": [it.to_dict() for it in summary.items if it.section in RUNTIME_SECTIONS],
                    "trust": trust.value,
                    "self_distillation": {"full_context_events": full_ctx, "compacted_context": p["context"]},
                    "context_tokens": {"before": p["context_tokens_before"], "after": p["context_tokens_after"]},
                    "labels": {"review_status": "pending_review", "contains_untrusted": trust is Trust.UNTRUSTED},
                }
                out.append(redact(pair) if redact else pair)
            ids_before.add(e.event_id)
    return out


__all__ = [
    "POLICY_VERSION", "SECTIONS", "TIER_SECTIONS", "CompactionError", "SummaryItem", "CompactionSummary",
    "CompactionPlan", "CompactionRequest", "CompactionPolicy", "Compactor", "HeuristicCompactor", "TrainedCompactor",
    "plan_compaction", "sanitize_summary", "render_segments", "render_event", "build_payload", "compaction_status",
    "active_compaction", "compact_session", "export_compaction_pairs", "least_trusted", "rendered_trust",
    "constraint_sentences", "artifact_heads", "open_issues", "is_context_event", "pin_class", "is_reasoning",
    "MUST_CARRY", "CompactionBuild", "build_compaction", "compactor_entries", "runtime_summary", "user_constraints",
    "must_carry_tokens", "rendered_items", "compaction_point", "role_openers", "rebuilt_positions",
]
