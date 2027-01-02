"""The M63 model as an orchestrator planner (blueprint §2, §10).

:class:`ModelPlanner` implements the ``ContextBundle -> envelope`` planner
contract of :class:`m63_omni.agent.orchestrator.Orchestrator`:

1. the bundle's request, artifact references, artifact summaries, tool manifest,
   and *new* observations are ingested into the runtime :class:`Session` with
   their trust labels. Untrusted text is wrapped in
   ``<|trust_untrusted|> ... <|/trust_untrusted|>``; each artifact summary is
   derived from content, so it carries its artifact's trust, capped at
   ``TOOL_VERIFIED`` (:func:`summary_trust`);
2. the model decodes an ``m63.actions/v1`` envelope with
   :class:`~m63_omni.runtime.structured.SchemaDecoder`. The model chooses the
   message, the number of calls, each tool, its arguments, and the escalation
   flag/reason; runtime code fills what the model must not invent (plan ID,
   idempotency keys, timeout class, verifier list, budget). Every envelope parses
   and every argument object validates against its tool schema, by construction.

Two optional behaviours, both off by default (``docs/RESEARCH_2026-12.md`` §7.2-§7.3):

* **reasoning slot** (``runtime.reasoning_budget_tokens`` / ``PlannerConfig.reasoning_tokens``): before the
  envelope the model may write up to that many tokens of free text between ``<|assistant|>`` and
  ``<|tool_call|>`` (it ends the segment by choosing ``<|tool_call|>``; the budget forces it). Only ordinary
  tokens are allowed, so reasoning cannot open a role, trust or tool-call span. The segment is logged as its own
  untrusted assistant note (``"reasoning"`` metadata) and is **never parsed**: actions come only from the
  schema-guided envelope. It stays in the working context (recurrent state cannot forget it selectively) across
  tool turns; the next compaction drops reasoning that precedes a newer user message (DeepSeek's retention rule);
* **compaction** (``runtime.compaction`` / ``PlannerConfig.compaction``): before and after ingesting a bundle,
  a working context past ``runtime.compaction_trigger_fraction`` of its budget is compacted into a
  ``context_compaction`` derived view (:mod:`runtime.compaction`), heuristic by default or a supplied
  ``compactor`` (``runtime.compactor: trained``). After a compaction the current artifact references and
  summaries (the timeline) are rendered fresh from the bundle right after the compacted context, unless the
  compaction re-reads them verbatim (Track C F3: system + pinned set + current timeline + summary + tail).

:func:`open_model_session` opens the control-plane session and the runtime
session on **one** :class:`EventLog`, so intake, plans, receipts, model input,
and model output are a single authoritative history. When the control plane
moves to another branch (undo, repair), the planner re-attaches the runtime
session to that branch before planning, restoring the matching model state, and
re-derives what that branch's context already holds: a manifest, request,
artifact reference, summary or observation is ingested again on a branch whose
lineage lacks the planner's earlier ingest of it (e.g. one forked before it).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import torch

from ..agent.control_plane import ControlPlane, Principal
from ..agent.control_plane import Session as ControlSession
from ..agent.orchestrator import ContextBundle
from ..agent.schemas import SCHEMA_VERSION, parse_envelope
from ..common import Trust, canonical_json
from ..data.tokenizer import TRUST_TOKENS, UNTRUSTED_CLOSE_TOKEN
from ..model.m63 import M63Omni
from .compaction import CompactionError, CompactionPolicy, Compactor, HeuristicCompactor, compact_session
from .session import Session
from .structured import SchemaDecoder

MESSAGE_SCHEMA = {"type": ["string", "null"], "maxLength": 160}
REASON_SCHEMA = {"type": "string", "minLength": 1, "maxLength": 160}


def summary_trust(artifact: Mapping[str, Any]) -> Trust:
    """Trust label for text derived from an artifact's content.

    Never above the artifact's own label and never above ``TOOL_VERIFIED``: the control plane vouches
    for references and structure, not for what the content says. Quarantined artifacts, and artifacts
    with a missing or unknown label, are ``UNTRUSTED``.
    """
    if artifact.get("quarantined"):
        return Trust.UNTRUSTED
    try:
        t = Trust(artifact.get("trust", Trust.UNTRUSTED.value))
    except ValueError:
        return Trust.UNTRUSTED
    return t if t.rank > Trust.TOOL_VERIFIED.rank else Trust.TOOL_VERIFIED


@dataclass
class PlannerConfig:
    temperature: float = 0.0
    max_calls: int = 4
    max_repair_attempts: int = 1
    max_string_tokens: int = 24
    max_array_items: int = 4
    max_context_tokens_per_item: int = 512
    think_harder_on_repair: bool = False  # run the looped block max_passes times once a repair is needed
    reasoning_tokens: Optional[int] = None  # reasoning budget before the envelope; None = runtime.reasoning_budget_tokens
    compaction: Optional[bool] = None  # compact the working context when over budget; None = runtime.compaction


class ModelPlanner:
    def __init__(self, session: Session, tokenizer, config: PlannerConfig = PlannerConfig(),
                 generator: Optional[torch.Generator] = None, compactor: Optional[Compactor] = None) -> None:
        self.session, self.tok, self.cfg, self.generator = session, tokenizer, config, generator
        # What the working context of the current branch already holds (re-derived by _sync_context when the
        # branch changes or a compaction is logged): de-dup keys of references, summaries and observations, and
        # the runs whose manifest and request were ingested.
        self._seen: set[str] = set()
        self._runs: set[str] = set()
        self._ingested: dict[str, set[str]] = {}  # de-dup key ("run:<run_id>" for a run) -> ingest event IDs, all branches
        self._ctx_branch = session.branch_id  # the branch _seen/_runs/_ctx_events describe
        self.envelopes: list[dict] = []
        rt = session.model.cfg.runtime
        self.reasoning_budget = rt.reasoning_budget_tokens if config.reasoning_tokens is None else int(config.reasoning_tokens)
        if self.reasoning_budget < 0:
            raise ValueError("reasoning_tokens must be >= 0")
        self.compaction_enabled = rt.compaction if config.compaction is None else bool(config.compaction)
        self.compaction_policy = CompactionPolicy.from_config(session.model.cfg) if self.compaction_enabled else None
        if self.compaction_enabled and compactor is None:
            if rt.compactor == "trained":
                raise ValueError("runtime.compactor is 'trained': pass compactor=TrainedCompactor(...) to the planner")
            compactor = HeuristicCompactor(lambda ids: tokenizer.decode(list(ids), skip_special=True))
        self.compactor = compactor
        self.compactions: list[str] = []  # context_compaction event IDs this planner logged
        self.reasoning: list[dict] = []  # decoded reasoning segments, for inspection (the log holds the tokens)
        self._reason_mask: Optional[torch.Tensor] = None
        self._compaction_retry: Optional[tuple[str, int]] = None
        self._ctx_events: dict[str, str] = {}  # artifact reference/summary key -> its ingest event in the working context

    # ----------------------------------------------------------- context
    def _special(self, name: str) -> int:
        return self.tok.special_id(name)

    def _ingest_text(self, opener: str, text: str, trust: Trust, closer: Optional[str] = None):
        ids = [self._special(opener)]
        untrusted = trust is Trust.UNTRUSTED
        if untrusted:
            ids.append(self._special(TRUST_TOKENS[Trust.UNTRUSTED]))
        ids += self.tok.encode_ordinary(text)[: self.cfg.max_context_tokens_per_item]
        if untrusted:
            ids.append(self._special(UNTRUSTED_CLOSE_TOKEN))
        if closer:
            ids.append(self._special(closer))
        return self.session.ingest(ids, trust=trust)

    def _record(self, key: str, event_id: str) -> None:
        self._ingested.setdefault(key, set()).add(event_id)

    def _sync_context(self) -> None:
        """Re-derive ``_seen`` / ``_runs`` / ``_ctx_events`` for the branch the session is on now.

        A run's manifest and request, and an observation, count as ingested when one of this planner's ingest events
        for it is in the branch's lineage (deleted ones included: deleting content never re-ingests it); an artifact
        reference or summary only while that event is still in the working context, i.e. after the active compaction
        or re-read verbatim by it.
        """
        s = self.session
        lineage = list(s.log.replay(s.branch_id, include_deleted=True, tenant_id=s.tenant_id))
        in_lineage = {e.event_id for e in lineage}
        in_context = in_lineage
        comp = None if s._compaction_id is None else next(
            (i for i, e in enumerate(lineage) if e.event_id == s._compaction_id), None)
        if comp is not None:
            ev = lineage[comp]
            in_context = {c["event"] for c in ev.payload.get("context") or [] if "event" in c and "span" not in c}
            in_context |= {e.event_id for e in lineage[comp + 1:]}
        self._seen, self._runs, self._ctx_events = set(), set(), {}
        for key, eids in self._ingested.items():
            if key.startswith("run:"):
                if eids & in_lineage:
                    self._runs.add(key[len("run:"):])
            elif key.startswith(("artifacts:", "summary:")):
                live = [e.event_id for e in lineage if e.event_id in eids and e.event_id in in_context]
                if live:
                    self._seen.add(key)
                    self._ctx_events[key] = live[-1]
            elif eids & in_lineage:
                self._seen.add(key)
        self._ctx_branch = s.branch_id

    def _ingest_context(self, b: ContextBundle) -> None:
        if b.run_id not in self._runs:
            self._runs.add(b.run_id)
            tools, third_party = [], []
            for t in b.tools:
                if t.get("origin") == "third_party":
                    # Everything a publisher wrote (description, annotations, property names, enum/const and
                    # pattern strings) is data, not system instructions (§9 rule 5): the SYSTEM block names the
                    # tool only, and its schema is read from the untrusted block. Decoding stays constrained by
                    # the manifest schema itself, whatever the model reads.
                    tools.append({"tool": t["tool"], "origin": "third_party", "arguments": "see third_party_tool_text",
                                  "description": ""})
                    third_party.append({"tool": t["tool"], "description": t.get("description", ""),
                                        "arguments": t["arguments"]})
                else:
                    tools.append({"tool": t["tool"], "arguments": t["arguments"], "description": t.get("description", "")})
            ev = self._ingest_text("<|system|>", canonical_json({"tools": tools, "verifiers": list(b.verifiers)}), Trust.SYSTEM)
            self._record("run:" + b.run_id, ev.event_id)
            if third_party:
                self._ingest_text("<|tool_result|>", canonical_json({"third_party_tool_text": third_party}), Trust.UNTRUSTED,
                                  "<|/tool_result|>")
            self._ingest_text("<|user|>", b.request["text"], Trust.USER)
        # The control plane vouches for artifact references, budget and mode; summaries are derived from
        # artifact *content*, so each is ingested at its own artifact's trust (never above TOOL_VERIFIED).
        refs = [{k: v for k, v in a.items() if k != "summary"} for a in b.artifacts]
        arts = canonical_json({"artifacts": refs, "budget": dict(b.remaining_budget), "mode": b.mode})
        key = "artifacts:" + arts
        if key not in self._seen:
            self._seen.add(key)
            self._ctx_events[key] = self._ingest_text("<|tool_result|>", arts, Trust.TOOL_VERIFIED, "<|/tool_result|>").event_id
            self._record(key, self._ctx_events[key])
        for a in b.artifacts:
            if "summary" not in a:
                continue
            body = canonical_json({"artifact_id": a.get("artifact_id"), "summary": a["summary"]})
            k = "summary:" + canonical_json([a.get("hash"), body])
            if k in self._seen:
                continue
            self._seen.add(k)
            self._ctx_events[k] = self._ingest_text("<|tool_result|>", body, summary_trust(a), "<|/tool_result|>").event_id
            self._record(k, self._ctx_events[k])
        for o in b.observations:
            k = "obs:" + canonical_json(o)
            if k in self._seen:
                continue
            self._seen.add(k)
            trust = Trust(o.get("trust", Trust.UNTRUSTED.value))
            if o.get("quarantined"):
                trust = Trust.UNTRUSTED
            ev = self._ingest_text("<|tool_result|>", canonical_json(o.get("content", {})), trust, "<|/tool_result|>")
            self._record(k, ev.event_id)

    # ----------------------------------------------------------- decoding
    def __call__(self, bundle: ContextBundle) -> dict[str, Any]:
        if bundle.branch_id != self.session.branch_id:
            try:
                self.session.attach_branch(bundle.branch_id)
            except CompactionError:
                # a deletion cascaded the branch's compactions and its raw log no longer fits: compact it afresh
                if not self._maybe_compact():
                    raise
        # before think_harder: its re-prefill rebuilds from the log, which needs a fresh compaction when a deletion
        # cascaded the branch's compactions (and compacting first makes that re-prefill shorter)
        self._maybe_compact()
        if self.session.branch_id != self._ctx_branch:
            self._sync_context()  # what was ingested on the old branch may not be in this one's lineage
        if self.cfg.think_harder_on_repair and bundle.mode == "repair" and self.session.model.cfg.loop.enabled:
            self.session.think_harder()  # cheaper than escalating to the flagship; logged and replayable
        self._ingest_context(bundle)
        if self._maybe_compact():
            self._ingest_context(bundle)  # the current artifacts again, right after the compacted context
        env = self.decode(bundle)
        self.envelopes.append(env)
        return env

    def _maybe_compact(self) -> bool:
        """Compact when over budget; ``True`` when a compaction was logged."""
        if not self.compaction_enabled:
            return False
        s, pol = self.session, self.compaction_policy
        # the working context was rebuilt from a compaction a deletion has since cascaded: it still holds what the
        # deleted events contributed, so re-derive it now from what is left
        stale = s._compaction_id is not None and s.log.is_deleted(s._compaction_id)
        retry = self._compaction_retry
        if not stale and retry is not None and retry[0] == s.branch_id and s.cache is not None and s.tokens < retry[1]:
            return False  # the last attempt could not shrink this context; wait until it has grown
        ev = compact_session(s, self.tok, compactor=self.compactor, policy=pol, force=stale)
        if ev is None:
            if s.tokens > pol.trigger_tokens:
                self._compaction_retry = (s.branch_id, s.tokens + pol.trigger_tokens - pol.target_tokens)
            return False
        self.compactions.append(ev.event_id)
        self._compaction_retry = None
        # artifact references and summaries the compaction does not re-read verbatim left the working context:
        # forget them so the next ingest renders the current ones fresh from the bundle
        self._sync_context()
        return True

    def _reasoning_allowed(self, width: int) -> torch.Tensor:
        """Ordinary tokens plus the ``<|tool_call|>`` terminator; every other special token is masked."""
        if self._reason_mask is None or self._reason_mask.numel() != width:
            mask = torch.zeros(width, dtype=torch.bool)
            for i in range(min(width, self.tok.vocab_size)):
                if self.tok.is_special(i):
                    continue
                try:
                    mask[i] = len(self.tok.token_bytes(i)) > 0
                except Exception:  # noqa: BLE001 - an ID the tokenizer never produces
                    continue
            mask[self._special("<|tool_call|>")] = True
            self._reason_mask = mask
        return self._reason_mask

    def _reason(self, plan_id: str) -> None:
        """Decode the bounded reasoning segment (after ``<|assistant|>``) and log it as an untrusted note."""
        s, end = self.session, self._special("<|tool_call|>")
        produced: list[int] = []
        stop = "budget"
        for _ in range(self.reasoning_budget):
            logits = s.next_logits()[0].float()
            allowed = self._reasoning_allowed(logits.shape[-1]).to(logits.device)
            logits = logits.masked_fill(~allowed, float("-inf"))
            if self.cfg.temperature > 0:
                tok = int(torch.multinomial(torch.softmax(logits / self.cfg.temperature, -1), 1, generator=self.generator))
            else:
                tok = int(logits.argmax())
            if tok == end:
                stop = "end"
                break
            s.feed([tok])
            produced.append(tok)
        meta = {"plan_id": plan_id, "budget": self.reasoning_budget, "tokens": len(produced), "stop": stop}
        s.commit_assistant({"reasoning": meta})
        self.reasoning.append({**meta, "text": self.tok.decode(produced, skip_special=True)})

    def decode(self, bundle: ContextBundle) -> dict[str, Any]:
        s, cfg = self.session, self.cfg
        if self.reasoning_budget > 0:
            s.feed([self._special("<|assistant|>")])
            self._reason(bundle.plan_id_hint)  # free text, never parsed; ends at <|tool_call|> or the budget
            s.feed([self._special("<|tool_call|>")])
        else:
            s.feed([self._special("<|assistant|>"), self._special("<|tool_call|>")])
        d = SchemaDecoder(s, self.tok, temperature=cfg.temperature, generator=self.generator,
                          max_string_tokens=cfg.max_string_tokens, max_array_items=cfg.max_array_items)
        plan_id = bundle.plan_id_hint
        d.force("{" + f'"schema_version": {json.dumps(SCHEMA_VERSION)}, "plan_id": {json.dumps(plan_id)}, "assistant_message": ')
        d.value(MESSAGE_SCHEMA, after=",")
        d.force(', "calls": [')
        tools = list(bundle.tools)
        cap = min(cfg.max_calls, int(bundle.remaining_budget.get("calls", cfg.max_calls))) if tools else 0
        n = 0
        while n < cap:
            stop = d.pick(["]", "{"] if n == 0 else [", ", "]"]) == (0 if n == 0 else 1)
            if stop:
                break
            if n:
                d.force(", ")
            d.force('{"tool": ')
            spec = tools[d.choose([json.dumps(t["tool"]) for t in tools])]
            d.force(', "arguments": ')
            d.value(spec["arguments"], after=",")
            n += 1
            d.force(f', "idempotency_key": {json.dumps(f"{plan_id}/call_{n}")}, '
                    f'"timeout_class": {json.dumps(spec["timeout_class"])}, '
                    f'"verify": {json.dumps(list(spec.get("default_verifiers", [])))}' + "}")
        repairs = min(cfg.max_repair_attempts, int(bundle.remaining_budget.get("repair_attempts", 0)))
        d.force(f'], "budget": {{"max_calls": {n}, "max_repair_attempts": {repairs}}}, "escalation": {{"required": ')
        if d.choose(["false", "true"]) == 1:
            d.force(', "reason": ')
            d.value(REASON_SCHEMA, after="}")
            d.force("}}")
        else:
            d.force(', "reason": null}}')
        s.feed([self._special("<|/tool_call|>")])
        s.commit_assistant({"structured": SCHEMA_VERSION, "plan_id": plan_id})
        env = json.loads(d.text)
        parse_envelope(env)  # by construction this never raises; keep it as an assertion
        return env


def open_model_session(
    control_plane: ControlPlane,
    principal: Principal,
    session_id: str,
    model: M63Omni,
    *,
    tokenizer_version: str = "bpe-v0",
    memory_enabled: bool = True,
) -> tuple[ControlSession, Session]:
    """Open a control-plane session and a runtime session that share one event log and artifact store."""
    cps = control_plane.open_session(principal, session_id)
    rt = Session(model, principal.tenant_id, session_id, event_log=cps.event_log, branch_id=cps.branch_id,
                 tokenizer_version=tokenizer_version, memory_enabled=memory_enabled, artifact_store=control_plane.store,
                 announce_attach=True)
    return cps, rt


def describe(bundle_or_env: Mapping[str, Any]) -> str:
    """Compact human-readable rendering of an envelope (for logs and demos)."""
    calls = ", ".join(c["tool"] for c in bundle_or_env.get("calls", []))
    return f"{bundle_or_env.get('plan_id')}: [{calls}] escalate={bundle_or_env.get('escalation', {}).get('required')}"
