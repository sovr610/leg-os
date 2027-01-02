"""The orchestration loop (blueprint §10, Appendix A ``generate``).

``intake → context bundle → plan → static validation → execute → verify →
repair/branch → finalize``

:class:`Orchestrator` drives one user request through that loop with a
pluggable *planner* — the M63 model in production, or a scripted planner in
tests — that maps a :class:`ContextBundle` to an ``m63.actions/v1`` envelope.
The orchestrator itself is deterministic runtime code; every power it
exercises goes through the :class:`~m63_omni.agent.control_plane.ControlPlane`.

Guarantees:

* **bounded** — at most ``max_steps`` planner turns, ``max_calls`` calls,
  ``max_repair_attempts`` repairs (the model's envelope budget may only lower
  these) and ``max_cost`` cost units per run;
* **untrusted output stays data** — tool output reaches the planner only as a
  trust-labelled, quarantined observation of the *current* run; it is never
  parsed for actions, never grants permissions or confirmations, and never
  carries over into later runs' context (§6 request-scoped quarantine);
* **repair/branch** — a failed step is fed back for a bounded repair; if the
  failed plan had already committed some calls, the repair starts on a new
  named branch from the pre-plan state instead of reversing anything (and if no
  branch can be created, the run stops instead of repairing on that state);
* **escalation** — on failure (or a hard rule) the calibrated router decides
  between repair and handoff; the model's own flag is only a feature. Once the
  planner has seen untrusted content, nothing the model produced (hedging text,
  its escalation flag, rejected proposals, model-requested verifiers) counts,
  automatic escalations from tainted steps are capped (none by default), and all
  automatic escalations are capped per session (``docs/RESEARCH_2026-12.md`` §9
  rule 6); a user's request for flagship review is always honoured;
* **needs user** — a call blocked for provenance (``provenance_required``,
  ``destination_not_allowed``) is not a model failure and never counts towards
  escalation: its report is returned in :attr:`RunResult.pending_confirmations`
  for the user to review (a destination block lists the unregistered destination
  under ``hard_errors``: the user registers it rather than confirming);
* **run-scoped grants** — confirmations a user turn carries are revoked when the
  run ends, however it ends (an exception included);
* **honest finalisation** — :class:`~m63_omni.agent.schemas.FinalResponse`
  status, completed artifacts and receipts are derived from receipts and
  verification results. A failed call counts as resolved only when a later
  step redid it (the same tool succeeded; for a needs-user block, the very same
  call), so an unrelated success never forgives it. The model's message is used
  only when everything it could be claiming is backed by a successful, verified
  receipt and no needs-user block is still waiting;
* **recorded** — every path (success, failure, recovered, escalated) is in
  the event log, and :meth:`Orchestrator.export_trajectories` returns redacted
  trajectories for later training after review (§8, §10).
"""

from __future__ import annotations

import copy
import dataclasses
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

from ..common import Trust, canonical_json, content_hash, short_id
from .control_plane import BranchError, CallOutcome, ControlPlane, PreflightReport, RunBudget, Session, child_branch_name
from .provenance import ProvenanceReport
from .escalation import (
    EscalationContext,
    EscalationDecision,
    EscalationFeatures,
    EscalationRouter,
    constraint_complexity,
    uncertainty_from_text,
)
from .schemas import (
    SCHEMA_VERSION,
    ActionEnvelope,
    BranchRequest,
    CompletedArtifact,
    EnvelopeError,
    ErrorClass,
    EscalationRequest,
    FinalResponse,
    ReceiptStatus,
    parse_envelope,
)
from .security import storable_text
from .timeline import TIMELINE_KIND, summarize_timeline
from .tools import UnknownToolError, extract_fields, strip_fields

_CITED_HASH = re.compile(r"sha256:[0-9a-f]{64}")  # content/receipt hashes a final message may cite

__all__ = [
    "UserRequest",
    "ContextBundle",
    "PlannerResponse",
    "Planner",
    "ScriptedPlanner",
    "final_envelope",
    "OrchestratorConfig",
    "StepRecord",
    "RunResult",
    "Orchestrator",
]

_UNSUPPORTED = {ErrorClass.UNKNOWN_TOOL.value, ErrorClass.UNKNOWN_VERSION.value, ErrorClass.MANIFEST_UNVERIFIED.value}
#: Blocked until the user reviews provenance: not a model failure, never escalation evidence.
_NEEDS_USER = {ErrorClass.PROVENANCE_REQUIRED.value, ErrorClass.DESTINATION_NOT_ALLOWED.value}
_UNSAFE = {
    ErrorClass.PERMISSION_DENIED.value,
    ErrorClass.CONFIRMATION_REQUIRED.value,
    ErrorClass.TENANT_ISOLATION.value,
}
_TOOL_ORIGIN_ERRORS = {ErrorClass.TOOL_EXCEPTION.value, ErrorClass.INVALID_OUTPUT.value}


@dataclass(frozen=True)
class UserRequest:
    """A user turn (``USER`` trust).

    ``confirmations`` lists ``(tool_ref, arguments)`` pairs the user explicitly
    approved (needed for destructive tools). ``domain_shift`` comes from an
    upstream out-of-distribution detector; ``flagship_review`` is the user
    asking for flagship review (a hard escalation rule).

    User-turn grants, applied right after intake in this order:
    ``destinations`` (registered for egress tools), ``delegations`` (artifact IDs
    the user vouches for, or ``(artifact_id, hash)`` pairs naming the exact
    version the user reviewed), ``confirmations``, then ``provenance_confirmations``
    (``(tool_ref, arguments, report shown)``). A confirmation that cannot be
    granted (stale report, unknown tool, malformed report) is recorded and
    ignored. Confirmations from a user turn last for that run only.
    """

    text: str
    flagship_review: bool = False
    domain_shift: float = 0.0
    expected_quality_gain: Optional[float] = None
    confirmations: tuple[tuple[str, Mapping[str, Any]], ...] = ()
    destinations: tuple[str, ...] = ()
    delegations: tuple[str | tuple[str, str], ...] = ()
    provenance_confirmations: tuple[tuple[str, Mapping[str, Any], Any], ...] = ()


@dataclass(frozen=True)
class ContextBundle:
    """What the planner sees: typed references and compact, trust-labelled summaries."""

    run_id: str
    step: int
    mode: str  # "initial" | "repair" | "continuation"
    request: Mapping[str, Any]
    tenant_id: str
    session_id: str
    branch_id: str
    plan_id_hint: str
    artifacts: tuple[Mapping[str, Any], ...]
    tools: tuple[Mapping[str, Any], ...]
    verifiers: tuple[str, ...]
    observations: tuple[Mapping[str, Any], ...]
    remaining_budget: Mapping[str, float]

    def to_dict(self) -> dict[str, Any]:
        return json.loads(
            canonical_json(
                {
                    "run_id": self.run_id,
                    "step": self.step,
                    "mode": self.mode,
                    "request": dict(self.request),
                    "tenant_id": self.tenant_id,
                    "session_id": self.session_id,
                    "branch_id": self.branch_id,
                    "plan_id_hint": self.plan_id_hint,
                    "artifacts": [dict(a) for a in self.artifacts],
                    "tools": [dict(t) for t in self.tools],
                    "verifiers": list(self.verifiers),
                    "observations": [dict(o) for o in self.observations],
                    "remaining_budget": dict(self.remaining_budget),
                }
            )
        )

    @property
    def bundle_hash(self) -> str:
        return content_hash(self.to_dict())

    def artifact(self, artifact_id: str) -> Optional[Mapping[str, Any]]:
        return next((a for a in self.artifacts if a["artifact_id"] == artifact_id), None)


@dataclass(frozen=True)
class PlannerResponse:
    """Optional wrapper so a planner can report sample/draft disagreement (a router feature)."""

    output: Any
    model_disagreement: float = 0.0


Planner = Callable[[ContextBundle], Any]


def final_envelope(plan_id: str, message: Optional[str], *, escalate: bool = False, reason: Optional[str] = None) -> dict[str, Any]:
    """A zero-call envelope: the planner's way of saying "finalize"."""
    return {
        "schema_version": SCHEMA_VERSION,
        "plan_id": plan_id,
        "assistant_message": message,
        "calls": [],
        "budget": {"max_calls": 0, "max_repair_attempts": 0},
        "escalation": {"required": escalate, "reason": reason},
    }


class ScriptedPlanner:
    """Deterministic planner for tests and demos.

    Each script item is an envelope (dict / JSON text / ``ActionEnvelope``),
    a :class:`PlannerResponse`, or a callable ``bundle -> item``. When the
    script is exhausted it finalises with ``final_message``. Every bundle it
    receives is kept in :attr:`bundles` for inspection.
    """

    def __init__(self, script: Sequence[Any], *, final_message: Optional[str] = "Done.") -> None:
        self.script = list(script)
        self.final_message = final_message
        self.bundles: list[ContextBundle] = []
        self._i = 0

    def __call__(self, bundle: ContextBundle) -> Any:
        self.bundles.append(bundle)
        if self._i < len(self.script):
            item = self.script[self._i]
            self._i += 1
            return item(bundle) if callable(item) else copy.deepcopy(item)
        return final_envelope(bundle.plan_id_hint, self.final_message)


@dataclass(frozen=True)
class OrchestratorConfig:
    max_steps: int = 8
    max_calls: int = 16
    max_repair_attempts: int = 2
    max_cost: float = 32.0
    artifact_summarizers: Mapping[str, Callable[[Any], Mapping[str, Any]]] = field(
        default_factory=lambda: {TIMELINE_KIND: summarize_timeline}
    )
    max_escalations_per_session: Optional[int] = 3  # automatic escalations, all branches; None = no cap
    max_tainted_escalations_per_session: Optional[int] = 0  # automatic escalations decided after untrusted content


@dataclass(frozen=True)
class StepRecord:
    step: int
    mode: str
    context: Mapping[str, Any]
    envelope: Optional[ActionEnvelope]
    raw_output_hash: str
    parse_errors: tuple[str, ...]
    preflight_errors: tuple[str, ...]
    outcomes: tuple[CallOutcome, ...]
    plan_event_id: str
    is_final: bool = False
    escalation: Optional[EscalationDecision] = None
    branch_created: Optional[str] = None
    model_disagreement: float = 0.0

    @property
    def succeeded(self) -> bool:
        """All proposed calls executed and verified (False for rejected/unparseable plans)."""
        if self.envelope is None or self.parse_errors or self.preflight_errors:
            return False
        return len(self.outcomes) == len(self.envelope.calls) and all(o.succeeded for o in self.outcomes)

    @property
    def failed(self) -> bool:
        return not self.is_final and not self.succeeded

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "mode": self.mode,
            "context": dict(self.context),
            "envelope": self.envelope.to_dict() if self.envelope else None,
            "raw_output_hash": self.raw_output_hash,
            "parse_errors": list(self.parse_errors),
            "preflight_errors": list(self.preflight_errors),
            "calls": [o.to_dict() for o in self.outcomes],
            "plan_event_id": self.plan_event_id,
            "is_final": self.is_final,
            "succeeded": self.succeeded,
            "escalation": self.escalation.to_dict() if self.escalation else None,
            "branch_created": self.branch_created,
            "model_disagreement": self.model_disagreement,
        }


@dataclass(frozen=True)
class RunResult:
    run_id: str
    final: FinalResponse
    outcome: str  # "success" | "recovered" | "failure" | "escalated"
    steps: tuple[StepRecord, ...]
    budget: Mapping[str, float]
    branch_id: str
    escalation: Optional[EscalationDecision]
    final_event_id: str
    pending_confirmations: tuple[ProvenanceReport, ...] = ()  # gated calls the user must review to unblock

    @property
    def outcomes(self) -> list[CallOutcome]:
        return [o for s in self.steps for o in s.outcomes]


class Orchestrator:
    """Runs user requests through the §10 loop against a control plane and a planner."""

    def __init__(
        self,
        control_plane: ControlPlane,
        planner: Planner,
        *,
        router: Optional[EscalationRouter] = None,
        config: OrchestratorConfig = OrchestratorConfig(),
    ) -> None:
        self.cp = control_plane
        self.planner = planner
        self.router = router if router is not None else EscalationRouter()
        self.config = config
        self._trajectories: list[dict[str, Any]] = []

    # ================================================================== run
    def run(self, session: Session, request: UserRequest | str) -> RunResult:
        req = UserRequest(request) if isinstance(request, str) else request
        cfg = self.config
        run_id = "run_" + short_id(session.tenant_id, session.session_id, len(session.event_log), req.text, n=12)
        budget = RunBudget(cfg.max_calls, min(cfg.max_repair_attempts, self.cp.limits.max_repair_attempts), cfg.max_cost)
        start_branch = session.branch_id

        # ---- intake (USER trust); confirmations come only from the user turn
        intake = session.event_log.append_ingest(
            segment_hash=content_hash(req.text),
            asset_refs=[],
            trust=Trust.USER,
            branch_id=session.branch_id,
            extra=self.cp.redactor.redact(
                {"type": "user_request", "run_id": run_id, "text": req.text, "flagship_review": req.flagship_review}
            ),
        )
        granted: list[str] = []
        try:
            return self._run(session, req, run_id, budget, start_branch, intake, granted)
        finally:
            self.cp.revoke_confirmations(session, granted)  # user-turn confirmations are scoped to this run

    def _grant(self, session: Session, req: UserRequest, granted: list[str]) -> None:
        """Apply the user turn's grants. One that cannot be applied (invalid destination, a delegation
        whose artifact changed since the user reviewed it, a stale report) is recorded and skipped:
        the run goes on without it, failing closed."""
        def refused(kind: str, what: str, exc: Exception) -> None:  # the user's text may not even be storable
            self.cp.record(session, "note", {"type": kind, "what": storable_text(what[:200]),
                                             "reason": storable_text(f"{type(exc).__name__}: {str(exc)[:200]}")})

        for destination in req.destinations:
            try:
                self.cp.register_destination(session, destination)
            except Exception as exc:  # noqa: BLE001
                refused("refused_destination", str(destination), exc)
        for item in req.delegations:
            artifact_id, expected = (item, None) if isinstance(item, str) else (item[0], item[1])
            try:
                self.cp.delegate(session, artifact_id, reason="user turn", expected_hash=expected)
            except Exception as exc:  # noqa: BLE001
                refused("refused_delegation", str(artifact_id), exc)
        grants = [(t, a, None) for t, a in req.confirmations] + list(req.provenance_confirmations)
        for tool_ref, args, shown in grants:
            try:
                granted.append(self.cp.confirm(session, tool_ref, args, provenance=shown))
            except Exception as exc:  # noqa: BLE001 - stale, understated or malformed: fail closed, keep a record
                self.cp.record(session, "note", {"type": "stale_confirmation", "tool": storable_text(str(tool_ref)[:200]),
                                                 "reason": storable_text(f"{type(exc).__name__}: {str(exc)[:200]}")})

    def _run(self, session: Session, req: UserRequest, run_id: str, budget: RunBudget, start_branch: str,
             intake: Any, granted: list[str]) -> RunResult:
        cfg = self.config
        self._grant(session, req, granted)

        steps: list[StepRecord] = []
        observations: list[dict[str, Any]] = []
        decision: Optional[EscalationDecision] = None
        final_message: Optional[str] = None

        if req.flagship_review:
            decision = self.router.decide(
                EscalationContext(
                    EscalationFeatures(domain_shift=req.domain_shift),
                    user_requested_review=True,
                    expected_quality_gain=req.expected_quality_gain,
                )
            )
        else:
            for step_no in range(cfg.max_steps):
                mode = "initial" if not steps else ("repair" if steps[-1].failed else "continuation")
                bundle = self._bundle(session, run_id, step_no, mode, req, observations, budget)
                record = self._plan_and_execute(session, run_id, step_no, mode, bundle, budget)
                steps.append(record)
                env = record.envelope
                if record.is_final:
                    final_message = env.assistant_message if env else None
                    if env is not None and env.escalation.required:
                        decision = self._decide(session, req, steps, record, budget)
                        steps[-1] = _with(record, escalation=decision)
                    break
                observations = self._observations(record)
                if record.succeeded and not (env is not None and env.escalation.required):
                    continue
                decision = self._decide(session, req, steps, record, budget)
                steps[-1] = record = _with(record, escalation=decision)
                if decision.escalate:
                    break
                if record.succeeded:  # model asked to escalate but the policy declined; carry on
                    decision = None
                    continue
                if budget.repairs_left <= 0:
                    break
                budget.repairs_used += 1
                try:
                    branch = self._maybe_branch_for_repair(session, run_id, record, budget)
                except BranchError:  # never repair on top of the failed plan's partial commit
                    break
                if branch:
                    steps[-1] = _with(record, branch_created=branch)
                decision = None

        escalation_req = None
        if decision is not None and decision.escalate:
            with session.lock:  # check the cap and record the escalation atomically (concurrent runs)
                if "user_requested_review" not in decision.hard_rules and self._over_cap(session, decision.tainted):
                    decision = dataclasses.replace(decision, escalate=False, capped=True)
                    if steps:
                        steps[-1] = _with(steps[-1], escalation=decision)
                else:
                    escalation_req = self._escalation_request(session, req, steps, decision, budget)
                    self.cp.record(session, "escalation",
                                   {"run_id": run_id, **escalation_req.to_dict(), "decision": decision.to_dict()})
        final = self._finalize(session, steps, final_message, decision, escalation_req)
        final_ev = self.cp.record(session, "final", {"run_id": run_id, **final.to_dict()})

        if final.status == "escalated":
            outcome = "escalated"
        elif final.status == "succeeded":
            outcome = "recovered" if any(s.failed for s in steps) else "success"
        else:
            outcome = "failure"
        pending: dict[str, ProvenanceReport] = {}
        for s in steps:
            for o in s.outcomes:
                if o.provenance is not None:
                    pending[o.provenance.args_hash] = o.provenance
        result = RunResult(
            run_id, final, outcome, tuple(steps), budget.to_dict(), session.branch_id,
            decision if decision is not None and decision.escalate else None, final_ev.event_id,
            tuple(pending.values()),
        )
        self._trajectories.append(self._trajectory(session, req, result, start_branch, intake.event_id))
        return result

    # ============================================================ one step
    def _plan_and_execute(
        self, session: Session, run_id: str, step_no: int, mode: str, bundle: ContextBundle, budget: RunBudget
    ) -> StepRecord:
        raw: Any = None
        disagreement = 0.0
        parse_errors: list[str] = []
        env: Optional[ActionEnvelope] = None
        try:
            raw = self.planner(bundle)
            if isinstance(raw, PlannerResponse):
                disagreement = float(raw.model_disagreement)
                raw = raw.output
            env = parse_envelope(raw)
        except EnvelopeError as exc:
            parse_errors = list(exc.errors)
        except Exception as exc:  # a crashing planner is a failed step, never a crashed loop
            parse_errors = [f"planner raised {type(exc).__name__}: {exc}"]
        try:
            raw_hash = content_hash(raw if isinstance(raw, (str, bytes)) else json.loads(canonical_json(raw)))
        except Exception:  # noqa: BLE001 - anything unhashable as JSON: hash a bounded, encodable rendering
            try:
                raw_hash = content_hash(repr(raw)[:100_000].encode("utf-8", "backslashreplace").decode("ascii", "replace"))
            except Exception:  # noqa: BLE001 - e.g. an int too large to render
                raw_hash = content_hash(type(raw).__name__)
        env_dict: Optional[dict[str, Any]] = None
        if env is not None:
            try:
                env_dict = env.to_dict()
                canonical_json(env_dict).encode("utf-8")  # it must be storable, not just parseable
            except Exception as exc:  # noqa: BLE001 - an envelope we cannot even record is a parse error
                env, env_dict, parse_errors = None, None, [f"envelope could not be recorded ({type(exc).__name__})"]
        # parse errors may quote raw model output: keep them storable (lone surrogates and all)
        parse_errors = [e.encode("utf-8", "backslashreplace").decode("utf-8") for e in parse_errors]

        plan_ev = self.cp.record(
            session,
            "plan",
            {
                "type": "plan",
                "run_id": run_id,
                "step": step_no,
                "mode": mode,
                "bundle_hash": bundle.bundle_hash,
                "raw_output_hash": raw_hash,
                "envelope": env_dict,
                "parse_errors": parse_errors,
            },
            trust=Trust.UNTRUSTED,  # a model proposal carries no authority until validated
        )
        common = dict(
            step=step_no, mode=mode, context=bundle.to_dict(), envelope=env, raw_output_hash=raw_hash,
            parse_errors=tuple(parse_errors), plan_event_id=plan_ev.event_id, model_disagreement=disagreement,
        )
        if env is None:
            return StepRecord(preflight_errors=(), outcomes=(), **common)
        if not env.calls:
            return StepRecord(preflight_errors=(), outcomes=(), is_final=True, **common)

        budget.tighten(max_repair_attempts=env.budget.max_repair_attempts)
        outcomes: list[CallOutcome] = []
        try:
            report: PreflightReport = self.cp.preflight(session, env, budget=budget)
            outcomes = [r for r in report.rejections if r is not None]
            errors = tuple(report.errors())
            if report.ok:
                for call in env.calls:
                    outcome = self.cp.execute_call(session, call, plan_id=env.plan_id, budget=budget)
                    outcomes.append(outcome)
                    if not outcome.succeeded:
                        break  # later calls may depend on this one; stop and repair
        except Exception as exc:  # noqa: BLE001 - never a crashed loop: the step failed
            errors = (f"control plane could not process the plan ({type(exc).__name__})",)
        return StepRecord(preflight_errors=errors, outcomes=tuple(outcomes), **common)

    # ============================================================== context
    def _bundle(
        self,
        session: Session,
        run_id: str,
        step_no: int,
        mode: str,
        req: UserRequest,
        observations: Sequence[Mapping[str, Any]],
        budget: RunBudget,
    ) -> ContextBundle:
        artifacts = []
        for aid, ref in sorted(self.cp.artifacts(session).items()):
            kind, content = self.cp.store.get(session.tenant_id, ref.hash)
            summarizer = self.config.artifact_summarizers.get(kind)
            summary = summarizer(content) if summarizer else {"note": "content available by reference only"}
            artifacts.append(
                {**ref.to_dict(), "summary": summary, "quarantined": ref.trust == Trust.UNTRUSTED.value}
            )
        return ContextBundle(
            run_id=run_id,
            step=step_no,
            mode=mode,
            request={"text": req.text, "trust": Trust.USER.value},
            tenant_id=session.tenant_id,
            session_id=session.session_id,
            branch_id=session.branch_id,
            plan_id_hint=f"{session.session_id}/{session.branch_id}/{run_id}/plan_{step_no}",
            artifacts=tuple(artifacts),
            tools=tuple(self.cp.tool_manifest(session)),
            verifiers=self.cp.verifiers.names(),
            observations=tuple(copy.deepcopy(list(observations))),
            remaining_budget=budget.remaining(),
        )

    def _observations(self, record: StepRecord) -> list[dict[str, Any]]:
        """Feedback for the next step. Tool-originated content is labelled and quarantined."""
        obs: list[dict[str, Any]] = []
        sys_label = {"trust": Trust.SYSTEM.value, "quarantined": False}
        if record.parse_errors:  # parse errors quote the model's raw output: not control-plane text
            obs.append({"source": "control_plane", "trust": Trust.UNTRUSTED.value, "quarantined": True,
                        "content": {"type": "plan_rejected", "errors": list(record.parse_errors)}})
        elif record.preflight_errors:
            obs.append({"source": "control_plane", **sys_label, "content": {"type": "plan_rejected", "errors": list(record.preflight_errors)}})
        for o in record.outcomes:
            r = o.receipt
            executed = r.status != ReceiptStatus.REJECTED.value
            tool_origin_error = executed and r.error_class in _TOOL_ORIGIN_ERRORS
            fields = self._untrusted_output_fields(r)
            obs.append(
                {
                    "source": f"control_plane:{r.receipt_hash}",
                    **sys_label,
                    "content": {
                        "type": "call_status",
                        "tool": r.tool if self._registered(r.tool) else "<unregistered tool>",
                        "idempotency_key": r.idempotency_key,
                        "status": r.status,
                        "error_class": r.error_class,
                        "error_message": None if tool_origin_error else r.error_message,
                        "verified": o.succeeded,
                        "cached": o.cached,
                        "checks": [{"probe": v.probe, "passed": v.passed,
                                    "evidence": dict(v.evidence) if r.trust != Trust.UNTRUSTED.value
                                    else {"withheld": "derived from untrusted content"}} for v in o.verifications],
                        "artifact_refs": [dict(a) for a in r.artifact_refs],
                    },
                }
            )
            untrusted_receipt = r.trust == Trust.UNTRUSTED.value
            if executed and r.output:
                data, text_fields = dict(r.output), {}
                if fields is None and not untrusted_receipt:  # no recorded contract: treat the output as untrusted
                    untrusted_receipt = True
                elif fields and not untrusted_receipt:  # verified structure, untrusted free text
                    text_fields = extract_fields(data, fields)
                    data = strip_fields(data, fields)
                obs.append(
                    {
                        "source": f"tool:{r.tool}:{r.receipt_hash}",
                        "trust": Trust.UNTRUSTED.value if untrusted_receipt else r.trust,
                        "quarantined": untrusted_receipt,
                        "content": {"type": "tool_output", "data": data},
                    }
                )
                if text_fields:
                    obs.append({"source": f"tool:{r.tool}:{r.receipt_hash}:text", "trust": Trust.UNTRUSTED.value,
                                "quarantined": True, "content": {"type": "tool_output_text", "fields": text_fields}})
            if tool_origin_error and r.error_message:
                # a tool's own error text can echo what it read or returned: untrusted unless the tool's
                # output is verified and has no untrusted free-text fields
                echoes = untrusted_receipt or fields is None or bool(fields)
                obs.append({"source": f"tool:{r.tool}:{r.receipt_hash}:error",
                            "trust": Trust.UNTRUSTED.value if echoes else r.trust, "quarantined": echoes,
                            "content": {"type": "tool_error", "error_message": r.error_message}})
        return obs

    def _untrusted_output_fields(self, receipt: Any) -> Optional[tuple[str, ...]]:
        """The tool's untrusted output fields as signed into the receipt (``None``: unknown)."""
        security = getattr(receipt, "security", None)
        if security:
            return tuple(security.get("untrusted_output_fields") or ())
        try:
            return self.cp.registry.resolve(receipt.tool).untrusted_output_fields
        except (UnknownToolError, ValueError):
            return None

    def _registered(self, tool_ref: str) -> bool:
        try:
            self.cp.registry.resolve(tool_ref)
            return True
        except (UnknownToolError, ValueError):
            return False

    def _default_verifiers(self, tool_ref: str) -> frozenset[str]:
        try:
            return frozenset(self.cp.registry.resolve(tool_ref).default_verifiers)
        except (UnknownToolError, ValueError):
            return frozenset()

    # ===================================================== repair / branch
    def _maybe_branch_for_repair(self, session: Session, run_id: str, record: StepRecord, budget: RunBudget) -> Optional[str]:
        """If the failed plan committed some calls, repair from the pre-plan state on a new branch.

        Not when the only failures are "needs user" blocks: the committed calls stand, and the report the
        user is asked to confirm names their result (a branch from the pre-plan state would make it stale).
        If the named branch cannot be created an automatically named one is tried; if that fails too,
        :class:`BranchError` propagates and the run stops rather than repairing on the failed plan's state.
        """
        if not any(o.committed and not o.cached for o in record.outcomes):
            return None
        failures = [o for o in record.outcomes if not o.succeeded]
        if failures and all(o.receipt.error_class in _NEEDS_USER for o in failures) and not record.parse_errors:
            return None
        plan_ev = session.event_log.get(record.plan_event_id, tenant_id=session.tenant_id)
        if plan_ev.parent_id is None:
            return None
        expected = {aid: ref.hash for aid, ref in self.cp.artifacts_at(session, plan_ev.parent_id).items()}
        request = BranchRequest(
            parent_event=plan_ev.parent_id,
            reason=f"repair {budget.repairs_used} after failed plan "
            f"{record.envelope.plan_id if record.envelope else record.plan_event_id}",
            name=child_branch_name(session.branch_id, f".{run_id}-repair{budget.repairs_used}"),
            expected_state=expected,
        )
        try:
            return self.cp.create_branch(session, request)
        except BranchError:  # e.g. the name is taken: the event log names it instead
            return self.cp.create_branch(session, dataclasses.replace(request, name=None))

    def undo(self, session: Session, *, steps: int = 1, name: Optional[str] = None, reason: str = "user undo") -> str:
        """Undo the last ``steps`` committed edits by switching to a new named branch."""
        return self.cp.undo(session, steps=steps, name=name, reason=reason)

    # ========================================================== escalation
    def _decide(
        self, session: Session, req: UserRequest, steps: Sequence[StepRecord], record: StepRecord, budget: RunBudget
    ) -> EscalationDecision:
        """Escalation decision for this step (§9 rule 6: untrusted content alone cannot trigger one).

        Once untrusted content preceded the plan, everything the model produced is ignored: hedging
        text, its escalation flag, its disagreement, rejected or unparseable proposals and verifiers it
        requested itself; only executed tool failures and the tool's own default verifiers count, and
        unsafe/unsupported hard rules are off (the control plane already blocked those calls).
        Provenance blocks are "needs user", never failures. Automatic escalations are then capped.
        """
        tainted = self.cp.is_tainted(session, before_event=record.plan_event_id)
        checks = failed = 0
        for s in steps:
            if not tainted and (s.parse_errors or (s.preflight_errors and not s.outcomes)):
                checks += 1
                failed += 1
            for o in s.outcomes:
                r = o.receipt
                if r.error_class in _NEEDS_USER or (tainted and r.status == ReceiptStatus.REJECTED.value):
                    continue
                if not r.ok:
                    checks += 1
                    failed += 1
                defaults = self._default_verifiers(r.tool) if tainted else frozenset()
                for v in o.verifications:
                    if v.skipped or (tainted and v.probe not in defaults):
                        continue
                    checks += 1
                    failed += int(not v.passed)
        env = record.envelope
        n_ops = n_verifiers = n_calls = 0
        if env is not None and not tainted:
            n_calls = len(env.calls)
            for c in env.calls:
                ops = c.arguments.get("operations")
                n_ops += len(ops) if isinstance(ops, list) else 0
                n_verifiers += len(c.verify)
        text = "" if tainted else " ".join(
            t for t in ((env.assistant_message if env else None), (env.escalation.reason if env else None)) if t)
        classes = set() if tainted else {o.receipt.error_class for o in record.outcomes if o.receipt.error_class}

        def executed_failure(s: StepRecord) -> bool:
            return any(not o.receipt.ok and o.receipt.status != ReceiptStatus.REJECTED.value for o in s.outcomes)

        def real_failure(s: StepRecord) -> bool:  # a provenance block waits for the user; it is not a failure
            return (bool(s.parse_errors) or bool(s.preflight_errors and not s.outcomes)
                    or any(not o.succeeded and o.receipt.error_class not in _NEEDS_USER for o in s.outcomes))

        repairs = sum(1 for s in steps if s.mode == "repair" and (executed_failure(s) if tainted else real_failure(s)))
        features = EscalationFeatures(
            verifier_failure_rate=failed / checks if checks else 0.0,
            constraint_complexity=constraint_complexity(n_ops, n_verifiers, n_calls) if not tainted else 0.0,
            domain_shift=req.domain_shift,
            repair_failures=float(repairs),
            model_disagreement=0.0 if tainted else record.model_disagreement,
            lm_uncertainty=uncertainty_from_text(text) if text else 0.0,
        )
        decision = self.router.decide(
            EscalationContext(
                features,
                unsupported_tool=bool(classes & _UNSUPPORTED),
                unsafe_action=bool(classes & _UNSAFE),
                user_requested_review=req.flagship_review,
                expected_quality_gain=req.expected_quality_gain,
                lm_requested_escalation=bool(env and env.escalation.required) and not tainted,
            )
        )
        # the model's features are judged by what it had seen before planning; the cap also counts content
        # that arrived during this step (the failure being judged may be driven by it)
        tainted = tainted or self.cp.is_tainted(session)
        decision = dataclasses.replace(decision, tainted=tainted)
        if decision.escalate and "user_requested_review" not in decision.hard_rules and self._over_cap(session, tainted):
            decision = dataclasses.replace(decision, escalate=False, capped=True)
        return decision

    def _over_cap(self, session: Session, tainted: bool) -> bool:
        n_all, n_tainted = self._automatic_escalations(session)
        cfg = self.config
        over_all = cfg.max_escalations_per_session is not None and n_all >= cfg.max_escalations_per_session
        over_tainted = (tainted and cfg.max_tainted_escalations_per_session is not None
                        and n_tainted >= cfg.max_tainted_escalations_per_session)
        return over_all or over_tainted

    @staticmethod
    def _automatic_escalations(session: Session) -> tuple[int, int]:
        """Automatic escalations already recorded in this session (all branches; a deleted one counts
        as automatic and tainted, since its decision is gone)."""
        n_all = n_tainted = 0
        for ev in session.event_log.events(include_deleted=True):
            if ev.kind != "escalation":
                continue
            if session.event_log.is_deleted(ev.event_id):
                n_all += 1
                n_tainted += 1
                continue
            d = ev.payload.get("decision") or {}
            if "user_requested_review" in (d.get("hard_rules") or []):
                continue
            n_all += 1
            n_tainted += int(bool(d.get("tainted")))
        return n_all, n_tainted

    def _escalation_request(
        self, session: Session, req: UserRequest, steps: Sequence[StepRecord], decision: EscalationDecision, budget: RunBudget
    ) -> EscalationRequest:
        evidence: list[dict[str, Any]] = []
        failed_capability = "user_requested_review" if "user_requested_review" in decision.hard_rules else "planning"
        for s in steps:
            if s.parse_errors:
                evidence.append({"step": s.step, "trust": Trust.UNTRUSTED.value, "plan_rejected": list(s.parse_errors)[:5]})
            for o in s.outcomes:
                if o.succeeded or o.receipt.error_class in _NEEDS_USER:
                    continue
                registered = self._registered(o.receipt.tool)
                tool = o.receipt.tool if registered else "<unregistered tool>"
                if failed_capability == "planning":
                    failed_capability = tool if registered else "unsupported_tool"
                evidence.append(
                    {
                        "step": s.step,
                        "trust": Trust.SYSTEM.value,
                        "tool": tool,
                        "receipt_hash": o.receipt.receipt_hash,
                        "status": o.receipt.status,
                        "error_class": o.receipt.error_class,
                        "failed_checks": [v.probe for v in o.verifications if not v.passed],
                    }
                )
                if not registered:  # the name the model asked for is model text: labelled, never system data
                    evidence.append({"step": s.step, "trust": Trust.UNTRUSTED.value, "requested_tool": o.receipt.tool})
        refs = [{**ref.to_dict(), "quarantined": ref.trust == Trust.UNTRUSTED.value}
                for _, ref in sorted(self.cp.artifacts(session).items())]
        constraints = [f"edit {r['artifact_id']} from version {r['hash']}" for r in refs]
        constraints += ["use only tools in the registered manifest", "do not repeat a failed call with identical arguments"]
        return EscalationRequest(
            failed_capability=failed_capability,
            evidence=tuple(evidence),
            attempted_repairs=budget.repairs_used,
            remaining_budget=budget.remaining(),
            constraints=tuple(constraints),
            reasons=decision.reasons,
            p_fail=decision.p_fail,
            policy_version=decision.policy_version,
            context_refs=tuple([{"request": req.text, "trust": Trust.USER.value}] + refs),
            tainted=self.cp.is_tainted(session),
        )

    # ============================================================ finalize
    def _finalize(
        self,
        session: Session,
        steps: Sequence[StepRecord],
        model_message: Optional[str],
        decision: Optional[EscalationDecision],
        escalation_req: Optional[EscalationRequest],
    ) -> FinalResponse:
        action_steps = [s for s in steps if not s.is_final]
        last_ok = max((i for i, s in enumerate(action_steps) if s.succeeded), default=-1)
        lineage = {e.event_id for e in session.event_log.replay(session.branch_id)}
        current = {aid: ref.hash for aid, ref in self.cp.artifacts(session).items()}
        # A failed call is resolved only when it was redone: a later step ran the same tool successfully (a
        # repair may fix its arguments). A "needs user" block is resolved only by the *same* call (args hash)
        # succeeding later; otherwise it waits for the user, whatever else succeeded.
        later_tools: list[set[str]] = [set() for _ in action_steps]
        later_calls: list[set[str]] = [set() for _ in action_steps]
        for i in range(len(action_steps) - 2, -1, -1):
            ok = [o.receipt for o in action_steps[i + 1].outcomes if o.succeeded]
            later_tools[i] = later_tools[i + 1] | {_tool_name(r.tool) for r in ok}
            later_calls[i] = later_calls[i + 1] | {r.args_hash for r in ok}

        summary: list[dict[str, Any]] = []
        issues: list[str] = []
        completed: dict[str, CompletedArtifact] = {}
        backing: list[str] = []
        waiting_for_user = False
        for i, s in enumerate(action_steps):
            resolved = s.succeeded or i < last_ok  # for plans that were rejected as a whole (no call to redo)
            if s.parse_errors:
                summary.append({"step": s.step, "plan_rejected": True, "errors": list(s.parse_errors)[:5], "resolved": resolved})
                if not resolved:
                    issues.append(f"step {s.step}: the plan was rejected ({s.parse_errors[0]})")
            elif s.preflight_errors and not s.outcomes:
                summary.append({"step": s.step, "plan_rejected": True, "errors": list(s.preflight_errors)[:5], "resolved": resolved})
                if not resolved:
                    issues.append(f"step {s.step}: the plan was rejected ({s.preflight_errors[0]})")
            for o in s.outcomes:
                r = o.receipt
                needs_user = not o.succeeded and r.error_class in _NEEDS_USER
                if o.succeeded:
                    call_resolved = True
                elif needs_user:
                    call_resolved = r.args_hash in later_calls[i]
                else:
                    call_resolved = _tool_name(r.tool) in later_tools[i]
                waiting_for_user = waiting_for_user or (needs_user and not call_resolved)
                summary.append(
                    {
                        "step": s.step,
                        "plan_id": r.plan_id,
                        "tool": r.tool,
                        "idempotency_key": r.idempotency_key,
                        "receipt_hash": r.receipt_hash,
                        "status": r.status,
                        "error_class": r.error_class,
                        "verified": o.succeeded,
                        "cached": o.cached,
                        "checks": {v.probe: v.passed for v in o.verifications},
                        "resolved": call_resolved,
                    }
                )
                if o.succeeded:
                    in_lineage = [c for c in o.committed if c.event_id in lineage]
                    if in_lineage or not o.committed:
                        backing.append(r.receipt_hash)
                    for c in in_lineage:
                        if current.get(c.artifact_id) == c.hash:  # only versions still current on this branch
                            completed[c.artifact_id] = CompletedArtifact(
                                c.artifact_id, c.kind, c.hash, r.receipt_hash, r.tool, r.idempotency_key
                            )
                elif not call_resolved:
                    issues.append(self._describe_failure(o))
            if s.envelope is not None and not s.parse_errors and not s.preflight_errors:
                skipped = [c for c in s.envelope.calls[len(s.outcomes):] if _tool_name(c.tool) not in later_tools[i]]
                if skipped:
                    issues.append(f"step {s.step}: {len(skipped)} later call(s) were not executed after a failure")

        escalated = decision is not None and decision.escalate
        if escalated:
            issues.append("escalated for flagship review: " + ", ".join(decision.reasons))
        if escalated:
            status = "escalated"
        elif not issues:
            status = "succeeded"
        elif completed:
            status = "partial"
        else:
            status = "failed"

        last_env = steps[-1].envelope if steps else None
        model_asked_escalation = bool(last_env and last_env.escalation.required)
        # a hash the model's text cites must be one this run's receipts or the session's artifacts carry: a receipt
        # claim copied from untrusted content (a forged "call_status ok") never reaches the user
        known = set(current.values()) | {c.hash for c in completed.values()}
        for st in steps:
            for o in st.outcomes:
                known |= {o.receipt.receipt_hash, *o.receipt.input_hashes.values(), *o.receipt.output_hashes.values()}
        unbacked = set(_CITED_HASH.findall(model_message or "")) - known
        use_model = (status == "succeeded" and bool(model_message) and not model_asked_escalation and not unbacked
                     and not waiting_for_user)  # the model may be claiming the blocked call happened
        message = model_message if use_model else self._grounded_message(status, completed, issues)

        final = FinalResponse(
            user_message=message or "",
            status=status,
            completed_artifacts=tuple(completed.values()),
            verification_summary=tuple(summary),
            unresolved_issues=tuple(issues),
            plan_ids=tuple(dict.fromkeys(s.envelope.plan_id for s in steps if s.envelope)),
            receipt_hashes=tuple(dict.fromkeys(backing)),
            escalation=escalation_req,
            model_message_used=use_model,
        )
        # Belt and braces: re-check grounding against the signed receipts themselves.
        receipts = {o.receipt.receipt_hash: o.receipt for s in steps for o in s.outcomes}
        verified = {o.receipt.receipt_hash for s in steps for o in s.outcomes if o.succeeded}
        violations = final.grounding_violations(receipts, verified, self.cp.verify_receipt)
        if violations:
            final = FinalResponse(
                user_message=self._grounded_message("failed", {}, list(issues) + violations),
                status="escalated" if escalated else "failed",
                verification_summary=final.verification_summary,
                unresolved_issues=tuple(issues + violations),
                plan_ids=final.plan_ids,
                escalation=escalation_req,
            )
        return final

    @staticmethod
    def _describe_failure(o: CallOutcome) -> str:
        r = o.receipt
        if r.error_class in _NEEDS_USER:
            detail = f": {r.error_message}" if r.error_message else ""
            return f"{r.tool} [{r.idempotency_key}] is waiting for user confirmation and was not executed ({r.error_class}){detail}"
        if r.status != ReceiptStatus.OK.value:
            detail = f"{r.status} ({r.error_class})"
            if r.status == ReceiptStatus.REJECTED.value and r.error_message:
                detail += f": {r.error_message}"
            return f"{r.tool} [{r.idempotency_key}] {detail}"
        failed = [v.probe for v in o.verifications if not v.passed]
        return f"{r.tool} [{r.idempotency_key}] executed but failed verification: {', '.join(failed)}"

    @staticmethod
    def _grounded_message(status: str, completed: Mapping[str, CompletedArtifact], issues: Sequence[str]) -> str:
        done = ", ".join(f"{a.artifact_id} (version {a.hash[:19]}…, via {a.tool})" for a in completed.values())
        if status == "succeeded":
            return f"Completed and verified: {done}." if done else "Completed; no changes were required."
        head = {
            "partial": "I completed only part of the request.",
            "failed": "I could not complete the request.",
            "escalated": "I have escalated this request for flagship review.",
        }.get(status, "Request finished.")
        parts = [head]
        if done:
            parts.append(f"Verified and applied: {done}.")
        else:
            parts.append("No changes were applied.")
        if issues:
            parts.append("Unresolved: " + "; ".join(issues) + ".")
        return " ".join(parts)

    # ========================================================= trajectories
    def _trajectory(
        self, session: Session, req: UserRequest, result: RunResult, start_branch: str, intake_event: str
    ) -> dict[str, Any]:
        traj = {
            "run_id": result.run_id,
            "tenant_id": session.tenant_id,
            "session_id": session.session_id,
            "request": {"text": req.text, "flagship_review": req.flagship_review, "domain_shift": req.domain_shift},
            "intake_event_id": intake_event,
            "branch_start": start_branch,
            "branch_end": result.branch_id,
            "outcome": result.outcome,
            "steps": [s.to_dict() for s in result.steps],
            "final": result.final.to_dict(),
            "final_event_id": result.final_event_id,
            "escalation": result.escalation.to_dict() if result.escalation else None,
            "budget": dict(result.budget),
            "policy_version": self.router.policy.version,
            "labels": {"review_status": "pending_review", "decontaminated": False},
        }
        return self.cp.redactor.redact(json.loads(canonical_json(traj)))

    def export_trajectories(self, *, outcomes: Optional[Sequence[str]] = None) -> list[dict[str, Any]]:
        """Redacted trajectories (success, failure, recovered, escalated) for later training data."""
        return [copy.deepcopy(t) for t in self._trajectories if outcomes is None or t["outcome"] in outcomes]


def _with(record: StepRecord, **changes: Any) -> StepRecord:
    return dataclasses.replace(record, **changes)


def _tool_name(tool_ref: str) -> str:
    """``"timeline.apply_edit@2"`` -> ``"timeline.apply_edit"`` (a repair may move to another version)."""
    return str(tool_ref).rsplit("@", 1)[0]
