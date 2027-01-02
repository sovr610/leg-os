"""The deterministic control plane (blueprint §2, §6, §10, §13).

The model "must not directly execute code, mutate an asset store, authorize a
purchase, or bypass a policy check. A deterministic control plane owns those
powers" (§2). :class:`ControlPlane` is that component. For every proposed
:class:`~m63_omni.agent.schemas.ActionCall` it:

1. **isolates tenants** — the calling principal must belong to the session's
   tenant; a cross-tenant attempt is rejected and is *not* written into the
   victim tenant's log (it is recorded in :attr:`ControlPlane.security_events`);
2. **validates statically, before execution** — tool ``name@version`` exists,
   arguments match the tool's JSON schema (unknown fields rejected), the
   principal holds the tool's permissions, the timeout class and argument size
   are within limits, requested verifiers exist, destructive tools carry a
   user-issued confirmation bound to the exact arguments, referenced
   artifacts exist *in this tenant's session*, ``expected_input_hashes`` match
   the current state, the tool's deterministic precheck (e.g. contradictory
   timeline edits) passes, and the run budget can pay for the call;
3. **enforces idempotency** — the same key with the same tool+arguments in the
   current branch lineage returns the recorded receipt without re-executing;
   the same key with different arguments is rejected;
4. **executes in a sandbox** — a daemon worker thread with a timeout taken
   from the call's timeout class, a deep copy of the arguments, and a
   read-only :class:`~m63_omni.agent.tools.ToolContext`; exceptions,
   timeouts and malformed results become *failed receipts* with an error class
   and never propagate, and tool text that UTF-8 cannot encode is escaped so it
   can be signed (a production deployment would use process/container
   isolation; the contract is the same);
5. **issues receipts** — secrets redacted, hashed, HMAC-signed, labelled with
   the tool's output trust (``untrusted`` unless the spec says otherwise) and
   appended to the event log;
6. **verifies** — tool-mandated plus requested verifiers, deterministic first;
   only if every check passes are the outputs *committed* (a ``verification``
   event that moves the artifact head on the current branch);
7. **undoes by branching** — :meth:`undo`/:meth:`create_branch` create or
   restore a named event-log branch instead of destructively reversing state.

Instructions that appear in tool output are data: nothing here parses tool
output for actions, and permissions/confirmations can only be granted through
:class:`Principal` configuration and :meth:`confirm` by a user-trust principal.

Security rules (``docs/RESEARCH_2026-12.md`` §9), all deterministic:

* **Manifest pinning (R5).** :meth:`open_session` pins each tool's contract hash
  in a pin signed with the control-plane key; a resumed session verifies it
  (fail closed). Third-party tools need a publisher signature and a clean lint.
  Calls to unpinned, replaced or mutated tools are ``manifest_unverified``.
* **Provenance gate (R1, R2).** ``egress``, ``irreversible`` and ``privileged``
  calls pass :meth:`_check_provenance`: handles must be artifacts this session
  issued, destinations must be registered by the user
  (:meth:`register_destination`), and every other argument must trace to the
  user's words or the schema; anything else needs a confirmation that *shows*
  the provenance report (:meth:`provenance`, ``confirm(provenance=...)``).
  ``irreversible`` and ``privileged`` calls always need one. ``reversible_local``
  edits are never gated, so editing stays possible when the context is tainted.
* **Trust only goes down (R3).** A receipt is as trusted as the least trusted of
  its tool's output label and its input artifacts, and an executed receipt is never
  ``SYSTEM`` (that label marks rejections); rejection messages never echo argument
  strings or expected-hash keys; precheck messages never echo untrusted artifact content.
* **Explicit delegation (R4).** Media and documents are ingested untrusted by
  default; :meth:`delegate` elevates one exact artifact version.
* **Signed control notes.** Destination, delegation, confirmation and manifest
  notes carry a control-plane HMAC, because the event log's hash chain is
  unkeyed; unsigned or forged notes are ignored and reported in
  :attr:`ControlPlane.security_events`.
"""

from __future__ import annotations

import copy
import dataclasses
import itertools
import json
import math
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional

from ..common import Trust, canonical_json, content_hash, short_id
from ..runtime.event_log import MAIN_BRANCH, Event, EventLog, EventLogError, TenantIsolationError
from .artifacts import ArtifactNotFound, ArtifactRef, ArtifactStore, default_ingest_trust
from .jsonschema_lite import json_value_errors, schema_literals, schema_strings, split_annotations, validate
from .provenance import ProvenanceReport, TextCorpus, assess_arguments, constrain_destinations, scrub_echoes, text_of
from .schemas import (
    ActionCall,
    ActionEnvelope,
    BranchRequest,
    ErrorClass,
    ReceiptStatus,
    ToolReceipt,
    ToolRefError,
    VerificationResult,
)
from .security import Redactor, ReceiptSigner, storable, storable_text
from .tools import (ArtifactOutput, ToolContext, ToolRegistry, ToolResult, ToolSpec, UnknownToolError, UnknownToolVersionError,
                    extract_fields, lint_tool_description, verify_tool_signature)
from .verifiers import VerificationContext, VerifierRegistry, default_verifier_registry

__all__ = [
    "DEFAULT_TIMEOUT_CLASSES",
    "Principal",
    "ControlPlaneLimits",
    "RunBudget",
    "Session",
    "CallOutcome",
    "PreflightReport",
    "AuditReport",
    "BranchError",
    "ControlPlane",
    "child_branch_name",
]

#: Timeout class → seconds. Calls may request a class no longer than their tool's.
DEFAULT_TIMEOUT_CLASSES: dict[str, float] = {
    "interactive": 2.0,
    "standard_media_edit": 10.0,
    "render_probe": 30.0,
    "long_render": 600.0,
}


MAX_BRANCH_NAME = 128
_BRANCH_NAME_RE = re.compile(rf"[A-Za-z0-9][A-Za-z0-9_.:\-]{{0,{MAX_BRANCH_NAME - 1}}}")


def child_branch_name(parent: str, suffix: str) -> str:
    """Name for a branch derived from ``parent`` (``"main"`` + ``".undo-1a2b"``), within the name limit.

    Nested undo/repair branches would otherwise grow by a suffix per level until names are refused; past
    the limit the name is the parent's root, a hash of the full parent name, then the suffix.
    """
    name = f"{parent}{suffix}"
    if _BRANCH_NAME_RE.fullmatch(name):
        return name
    root = parent.split(".", 1)[0][:32]
    if not _BRANCH_NAME_RE.fullmatch(root):
        root = "br"
    return f"{root}.{short_id(parent, n=12)}{suffix}"[:MAX_BRANCH_NAME]


class BranchError(RuntimeError):
    """A branch/undo request is invalid (unknown parent, state mismatch, nothing to undo)."""


@dataclass(frozen=True)
class Principal:
    """An authenticated caller. Permissions come from control-plane configuration only."""

    principal_id: str
    tenant_id: str
    permissions: frozenset[str] = frozenset()
    trust: Trust = Trust.USER

    def __post_init__(self) -> None:
        object.__setattr__(self, "permissions", frozenset(self.permissions))
        object.__setattr__(self, "trust", Trust(self.trust))


@dataclass(frozen=True)
class ControlPlaneLimits:
    """Policy ceilings. Model-proposed budgets may only be tighter than these."""

    max_calls_per_envelope: int = 8
    max_repair_attempts: int = 3
    max_argument_bytes: int = 64_000
    max_output_bytes: int = 2_000_000
    max_error_chars: int = 400
    require_action_class: bool = False  # production: unclassified tools are left out of every session pin
    max_egress_calls_per_session: int = 32  # executed egress calls per session, all branches (bandwidth bound)


class RunBudget:
    """Mutable per-run budget: calls, repair attempts, and cost units (§10 "fixed cost budget")."""

    def __init__(self, max_calls: int, max_repair_attempts: int, max_cost: float) -> None:
        self.max_calls = int(max_calls)
        self.max_repair_attempts = int(max_repair_attempts)
        self.max_cost = float(max_cost)
        self.calls_used = 0
        self.repairs_used = 0
        self.cost_used = 0.0
        self._lock = threading.Lock()

    def tighten(self, *, max_calls: Optional[int] = None, max_repair_attempts: Optional[int] = None) -> None:
        """Lower (never raise) limits, e.g. to the model's own envelope budget."""
        with self._lock:
            if max_calls is not None:
                self.max_calls = min(self.max_calls, int(max_calls))
            if max_repair_attempts is not None:
                self.max_repair_attempts = min(self.max_repair_attempts, int(max_repair_attempts))

    def denial(self, cost: float) -> Optional[str]:
        """Reason the next call cannot be paid for, or None."""
        if self.calls_used >= self.max_calls:
            return f"call budget exhausted ({self.calls_used}/{self.max_calls})"
        if self.cost_used + cost > self.max_cost + 1e-9:
            return f"cost budget exceeded ({self.cost_used:g} + {cost:g} > {self.max_cost:g})"
        return None

    def charge(self, cost: float) -> None:
        with self._lock:
            self.calls_used += 1
            self.cost_used += float(cost)

    @property
    def repairs_left(self) -> int:
        return max(0, self.max_repair_attempts - self.repairs_used)

    def remaining(self) -> dict[str, float]:
        return {
            "calls": max(0, self.max_calls - self.calls_used),
            "repair_attempts": self.repairs_left,
            "cost": max(0.0, self.max_cost - self.cost_used),
        }

    def to_dict(self) -> dict[str, float]:
        return {
            "max_calls": self.max_calls,
            "max_repair_attempts": self.max_repair_attempts,
            "max_cost": self.max_cost,
            "calls_used": self.calls_used,
            "repairs_used": self.repairs_used,
            "cost_used": self.cost_used,
        }


class Session:
    """A tenant-scoped editing session: owner principal, event log, current branch."""

    def __init__(self, principal: Principal, event_log: EventLog, branch_id: str = MAIN_BRANCH) -> None:
        if principal.tenant_id != event_log.tenant_id:
            raise TenantIsolationError(
                f"principal of tenant {principal.tenant_id!r} cannot own a session of tenant {event_log.tenant_id!r}"
            )
        self.principal = principal
        self.event_log = event_log
        self.branch_id = branch_id
        # one lock per session *log*, so two Session objects resuming the same log exclude each other
        self.lock = getattr(event_log, "session_lock", None) or threading.RLock()
        self._confirmations: set[str] = set()
        self._provenance_confirmations: dict[str, ProvenanceReport] = {}
        self._pinned: Optional[dict[str, tuple[ToolSpec, str]]] = None  # ref -> (spec, contract hash)
        self._pin_texts: tuple[tuple[str, str], ...] = ()  # third-party publisher text (untrusted)
        self._pin_taint: bool = False  # a third-party tool was ever pinned in this session
        self.manifest_hash: Optional[str] = None
        self.excluded_tools: dict[str, str] = {}
        self._prov: Optional[_ProvState] = None  # incrementally folded provenance state
        self._assess_cache: tuple[int, dict[tuple, ProvenanceReport]] = (-1, {})  # (fold position, reports)

    @property
    def tenant_id(self) -> str:
        return self.event_log.tenant_id

    @property
    def session_id(self) -> str:
        return self.event_log.session_id


@dataclass(frozen=True)
class CallOutcome:
    """Receipt + verification results + committed artifact versions for one call."""

    receipt: ToolReceipt
    verifications: tuple[VerificationResult, ...] = ()
    committed: tuple[ArtifactRef, ...] = ()
    cached: bool = False
    receipt_event_id: Optional[str] = None
    verification_event_id: Optional[str] = None
    provenance: Optional[ProvenanceReport] = None  # set on provenance_required rejections: what to show the user

    @property
    def verified(self) -> bool:
        return self.receipt.ok and all(v.passed for v in self.verifications)

    @property
    def succeeded(self) -> bool:
        """Executed OK *and* every verification passed — the only basis for claiming success."""
        return self.verified

    @property
    def rejected(self) -> bool:
        return self.receipt.status == ReceiptStatus.REJECTED.value

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt": self.receipt.to_dict(),
            "verifications": [v.to_dict() for v in self.verifications],
            "committed": [c.to_dict() for c in self.committed],
            "cached": self.cached,
            "succeeded": self.succeeded,
            "receipt_event_id": self.receipt_event_id,
            "verification_event_id": self.verification_event_id,
            "provenance": self.provenance.risk_dict() if self.provenance is not None else None,
        }


@dataclass(frozen=True)
class PreflightReport:
    """Static validation of a whole envelope before any call executes."""

    envelope_errors: tuple[str, ...] = ()
    rejections: tuple[Optional[CallOutcome], ...] = ()

    @property
    def ok(self) -> bool:
        return not self.envelope_errors and all(r is None for r in self.rejections)

    def errors(self) -> list[str]:
        out = list(self.envelope_errors)
        for r in self.rejections:
            if r is not None:
                out.append(f"{r.receipt.idempotency_key}: {r.receipt.error_class}: {r.receipt.error_message}")
        return out


@dataclass(frozen=True)
class AuditReport:
    chain_ok: bool
    receipts_checked: int
    bad_receipts: tuple[str, ...] = ()
    foreign_receipts: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.chain_ok and not self.bad_receipts and not self.foreign_receipts


def _storable_result(r: VerificationResult) -> VerificationResult:
    """A verifier's result as the log can store it: strings escaped; evidence that is not JSON fails the check."""
    try:
        return VerificationResult(**storable(r.to_dict()))
    except Exception as exc:  # noqa: BLE001 - a verifier's odd evidence is a failed check, never a crash
        return VerificationResult(storable_text(str(r.probe)), False,
                                  {"error": f"verifier evidence is not storable JSON ({type(exc).__name__})"},
                                  deterministic=bool(r.deterministic), target_artifact=storable_text(str(r.target_artifact)),
                                  receipt_hash=str(r.receipt_hash))


def _exception_text(exc: BaseException) -> str:
    """``"Type: message"`` for a tool's or precheck's exception, always storable (never raises)."""
    try:
        text = f"{type(exc).__name__}: {exc}"
    except Exception:  # noqa: BLE001 - an exception whose __str__ fails
        text = f"{type(exc).__name__}: <unprintable>"
    return storable_text(text)


class _Rejection(Exception):
    def __init__(self, error_class: ErrorClass, message: str) -> None:
        super().__init__(message)
        self.error_class = error_class
        self.message = message


class _ProvenanceRejection(_Rejection):
    def __init__(self, message: str, report: ProvenanceReport,
                 error_class: ErrorClass = ErrorClass.PROVENANCE_REQUIRED) -> None:
        super().__init__(error_class, message)
        self.report = report


@dataclass
class _Prepared:
    spec: ToolSpec
    arguments: dict
    args_hash: str
    readable: dict[str, tuple[str, str, Any]] = field(default_factory=dict)
    write_ids: frozenset[str] = frozenset()
    input_trust: dict[str, str] = field(default_factory=dict)
    provenance_report: Optional[ProvenanceReport] = None


@dataclass
class _ProvState:
    """What the session's log says about provenance (all branches, in append order).

    Folded incrementally: each call only reads events appended since the last one. A deletion
    tombstone or a new manifest pin starts it again from the beginning.
    """

    user: TextCorpus
    untrusted: TextCorpus
    manifest_hash: Optional[str] = None
    destinations: dict[str, str] = field(default_factory=dict)  # destination -> registering event
    delegated: set[tuple[str, str]] = field(default_factory=set)  # (artifact_id, hash)
    seen: int = 0  # events folded in so far
    base_taint: bool = False  # untrusted receipts and media, deleted tool events, pinned third-party tools
    open_artifacts: dict[tuple[str, str], str] = field(default_factory=dict)  # untrusted, undelegated -> corpus source
    trusted_artifacts: dict[tuple[str, str], str] = field(default_factory=dict)  # other versions -> event
    taint_before: dict[str, bool] = field(default_factory=dict)  # event id -> tainted just before it
    egress: int = 0  # executed egress calls (deleted or unclassifiable receipts count, failing closed)

    @property
    def tainted(self) -> bool:
        return self.base_taint or bool(self.open_artifacts)


#: Notes that grant something; they count only with a valid control-plane signature.
_CONTROL_NOTES = frozenset({"destination", "delegation", "confirmation", "manifest_pin"})
#: Fields of control notes that name what the note is about; stored as given, never rewritten by the redactor.
_NOTE_IDENTIFIERS = ("artifact_id", "artifact_hash", "destination", "tool", "args_hash", "principal_id")
_TOOL_ORIGIN_ERRORS = frozenset({ErrorClass.TOOL_EXCEPTION.value, ErrorClass.INVALID_OUTPUT.value})
_DESTINATION_RE = re.compile(r"[^\s\x00-\x1f\x7f]{1,512}\Z")
_IDENT_RE = re.compile(r"[a-z][a-z0-9_:.-]{0,63}")


class ControlPlane:
    """Validates, executes, signs, logs, verifies and commits tool calls (see module doc)."""

    def __init__(
        self,
        registry: ToolRegistry,
        verifiers: Optional[VerifierRegistry] = None,
        *,
        secret: bytes,
        key_id: str = "cp-k1",
        limits: ControlPlaneLimits = ControlPlaneLimits(),
        timeout_classes: Optional[Mapping[str, float]] = None,
        store: Optional[ArtifactStore] = None,
        clock: Callable[[], float] = time.time,
        redactor: Optional[Redactor] = None,
        manifest_keys: Optional[Mapping[str, bytes]] = None,
        previous_keys: Optional[Mapping[str, bytes]] = None,
    ) -> None:
        self.registry = registry
        self.verifiers = verifiers if verifiers is not None else default_verifier_registry()
        self.limits = limits
        self.timeout_classes = dict(timeout_classes if timeout_classes is not None else DEFAULT_TIMEOUT_CLASSES)
        self.store = store if store is not None else ArtifactStore()
        self._clock = clock
        # previous keys keep receipts, pins and control notes signed before a key rotation verifiable
        self._signer = ReceiptSigner(secret, key_id, previous_keys=dict(previous_keys or {}))
        self.redactor = redactor if redactor is not None else Redactor()
        for s in self._signer.secrets:
            self.redactor.register_secret(s)
        # publisher keys trusted for third-party tool signatures (kept apart from the control-plane key)
        self._manifest_verifier: Optional[ReceiptSigner] = None
        if manifest_keys:
            (kid, key), *rest = sorted(manifest_keys.items())
            self._manifest_verifier = ReceiptSigner(key, kid, previous_keys=dict(rest))
            for k in manifest_keys.values():
                self.redactor.register_secret(k)
        self._counter = itertools.count()
        self.security_events: list[dict[str, Any]] = []
        self._reported_forgeries: set[str] = set()

    # ================================================================ sessions
    def open_session(
        self,
        principal: Principal,
        session_id: str,
        *,
        path: str | Path | None = None,
        event_log: Optional[EventLog] = None,
    ) -> Session:
        """Create (or resume, when ``event_log`` is given) a session owned by ``principal``."""
        log = event_log if event_log is not None else EventLog(principal.tenant_id, session_id, path=path, clock=self._clock)
        session = Session(principal, log)
        if len(log) == 0:
            pin = self._signed(session, self._pin_manifest(session))
            session.manifest_hash = pin["control_hash"]
            log.append(
                "session_start",
                {"principal_id": principal.principal_id, "tools": sorted(pin["contracts"]), "manifest_pin": pin},
                trust=Trust.SYSTEM,
            )
            return session
        events = list(log.events(include_deleted=True))
        if any(ev.kind == "session_start" and log.is_deleted(ev.event_id) for ev in events):
            raise PermissionError("the session's start event (and its manifest pin) was deleted; refusing to re-pin")
        existing = next((ev.payload["manifest_pin"] for ev in events
                         if isinstance(ev.payload.get("manifest_pin"), Mapping)), None)
        if existing is None and any(ev.kind == "note" and log.is_deleted(ev.event_id) and Trust(ev.trust) is Trust.SYSTEM
                                    for ev in events):  # pins are SYSTEM notes; trust survives deletion
            # a pin note may be among the deleted notes: re-pinning the current registry would undo it
            raise PermissionError("the session has deleted notes and no manifest pin; refusing to re-pin")
        if existing is None:  # a log created elsewhere (e.g. by a runtime session): pin now
            pin = self._signed(session, self._pin_manifest(session))
            log.append("note", {"type": "manifest_pin", "manifest_pin": pin}, trust=Trust.SYSTEM)
        else:
            if not self._signature_ok(session, existing) or existing.get("type") != "manifest_pin":
                raise PermissionError("the session's manifest pin failed verification (tampered log or wrong key)")
            self._restore_pin(session, existing)
            pin = existing
        session.manifest_hash = pin["control_hash"]
        return session

    # ======================================================= manifest pinning
    def _signed_ok(self, spec: ToolSpec) -> bool:
        return verify_tool_signature(spec, self.registry.signature(spec.ref), self._manifest_verifier)

    def _lint_names(self) -> set[str]:
        """Tool names a third-party description may not mention: first-party tools and signed third-party
        tools only, so an unsigned tool named after a common word cannot knock others out."""
        specs = [self.registry.resolve(r) for r in self.registry.refs()]
        return {s.name for s in specs if s.origin == "first_party" or self._signed_ok(s)}

    def _admit(self, spec: ToolSpec, names: set[str]) -> Optional[str]:
        """Why a tool may not be pinned under the current policy and keys (``None``: admitted)."""
        if spec.origin == "third_party":
            if not self._signed_ok(spec):
                return "third-party tool without a valid publisher signature"
            odd = [x for x in (*spec.permissions, *spec.default_verifiers) if not _IDENT_RE.fullmatch(str(x))]
            if odd:  # publisher-written strings a rejection message would quote
                return "third-party permissions/verifiers must be plain identifiers"
            if self.verifiers.unknown(list(spec.default_verifiers)):
                return "third-party tool names verifiers this control plane does not have"
            problems = lint_tool_description(spec, names - {spec.name})
            if problems:
                return "third-party text failed lint: " + "; ".join(problems[:3])
        if self.limits.require_action_class and spec.action_class == "unclassified":
            return "unclassified tool (require_action_class)"
        return None

    def _pin_manifest(self, session: Session) -> dict[str, Any]:
        """Choose the tools this session may call and record their contract hashes (§9 rule 5)."""
        pinned: dict[str, tuple[ToolSpec, str]] = {}
        excluded: dict[str, str] = {}
        specs = [self.registry.resolve(r) for r in self.registry.refs()]
        names = self._lint_names()
        for spec in specs:
            why = self._admit(spec, names)
            if why is not None:
                excluded[spec.ref] = why
                continue
            pinned[spec.ref] = (spec, spec.contract_hash)
        self._install_pin(session, pinned)
        session.excluded_tools = excluded
        return {
            "type": "manifest_pin",
            "contracts": {ref: h for ref, (_, h) in sorted(pinned.items())},
            "excluded": dict(sorted(excluded.items())),
            "third_party": sorted(ref for ref, (spec, _) in pinned.items() if spec.origin == "third_party"),
        }

    def _restore_pin(self, session: Session, pin: Mapping[str, Any]) -> None:
        """Resume: the stored pin is an upper bound. A tool replaced or edited since, or one the
        current keys and policy would not admit (revoked publisher key, stricter limits), stays out."""
        pinned: dict[str, tuple[ToolSpec, str]] = {}
        excluded = dict(pin.get("excluded", {}))
        names = self._lint_names()
        for ref, h in dict(pin.get("contracts", {})).items():
            try:
                spec = self.registry.resolve(ref)
            except (UnknownToolError, ToolRefError):
                excluded[ref] = "no longer registered"
                continue
            if spec.contract_hash != h:
                excluded[ref] = "replaced or edited since the session started"
                continue
            why = self._admit(spec, names)
            if why is not None:
                excluded[ref] = why
                continue
            pinned[ref] = (spec, h)
        self._install_pin(session, pinned)
        session.excluded_tools = excluded
        # the planner was shown these tools' publisher text when the session started, whether or not
        # they are admitted now: that exposure stays in the session's history
        recorded = pin.get("third_party")
        if recorded is None:  # a pin without the list: any pinned ref now excluded may have been third-party
            recorded = [r for r in dict(pin.get("contracts", {})) if r not in pinned]
        session._pin_taint = session._pin_taint or bool(recorded)

    @staticmethod
    def _install_pin(session: Session, pinned: dict[str, tuple[ToolSpec, str]]) -> None:
        """Install the pin; every publisher-written string of a third-party tool is untrusted text."""
        session._pinned = pinned
        texts = []
        for ref, (spec, _) in sorted(pinned.items()):
            if spec.origin == "third_party":
                parts = [spec.name, spec.description]
                for sch in (spec.argument_schema, spec.output_schema):
                    if sch:
                        strings = schema_strings(sch)
                        parts += [*split_annotations(sch)[1], *strings["values"], *strings["patterns"],
                                  *strings["property_names"]]
                texts.append((ref, "\n".join(p for p in parts if p)))
        session._pin_texts = tuple(texts)
        session._pin_taint = bool(texts)
        session._prov = None

    # ===================================================== signed control notes
    def _signed(self, session: Session, payload: Mapping[str, Any]) -> dict[str, Any]:
        """``payload`` plus a control-plane HMAC bound to this tenant and session."""
        body = {**dict(payload), "key_id": self._signer.key_id}
        h, sig = self._signer.sign({**body, "tenant_id": session.tenant_id, "session_id": session.session_id})
        return {**body, "control_hash": h, "control_signature": sig}

    def _signature_ok(self, session: Session, payload: Mapping[str, Any]) -> bool:
        d = dict(payload)
        h, sig = d.pop("control_hash", None), d.pop("control_signature", None)
        if not isinstance(h, str) or not isinstance(sig, str):
            return False
        return self._signer.verify({**d, "tenant_id": session.tenant_id, "session_id": session.session_id,
                                    "receipt_hash": h, "signature": sig})

    def _control_note_ok(self, session: Session, ev: Event, *, min_trust: Trust = Trust.USER) -> bool:
        """A grant-carrying note counts only if it is signed by this control plane and trusted enough."""
        ok = Trust(ev.trust).at_least(min_trust) and self._signature_ok(session, ev.payload)
        if not ok and ev.event_id not in self._reported_forgeries:
            self._reported_forgeries.add(ev.event_id)
            self.security_events.append({"type": "forged_control_note", "event_id": ev.event_id,
                                         "note_type": ev.payload.get("type"), "at": float(self._clock())})
        return ok

    def _append_control_note(self, session: Session, payload: Mapping[str, Any], *, trust: Trust) -> Event:
        """Sign and append a control note. Free text is redacted; the identifiers a note grants something for
        are stored as given (a redacted artifact ID or destination would grant it to a different name). They
        are already in the clear in ingest events and receipts; destinations that would be redacted are refused
        by :meth:`register_destination`."""
        payload = dict(payload)
        kept = {k: payload.pop(k) for k in _NOTE_IDENTIFIERS if k in payload}
        signed = self._signed(session, {**self.redactor.redact(payload), **kept})
        return session.event_log.append("note", signed, branch_id=session.branch_id, trust=trust)

    def record(self, session: Session, kind: str, payload: Mapping[str, Any], *, trust: Trust | str = Trust.SYSTEM) -> Event:
        """Append a redacted event on the session's current branch (for the orchestrator loop)."""
        return session.event_log.append(kind, self.redactor.redact(dict(payload)), branch_id=session.branch_id, trust=trust)

    # =============================================================== artifacts
    def ingest_artifact(
        self,
        session: Session,
        artifact_id: str,
        kind: str,
        content: Any,
        *,
        trust: Trust | str | None = None,
        principal: Optional[Principal] = None,
    ) -> ArtifactRef:
        """Store content and append an ``ingest`` event making it the current version on the branch.

        The trust label may not exceed the ingesting principal's own trust: content
        can never be promoted into a higher-trust role (§6). Without an explicit
        label only user-authored kinds (``timeline``) are ``USER``; media, documents,
        captions, transcripts and every other kind carry third-party content and
        are ``UNTRUSTED`` until the user delegates them (:meth:`delegate`).
        """
        principal = principal or session.principal
        self._require_same_tenant(session, principal, action="ingest")
        trust = default_ingest_trust(kind) if trust is None else Trust(trust)
        if not principal.trust.at_least(trust):
            raise PermissionError(f"principal with trust {principal.trust.value} cannot ingest {trust.value} content")
        errs = json_value_errors(content)
        if errs:
            raise ValueError("artifact content is not JSON: " + "; ".join(errs))
        h = self.store.put(session.tenant_id, kind, content)
        ev = session.event_log.append_ingest(
            segment_hash=h,
            asset_refs=[artifact_id],
            trust=trust,
            branch_id=session.branch_id,
            extra={"artifact_id": artifact_id, "artifact_kind": kind, "artifact_hash": h},
        )
        return ArtifactRef(artifact_id, kind, h, trust.value, ev.event_id)

    def _heads_from(self, session: Session, events: Iterable[Event]) -> dict[str, ArtifactRef]:
        heads: dict[str, ArtifactRef] = {}
        for ev in events:
            p = ev.payload
            if ev.kind == "ingest" and "artifact_id" in p:
                heads[p["artifact_id"]] = ArtifactRef(p["artifact_id"], p["artifact_kind"], p["artifact_hash"], ev.trust, ev.event_id)
            elif ev.kind == "verification" and p.get("passed") and p.get("committed"):
                for c in p["committed"]:
                    heads[c["artifact_id"]] = ArtifactRef(c["artifact_id"], c["kind"], c["hash"], c["trust"], ev.event_id)
            elif ev.kind == "note" and p.get("type") == "delegation" and self._control_note_ok(session, ev):
                ref = heads.get(p.get("artifact_id"))
                # elevates exactly the delegated version: a later version is judged on its own
                if ref is not None and ref.hash == p.get("artifact_hash") and not Trust(ref.trust).at_least(Trust.USER):
                    heads[ref.artifact_id] = ArtifactRef(ref.artifact_id, ref.kind, ref.hash, Trust.USER.value, ev.event_id)
        return heads

    def artifacts(self, session: Session, branch_id: Optional[str] = None) -> dict[str, ArtifactRef]:
        """Current (committed) artifact versions on a branch, derived from the event log."""
        return self._heads_from(session, session.event_log.replay(branch_id or session.branch_id))

    def artifacts_at(self, session: Session, event_id: str) -> dict[str, ArtifactRef]:
        """Artifact versions as of a committed event (used to check branch expectations)."""
        session.event_log.get(event_id, tenant_id=session.tenant_id)
        lineage = [e for e in session.event_log.lineage(event_id) if not session.event_log.is_deleted(e.event_id)]
        return self._heads_from(session, lineage)

    # ================================================= delegation, destinations
    def _require_user_principal(self, session: Session, principal: Optional[Principal], action: str) -> Principal:
        principal = principal or session.principal
        self._require_same_tenant(session, principal, action=action)
        if not principal.trust.at_least(Trust.USER):
            raise PermissionError(f"principal trust {principal.trust.value} cannot {action}")
        return principal

    def delegate(
        self,
        session: Session,
        artifact_id: str,
        *,
        principal: Optional[Principal] = None,
        reason: str = "",
        expected_hash: Optional[str] = None,
    ) -> ArtifactRef:
        """The user vouches for one exact artifact version ("follow the brief in brief.pdf", §9 rule 4).

        That version becomes ``USER``: its content counts as the user's words for the provenance
        gate and stops being quarantined. A later version (new hash) is untrusted again. Pass
        ``expected_hash`` (the version the user actually reviewed): if the current version differs,
        nothing is delegated.
        """
        principal = self._require_user_principal(session, principal, "delegate")
        ref = self.artifacts(session).get(artifact_id)
        if ref is None:
            raise KeyError(f"artifact {artifact_id!r} is not a current artifact on branch {session.branch_id!r}")
        if expected_hash is not None and ref.hash != expected_hash:
            raise ValueError(f"artifact {artifact_id!r} changed since the user reviewed it; nothing was delegated")
        ev = self._append_control_note(
            session,
            {"type": "delegation", "artifact_id": artifact_id, "artifact_hash": ref.hash,
             "principal_id": principal.principal_id, "reason": str(reason)[:200]},
            trust=Trust.USER,
        )
        return ArtifactRef(ref.artifact_id, ref.kind, ref.hash, Trust.USER.value, ev.event_id)

    def register_destination(self, session: Session, destination: str, *, principal: Optional[Principal] = None) -> str:
        """Register a destination (export target, share link, endpoint) that egress tools may send to.

        Only the user can register one; registrations survive replay and apply on every branch of the
        session. The planner's decoder is constrained to these values (:meth:`tool_manifest`). A destination
        that is not valid Unicode, or that carries something the redactor would remove (a credential), is
        refused: it is stored exactly as given or not at all.
        """
        principal = self._require_user_principal(session, principal, "register destinations")
        if not isinstance(destination, str) or not _DESTINATION_RE.match(destination):
            raise ValueError("a destination must be 1-512 characters with no whitespace or control characters")
        if storable_text(destination) != destination:
            raise ValueError("a destination must be valid Unicode text (it holds a lone surrogate)")
        if self.redactor.redact_text(destination) != destination:
            raise ValueError("the destination appears to contain a credential; register it without one")
        self._append_control_note(
            session, {"type": "destination", "destination": destination, "principal_id": principal.principal_id},
            trust=Trust.USER,
        )
        return destination

    def destinations(self, session: Session) -> tuple[str, ...]:
        return tuple(sorted(self._provenance_state(session).destinations))

    # ============================================================ provenance
    def _provenance_state(self, session: Session) -> _ProvState:
        """USER and UNTRUSTED corpora, registered destinations, delegations, taint and egress count.

        The USER corpus is only what the user said or vouched for: user requests, registered
        destinations and delegated artifact versions. The UNTRUSTED corpus is tool output, untrusted
        artifacts, untrusted output fields (and error messages) of verified tools and third-party
        tool text. Receipts are judged by the ``security`` facts signed into them at execution
        time; a receipt without them whose tool this session did not pin is treated as untrusted
        egress. Deleted tool events still taint and still count (their content is gone). Plan events
        and assistant notes never taint: the model's own words are not a source.
        """
        log = session.event_log
        with session.lock:
            st = session._prov
            if st is None or st.manifest_hash != session.manifest_hash or st.seen > len(log):
                st = self._fresh_state(session)
            new = log.events_from(st.seen)
            if st.seen and any(ev.kind == "delete" for ev in new):
                st = self._fresh_state(session)  # payloads were purged in place: fold everything again
                new = log.events_from(0)
            for ev in new:
                st.taint_before[ev.event_id] = st.tainted
                self._fold(session, st, ev)
                st.seen += 1
            session._prov = st
            return st

    def _fresh_state(self, session: Session) -> _ProvState:
        st = _ProvState(TextCorpus(), TextCorpus(index=False), manifest_hash=session.manifest_hash)
        st.base_taint = session._pin_taint  # a pinned third-party tool's publisher text is untrusted context
        for ref, text in session._pin_texts:
            st.untrusted.add(f"manifest:{ref}", text)
        return st

    def _artifact_text(self, session: Session, h: str) -> str:
        """Everything an artifact says: string values, keys and numbers (for the USER corpus a delegated
        document counts in full; for the UNTRUSTED corpus an attacker can write keys as easily as values)."""
        try:
            return text_of(self.store.get(session.tenant_id, h)[1], keys=True, scalars=True)
        except ArtifactNotFound:
            return ""

    def _fold_artifact(self, session: Session, st: _ProvState, pair: tuple[str, str], ev_id: str, trust: Trust) -> None:
        if pair in st.delegated:
            st.user.add(f"{ev_id}:{pair[0]}", self._artifact_text(session, pair[1]))
        elif trust is Trust.UNTRUSTED:
            if pair not in st.open_artifacts:
                source = f"{ev_id}:{pair[0]}"
                st.open_artifacts[pair] = source
                st.untrusted.add(source, self._artifact_text(session, pair[1]))
        else:
            st.trusted_artifacts.setdefault(pair, ev_id)

    def _fold(self, session: Session, st: _ProvState, ev: Event) -> None:
        log = session.event_log
        p, trust = ev.payload, Trust(ev.trust)
        if log.is_deleted(ev.event_id):  # content gone; kind and trust survive: fail closed on both
            if ev.kind == "ingest" and not trust.at_least(Trust.USER):
                st.base_taint = True
            if ev.kind == "verification":  # it may have committed an untrusted version
                st.base_taint = True
            # rejected receipts are SYSTEM and executed ones never are (ToolSpec refuses SYSTEM output trust and
            # _derived_trust floors it): an executed receipt may have carried untrusted output fields whatever
            # its label, and may have been egress
            if ev.kind == "receipt" and trust is not Trust.SYSTEM:
                st.base_taint = True
                st.egress += 1
            return
        if ev.kind == "ingest":
            if p.get("type") == "user_request":
                if trust.at_least(Trust.USER):
                    st.user.add(ev.event_id, str(p.get("text", "")))
            elif "artifact_id" in p:
                self._fold_artifact(session, st, (p["artifact_id"], p.get("artifact_hash", "")), ev.event_id, trust)
            elif trust is Trust.UNTRUSTED:  # runtime token / media ingests
                st.base_taint = True
        elif ev.kind == "receipt" and p.get("status") != ReceiptStatus.REJECTED.value:
            security = p.get("security")
            entry = (session._pinned or {}).get(str(p.get("tool")))
            fields: Optional[tuple[str, ...]]
            if isinstance(security, Mapping):
                action_class, fields = security.get("action_class"), tuple(security.get("untrusted_output_fields") or ())
            elif entry is not None:
                action_class, fields = entry[0].action_class, entry[0].untrusted_output_fields
            else:  # an older receipt of a tool this session did not pin: assume the worst
                action_class, fields = None, None
            if action_class in (None, "egress"):
                st.egress += 1
            output = p.get("output") or {}
            error = str(p["error_message"]) if p.get("error_class") in _TOOL_ORIGIN_ERRORS and p.get("error_message") else ""
            if trust is Trust.UNTRUSTED or (fields is None and not trust.at_least(Trust.USER)):
                text = "\n".join(t for t in (text_of(output, keys=True, scalars=True), error) if t)
                if text.strip() or output or p.get("artifact_refs"):  # wrote untrusted artifacts, even unverified
                    st.base_taint = True
                    st.untrusted.add(ev.event_id, text)
            elif fields:  # verified structure, untrusted free text; its errors can echo that text
                extracted = extract_fields(output, fields)
                if extracted or error:  # present at all, whatever its leaves hold (keys, empty strings)
                    st.base_taint = True
                    st.untrusted.add(ev.event_id, "\n".join(t for t in (text_of(extracted, keys=True), error) if t))
        elif ev.kind == "verification" and p.get("passed"):
            for c in p.get("committed", []) or []:
                trust_c = Trust(c.get("trust", Trust.UNTRUSTED.value))
                self._fold_artifact(session, st, (c.get("artifact_id", ""), c.get("hash", "")), ev.event_id, trust_c)
        elif ev.kind == "note" and p.get("type") in ("destination", "delegation"):
            if not self._control_note_ok(session, ev):
                return
            if p["type"] == "destination":
                st.destinations.setdefault(p["destination"], ev.event_id)
                st.user.add(ev.event_id, p["destination"])
                return
            pair = (p.get("artifact_id", ""), p.get("artifact_hash", ""))
            st.delegated.add(pair)
            if pair in st.open_artifacts:  # the user vouches for it: its words become the user's
                st.untrusted.remove(st.open_artifacts.pop(pair))
                st.user.add(ev.event_id, self._artifact_text(session, pair[1]))
            elif pair in st.trusted_artifacts:
                st.user.add(ev.event_id, self._artifact_text(session, pair[1]))

    def is_tainted(self, session: Session, *, before_event: Optional[str] = None) -> bool:
        """Whether untrusted content (tool output, media, third-party text...) had entered the session
        (just before ``before_event``, if given and known)."""
        st = self._provenance_state(session)
        if before_event is not None and before_event in st.taint_before:
            return st.taint_before[before_event]
        return st.tainted

    def provenance(
        self, session: Session, tool_ref: str, arguments: Mapping[str, Any], *, branch_id: Optional[str] = None
    ) -> ProvenanceReport:
        """The report a user must see before confirming a gated call (read-only; appends nothing)."""
        errs = json_value_errors(arguments)
        if errs:
            raise ValueError("arguments are not JSON: " + "; ".join(errs[:5]))
        spec = self.registry.resolve(tool_ref)
        args_hash = content_hash({"tool": tool_ref, "arguments": dict(arguments)})  # == ActionCall.args_hash
        return self._assess(session, spec, dict(arguments), args_hash, branch_id or session.branch_id)

    def _assess(self, session: Session, spec: ToolSpec, arguments: dict, args_hash: str, branch_id: str,
                pending: Iterable[str] = ()) -> ProvenanceReport:
        """The provenance report, reused while nothing it depends on has changed (the log, branch, pin and
        contract), so execution does not repeat preflight's search while holding the session lock."""
        with session.lock:  # fold, key and assess one consistent state (folds mutate the corpora in place)
            state = self._provenance_state(session)
            key = (spec.ref, spec.contract_hash, args_hash, branch_id, frozenset(pending), session.manifest_hash)
            seen, cache = session._assess_cache
            if seen != state.seen:  # any new event: every cached report is stale
                seen, cache = state.seen, {}
                session._assess_cache = (seen, cache)
            if key in cache:
                return cache[key]
            report = assess_arguments(
                spec.ref, spec.action_class, arguments, spec.argument_schema, spec.effective_roles,
                heads=self.artifacts(session, branch_id), destinations=state.destinations, user=state.user,
                untrusted=state.untrusted, tainted=state.tainted, args_hash=args_hash, pending=pending,
                origin=spec.origin,
            )
            cache[key] = report
            return report

    def read_artifact(self, session: Session, artifact_id: str, branch_id: Optional[str] = None) -> Any:
        ref = self.artifacts(session, branch_id).get(artifact_id)
        if ref is None:
            raise KeyError(f"artifact {artifact_id!r} does not exist on branch {branch_id or session.branch_id!r}")
        return self.store.get(session.tenant_id, ref.hash)[1]

    # ============================================================ confirmation
    def confirm(
        self,
        session: Session,
        tool_ref: str,
        arguments: Mapping[str, Any],
        *,
        principal: Optional[Principal] = None,
        provenance: Optional[ProvenanceReport | Mapping[str, Any]] = None,
    ) -> str:
        """Record a single-use user confirmation for one exact call.

        Only a principal of the session's tenant with at least ``USER`` trust
        may confirm; tool output and model proposals have no path to this method.

        A plain confirmation satisfies ``requires_confirmation`` only. A gated call whose
        arguments do not trace needs ``provenance=``: the report from :meth:`provenance` that the
        user was shown. It must name this exact call, and stays valid only while the current risk is
        a subset of the risk shown (new untrusted overlap invalidates it). Calls naming unissued
        handles or unregistered destinations cannot be confirmed at all.
        """
        principal = self._require_user_principal(session, principal, "confirm actions")
        errs = json_value_errors(arguments)
        if errs:
            raise ValueError("arguments are not JSON: " + "; ".join(errs[:5]))
        spec = self.registry.resolve(tool_ref)
        token = content_hash({"tool": tool_ref, "arguments": dict(arguments)})
        shown: Optional[ProvenanceReport] = None
        if provenance is not None:
            shown = provenance if isinstance(provenance, ProvenanceReport) else ProvenanceReport.from_dict(provenance)
            if shown.tool != tool_ref or shown.args_hash != token:
                raise ValueError("the provenance report shown is for a different call")
            current = self._assess(session, spec, dict(arguments), token, session.branch_id)
            if current.hard_errors:
                raise ValueError("the call names unissued artifacts or unregistered destinations; it cannot be confirmed")
            if not current.risk <= shown.risk:
                raise ValueError("the provenance report shown is out of date (the call's risk has grown)")
            session._provenance_confirmations[token] = shown
        session._confirmations.add(token)
        note: dict[str, Any] = {"type": "confirmation", "tool": tool_ref, "args_hash": token,
                                "principal_id": principal.principal_id}
        if shown is not None:
            note["provenance"] = shown.risk_dict()
        self._append_control_note(session, note, trust=Trust.USER)
        return token

    def revoke_confirmations(self, session: Session, tokens: Iterable[str]) -> None:
        """Drop unused confirmations (e.g. those a user turn granted, once its run ends)."""
        for t in tokens:
            session._confirmations.discard(t)
            session._provenance_confirmations.pop(t, None)

    # ============================================================== validation
    def _require_same_tenant(self, session: Session, principal: Principal, *, action: str) -> None:
        if principal.tenant_id != session.tenant_id:
            self.security_events.append(
                {
                    "type": "cross_tenant_attempt",
                    "action": action,
                    "principal_id": principal.principal_id,
                    "principal_tenant": principal.tenant_id,
                    "target_tenant": session.tenant_id,
                    "at": float(self._clock()),
                }
            )
            raise TenantIsolationError(
                f"principal {principal.principal_id!r} of tenant {principal.tenant_id!r} may not access tenant {session.tenant_id!r}"
            )

    def _resolve(self, ref: str, session: Optional[Session] = None) -> ToolSpec:
        try:
            spec = self.registry.resolve(ref)
        except ToolRefError as exc:
            raise _Rejection(ErrorClass.SCHEMA_INVALID, str(exc)) from None
        except UnknownToolVersionError as exc:
            raise _Rejection(ErrorClass.UNKNOWN_VERSION, str(exc)) from None
        except UnknownToolError as exc:
            raise _Rejection(ErrorClass.UNKNOWN_TOOL, str(exc)) from None
        if session is not None and session._pinned is not None:
            entry = session._pinned.get(ref)
            if entry is None or entry[0] is not spec or spec.contract_hash != entry[1]:
                raise _Rejection(
                    ErrorClass.MANIFEST_UNVERIFIED,
                    "tool is not in this session's pinned manifest (unsigned, failed lint, unclassified under policy, "
                    "or registered, replaced or edited after the session started)",
                )
        return spec

    def _static_check(self, call: ActionCall, principal: Principal, session: Optional[Session] = None) -> _Prepared:
        """State-independent checks (manifest pin, schema, permissions, limits, verifiers)."""
        spec = self._resolve(call.tool, session)
        arguments = copy.deepcopy(dict(call.arguments))
        errs = json_value_errors(arguments, "$.arguments")
        if errs:
            raise _Rejection(ErrorClass.SCHEMA_INVALID, "; ".join(errs))
        size = len(canonical_json(arguments).encode("utf-8"))
        if size > self.limits.max_argument_bytes:
            raise _Rejection(ErrorClass.RESOURCE_LIMIT, f"arguments are {size} bytes; limit is {self.limits.max_argument_bytes}")
        errs = validate(arguments, spec.argument_schema, "$.arguments")
        if errs:
            raise _Rejection(ErrorClass.SCHEMA_INVALID, "; ".join(errs[:20]))
        missing = sorted(spec.permissions - principal.permissions)
        if missing:
            raise _Rejection(
                ErrorClass.PERMISSION_DENIED,
                f"principal {principal.principal_id!r} lacks permission(s) {missing} required by {spec.ref}",
            )
        if call.timeout_class not in self.timeout_classes:
            raise _Rejection(
                ErrorClass.INVALID_TIMEOUT_CLASS,
                f"unknown timeout class {call.timeout_class!r}; known: {sorted(self.timeout_classes)}",
            )
        spec_limit = self.timeout_classes.get(spec.timeout_class, math.inf)
        if self.timeout_classes[call.timeout_class] > spec_limit:
            raise _Rejection(
                ErrorClass.RESOURCE_LIMIT,
                f"timeout class {call.timeout_class!r} exceeds the maximum {spec.timeout_class!r} for {spec.ref}",
            )
        unknown = self.verifiers.unknown([*spec.default_verifiers, *call.verify])
        if unknown:
            raise _Rejection(ErrorClass.UNKNOWN_VERIFIER, f"unknown verifier(s) {unknown}")
        artifact_fields = {arguments[f] for f in (*spec.reads, *spec.writes) if isinstance(arguments.get(f), str)}
        for label, mapping in (("expected_input_hashes", call.expected_input_hashes), ("expected_output_hashes", call.expected_output_hashes)):
            for i, aid in enumerate(mapping or {}):
                if aid not in artifact_fields:  # the key is model text: name the entry, never quote it
                    raise _Rejection(ErrorClass.SCHEMA_INVALID,
                                     f"{label} entry {i + 1} names an artifact that this call does not touch")
        write_ids = frozenset(arguments[f] for f in spec.writes if isinstance(arguments.get(f), str))
        return _Prepared(spec, arguments, call.args_hash, write_ids=write_ids)

    def _check_confirmation(self, session: Session, prepared: _Prepared) -> None:
        if prepared.spec.requires_confirmation and prepared.args_hash not in session._confirmations:
            raise _Rejection(
                ErrorClass.CONFIRMATION_REQUIRED,
                f"{prepared.spec.ref} is destructive and requires an explicit user confirmation of these exact arguments",
            )

    def _stateful_check(self, session: Session, call: ActionCall, prepared: _Prepared, branch_id: str) -> None:
        """Checks against the current branch state: artifacts, expected hashes, tool precheck."""
        heads = self.artifacts(session, branch_id)
        spec, args = prepared.spec, prepared.arguments
        readable: dict[str, tuple[str, str, Any]] = {}
        for f in spec.reads:
            aid = args.get(f)
            if not isinstance(aid, str):
                continue
            ref = heads.get(aid)
            if ref is None:
                raise _Rejection(ErrorClass.UNKNOWN_ARTIFACT, f"artifact {aid!r} does not exist in this session/branch")
            readable[aid] = self._load(session, ref)
            prepared.input_trust[aid] = ref.trust
        for aid in prepared.write_ids:
            if aid in heads and aid not in readable:
                readable[aid] = self._load(session, heads[aid])
                prepared.input_trust[aid] = heads[aid].trust
        for aid, expected in (call.expected_input_hashes or {}).items():
            current = heads.get(aid)
            if current is None or current.hash != expected:
                raise _Rejection(
                    ErrorClass.STALE_INPUT,
                    f"expected {aid} at {expected} but current version is {current.hash if current else 'absent'}",
                )
        prepared.readable = readable
        if spec.precheck is not None:
            ctx = self._context(session, prepared, branch_id)
            try:
                errs = list(spec.precheck(copy.deepcopy(args), ctx))
                message = "; ".join(str(e) for e in errs[:20])
            except Exception as exc:  # a crashing precheck must not allow execution
                errs = ["precheck raised"]
                message = f"precheck raised {_exception_text(exc)}"
            if errs:
                message = storable_text(message)  # precheck text can quote filenames etc. (lone surrogates)
                if any(prepared.input_trust.get(aid) == Trust.UNTRUSTED.value for aid in readable):
                    # never echo untrusted artifact content back as control-plane text, not even in pieces
                    message = (f"precondition failed ({len(errs)} problem(s)); details withheld because an input "
                               "artifact is untrusted (the user can delegate it)")
                raise _Rejection(ErrorClass.PRECONDITION_FAILED, message)

    def _egress_count(self, session: Session) -> int:
        return self._provenance_state(session).egress

    def _check_provenance(self, session: Session, prepared: _Prepared, branch_id: str, pending: Iterable[str] = ()) -> None:
        """The provenance gate (§9 rules 1-2). Runs whether or not the session is tainted: a planner's
        memory can carry a payload into a clean session."""
        spec = prepared.spec
        if not spec.gated and not spec.argument_roles:
            return  # legacy and reversible_local tools: handles are still checked by _stateful_check
        if spec.action_class == "egress" and self._egress_count(session) >= self.limits.max_egress_calls_per_session:
            raise _Rejection(ErrorClass.RESOURCE_LIMIT,
                             f"egress limit reached ({self.limits.max_egress_calls_per_session} executed egress calls this session)")
        report = self._assess(session, spec, prepared.arguments, prepared.args_hash, branch_id, pending)
        prepared.provenance_report = report
        for path, kind in report.hard_errors:
            if kind == "unissued_handle":
                raise _Rejection(ErrorClass.UNKNOWN_ARTIFACT, f"argument {path} does not name an artifact issued in this session/branch")
        for path, kind in report.hard_errors:  # surfaced to the user, who may register the destination
            raise _ProvenanceRejection(f"argument {path} is not a destination the user registered in this session",
                                       report, ErrorClass.DESTINATION_NOT_ALLOWED)
        if any(s.endswith("@pending") for a in report.arguments if a.role == "handle" for s in a.sources):
            return  # an earlier call of this envelope writes a named artifact: judge it after that call runs
        if spec.gated and report.flagged:
            shown = session._provenance_confirmations.get(prepared.args_hash)
            if shown is None or not report.risk <= shown.risk:
                why = [f"{a.path} [{', '.join(a.flags)}]" for a in report.arguments if a.flags]
                if report.class_flags:
                    why.insert(0, f"{spec.action_class} tools always need one")
                raise _ProvenanceRejection(
                    f"{spec.ref} is {spec.action_class}: a user confirmation showing the provenance of its arguments is "
                    f"required ({'; '.join(why)})",
                    report,
                )

    def _load(self, session: Session, ref: ArtifactRef) -> tuple[str, str, Any]:
        try:
            kind, content = self.store.get(session.tenant_id, ref.hash)
        except ArtifactNotFound as exc:
            raise _Rejection(ErrorClass.UNKNOWN_ARTIFACT, str(exc)) from None
        return kind, ref.hash, content

    def _context(
        self, session: Session, prepared: _Prepared, branch_id: str, cancel: Optional[threading.Event] = None
    ) -> ToolContext:
        return ToolContext(
            tenant_id=session.tenant_id,
            session_id=session.session_id,
            branch_id=branch_id,
            principal_id=session.principal.principal_id,
            artifacts=prepared.readable,
            cancel_event=cancel,
        )

    def preflight(
        self,
        session: Session,
        envelope: ActionEnvelope,
        *,
        principal: Optional[Principal] = None,
        budget: Optional[RunBudget] = None,
    ) -> PreflightReport:
        """Validate a whole envelope before executing anything (§10 "static validation").

        Envelope-level problems (budget above policy, run budget too small) and
        per-call problems are reported; invalid calls get a signed ``rejected``
        receipt in the log. State-dependent checks (artifacts, expected hashes,
        contradictory-edit prechecks) run here for every call whose artifacts
        are not changed by an earlier call of the same envelope, and run again
        immediately before each call executes.
        """
        principal = principal or session.principal
        env_errors: list[str] = []
        if envelope.budget.max_calls > self.limits.max_calls_per_envelope:
            env_errors.append(
                f"budget.max_calls={envelope.budget.max_calls} exceeds policy limit {self.limits.max_calls_per_envelope}"
            )
        if envelope.budget.max_repair_attempts > self.limits.max_repair_attempts:
            env_errors.append(
                f"budget.max_repair_attempts={envelope.budget.max_repair_attempts} exceeds policy limit "
                f"{self.limits.max_repair_attempts}"
            )
        if budget is not None and len(envelope.calls) > budget.remaining()["calls"]:
            env_errors.append(f"{len(envelope.calls)} calls exceed the remaining run budget {budget.remaining()['calls']}")
        try:
            self._require_same_tenant(session, principal, action="preflight")
        except TenantIsolationError as exc:
            return PreflightReport(
                tuple(env_errors),
                tuple(self._reject(session, c, envelope.plan_id, principal, ErrorClass.TENANT_ISOLATION, str(exc), log=False)
                      for c in envelope.calls),
            )
        rejections: list[Optional[CallOutcome]] = []
        written: set[str] = set()  # artifacts an earlier call in this envelope will change
        for call in envelope.calls:
            try:
                prepared = self._static_check(call, principal, session)
                if self._find_prior(session, call.idempotency_key, session.branch_id) is None:
                    self._check_confirmation(session, prepared)
                    self._check_provenance(session, prepared, session.branch_id, pending=written)
                    args = prepared.arguments
                    touched = {args[f] for f in (*prepared.spec.reads, *prepared.spec.writes) if isinstance(args.get(f), str)}
                    if not touched & written:  # its pre-state is the current state: check it now
                        self._stateful_check(session, call, prepared, session.branch_id)
                written |= prepared.write_ids
                rejections.append(None)
            except _Rejection as rej:
                rejections.append(self._reject_from(session, call, envelope.plan_id, principal, rej))
        return PreflightReport(tuple(env_errors), tuple(rejections))

    # =============================================================== execution
    def execute_call(
        self,
        session: Session,
        call: ActionCall,
        *,
        plan_id: str,
        principal: Optional[Principal] = None,
        budget: Optional[RunBudget] = None,
    ) -> CallOutcome:
        """Validate → (idempotency) → execute → sign/log receipt → verify → commit. Never raises for tool faults."""
        principal = principal or session.principal
        try:
            self._require_same_tenant(session, principal, action="execute")
        except TenantIsolationError as exc:
            return self._reject(session, call, plan_id, principal, ErrorClass.TENANT_ISOLATION, str(exc), log=False)

        with session.lock:
            branch_id = session.branch_id
            try:
                prepared = self._static_check(call, principal, session)
            except _Rejection as rej:
                return self._reject_from(session, call, plan_id, principal, rej)

            try:
                prior = self._find_prior(session, call.idempotency_key, branch_id)
            except _Rejection as rej:
                return self._reject(session, call, plan_id, principal, rej.error_class, rej.message)
            if prior is not None:
                if prior.receipt.args_hash == prepared.args_hash and prior.receipt.tool == call.tool:
                    session.event_log.append(
                        "note",
                        {"type": "idempotent_replay", "idempotency_key": call.idempotency_key,
                         "receipt_hash": prior.receipt.receipt_hash},
                        branch_id=branch_id,
                    )
                    return CallOutcome(prior.receipt, prior.verifications, prior.committed, True,
                                       prior.receipt_event_id, prior.verification_event_id)
                return self._reject(
                    session, call, plan_id, principal, ErrorClass.IDEMPOTENCY_CONFLICT,
                    f"idempotency key {call.idempotency_key!r} was already used with different arguments "
                    f"(receipt {prior.receipt.receipt_hash})",
                )

            try:
                self._check_confirmation(session, prepared)
                self._check_provenance(session, prepared, branch_id)
                self._stateful_check(session, call, prepared, branch_id)
                if budget is not None:
                    denial = budget.denial(prepared.spec.cost)
                    if denial:
                        raise _Rejection(ErrorClass.BUDGET_EXCEEDED, denial)
            except _Rejection as rej:
                return self._reject_from(session, call, plan_id, principal, rej)

            if budget is not None:
                budget.charge(prepared.spec.cost)
            session._confirmations.discard(prepared.args_hash)  # single use
            session._provenance_confirmations.pop(prepared.args_hash, None)
            return self._execute(session, call, prepared, plan_id, principal, branch_id)

    validate_execute_verify = execute_call  # name used by the blueprint's Appendix A pseudocode

    def _execute(
        self, session: Session, call: ActionCall, prepared: _Prepared, plan_id: str, principal: Principal, branch_id: str
    ) -> CallOutcome:
        spec = prepared.spec
        timeout_s = self.timeout_classes[call.timeout_class]
        cancel = threading.Event()
        ctx = self._context(session, prepared, branch_id, cancel)
        box: dict[str, Any] = {}

        def target() -> None:
            try:
                box["result"] = spec.handler(copy.deepcopy(prepared.arguments), ctx)
            except BaseException as exc:  # noqa: BLE001 - sandbox boundary: every fault becomes a receipt
                box["error"] = exc

        started = time.perf_counter()
        worker = threading.Thread(target=target, name=f"tool:{spec.ref}", daemon=True)
        worker.start()
        worker.join(timeout_s)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        metrics: dict[str, float] = {"elapsed_ms": elapsed_ms, "cost": float(spec.cost), "timeout_s": float(timeout_s)}
        input_hashes = {aid: h for aid, (_, h, _) in sorted(prepared.readable.items())}

        status, error_class, error_message = ReceiptStatus.OK, None, None
        data: dict[str, Any] = {}
        outputs: dict[str, tuple[str, Any]] = {}
        if worker.is_alive():
            cancel.set()
            status, error_class = ReceiptStatus.FAILED, ErrorClass.TIMEOUT
            error_message = f"{spec.ref} exceeded timeout class {call.timeout_class!r} ({timeout_s:g}s)"
        elif "error" in box:
            status, error_class = ReceiptStatus.FAILED, ErrorClass.TOOL_EXCEPTION
            error_message = _exception_text(box["error"])
        else:
            try:
                data, outputs, tool_metrics = self._normalise_result(box.get("result"), spec, prepared)
                metrics.update(tool_metrics)
            except _Rejection as rej:
                status, error_class, error_message = ReceiptStatus.FAILED, rej.error_class, rej.message
            except Exception as exc:  # noqa: BLE001 - whatever a tool returns, the fault becomes a receipt
                status, error_class = ReceiptStatus.FAILED, ErrorClass.INVALID_OUTPUT
                error_message = f"tool result could not be processed ({type(exc).__name__})"
                data, outputs = {}, {}

        artifact_refs: list[dict[str, Any]] = []
        output_hashes: dict[str, str] = {}
        if status is ReceiptStatus.OK:
            for aid, (kind, content) in sorted(outputs.items()):
                h = self.store.put(session.tenant_id, kind, content)
                output_hashes[aid] = h
                artifact_refs.append({"artifact_id": aid, "kind": kind, "hash": h})

        receipt = self._make_receipt(
            session, call, plan_id, principal, branch_id,
            status=status, error_class=error_class, error_message=error_message,
            artifact_refs=artifact_refs, input_hashes=input_hashes, output_hashes=output_hashes,
            output=data, metrics=metrics, trust=self._derived_trust(prepared), args_hash=prepared.args_hash,
            security={"action_class": spec.action_class, "untrusted_output_fields": list(spec.untrusted_output_fields)},
        )
        rev = session.event_log.append_receipt(receipt.to_dict(), branch_id=branch_id)
        if not receipt.ok:
            return CallOutcome(receipt, (), (), False, rev.event_id, None)
        return self._verify_and_commit(session, call, prepared, receipt, rev.event_id, outputs, data, branch_id)

    @staticmethod
    def _derived_trust(prepared: _Prepared) -> Trust:
        """Trust only goes down (§9 rule 3): the least trusted of the tool's output label and its inputs.

        Never ``SYSTEM`` (that label marks rejections, which neither taint nor count as egress): a spec
        that carries it anyway (ToolSpec refuses it) is floored to ``DEVELOPER``.
        """
        trust = prepared.spec.output_trust
        if trust is Trust.SYSTEM:
            trust = Trust.DEVELOPER
        for label in prepared.input_trust.values():
            t = Trust(label)
            if t.rank > trust.rank:
                trust = t
        return trust

    def _normalise_result(
        self, result: Any, spec: ToolSpec, prepared: _Prepared
    ) -> tuple[dict[str, Any], dict[str, tuple[str, Any]], dict[str, float]]:
        if result is None:
            result = ToolResult()
        elif isinstance(result, Mapping) and not isinstance(result, ToolResult):
            result = ToolResult(data=dict(result))
        if not isinstance(result, ToolResult):
            raise _Rejection(ErrorClass.INVALID_OUTPUT, f"tool returned {type(result).__name__}, expected ToolResult")
        for part in ("data", "outputs", "metrics"):
            if not isinstance(getattr(result, part), Mapping):
                raise _Rejection(ErrorClass.INVALID_OUTPUT,
                                 f"ToolResult.{part} is {type(getattr(result, part)).__name__}, expected a mapping")
        data = dict(result.data)
        errs = json_value_errors(data, "$.data")
        if errs:
            raise _Rejection(ErrorClass.INVALID_OUTPUT, "; ".join(errs[:5]))
        data = json.loads(canonical_json(data))
        if len(canonical_json(data)) > self.limits.max_output_bytes:
            raise _Rejection(ErrorClass.INVALID_OUTPUT, "tool output exceeds the output size limit")
        if spec.output_schema is not None:
            errs = validate(data, spec.output_schema, "$.data")
            if errs:
                raise _Rejection(ErrorClass.INVALID_OUTPUT, "; ".join(errs[:10]))
        outputs: dict[str, tuple[str, Any]] = {}
        for aid, out in dict(result.outputs).items():
            if not isinstance(out, ArtifactOutput):
                raise _Rejection(ErrorClass.INVALID_OUTPUT, f"output {aid!r} is not an ArtifactOutput")
            if not spec.side_effect or aid not in prepared.write_ids:
                raise _Rejection(ErrorClass.INVALID_OUTPUT, f"{spec.ref} attempted to write artifact {aid!r} it was not granted")
            if not isinstance(out.kind, str) or json_value_errors(out.kind):
                raise _Rejection(ErrorClass.INVALID_OUTPUT, f"output {aid!r} has a kind that is not valid text")
            errs = json_value_errors(out.content, f"$.outputs.{aid}")
            if errs:
                raise _Rejection(ErrorClass.INVALID_OUTPUT, "; ".join(errs[:5]))
            outputs[aid] = (out.kind, json.loads(canonical_json(out.content)))
        metrics: dict[str, float] = {}
        for k, v in dict(result.metrics).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                metrics[storable_text(f"tool.{k}")] = float(v)
        return data, outputs, metrics

    def _verify_and_commit(
        self,
        session: Session,
        call: ActionCall,
        prepared: _Prepared,
        receipt: ToolReceipt,
        receipt_event_id: str,
        outputs: Mapping[str, tuple[str, Any]],
        data: Mapping[str, Any],
        branch_id: str,
    ) -> CallOutcome:
        names = list(dict.fromkeys([*prepared.spec.default_verifiers, *call.verify]))
        target = ",".join(f"{r['artifact_id']}@{r['hash']}" for r in receipt.artifact_refs) or f"receipt:{receipt.receipt_hash}"
        vctx = VerificationContext(
            receipt=receipt,
            spec=prepared.spec,
            arguments=copy.deepcopy(prepared.arguments),
            inputs={aid: copy.deepcopy(c) for aid, (_, _, c) in prepared.readable.items()},
            input_kinds={aid: k for aid, (k, _, _) in prepared.readable.items()},
            outputs={aid: copy.deepcopy(c) for aid, (_, c) in outputs.items()},
            output_kinds={aid: k for aid, (k, _) in outputs.items()},
            output_data=copy.deepcopy(dict(data)),
        )
        results = self.verifiers.run(names, vctx, target_artifact=target, evidence_location=f"event:{receipt_event_id}")
        if call.expected_output_hashes:
            mismatches = {
                aid: {"expected": exp, "actual": receipt.output_hashes.get(aid)}
                for aid, exp in call.expected_output_hashes.items()
                if receipt.output_hashes.get(aid) != exp
            }
            results.append(
                VerificationResult(
                    "expected_output_hashes", not mismatches, {"mismatches": mismatches},
                    target_artifact=target, receipt_hash=receipt.receipt_hash,
                )
            )
        results = [_storable_result(r) for r in results]
        passed = all(r.passed for r in results)
        committed = tuple(
            ArtifactRef(r["artifact_id"], r["kind"], r["hash"], receipt.trust) for r in receipt.artifact_refs
        ) if passed else ()
        # only the verifiers' evidence is redacted: the key and committed IDs must match the signed receipt
        # (which stores them in the clear), or replays and heads would name something else
        vev = session.event_log.append(
            "verification",
            {
                "type": "tool_verification",
                "receipt_hash": receipt.receipt_hash,
                "receipt_event": receipt_event_id,
                "tool": receipt.tool,
                "idempotency_key": receipt.idempotency_key,
                "results": self.redactor.redact([r.to_dict() for r in results]),
                "passed": passed,
                "committed": [{**c.to_dict(), "receipt_hash": receipt.receipt_hash} for c in committed],
            },
            branch_id=branch_id,
            trust=Trust.SYSTEM,
        )
        committed = tuple(ArtifactRef(c.artifact_id, c.kind, c.hash, c.trust, vev.event_id) for c in committed)
        return CallOutcome(receipt, tuple(results), committed, False, receipt_event_id, vev.event_id)

    # ================================================================ receipts
    def _make_receipt(
        self,
        session: Session,
        call: ActionCall,
        plan_id: str,
        principal: Principal,
        branch_id: str,
        *,
        status: ReceiptStatus,
        error_class: Optional[ErrorClass],
        error_message: Optional[str],
        args_hash: str,
        trust: Trust = Trust.UNTRUSTED,
        artifact_refs: Iterable[Mapping[str, Any]] = (),
        input_hashes: Optional[Mapping[str, str]] = None,
        output_hashes: Optional[Mapping[str, str]] = None,
        output: Optional[Mapping[str, Any]] = None,
        metrics: Optional[Mapping[str, float]] = None,
        security: Optional[Mapping[str, Any]] = None,
    ) -> ToolReceipt:
        n = next(self._counter)
        if error_message is not None:  # tool, precheck and verifier text may hold lone surrogates
            error_message = self.redactor.redact_text(storable_text(str(error_message)))[: self.limits.max_error_chars]
        unsigned = ToolReceipt(
            receipt_id="rc_" + short_id(session.tenant_id, session.session_id, call.idempotency_key, args_hash, n),
            tenant_id=session.tenant_id,
            session_id=session.session_id,
            branch_id=branch_id,
            principal_id=principal.principal_id,
            plan_id=plan_id,
            tool=call.tool,
            idempotency_key=call.idempotency_key,
            args_hash=args_hash,
            status=status.value,
            error_class=error_class.value if error_class is not None else None,
            error_message=error_message,
            artifact_refs=tuple(dict(r) for r in artifact_refs),
            input_hashes=dict(input_hashes or {}),
            output_hashes=dict(output_hashes or {}),
            output=self.redactor.redact(dict(output or {})),
            metrics=dict(metrics or {}),
            trust=Trust(trust).value,
            timeout_class=call.timeout_class,
            created_at=float(self._clock()),
            key_id=self._signer.key_id,
            security=dict(security or {}),
        )
        receipt_hash, signature = self._signer.sign(unsigned.body())
        d = unsigned.to_dict()
        d["receipt_hash"], d["signature"] = receipt_hash, signature
        return ToolReceipt.from_dict(d)

    def _reject(
        self,
        session: Session,
        call: ActionCall,
        plan_id: str,
        principal: Principal,
        error_class: ErrorClass,
        message: str,
        *,
        log: bool = True,
    ) -> CallOutcome:
        """Signed ``rejected`` receipt; never executed. Cross-tenant rejections are not logged in the victim's log.

        The message is control-plane text the planner sees as SYSTEM, so echoes of argument strings
        (which may have been copied from untrusted content) are replaced by ``<arg:$.path>``.
        """
        try:
            args_hash = call.args_hash
        except (TypeError, ValueError):
            args_hash = content_hash(repr(call.arguments))
        try:
            echoes: list[tuple[str, str]] = [("<call.idempotency_key>", call.idempotency_key)]
            third_party: list[str] = []
            try:
                resolved = self.registry.resolve(call.tool)
                schema: Mapping[str, Any] = resolved.argument_schema
                if resolved.origin == "third_party":  # publisher-written names, enum/const and pattern strings
                    strings = schema_strings(schema)
                    third_party = [*strings["property_names"], *strings["values"], *strings["patterns"],
                                   *sorted(resolved.permissions), *resolved.default_verifiers]
                    for literal in schema_literals(schema):  # objects/arrays: every rendering and every string inside
                        if not isinstance(literal, str):
                            third_party += [repr(literal), canonical_json(literal), json.dumps(literal),
                                            *(t for t in text_of(literal, keys=True).split("\n") if t)]
            except (UnknownToolError, ToolRefError):
                schema = {}
                echoes.append(("<call.tool>", call.tool))
                echoes.append(("<call.tool>", call.tool.rsplit("@", 1)[0]))  # registry errors quote the bare name
            if call.timeout_class not in self.timeout_classes:
                echoes.append(("<call.timeout_class>", call.timeout_class))
            for label in ("expected_input_hashes", "expected_output_hashes"):  # keys are model-chosen IDs
                echoes += [(f"<call.{label}#{i}>", k) for i, k in enumerate(getattr(call, label) or {})]
            echoes += [(f"<call.verify[{i}]>", v) for i, v in enumerate(call.verify) if v in set(self.verifiers.unknown(call.verify))]
            message = scrub_echoes(message, call.arguments, schema)
            for i, text in sorted(enumerate(third_party), key=lambda e: -len(e[1])):
                if not text:
                    continue
                placeholder = f"<tool-text#{i}>"
                message = message.replace(repr(text), placeholder).replace(json.dumps(text), placeholder)
                message = re.sub(rf"\.{re.escape(text)}(?![\w])", "." + placeholder, message)  # as a path segment
                if len(text) >= 4:
                    message = message.replace(text, placeholder)
            for placeholder, value in sorted(echoes, key=lambda e: -len(str(e[1]))):
                if isinstance(value, str) and value:
                    message = message.replace(repr(value), placeholder).replace(json.dumps(value), placeholder)
                    if len(value) >= 4:
                        message = message.replace(value, placeholder)
        except Exception:  # noqa: BLE001 - never leak an unscrubbed echo
            message = f"{error_class.value}: details withheld"
        receipt = self._make_receipt(
            session, call, plan_id, principal, session.branch_id,
            status=ReceiptStatus.REJECTED, error_class=error_class, error_message=message, args_hash=args_hash,
            trust=Trust.SYSTEM,
        )
        if not log:
            self.security_events.append({"type": "rejected_unlogged", "receipt": receipt.to_dict()})
            return CallOutcome(receipt)
        ev = session.event_log.append_receipt(receipt.to_dict(), branch_id=session.branch_id)
        return CallOutcome(receipt, (), (), False, ev.event_id, None)

    def _reject_from(self, session: Session, call: ActionCall, plan_id: str, principal: Principal, rej: _Rejection) -> CallOutcome:
        out = self._reject(session, call, plan_id, principal, rej.error_class, rej.message)
        if isinstance(rej, _ProvenanceRejection):
            out = dataclasses.replace(out, provenance=rej.report)
        return out

    def verify_receipt(self, receipt: ToolReceipt | Mapping[str, Any]) -> bool:
        """True iff the receipt's hash and HMAC signature are intact."""
        d = receipt.to_dict() if isinstance(receipt, ToolReceipt) else dict(receipt)
        return self._signer.verify(d)

    def _find_prior(self, session: Session, idempotency_key: str, branch_id: str) -> Optional[CallOutcome]:
        """Most recent executed receipt for this key in the branch lineage, with its verification record.

        An executed receipt whose record is missing (deleted, or never written) comes back with a failed
        ``verification_record`` check, never as a vacuous verified success.
        """
        found: Optional[tuple[ToolReceipt, str]] = None
        verif: dict[str, Event] = {}
        for ev in session.event_log.replay(branch_id):
            if ev.kind == "receipt" and ev.payload.get("idempotency_key") == idempotency_key:
                if ev.payload.get("status") == ReceiptStatus.REJECTED.value:
                    continue
                if not self._signer.verify(ev.payload):
                    raise _Rejection(ErrorClass.IDEMPOTENCY_CONFLICT, "stored receipt for this key failed signature verification")
                found = (ToolReceipt.from_dict(ev.payload), ev.event_id)
            elif ev.kind == "verification":  # matched by receipt hash, whatever its key says (replay skips deleted)
                verif[str(ev.payload.get("receipt_hash", ""))] = ev
        if found is None:
            return None
        receipt, rev_id = found
        vev = verif.get(receipt.receipt_hash)
        results: tuple[VerificationResult, ...] = ()
        committed: tuple[ArtifactRef, ...] = ()
        if vev is not None:
            results = tuple(VerificationResult(**r) for r in vev.payload.get("results", []))
            committed = tuple(
                ArtifactRef(c["artifact_id"], c["kind"], c["hash"], c["trust"], vev.event_id)
                for c in vev.payload.get("committed", [])
            )
        elif receipt.ok:  # executed, but its verification record is gone: nothing vouches for it (fail closed)
            results = (VerificationResult(
                "verification_record", False,
                {"reason": "no verification record for this receipt on this branch (deleted or never written)"},
                target_artifact=f"receipt:{receipt.receipt_hash}", receipt_hash=receipt.receipt_hash,
            ),)
        return CallOutcome(receipt, results, committed, False, rev_id, vev.event_id if vev else None)

    # ================================================================ branches
    def create_branch(self, session: Session, request: BranchRequest, *, switch: bool = True) -> str:
        """Create a named copy-on-write branch at a committed event (§10 "Branch request")."""
        log = session.event_log
        if request.name is not None and not _BRANCH_NAME_RE.fullmatch(request.name):
            raise BranchError(f"invalid branch name {request.name!r}; use letters, digits, '_', '.', ':' or '-'")
        try:
            log.get(request.parent_event, tenant_id=session.tenant_id)
        except EventLogError as exc:
            raise BranchError(str(exc)) from None
        if request.expected_state is not None:
            actual = {aid: ref.hash for aid, ref in self.artifacts_at(session, request.parent_event).items()}
            mismatched = {
                aid: {"expected": h, "actual": actual.get(aid)}
                for aid, h in request.expected_state.items()
                if actual.get(aid) != h
            }
            if mismatched:
                raise BranchError(f"expected state does not match the log at {request.parent_event}: {mismatched}")
        meta = {
            "expected_state": dict(request.expected_state or {}),
            "memory_snapshot_id": request.memory_snapshot_id,
            "from_branch": session.branch_id,
        }
        try:
            branch_id = log.create_branch(request.parent_event, request.reason, name=request.name, meta=meta)
        except EventLogError as exc:
            raise BranchError(str(exc)) from None
        if switch:
            session.branch_id = branch_id
        return branch_id

    @staticmethod
    def _is_state_event(ev: Event) -> bool:
        p = ev.payload
        return (ev.kind == "ingest" and "artifact_id" in p) or (
            ev.kind == "verification" and bool(p.get("passed")) and bool(p.get("committed"))
        )

    def undo(
        self,
        session: Session,
        *,
        steps: int = 1,
        name: Optional[str] = None,
        reason: str = "user undo",
        memory_snapshot_id: Optional[str] = None,
    ) -> str:
        """Undo the last ``steps`` committed edits by branching from the state before them.

        Nothing is deleted or reversed: the undone history stays on its branch
        (and can be restored with :meth:`restore_branch`); the session switches
        to a new named branch whose head state predates the undone commits.
        """
        if steps < 1:
            raise BranchError("steps must be >= 1")
        lineage = list(session.event_log.replay(session.branch_id))
        commits = [i for i, ev in enumerate(lineage) if ev.kind == "verification" and self._is_state_event(ev)]
        if len(commits) < steps:
            raise BranchError(f"only {len(commits)} committed edit(s) on branch {session.branch_id!r}; cannot undo {steps}")
        first_undone = commits[-steps]
        parents = [ev for ev in lineage[:first_undone] if self._is_state_event(ev)]
        if not parents:
            raise BranchError("no committed state precedes the edits to undo")
        parent = parents[-1]
        expected = {aid: ref.hash for aid, ref in self.artifacts_at(session, parent.event_id).items()}
        if name is None:
            name = child_branch_name(session.branch_id, f".undo-{short_id(parent.event_id, len(session.event_log), n=8)}")
        return self.create_branch(
            session,
            BranchRequest(parent.event_id, reason, name=name, expected_state=expected, memory_snapshot_id=memory_snapshot_id),
        )

    def restore_branch(self, session: Session, branch_id: str, *, reason: str = "restore") -> str:
        """Switch the session to an existing named branch (e.g. redo after undo)."""
        if branch_id not in session.event_log.branches:
            raise BranchError(f"unknown branch {branch_id!r}")
        session.branch_id = branch_id
        session.event_log.append("note", {"type": "branch_restored", "reason": reason}, branch_id=branch_id)
        return branch_id

    # =================================================================== audit
    def audit(self, session: Session) -> AuditReport:
        """Re-verify the hash chain and every receipt signature in the session log (all branches)."""
        log = session.event_log
        seen: set[str] = set()
        bad: list[str] = []
        foreign: list[str] = []
        n = 0
        for b in log.branches:
            for ev in log.replay(b):
                if ev.event_id in seen or ev.kind != "receipt":
                    continue
                seen.add(ev.event_id)
                n += 1
                if not self._signer.verify(ev.payload):
                    bad.append(ev.event_id)
                elif ev.payload.get("tenant_id") != log.tenant_id or ev.payload.get("session_id") != log.session_id:
                    foreign.append(ev.event_id)
        return AuditReport(log.verify_chain(), n, tuple(bad), tuple(foreign))

    # ========================================================== introspection
    def tool_manifest(self, session: Optional[Session] = None) -> list[dict[str, Any]]:
        """The manifest the planner may use. With a session: only its pinned tools, with destination
        fields narrowed to the registered destinations (tools with none registered are omitted)."""
        if session is None:
            return self.registry.manifest()
        out = []
        dests = self.destinations(session)
        if session._pinned is None:  # a session built without open_session: no pin, as in _resolve
            entries = [(ref, self.registry.resolve(ref), None) for ref in self.registry.refs()]
        else:
            entries = [(ref, spec, h) for ref, (spec, h) in sorted(session._pinned.items())]
        for ref, spec, h in entries:
            if h is not None:
                try:
                    current = self.registry.resolve(ref)
                except (UnknownToolError, ToolRefError):
                    continue
                if current is not spec or spec.contract_hash != h:
                    continue
            m = spec.manifest()
            paths = [path for path, role in spec.argument_roles.items() if role == "destination"]
            if paths:
                narrowed = constrain_destinations(m["arguments"], paths, dests)
                if narrowed is None:
                    continue
                m["arguments"] = narrowed
            out.append(m)
        return out

    def receipts(self, session: Session, branch_id: Optional[str] = None) -> list[ToolReceipt]:
        return [
            ToolReceipt.from_dict(ev.payload)
            for ev in session.event_log.replay(branch_id or session.branch_id)
            if ev.kind == "receipt"
        ]
