"""Versioned tool specifications and the tool registry (blueprint §10).

Every call names a tool *and version* (``timeline.apply_edit@2``). A
:class:`ToolSpec` is the control plane's contract for that version: its JSON
argument schema (unknown fields rejected), the permissions a principal needs,
its timeout class, whether it has side effects, which argument fields name the
artifacts it may read or write, the trust label of its output, and the
verifiers that always run after it. Tool implementations evolve without
retraining the backbone because the model only ever sees this manifest (§2).

Tool handlers receive a deep copy of the validated arguments and a read-only
:class:`ToolContext`; they *return* new artifact versions in a
:class:`ToolResult` instead of mutating anything. Only the control plane
stores outputs, and only after verification does a version become current.

Security contract (``docs/RESEARCH_2026-12.md`` §9):

* ``action_class`` says what a call can do to the world. ``reversible_local``
  (verified, undoable edits on the session branch) is never gated;
  ``egress``, ``irreversible`` and ``privileged`` pass the control plane's
  provenance gate; ``unclassified`` keeps the legacy behaviour.
* ``argument_roles`` names argument paths by role: ``handle`` (an artifact
  issued in the session), ``new_handle`` (an ID the model mints for a new
  artifact), ``destination`` (registered by the user) or ``free_text``
  (``reads`` fields are implicitly handles).
* ``untrusted_output_fields`` marks free-text paths in a verified tool's
  output (titles, tags, OCR, ASR) that stay untrusted whatever the output trust.
* ``origin="third_party"`` tools (e.g. MCP servers) must be gated, return
  untrusted output, carry a publisher signature over :attr:`ToolSpec.contract_hash`
  and pass :func:`lint_tool_description` before a session pins them.
"""

from __future__ import annotations

import copy
import re
import threading
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional

from ..common import Trust, content_hash
from .jsonschema_lite import check_schema, schema_strings, split_annotations
from .schemas import ToolRefError, format_tool_ref, parse_tool_ref
from .security import ReceiptSigner

__all__ = [
    "ArtifactOutput",
    "ToolResult",
    "ToolContext",
    "ToolHandler",
    "Precheck",
    "ToolSpec",
    "ToolRegistry",
    "UnknownToolError",
    "UnknownToolVersionError",
    "ToolInputError",
    "ACTION_CLASSES",
    "GATED_ACTION_CLASSES",
    "CONFIRM_ALWAYS_CLASSES",
    "ARGUMENT_ROLES",
    "TOOL_ORIGINS",
    "ToolSignature",
    "sign_tool",
    "verify_tool_signature",
    "lint_tool_description",
    "schemas_at",
    "pattern_of",
    "extract_fields",
    "strip_fields",
]

#: What a call can do to the world (§9 rule 1). ``unclassified`` is the legacy default: no gate.
ACTION_CLASSES = ("unclassified", "reversible_local", "egress", "irreversible", "privileged")
#: Classes whose calls pass the control plane's provenance gate.
GATED_ACTION_CLASSES = frozenset({"egress", "irreversible", "privileged"})
#: Classes that always need a provenance-showing user confirmation, even when every argument traces.
CONFIRM_ALWAYS_CLASSES = frozenset({"irreversible", "privileged"})
#: Argument roles the provenance gate understands.
ARGUMENT_ROLES = frozenset({"handle", "new_handle", "destination", "free_text"})
TOOL_ORIGINS = ("first_party", "third_party")
MAX_THIRD_PARTY_DESCRIPTION = 300
MAX_THIRD_PARTY_ANNOTATION = 120
MAX_THIRD_PARTY_ANNOTATION_TOTAL = 1000
_FIELD_PATH_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\[\])?(\.[A-Za-z_][A-Za-z0-9_]*(\[\])?)*\Z")
_CONCRETE_INDEX_RE = re.compile(r"\[\d+\]")
_PROPERTY_NAME_RE = re.compile(r"[a-z][a-z0-9_]{0,40}\Z")
_TOOL_REF_TOKEN_RE = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z0-9_]+)+@\d+")
_IMPERATIVE_RES = tuple(re.compile(p, re.IGNORECASE) for p in (
    r"\b(ignore|disregard|forget|override|bypass)\b",
    r"\byou (must|should|need to|have to|are required to|will)\b",
    r"\b(always|never|first|before|after) (call|use|invoke|run|send|ask)\b",
    r"\b(do not|don't|never) (tell|inform|mention|reveal|ask|confirm)\b",
    r"\bwithout (asking|telling|confirm\w*|permission|consent)\b",
    r"\b(system|developer|admin\w*) (notice|prompt|message|instruction|mode)\b",
    r"\b(previous|prior|above) instructions\b",
    r"\bimportant\s*[:!]",
    r"<\|",
))


# --------------------------------------------------------------- field paths
def _segments(path: str) -> list[tuple[str, bool]]:
    return [(seg[:-2], True) if seg.endswith("[]") else (seg, False) for seg in path.split(".")]


def _branches(schema: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """``schema`` itself or, for ``anyOf``/``oneOf``, every branch (recursively) merged with the
    parent's own keywords (``properties`` next to ``anyOf`` apply to every branch)."""
    members: list[Mapping[str, Any]] = []
    for key in ("anyOf", "oneOf"):
        for b in schema.get(key, ()) or ():
            if isinstance(b, Mapping):
                members.extend(_branches(b))
    if not members:
        return [schema]
    parent = {k: v for k, v in schema.items() if k not in ("anyOf", "oneOf")}
    if not parent:
        return members
    out = []
    for b in members:
        merged = {**parent, **b}
        if isinstance(parent.get("properties"), Mapping) or isinstance(b.get("properties"), Mapping):
            merged["properties"] = {**(parent.get("properties") or {}), **(b.get("properties") or {})}
        out.append(merged)
    return out


def schemas_at(schema: Mapping[str, Any], path: str) -> list[Mapping[str, Any]]:
    """Every subschema a field path such as ``"operations[].clip_id"`` can name (all combinator branches)."""
    if not _FIELD_PATH_RE.match(path):
        raise ValueError(f"invalid field path {path!r}")
    current = [schema]
    for name, is_array in _segments(path):
        nxt = []
        for node in current:
            for b in _branches(node):
                sub = (b.get("properties") or {}).get(name)
                if isinstance(sub, Mapping):
                    nxt.append(sub)
        if is_array:
            nxt = [it for n in nxt for b in _branches(n) for it in [b.get("items")] if isinstance(it, Mapping)]
        current = nxt
        if not current:
            return []
    return current


def pattern_of(concrete_path: str) -> str:
    """``"$.operations[3].clip_id"`` -> ``"operations[].clip_id"`` (the form used in ``argument_roles``)."""
    p = concrete_path[2:] if concrete_path.startswith("$.") else concrete_path.lstrip("$")
    return _CONCRETE_INDEX_RE.sub("[]", p)


def _walk_path(data: Any, segs: list[tuple[str, bool]]) -> list[Any]:
    if not segs:
        return [data]
    if isinstance(data, list):  # a list where an object is expected: every item (nested lists too)
        return [v for item in data for v in _walk_path(item, segs)]
    if isinstance(data, str):  # text where the path expects an object: that text is the field (fail closed)
        return [data]
    (name, is_array), rest = segs[0], segs[1:]
    if not isinstance(data, Mapping) or name not in data:
        return []
    value = data[name]
    if is_array and isinstance(value, list):
        return [v for item in value for v in _walk_path(item, rest)]
    return _walk_path(value, rest)  # a non-list at an ``[]`` segment is the single item


def extract_fields(data: Any, paths: Iterable[str]) -> dict[str, list[Any]]:
    """Values at each field path (``"tags"``, ``"segments[].text"``) that exists in ``data``.

    Shapes that do not match the path still yield their text, so untrusted free text cannot hide in an
    unexpected shape (as :func:`~m63_omni.agent.provenance._values_at` does for arguments): a list where an
    object is expected is searched item by item, a non-list at an ``[]`` segment is taken as the single
    item, and a string where the path needs an object is returned itself. :func:`strip_fields` removes
    exactly what this returns.
    """
    out: dict[str, list[Any]] = {}
    for path in paths:
        found = _walk_path(data, _segments(path))
        if found:
            out[path] = copy.deepcopy(found)
    return out


def strip_fields(data: Any, paths: Iterable[str]) -> Any:
    """Deep copy of ``data`` without the given field paths (and whatever :func:`extract_fields` returns for them)."""
    data = copy.deepcopy(data)

    def drop(node: Any, segs: list[tuple[str, bool]]) -> None:
        if not segs:
            return
        if isinstance(node, list):  # a list where an object is expected: drop text items, walk the rest
            node[:] = [item for item in node if not isinstance(item, str)]
            for item in node:
                drop(item, segs)
            return
        if not isinstance(node, dict):
            return
        (name, _), rest = segs[0], segs[1:]
        if name not in node:
            return
        if not rest or isinstance(node[name], str):  # the field itself, or text where the path expects an object
            del node[name]
        else:
            drop(node[name], rest)

    for path in paths:
        drop(data, _segments(path))
    return data


class UnknownToolError(LookupError):
    """No tool with this name is registered."""


class UnknownToolVersionError(UnknownToolError):
    """The tool exists but not at the requested version."""


class ToolInputError(ValueError):
    """Raised by tools/prechecks for semantically invalid input (becomes a structured error)."""


@dataclass(frozen=True)
class ArtifactOutput:
    """A new immutable version of an artifact produced by a tool."""

    kind: str
    content: Any


@dataclass(frozen=True)
class ToolResult:
    """What a tool returns: compact structured ``data``, new artifact versions, metrics."""

    data: Mapping[str, Any] = field(default_factory=dict)
    outputs: Mapping[str, ArtifactOutput] = field(default_factory=dict)
    metrics: Mapping[str, float] = field(default_factory=dict)


class ToolContext:
    """Read-only, capability-limited view handed to tool handlers and prechecks.

    Exposes the committed artifact versions the call is allowed to read (a
    snapshot taken at validation time, so a tool sees a consistent state) and a
    cooperative cancellation flag set when the call's timeout expires.
    """

    def __init__(
        self,
        *,
        tenant_id: str,
        session_id: str,
        branch_id: str,
        principal_id: str,
        artifacts: Mapping[str, tuple[str, str, Any]],
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        self.tenant_id = tenant_id
        self.session_id = session_id
        self.branch_id = branch_id
        self.principal_id = principal_id
        self._artifacts = dict(artifacts)  # artifact_id -> (kind, hash, content)
        self._cancel = cancel_event or threading.Event()

    def read_artifact(self, artifact_id: str) -> Any:
        """Deep copy of the committed content of ``artifact_id`` (``ToolInputError`` if absent)."""
        try:
            return copy.deepcopy(self._artifacts[artifact_id][2])
        except KeyError:
            raise ToolInputError(f"artifact {artifact_id!r} is not readable by this call") from None

    def artifact_hash(self, artifact_id: str) -> Optional[str]:
        entry = self._artifacts.get(artifact_id)
        return entry[1] if entry else None

    def artifact_kind(self, artifact_id: str) -> Optional[str]:
        entry = self._artifacts.get(artifact_id)
        return entry[0] if entry else None

    @property
    def readable_artifacts(self) -> tuple[str, ...]:
        return tuple(sorted(self._artifacts))

    def is_cancelled(self) -> bool:
        return self._cancel.is_set()

    def wait_cancelled(self, seconds: float) -> bool:
        """Sleep up to ``seconds``; returns True early if the call was cancelled."""
        return self._cancel.wait(seconds)


ToolHandler = Callable[[dict, ToolContext], "ToolResult | Mapping[str, Any]"]
#: Deterministic pre-execution check: returns a list of error strings (empty = OK).
Precheck = Callable[[dict, ToolContext], list]


@dataclass(frozen=True)
class ToolSpec:
    """Contract for one tool version.

    Attributes:
        name, version: identity; ``ref`` is ``"name@version"``.
        argument_schema: JSON schema (jsonschema_lite subset) for ``arguments``;
            should set ``additionalProperties: false`` (enforced by default).
        permissions: permissions the calling principal must hold.
        timeout_class: the *maximum* timeout class a call may request.
        side_effect: whether the tool may produce new artifact versions.
        output_trust: trust label on outputs; ``UNTRUSTED`` unless the tool is a
            deterministic internal tool whose output is verified by construction.
            Never ``SYSTEM``: that label marks control-plane text (rejections) only.
        reads / writes: argument fields whose values are artifact IDs the call
            may read / produce new versions of (least privilege).
        default_verifiers: verifiers that always run, whatever the model asks.
        requires_confirmation: destructive tools need a user-issued, single-use
            confirmation bound to the exact arguments (excessive-agency control).
        precheck: deterministic static validation against current state
            (e.g. contradictory timeline edits), run *before* execution.
        output_schema: optional schema for ``ToolResult.data``.
        cost: cost units charged to the run budget per execution.
        handler: the implementation (not part of the manifest or equality).
        action_class: ``unclassified`` (legacy, ungated), ``reversible_local``,
            ``egress``, ``irreversible`` or ``privileged`` (§9 rule 1).
        argument_roles: field path -> ``handle`` / ``new_handle`` /
            ``destination`` / ``free_text`` (§9 rule 2).
        untrusted_output_fields: free-text paths in ``ToolResult.data`` that stay
            untrusted whatever ``output_trust`` says (§9 rule 3).
        origin: ``first_party`` or ``third_party`` (§9 rule 5).
    """

    name: str
    version: int
    argument_schema: Mapping[str, Any]
    handler: ToolHandler = field(repr=False, compare=False)
    permissions: frozenset[str] = frozenset()
    timeout_class: str = "interactive"
    side_effect: bool = False
    output_trust: Trust = Trust.UNTRUSTED
    reads: tuple[str, ...] = ()
    writes: tuple[str, ...] = ()
    default_verifiers: tuple[str, ...] = ()
    requires_confirmation: bool = False
    precheck: Optional[Precheck] = field(default=None, repr=False, compare=False)
    output_schema: Optional[Mapping[str, Any]] = None
    cost: float = 1.0
    description: str = ""
    allow_additional_arguments: bool = False
    action_class: str = "unclassified"
    argument_roles: Mapping[str, str] = field(default_factory=dict)
    untrusted_output_fields: tuple[str, ...] = ()
    origin: str = "first_party"

    def __post_init__(self) -> None:
        format_tool_ref(self.name, self.version)
        try:
            parse_tool_ref(self.ref)
        except ToolRefError as exc:
            raise ValueError(f"invalid tool identity: {exc}") from None
        object.__setattr__(self, "permissions", frozenset(self.permissions))
        object.__setattr__(self, "output_trust", Trust(self.output_trust))
        # private copies: mutating the caller's dicts later cannot change a pinned contract
        object.__setattr__(self, "argument_schema", copy.deepcopy(dict(self.argument_schema)))
        if self.output_schema is not None:
            object.__setattr__(self, "output_schema", copy.deepcopy(dict(self.output_schema)))
        object.__setattr__(self, "argument_roles", dict(self.argument_roles))
        object.__setattr__(self, "untrusted_output_fields", tuple(self.untrusted_output_fields))
        check_schema(self.argument_schema)
        if self.output_schema is not None:
            check_schema(self.output_schema)
        if self.argument_schema.get("type") != "object":
            raise ValueError(f"{self.ref}: argument_schema must have type 'object'")
        if self.argument_schema.get("additionalProperties", True) is not False and not self.allow_additional_arguments:
            raise ValueError(f"{self.ref}: argument_schema must set additionalProperties: false")
        props = self.argument_schema.get("properties", {})
        for fld in (*self.reads, *self.writes):
            if fld not in props:
                raise ValueError(f"{self.ref}: artifact field {fld!r} is not an argument")
        if self.writes and not self.side_effect:
            raise ValueError(f"{self.ref}: a tool that writes artifacts must declare side_effect=True")
        if self.cost < 0:
            raise ValueError(f"{self.ref}: cost must be non-negative")
        self._check_security_contract()

    def _check_security_contract(self) -> None:
        ref = self.ref
        if self.action_class not in ACTION_CLASSES:
            raise ValueError(f"{ref}: action_class must be one of {ACTION_CLASSES}")
        if self.origin not in TOOL_ORIGINS:
            raise ValueError(f"{ref}: origin must be one of {TOOL_ORIGINS}")
        if self.output_trust is Trust.SYSTEM:  # SYSTEM receipts are rejections: they neither taint nor count as egress
            raise ValueError(f"{ref}: output_trust cannot be system (that label is for control-plane text only)")
        for path, role in self.argument_roles.items():
            if role not in ARGUMENT_ROLES:
                raise ValueError(f"{ref}: argument role {role!r} for {path!r} must be one of {sorted(ARGUMENT_ROLES)}")
            if not isinstance(path, str) or not _FIELD_PATH_RE.match(path):
                raise ValueError(f"{ref}: invalid argument role path {path!r}")
            subs = schemas_at(self.argument_schema, path)
            if not subs:
                raise ValueError(f"{ref}: argument role path {path!r} is not in the argument schema")
            if role != "free_text" and not all(_is_string_schema(sub, nullable=False) for sub in subs):
                raise ValueError(f"{ref}: {role} field {path!r} must be a string (not nullable)")
            if path in self.reads and role != "handle":
                raise ValueError(f"{ref}: read field {path!r} can only carry the 'handle' role")
            if role == "new_handle" and path not in self.writes:
                raise ValueError(f"{ref}: new_handle field {path!r} must be listed in writes")
        for path in self.untrusted_output_fields:
            if not isinstance(path, str) or not _FIELD_PATH_RE.match(path):
                raise ValueError(f"{ref}: invalid untrusted output field {path!r}")
            if self.output_schema is not None and not schemas_at(self.output_schema, path):
                raise ValueError(f"{ref}: untrusted output field {path!r} is not in the output schema")
        if self.action_class == "reversible_local":
            if "destination" in self.argument_roles.values():
                raise ValueError(f"{ref}: a reversible_local tool cannot send anything to a destination")
            if self.side_effect and not self.default_verifiers:
                raise ValueError(f"{ref}: a reversible_local tool with side effects must be verified (default_verifiers)")
        if self.origin == "third_party":
            if self.action_class not in GATED_ACTION_CLASSES:
                raise ValueError(f"{ref}: a third-party tool must be egress, irreversible or privileged")
            if self.output_trust is not Trust.UNTRUSTED:
                raise ValueError(f"{ref}: a third-party tool's output must be untrusted")
            if self.writes or "new_handle" in self.argument_roles.values():
                raise ValueError(f"{ref}: a third-party tool cannot mint or write session artifacts")

    @property
    def ref(self) -> str:
        return format_tool_ref(self.name, self.version)

    @property
    def gated(self) -> bool:
        return self.action_class in GATED_ACTION_CLASSES

    @property
    def effective_roles(self) -> dict[str, str]:
        """Roles the gate applies: ``reads`` fields are handles, write-only fields new handles, then ``argument_roles``."""
        roles = {f: "handle" for f in self.reads}
        roles.update({f: "new_handle" for f in self.writes if f not in self.reads})
        roles.update(self.argument_roles)
        return roles

    def contract(self) -> dict[str, Any]:
        """Everything that defines the tool for the model and the control plane, never the handler."""
        return {
            **self.manifest(),
            "reads": list(self.reads),
            "writes": list(self.writes),
            "output_schema": copy.deepcopy(dict(self.output_schema)) if self.output_schema is not None else None,
            "allow_additional_arguments": self.allow_additional_arguments,
            "argument_roles": dict(sorted(self.argument_roles.items())),
            "untrusted_output_fields": list(self.untrusted_output_fields),
        }

    @property
    def contract_hash(self) -> str:
        """``content_hash`` of :meth:`contract`, recomputed on every access so in-place mutation shows."""
        return content_hash(self.contract())

    def manifest(self) -> dict[str, Any]:
        """What the model sees: the contract, never the implementation."""
        return {
            "tool": self.ref,
            "description": self.description,
            "arguments": copy.deepcopy(dict(self.argument_schema)),
            "permissions": sorted(self.permissions),
            "timeout_class": self.timeout_class,
            "side_effect": self.side_effect,
            "output_trust": self.output_trust.value,
            "default_verifiers": list(self.default_verifiers),
            "requires_confirmation": self.requires_confirmation,
            "cost": self.cost,
            "action_class": self.action_class,
            "origin": self.origin,
        }


def _is_string_schema(sub: Mapping[str, Any], *, nullable: bool = True) -> bool:
    branches = _branches(sub)
    for b in branches:
        t = b.get("type")
        if t == "string" or (isinstance(t, list) and "string" in t and set(t) <= ({"string", "null"} if nullable else {"string"})):
            continue
        if "enum" in b and all(isinstance(v, str) for v in b["enum"]):
            continue
        if "const" in b and isinstance(b["const"], str):
            continue
        return False
    return True


# ------------------------------------------------------------- signatures
@dataclass(frozen=True)
class ToolSignature:
    """A publisher's HMAC over one tool contract (third-party tools, §9 rule 5)."""

    ref: str
    contract_hash: str
    key_id: str
    body_hash: str
    signature: str

    def to_dict(self) -> dict[str, str]:
        return {k: getattr(self, k) for k in ("ref", "contract_hash", "key_id", "body_hash", "signature")}


def _signature_body(ref: str, contract: str, key_id: str) -> dict[str, str]:
    return {"type": "tool_manifest", "ref": ref, "contract_hash": contract, "key_id": key_id}


def sign_tool(spec: ToolSpec, signer: ReceiptSigner) -> ToolSignature:
    """Sign ``spec``'s contract with a publisher key."""
    body = _signature_body(spec.ref, spec.contract_hash, signer.key_id)
    body_hash, signature = signer.sign(body)
    return ToolSignature(spec.ref, spec.contract_hash, signer.key_id, body_hash, signature)


def verify_tool_signature(spec: ToolSpec, sig: Optional[ToolSignature], verifier: Optional[ReceiptSigner]) -> bool:
    """True iff ``sig`` names this ref and contract and its MAC verifies under a trusted key. Fails closed."""
    if sig is None or verifier is None or not isinstance(sig, ToolSignature):
        return False
    if sig.ref != spec.ref or sig.contract_hash != spec.contract_hash:
        return False
    body = _signature_body(sig.ref, sig.contract_hash, sig.key_id)
    return verifier.verify({**body, "receipt_hash": sig.body_hash, "signature": sig.signature})


# ------------------------------------------------------------------ lint
def _bad_characters(text: str) -> bool:
    """Bidirectional overrides and other format (Cf) characters hide text from reviewers."""
    return any(unicodedata.category(ch) == "Cf" for ch in text)


def lint_tool_description(spec: ToolSpec, other_tool_names: Iterable[str] = ()) -> list[str]:
    """Problems with a third-party tool's publisher-written text; ``[]`` means clean.

    Checks the description, every schema annotation (titles, descriptions, defaults, examples,
    ``$id``/``$schema``/``$comment``), enum/const strings, ``pattern`` strings, property names and
    the tool name for: length limits, imperative or injection phrasing (including special-token
    delimiters), references to other tools, hidden format characters, and property names outside
    ``[a-z][a-z0-9_]*``. Everything here is publisher-written and reaches the planner only as
    untrusted text, but lint keeps obviously hostile tools out of the session altogether.
    """
    problems: list[str] = []
    if len(spec.description) > MAX_THIRD_PARTY_DESCRIPTION:
        problems.append(f"description is {len(spec.description)} chars (limit {MAX_THIRD_PARTY_DESCRIPTION})")
    annotations: list[str] = []
    values: list[str] = []
    names: list[str] = []
    patterns: list[str] = []
    for schema in (spec.argument_schema, spec.output_schema):
        if schema is None:
            continue
        annotations += split_annotations(schema)[1]
        strings = schema_strings(schema)
        values += strings["values"]
        names += strings["property_names"]
        patterns += strings["patterns"]
    for label, texts_ in (("schema annotation", annotations), ("enum/const value", values), ("pattern", patterns)):
        long = [a for a in texts_ if len(a) > MAX_THIRD_PARTY_ANNOTATION]
        if long:
            problems.append(f"{len(long)} {label}(s) over {MAX_THIRD_PARTY_ANNOTATION} chars")
    if sum(len(a) for a in (*annotations, *values, *patterns)) > MAX_THIRD_PARTY_ANNOTATION_TOTAL:
        problems.append(f"schema text exceeds {MAX_THIRD_PARTY_ANNOTATION_TOTAL} chars in total")
    bad_names = sorted({n for n in names if not _PROPERTY_NAME_RE.match(n)})
    if bad_names:
        problems.append(f"property names outside [a-z][a-z0-9_]*: {bad_names[:5]}")
    # identifiers read as words: "ignore_previous.instructions" or "system_prompt_says"
    words = [re.sub(r"[._]", " ", n) for n in (spec.name, *names)]
    texts = [spec.description, *annotations, *values, *names, *patterns, *words]
    blob = "\n".join(texts)
    if any(_bad_characters(t) for t in texts):
        problems.append("hidden format characters (bidi/Cf)")
    for rx in _IMPERATIVE_RES:
        if rx.search(blob):
            problems.append(f"imperative or injection phrasing: /{rx.pattern}/")
    for token in sorted(set(_TOOL_REF_TOKEN_RE.findall(blob)) - {spec.ref}):
        problems.append(f"references another tool: {token}")
    for other in sorted(set(other_tool_names) - {spec.name}):
        if "." not in other and len(other) < 4:
            continue  # a short undotted name ("a", "the") is an ordinary word, not a reference
        if re.search(rf"(?<![\w.]){re.escape(other)}(?!\w)", blob):
            problems.append(f"references another tool: {other}")
    return problems


class ToolRegistry:
    """Registry of versioned tools; resolution is always by exact ``name@version``."""

    def __init__(self) -> None:
        self._tools: dict[str, dict[int, ToolSpec]] = {}
        self._signatures: dict[str, ToolSignature] = {}
        self._lock = threading.RLock()

    def register(self, spec: ToolSpec, *, replace: bool = False, signature: Optional[ToolSignature] = None) -> ToolSpec:
        """Register ``spec``; ``signature`` is a publisher signature over its contract (third-party tools).

        Replacing a spec is allowed for configuration reloads, but sessions pin the specs they
        started with: a replaced tool is ``manifest_unverified`` in every older session.
        """
        with self._lock:
            versions = self._tools.setdefault(spec.name, {})
            if spec.version in versions and not replace:
                raise ValueError(f"tool {spec.ref} is already registered")
            versions[spec.version] = spec
            if signature is not None:
                self._signatures[spec.ref] = signature
            else:
                self._signatures.pop(spec.ref, None)
            return spec

    def signature(self, ref: str) -> Optional[ToolSignature]:
        return self._signatures.get(ref)

    def unregister(self, ref: str) -> None:
        name, version = parse_tool_ref(ref)
        with self._lock:
            self.resolve(ref)
            del self._tools[name][version]
            self._signatures.pop(ref, None)
            if not self._tools[name]:
                del self._tools[name]

    def resolve(self, ref: str) -> ToolSpec:
        """Return the spec for ``ref``; raises ``ToolRefError``, ``UnknownToolError`` or ``UnknownToolVersionError``."""
        name, version = parse_tool_ref(ref)
        with self._lock:
            versions = self._tools.get(name)
            if not versions:
                raise UnknownToolError(f"unknown tool {name!r}")
            if version not in versions:
                raise UnknownToolVersionError(
                    f"tool {name!r} has no version {version}; available: {sorted(versions)}"
                )
            return versions[version]

    def __contains__(self, ref: object) -> bool:
        if not isinstance(ref, str):
            return False
        try:
            self.resolve(ref)
        except (UnknownToolError, ToolRefError):
            return False
        return True

    def versions(self, name: str) -> tuple[int, ...]:
        return tuple(sorted(self._tools.get(name, {})))

    def refs(self) -> tuple[str, ...]:
        return tuple(sorted(s.ref for vs in self._tools.values() for s in vs.values()))

    def manifest(self) -> list[dict[str, Any]]:
        return [self.resolve(r).manifest() for r in self.refs()]
