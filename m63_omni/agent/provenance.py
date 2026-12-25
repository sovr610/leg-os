"""Argument provenance for the control plane's security gate (``docs/RESEARCH_2026-12.md`` §9).

A model that reads untrusted media, transcripts or tool output can be steered by
instructions hidden in them, and an always-obey planner will copy those
instructions into tool calls. The control plane therefore asks, for every
argument of an ``egress``, ``irreversible`` or ``privileged`` call, *where the
value came from*:

* a ``handle`` must be an artifact this session issued (an artifact head);
* a ``destination`` must be one the user registered;
* a value the first-party schema fixes (``const`` or a one-member ``enum``, in
  every branch) is set by the system;
* a number must be one the user wrote, sign included;
* a new ID the model mints (``new_handle``) must be a phrase the user wrote, in
  canonical ``lower_snake`` form;
* any other text must be **copied from the user**: the raw string must be one
  user message, registered destination or delegated document, abridged to at
  most :data:`MAX_PIECES` word-aligned verbatim pieces kept in their original
  order (the first letter may change case). Nothing is normalised before this
  comparison, so whitespace, letter case, Unicode forms, punctuation, invisible
  characters and numbers are exactly what the user typed. Earlier versions
  checked only that the *words* were the user's; review showed that every
  normalisation (case, spacing, compatibility forms, punctuation choice, inserted
  function words) is a channel, so the rule is now an allowlist of the user's
  own strings.

Separately, any word n-gram that a value shares with the UNTRUSTED corpus (tool
output, untrusted artifacts and their keys, third-party tool text) and not with
the USER corpus is flagged ``untrusted_overlap`` with every source that supplied
it. Booleans never trace on a gated tool. Object keys a schema does not declare are
judged like text and a container at a free-form schema position as its JSON
text; both get placeholder paths (``$.meta.<key#0>``) so key text never reaches a
report or a control-plane message. A flagged argument needs a user confirmation
that *shows* this report (:class:`ProvenanceReport`); a plain confirmation of the
arguments is not enough, and the confirmation is bound to the exact artifact
versions the report showed.

What no rule over strings can stop is a covert channel in *which* of the user's
own words are kept (which pieces, which array items repeat them); that residual
is documented in ``docs/RESEARCH_2026-12.md`` §9.

The module is pure Python and deterministic: the same log and arguments always
give the same report.
"""

from __future__ import annotations

import copy
import json
import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence

from ..common import content_hash
from .jsonschema_lite import validate
from .tools import CONFIRM_ALWAYS_CLASSES, GATED_ACTION_CLASSES, pattern_of

__all__ = [
    "N_MAX",
    "MAX_PIECES",
    "MAX_GRAM_TOKENS",
    "MAX_SCAN_CHARS",
    "ScanBudget",
    "tokens",
    "numbers",
    "text_of",
    "TextCorpus",
    "ArgumentProvenance",
    "ProvenanceReport",
    "iter_leaves",
    "assess_arguments",
    "scrub_echoes",
    "scrub_strings",
    "untrusted_strings",
    "constrain_destinations",
]

TOKEN_RE = re.compile(r"\w+", re.UNICODE)
N_MAX = 4
#: A gated text value may abridge one user source to at most this many verbatim pieces.
MAX_PIECES = 3
#: Untraced values longer than this many tokens are not scanned n-gram by n-gram (flagged ``too_long``;
#: their untrusted sources are every untrusted source sharing a token with them).
MAX_GRAM_TOKENS = 256
#: Characters of corpus text one call's assessment may search, shared by all its leaves (a few tenths of a second of
#: substring search). Once spent, the remaining untraced leaves are flagged ``too_long`` (fail closed).
MAX_SCAN_CHARS = 16_000_000
#: Longer numeric literals are ignored: JSON integers are capped at about 4,300 digits.
MAX_NUMBER_DIGITS = 4_400
#: The exact (non-greedy) abridgement search runs only for values with at most this many word boundaries.
MAX_EXACT_BOUNDS = 64
#: Per-source cap on indexed text; well above the control plane's output limits. A longer source
#: marks its corpus ``truncated`` and every gated free-text value is then flagged (fail closed).
MAX_SOURCE_CHARS = 16_000_000
MAX_EXCERPT = 80
_DASHES = "\u2010\u2011\u2012\u2013\u2014\u2015\u2212\ufe58\ufe63\uff0d"  # plus ASCII "-" (last in the class)
_GROUP_SEPARATORS = ",\u00a0\u2009\u202f"  # 1,000 / 1 000 with a no-break or thin space (not a plain space)
_NUMBER_RE = re.compile(
    rf"(?<![\w.])([+{_DASHES}-]?)(\d{{1,3}}(?:[{_GROUP_SEPARATORS}]\d{{3}})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"(?![\w]|\.\d)")
_HANDLE_RE = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*")
#: Scripts written without spaces between words: every character is a word boundary.
_PER_CHAR_RANGES = ((0x0E00, 0x0EFF), (0x1000, 0x109F), (0x1780, 0x17FF), (0x3040, 0x30FF), (0x3400, 0x4DBF),
                    (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0xFF66, 0xFF9F), (0x20000, 0x2FA1F))
_PER_CHAR_RE = re.compile("[" + "".join(f"{chr(a)}-{chr(b)}" for a, b in _PER_CHAR_RANGES) + "]")
_INVISIBLE_MARKS = frozenset({0x034F, *range(0xFE00, 0xFE10), *range(0xE0100, 0xE01F0), *range(0x180B, 0x1810)})


# ------------------------------------------------------------------ text
def normalise(text: str) -> str:
    """NFKC, then drop format (Cf) characters such as zero-width joiners and bidi overrides.

    Used for n-gram matching (where folding is the conservative direction), never for deciding
    that a value is the user's.
    """
    return "".join(ch for ch in unicodedata.normalize("NFKC", text) if unicodedata.category(ch) != "Cf")


def tokens(text: str) -> list[str]:
    """Case-folded word tokens; in scripts written without spaces (Han, kana, Thai...) every character
    is a token of its own, so a phrase inside an unspaced run can still be matched."""
    return [t.casefold() for t in TOKEN_RE.findall(_PER_CHAR_RE.sub(r" \g<0> ", normalise(text)))]


def numbers(text: str) -> list[Fraction]:
    """Signed numeric literals written as words of their own, as exact values.

    ``"-500"``, ``"–500"``, ``".5"``, ``"1,000"`` and ``"５００"`` count; ``"v3"``, ``"1.5k"``, ``"10²"``
    and ``"5½"`` do not (parsed on the raw text: compatibility forms never merge with digits).
    """
    out = []
    for sign, digits in _NUMBER_RE.findall(text):
        literal = re.sub(f"[{_GROUP_SEPARATORS}]", "", digits)
        if len(literal) > MAX_NUMBER_DIGITS:
            continue  # no accepted JSON number has this many digits, and converting it is quadratic
        try:
            out.append(Fraction(Decimal(("-" if sign and sign != "+" else "") + literal)))
        except (InvalidOperation, ValueError):  # pragma: no cover - the regex only matches valid literals
            continue
    return out


def _number(value: Any) -> Optional[Fraction]:
    """The exact value of a JSON number (a float as its shortest decimal literal)."""
    try:
        return Fraction(Decimal(repr(value) if isinstance(value, float) else str(value)))
    except (InvalidOperation, ValueError, OverflowError):
        return None


def text_of(obj: Any, limit: Optional[int] = None, *, keys: bool = False, scalars: bool = False) -> str:
    """String leaves of JSON-like content joined by newlines; with ``keys=True`` also object keys and
    with ``scalars=True`` also numbers (never booleans).

    Cut at ``limit + 1`` characters so that a consumer comparing against ``limit`` sees the overflow.
    Untrusted content is read with keys: an attacker can write a sentence as a key as easily as a
    value. A delegated document is read with keys and numbers: the user vouched for all of it.
    """
    parts: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, str):
            parts.append(node)
        elif scalars and isinstance(node, (int, float)) and not isinstance(node, bool):
            try:
                parts.append(repr(node) if isinstance(node, float) else str(node))
            except ValueError:  # an int too large to render: no user could have written it either
                pass
        elif isinstance(node, Mapping):
            for k, v in node.items():
                if keys:
                    parts.append(str(k))
                walk(v)
        elif isinstance(node, (list, tuple)):
            for v in node:
                walk(v)

    walk(obj)
    return "\n".join(parts)[: (MAX_SOURCE_CHARS if limit is None else limit) + 1]


def _word_char(ch: str) -> bool:
    return ch == "_" or ch.isalnum() or unicodedata.category(ch)[0] == "M"


def _per_char(ch: str) -> bool:
    o = ord(ch)
    return any(a <= o <= b for a, b in _PER_CHAR_RANGES)


def _boundary(text: str, k: int) -> bool:
    """Whether position ``k`` of ``text`` is a word boundary (never inside a word or its marks)."""
    if k <= 0 or k >= len(text):
        return True
    a, b = text[k - 1], text[k]
    return not (_word_char(a) and _word_char(b)) or _per_char(a) or _per_char(b)


def _aligned_find(source: str, piece: str, start: int, budget: Optional["ScanBudget"] = None) -> int:
    if budget is not None:
        budget.spend(max(len(source) - start, 0) + 1)
    idx = source.find(piece, start)
    while idx != -1:
        if _boundary(source, idx) and _boundary(source, idx + len(piece)):
            return idx
        if budget is not None:
            budget.spend(max(len(source) - idx, 0) + 16)  # each misaligned occurrence costs another search
        idx = source.find(piece, idx + 1)
    return -1


def _value_bounds(value: str) -> list[int]:
    return [k for k in range(1, len(value) + 1) if _boundary(value, k)]


def _abridgement(value: str, source: str, max_pieces: int, bounds: Optional[list[int]] = None,
                 budget: Optional["ScanBudget"] = None) -> Optional[list[str]]:
    """``value`` as at most ``max_pieces`` ordered, word-aligned verbatim pieces of ``source``.

    Greedy first: each piece is the longest prefix of the rest of ``value`` that occurs word-aligned in
    ``source`` after the previous piece (binary search over ``value``'s word boundaries: if a longer
    aligned prefix occurs, every shorter aligned prefix occurs at the same place). Greedy can miss a
    split (the longest first piece may occur late), so for values with few boundaries an exact search
    over the split points follows; for a fixed split the earliest occurrence of each piece is optimal.
    Every piece must contain a word character, so whitespace or punctuation cannot be strung together.
    """
    if not value or len(value) > len(source):
        return None
    bounds = _value_bounds(value) if bounds is None else bounds
    pieces = _greedy_abridgement(value, source, max_pieces, bounds, budget)
    if pieces is None and len(bounds) <= MAX_EXACT_BOUNDS:
        pieces = _exact_abridgement(value, source, max_pieces, bounds, 0, 0, budget)
    return pieces


def _greedy_abridgement(value: str, source: str, max_pieces: int, bounds: list[int],
                        budget: Optional["ScanBudget"] = None) -> Optional[list[str]]:
    i = cursor = 0
    pieces: list[str] = []
    while i < len(value):
        if len(pieces) == max_pieces:
            return None
        cands = [k for k in bounds if k > i]
        lo, hi, best = 0, len(cands) - 1, None
        while lo <= hi:
            mid = (lo + hi) // 2
            pos = _aligned_find(source, value[i:cands[mid]], cursor, budget)
            if pos != -1:
                best, lo = (cands[mid], pos), mid + 1
            else:
                hi = mid - 1
        if best is None:
            return None
        k, pos = best
        piece = value[i:k]
        if not any(_word_char(c) for c in piece):
            return None
        pieces.append(piece)
        cursor, i = pos + len(piece), k
    return pieces


def _exact_abridgement(value: str, source: str, left: int, bounds: list[int], i: int, cursor: int,
                       budget: Optional["ScanBudget"] = None) -> Optional[list[str]]:
    if left == 0:
        return None
    for k in ([len(value)] if left == 1 else [b for b in bounds if b > i]):
        piece = value[i:k]
        if not any(_word_char(c) for c in piece):
            continue
        pos = _aligned_find(source, piece, cursor, budget)
        if pos == -1:
            continue
        if k == len(value):
            return [piece]
        rest = _exact_abridgement(value, source, left - 1, bounds, k, pos + len(piece), budget)
        if rest is not None:
            return [piece, *rest]
    return None


def _hidden(value: str) -> bool:
    return any(unicodedata.category(ch)[0] == "C" and ch not in "\t\n" or unicodedata.category(ch) in ("Zl", "Zp")
               or ord(ch) in _INVISIBLE_MARKS for ch in value)


class BudgetSpent(Exception):
    """A call's corpus-search budget ran out (see :class:`ScanBudget`)."""


class ScanBudget:
    """Characters of corpus text one call's assessment may search, shared by all its leaves."""

    def __init__(self, chars: Optional[int] = None) -> None:
        self.remaining = MAX_SCAN_CHARS if chars is None else chars

    def spend(self, chars: int) -> None:
        self.remaining -= chars
        if self.remaining < 0:
            raise BudgetSpent()

    @property
    def spent(self) -> bool:
        return self.remaining < 0


class TextCorpus:
    """Token documents per source, searched for word n-grams; optionally indexed for tracing.

    Each source is kept as its token sequence joined by single spaces (tokens never contain
    spaces), so an n-gram is present exactly when ``" t1 t2 ... "`` is a substring: the whole text
    is searched, with no cap on n or on the number of n-grams, and a postings index prunes the
    sources searched. ``index=True`` (the USER corpus) also keeps each source's raw text for the
    verbatim rule, plus token sources and the numbers the user wrote.
    """

    def __init__(self, *, index: bool = True) -> None:
        self._index = index
        self._docs: dict[str, str] = {}
        self._order: dict[str, int] = {}
        self._postings: dict[str, set[str]] = {}  # token -> sources containing it
        self._raw: dict[str, str] = {}
        self._tokens: dict[str, str] = {}
        self._numbers: dict[Fraction, str] = {}
        self.truncated = False

    def add(self, source: str, text: str) -> None:
        if len(text) > MAX_SOURCE_CHARS:
            text, self.truncated = text[:MAX_SOURCE_CHARS], True
        toks = tokens(text)
        if not toks and not self._index:
            return
        self._docs[source] = self._docs.get(source, " ") + " ".join(toks) + " "
        self._order.setdefault(source, len(self._order))
        for t in set(toks):
            self._postings.setdefault(t, set()).add(source)
        if not self._index:
            return
        self._raw[source] = self._raw[source] + "\n" + text if source in self._raw else text
        for t in toks:
            self._tokens.setdefault(t, source)
        for n in numbers(text):
            self._numbers.setdefault(n, source)

    def remove(self, source: str) -> None:
        """Drop a source's document (unindexed corpora only: indexes are not reference-counted)."""
        if self._index:
            raise ValueError("cannot remove a source from an indexed corpus")
        doc = self._docs.pop(source, None)
        self._order.pop(source, None)
        for t in set(doc.split()) if doc else ():
            holders = self._postings.get(t)
            if holders is not None:
                holders.discard(source)
                if not holders:
                    del self._postings[t]

    def token_source(self, token: str) -> Optional[str]:
        return self._tokens.get(token)

    def number_source(self, number: Optional[Fraction]) -> Optional[str]:
        return self._numbers.get(number) if number is not None else None

    def verbatim(self, value: str, max_pieces: int = MAX_PIECES,
                 budget: Optional["ScanBudget"] = None) -> tuple[Optional[str], list[str]]:
        """``(source, pieces)`` if ``value`` abridges one source verbatim (see :func:`_abridgement`).

        Only sources that contain every token of the value and are at least as long are tried. The search
        is charged to ``budget`` (a fresh :class:`ScanBudget` if none) and raises :class:`BudgetSpent` when
        it runs out.
        """
        budget = budget if budget is not None else ScanBudget()
        toks = tokens(value)
        if not value or any(t not in self._tokens for t in toks):
            return None, []  # quick reject: some word the user never wrote
        variants = [value]
        first = value[0].swapcase()
        if value[0].isalpha() and len(first) == 1 and first != value[0] and first.swapcase() == value[0]:
            variants.append(first + value[1:])  # "Client approved v3" for "client approved v3"; no homoglyphs
        holders = set(self._raw)
        for t in set(toks):
            holders &= self._postings.get(t, set())
        bounds = {v: _value_bounds(v) for v in variants}
        for source in sorted(holders, key=self._order.__getitem__):
            raw = self._raw[source]
            if len(raw) < len(value):
                continue
            for v in variants:
                pieces = _abridgement(v, raw, max_pieces, bounds[v], budget)
                if pieces is not None:
                    return source, pieces
        return None, []

    def sources_with_tokens(self, toks: Iterable[str]) -> set[str]:
        found: set[str] = set()
        for t in set(toks):
            found |= self._postings.get(t, set())
        return found

    def _candidates(self, gram: Sequence[str], exclude: frozenset[str] | set[str] = frozenset()) -> list[str]:
        sets = sorted((self._postings.get(t, set()) for t in set(gram)), key=len)
        if not sets or not sets[0]:
            return []
        found = set(sets[0]).intersection(*sets[1:]) - set(exclude)
        return sorted(found, key=self._order.__getitem__)

    def gram_sources(self, gram: Sequence[str], exclude: frozenset[str] | set[str] = frozenset(),
                     budget: Optional["ScanBudget"] = None) -> list[str]:
        """Every source containing the n-gram (except ``exclude``), in the order they were added."""
        needle = " " + " ".join(gram) + " "
        found = []
        for src in self._candidates(gram, exclude):
            doc = self._docs[src]
            if budget is not None:
                budget.spend(len(doc))
            if needle in doc:
                found.append(src)
        return found

    def gram_source(self, gram: Sequence[str], budget: Optional["ScanBudget"] = None) -> Optional[str]:
        needle = " " + " ".join(gram) + " "
        for src in self._candidates(gram):
            doc = self._docs[src]
            if budget is not None:
                budget.spend(len(doc))
            if needle in doc:
                return src
        return None

    def __bool__(self) -> bool:
        return bool(self._docs)

    def __len__(self) -> int:
        return len(self._docs)


# ---------------------------------------------------------------- report
@dataclass(frozen=True)
class ArgumentProvenance:
    path: str  # concrete JSON path, e.g. "$.note" or "$.items[1].id"
    role: str  # handle | new_handle | destination | free_text | value
    sources: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()
    untrusted_sources: tuple[str, ...] = ()
    excerpt: str = ""  # display only: never logged

    def to_dict(self, *, values: bool = True) -> dict[str, Any]:
        d = {"path": self.path, "role": self.role, "sources": list(self.sources), "flags": list(self.flags),
             "untrusted_sources": list(self.untrusted_sources)}
        if values:
            d["excerpt"] = self.excerpt
        return d


@dataclass(frozen=True)
class ProvenanceReport:
    """Where every argument of one exact call came from, and what makes it risky.

    ``risk`` is the set a user confirmation is checked against: a confirmation stays valid
    while the current risk is a subset of the risk the user was shown. It holds every flag, every
    untrusted source and the exact version and trust of every handle, so new untrusted overlap or
    an edit to a named artifact after the user looked invalidates the confirmation.
    """

    tool: str
    action_class: str
    args_hash: str
    tainted: bool
    arguments: tuple[ArgumentProvenance, ...] = ()
    hard_errors: tuple[tuple[str, str], ...] = ()  # (path, unissued_handle | unregistered_destination)
    class_flags: tuple[str, ...] = ()  # ("confirm_always",) for irreversible and privileged tools
    origin: str = "first_party"

    @property
    def flagged(self) -> bool:
        return bool(self.class_flags) or any(a.flags for a in self.arguments)

    @property
    def flagged_paths(self) -> list[str]:
        return [a.path for a in self.arguments if a.flags]

    @property
    def risk(self) -> frozenset[tuple[str, str]]:
        out = {("$", f) for f in self.class_flags}
        for a in self.arguments:
            out |= {(a.path, f) for f in a.flags}
            out |= {(a.path, "untrusted:" + s) for s in a.untrusted_sources}
            if a.role == "handle":
                out |= {(a.path, "binds:" + s) for s in a.sources}
        return frozenset(out)

    @property
    def report_hash(self) -> str:
        return content_hash({"tool": self.tool, "args_hash": self.args_hash, "action_class": self.action_class,
                             "risk": sorted(self.risk)})

    def to_dict(self, *, values: bool = True) -> dict[str, Any]:
        return {
            "tool": self.tool, "action_class": self.action_class, "origin": self.origin, "args_hash": self.args_hash,
            "tainted": self.tainted, "class_flags": list(self.class_flags),
            "arguments": [a.to_dict(values=values) for a in self.arguments],
            "hard_errors": [list(e) for e in self.hard_errors], "report_hash": self.report_hash,
        }

    def risk_dict(self) -> dict[str, Any]:
        """The loggable form: paths, roles, flags and sources, never argument values."""
        return self.to_dict(values=False)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ProvenanceReport":
        args = tuple(
            ArgumentProvenance(a["path"], a["role"], tuple(a.get("sources", ())), tuple(a.get("flags", ())),
                               tuple(a.get("untrusted_sources", ())), a.get("excerpt", ""))
            for a in d.get("arguments", ())
        )
        return cls(d["tool"], d["action_class"], d["args_hash"], bool(d.get("tainted", False)), args,
                   tuple(tuple(e) for e in d.get("hard_errors", ())), tuple(d.get("class_flags", ())),
                   d.get("origin", "first_party"))


# ---------------------------------------------------------------- leaves
def _merge(parent: Mapping[str, Any], branch: Mapping[str, Any]) -> dict[str, Any]:
    merged = {**parent, **branch}
    if isinstance(parent.get("properties"), Mapping) or isinstance(branch.get("properties"), Mapping):
        merged["properties"] = {**(parent.get("properties") or {}), **(branch.get("properties") or {})}
    return merged


def _branches(schema: Any) -> list[Mapping[str, Any]]:
    """``schema`` itself or, for ``anyOf``/``oneOf``, each branch merged with the parent's own keywords."""
    if not isinstance(schema, Mapping):
        return []
    members: list[Mapping[str, Any]] = []
    for key in ("anyOf", "oneOf"):
        for b in schema.get(key, ()) or ():
            members.extend(_branches(b))
    if not members:
        return [schema]
    parent = {k: v for k, v in schema.items() if k not in ("anyOf", "oneOf")}
    return [_merge(parent, b) for b in members] if parent else members


_SHAPE_KEYWORDS = ("type", "properties", "items", "prefixItems", "additionalProperties", "enum", "const")


def _free_form(schema: Any) -> bool:
    """A schema position that allows any JSON (no type, shape or value constraint)."""
    return not any(isinstance(b, Mapping) and any(k in b for k in _SHAPE_KEYWORDS) for b in _branches(schema) or [{}])


def _matches_discriminator(branch: Mapping[str, Any], value: Mapping[str, Any]) -> bool:
    for name, sub in (branch.get("properties") or {}).items():
        if isinstance(sub, Mapping) and "const" in sub and name in value and value[name] != sub["const"]:
            return False
    return True


def _object_branch(schema: Any, value: Mapping[str, Any]) -> Mapping[str, Any]:
    """The object branch(es) the validator accepts for ``value``, properties united.

    A key any accepted branch declares is walked as declared (so its role applies); with no
    accepted branch (cannot happen after validation) every branch's properties are united,
    failing towards applying roles.
    """
    branches = [b for b in _branches(schema)
                if isinstance(b.get("properties"), Mapping) or isinstance(b.get("additionalProperties"), Mapping)]
    if not branches:
        return {}
    matching = [b for b in branches if _matches_discriminator(b, value) and not validate(value, b)] or branches
    ordered = matching + [b for b in branches if all(b is not m for m in matching)]
    # a key that ANY branch declares is walked as declared (so a role on it cannot be dodged through another
    # branch's additionalProperties), under the union of every branch's subschema for it: a value one
    # branch fixes and another does not is a choice, never "fixed by the schema"
    alternatives: dict[str, list[Any]] = {}
    for b in ordered:
        for k, sub in (b.get("properties") or {}).items():
            alternatives.setdefault(k, []).append(sub)
    extras = [b["additionalProperties"] for b in ordered if isinstance(b.get("additionalProperties"), Mapping)]
    merged = {k: _union(subs) for k, subs in alternatives.items()}
    out = {**matching[0], "properties": merged}
    if extras:
        out["additionalProperties"] = _union(extras)
    return out


def _identity(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        return repr(value)


def _union(subs: list[Any]) -> Any:
    """One subschema for alternatives: itself if they are all equal, else ``anyOf`` of the distinct ones."""
    distinct: list[Any] = []
    for sub in subs:
        if all(sub != d for d in distinct):
            distinct.append(sub)
    return distinct[0] if len(distinct) == 1 else {"anyOf": distinct}


def _array_items(schema: Any, value: list) -> Mapping[str, Any]:
    """Items schema of every array branch (accepted ones first), united as ``anyOf`` when they differ, so
    each item is walked under every branch's item schema and a choice between branches stays a choice."""
    branches = [b for b in _branches(schema) if isinstance(b.get("items"), Mapping)]
    if not branches:
        return {}
    matching = [b for b in branches if not validate(value, b)] or branches
    return _union([b["items"] for b in matching + [b for b in branches if all(b is not m for m in matching)]])


def iter_leaves(arguments: Any, schema: Any, path: str = "$") -> Iterator[tuple[str, Any, Mapping[str, Any], Optional[str]]]:
    """``(path, value, subschema, kind)`` for every leaf; objects in sorted key order, arrays by index.

    ``kind`` is ``None`` for a scalar, ``"key"`` for an object key the schema does not declare
    (path ``<parent>.<key#i>``; its value follows at ``<parent>.<key#i>.<value>``) and
    ``"container"`` for an object or array at a free-form schema position (judged whole).
    Paths therefore never contain undeclared key text.
    """
    if isinstance(arguments, Mapping):
        branch = _object_branch(schema, arguments)
        props = branch.get("properties") or {}
        extra = branch.get("additionalProperties")
        undeclared = 0
        for key in sorted(arguments, key=str):
            if key in props:
                yield from _iter_child(arguments[key], props[key], f"{path}.{key}")
                continue
            slot = f"{path}.<key#{undeclared}>"
            undeclared += 1
            yield slot, key, {}, "key"
            yield from _iter_child(arguments[key], extra if isinstance(extra, Mapping) else {}, f"{slot}.<value>")
    elif isinstance(arguments, list):
        items = _array_items(schema, arguments)
        for i, item in enumerate(arguments):
            yield from _iter_child(item, items, f"{path}[{i}]")
    else:
        yield path, arguments, schema if isinstance(schema, Mapping) else {}, None


def _needs_free_form(value: Any, sub: Any) -> bool:
    """The value is only admitted by a free-form alternative: every alternative with a shape rejects it.

    Such a value is judged whole (as its JSON text); walking it under a shape it does not have would let
    empty containers and nulls carry data unseen. Roles are unaffected: they are enforced by path.
    """
    if _free_form(sub):
        return True
    shaped = [b for b in _branches(sub) if any(k in b for k in _SHAPE_KEYWORDS)]
    return bool(shaped) and len(shaped) < len(_branches(sub)) and all(validate(value, b) for b in shaped)


def _iter_child(value: Any, sub: Any, path: str):
    if isinstance(value, (Mapping, list)):
        if _needs_free_form(value, sub):
            yield path, value, {}, "container"
        else:
            yield from iter_leaves(value, sub, path)
    else:
        yield path, value, sub if isinstance(sub, Mapping) else {}, None


def _schema_fixed(value: Any, sub: Mapping[str, Any]) -> bool:
    """The schema allows exactly this one value: every branch is a ``const`` or a one-member ``enum`` of it.

    ``oneOf: [{const: a}, {const: b}]`` is a choice, not a fixed value.
    """
    branches = _branches(sub)
    if not branches:
        return False
    for b in branches:
        if "const" in b:
            fixed = b["const"]
        elif isinstance(b.get("enum"), list) and len(b["enum"]) == 1:
            fixed = b["enum"][0]
        else:
            return False
        if fixed != value or type(fixed) is not type(value):
            return False
    return True


# ---------------------------------------------------------------- assess
def _escape(value: str) -> str:
    """Display form: invisible, format, control and orphan combining characters as ``\\u{...}``."""
    out, prev_letter = [], False
    for ch in value:
        cat = unicodedata.category(ch)
        hidden = cat[0] == "C" and ch not in "\t\n" or cat in ("Zl", "Zp") or ord(ch) in _INVISIBLE_MARKS
        if hidden or (cat[0] == "M" and not prev_letter):
            out.append(f"\\u{{{ord(ch):04x}}}")
        else:
            out.append(ch)
        prev_letter = cat[0] in "LM" and not hidden
    shown = "".join(out)
    return shown if len(shown) <= MAX_EXCERPT else shown[:MAX_EXCERPT] + f"… ({len(value)} chars)"


def _excerpt(value: Any) -> str:
    if isinstance(value, str):
        return _escape(value)
    try:
        return _escape(json.dumps(value, ensure_ascii=False, sort_keys=True))
    except (TypeError, ValueError):
        return _escape(repr(value))


def _crossing_grams(pieces: Sequence[str]) -> list[tuple[str, ...]]:
    """The n-grams that span a join between two verbatim pieces (the only ones not already the user's)."""
    parts = [tokens(p) for p in pieces]
    toks = [t for part in parts for t in part]
    n = min(N_MAX, len(toks))
    joins, at = [], 0
    for part in parts[:-1]:
        at += len(part)
        joins.append(at)
    grams = {tuple(toks[s:s + n]) for b in joins for s in range(max(0, b - n + 1), min(b, len(toks) - n) + 1)
             if s < b < s + n}
    return sorted(grams)


def _text_provenance(text: str, *, user: TextCorpus, untrusted: TextCorpus, new_handle: bool = False,
                     budget: Optional[ScanBudget] = None) -> tuple[tuple[str, ...], list[str], tuple[str, ...]]:
    """``(sources, flags, untrusted_sources)`` for one string under the verbatim rule.

    Searching is charged to ``budget``; once the call's budget is spent the value is ``too_long``:
    untraced, with every untrusted source sharing a token as its sources (a superset, so a
    confirmation of it is invalidated by any new untrusted content it could overlap).
    """
    flags: list[str] = []
    toks = tokens(text)
    budget = budget if budget is not None else ScanBudget()
    try:
        if budget.spent:
            raise BudgetSpent()
        if new_handle:  # canonical lower_snake form of one phrase the user wrote
            parts = text.split("_")
            source = (user.token_source(text) or user.gram_source(parts, budget)) if _HANDLE_RE.fullmatch(text) else None
            pieces = [text] if source else []
        else:
            source, pieces = user.verbatim(text, budget=budget)
        if source is not None:
            grams = _crossing_grams(pieces) if len(pieces) > 1 else []
        elif len(toks) <= MAX_GRAM_TOKENS:
            n = min(N_MAX, len(toks))
            grams = list(dict.fromkeys(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))) if toks else []
        else:
            raise BudgetSpent()
        hits: set[str] = set()
        for gram in grams:
            if user.gram_source(gram, budget) is None:
                hits.update(untrusted.gram_sources(gram, exclude=hits, budget=budget))
    except BudgetSpent:
        source = None
        flags.append("too_long")
        hits = untrusted.sources_with_tokens(toks)
    if source is None:
        flags.insert(0, "not_from_user")
        if _hidden(text):
            flags.append("non_text_characters")  # tell the user something invisible is in there
    if hits or untrusted.truncated:
        flags.append("untrusted_overlap")
    if untrusted.truncated:
        hits.add("truncated")
    return ((source,) if source else ()), flags, tuple(sorted(hits))


def _values_at(arguments: Any, pattern: str) -> list[tuple[str, Any]]:
    """``(concrete path, value)`` for every value an ``argument_roles`` pattern names in ``arguments``.

    Shape mismatches still yield values (so the role check rejects them rather than missing them): a list
    where an object is expected is searched item by item, and a non-list at an ``[]`` segment is taken as
    the single item.
    """
    found: list[tuple[str, Any]] = [("$", arguments)]
    for seg in pattern.split("."):
        name, is_array = (seg[:-2], True) if seg.endswith("[]") else (seg, False)
        nxt: list[tuple[str, Any]] = []
        stack = list(found)
        while stack:
            path, node = stack.pop(0)
            if isinstance(node, list):
                stack[:0] = [(f"{path}[{i}]", item) for i, item in enumerate(node)]
                continue
            if not isinstance(node, Mapping) or name not in node:
                continue
            child, cpath = node[name], f"{path}.{name}"
            if is_array and isinstance(child, list):
                nxt.extend((f"{cpath}[{i}]", item) for i, item in enumerate(child))
            else:
                nxt.append((cpath, child))
        found = nxt
    return found


def assess_arguments(
    tool_ref: str,
    action_class: str,
    arguments: Mapping[str, Any],
    schema: Mapping[str, Any],
    roles: Mapping[str, str],
    *,
    heads: Mapping[str, Any],
    destinations: Mapping[str, str],
    user: TextCorpus,
    untrusted: TextCorpus,
    tainted: bool,
    args_hash: str,
    pending: Iterable[str] = (),
    origin: str = "first_party",
    budget: Optional[ScanBudget] = None,
) -> ProvenanceReport:
    """Provenance of every argument leaf of one call (see the module docstring for the rules).

    ``heads`` maps issued artifact IDs to refs with ``hash`` and ``trust`` attributes; ``pending``
    are IDs an earlier call of the same envelope will create; ``destinations`` maps registered
    destinations to the event that registered them. Handle and destination roles are enforced for
    every tool that declares them, by path (whatever branch a value validated against); the text rules
    apply to gated tools only, within one :class:`ScanBudget` per call.
    """
    gated = action_class in GATED_ACTION_CLASSES
    pending = frozenset(pending)
    budget = budget if budget is not None else ScanBudget()
    out: list[ArgumentProvenance] = []
    hard: list[tuple[str, str]] = []

    def check_role(path: str, value: Any, role: str, excerpt: str) -> None:
        if role == "handle":
            ref = heads.get(value) if isinstance(value, str) else None
            if isinstance(value, str) and value in pending:  # an earlier call of this envelope writes it
                out.append(ArgumentProvenance(path, role, (f"handle:{value}@pending",), excerpt=excerpt))
            elif ref is not None:
                binding = f"handle:{value}@{getattr(ref, 'hash', '?')}:{getattr(ref, 'trust', '?')}"
                out.append(ArgumentProvenance(path, role, (binding,), excerpt=excerpt))
            else:
                hard.append((path, "unissued_handle"))
                out.append(ArgumentProvenance(path, role, (), ("unissued_handle",), excerpt=excerpt))
        elif isinstance(value, str) and value in destinations:
            out.append(ArgumentProvenance(path, role, (f"destination:{destinations[value]}",), excerpt=excerpt))
        else:
            hard.append((path, "unregistered_destination"))
            out.append(ArgumentProvenance(path, role, (), ("unregistered_destination",), excerpt=excerpt))

    checked: set[tuple[str, str]] = set()
    for path, value, sub, kind in iter_leaves(arguments, schema):
        role = "key" if kind == "key" else ("value" if kind == "container" else roles.get(pattern_of(path), "value"))
        excerpt = _excerpt(value)
        if role in ("handle", "destination"):
            check_role(path, value, role, excerpt)
            checked.add((path, _identity(value)))
            continue
        if not gated:
            out.append(ArgumentProvenance(path, role, ("new_handle",) if role == "new_handle" else ("ungated",),
                                          excerpt=excerpt))
            continue
        if kind is None and origin == "first_party" and _schema_fixed(value, sub):
            out.append(ArgumentProvenance(path, role, ("schema",), excerpt=excerpt))
            continue
        if isinstance(value, bool):
            out.append(ArgumentProvenance(path, role, (), ("boolean_needs_confirmation",), excerpt=excerpt))
            continue
        if value is None:
            out.append(ArgumentProvenance(path, role, ("empty",), excerpt=excerpt))
            continue
        if isinstance(value, (int, float)):
            num = _number(value)
            src = user.number_source(num) if num is not None else None
            out.append(ArgumentProvenance(path, role, (src,) if src else (), () if src else ("not_from_user",),
                                          excerpt=excerpt))
            continue
        if kind == "container":
            text = json.dumps(value, ensure_ascii=False, sort_keys=True)
        else:
            text = value if isinstance(value, str) else str(value)
        if text == "":
            out.append(ArgumentProvenance(path, role, ("empty",), excerpt=excerpt))
            continue
        sources, flags, usrc = _text_provenance(text, user=user, untrusted=untrusted, new_handle=role == "new_handle",
                                                budget=budget)
        out.append(ArgumentProvenance(path, role, sources, tuple(dict.fromkeys(flags)), usrc, excerpt))
    # roles by path, independent of the walk: a handle or destination the walk reached by another route
    # (an additional property, a free-form container, another branch) is still checked
    for pattern, role in sorted(roles.items()):
        if role not in ("handle", "destination"):
            continue
        for path, value in _values_at(arguments, pattern):
            if (path, _identity(value)) not in checked:  # a list or object here fails the check: a hard error
                check_role(path, value, role, _excerpt(value))
                checked.add((path, _identity(value)))
    class_flags = ("confirm_always",) if action_class in CONFIRM_ALWAYS_CLASSES else ()
    return ProvenanceReport(tool_ref, action_class, args_hash, bool(tainted), tuple(out), tuple(hard), class_flags, origin)


# ----------------------------------------------------------------- scrub
def _echo_values(arguments: Any, schema: Any) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """``(values, keys)``: ``(path, string)`` pairs of model-supplied strings to scrub from messages.

    Paths come from :func:`iter_leaves`, so undeclared keys appear as ``<key#i>`` placeholders.
    Values shorter than 4 characters are left alone (replacing them would garble the message;
    validation messages never quote string values anyway); undeclared keys are scrubbed at any
    length, but only where they appear as a path segment.
    """
    values: list[tuple[str, str]] = []
    keys: list[tuple[str, str]] = []
    for path, value, sub, kind in iter_leaves(arguments, schema):
        if kind == "key":
            keys.append((path, value))
            if len(value) >= 4:
                values.append((path, value))
            continue
        if kind == "container":
            values.extend((path, s) for s in _string_leaves(value) if len(s) >= 4)
            continue
        if not isinstance(value, str) or len(value) < 4:
            continue
        members = [v for b in _branches(sub) for v in (b.get("enum") or [])] + [b["const"] for b in _branches(sub) if "const" in b]
        if not any(isinstance(m, str) and m == value for m in members):
            values.append((path, value))
    return values, keys


def scrub_echoes(message: str, arguments: Any, schema: Any) -> str:
    """Replace echoes of model-supplied strings with ``<arg:$.path>`` placeholders.

    Rejection messages are control-plane text the planner sees as SYSTEM; an argument value
    copied from untrusted content must not come back to it with that label.
    """
    values, keys = _echo_values(arguments, schema)
    for path, value in sorted(values, key=lambda p: -len(p[1])):
        for form in dict.fromkeys((value, repr(value), json.dumps(value), json.dumps(value, ensure_ascii=False))):
            message = message.replace(form, f"<arg:{path}>")
    for path, key in sorted(keys, key=lambda p: -len(p[1])):
        message = message.replace(f"[{key!r}]", f".<arg:{path}>")
        message = re.sub(rf"\.{re.escape(key)}(?=[:.\[\s]|$)", lambda _m, p=path: f".<arg:{p}>", message)
    return message


def scrub_strings(message: str, strings: Iterable[str], placeholder: str = "<untrusted>") -> str:
    """Replace every occurrence of the given strings (4+ chars, longest first) with ``placeholder``."""
    for s in sorted({s for s in strings if isinstance(s, str) and len(s) >= 4}, key=len, reverse=True):
        for form in dict.fromkeys((s, repr(s), json.dumps(s))):
            message = message.replace(form, placeholder)
    return message


def _string_leaves(obj: Any) -> list[str]:
    out: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, str):
            out.append(node)
        elif isinstance(node, Mapping):
            for k, v in node.items():
                out.append(str(k))
                walk(v)
        elif isinstance(node, (list, tuple)):
            for v in node:
                walk(v)

    walk(obj)
    return out


def untrusted_strings(contents: Iterable[Any]) -> list[str]:
    """Every string (keys included) in untrusted artifact contents, for :func:`scrub_strings`."""
    return [s for c in contents for s in _string_leaves(c)]


# ------------------------------------------------------- decode allowlist
def _replace_items(target: Any, rest: list[tuple[str, bool]], new: Mapping[str, Any]) -> bool:
    """Narrow the ``items`` of an array schema, looking inside ``anyOf``/``oneOf`` wrappers."""
    if not isinstance(target, dict):
        return False
    hit = False
    for key in ("anyOf", "oneOf"):
        for b in target.get(key, ()) or ():
            hit |= _replace_items(b, rest, new)
    items = target.get("items")
    if isinstance(items, dict):
        if rest:
            hit |= _replace_at(items, rest, new)
        else:
            target["items"] = copy.deepcopy(dict(new))
            hit = True
    return hit


def _replace_at(node: Any, segs: list[tuple[str, bool]], new: Mapping[str, Any]) -> bool:
    if not isinstance(node, dict):
        return False
    hit = False
    for key in ("anyOf", "oneOf"):
        for b in node.get(key, ()) or ():
            hit |= _replace_at(b, segs, new)
    (name, is_array), rest = segs[0], segs[1:]
    props = node.get("properties")
    if isinstance(props, dict) and name in props:
        target = props[name]
        if is_array:
            hit |= _replace_items(target, rest, new)
        elif rest:
            hit |= _replace_at(target, rest, new)
        else:
            props[name] = copy.deepcopy(dict(new))
            hit = True
    return hit


def constrain_destinations(arguments_schema: Mapping[str, Any], destination_paths: Iterable[str],
                           destinations: Sequence[str]) -> Optional[dict]:
    """Copy of the schema whose destination fields only allow the registered destinations.

    The planner's schema-guided decoder then cannot even write another destination ("CaMeL-lite").
    Returns ``None`` when nothing is registered (an empty ``enum`` is not a valid schema) or when
    a destination field could not be found to narrow (the tool is then left out, failing closed).
    """
    if not destinations:
        return None
    out = copy.deepcopy(dict(arguments_schema))
    enum = {"type": "string", "enum": sorted(set(destinations))}
    for path in destination_paths:
        segs = [(seg[:-2], True) if seg.endswith("[]") else (seg, False) for seg in path.split(".")]
        if not _replace_at(out, segs, enum):
            return None
    return out

