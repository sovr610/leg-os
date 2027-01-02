"""Schema-guided structured decoding (blueprint §10: valid plans and tool calls).

The model never free-writes JSON. A schema walker emits every structural token
(braces, keys, quotes, separators, constants) itself and lets the model choose
only *values*, each under a constraint that guarantees the finished document
validates against the JSON schema (:mod:`m63_omni.agent.jsonschema_lite`):

* ``enum`` / ``const`` / ``boolean`` / nullable unions / ``oneOf`` with a
  discriminator — chosen by scoring each alternative's token sequence;
* ``string`` — token-by-token under a :class:`RegexConstraint` (``pattern``) or
  :class:`TextConstraint`, with ``minLength``/``maxLength``; generated strings
  never contain ``"``, ``\\`` or control characters, so no escaping is needed;
* ``integer`` / ``number`` — digit tokens under :class:`IntegerConstraint`
  (``minimum``/``maximum``/``exclusiveMinimum``/``exclusiveMaximum`` folded into one
  range of non-negative integers, no leading zeros);
* ``object`` — required properties (plus requested optional ones, plus optional
  ones in schema order until ``minProperties``) in schema order, then required
  names declared only through ``additionalProperties``; ``array`` —
  ``minItems``/``maxItems`` with model-chosen length; under ``uniqueItems`` each
  scalar item is decoded to differ from the earlier ones (an array of objects,
  arrays or unions holds at most one item).

Every constraint can always be completed (each prefix it admits has a valid
extension of an allowed length), and when the token budget runs out the shortest
valid completion is forced — so decoding always terminates with a schema-valid
value. A schema no value the decoder can write satisfies (e.g. a pattern that
needs a tab, empty bounds, too few distinct items) raises
:class:`StructuredDecodeError` before its value is decoded.

The regex engine is a small Thompson-NFA compiler for the subset used by the
action schemas (classes, ranges, groups, alternation, greedy ``* + ? {m,n}``,
``\\d \\w \\s`` and their negations, character escapes), with the semantics of
Python's ``re.compile(pattern, re.ASCII)`` (the validator's); lookarounds,
backreferences, assertions and lazy quantifiers raise :class:`RegexUnsupported`.
Its *prefix viability* asks whether a partial string can still be extended to a
full match whose length is in ``[minLength, maxLength]``. Token masks come from
a vocabulary trie over the pattern's character classes (tokens the pattern
cannot tell apart share one path) walked with a lazily built DFA, pruned as soon
as a prefix can no longer complete at an allowed length, and cached per state
set. Integer masks only visit digit tokens. Production serving uses an engine
grammar (llguidance/XGrammar); this decoder is the correctness oracle.
"""

from __future__ import annotations

import bisect
import json
import math
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

import torch

from ..common import canonical_json

# ============================================================== regex → NFA
_PRINTABLE = [chr(c) for c in range(32, 127)]
_MAX_CP = 0x10FFFF
# characters a generated string never contains, so it needs no JSON escaping (surrogates cannot be encoded)
_FORBIDDEN = set('"\\') | {chr(c) for c in range(32)} | {"\x7f"}


class RegexUnsupported(ValueError):
    pass


def _norm(intervals) -> tuple[tuple[int, int], ...]:
    out: list[tuple[int, int]] = []
    for lo, hi in sorted(intervals):
        if out and lo <= out[-1][1] + 1:
            if hi > out[-1][1]:
                out[-1] = (out[-1][0], hi)
        else:
            out.append((lo, hi))
    return tuple(out)


def _complement(intervals: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    out, nxt = [], 0
    for lo, hi in intervals:
        if lo > nxt:
            out.append((nxt, lo - 1))
        nxt = hi + 1
    if nxt <= _MAX_CP:
        out.append((nxt, _MAX_CP))
    return tuple(out)


class _CharSet:
    """A set of characters: sorted, disjoint, inclusive code-point intervals."""

    __slots__ = ("intervals", "_starts")

    def __init__(self, intervals=()) -> None:
        self.intervals = _norm(intervals)
        self._starts = [lo for lo, _ in self.intervals]

    @classmethod
    def span(cls, lo: str, hi: str) -> "_CharSet":
        return cls([(ord(lo), ord(hi))])

    def matches(self, ch: str) -> bool:
        o = ord(ch)
        i = bisect.bisect_right(self._starts, o) - 1
        return i >= 0 and o <= self.intervals[i][1]

    def union(self, other: "_CharSet") -> "_CharSet":
        return _CharSet(self.intervals + other.intervals)

    def negated(self) -> "_CharSet":
        return _CharSet(_complement(self.intervals))

    def minus(self, other: "_CharSet") -> "_CharSet":
        return _CharSet(_complement(_norm(_complement(self.intervals) + other.intervals)))

    def first(self, k: int, skip: frozenset[str] = frozenset()) -> list[str]:
        """The ``k`` lowest members not in ``skip``."""
        out: list[str] = []
        for lo, hi in self.intervals:
            for o in range(lo, hi + 1):
                if len(out) >= k:
                    return out
                if chr(o) not in skip:
                    out.append(chr(o))
        return out

    def __bool__(self) -> bool:
        return bool(self.intervals)


_UNWRITABLE = _CharSet([(0, 31), (ord('"'), ord('"')), (ord("\\"), ord("\\")), (0x7F, 0x7F), (0xD800, 0xDFFF)])
# ``\d \w \s`` as Python's re.ASCII reads them (the schema validator compiles patterns with re.ASCII)
_SHORTHAND = {
    "d": _CharSet([(0x30, 0x39)]),
    "w": _CharSet([(0x30, 0x39), (0x41, 0x5A), (0x5F, 0x5F), (0x61, 0x7A)]),
    "s": _CharSet([(0x09, 0x0D), (0x20, 0x20)]),
}
_CONTROL_ESCAPES = {"a": "\a", "f": "\f", "n": "\n", "r": "\r", "t": "\t", "v": "\v"}
_HEX_ESCAPES = {"x": 2, "u": 4, "U": 8}
_BRACE = re.compile(r"\{([0-9]*)(,([0-9]*))?\}")


class _Parser:
    """Recursive-descent parser producing a small AST.

    Follows Python ``re`` (with ``re.ASCII``) for what it accepts; anything else raises
    :class:`RegexUnsupported`: lookarounds, inline flags, backreferences, word-boundary and other
    assertions, lazy and possessive quantifiers, ``\\N{...}`` and octal escapes.
    """

    def __init__(self, pattern: str) -> None:
        self.p = pattern
        self.i = 0
        self.names: set[str] = set()

    def parse(self):
        node = self._alt()
        if self.i != len(self.p):
            raise RegexUnsupported(f"unexpected {self.p[self.i]!r} at {self.i} in {self.p!r}")
        return node

    def _peek(self) -> Optional[str]:
        return self.p[self.i] if self.i < len(self.p) else None

    def _alt(self):
        branches = [self._seq()]
        while self._peek() == "|":
            self.i += 1
            branches.append(self._seq())
        return ("alt", branches) if len(branches) > 1 else branches[0]

    def _seq(self):
        items = []
        while self._peek() not in (None, "|", ")"):
            items.append(self._quant())
        return ("seq", items)

    def _brace(self) -> Optional[tuple[int, Optional[int], int]]:
        """``(lo, hi, end)`` when a ``{m}``/``{m,}``/``{,n}``/``{m,n}`` repeat starts here; else ``None`` (a literal ``{``)."""
        m = _BRACE.match(self.p, self.i)
        if m is None or (not m.group(1) and m.group(2) is None):
            return None
        lo = int(m.group(1) or 0)
        hi = lo if m.group(2) is None else (int(m.group(3)) if m.group(3) else None)
        if hi is not None and hi < lo:
            raise RegexUnsupported(f"min repeat greater than max repeat in {self.p!r}")
        return lo, hi, m.end()

    def _repeat(self) -> Optional[tuple[int, Optional[int]]]:
        c = self._peek()
        if c in ("*", "+", "?"):
            self.i += 1
            return {"*": (0, None), "+": (1, None), "?": (0, 1)}[c]
        if c == "{":
            q = self._brace()
            if q is not None:
                self.i = q[2]
                return q[0], q[1]
        return None

    def _quant(self):
        atom = self._atom()
        rep = self._repeat()
        if rep is None:
            return atom
        c = self._peek()
        if c == "?":
            raise RegexUnsupported(f"lazy quantifiers are not supported: {self.p!r}")
        if c == "+":
            raise RegexUnsupported(f"possessive quantifiers are not supported: {self.p!r}")
        if c == "*" or (c == "{" and self._brace() is not None):
            raise RegexUnsupported(f"multiple repeat in {self.p!r}")
        return ("rep", atom, rep[0], rep[1])

    def _escape(self, in_class: bool):
        """The escape after a backslash: a character (``str``) or a class (``_CharSet``)."""
        if self.i >= len(self.p):
            raise RegexUnsupported("trailing backslash")
        e = self.p[self.i]
        self.i += 1
        if e in _SHORTHAND:
            return _SHORTHAND[e]
        if e.lower() in _SHORTHAND and e.isupper():
            return _SHORTHAND[e.lower()].negated()
        if e in _CONTROL_ESCAPES:
            return _CONTROL_ESCAPES[e]
        if e == "b" and in_class:
            return "\b"
        if e in _HEX_ESCAPES:
            n = _HEX_ESCAPES[e]
            digits = self.p[self.i : self.i + n]
            if len(digits) != n or any(ch not in "0123456789abcdefABCDEF" for ch in digits) or int(digits, 16) > _MAX_CP:
                raise RegexUnsupported(f"bad escape \\{e}{digits} in {self.p!r}")
            self.i += n
            return chr(int(digits, 16))
        if e.isascii() and e.isalnum():  # assertions, group references, octal, \N{...}, bad escapes
            raise RegexUnsupported(f"unsupported escape \\{e} in {self.p!r}")
        return e

    def _atom(self):
        c = self._peek()
        if c == "(":
            self.i += 1
            if self.p.startswith("?:", self.i):
                self.i += 2
            elif self.p.startswith("?P<", self.i):
                j = self.p.find(">", self.i)
                name = self.p[self.i + 3 : j] if j >= 0 else ""
                if not name.isidentifier() or name in self.names:
                    raise RegexUnsupported(f"bad or repeated group name in {self.p!r}")
                self.names.add(name)
                self.i = j + 1
            elif self._peek() == "?":
                raise RegexUnsupported(f"unsupported group (?{self.p[self.i + 1 : self.i + 2]} in {self.p!r}")
            node = self._alt()
            if self._peek() != ")":
                raise RegexUnsupported("unbalanced parenthesis")
            self.i += 1
            return node
        if c == "[":
            return ("set", self._class())
        if c == ".":
            self.i += 1
            return ("set", _CharSet.span("\n", "\n").negated())
        if c == "\\":
            self.i += 1
            e = self._escape(in_class=False)
            return ("set", e if isinstance(e, _CharSet) else _CharSet.span(e, e))
        if c in ("^", "$"):
            raise RegexUnsupported("anchors are only supported at the ends of the pattern")
        if c in ("*", "+", "?") or (c == "{" and self._brace() is not None):
            raise RegexUnsupported(f"nothing to repeat at {self.i} in {self.p!r}")
        self.i += 1
        return ("set", _CharSet.span(c, c))

    def _class_item(self):
        c = self.p[self.i]
        self.i += 1
        return self._escape(in_class=True) if c == "\\" else c

    def _class(self) -> _CharSet:
        self.i += 1  # [
        negate = self._peek() == "^"
        if negate:
            self.i += 1
        cs = _CharSet()
        first = True
        while True:
            c = self._peek()
            if c is None:
                raise RegexUnsupported("unterminated character class")
            if c == "]" and not first:
                self.i += 1
                break
            first = False
            lo = self._class_item()
            is_range = self._peek() == "-" and self.i + 1 < len(self.p) and self.p[self.i + 1] != "]"
            if isinstance(lo, _CharSet):
                if is_range:
                    raise RegexUnsupported(f"bad character range in {self.p!r}")
                cs = cs.union(lo)
                continue
            if not is_range:
                cs = cs.union(_CharSet.span(lo, lo))
                continue
            self.i += 1  # -
            hi = self._class_item()
            if isinstance(hi, _CharSet) or hi < lo:
                raise RegexUnsupported(f"bad character range in {self.p!r}")
            cs = cs.union(_CharSet.span(lo, hi))
        return cs.negated() if negate else cs


def _strip_anchors(pattern: str) -> str:
    body = pattern[1:] if pattern.startswith("^") else pattern
    if body.endswith("$"):
        slashes = len(body) - 1 - len(body[:-1].rstrip("\\"))
        if slashes % 2 == 0:  # not an escaped "\$"
            body = body[:-1]
    return body


class Regex:
    """Thompson NFA with prefix viability (``fullmatch`` semantics, anchors optional).

    Matches what Python's ``re.compile(pattern, re.ASCII).fullmatch`` matches, for the patterns
    :class:`_Parser` accepts. ``exclude``: characters the NFA must never consume (the decoder passes
    the ones it cannot write), so viability and distances only count paths it can actually produce.
    """

    def __init__(self, pattern: str, *, exclude: Optional[_CharSet] = None) -> None:
        self.pattern = pattern
        self._exclude = exclude
        self.eps: list[list[int]] = []
        self.edges: list[list[tuple[_CharSet, int]]] = []
        start, end = self._compile(_Parser(_strip_anchors(pattern)).parse())
        self.start, self.accept = start, end
        self._live = self._co_reachable()
        self.dist = self._distance_to_accept()
        self.initial = self._closure({self.start})
        self._lengths: dict[int, list[int]] = {}

    # ---- construction
    def _state(self) -> int:
        self.eps.append([])
        self.edges.append([])
        return len(self.eps) - 1

    def _compile(self, node) -> tuple[int, int]:
        kind = node[0]
        if kind == "set":
            s, e = self._state(), self._state()
            cs = node[1] if self._exclude is None else node[1].minus(self._exclude)
            if cs:  # a class left empty by ``exclude`` is a dead end
                self.edges[s].append((cs, e))
            return s, e
        if kind == "seq":
            s = e = self._state()
            for item in node[1]:
                a, b = self._compile(item)
                self.eps[e].append(a)
                e = b
            return s, e
        if kind == "alt":
            s, e = self._state(), self._state()
            for br in node[1]:
                a, b = self._compile(br)
                self.eps[s].append(a)
                self.eps[b].append(e)
            return s, e
        if kind == "rep":
            _, atom, lo, hi = node
            s = e = self._state()
            for _ in range(lo):
                a, b = self._compile(atom)
                self.eps[e].append(a)
                e = b
            if hi is None:
                a, b = self._compile(atom)
                self.eps[e].append(a)
                self.eps[b].append(a)
                end = self._state()
                self.eps[e].append(end)
                self.eps[b].append(end)
                return s, end
            end = self._state()
            self.eps[e].append(end)
            for _ in range(hi - lo):
                a, b = self._compile(atom)
                self.eps[e].append(a)
                self.eps[b].append(end)
                e = b
            return s, end
        raise RegexUnsupported(kind)

    def _co_reachable(self) -> frozenset[int]:
        rev: dict[int, list[int]] = {}
        for s in range(len(self.eps)):
            for t in self.eps[s]:
                rev.setdefault(t, []).append(s)
            for _, t in self.edges[s]:
                rev.setdefault(t, []).append(s)
        seen = {self.accept}
        stack = [self.accept]
        while stack:
            for p in rev.get(stack.pop(), []):
                if p not in seen:
                    seen.add(p)
                    stack.append(p)
        return frozenset(seen)

    def _distance_to_accept(self) -> list[float]:
        """Fewest characters needed to reach ``accept`` from each state (0-1 BFS on the reverse graph)."""
        rev: dict[int, list[tuple[int, int]]] = {}
        for s in range(len(self.eps)):
            for t in self.eps[s]:
                rev.setdefault(t, []).append((s, 0))
            for _, t in self.edges[s]:
                rev.setdefault(t, []).append((s, 1))
        dist = [math.inf] * len(self.eps)
        dist[self.accept] = 0
        dq = deque([self.accept])
        while dq:
            u = dq.popleft()
            for p, w in rev.get(u, []):
                if dist[u] + w < dist[p]:
                    dist[p] = dist[u] + w
                    (dq.appendleft if w == 0 else dq.append)(p)
        return dist

    def min_remaining(self, states: frozenset[int]) -> float:
        return min((self.dist[s] for s in states), default=math.inf)

    def lengths(self, max_len: int) -> list[int]:
        """Per state, a bitmask of the exact numbers of further characters (at most ``max_len``) that reach accept."""
        got = self._lengths.get(max_len)
        if got is not None:
            return got
        rev_eps: dict[int, list[int]] = {}
        rev_edge: dict[int, list[int]] = {}
        for s in range(len(self.eps)):
            for t in self.eps[s]:
                rev_eps.setdefault(t, []).append(s)
            for _, t in self.edges[s]:
                rev_edge.setdefault(t, []).append(s)

        def back_closure(states: set[int]) -> set[int]:
            stack = list(states)
            while stack:
                for p in rev_eps.get(stack.pop(), ()):
                    if p not in states:
                        states.add(p)
                        stack.append(p)
            return states

        masks = [0] * len(self.eps)
        layer = back_closure({self.accept})  # states that reach accept in exactly n characters, n = 0, 1, ...
        for n in range(max_len + 1):
            if not layer:
                break
            for s in layer:
                masks[s] |= 1 << n
            layer = back_closure({p for t in layer for p in rev_edge.get(t, ())})
        self._lengths[max_len] = masks
        return masks

    def alphabet(self, per_class: int = 1) -> list[str]:
        """Characters to search completions with: printable ASCII the decoder can write, plus the first
        ``per_class`` other members of every class in the pattern (so every edge can be taken)."""
        base = [c for c in _PRINTABLE if c not in _FORBIDDEN]
        skip = frozenset(base)
        extra: dict[str, None] = {}
        for edges in self.edges:
            for cs, _ in edges:
                for ch in cs.first(per_class, skip):
                    extra[ch] = None
        return base + list(extra)

    def _closure(self, states) -> frozenset[int]:
        out = set(states)
        stack = list(states)
        while stack:
            for t in self.eps[stack.pop()]:
                if t not in out:
                    out.add(t)
                    stack.append(t)
        return frozenset(s for s in out if s in self._live)

    # ---- matching
    def step(self, states: frozenset[int], ch: str) -> frozenset[int]:
        nxt = {t for s in states for cs, t in self.edges[s] if cs.matches(ch)}
        return self._closure(nxt) if nxt else frozenset()

    def run(self, text: str, states: Optional[frozenset[int]] = None) -> frozenset[int]:
        st = self.initial if states is None else states
        for ch in text:
            st = self.step(st, ch)
            if not st:
                break
        return st

    def viable(self, text: str) -> bool:
        return bool(self.run(text))

    def fullmatch(self, text: str) -> bool:
        return self.accept in self.run(text)

    def shortest_completion(self, text: str, alphabet: Sequence[str] = _PRINTABLE, min_extra: int = 0) -> Optional[str]:
        """Shortest suffix (from ``alphabet``) making ``text + suffix`` a full match."""
        start = self.run(text)
        if not start:
            return None
        q = deque([(start, "")])
        seen = {(start, 0)}
        while q:
            st, suf = q.popleft()
            if self.accept in st and len(suf) >= min_extra:
                return suf
            for ch in alphabet:
                nxt = self.step(st, ch)
                key = (nxt, min(len(suf) + 1, min_extra))
                if nxt and key not in seen:
                    seen.add(key)
                    q.append((nxt, suf + ch))
        return None



# ============================================================== constraints
class Constraint:
    """Character-level constraint for one generated value."""

    min_len: int = 0
    max_len: int = 64

    def viable(self, text: str) -> bool:  # pragma: no cover - interface
        raise NotImplementedError

    def complete(self, text: str) -> bool:  # pragma: no cover - interface
        raise NotImplementedError

    def completion(self, text: str) -> str:  # pragma: no cover - interface
        raise NotImplementedError


@dataclass
class TextConstraint(Constraint):
    min_len: int = 0
    max_len: int = 200

    def viable(self, text: str) -> bool:
        return len(text) <= self.max_len and not (_FORBIDDEN & set(text))

    def complete(self, text: str) -> bool:
        return self.viable(text) and len(text) >= self.min_len

    def completion(self, text: str) -> str:
        return "x" * max(0, self.min_len - len(text))


@dataclass
class RegexConstraint(Constraint):
    pattern: str = ".*"
    min_len: int = 0
    max_len: int = 128
    regex: Regex = field(init=False)

    def __post_init__(self) -> None:
        self.regex = Regex(self.pattern, exclude=_UNWRITABLE)  # only paths through characters a value may hold
        self._lens = self.regex.lengths(self.max_len)
        self._reach: dict[frozenset[int], int] = {}

    def viable_states(self, states: frozenset[int], n: int) -> bool:
        """Whether a prefix of length ``n`` that reached ``states`` can still become a full match whose total length
        is in ``[min_len, max_len]``."""
        lo, hi = max(0, self.min_len - n), self.max_len - n
        if not states or hi < lo:
            return False
        reach = self._reach.get(states)
        if reach is None:
            reach = 0
            for st in states:
                reach |= self._lens[st]
            self._reach[states] = reach
        return bool((reach >> lo) & ((1 << (hi - lo + 1)) - 1))

    def viable(self, text: str) -> bool:
        if len(text) > self.max_len or (_FORBIDDEN & set(text)):
            return False
        return self.viable_states(self.regex.run(text), len(text))

    def complete(self, text: str) -> bool:
        return self.min_len <= len(text) <= self.max_len and not (_FORBIDDEN & set(text)) and self.regex.fullmatch(text)

    def completion(self, text: str) -> str:
        suf = self.regex.shortest_completion(text, alphabet=self.regex.alphabet(),
                                             min_extra=max(0, self.min_len - len(text)))
        if suf is None or len(text) + len(suf) > self.max_len:
            raise ValueError(f"no completion for {text!r} under {self.pattern!r}")
        return suf


@dataclass
class IntegerConstraint(Constraint):
    minimum: Optional[int] = None
    maximum: Optional[int] = None
    max_len: int = 12

    def __post_init__(self) -> None:
        lo = 0 if self.minimum is None else self.minimum
        if lo < 0:
            raise ValueError("negative integer ranges are not supported by the reference decoder")
        self.lo = lo
        self.hi = self.maximum if self.maximum is not None else max(10 ** (self.max_len - 1) - 1, lo)
        self.max_len = len(str(self.hi))

    def viable(self, text: str) -> bool:
        if not text:
            return True
        if any(not "0" <= ch <= "9" for ch in text) or len(text) > self.max_len or (len(text) > 1 and text[0] == "0"):
            return False
        v = int(text)
        if v > self.hi:
            return False
        if self.lo <= v:
            return True
        if text == "0":
            return False
        k = 1
        while len(text) + k <= self.max_len:  # some extension lands in [lo, hi]
            low, high = v * 10**k, v * 10**k + 10**k - 1
            if high >= self.lo and low <= self.hi:
                return True
            k += 1
        return False

    def complete(self, text: str) -> bool:
        return bool(text) and self.viable(text) and self.lo <= int(text) <= self.hi

    def completion(self, text: str) -> str:
        if not text:
            return str(self.lo)
        v = int(text)
        k = 1
        while True:
            low = max(v * 10**k, self.lo)
            if low <= v * 10**k + 10**k - 1 and low <= self.hi:
                return str(low)[len(text):]
            k += 1


# ======================================================= vocabulary tries
class _ClassTrie:
    """The clean vocabulary as a trie over one pattern's character classes.

    Two characters are in the same class when every character set in the
    pattern treats them alike, so the walk depends only on class sequences;
    tokens sharing a class sequence share a leaf (a tensor of token IDs). A
    node is a dict ``{class_id: child, None: ids}``.
    """

    def __init__(self, regex: Regex, token_text: Sequence[Optional[str]], ids: Sequence[int]) -> None:
        self.sets = [cs for edges in regex.edges for cs, _ in edges]
        self._cls: dict[str, int] = {}
        self._sig: dict[tuple, int] = {}
        self.rep: list[str] = []  # class id -> representative character
        groups: dict[tuple, list[int]] = {}
        for i in ids:
            groups.setdefault(tuple(self.cls(ch) for ch in token_text[i]), []).append(i)
        self.root: dict = {}
        for key, members in groups.items():
            node = self.root
            for c in key:
                node = node.setdefault(c, {})
            node[None] = torch.tensor(members, dtype=torch.long)
        self.trans: dict[tuple[frozenset[int], int], frozenset[int]] = {}  # lazy DFA

    def cls(self, ch: str) -> int:
        c = self._cls.get(ch)
        if c is None:
            sig = tuple(cs.matches(ch) for cs in self.sets)
            c = self._sig.get(sig)
            if c is None:
                c = self._sig[sig] = len(self.rep)
                self.rep.append(ch)
            self._cls[ch] = c
        return c

    def step(self, regex: Regex, states: frozenset[int], c: int) -> frozenset[int]:
        key = (states, c)
        nxt = self.trans.get(key)
        if nxt is None:
            nxt = self.trans[key] = regex.step(states, self.rep[c])
        return nxt


# ============================================================ the decoder
class StructuredDecodeError(RuntimeError):
    pass


_ANNOTATIONS = frozenset({"title", "description", "default", "examples", "$schema", "$id", "$comment"})


def _schema(schema: Any) -> Mapping[str, Any]:
    """``true`` and keyword-free schemas admit any value (the decoder writes a string); ``false`` admits none."""
    if schema is False:
        raise StructuredDecodeError("the schema false admits no value")
    if schema is True or (isinstance(schema, Mapping) and not set(schema) - _ANNOTATIONS):
        return {"type": "string"}
    return schema


def _item_key(v: Any) -> str:
    """Identity under ``uniqueItems``, as the validator computes it (``true`` and ``1`` differ)."""
    kind = "null" if v is None else "boolean" if isinstance(v, bool) else type(v).__name__
    return canonical_json(v) + "|" + kind


@dataclass
class _Distinct(Constraint):
    """``base`` without the values in ``excluded`` (``uniqueItems``: an item differs from the earlier ones).

    Only prefixes of an excluded value need care: a prefix is viable when some completion of it is not excluded.
    The search walks the excluded values' characters and tries, at each step, the characters of
    :meth:`Regex.alphabet` (``len(excluded) + 1`` members of every class, so it can step off every excluded path).
    """

    base: Constraint
    excluded: frozenset

    def __post_init__(self) -> None:
        self.min_len, self.max_len = self.base.min_len, self.base.max_len
        if isinstance(self.base, RegexConstraint):
            self._alphabet = self.base.regex.alphabet(len(self.excluded) + 1)
        elif isinstance(self.base, IntegerConstraint):
            self._alphabet = list("0123456789")
        else:
            self._alphabet = [c for c in _PRINTABLE if c not in _FORBIDDEN]
        self._memo: dict[str, Optional[str]] = {}

    def _witness(self, text: str) -> Optional[str]:
        """A suffix ``w`` such that ``text + w`` is complete and not excluded, or is viable and no excluded value
        extends it; ``None`` if there is none. ``text`` must be viable under ``base``."""
        if text in self._memo:
            return self._memo[text]
        w: Optional[str] = None
        if not any(e.startswith(text) for e in self.excluded) or (self.base.complete(text) and text not in self.excluded):
            w = ""
        else:
            for ch in self._alphabet:
                if self.base.viable(text + ch):
                    sub = self._witness(text + ch)
                    if sub is not None:
                        w = ch + sub
                        break
        self._memo[text] = w
        return w

    def viable(self, text: str) -> bool:
        return self.base.viable(text) and self._witness(text) is not None

    def complete(self, text: str) -> bool:
        return self.base.complete(text) and text not in self.excluded

    def completion(self, text: str) -> str:
        w = self._witness(text) if self.base.viable(text) else None
        if w is None:
            raise StructuredDecodeError(f"uniqueItems: no value extending {text!r} differs from the earlier items")
        return w if self.complete(text + w) else w + self.base.completion(text + w)


class SchemaDecoder:
    """Walks a JSON schema, forcing structure and letting a runtime session choose values.

    ``session`` must provide ``next_logits()``, ``feed(ids)`` and ``score(ids)``
    (:class:`m63_omni.runtime.session.Session` does). ``tokenizer`` must provide
    ``encode_ordinary``, ``token_bytes`` and ``vocab_size`` (``ByteBPETokenizer``).
    """

    def __init__(self, session, tokenizer, *, temperature: float = 0.0, generator: Optional[torch.Generator] = None,
                 max_string_tokens: int = 24, max_array_items: int = 4, max_string_chars: int = 64) -> None:
        self.session, self.tok = session, tokenizer
        self.temperature, self.generator = temperature, generator
        self.max_string_tokens = max_string_tokens
        self.max_array_items = max_array_items
        self.max_string_chars = max_string_chars
        self.text = ""
        self.token_text: list[Optional[str]] = []
        for i in range(tokenizer.vocab_size):
            if tokenizer.is_special(i):
                self.token_text.append(None)
                continue
            try:
                t = tokenizer.token_bytes(i).decode("utf-8")
            except (UnicodeDecodeError, ValueError):  # partial UTF-8, or an ID the tokenizer never produces
                t = None
            self.token_text.append(t if t else None)
        self._clean = torch.tensor([t is not None and not (_FORBIDDEN & set(t)) for t in self.token_text])
        self._lens = torch.tensor([len(t) if t else 0 for t in self.token_text])
        self._clean_ids = self._clean.nonzero().flatten().tolist()
        self._digit_ids = [i for i in self._clean_ids if all("0" <= ch <= "9" for ch in self.token_text[i])]
        self._tries: dict[str, _ClassTrie] = {}
        self._mask_cache: dict[Any, torch.Tensor] = {}
        self._by_text: Optional[dict[str, list[int]]] = None  # token text -> clean token IDs (built on first use)

    # ---------------------------------------------------------- primitives
    def force(self, text: str) -> None:
        if text:
            self.session.feed(self.tok.encode_ordinary(text))
            self.text += text

    def pick(self, options: Sequence[str]) -> int:
        """Score complete alternatives by log-probability (no state change); sample or argmax."""
        if len(options) == 1:
            return 0
        scores = torch.tensor([self.session.score(self.tok.encode_ordinary(o)) for o in options])
        if self.temperature > 0:
            return int(torch.multinomial(torch.softmax(scores / self.temperature, -1), 1, generator=self.generator))
        return int(scores.argmax())

    def choose(self, options: Sequence[str]) -> int:
        i = self.pick(options)
        self.force(options[i])
        return i

    def _allowed(self, c: Constraint, cur: str) -> torch.Tensor:
        """Token mask for extending ``cur`` under ``c`` (cached per regex state set / remaining length)."""
        if isinstance(c, _Distinct):  # the base mask, less tokens that lead into an excluded value's dead end
            mask = self._allowed(c.base, cur)
            rests = {e[len(cur):] for e in c.excluded if len(e) > len(cur) and e.startswith(cur)}
            if not rests:
                return mask
            mask = mask.clone()
            if self._by_text is None:
                self._by_text = {}
                for i in self._clean_ids:
                    self._by_text.setdefault(self.token_text[i], []).append(i)
            for rest in rests:
                for j in range(1, len(rest) + 1):
                    ids = [i for i in self._by_text.get(rest[:j], ()) if mask[i]]
                    if ids and not c.viable(cur + rest[:j]):
                        mask[ids] = False
            return mask
        remaining = c.max_len - len(cur)
        if isinstance(c, TextConstraint):
            key = ("txt", remaining)
            if key not in self._mask_cache:
                self._mask_cache[key] = self._clean & (self._lens <= remaining)
            return self._mask_cache[key]
        if isinstance(c, RegexConstraint):
            states = c.regex.run(cur)
            key = ("re", c.pattern, c.max_len, c.min_len, states, remaining)
            if key not in self._mask_cache:
                self._mask_cache[key] = self._regex_mask(c, states, len(cur))
            return self._mask_cache[key]
        if isinstance(c, IntegerConstraint):
            key = ("int", c.lo, c.hi, cur)
            if key not in self._mask_cache:
                mask = torch.zeros(len(self.token_text), dtype=torch.bool)
                ok = [i for i in self._digit_ids if c.viable(cur + self.token_text[i])]
                mask[ok] = True
                self._mask_cache[key] = mask
            return self._mask_cache[key]
        mask = torch.zeros(len(self.token_text), dtype=torch.bool)  # generic constraint: brute force
        for i in self._clean_ids:
            mask[i] = c.viable(cur + self.token_text[i])
        return mask

    def _regex_mask(self, c: RegexConstraint, states: frozenset[int], base: int) -> torch.Tensor:
        """Walk the pattern's class trie from ``states``; ``base`` characters are already generated.

        ``n + min_remaining`` never decreases along a path (each character adds 1
        to ``n`` and lowers the distance to accept by at most 1), so a node that
        cannot complete within ``max_len`` prunes its whole subtree.
        """
        trie = self._tries.get(c.pattern)
        if trie is None:
            trie = self._tries[c.pattern] = _ClassTrie(c.regex, self.token_text, self._clean_ids)
        mask = torch.zeros(len(self.token_text), dtype=torch.bool)
        if not c.viable_states(states, base):
            return mask
        hits: list[torch.Tensor] = []
        stack = [(trie.root, states, base)]
        while stack:
            node, st, n = stack.pop()
            if n + 1 > c.max_len:
                continue
            for cl, child in node.items():
                if cl is None:
                    continue
                nst = trie.step(c.regex, st, cl)
                if not c.viable_states(nst, n + 1):
                    continue
                ids = child.get(None)
                if ids is not None:
                    hits.append(ids)
                stack.append((child, nst, n + 1))
        if hits:
            mask[torch.cat(hits)] = True
        return mask

    def gen(self, c: Constraint, terminator: str) -> str:
        """Generate a constrained value; the end decision is scored with ``terminator``'s first token."""
        cur = ""
        end_tok = self.tok.encode_ordinary(terminator)[0]
        for _ in range(self.max_string_tokens):
            logits = self.session.next_logits()[0].float()
            allowed = self._allowed(c, cur)
            can_end = c.complete(cur)
            if not allowed.any() and not can_end:
                break
            masked = torch.where(allowed, logits, torch.full_like(logits, -math.inf))
            end_score = logits[end_tok] if can_end else torch.tensor(-math.inf)
            cand = torch.cat([masked, end_score.view(1)])
            if self.temperature > 0:
                idx = int(torch.multinomial(torch.softmax(cand / self.temperature, -1), 1, generator=self.generator))
            else:
                idx = int(cand.argmax())
            if idx == len(self.token_text):
                return cur
            t = self.token_text[idx]
            self.session.feed([idx])
            self.text += t
            cur += t
        if not c.complete(cur):
            suf = c.completion(cur)
            self.force(suf)
            cur += suf
        return cur

    # ------------------------------------------------------------- walker
    def value(self, schema: Any, after: str = ",", include_optional: Sequence[str] = (), exclude: Sequence[Any] = ()) -> Any:
        """Decode one value of ``schema``; ``exclude``: values it must differ from (the earlier items of a
        ``uniqueItems`` array). Raises :class:`StructuredDecodeError` for a schema it cannot satisfy."""
        schema = _schema(schema)
        taken = {_item_key(v) for v in exclude}
        if "const" in schema:
            if _item_key(schema["const"]) in taken:
                raise StructuredDecodeError("uniqueItems: the only allowed value is already used")
            self.force(json.dumps(schema["const"]))
            return schema["const"]
        if "enum" in schema:
            opts = list({_item_key(o): o for o in schema["enum"] if _item_key(o) not in taken}.values())
            if not opts:
                raise StructuredDecodeError("uniqueItems: every enum member is already used")
            return opts[self.choose([json.dumps(o) for o in opts])]
        if "oneOf" in schema or "anyOf" in schema:
            return self._union(schema.get("oneOf") or schema.get("anyOf"), after)
        types = schema.get("type")
        if isinstance(types, list):
            non_null = [t for t in types if t != "null"]
            if "null" in types and non_null:
                if non_null[0] == "string":
                    rest = {**schema, "type": "string"}
                    fresh = not exclude or self._fresh_string(rest, exclude) is not None
                    if _item_key(None) not in taken and (not fresh or self.pick(["null", '"']) == 0):
                        self.force("null")
                        return None
                    return self.value(rest, after, exclude=exclude)
                return self.value({**schema, "type": non_null[0]}, after, exclude=exclude)
            types = types[0]
        if types == "string":
            c = self._string_constraint(schema)
            used = frozenset(v for v in exclude if isinstance(v, str))
            if used:
                c = _Distinct(c, used)
                if not c.viable(""):
                    raise StructuredDecodeError("uniqueItems: no further distinct string matches the schema")
            self.force('"')
            s = self.gen(c, '"')
            self.force('"')
            return s
        if types in ("integer", "number"):
            c = self._integer_constraint(schema)
            used = frozenset(str(v) for v in exclude if isinstance(v, int) and not isinstance(v, bool))
            if used:
                c = _Distinct(c, used)
                if not c.viable(""):
                    raise StructuredDecodeError("uniqueItems: no further distinct integer is in range")
            return int(self.gen(c, after))
        if types == "boolean":
            opts = [b for b in (False, True) if _item_key(b) not in taken]
            if not opts:
                raise StructuredDecodeError("uniqueItems: both booleans are already used")
            return opts[self.choose([json.dumps(b) for b in opts])]
        if types == "null":
            if _item_key(None) in taken:
                raise StructuredDecodeError("uniqueItems: null is already used")
            self.force("null")
            return None
        if types == "array":
            return self._array(schema)
        if types == "object" or "properties" in schema:
            return self._object(schema, include_optional=include_optional)
        raise StructuredDecodeError(f"unsupported schema {schema!r}")

    def _string_constraint(self, schema: Mapping[str, Any]) -> Constraint:
        """``minLength``/``maxLength``/``pattern`` as a constraint; ``max_string_chars`` caps the length unless
        ``minLength`` needs more. Raises when no string the decoder can write (no escapes) satisfies them."""
        min_len = int(schema.get("minLength", 0))
        cap = max(self.max_string_chars, min_len)
        max_len = min(int(schema.get("maxLength", cap)), cap)
        if max_len < min_len:
            raise StructuredDecodeError(f"minLength {min_len} exceeds maxLength {max_len}")
        if "pattern" not in schema:
            return TextConstraint(min_len, max_len)
        c = RegexConstraint(schema["pattern"], min_len, max_len)
        if not c.viable(""):
            raise StructuredDecodeError(f"no string of {min_len} to {max_len} characters without escapes "
                                        f"matches {schema['pattern']!r}")
        return c

    @staticmethod
    def _integer_constraint(schema: Mapping[str, Any]) -> IntegerConstraint:
        """``minimum``/``maximum``/``exclusiveMinimum``/``exclusiveMaximum`` folded into one range of non-negative
        integers (the decoder writes no sign; fractional bounds are rounded inward)."""
        lo, hi = 0, None
        if "minimum" in schema:
            lo = max(lo, math.ceil(schema["minimum"]))
        if "exclusiveMinimum" in schema:
            lo = max(lo, math.floor(schema["exclusiveMinimum"]) + 1)
        if "maximum" in schema:
            hi = math.floor(schema["maximum"])
        if "exclusiveMaximum" in schema:
            top = math.ceil(schema["exclusiveMaximum"]) - 1
            hi = top if hi is None else min(hi, top)
        if hi is not None and hi < lo:
            raise StructuredDecodeError(f"no non-negative integer satisfies the bounds of {dict(schema)!r}")
        return IntegerConstraint(lo, hi)

    def _fresh_string(self, schema: Mapping[str, Any], exclude: Sequence[Any]) -> Optional[str]:
        """A string value of ``schema`` not in ``exclude``, or ``None``."""
        c = self._string_constraint(schema)
        used = frozenset(v for v in exclude if isinstance(v, str))
        if used:
            c = _Distinct(c, used)
        return c.completion("") if c.viable("") else None

    def _distinct_values(self, schema: Any, need: int) -> Optional[int]:
        """How many distinct values of ``schema`` the decoder can write, counted up to ``need``; ``None`` when it
        cannot keep such values apart (objects, arrays, unions)."""
        schema = _schema(schema)
        if "const" in schema:
            return min(need, 1)
        if "enum" in schema:
            return min(need, len({_item_key(o) for o in schema["enum"]}))
        if "oneOf" in schema or "anyOf" in schema:
            return None
        types = schema.get("type")
        if isinstance(types, list):
            non_null = [t for t in types if t != "null"]
            if "null" in types and non_null:
                if non_null[0] == "string":
                    return min(need, 1 + self._distinct_values({**schema, "type": "string"}, max(0, need - 1)))
                return self._distinct_values({**schema, "type": non_null[0]}, need)
            types = types[0]
        if types == "boolean":
            return min(need, 2)
        if types == "null":
            return min(need, 1)
        if types in ("integer", "number"):
            c = self._integer_constraint(schema)
            return min(need, c.hi - c.lo + 1)
        if types == "string":
            found: list[str] = []
            while len(found) < need:
                v = self._fresh_string(schema, found)
                if v is None:
                    break
                found.append(v)
            return len(found)
        return None

    def _object(self, schema: Mapping[str, Any], *, prefilled: Optional[dict] = None, opened: bool = False,
                include_optional: Sequence[str] = ()) -> dict:
        """Required properties (plus ``include_optional`` ones, plus optional ones in schema order until
        ``minProperties``) in schema order, then required names declared only through ``additionalProperties``."""
        props = schema.get("properties", {})
        required = list(dict.fromkeys(schema.get("required", [])))
        additional = schema.get("additionalProperties", True)
        out = dict(prefilled or {})
        extra = [k for k in required if k not in props]
        if extra and additional is False:
            raise StructuredDecodeError(f"required {extra} are not in properties and additionalProperties is false")
        names = schema.get("propertyNames")

        def name_ok(k: str) -> bool:
            if names is None:
                return True
            from ..agent.jsonschema_lite import validate

            return not validate(k, names)

        chosen = {k for k in props if k in required or k in include_optional or k in out}
        need = int(schema.get("minProperties", 0))
        for k in props:
            if len(chosen) + len(extra) >= need:
                break
            if k not in chosen and name_ok(k):
                chosen.add(k)
        keys = [k for k in props if k in chosen] + extra
        if len(keys) < need:
            raise StructuredDecodeError(f"minProperties {need}: the schema declares only {len(keys)} usable properties")
        if len(keys) > schema.get("maxProperties", len(keys)):
            raise StructuredDecodeError(f"{len(keys)} properties exceed maxProperties {schema['maxProperties']}")
        bad = [k for k in keys if not name_ok(k)]
        if bad:
            raise StructuredDecodeError(f"properties {bad} do not match propertyNames")
        if not opened:
            self.force("{")
        first = not out
        todo = [k for k in keys if k not in out]
        for i, k in enumerate(todo):
            self.force(("" if first else ", ") + json.dumps(k) + ": ")
            first = False
            sub = props[k] if k in props else additional
            out[k] = self.value(sub, after="," if i < len(todo) - 1 else "}")
        self.force("}")
        return out

    def _array(self, schema: Mapping[str, Any]) -> list:
        """``minItems``/``maxItems`` with a model-chosen length. Under ``uniqueItems`` each item is decoded to
        differ from the earlier ones (scalar items) or the array holds at most one item (objects, arrays, unions)."""
        items = schema.get("items", True)
        lo = int(schema.get("minItems", 0))
        hi = min(int(schema.get("maxItems", self.max_array_items)), max(self.max_array_items, lo))
        unique = bool(schema.get("uniqueItems"))
        if unique and hi > 1:
            distinct = self._distinct_values(items, hi)
            if distinct is None and lo > 1:
                raise StructuredDecodeError("uniqueItems with minItems > 1 needs scalar items (object/array/union "
                                            "items cannot be kept apart)")
            hi = max(1, lo) if distinct is None else distinct
            if hi < lo:
                raise StructuredDecodeError(f"uniqueItems: only {hi} distinct items exist, minItems is {lo}")
        self.force("[")
        out: list = []
        while len(out) < hi:
            if len(out) >= lo:
                opts = ["]", self._opener(items)] if not out else [", ", "]"]
                stop = self.pick(opts) == (0 if not out else 1)
                if stop:
                    break
            if out:
                self.force(", ")
            out.append(self.value(items, after=",", exclude=out if unique else ()))
        self.force("]")
        return out

    @staticmethod
    def _opener(schema: Any) -> str:
        schema = _schema(schema)
        if "oneOf" in schema or "anyOf" in schema or schema.get("type") == "object":
            return "{"
        t = schema.get("type")
        return {"string": '"', "array": "[", "boolean": "true", "null": "null"}.get(t if isinstance(t, str) else "", "1")

    def _union(self, branches: Sequence[Mapping[str, Any]], after: str) -> Any:
        disc = _discriminator(branches)
        if disc is None:
            return self.value(branches[0], after)
        opts = ["{" + json.dumps(disc) + ": " + json.dumps(b["properties"][disc]["const"]) for b in branches]
        i = self.choose(opts)
        b = branches[i]
        return self._object(b, prefilled={disc: b["properties"][disc]["const"]}, opened=True)


def _discriminator(branches: Sequence[Mapping[str, Any]]) -> Optional[str]:
    if not branches or not all(b.get("type") == "object" for b in branches):
        return None
    first = branches[0].get("properties", {})
    for k in first:
        if all("const" in b.get("properties", {}).get(k, {}) for b in branches) and \
                len({json.dumps(b["properties"][k]["const"]) for b in branches}) == len(branches) and \
                all(next(iter(b.get("properties", {}))) == k for b in branches):
            return k
    return None
