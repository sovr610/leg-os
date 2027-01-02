"""Regressions from the runtime bug scan: schema-guided decoding and speculative decoding."""

import json
import re

import pytest
import torch

from m63_omni.agent.jsonschema_lite import check_schema, validate
from m63_omni.config import tiny
from m63_omni.model.m63 import M63Omni
from m63_omni.runtime import speculative
from m63_omni.runtime.structured import (Regex, RegexConstraint, RegexUnsupported, SchemaDecoder,
                                         StructuredDecodeError)


class _CharTok:
    """Printable ASCII, one character per token, a few multi-character tokens and special IDs."""

    def __init__(self) -> None:
        self.texts = [chr(c) for c in range(32, 127)] + ["ab", "12", "N/", "/A", "Nn"] + [None] * 4
        self.vocab_size = len(self.texts)
        self.ids = {t: i for i, t in enumerate(self.texts) if t is not None and len(t) == 1}

    def is_special(self, i: int) -> bool:
        return self.texts[i] is None

    def token_bytes(self, i: int) -> bytes:
        return self.texts[i].encode()

    def encode_ordinary(self, s: str) -> list[int]:
        return [self.ids.get(c, 0) for c in s]


class _RandomSession:
    """Deterministic pseudo-random logits per position, optionally biased towards some token IDs."""

    def __init__(self, vocab: int, seed: int = 0, bias: dict | None = None) -> None:
        self.vocab, self.seed, self.pos, self.bias = vocab, seed, 0, bias or {}

    def _logits(self, pos: int) -> torch.Tensor:
        logits = torch.randn(self.vocab, generator=torch.Generator().manual_seed(self.seed * 100003 + pos))
        for t, b in self.bias.items():
            logits[t] += b
        return logits

    def next_logits(self) -> torch.Tensor:
        return self._logits(self.pos).view(1, -1)

    def feed(self, ids) -> None:
        self.pos += len(ids)

    def score(self, ids) -> float:
        lp, p = 0.0, self.pos
        for t in ids:
            lp += float(torch.log_softmax(self._logits(p), -1)[t])
            p += 1
        return lp


TOK = _CharTok()


def _decode(schema, seed, *, bias=None, temperature=0.0, **kw):
    d = SchemaDecoder(_RandomSession(TOK.vocab_size, seed, bias), TOK, temperature=temperature,
                      generator=torch.Generator().manual_seed(seed), **kw)
    value = d.value(schema)
    assert json.loads(d.text) == value
    return value


# ------------------------------------------------------------------ regex engine (ASCII semantics)
@pytest.mark.parametrize("pattern,text", [
    (r"^\S+$", "abc"), (r"^\D+$", "abc"), (r"^\W+$", "--"), (r"^\W+$", "WW"), (r"^[^\n]+$", "banana"),
    (r"^a\tb$", "atb"), (r"^a\tb$", "a\tb"), (r"^[\W_]+$", "_-"), (r"^[^\S]$", " "), (r"^[^\w]+$", "é"),
    (r"^[^\d]+$", "٣"), (r"^\w+$", "é"), (r"^\s$", "\x0b"), (r"^\x41\u00e9$", "Aé"), (r"^[\b]$", "\b"),
    (r"^a{$", "a{"), (r"^a{}$", "a{}"), (r"^a{x}$", "a{x}"), (r"^a{,2}$", "aa"), (r"^a{,}$", "aaaa"), (r"^a{2$", "a{2"),
    (r"^(?P<word>ab)+$", "abab"), (r"^a\\$", "a\\"),
])
def test_regex_engine_agrees_with_python_re_ascii(pattern, text):
    """Regression: \\D \\W \\S and control escapes were read as letters, \\s missed \\f \\v, and '{' that is no
    quantifier raised a plain ValueError."""
    ref = re.compile(pattern, re.ASCII)
    assert Regex(pattern).fullmatch(text) == bool(ref.fullmatch(text))


@pytest.mark.parametrize("pattern", [r"a*?", r"a+?", r"a??", r"a{1,2}?", r"a*+", r"a**", r"*a", r"{2}", r"a{3,2}",
                                     r"(?=a)", r"(?i)a", r"\bword", r"(a)\1", r"\e", r"[z-a]", r"[\d-z]", "a\\"])
def test_unsupported_or_invalid_patterns_raise_regex_unsupported(pattern):
    with pytest.raises(RegexUnsupported):
        Regex(pattern)


def test_negated_classes_decode_schema_valid_strings():
    schemas = [{"type": "string", "pattern": r"^\W+$", "minLength": 1, "maxLength": 4},
               {"type": "string", "pattern": r"^[^\n]+$", "minLength": 1, "maxLength": 6},
               {"type": "string", "pattern": r"^\S\D\s?$"}]
    for schema in schemas:
        for seed in range(10):
            assert validate(_decode(schema, seed, max_string_chars=8), schema) == []
    assert SchemaDecoder(None, TOK)._allowed(RegexConstraint(r"^[^\n]+$", 1, 8), "")[TOK.ids["n"]]


def test_pattern_the_decoder_cannot_write_raises_up_front():
    with pytest.raises(StructuredDecodeError, match="without escapes"):
        _decode({"type": "string", "pattern": r"^a\tb$"}, 0)


def test_min_length_never_admits_a_dead_end_prefix():
    """Regression: viability ignored minLength, so 'N' (only completion 'N/A', 3 < 4 characters) was admitted and
    the forced completion raised ValueError."""
    schema = {"type": "string", "pattern": r"^(?:N/A|[0-9]{4,8})$", "minLength": 4}
    c = RegexConstraint(schema["pattern"], 4, 64)
    assert not c.viable("N") and c.viable("1") and c.viable("123")
    for seed in range(5):
        assert validate(_decode(schema, seed, bias={TOK.ids["N"]: 20.0, TOK.texts.index("N/"): 20.0}), schema) == []


# ------------------------------------------------------------------ schema keywords
KEYWORD_SCHEMAS = {
    "exclusiveMinimum": {"type": "object", "required": ["n"],
                         "properties": {"n": {"type": "integer", "minimum": 0, "exclusiveMinimum": 0, "maximum": 3}}},
    "exclusiveMaximum": {"type": "object", "required": ["n"],
                         "properties": {"n": {"type": "integer", "minimum": 0, "maximum": 3, "exclusiveMaximum": 3}}},
    "fractional bounds": {"type": "number", "minimum": 0.5, "exclusiveMaximum": 2.5},
    "uniqueItems booleans": {"type": "array", "items": {"type": "boolean"}, "minItems": 2, "maxItems": 2,
                             "uniqueItems": True},
    "uniqueItems integers": {"type": "array", "items": {"type": "integer", "minimum": 1, "maximum": 3},
                             "minItems": 3, "maxItems": 4, "uniqueItems": True},
    "uniqueItems strings": {"type": "array", "items": {"type": "string", "pattern": "^(a|b|ab)$"}, "minItems": 3,
                            "uniqueItems": True},
    "uniqueItems enum": {"type": "array", "items": {"enum": ["x", 1, True, None]}, "minItems": 4, "uniqueItems": True},
    "uniqueItems objects": {"type": "array", "uniqueItems": True, "maxItems": 3,
                            "items": {"type": "object", "required": ["a"], "properties": {"a": {"type": "boolean"}}}},
    "minProperties": {"type": "object", "minProperties": 1, "properties": {"a": {"type": "boolean"}}},
    "required w/o property": {"type": "object", "required": ["x"], "additionalProperties": {"type": "integer"}},
    "required, any value": {"type": "object", "required": ["x"], "properties": {"y": True}, "minProperties": 2},
}


@pytest.mark.parametrize("name", sorted(KEYWORD_SCHEMAS))
def test_decoded_values_honour_every_validator_keyword(name):
    """Regression: exclusiveMinimum/exclusiveMaximum, uniqueItems, minProperties and required names declared only
    through additionalProperties were ignored, so decoded values failed their own schema."""
    schema = KEYWORD_SCHEMAS[name]
    check_schema(schema)
    for seed in range(12):
        value = _decode(schema, seed, temperature=2.0)
        assert validate(value, schema) == [], (value, seed)


@pytest.mark.parametrize("schema", [
    {"type": "integer", "exclusiveMinimum": 3, "maximum": 3},
    {"type": "array", "items": {"type": "boolean"}, "minItems": 3, "uniqueItems": True},
    {"type": "array", "items": {"type": "object"}, "minItems": 2, "uniqueItems": True},
    {"type": "object", "minProperties": 2, "additionalProperties": False, "properties": {"a": {"type": "boolean"}}},
    {"type": "object", "required": ["x"], "additionalProperties": False},
    {"type": "object", "required": ["a", "b"], "maxProperties": 1,
     "properties": {"a": {"type": "boolean"}, "b": {"type": "boolean"}}},
    {"type": "object", "required": ["Bad"], "propertyNames": {"pattern": "^[a-z]+$"}},
])
def test_unsatisfiable_keywords_raise_structured_decode_error(schema):
    check_schema(schema)
    with pytest.raises(StructuredDecodeError):
        _decode(schema, 0)


def test_planner_arguments_validate_with_exclusive_bounds_and_unique_items():
    """End to end: planned tool arguments failed the tool's own schema (exclusiveMinimum / uniqueItems)."""
    from m63_omni.agent import ToolRegistry, ToolSpec
    from m63_omni.agent.orchestrator import ContextBundle
    from m63_omni.data.tokenizer import train_bpe
    from m63_omni.runtime.planner import ModelPlanner, PlannerConfig
    from m63_omni.runtime.session import Session

    c = tiny()
    tok = train_bpe(['{"tool": "retry.set@1", "arguments": {"count": 1}}', "set retries"] * 6,
                    c.model.vocab_size, c.model.special_tokens)
    torch.manual_seed(0)
    lm = M63Omni(tiny(multimodal={"enabled": False})).eval()
    schema = {"type": "object", "additionalProperties": False, "required": ["count", "flags"],
              "properties": {"count": {"type": "integer", "exclusiveMinimum": 0, "maximum": 3},
                             "flags": {"type": "array", "items": {"type": "boolean"}, "minItems": 2, "maxItems": 2,
                                       "uniqueItems": True}}}
    reg = ToolRegistry()
    reg.register(ToolSpec("retry.set", 1, schema, lambda a, ctx: {"ok": True}, permissions=frozenset(),
                          timeout_class="interactive"))
    calls = []
    for seed in range(3):
        b = ContextBundle(run_id="r", step=1, mode="initial", request={"text": "set retries", "trust": "user"},
                          tenant_id="t", session_id="s", branch_id="main", plan_id_hint="s/main/r/plan_1", artifacts=(),
                          tools=tuple(reg.manifest()), verifiers=(), observations=(),
                          remaining_budget={"calls": 2, "repair_attempts": 0, "cost": 10.0})
        env = ModelPlanner(Session(lm, "t", "s"), tok, PlannerConfig(temperature=1.5, max_calls=2),
                           generator=torch.Generator().manual_seed(seed))(b)
        calls += env["calls"]
    assert calls and all(validate(call["arguments"], schema) == [] for call in calls)


# ------------------------------------------------------------------ speculative decoding
def _deep(perturb: bool):
    torch.manual_seed(0)
    cfg = tiny(multimodal={"enabled": False}, mtp={"layers": 3, "draft_tokens": 3})
    model = M63Omni(cfg).eval()
    if perturb:  # so greedy output is not one repeated token
        with torch.no_grad():
            for w in model.parameters():
                if w.dim() >= 2:
                    w.add_(torch.randn_like(w) * 0.2)
    return cfg, model


@pytest.mark.parametrize("prompt_len", [1, 2])
@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_mtp_cache_drafter_handles_prompts_shorter_than_the_draft(prompt_len, temperature):
    """Regression: with a prompt of at most draft_tokens - 2 tokens the MTP-cache drafter indexed a depth that had
    committed nothing (TypeError); it must equal the full-recompute drafter."""
    cfg, model = _deep(perturb=True)
    p = torch.randint(0, cfg.model.vocab_size - cfg.model.special_tokens, (1, prompt_len),
                      generator=torch.Generator().manual_seed(1))
    runs = [speculative.generate(model, p, 9, draft_tokens=3, temperature=temperature, use_mtp_cache=c,
                                 generator=torch.Generator().manual_seed(7)) for c in (False, True)]
    (a, ca, sa), (b, cb, sb) = runs
    assert a.tolist() == b.tolist() and sa.accept_history == sb.accept_history
    assert ca.next_pos == cb.next_pos == prompt_len + 9
    if temperature == 0:
        assert b.tolist() == speculative.generate(model, p, 9)[0].tolist()
    h = torch.randn(prompt_len, cfg.model.hidden_size)
    ids = p[0].tolist() + [3]
    with torch.no_grad():
        full, fq = speculative._draft(model, h, ids, 3, 1.0, torch.Generator().manual_seed(2))
        cached, cq, _ = speculative._draft_cached(model, speculative.MTPCache(), h, ids, 3, 1.0,
                                                  torch.Generator().manual_seed(2))
    assert full == cached
    for x, y in zip(fq, cq):
        torch.testing.assert_close(x, y, atol=1e-5, rtol=1e-5)


def test_eos_leaves_the_cache_at_prompt_plus_output(monkeypatch):
    """Regression: on EOS the target-only path never committed the EOS and the speculative path kept accepted drafts
    after it; both must leave the cache at exactly prompt + output (EOS included)."""
    cfg, model = _deep(perturb=True)
    T = 10
    p = torch.randint(0, cfg.model.vocab_size - cfg.model.special_tokens, (1, T), generator=torch.Generator().manual_seed(0))
    ref = speculative.generate(model, p, 12)[0].tolist()
    eos = ref[2]
    assert ref.index(eos) == 2, ref

    def oracle(m, mc, h, ids, k, t, gen, trust=None):  # a perfect drafter: every draft is accepted, EOS included
        done = len(ids) - T
        return ref[done:done + k], [None] * k, 0

    a, ca, _ = speculative.generate(model, p, 12, eos_id=eos)
    monkeypatch.setattr(speculative, "_draft_cached", oracle)
    b, cb, _ = speculative.generate(model, p, 12, draft_tokens=3, eos_id=eos)
    assert a.tolist() == b.tolist() == ref[:3]
    assert ca.next_pos == cb.next_pos == T + 3
    nxt = torch.tensor([[ref[3]]])
    with torch.no_grad():
        fresh = model(torch.cat([p, a.view(1, -1), nxt], 1)).logits[:, -1]
        torch.testing.assert_close(model.step(nxt, ca).logits[:, -1], fresh, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(model.step(nxt, cb).logits[:, -1], fresh, atol=1e-4, rtol=1e-4)
