"""Bits-per-byte on gold answers, per held-out category (docs/RESEARCH_2026-12.md §3; Track H §1.1, §3.C).

The tournament's decision metric. Each item is a *context* and a gold *target*
(a gold answer, a continuation, a gold ``m63.actions/v1`` envelope, ...). The
model is scored only on the target:

    BPB(category) = sum over items of NLL(target | context) in nats
                    / (ln 2 * sum over items of UTF-8 bytes of the target text)

Dividing by bytes instead of tokens makes the metric independent of the
tokenizer (a tokenizer tournament can compare vocabularies), and scoring gold
answers instead of the whole held-out stream is what raised small-to-large
decision accuracy in *Signal and Noise* (GSM8K 46 -> 77, MATH 51 -> 90).

Suite file format (JSON Lines, one item per line; :func:`load_bpb_jsonl`):

* text form, tokenized by the caller's tokenizer (byte-level by default)::

    {"category": "math/gsm8k", "context": "Question: ...\\nAnswer:", "target": " 42", "id": "gsm8k-17"}

  ``target_bytes`` is ``len(target.encode("utf-8"))``; an empty context
  becomes the tokenizer's ``<|bos|>``.
* pre-tokenized form, for any tokenizer::

    {"category": "code/humaneval", "context_ids": [..], "target_ids": [..], "target_bytes": 57}

  where ``target_bytes`` is the UTF-8 length of the text the target IDs decode to. An optional
  ``target_digest`` (:func:`text_digest` of that text; text items get it automatically) lets a tokenizer
  tournament check that every candidate's suite scores the same gold texts.

Checks: a category, a non-empty context and target, IDs inside the vocabulary,
``target_bytes >= 1``, and context + target within ``max_len`` positions
(the context is left-truncated to fit; a target that alone does not fit is an
error, never silently cut).

Synthetic fixtures (smoke tests only; a report built on them is not
decision-grade): ``synthetic/progression`` and ``synthetic/recall`` use the
model's own token space (the distribution of ``trainer.synthetic_batch``, plus
multi-query associative recall); ``orchestrator/actions_v1`` holds gold
``m63.actions/v1`` envelopes for held-out synthetic timeline edits, and
``math/arithmetic`` holds gold sums, both as UTF-8 text through a byte-level
tokenizer. Real suites (OlmoBaseEval-Easy-style knowledge/math/code, gold
BFCL/When2Call and IFEval responses, domain held-out text) come from data
files in the format above.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

LN2 = math.log(2.0)


def text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def bits_per_byte(nll_nats: float, n_bytes: int) -> float:
    """``nll_nats / (ln 2 * n_bytes)``."""
    if n_bytes <= 0:
        raise ValueError("bits per byte needs at least one byte")
    return float(nll_nats) / (LN2 * n_bytes)


@dataclass(frozen=True)
class BPBItem:
    category: str
    context_ids: tuple[int, ...]
    target_ids: tuple[int, ...]
    target_bytes: int
    item_id: str = ""
    target_digest: str = ""  # sha256 prefix of the target text (text items): proves two tokenizations score one text

    def __post_init__(self) -> None:
        if not self.category:
            raise ValueError("BPB item needs a category")
        if not self.context_ids:
            raise ValueError(f"{self.item_id or self.category}: empty context (use a <|bos|> token)")
        if not self.target_ids:
            raise ValueError(f"{self.item_id or self.category}: empty target")
        if self.target_bytes < 1:
            raise ValueError(f"{self.item_id or self.category}: target_bytes must be >= 1")


@dataclass
class BPBSuite:
    items: list[BPBItem]
    name: str = "bpb"
    synthetic: bool = False  # built from synthetic fixtures: a smoke test, never decision-grade

    def categories(self) -> list[str]:
        return sorted({it.category for it in self.items})

    def by_category(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        for i, it in enumerate(self.items):
            out.setdefault(it.category, []).append(i)
        return dict(sorted(out.items()))

    def check(self, vocab_size: int, max_len: Optional[int] = None) -> None:
        if not self.items:
            raise ValueError("empty BPB suite")
        for it in self.items:
            ids = it.context_ids + it.target_ids
            if min(ids) < 0 or max(ids) >= vocab_size:
                raise ValueError(f"{it.item_id or it.category}: token IDs outside the vocabulary of {vocab_size}")
            if max_len is not None and len(it.target_ids) + 1 > max_len:
                raise ValueError(f"{it.item_id or it.category}: target of {len(it.target_ids)} tokens does not fit "
                                 f"in {max_len} positions")


@dataclass
class BPBScores:
    """Per-item summed NLL (nats) and target bytes, with per-category aggregates."""

    categories: dict[str, list[int]]
    nll: np.ndarray
    nbytes: np.ndarray
    ntokens: np.ndarray
    bpb: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.bpb = {c: bits_per_byte(float(self.nll[ix].sum()), int(self.nbytes[ix].sum()))
                    for c, ix in self.categories.items()}

    def overall(self) -> float:
        return bits_per_byte(float(self.nll.sum()), int(self.nbytes.sum()))

    def bootstrap(self, *, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0) -> dict[str, tuple[float, float]]:
        """Percentile CI of each category's BPB, resampling its items (the ratio is recomputed per draw)."""
        rng = np.random.default_rng(seed)
        out = {}
        for c, ix in self.categories.items():
            ix = np.asarray(ix)
            draws = rng.integers(0, ix.size, size=(n_boot, ix.size))
            vals = self.nll[ix][draws].sum(1) / (LN2 * self.nbytes[ix][draws].sum(1))
            lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
            out[c] = (float(lo), float(hi))
        return out


def fit_item(item: BPBItem, max_len: int) -> tuple[list[int], int]:
    """Token sequence (context + target) left-truncated to ``max_len``; returns (ids, target start index)."""
    ids = list(item.context_ids) + list(item.target_ids)
    if len(item.target_ids) + 1 > max_len:
        raise ValueError(f"{item.item_id or item.category}: target does not fit in {max_len} positions")
    cut = max(0, len(ids) - max_len)
    return ids[cut:], len(item.context_ids) - cut


@torch.no_grad()
def item_nlls(model: torch.nn.Module, items: Sequence[BPBItem], *, batch_size: int = 8, max_len: Optional[int] = None,
              loop_passes: Optional[int] = None, segmented: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Summed NLL (nats) of each item's target given its context, and the number of target tokens.

    Items are right-padded into batches; the model is causal, so padding never changes a score (tested).
    ``segmented=True`` scores with :meth:`~m63_omni.model.m63.M63Omni.forward_segmented`, so neural-memory
    updates happen after every complete ``memory.update_segment_tokens`` segment (the tournament's
    ``segmented_memory`` mode); the packed forward only ever reads the initial memory. Right padding is still
    safe there: a memory update after a segment only reaches later positions, and a segment that holds padding
    is followed by padding only.
    """
    if max_len is None:
        max_len = max(model.cfg.model.context_targets)
    was_training = model.training
    model.eval()
    nll = np.zeros(len(items), dtype=np.float64)
    ntok = np.zeros(len(items), dtype=np.int64)
    try:
        for s in range(0, len(items), batch_size):
            chunk = [fit_item(it, max_len) for it in items[s : s + batch_size]]
            T = max(len(ids) for ids, _ in chunk)
            inp = torch.zeros(len(chunk), T, dtype=torch.long)
            labels = torch.full((len(chunk), T), -100, dtype=torch.long)
            for b, (ids, start) in enumerate(chunk):
                inp[b, : len(ids)] = torch.tensor(ids)
                # position t predicts token t + 1: targets occupy start .. len(ids) - 1
                labels[b, start - 1 : len(ids) - 1] = torch.tensor(ids[start:])
            out = model.forward_segmented(inp, loop_passes=loop_passes) if segmented else model(inp, loop_passes=loop_passes)
            lp = F.cross_entropy(out.logits.float().transpose(1, 2), labels, ignore_index=-100, reduction="none")
            for b in range(len(chunk)):
                nll[s + b] = float(lp[b].sum())
                ntok[s + b] = int((labels[b] != -100).sum())
    finally:
        model.train(was_training)
    return nll, ntok


def score_suite(model: torch.nn.Module, suite: BPBSuite, *, batch_size: int = 8, max_len: Optional[int] = None,
                loop_passes: Optional[int] = None, segmented: bool = False) -> BPBScores:
    """Per-category BPB of ``suite``; ``segmented`` as in :func:`item_nlls`."""
    nll, ntok = item_nlls(model, suite.items, batch_size=batch_size, max_len=max_len, loop_passes=loop_passes,
                          segmented=segmented)
    nbytes = np.array([it.target_bytes for it in suite.items], dtype=np.int64)
    return BPBScores(suite.by_category(), nll, nbytes, ntok)


# ------------------------------------------------------------------ loading
def byte_tokenizer(vocab_size: int, special_tokens: int):
    """A merge-free byte-level BPE (IDs 0-255 are bytes) for a config's vocabulary layout."""
    from ..data.tokenizer import ByteBPETokenizer

    return ByteBPETokenizer([], vocab_size, special_tokens)


def _text_item(rec: dict, tokenizer: Any, where: str) -> BPBItem:
    ctx, tgt = rec.get("context", ""), rec.get("target")
    if not isinstance(ctx, str) or not isinstance(tgt, str) or not tgt:
        raise ValueError(f"{where}: 'context' must be a string and 'target' a non-empty string")
    if tokenizer is None:
        raise ValueError(f"{where}: text items need a tokenizer")
    context_ids = tokenizer.encode_ordinary(ctx) if ctx else []
    if not context_ids:
        context_ids = [tokenizer.bos_id]
    return BPBItem(str(rec["category"]), tuple(context_ids), tuple(tokenizer.encode_ordinary(tgt)),
                   len(tgt.encode("utf-8")), str(rec.get("id", "")), text_digest(tgt))


def parse_bpb_records(records: Iterable[dict], *, tokenizer: Any = None, vocab_size: Optional[int] = None,
                      max_len: Optional[int] = None, name: str = "bpb", source: str = "records") -> BPBSuite:
    items = []
    for n, rec in enumerate(records, 1):
        where = f"{source}:{n}"
        if not isinstance(rec, dict) or not rec.get("category"):
            raise ValueError(f"{where}: each item needs a 'category'")
        try:
            if "target_ids" in rec:
                for key in ("context_ids", "target_ids"):
                    if not isinstance(rec.get(key), list) or not all(isinstance(t, int) and not isinstance(t, bool)
                                                                     for t in rec[key]):
                        raise ValueError(f"'{key}' must be a list of integers")
                if not isinstance(rec.get("target_bytes"), int):
                    raise ValueError("pre-tokenized items need an integer 'target_bytes'")
                items.append(BPBItem(str(rec["category"]), tuple(rec["context_ids"]), tuple(rec["target_ids"]),
                                     rec["target_bytes"], str(rec.get("id", "")), str(rec.get("target_digest", ""))))
            else:
                items.append(_text_item(rec, tokenizer, where))
        except (ValueError, KeyError) as e:
            raise ValueError(f"{where}: {e}") from None
    suite = BPBSuite(items, name=name)
    if vocab_size is not None:
        suite.check(vocab_size, max_len)
    return suite


def load_bpb_jsonl(path: str | Path, *, tokenizer: Any = None, vocab_size: Optional[int] = None,
                   max_len: Optional[int] = None) -> BPBSuite:
    """Read a suite in the format of the module docstring."""
    path = Path(path)
    records = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{n}: invalid JSON ({e.msg})") from None
    return parse_bpb_records(records, tokenizer=tokenizer, vocab_size=vocab_size, max_len=max_len, name=path.stem,
                             source=str(path))


# --------------------------------------------------------- synthetic fixtures
def _render_ids(ids: Sequence[int]) -> int:
    """UTF-8 bytes of the space-separated decimal rendering of synthetic token IDs (" 12 18 24")."""
    return len("".join(f" {t}" for t in ids).encode("utf-8"))


def synthetic_progression_items(cfg: Any, n: int, *, seed: int = 0, context_len: int = 12, target_len: int = 6,
                                category: str = "synthetic/progression") -> list[BPBItem]:
    """Modular arithmetic progressions (the ``synthetic_batch`` training distribution): continue the sequence."""
    V = cfg.model.vocab_size - cfg.model.special_tokens
    g = random.Random(seed * 7919 + 17)
    out = []
    for i in range(n):
        start, step = g.randrange(V), g.randrange(1, 7)
        seq = [(start + step * j) % V for j in range(context_len + target_len)]
        tgt = seq[context_len:]
        out.append(BPBItem(category, tuple(seq[:context_len]), tuple(tgt), _render_ids(tgt), f"{category}/{i}"))
    return out


def synthetic_recall_items(cfg: Any, n: int, *, seed: int = 0, pairs: int = 6,
                           category: str = "synthetic/recall") -> list[BPBItem]:
    """Multi-query associative recall: ``k1 v1 ... kP vP kq`` -> gold ``vq`` (in-context recall signal)."""
    V = cfg.model.vocab_size - cfg.model.special_tokens
    g = random.Random(seed * 104729 + 3)
    out = []
    for i in range(n):
        keys = g.sample(range(V), pairs)
        vals = [g.randrange(V) for _ in range(pairs)]
        q = g.randrange(pairs)
        ctx = [t for kv in zip(keys, vals) for t in kv] + [keys[q]]
        out.append(BPBItem(category, tuple(ctx), (vals[q],), _render_ids([vals[q]]), f"{category}/{i}"))
    return out


def gold_envelope_examples(n: int, *, seed: int = 0) -> list[tuple[str, str]]:
    """(request, gold ``m63.actions/v1`` envelope JSON) pairs for synthetic timeline edits.

    Every envelope parses with :func:`~m63_omni.agent.schemas.parse_envelope` and its arguments validate
    against ``timeline.apply_edit@2``'s schema.
    """
    from ..agent.jsonschema_lite import validate
    from ..agent.schemas import parse_envelope
    from ..agent.timeline import APPLY_EDIT_ARGS_SCHEMA, TRANSITION_KINDS

    g = random.Random(seed * 31337 + 11)
    out = []
    for i in range(n):
        tl, clip = f"tl_{g.randrange(100)}", f"c_{g.randrange(1, 40)}"
        if g.random() < 0.5:
            a = g.randrange(0, 20) * 250
            b = a + g.randrange(4, 40) * 250
            request = f"Trim clip {clip} on timeline {tl} to {a}-{b} ms."
            ops = [{"op": "trim", "clip_id": clip, "start_ms": a, "end_ms": b}]
        else:
            kind, dur = g.choice([k for k in TRANSITION_KINDS if k != "cut"]), g.randrange(2, 20) * 50
            request = f"Add a {dur} ms {kind} after clip {clip} on timeline {tl}."
            ops = [{"op": "transition", "after_clip_id": clip, "kind": kind, "duration_ms": dur}]
        args = {"timeline_id": tl, "operations": ops}
        assert not validate(args, APPLY_EDIT_ARGS_SCHEMA)
        plan = f"p_{i}"
        env = {"schema_version": "m63.actions/v1", "plan_id": plan, "assistant_message": None,
               "calls": [{"tool": "timeline.apply_edit@2", "arguments": args, "idempotency_key": f"{plan}/call_1",
                          "timeout_class": "standard_media_edit", "verify": ["timeline_schema"]}],
               "budget": {"max_calls": 1, "max_repair_attempts": 1}, "escalation": {"required": False, "reason": None}}
        out.append((request, parse_envelope(env).to_json()))
    return out


def orchestrator_items(tokenizer: Any, n: int, *, seed: int = 0, category: str = "orchestrator/actions_v1") -> list[BPBItem]:
    """Gold ``m63.actions/v1`` envelopes as BPB targets (text through ``tokenizer``)."""
    recs = [{"category": category, "context": f"User: {req}\nAssistant: ", "target": env, "id": f"{category}/{i}"}
            for i, (req, env) in enumerate(gold_envelope_examples(n, seed=seed))]
    return parse_bpb_records(recs, tokenizer=tokenizer).items


def arithmetic_items(tokenizer: Any, n: int, *, seed: int = 0, category: str = "math/arithmetic") -> list[BPBItem]:
    g = random.Random(seed * 65537 + 5)
    recs = []
    for i in range(n):
        a, b = g.randrange(10, 500), g.randrange(10, 500)
        recs.append({"category": category, "context": f"Question: {a} + {b} = ?\nAnswer:", "target": f" {a + b}",
                     "id": f"{category}/{i}"})
    return parse_bpb_records(recs, tokenizer=tokenizer).items


def synthetic_suite(cfg: Any, n_per_category: int = 8, *, seed: int = 0, text: bool = True) -> BPBSuite:
    """All synthetic fixture categories for ``cfg`` (text categories need >= 256 regular token IDs)."""
    items = synthetic_progression_items(cfg, n_per_category, seed=seed) + synthetic_recall_items(cfg, n_per_category, seed=seed)
    if text and cfg.model.vocab_size - cfg.model.special_tokens >= 256:
        tok = byte_tokenizer(cfg.model.vocab_size, cfg.model.special_tokens)
        items += orchestrator_items(tok, n_per_category, seed=seed) + arithmetic_items(tok, n_per_category, seed=seed)
    suite = BPBSuite(items, name="synthetic", synthetic=True)
    suite.check(cfg.model.vocab_size, max(cfg.model.context_targets))
    return suite
