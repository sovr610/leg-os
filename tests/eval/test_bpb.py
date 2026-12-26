"""Bits-per-byte on gold answers per category (docs/RESEARCH_2026-12.md §3; Track H §1.1): numerics, causality,
padding invariance, the JSONL format and its checks, and the synthetic fixtures."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from m63_omni.agent.jsonschema_lite import validate
from m63_omni.agent.schemas import parse_envelope
from m63_omni.agent.timeline import APPLY_EDIT_ARGS_SCHEMA
from m63_omni.config import tiny
from m63_omni.eval.bpb import (BPBItem, BPBSuite, bits_per_byte, byte_tokenizer, fit_item, gold_envelope_examples, item_nlls,
                               load_bpb_jsonl, parse_bpb_records, score_suite, synthetic_progression_items,
                               synthetic_recall_items, synthetic_suite)
from m63_omni.model.m63 import M63Omni
from m63_omni.train.trainer import Trainer, synthetic_batch


class _Uniform(torch.nn.Module):
    """Stub LM with uniform next-token probabilities."""

    def __init__(self, vocab):
        super().__init__()
        self.cfg = SimpleNamespace(model=SimpleNamespace(context_targets=(1024,)))
        self.vocab = vocab

    def forward(self, ids, loop_passes=None):
        return SimpleNamespace(logits=torch.zeros(*ids.shape, self.vocab))


def test_bits_per_byte_numerics():
    assert bits_per_byte(math.log(2) * 10, 5) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        bits_per_byte(1.0, 0)
    V = 512
    items = [BPBItem("a", (1, 2), (3, 4, 5), 7), BPBItem("a", (9,), (8,), 2), BPBItem("b", (1,), (2, 3), 11)]
    sc = score_suite(_Uniform(V), BPBSuite(items))
    assert list(sc.ntokens) == [3, 1, 2]
    assert np.allclose(sc.nll, np.array([3, 1, 2]) * math.log(V))
    assert sc.bpb["a"] == pytest.approx(4 * math.log2(V) / 9)  # micro average: summed NLL over summed bytes
    assert sc.bpb["b"] == pytest.approx(2 * math.log2(V) / 11)
    assert sc.overall() == pytest.approx(6 * math.log2(V) / 20)
    ci = sc.bootstrap(n_boot=200)
    assert ci["b"][0] == pytest.approx(sc.bpb["b"]) and ci["a"][0] <= sc.bpb["a"] <= ci["a"][1]


@pytest.fixture
def lm():
    torch.manual_seed(0)
    return M63Omni(tiny(multimodal={"enabled": False})).eval()


def test_scores_are_causal_and_padding_invariant(lm):
    g = torch.Generator().manual_seed(3)
    ctx = tuple(int(x) for x in torch.randint(0, 448, (7,), generator=g))
    a, b = 17, 99
    whole = item_nlls(lm, [BPBItem("c", ctx, (a, b), 3)])[0][0]
    first = item_nlls(lm, [BPBItem("c", ctx, (a,), 1)])[0][0]
    second = item_nlls(lm, [BPBItem("c", ctx + (a,), (b,), 1)])[0][0]
    assert whole == pytest.approx(first + second, rel=1e-5)  # chain rule: target t sees only context + targets < t
    items = [BPBItem("c", tuple(int(x) for x in torch.randint(0, 448, (n,), generator=g)), (5, 6, 7)[: 1 + n % 3], 4)
             for n in (2, 9, 4, 13, 1)]
    batched, _ = item_nlls(lm, items, batch_size=5)
    single = np.array([item_nlls(lm, [it])[0][0] for it in items])
    assert np.allclose(batched, single, rtol=1e-5, atol=1e-5)
    assert lm.training is False


def test_text_items_count_utf8_bytes_of_the_gold_target(tmp_path):
    tok = byte_tokenizer(512, 64)
    path = tmp_path / "suite.jsonl"
    rows = [{"category": "chat/multilingual", "context": "Say hi:", "target": " héllo 日本", "id": "x1"},
            {"category": "code", "context": "", "target": "print(1)"},
            {"category": "code", "context_ids": [1, 2, 3], "target_ids": [4, 5], "target_bytes": 9}]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n")
    suite = load_bpb_jsonl(path, tokenizer=tok, vocab_size=512, max_len=64)
    assert suite.name == "suite" and suite.categories() == ["chat/multilingual", "code"]
    first = suite.items[0]
    assert first.target_bytes == len(" héllo 日本".encode("utf-8")) == 14 and len(first.target_ids) == 14  # bytes
    assert suite.items[1].context_ids == (tok.bos_id,)  # empty context -> <|bos|>
    assert suite.items[2].target_bytes == 9 and suite.by_category() == {"chat/multilingual": [0], "code": [1, 2]}


@pytest.mark.parametrize("record, msg", [
    ({"context": "a", "target": "b"}, "category"),
    ({"category": "c", "context": "a", "target": ""}, "non-empty"),
    ({"category": "c", "context_ids": [1], "target_ids": [2]}, "target_bytes"),
    ({"category": "c", "context_ids": [1], "target_ids": [2.5], "target_bytes": 1}, "list of integers"),
    ({"category": "c", "context_ids": [True], "target_ids": [2], "target_bytes": 1}, "list of integers"),
    ({"category": "c", "context_ids": [], "target_ids": [2], "target_bytes": 1}, "empty context"),
    ({"category": "c", "context_ids": [1], "target_ids": [2], "target_bytes": 0}, "target_bytes"),
    ({"category": "c", "context_ids": [1], "target_ids": [600], "target_bytes": 3}, "outside the vocabulary"),
    ({"category": "c", "context_ids": [1], "target_ids": list(range(70)), "target_bytes": 3}, "does not fit"),
])
def test_format_checks(record, msg):
    with pytest.raises(ValueError, match=msg):
        parse_bpb_records([record], tokenizer=byte_tokenizer(512, 64), vocab_size=512, max_len=64)


def test_bad_json_and_missing_tokenizer_name_the_line(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text('{"category": "a", "context_ids": [1], "target_ids": [2], "target_bytes": 1}\n{oops\n')
    with pytest.raises(ValueError, match=r"bad.jsonl:2"):
        load_bpb_jsonl(p)
    with pytest.raises(ValueError, match="tokenizer"):
        parse_bpb_records([{"category": "a", "context": "x", "target": "y"}])


def test_long_contexts_are_left_truncated_never_the_target():
    it = BPBItem("c", tuple(range(10)), (50, 51, 52), 3)
    ids, start = fit_item(it, 6)
    assert ids == [7, 8, 9, 50, 51, 52] and start == 3
    with pytest.raises(ValueError):
        fit_item(it, 3)


def test_synthetic_fixtures():
    cfg = tiny()
    V = cfg.model.vocab_size - cfg.model.special_tokens
    for it in synthetic_progression_items(cfg, 5):
        seq = it.context_ids + it.target_ids
        step = (seq[1] - seq[0]) % V
        assert all((seq[i + 1] - seq[i]) % V == step for i in range(len(seq) - 1))
        assert it.target_bytes == len("".join(f" {t}" for t in it.target_ids))
    for it in synthetic_recall_items(cfg, 5):
        ctx = it.context_ids
        keys, vals = ctx[:-1:2], ctx[1:-1:2]
        assert it.target_ids == (vals[keys.index(ctx[-1])],)
    for req, env in gold_envelope_examples(6):
        e = parse_envelope(env)
        assert e.calls[0].tool == "timeline.apply_edit@2" and not validate(dict(e.calls[0].arguments), APPLY_EDIT_ARGS_SCHEMA)
        assert e.calls[0].arguments["timeline_id"] in req
    suite = synthetic_suite(cfg, 3)
    assert suite.synthetic and suite.categories() == ["math/arithmetic", "orchestrator/actions_v1", "synthetic/progression",
                                                      "synthetic/recall"]
    arith = [it for it in suite.items if it.category == "math/arithmetic"]
    tok = byte_tokenizer(cfg.model.vocab_size, cfg.model.special_tokens)
    for it in arith:
        q = tok.decode(it.context_ids)
        a, b = (int(x) for x in q.split(":")[1].split("=")[0].split("+"))
        assert tok.decode(it.target_ids) == f" {a + b}"
    small = tiny(model={"vocab_size": 256, "special_tokens": 64})  # too few IDs for bytes: token categories only
    assert synthetic_suite(small, 2).categories() == ["synthetic/progression", "synthetic/recall"]


def test_bpb_tracks_learning_on_the_training_distribution():
    cfg = tiny(multimodal={"enabled": False})
    suite = BPBSuite(synthetic_progression_items(cfg, 8, seed=5))
    torch.manual_seed(0)
    model = M63Omni(cfg)
    before = score_suite(model, suite).bpb["synthetic/progression"]
    Trainer(model, lambda c: synthetic_batch(cfg, c, 4, 64), total_positions=4 * 64 * 30).fit(30)
    after = score_suite(model, suite).bpb["synthetic/progression"]
    assert after < 0.8 * before
