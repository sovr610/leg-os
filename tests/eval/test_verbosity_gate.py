"""Verbosity (output-length) and post-quantisation acceptance gates (docs/RESEARCH_2026-12.md §11, §14 #9 / #23)."""

import json

import pytest
import torch

from m63_omni.config import tiny
from m63_omni.eval.verbosity import (
    AcceptanceGate,
    LengthSample,
    VerbosityGate,
    completion_lengths,
    evaluate_verbosity,
    load_samples,
    pair_by_id,
    round_state_,
    round_to,
)
from m63_omni.model.cache import GDNLayerState, KVLayerState
from m63_omni.model.m63 import M63Omni
from m63_omni.runtime.speculative import SpecStats


def _samples(lengths, correct=None):
    return [LengthSample(n, None if correct is None else correct[i], str(i)) for i, n in enumerate(lengths)]


def _lengths(n=60, base=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [int(base + x) for x in torch.randint(-10, 11, (n,), generator=g)]


# --------------------------------------------------------------------- gate
def test_identical_lengths_pass():
    ref = _lengths()
    r = VerbosityGate().evaluate(_samples(ref, [True] * 60), _samples(ref, [True] * 60), suite="action")
    assert r.verdict == "pass" and r.drift == 0.0 and r.ci == (0.0, 0.0) and r.equal_accuracy


def test_nemotron_style_drift_fails_even_at_equal_accuracy():
    """FP16 state: accuracy flat, completions +37% longer. An accuracy gate passes this; the verbosity gate must not."""
    ref = _lengths()
    longer = [round(n * 1.37) for n in ref]
    ok = [i % 3 != 0 for i in range(60)]
    r = VerbosityGate().evaluate(_samples(ref, ok), _samples(longer, ok))
    assert r.verdict == "fail" and r.drift == pytest.approx(0.37, abs=0.03) and r.equal_accuracy
    shorter = VerbosityGate().evaluate(_samples(ref), _samples([round(n * 0.8) for n in ref]))
    assert shorter.verdict == "fail" and shorter.drift < -0.05  # the gate is two-sided


def test_noisy_or_small_samples_are_inconclusive():
    ref = _lengths(n=60)
    noisy = [n + (12 if i % 2 else -11) for i, n in enumerate(_lengths(n=60, seed=1))]
    r = VerbosityGate().evaluate(_samples(ref), _samples(noisy))
    assert r.verdict in ("inconclusive", "fail")
    if r.verdict == "inconclusive":
        assert r.ci[0] < -0.05 or r.ci[1] > 0.05
    few = VerbosityGate().evaluate(_samples(ref[:5]), _samples(ref[:5]))
    assert few.verdict == "inconclusive" and "min_items" in few.reasons[0]


def test_accuracy_drop_fails_and_unequal_accuracy_is_flagged():
    ref = _lengths()
    good = [True] * 60
    worse = [i % 10 != 0 for i in range(60)]  # -10 points
    r = VerbosityGate().evaluate(_samples(ref, good), _samples(ref, worse))
    assert r.verdict == "fail" and any("accuracy" in x for x in r.reasons)
    slight = [i != 0 for i in range(60)]  # -1.7 points: within the drop allowance but not "equal accuracy"
    r2 = VerbosityGate().evaluate(_samples(ref, good), _samples(ref, slight))
    assert r2.verdict == "pass" and r2.equal_accuracy is False and any("not compared at equal accuracy" in x for x in r2.reasons)


def test_gate_is_paired_and_the_report_aggregates_suites():
    with pytest.raises(ValueError, match="paired"):
        VerbosityGate().evaluate(_samples([1, 2]), _samples([1]))
    with pytest.raises(ValueError, match="same order"):
        VerbosityGate().evaluate([LengthSample(3, None, "a"), LengthSample(4, None, "b")],
                                 [LengthSample(3, None, "b"), LengthSample(4, None, "a")])
    ref = _lengths()
    rep = evaluate_verbosity({"action": (_samples(ref), _samples(ref)),
                              "long": (_samples(ref), _samples([n * 2 for n in ref]))})
    assert rep.verdict == "fail" and [r.verdict for r in rep.results] == ["pass", "fail"]
    md = rep.to_markdown()
    assert "Verbosity gate: FAIL" in md and "action" in md and rep.to_dict()["verdict"] == "fail"


def test_load_samples_reads_engine_output(tmp_path):
    path = tmp_path / "cand.jsonl"
    recs = [{"suite": "action", "id": f"q{i}", "completion_tokens": 30 + i, "correct": True} for i in range(3)]
    recs.append({"suite": "long", "id": "l0", "completion_tokens": 900})
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    s = load_samples(path)
    assert [x.tokens for x in s["action"]] == [30, 31, 32] and s["long"][0].correct is None
    ref, cand = pair_by_id(list(reversed(s["action"])), s["action"])
    assert [x.item_id for x in ref] == [x.item_id for x in cand] == ["q2", "q1", "q0"]
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"completion_tokens": -1}) + "\n")
    with pytest.raises(ValueError, match="completion_tokens"):
        load_samples(bad)


# ---------------------------------------------------------- state precision
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_round_to_nearest_and_stochastic(dtype):
    x = torch.randn(4096, generator=torch.Generator().manual_seed(0)) * 3
    torch.testing.assert_close(round_to(x, dtype), x.to(dtype).float(), atol=0, rtol=0)
    g = torch.Generator().manual_seed(1)
    draws = torch.stack([round_to(x, dtype, stochastic=True, generator=g) for _ in range(400)])
    assert torch.equal(draws.to(dtype).float(), draws)  # every draw is representable in the low precision
    lo = torch.minimum(x.to(dtype).float(), draws.min(0).values)
    hi = torch.maximum(x.to(dtype).float(), draws.max(0).values)
    assert (hi - lo <= (x.abs() * 2 ** -7 + 1e-6) * (4 if dtype == torch.bfloat16 else 1)).all()  # two neighbours only
    bias_sr = (draws.mean(0) - x).abs().mean()
    bias_rne = (round_to(x, dtype) - x).abs().mean()
    assert bias_sr < 0.25 * bias_rne  # unbiased in expectation, unlike round-to-nearest's per-element error
    torch.testing.assert_close(round_to(x, dtype, stochastic=True, generator=torch.Generator().manual_seed(9)),
                               round_to(x, dtype, stochastic=True, generator=torch.Generator().manual_seed(9)))


def test_round_state_touches_only_recurrent_state(model, rand_ids):
    out = model.prefill(rand_ids(model.cfg, 1, 12))
    cache = out.cache
    before = [s.clone() if s is not None else None for s in cache.layers]
    round_state_(cache, torch.float16)
    for b, a in zip(before, cache.layers):
        if isinstance(a, GDNLayerState):
            assert torch.equal(a.recurrent, b.recurrent.to(torch.float16).float()) and torch.equal(a.conv, b.conv)
            assert a.recurrent.dtype == torch.float32
        elif isinstance(a, KVLayerState):
            assert torch.equal(a.k, b.k) and torch.equal(a.v, b.v)


def test_completion_lengths_fp32_reference_against_itself_and_reduced_state(model, rand_ids):
    prompts = [rand_ids(model.cfg, 1, 6, seed=s)[0].tolist() for s in range(4)]
    eos = int(model.prefill(torch.tensor([prompts[0]])).logits[0, -1].argmax())  # a token greedy decoding hits
    a = completion_lengths(model, prompts, max_new_tokens=8, eos_id=eos)
    b = completion_lengths(model, prompts, max_new_tokens=8, eos_id=eos)
    assert [s.tokens for s in a] == [s.tokens for s in b] and a[0].tokens == 1
    c = completion_lengths(model, prompts, max_new_tokens=8, eos_id=eos, state_dtype=torch.bfloat16, stochastic=True,
                           score=lambda i, toks: len(toks) > 0)
    assert all(1 <= s.tokens <= 8 and s.correct for s in c)
    r = VerbosityGate(min_items=1).evaluate(a, b)
    assert r.verdict == "pass"


# ----------------------------------------------------------- acceptance gate
def _stats(steps, accepted, drafted):
    return SpecStats(steps=steps, accepted=accepted, drafted=drafted)


def test_acceptance_gate():
    ref = [_stats(10, 15, 20), _stats(10, 13, 20)]  # mean acceptance length 2.4
    assert AcceptanceGate().evaluate(ref, [_stats(20, 27, 40)]).passed  # 2.35: -2%
    drop = AcceptanceGate().evaluate(ref, [_stats(20, 20, 40)])  # 2.0: -17%
    assert not drop.passed and "acceptance length" in drop.reasons[0]
    zero = AcceptanceGate().evaluate(ref, [_stats(20, 0, 40)])  # draft weights silently skipped
    assert not zero.passed and any("was ever accepted" in r for r in zero.reasons)


def test_config_knobs_do_not_change_reference_defaults():
    assert not tiny().mtp.adaptive_draft and tiny().mtp.adaptive_min_draft == 1
    torch.manual_seed(0)
    m = M63Omni(tiny(multimodal={"enabled": False})).eval()
    assert m.mtp is not None
