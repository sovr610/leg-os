"""The verbosity gate fails closed when the candidate drops reference items (RESEARCH_2026-12.md §11, Track G G2)."""

import json

import pytest

from m63_omni.cli import main
from m63_omni.eval.verbosity import (
    LengthSample,
    SamplePairing,
    VerbosityGate,
    evaluate_verbosity,
    pair_by_id,
    pair_samples,
)


def _samples(lengths, prefix="q"):
    return [LengthSample(n, True, f"{prefix}{i}") for i, n in enumerate(lengths)]


def test_pairing_counts_what_it_cannot_pair():
    ref = _samples([40 + i % 7 for i in range(30)])
    cand = [s for s in ref if s.item_id not in {"q3", "q17"}] + [LengthSample(5, True, "zz")]
    p = pair_samples(ref, cand)
    assert isinstance(p, SamplePairing) and p.missing == ["q3", "q17"] and p.extra == ["zz"]
    assert len(p.reference) == len(p.candidate) == 28 and p.coverage == pytest.approx(28 / 30)
    assert [s.item_id for s in p.reference] == [s.item_id for s in p.candidate]
    assert pair_by_id(ref, cand) == (p.reference, p.candidate)  # the old helper keeps its shape


@pytest.mark.parametrize("side", ["reference", "candidate"])
def test_duplicate_or_missing_ids_are_rejected(side):
    good = _samples([10, 11, 12])
    dup = good + [LengthSample(99, True, "q1")]
    args = (dup, good) if side == "reference" else (good, dup)
    with pytest.raises(ValueError, match=f"duplicate {side}"):
        pair_samples(*args)
    with pytest.raises(ValueError, match="needs an id"):
        pair_samples([LengthSample(3)], good)


def test_missing_long_generations_fail_the_gate_by_default():
    # the candidate engine timed out on the five longest prompts; the survivors alone look unchanged
    lengths = [40 + i % 7 for i in range(40)] + [900 + i for i in range(5)]
    ref = _samples(lengths)
    cand = [s for s in ref if s.tokens < 900]
    p = pair_samples(ref, cand)
    survivors = VerbosityGate().evaluate(p.reference, p.candidate, suite="long")
    assert survivors.verdict == "pass"  # what the gate saw before: it passed on the survivors
    rep = evaluate_verbosity({"long": p})
    (r,) = rep.results
    assert rep.verdict == "fail" and r.missing == 5 and r.coverage == pytest.approx(40 / 45)
    assert any("40 of 45" in why for why in r.reasons)
    md = rep.to_markdown()
    assert "| missing |" in md and "| 5 |" in md
    # a looser coverage threshold is explicit, and the missing count is still reported
    loose = evaluate_verbosity({"long": p}, VerbosityGate(min_coverage=0.8))
    assert loose.verdict == "pass" and any("missing 5 of 45" in why for why in loose.results[0].reasons)


def test_an_empty_candidate_suite_fails_rather_than_staying_inconclusive():
    p = pair_samples(_samples([40] * 25), [])
    assert evaluate_verbosity({"action": p}).verdict == "fail"
    assert evaluate_verbosity({"action": ([], [])}).verdict == "inconclusive"  # no reference items: unchanged


def test_min_coverage_is_validated():
    with pytest.raises(ValueError, match="min_coverage"):
        VerbosityGate(min_coverage=1.5)


def test_cli_fails_on_dropped_items_and_accepts_min_coverage(tmp_path, capsys):
    rows = [{"suite": "action", "id": f"q{i}", "completion_tokens": 40 + i % 7, "correct": True} for i in range(30)]
    ref, cand = tmp_path / "ref.jsonl", tmp_path / "cand.jsonl"
    ref.write_text("\n".join(json.dumps(r) for r in rows))
    cand.write_text("\n".join(json.dumps(r) for r in rows[:-2]))  # two items missing
    assert main(["verbosity-gate", "--reference", str(ref), "--candidate", str(cand), "--json", str(tmp_path / "r.json")]) == 1
    out = json.loads((tmp_path / "r.json").read_text())
    assert out["verdict"] == "fail" and out["results"][0]["missing"] == 2
    assert main(["verbosity-gate", "--reference", str(ref), "--candidate", str(cand), "--min-coverage", "0.9"]) == 0
    assert "missing 2 of 30" in capsys.readouterr().out
