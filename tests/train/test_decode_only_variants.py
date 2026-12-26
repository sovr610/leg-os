"""Decode-time ablation arms (reasoning budget, compaction) are skipped by the text tournament, never ranked as ties."""

import json
from pathlib import Path

from m63_omni.cli import main
from m63_omni.config import tiny
from m63_omni.train.tournament import _only_decode_time, _unexercised, build_candidates, run_tournament

VARIANTS = Path(__file__).resolve().parents[2] / "configs" / "tournament"


def _cands(*names):
    return build_candidates(tiny(), [VARIANTS / f"{n}.yaml" for n in names])


def test_research_arms_map_onto_the_tiny_base():
    by = {c.name: c.cfg for c in _cands("reasoning_128", "reasoning_512", "compaction_heuristic", "compaction_trained")}
    assert by["reasoning_128"].runtime.reasoning_budget_tokens == 128
    assert by["reasoning_512"].runtime.reasoning_budget_tokens == 512
    assert by["compaction_heuristic"].runtime.compaction and by["compaction_heuristic"].runtime.compactor == "heuristic"
    assert by["compaction_trained"].runtime.compactor == "trained"
    assert all(c.model.hidden_size == 64 for c in by.values())


def test_decode_only_variants_are_skipped_with_a_reason():
    rep = run_tournament(_cands("ratio_3to1", "reasoning_128", "compaction_heuristic"), steps=1, batch=2, eval_batches=1)
    assert {r.name for r in rep.results} == {"ratio_3to1"}
    assert set(rep.skipped) == {"reasoning_128", "compaction_heuristic"}
    assert "decode-time" in rep.skipped["reasoning_128"] and "runtime.reasoning_budget_tokens" in rep.skipped["reasoning_128"]


def test_mixed_variants_run_with_a_note():
    ov = {"moe": {"top_k": 1}, "runtime": {"reasoning_budget_tokens": 8}, "mtp": {"adaptive_draft": True}}
    assert not _only_decode_time(ov) and _only_decode_time({"runtime": {"compaction": True}})
    assert not _only_decode_time({"runtime": {"kv_dtype": "fp8"}})  # other runtime keys are not decode-only
    notes = _unexercised(ov, segmented_memory=False)
    assert any("decode-time" in n and "mtp.adaptive_draft" in n and "runtime.reasoning_budget_tokens" in n for n in notes)


def test_verbosity_gate_cli(tmp_path, capsys):
    ref = tmp_path / "ref.jsonl"
    cand = tmp_path / "cand.jsonl"
    rows = [{"suite": "action", "id": f"q{i}", "completion_tokens": 40 + i % 7, "correct": True} for i in range(30)]
    ref.write_text("\n".join(json.dumps(r) for r in rows))
    cand.write_text("\n".join(json.dumps({**r, "completion_tokens": int(r["completion_tokens"] * 1.4)}) for r in rows))
    assert main(["verbosity-gate", "--reference", str(ref), "--candidate", str(ref)]) == 0
    assert main(["verbosity-gate", "--reference", str(ref), "--candidate", str(cand), "--json", str(tmp_path / "r.json")]) == 1
    assert json.loads((tmp_path / "r.json").read_text())["verdict"] == "fail"
    assert "FAIL" in capsys.readouterr().out


def test_compaction_eval_cli(tmp_path):
    out = tmp_path / "c.json"
    assert main(["compaction-eval", "--json", str(out)]) == 0
    assert json.loads(out.read_text())["passed"]
