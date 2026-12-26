"""Tournament protocol of docs/RESEARCH_2026-12.md §3 (Track H §3.C): BPB vector, noise model with checkpoint noise,
end-of-decay cooldown branches, merge readouts, post-SFT readout, non-inferiority floors, SNR flags, and training
variants (Muon, batch/LR priors, schedules) applied relative to their parent config."""

import json
from pathlib import Path

import pytest
import torch

from m63_omni.config import load_config, tiny
from m63_omni.eval.bpb import BPBSuite, synthetic_progression_items, synthetic_suite
from m63_omni.model.m63 import M63Omni
from m63_omni.train.sft_readout import make_sft_readout
from m63_omni.train.tournament import (CandidateResult, _apply_floors, _pareto, build_candidates, run_tournament,
                                       write_report)
from m63_omni.train.trainer import Trainer, synthetic_batch

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ROOT / "configs" / "tournament"
FAST = dict(batch=2, eval_batches=1, timing_repeats=1)


def _cands(*names, base=None):
    return build_candidates(base or tiny(), [VARIANTS / f"{n}.yaml" for n in names])


def test_default_run_is_the_original_algorithm():
    cands = _cands("ratio_3to1", "memory_off")
    rep = run_tournament(cands, steps=3, batch=2, eval_batches=2, timing_repeats=1)
    # the pre-protocol runner, written out: one seed, positions budget, the config's schedule, final checkpoint
    cfg = cands[0].cfg.replace(multimodal={"enabled": False})
    torch.manual_seed(0)
    model = M63Omni(cfg)
    Trainer(model, lambda cur: synthetic_batch(cfg, cur, 2, 64, 0), total_positions=3 * 2 * 64).fit(3)
    model.eval()
    with torch.no_grad():
        losses = [float(model(b.input_ids, labels=b.labels, segment_ids=b.segment_ids, position_ids=b.position_ids,
                              reset_mask=b.reset_mask).lm_loss)
                  for b in (synthetic_batch(cfg, 10**7 + j, 2, 64, 1) for j in range(2))]
    r = rep.results[0]
    assert r.eval_loss == pytest.approx(sum(losses) / 2, abs=1e-12)
    assert rep.metric_names == ["eval_loss"] and r.metrics == {"eval_loss": r.eval_loss} and r.batch_rows == 2
    assert r.noise["eval_loss"]["checkpoint_std"] == 0 and r.checkpoint_steps == [] and r.metrics_pre_sft == {}
    assert len(rep.not_decision_grade_reasons) == 2  # unchanged meaning
    gaps = rep.protocol_gaps
    assert len(gaps) == 4 and "bits-per-byte" in gaps[0] and "checkpoint noise" in gaps[1]
    assert "ratio_3to1" in gaps[2] and "post-SFT" in gaps[3]  # tiny's 2048-position warmup outlasts the run
    md = rep.to_markdown()
    assert "Protocol gaps" in md and "Ranked metrics" not in md and "Winners (systems gates passed and Pareto-optimal on eval loss" in md
    explicit = run_tournament(cands, steps=3, batch=2, eval_batches=2, timing_repeats=1, bpb_suite=None, checkpoint_window=1,
                              readout="final", cooldown_fraction=0.0, post_sft=None, floor_metrics=())
    assert [x.eval_loss for x in explicit.results] == [x.eval_loss for x in rep.results]


def test_bpb_vector_noise_model_cooldown_and_merge_readout(tmp_path):
    suite = synthetic_suite(tiny(), 3)
    # a warmup shorter than the 1 stable step, so the cooldown branches off the plateau
    cands = _cands("ratio_3to1", "batch_16m_lr3e4", "optimizer_muon", base=tiny(training={"warmup_positions": 128}))
    rep = run_tournament(cands, steps=4, bpb_suite=suite, checkpoint_window=2, readout="merge", merge_method="minus_sqrt",
                         cooldown_fraction=0.5, **FAST)
    names = [f"bpb/{c}" for c in suite.categories()]
    assert rep.metric_names == names and rep.readout == "merge:minus_sqrt" and rep.bpb_synthetic
    by = {r.name: r for r in rep.results}
    for r in rep.results:
        assert set(r.metrics) == set(names) and set(r.noise) == set(names)
        for m in names:
            nz = r.noise[m]
            assert nz["band"] == max(nz["bootstrap_half"], nz["checkpoint_std"], nz["seed_std"]) and nz["seed_std"] == 0
            assert r.metric_ci[m] == pytest.approx((r.metrics[m] - nz["band"], r.metrics[m] + nz["band"]))
        assert any(r.noise[m]["checkpoint_std"] > 0 for m in names)  # two checkpoints differ
        if r.name != "batch_16m_lr3e4":  # its 2 steps cannot hold a stable step and a cooldown of >= 3 steps
            assert r.schedule["end_of_decay"] and r.schedule["final_lr"] == pytest.approx(0.1 * r.schedule["peak_lr"])
        assert len(r.checkpoint_metrics) == 2
    # 0.5 x 4 steps is 2, but a cooldown takes >= 3 steps: its first trains at the peak, and the readout needs 2 below
    s = by["ratio_3to1"].schedule
    assert (s["stable_steps"], s["cooldown_steps"], s["decay_steps"], s["steps_below_decay_start"]) == (1, 3, 3, 2)
    assert by["ratio_3to1"].checkpoint_steps == [3, 4]
    # 2x batch at a matched position budget: twice the rows, half the steps, 1.5x the LR
    b16 = by["batch_16m_lr3e4"]
    assert b16.batch_rows == 4 and b16.steps == 2 and b16.positions == by["ratio_3to1"].positions
    assert b16.schedule["peak_lr"] == pytest.approx(1.5 * tiny().training.peak_lr)
    assert by["optimizer_muon"].schedule["optimizer"] == "muon"
    for m in names:
        assert rep.tolerances[m] == max(sorted(r.noise[m][k] for r in rep.results)[1]
                                        for k in ("bootstrap_half", "checkpoint_std", "seed_std"))
    assert rep.tolerances["checkpoint_std_median"]["bpb/synthetic/recall"] >= 0
    assert set(rep.snr) == set(names)
    assert rep.window_outside_decay == ["batch_16m_lr3e4"]  # its 2 checkpoints are steps 1-2, before any decay
    assert rep.not_end_of_decay == ["batch_16m_lr3e4"] and b16.schedule["cooldown_steps"] == 0
    gaps = " ".join(rep.protocol_gaps)
    assert "synthetic fixtures" in gaps and "start before the decay" in gaps
    assert "end of a learning-rate decay: batch_16m_lr3e4 " in gaps
    flags = [r.pareto for r in rep.results]
    _pareto(rep.results, rep.tolerances["eval_loss"], rep.tolerances["tpot_relative"], {m: rep.tolerances[m] for m in names})
    assert [r.pareto for r in rep.results] == flags  # the front was computed on the BPB vector
    write_report(rep, tmp_path / "t.json", tmp_path / "t.md")
    d = json.loads((tmp_path / "t.json").read_text())
    assert d["metric_names"] == names and d["protocol_gaps"] == rep.protocol_gaps and "metrics" in d["results"][0]
    md = (tmp_path / "t.md").read_text()
    assert "Ranked metrics (merge:minus_sqrt readout" in md and "*SNR*" in md and "bpb/orchestrator/actions_v1" in md


def test_pareto_on_a_metric_vector():
    def row(name, x, y, ok=True):
        r = CandidateResult(name, {}, 0, 0.0, 1, 1, 0.0, 5.0, 5.0, 5.0, (5.0, 5.0), 0.0, 0.0, 10.0, 512, 0, 1.0, systems_pass=ok)
        r.metrics = {"bpb/a": x, "bpb/b": y}
        return r

    rows = [row("base", 1.00, 1.00), row("tie", 1.01, 0.99), row("worse_b", 1.00, 1.20), row("trade", 0.80, 1.30),
            row("gated", 0.10, 0.10, ok=False)]
    _pareto(rows, 0.0, 0.15, {"bpb/a": 0.05, "bpb/b": 0.05})
    assert [r.name for r in rows if r.pareto] == ["base", "tie", "trade"]  # identical eval loss: only BPB decides
    _apply_floors(rows, "base", ["bpb/b"], {"bpb/a": 0.05, "bpb/b": 0.05})
    by = {r.name: r for r in rows}
    assert not by["worse_b"].systems_pass and "non-inferiority: bpb/b +0.2000" in by["worse_b"].gate_failures[0]
    assert not by["trade"].systems_pass and by["tie"].systems_pass and by["base"].systems_pass


def test_post_sft_hook_scores_every_checkpoint_after_sft():
    cfg = tiny()
    sft = make_sft_readout(synthetic_progression_items(cfg, 8, seed=9), steps=3, batch_size=4)
    calls = []

    def hook(model):
        calls.append(1)
        return sft(model)

    hook.description = sft.description
    suite = BPBSuite(synthetic_progression_items(cfg, 6, seed=2), name="prog")
    rep = run_tournament(_cands("ratio_3to1"), steps=3, bpb_suite=suite, checkpoint_window=2, post_sft=hook, **FAST)
    assert len(calls) == 2  # the readout (= last checkpoint) and the earlier checkpoint; pre-SFT metrics need none
    r = rep.results[0]
    assert set(r.metrics_pre_sft) == {"eval_loss", "bpb/synthetic/progression"}
    assert r.metrics["bpb/synthetic/progression"] != r.metrics_pre_sft["bpb/synthetic/progression"]
    assert rep.post_sft.startswith("SFT readout: 3 steps") and not any("post-SFT" in g for g in rep.protocol_gaps)
    assert "after SFT readout" in rep.to_markdown()
    assert rep.low_snr_metrics == rep.metric_names  # one candidate: no spread, so no metric is decision-grade
    assert "Not decision-grade metrics" in rep.to_markdown()


def test_sft_readout_trains_a_copy_on_targets_only():
    cfg = tiny(multimodal={"enabled": False})
    torch.manual_seed(0)
    model = M63Omni(cfg).eval()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    tuned = make_sft_readout(synthetic_progression_items(cfg, 4), steps=2, batch_size=2, lr=1e-3)(model)
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())  # the original is untouched
    assert not tuned.training and any(not torch.equal(v, before[k]) for k, v in tuned.state_dict().items())
    with pytest.raises(ValueError):
        make_sft_readout([], steps=1)


def test_cosine_and_short_cooldowns_end_at_the_floor():
    base = tiny(training={"warmup_positions": 128})
    rep = run_tournament(_cands("ratio_3to1", "schedule_cosine", "schedule_minus_sqrt", base=base), steps=4,
                         cooldown_fraction=0.34, **FAST)
    by = {r.name: r for r in rep.results}
    # 0.34 x 4 steps rounds to 1, but a cooldown takes >= 3 steps (its first step trains at the peak, and an
    # end-of-decay readout needs 2 below it)
    assert by["ratio_3to1"].schedule["cooldown_steps"] == 3 and by["schedule_minus_sqrt"].schedule["decay_shape"] == "minus_sqrt"
    assert by["schedule_cosine"].schedule["cooldown_steps"] == 0  # cosine decays throughout: no branch
    # cosine: one warmup step (128 positions), then the decay's first step at the peak and 2 below it
    assert by["schedule_cosine"].schedule["steps_below_decay_start"] == 2
    assert all(r.schedule["end_of_decay"] for r in rep.results) and not rep.not_end_of_decay


def test_training_variants_scale_relative_to_their_parent(tmp_path):
    t = tiny().training
    by = {c.name: c for c in _cands("batch_16m_lr3e4", "batch_16m_lr4p5e4", "optimizer_muon", "optimizer_muon_32m",
                                    "batch_32m_adamw", "schedule_minus_sqrt", "schedule_cosine", "recommended_defaults",
                                    "optimizer_muon_16m")}
    ctrl = by["batch_32m_adamw"]  # the AdamW control at Muon's batch, LR square-root scaled
    assert ctrl.batch_scale == 4.0 and ctrl.cfg.training.peak_lr == pytest.approx(2 * t.peak_lr)
    assert ctrl.cfg.training.optimizer == "adamw"
    b = by["batch_16m_lr3e4"]
    assert b.scales == pytest.approx({"global_batch_tokens": 2.0, "peak_lr": 1.5}) and b.batch_scale == 2.0
    assert b.cfg.training.global_batch_tokens == 2 * t.global_batch_tokens
    assert b.cfg.training.peak_lr == pytest.approx(1.5 * t.peak_lr)
    assert by["batch_16m_lr4p5e4"].cfg.training.peak_lr == pytest.approx(2.25 * t.peak_lr)
    m32 = by["optimizer_muon_32m"]
    assert m32.cfg.training.optimizer == "muon" and m32.batch_scale == 4.0 and m32.cfg.training.peak_lr == pytest.approx(1.5 * t.peak_lr)
    m16 = by["optimizer_muon_16m"]  # Muon at 2x batch, paired with the AdamW arm batch_16m_lr3e4 (Track B §4.2-4.3)
    assert m16.cfg.training.optimizer == "muon" and m16.scales == pytest.approx(b.scales)
    assert m16.cfg.training.global_batch_tokens == b.cfg.training.global_batch_tokens
    assert m16.cfg.training.peak_lr == pytest.approx(b.cfg.training.peak_lr)
    assert by["optimizer_muon"].cfg.training.optimizer == "muon" and by["optimizer_muon"].scales == {}
    assert by["optimizer_muon"].cfg.training.peak_lr == t.peak_lr
    assert by["schedule_minus_sqrt"].cfg.training.decay_shape == "minus_sqrt"
    assert by["schedule_minus_sqrt"].cfg.training.decay_fraction == 0.2
    assert by["schedule_cosine"].cfg.training.schedule == "cosine"
    assert by["recommended_defaults"].cfg.training.decay_shape == "minus_sqrt"
    proxy = load_config(ROOT / "configs" / "proxy_faithful.yaml")
    pb = build_candidates(proxy, [VARIANTS / "batch_16m_lr3e4.yaml"])[0]
    assert pb.cfg.training.global_batch_tokens == 2 * proxy.training.global_batch_tokens == 2_097_152
    assert load_config(VARIANTS / "optimizer_muon_32m.yaml").training.global_batch_tokens == 4_194_304  # standalone
    assert load_config(ROOT / "configs" / "recommended.yaml").training.decay_fraction == 0.2
    loose = tmp_path / "loose.yaml"  # no `extends`: relative to the tournament base
    loose.write_text("training: {peak_lr: 0.006}\n")
    assert build_candidates(tiny(), [loose])[0].scales == {"peak_lr": pytest.approx(2.0)}
    bad = tmp_path / "bad.yaml"
    bad.write_text("training: {peak_lr: -1.0}\n")
    with pytest.raises(ValueError, match="positive"):
        build_candidates(tiny(), [bad])


def test_tokenizer_tournament_ranks_different_vocabularies_on_bytes():
    from m63_omni.eval.bpb import arithmetic_items, byte_tokenizer, orchestrator_items

    def suite_for(cfg):  # the same gold texts, tokenized for each candidate's vocabulary
        tok = byte_tokenizer(cfg.model.vocab_size, cfg.model.special_tokens)
        return BPBSuite(arithmetic_items(tok, 3) + orchestrator_items(tok, 2), name="text")

    small = build_candidates(tiny(), [VARIANTS / "ratio_3to1.yaml"])
    large = build_candidates(tiny(model={"vocab_size": 640}), [VARIANTS / "memory_off.yaml"])
    rep = run_tournament(small + large, steps=2, bpb_suite=suite_for, **FAST)
    assert rep.metric_names == ["bpb/math/arithmetic", "bpb/orchestrator/actions_v1"] and rep.bpb_suite == "text"
    assert all(set(r.metrics) == set(rep.metric_names) for r in rep.results)

    def mismatched(cfg):
        tok = byte_tokenizer(cfg.model.vocab_size, cfg.model.special_tokens)
        return BPBSuite(arithmetic_items(tok, 3, seed=cfg.model.vocab_size))

    with pytest.raises(ValueError, match="same gold targets"):
        run_tournament(small + large, steps=1, bpb_suite=mismatched, **FAST)
    with pytest.raises(ValueError, match="per-candidate bpb_suite"):
        run_tournament(small + large, steps=1, **FAST)


def test_protocol_options_are_validated():
    c = _cands("ratio_3to1")
    for kw, msg in [(dict(readout="merge"), "checkpoint_window >= 2"), (dict(readout="best"), "readout"),
                    (dict(cooldown_fraction=1.0), "cooldown_fraction"), (dict(checkpoint_window=0), "checkpoint_window"),
                    (dict(checkpoint_window=2, merge_method="median"), "merge_method"),
                    (dict(floor_metrics=["bpb/x"]), "floor metric"), (dict(checkpoint_window=9), "exceeds")]:
        with pytest.raises(ValueError, match=msg):
            run_tournament(c, steps=2, **FAST, **kw)
    big = BPBSuite(synthetic_progression_items(tiny(model={"vocab_size": 1024}), 2))
    with pytest.raises(ValueError, match="vocabulary"):
        run_tournament(c, steps=2, bpb_suite=big, **FAST)


def test_cli_runs_the_protocol(tmp_path):
    from m63_omni.cli import main

    sft = tmp_path / "sft.jsonl"
    sft.write_text("\n".join(json.dumps({"category": "chat", "context": f"Q{i}:", "target": f" A{i}"}) for i in range(4)) + "\n")
    out = tmp_path / "r.json"
    code = main(["tournament", "--variants", str(VARIANTS / "ratio_3to1.yaml"), "--steps", "2", "--batch", "2",
                 "--bpb-synthetic", "2", "--checkpoint-window", "2", "--readout", "merge", "--cooldown-fraction", "0.5",
                 "--post-sft-data", str(sft), "--post-sft-steps", "1", "--json", str(out)])
    d = json.loads(out.read_text())
    assert code == 0 and d["readout"] == "merge:uniform" and d["post_sft"].startswith("SFT readout: 1 steps")
    assert d["metric_names"][0].startswith("bpb/") and d["checkpoint_window"] == 2 and d["cooldown_fraction"] == 0.5
