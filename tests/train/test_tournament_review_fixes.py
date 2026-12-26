"""Review fixes to the December 2026 tournament protocol: BPB scored segment by segment in segmented-memory mode,
cooldowns that keep a stable phase and never raise the learning rate, batch-ratio arms (matched budgets, checkpoint
windows in base steps, recorded ratios), notes for overrides a run replaces, the SNR definition, and one no-decay
rule for both optimizers."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from m63_omni.config import tiny
from m63_omni.eval.bpb import BPBSuite, fit_item, score_suite, synthetic_progression_items
from m63_omni.model.m63 import M63Omni
from m63_omni.train import muon, trainer as trainer_mod
from m63_omni.train import tournament as tmod
from m63_omni.train.schedule import decay_begins, decay_start_lr, lowered_steps, lr_at, wsd_decay_start
from m63_omni.train.tournament import Candidate, _unexercised, build_candidates, run_tournament, write_report
from m63_omni.train.trainer import Trainer, build_optimizer, synthetic_batch

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ROOT / "configs" / "tournament"
FAST = dict(batch=2, eval_batches=1, timing_repeats=1, seq_len=32)


def _cands(*names, base=None):
    return build_candidates(base or tiny(), [VARIANTS / f"{n}.yaml" for n in names])


def _record_score_suite(monkeypatch) -> list:
    calls = []
    real = tmod.score_suite

    def spy(model, suite, **kw):
        calls.append(kw.get("segmented", False))
        return real(model, suite, **kw)

    monkeypatch.setattr(tmod, "score_suite", spy)
    return calls


# ------------------------------------------------------------------ BPB in segmented-memory mode
def _target_nll(logits, ids, start):
    labels = torch.full((1, len(ids)), -100)
    labels[0, start - 1 : len(ids) - 1] = torch.tensor(ids[start:])
    return float(F.cross_entropy(logits.float().transpose(1, 2), labels, ignore_index=-100, reduction="sum"))


def test_segmented_bpb_equals_a_per_item_forward_segmented():
    cfg = tiny(multimodal={"enabled": False})  # memory on, an update every 16 tokens
    torch.manual_seed(0)
    model = M63Omni(cfg).eval()
    items = synthetic_progression_items(cfg, 4, context_len=40, target_len=8)  # 3 segments per item: 2 updates
    suite = BPBSuite(items)
    seg = score_suite(model, suite, batch_size=3, segmented=True)  # right-padded batches
    packed = score_suite(model, suite, batch_size=3)
    ref_seg, ref_packed = [], []
    with torch.no_grad():
        for it in items:
            ids, start = fit_item(it, max(cfg.model.context_targets))
            inp = torch.tensor([ids])
            ref_seg.append(_target_nll(model.forward_segmented(inp).logits, ids, start))
            ref_packed.append(_target_nll(model(inp).logits, ids, start))
    assert seg.nll == pytest.approx(ref_seg, abs=1e-4)  # padding does not reach real positions through memory
    assert packed.nll == pytest.approx(ref_packed, abs=1e-4)
    assert max(abs(a - b) for a, b in zip(ref_seg, ref_packed)) > 5e-4  # memory updates change the scores
    assert seg.bpb != packed.bpb


def test_tournament_scores_the_bpb_suite_segment_by_segment_in_segmented_mode(monkeypatch):
    calls = _record_score_suite(monkeypatch)
    suite = BPBSuite(synthetic_progression_items(tiny(), 3, context_len=20, target_len=4), name="prog")
    rep = run_tournament(_cands("ratio_3to1", "memory_decay_to_init"), steps=2, bpb_suite=suite, segmented_memory=True,
                         checkpoint_window=2, **FAST)
    assert calls and all(calls)  # every BPB score of every checkpoint ran the memory updates
    assert "memory_decay_to_init" not in rep.notes  # its memory override is exercised in this mode
    # eval_loss is not ranked here, but its tolerance still counts checkpoint noise
    ck = rep.tolerances["checkpoint_std_median"]
    assert "eval_loss" in ck and rep.tolerances["eval_loss"] >= ck["eval_loss"]
    # SNR: spread / tolerance is never above the Signal-and-Noise ratio spread / checkpoint sigma
    assert set(rep.snr_checkpoint) == set(rep.metric_names) == {"bpb/synthetic/progression"}
    for m in rep.metric_names:
        assert rep.snr[m] <= rep.snr_checkpoint[m]
    d = rep.to_dict()
    assert set(d["snr_checkpoint"]) == set(rep.metric_names)
    assert "SNR vs checkpoint σ" in rep.to_markdown() and "Signal and Noise" in rep.to_markdown()


# ------------------------------------------------------------------ cooldowns
def test_a_cooldown_never_raises_the_learning_rate():
    t = tiny().training  # peak 3e-3, floor 3e-4, warmup 2048 positions
    peak, floor = t.peak_lr, t.peak_lr * t.min_lr_ratio
    total = 256
    # starting inside the warmup below the floor: the LR is held, not raised towards the floor
    vals = [lr_at(p, total, t, decay_start=0) for p in range(0, total + 1, 32)]
    assert all(v == pytest.approx(peak / t.warmup_positions) for v in vals) and vals[-1] < floor
    # starting above the floor: an ordinary cooldown to the floor
    late = [lr_at(p, 4096, t, decay_start=2048) for p in range(2048, 4097, 256)]
    assert late[0] == pytest.approx(peak) and late[-1] == pytest.approx(floor)
    assert all(a >= b for a, b in zip(late, late[1:]))
    cfg = tiny(multimodal={"enabled": False})
    P = 2 * 32
    torch.manual_seed(0)
    tr = Trainer(M63Omni(cfg), lambda c: synthetic_batch(cfg, c, 2, 32), total_positions=2 * P, decay_start_positions=0)
    lrs = [h["lr"] for h in tr.fit(2)]
    assert lrs[1] <= lrs[0] and tr.lr_at(tr.state.positions) < floor  # the reviewer's case rose 1.5e-6 -> 3e-4


def test_batch_arms_at_few_steps_keep_a_stable_phase_and_matched_checkpoint_windows(tmp_path):
    base = tiny(training={"warmup_positions": 64})
    cands = _cands("schedule_minus_sqrt", "batch_16m_lr3e4", "optimizer_muon_32m", base=base)
    rep = run_tournament(cands, steps=4, checkpoint_window=2, cooldown_fraction=0.9, **FAST)
    by = {r.name: r for r in rep.results}
    # 0.9 of 4 steps would leave no stable phase: the cooldown is capped so one stable step remains
    sq = by["schedule_minus_sqrt"]
    assert sq.schedule["stable_steps"] == 1 and sq.schedule["cooldown_steps"] == 3
    s = sq.schedule
    assert s["end_of_decay"] and s["final_lr"] == pytest.approx(0.1 * s["peak_lr"])
    # the 2x arm's 2 steps cannot hold a stable step and a cooldown of >= 3 steps (a cooldown's first step trains at
    # the peak, and the readout needs 2 below it)
    s = by["batch_16m_lr3e4"].schedule
    assert s["stable_steps"] == 2 and s["cooldown_steps"] == 0 and not s["end_of_decay"]
    assert any("cooldown_fraction (2 steps cannot hold" in n for n in rep.notes["batch_16m_lr3e4"])
    # the 4x arm trains a single step at this budget: no cooldown is possible, and the report says so
    m32 = by["optimizer_muon_32m"]
    assert m32.steps == 1 and m32.batch_rows == 8 and m32.schedule["cooldown_steps"] == 0
    assert not m32.schedule["end_of_decay"] and rep.not_end_of_decay == ["batch_16m_lr3e4", "optimizer_muon_32m"]
    assert any("no stable phase" in n for n in rep.notes["optimizer_muon_32m"])
    # a window the base can hold does not abort the run: the short arm evaluates what it has, with a note
    assert m32.checkpoint_steps == [1] and any("checkpoint window: 1 of 2" in n for n in rep.notes["optimizer_muon_32m"])
    # checkpoint_every=1 base step is half a step of the 2x arm: it uses 1 of its steps and the report says so
    assert by["batch_16m_lr3e4"].checkpoint_steps == [1, 2]
    assert any("checkpoint spacing" in n for n in rep.notes["batch_16m_lr3e4"])
    # at the base batch the window is checkpoint_every steps apart; cooldown_fraction replaces the candidate's own 20%
    # decay, which is the only note it gets
    assert sq.checkpoint_steps == [3, 4] and len(rep.notes["schedule_minus_sqrt"]) == 1
    assert rep.notes["schedule_minus_sqrt"][0].startswith("training.decay_fraction (replaced by cooldown_fraction=0.9")
    # positions are matched (8 rows x steps for everyone) and the ratios are recorded with the values trained
    assert rep.budget_mismatch == {} and len({r.positions for r in rep.results}) == 1
    b16 = by["batch_16m_lr3e4"]
    assert b16.scales == pytest.approx({"global_batch_tokens": 2.0, "peak_lr": 1.5})
    assert b16.training_effective["peak_lr"] == pytest.approx(1.5 * base.training.peak_lr) == b16.schedule["peak_lr"]
    assert b16.training_effective["global_batch_tokens"] == 2 * base.training.global_batch_tokens
    assert m32.scales == pytest.approx({"global_batch_tokens": 4.0, "peak_lr": 1.5}) and sq.scales == {}
    assert rep.snr["eval_loss"] <= rep.snr_checkpoint["eval_loss"]
    write_report(rep, tmp_path / "r.json", tmp_path / "r.md")
    d = json.loads((tmp_path / "r.json").read_text())
    row = next(r for r in d["results"] if r["name"] == "batch_16m_lr3e4")
    assert row["scales"]["peak_lr"] == pytest.approx(1.5) and row["overrides"]["training"]["peak_lr"] == 0.0009
    md = (tmp_path / "r.md").read_text()
    assert "Training overrides read relative to the config each variant extends" in md
    assert f"peak_lr x1.5 -> {1.5 * base.training.peak_lr:g}" in md


def test_unmatched_budget_and_a_cooldown_inside_the_warmup_are_reported(monkeypatch):
    calls = _record_score_suite(monkeypatch)
    suite = BPBSuite(synthetic_progression_items(tiny(), 2), name="prog")
    base = tiny(training={"warmup_positions": 1600})
    # steps x batch = 14 rows is not a multiple of the 2x arm's 4 rows (it trains 4 steps, each cooldown >= 3 steps)
    rep = run_tournament(_cands("ratio_3to1", "batch_16m_lr3e4", base=base), steps=7, cooldown_fraction=0.5,
                         bpb_suite=suite, **FAST)
    assert calls and not any(calls)  # packed mode scores packed
    by = {r.name: r for r in rep.results}
    b16 = by["batch_16m_lr3e4"]
    assert b16.steps == 4 and b16.positions == 4 * 4 * 32 and by["ratio_3to1"].positions == 7 * 2 * 32
    assert rep.budget_mismatch == {"batch_16m_lr3e4": pytest.approx(1 / 7)}
    assert any("position budget not matched" in g and "batch_16m_lr3e4 +14%" in g for g in rep.protocol_gaps)
    assert any("use steps divisible by 2" in n for n in rep.notes["batch_16m_lr3e4"])
    assert rep.to_dict()["budget_mismatch"] == {"batch_16m_lr3e4": pytest.approx(1 / 7)}
    # the 2x arm's cooldown starts after 1 step (128 positions), at 129/1600 of the peak (below the 10% floor): held,
    # not raised, so its readout is not at the end of a decay and it lowers no step
    s = b16.schedule
    assert s["stable_steps"] == 1 and s["cooldown_steps"] == 3 and s["final_lr"] == pytest.approx(s["peak_lr"] * 129 / 1600)
    assert not s["end_of_decay"] and s["steps_below_decay_start"] == 0 and rep.not_end_of_decay == ["batch_16m_lr3e4"]
    # the base's starts after 3 steps (192 positions) at 193/1600 of the peak, above the floor, and reaches it. Its
    # 4 cooldown steps are counted against that starting rate, not the peak: the first trains at it, 3 run below
    r = by["ratio_3to1"].schedule
    assert r["stable_steps"] == 3 and r["cooldown_steps"] == 4 and r["steps_below_decay_start"] == 3
    assert r["end_of_decay"] and r["final_lr"] == pytest.approx(0.1 * r["peak_lr"])


def test_end_of_decay_needs_two_steps_trained_below_the_decay_start(monkeypatch):
    """A k-step decay trains at progress 0, 1/k, ..., (k-1)/k (the LR is set before each step), so its first step trains
    at the rate the decay starts from. An end-of-decay readout needs 2 trained steps below that rate: a cooldown takes
    >= 3 steps, and a decay_fraction window that lowers one step is not an end-of-decay readout."""
    lrs: list = []
    real = trainer_mod.Trainer.train_step

    def spy(self):
        out = real(self)
        lrs.append(out["lr"])
        return out

    monkeypatch.setattr(trainer_mod.Trainer, "train_step", spy)
    base = tiny(multimodal={"enabled": False}, training={"warmup_positions": 1})
    peak = base.training.peak_lr

    def run(cand, steps, cooldown_fraction=0.0):
        lrs.clear()
        rep = run_tournament([cand], steps=steps, cooldown_fraction=cooldown_fraction, **FAST)
        s = rep.results[0].schedule
        # the count is what was trained: decay steps whose recorded rate is below the rate the decay started from
        start = lrs[s["stable_steps"]] if s["cooldown_steps"] else peak
        assert s["steps_below_decay_start"] == sum(1 for lr in lrs[len(lrs) - s["decay_steps"]:] if lr < start)
        return rep, s

    # 4 steps at 0.2: the cooldown is raised to 3 steps (1 stable); the first trains at the peak, 2 below it
    rep, s = run(Candidate("a", base, {}), 4, 0.2)
    assert (s["stable_steps"], s["cooldown_steps"], s["decay_steps"], s["steps_below_decay_start"]) == (1, 3, 3, 2)
    assert lrs[1] == pytest.approx(peak) and lrs[1] > lrs[2] > lrs[3] and s["end_of_decay"] and not rep.not_end_of_decay
    # 3 and 2 steps cannot hold a stable step and a 3-step cooldown (3 steps used to give a 2-step cooldown that lowered
    # one step)
    for n in (3, 2):
        rep, s = run(Candidate("a", base, {}), n, 0.5)
        assert s["cooldown_steps"] == 0 and not s["end_of_decay"] and rep.not_end_of_decay == ["a"]
        assert any(f"cooldown_fraction ({n} steps cannot hold a stable step and a cooldown of >= 3 steps" in x
                   and "not an end-of-decay readout" in x for x in rep.notes["a"])
    # the plain schedule: tiny's 10% decay window of 4 steps holds no step, so every step trained at the peak (the LR
    # after the last step is the floor, which is all the first check looked at)
    rep, s = run(Candidate("a", base, {}), 4)
    assert lrs == pytest.approx([peak] * 4) and s["final_lr"] == pytest.approx(0.1 * peak)
    assert s["decay_steps"] == s["steps_below_decay_start"] == 0 and not s["end_of_decay"] and rep.not_end_of_decay == ["a"]
    assert any("0 of its 4 steps trained below the rate its learning-rate decay starts from" in x for x in rep.notes["a"])
    # 10 steps with a 20% window: 2 steps in the decay, the first at the peak where it starts, so only 1 below it
    rep, s = run(Candidate("a", base.replace(training={"decay_fraction": 0.2}), {}), 10)
    assert lrs[-2] == pytest.approx(peak) and lrs[-1] < peak and s["final_lr"] == pytest.approx(0.1 * peak)
    assert (s["decay_steps"], s["steps_below_decay_start"]) == (2, 1) and not s["end_of_decay"]
    assert rep.not_end_of_decay == ["a"] and any("1 of its 10 steps" in x for x in rep.notes["a"])
    # 15 steps: 3 in the window, 2 below the peak
    rep, s = run(Candidate("a", base.replace(training={"decay_fraction": 0.2}), {}), 15)
    assert (s["decay_steps"], s["steps_below_decay_start"]) == (3, 2) and s["end_of_decay"] and "a" not in rep.notes
    # 12 steps: the window starts inside step 10 (at 9.6 steps), so both of its steps train below the peak
    rep, s = run(Candidate("a", base.replace(training={"decay_fraction": 0.2}), {}), 12)
    assert lrs[-2] < peak and (s["decay_steps"], s["steps_below_decay_start"]) == (2, 2) and s["end_of_decay"]


def test_checkpoints_count_as_inside_the_decay_from_the_first_lowered_step():
    base = tiny(multimodal={"enabled": False}, training={"warmup_positions": 1})
    # 4 steps at 0.5: 1 stable step, then a 3-step cooldown whose first step (step 2) trains at the peak. A window of the
    # last 3 checkpoints (after steps 2, 3, 4) starts with one that has trained no lowered step
    rep = run_tournament([Candidate("a", base, {})], steps=4, cooldown_fraction=0.5, checkpoint_window=3, **FAST)
    assert rep.results[0].checkpoint_steps == [2, 3, 4] and rep.window_outside_decay == ["a"]
    assert rep.results[0].schedule["end_of_decay"] and any("start before the decay" in g for g in rep.protocol_gaps)
    rep = run_tournament([Candidate("a", base, {})], steps=4, cooldown_fraction=0.5, checkpoint_window=2, **FAST)
    assert rep.results[0].checkpoint_steps == [3, 4] and rep.window_outside_decay == []
    # a plain 20% window: at 10 steps its first step (step 9) trains at the peak, so a checkpoint after it is outside
    wsd = base.replace(training={"decay_fraction": 0.2})
    rep = run_tournament([Candidate("a", wsd, {})], steps=10, checkpoint_window=2, **FAST)
    assert rep.results[0].checkpoint_steps == [9, 10] and rep.window_outside_decay == ["a"]
    rep = run_tournament([Candidate("a", wsd, {})], steps=15, checkpoint_window=2, **FAST)
    assert rep.results[0].checkpoint_steps == [14, 15] and rep.window_outside_decay == []
    # cosine with a 1-step warmup: step 2 trains at the peak where the decay starts, steps 3-4 below it
    cos = base.replace(training={"schedule": "cosine", "warmup_positions": 64})
    rep = run_tournament([Candidate("a", cos, {})], steps=4, checkpoint_window=3, **FAST)
    assert rep.results[0].checkpoint_steps == [2, 3, 4] and rep.window_outside_decay == ["a"]
    rep = run_tournament([Candidate("a", cos, {})], steps=4, checkpoint_window=2, **FAST)
    assert rep.results[0].checkpoint_steps == [3, 4] and rep.window_outside_decay == []
    assert rep.results[0].schedule["end_of_decay"]


@pytest.mark.parametrize("shape", ["linear", "minus_sqrt"])
def test_an_aligned_decay_window_stays_aligned_under_float_rounding(shape):
    """5 steps x 64 positions x (1 - 0.8) is 63.99999999999999 in float: unsnapped, minus_sqrt trained step 2 a hair
    below the peak and counted it as lowered, while linear did not."""
    base = tiny(multimodal={"enabled": False},
                training={"warmup_positions": 1, "decay_fraction": 0.8, "decay_shape": shape})
    rep = run_tournament([Candidate("a", base, {})], steps=5, checkpoint_window=4, **FAST)
    s = rep.results[0].schedule
    assert (s["decay_steps"], s["steps_below_decay_start"]) == (4, 3) and s["end_of_decay"]
    assert rep.results[0].checkpoint_steps == [2, 3, 4, 5] and rep.window_outside_decay == ["a"]


def test_lowered_steps_count_rates_below_the_decay_start_in_every_schedule():
    t = tiny(training={"warmup_positions": 100}).training
    P = 64
    starts = [i * P for i in range(8)]
    # a cooldown from the plateau: its first step is at the peak
    assert lowered_steps(starts[:5], 5 * P, t, decay_start=2 * P) == [False, False, False, True, True]
    assert decay_start_lr(5 * P, t, decay_start=2 * P) == t.peak_lr
    # a cooldown from inside the warmup, above the floor: counted against the rate reached there, not the peak
    warm = replace(t, warmup_positions=200)
    flags = lowered_steps(starts[:4], 4 * P, warm, decay_start=P)
    assert decay_start_lr(4 * P, warm, decay_start=P) == pytest.approx(t.peak_lr * (P + 1) / 200) and flags == [
        False, False, True, True]
    # ... and one held below the floor lowers nothing
    held = replace(t, warmup_positions=2048)
    assert not any(lowered_steps(starts[:4], 4 * P, held, decay_start=P))
    # cosine: the step at the end of the warmup trains at the peak
    cos = replace(t, schedule="cosine", warmup_positions=2 * P)
    assert lowered_steps(starts, 8 * P, cos) == [False, False, False, True, True, True, True, True]
    # a WSD window overlapping the warmup: the decay already lowered the rate when the warmup ends
    over = replace(t, warmup_positions=7 * P, decay_fraction=0.5)
    assert lowered_steps(starts, 8 * P, over) == [False] * 7 + [True]
    assert lr_at(7 * P, 8 * P, over) < over.peak_lr
    # no decay to speak of (floor = peak): nothing is lowered
    assert not any(lowered_steps(starts, 8 * P, replace(t, min_lr_ratio=1.0)))
    # a WSD start a few ulps off a whole position is snapped to it; a real fractional part is kept
    assert 320 * (1 - 0.8) != 64 and wsd_decay_start(320, replace(t, decay_fraction=0.8)) == 64.0
    assert 10 * 32 * (1 - 0.7) != 96 and decay_begins(320, replace(t, warmup_positions=1, decay_fraction=0.7)) == 96.0
    assert wsd_decay_start(768, replace(t, decay_fraction=0.2)) == pytest.approx(614.4)
    assert lr_at(64, 320, replace(t, warmup_positions=1, decay_fraction=0.8, decay_shape="minus_sqrt")) == t.peak_lr


# ------------------------------------------------------------------ notes, relative keys, optimizer rule
def test_overrides_a_run_replaces_or_never_reads_are_noted():
    ov = {"training": {"decay_shape": "minus_sqrt", "decay_fraction": 0.2}}
    assert _unexercised(ov, False) == []  # the plain schedule decays over the candidate's own 20%
    assert _unexercised(ov, False, 0.1) == ["training.decay_fraction (replaced by cooldown_fraction=0.1; run without "
                                            "--cooldown-fraction to decay over each candidate's own fraction)"]
    assert _unexercised({"training": {"schedule": "cosine", "decay_fraction": 0.2}}, False, 0.0,
                        "cosine") == ["training.decay_fraction (unused by schedule: cosine)"]
    ramp = _unexercised({"training": {"batch_ramp_positions": 10}}, False)
    assert ramp == ["training.batch_ramp_positions (the runner trains with fixed rows per step)"]
    assert _unexercised({"training": {"optimizer": "muon", "peak_lr": 1e-3}}, False, 0.5) == []


def test_relative_training_keys_need_a_positive_parent_value(tmp_path):
    parent = tmp_path / "parent.yaml"
    parent.write_text("training: {warmup_positions: 0}\n")
    child = tmp_path / "child.yaml"
    child.write_text("extends: parent.yaml\ntraining: {warmup_positions: 1000}\n")
    with pytest.raises(ValueError, match=r"child.yaml: training.warmup_positions is read relative.*parent.yaml.*is 0"):
        build_candidates(tiny(), [child])


def test_one_no_decay_rule_for_both_optimizers():
    assert trainer_mod.no_weight_decay is muon.no_weight_decay
    cfg = tiny(multimodal={"enabled": False})
    torch.manual_seed(0)
    model = M63Omni(cfg)
    opt = build_optimizer(model, cfg)
    no_decay = {id(p) for g in opt.param_groups if g["weight_decay"] == 0.0 for p in g["params"]}
    expected = {id(p) for n, p in model.named_parameters() if p.requires_grad and muon.no_weight_decay(n, p)}
    assert no_decay == expected and expected
    routes = muon.route_parameters(model, cfg.replace(training={"optimizer": "muon"}))
    assert {id(p) for n, p in model.named_parameters() if routes[n].kind == "adamw_no_decay"} <= expected
    assert sum(g["weight_decay"] > 0 for g in opt.param_groups) == 1
