"""Schedules (minus-sqrt WSD decay, cosine control, cooldown branches) and checkpoint-merge readouts
(docs/RESEARCH_2026-12.md §5, Track B §1.7)."""

import dataclasses
import math

import pytest
import torch

from m63_omni.config import ConfigError, reference, tiny
from m63_omni.model.m63 import M63Omni
from m63_omni.train.checkpoint import CheckpointManager
from m63_omni.train.merge import emulated_lr_multipliers, merge_checkpoints, merge_state_dicts, merge_weights
from m63_omni.train.schedule import cosine_lr, lr_at, wsd_lr
from m63_omni.train.trainer import Trainer, synthetic_batch


def _blueprint_wsd(positions, total, t):  # the schedule as it was before the research changes
    peak, floor = t.peak_lr, t.peak_lr * t.min_lr_ratio
    if positions < t.warmup_positions:
        return peak * (positions + 1) / t.warmup_positions
    start = total * (1.0 - t.decay_fraction)
    if positions < start:
        return peak
    return peak + (floor - peak) * min(1.0, (positions - start) / max(total - start, 1.0))


def test_default_schedule_is_unchanged():
    for t, total in ((reference().training, 100e9), (tiny().training, 64_000)):
        assert t.schedule == "warmup_stable_decay" and t.decay_shape == "linear"
        for f in [0, 0.001, 0.01, 0.5, 0.89, 0.9, 0.91, 0.95, 0.999, 1.0, 1.2]:
            p = f * total
            assert lr_at(p, total, t) == wsd_lr(p, total, t) == _blueprint_wsd(p, total, t)


def test_minus_sqrt_decay_shape():
    t = reference().replace(training={"decay_shape": "minus_sqrt", "decay_fraction": 0.2}).training
    total, peak, floor = 100e9, t.peak_lr, t.peak_lr * t.min_lr_ratio
    lin = dataclasses.replace(t, decay_shape="linear")
    assert lr_at(79e9, total, t) == peak  # plateau until the final 20%
    assert lr_at(80e9, total, t) == pytest.approx(peak)
    assert lr_at(85e9, total, t) == pytest.approx(peak + (floor - peak) * 0.5)  # sqrt(1/4) of the way after 25%
    assert lr_at(total, total, t) == pytest.approx(floor)
    grid = [80e9 + i * 1e9 for i in range(21)]
    vals = [lr_at(p, total, t) for p in grid]
    assert all(a >= b for a, b in zip(vals, vals[1:]))  # monotone
    assert all(lr_at(p, total, t) <= lr_at(p, total, lin) + 1e-18 for p in grid)  # drops faster than linear


def test_cosine_control():
    t = reference().replace(training={"schedule": "cosine"}).training
    total, peak, floor = 100e9, t.peak_lr, t.peak_lr * t.min_lr_ratio
    W = t.warmup_positions
    assert lr_at(0, total, t) == wsd_lr(0, total, t)  # same warmup
    assert lr_at(W, total, t) == pytest.approx(peak)
    assert lr_at(W + (total - W) / 2, total, t) == pytest.approx((peak + floor) / 2)
    assert lr_at(total, total, t) == pytest.approx(floor)
    vals = [cosine_lr(W + i * (total - W) / 50, total, t) for i in range(51)]
    assert all(a >= b for a, b in zip(vals, vals[1:]))
    with pytest.raises(ValueError, match="cooldown"):
        lr_at(W, total, t, decay_start=W)


def test_cooldown_window_overrides_decay_fraction():
    t = reference().replace(training={"decay_shape": "minus_sqrt"}).training
    peak, floor = t.peak_lr, t.peak_lr * t.min_lr_ratio
    start, end = 30e9, 40e9
    assert lr_at(29e9, end, t, decay_start=start) == peak  # decay_fraction would already be decaying at 29/40
    assert lr_at(start, end, t, decay_start=start) == peak
    assert lr_at(32.5e9, end, t, decay_start=start) == pytest.approx(peak + (floor - peak) * 0.5)
    assert lr_at(end, end, t, decay_start=start) == pytest.approx(floor)
    early = lr_at(end, end, t, decay_start=0.5e9)  # cooldown starting inside the warmup still ends at the floor
    assert early == pytest.approx(floor) and lr_at(0.5e9, end, t, decay_start=0.5e9) < peak


@pytest.mark.parametrize("override, msg", [({"schedule": "linear"}, "training.schedule"),
                                           ({"decay_shape": "exp"}, "decay_shape"),
                                           ({"decay_fraction": 1.5}, "decay_fraction")])
def test_schedule_config_validation(override, msg):
    with pytest.raises(ConfigError, match=msg):
        reference().replace(training=override)


def _trainer(cfg, total, **kw):
    torch.manual_seed(0)
    return Trainer(M63Omni(cfg), lambda c: synthetic_batch(cfg, c, 2, 64), total_positions=total, **kw)


def test_cooldown_branch_equals_an_uninterrupted_wsd_run_and_leaves_the_plateau_alone():
    cfg = tiny(multimodal={"enabled": False}, training={"decay_fraction": 0.25, "warmup_positions": 256})
    P = 2 * 64
    one = _trainer(cfg, 16 * P)  # one WSD run: plateau 12 steps, decay over the last 4
    one.fit(16)
    stable = _trainer(cfg, 12 * P, decay_start_positions=12 * P)
    stable.fit(12)
    assert all(h["lr"] == cfg.training.peak_lr for h in stable.state.history[2:])  # no decay on the plateau
    snap = stable.snapshot()
    exp_avg = {id(p): s["exp_avg"].clone() for p, s in stable.opt.state.items()}
    branch = stable.cooldown_branch(4)
    hist = branch.fit(4)
    assert [h["lr"] for h in hist] == pytest.approx([h["lr"] for h in one.state.history[12:]], rel=1e-9)
    assert branch.lr_at(branch.state.positions) == pytest.approx(cfg.training.peak_lr * cfg.training.min_lr_ratio)
    for (k, x), y in zip(one.model.state_dict().items(), branch.model.state_dict().values()):
        assert torch.allclose(x, y, atol=1e-6), k
    for k, v in stable.model.state_dict().items():  # the plateau trainer is untouched by the branch
        assert torch.equal(v, snap[k]), k
    assert all(torch.equal(s["exp_avg"], exp_avg[id(p)]) for p, s in stable.opt.state.items())
    assert branch.state.cursor == 16 and stable.state.cursor == 12
    stable.fit(1)  # and can keep training
    assert stable.state.step == 13
    cos = _trainer(tiny(multimodal={"enabled": False}, training={"schedule": "cosine"}), 4 * P)
    cos.fit(1)
    with pytest.raises(ValueError, match="warmup_stable_decay"):
        cos.cooldown_branch(2)


def test_merge_weights_and_the_schedules_they_emulate():
    for k in (1, 2, 5, 10):
        for method in ("uniform", "ema", "minus_sqrt"):
            w = merge_weights(k, method)
            assert len(w) == k and abs(sum(w) - 1) < 1e-12 and all(x > 0 for x in w)
    k = 8
    assert emulated_lr_multipliers(merge_weights(k, "uniform")) == pytest.approx([(k - j) / k for j in range(k)])
    assert emulated_lr_multipliers(merge_weights(k, "minus_sqrt")) == pytest.approx([1 - math.sqrt(j / k) for j in range(k)])
    ema = merge_weights(k, "ema", ema_decay=0.5)
    assert all(a < b for a, b in zip(ema, ema[1:])) and ema[-1] == pytest.approx(0.5 / (1 - 0.5 ** k))
    with pytest.raises(ValueError):
        merge_weights(0)
    with pytest.raises(ValueError):
        merge_weights(3, "median")
    with pytest.raises(ValueError):
        merge_weights(3, "ema", ema_decay=1.0)


def test_merge_state_dicts_averages_floats_and_keeps_counters():
    a = {"w": torch.tensor([1.0, 2.0]), "h": torch.tensor([1.0], dtype=torch.bfloat16), "n": torch.tensor(3)}
    b = {"w": torch.tensor([3.0, 6.0]), "h": torch.tensor([2.0], dtype=torch.bfloat16), "n": torch.tensor(4)}
    bad: list = []
    m = merge_state_dicts([a, b], [0.25, 0.75], mismatched=bad)
    assert torch.allclose(m["w"], torch.tensor([2.5, 5.0])) and m["h"].dtype == torch.bfloat16
    assert m["n"].item() == 4 and bad == ["n"]
    assert torch.equal(merge_state_dicts([a, b])["w"], torch.tensor([2.0, 4.0]))
    with pytest.raises(ValueError, match="keys"):
        merge_state_dicts([a, {"w": a["w"]}])
    with pytest.raises(ValueError, match="shapes"):
        merge_state_dicts([a, {**b, "w": torch.zeros(3)}])
    with pytest.raises(ValueError, match="sum to 1"):
        merge_state_dicts([a, b], [0.5, 0.6])


def test_merge_checkpoints_from_milestones(tmp_path):
    cfg = tiny(multimodal={"enabled": False})
    tr = _trainer(cfg, 10**5, checkpoints=CheckpointManager(tmp_path, keep_rolling=1, milestone_every_positions=128),
                  checkpoint_every=1)
    tr.fit(4)
    paths = tr.ckpt.milestones()[-3:]
    assert len(paths) == 3
    sds = [torch.load(p, weights_only=False)["model"] for p in paths]
    merged = merge_checkpoints(paths, "minus_sqrt")
    expect = merge_state_dicts(sds, merge_weights(3, "minus_sqrt"))
    assert all(torch.equal(merged[k], expect[k]) for k in expect)
    model = M63Omni(cfg)
    model.load_state_dict(merged)  # a merge readout is a loadable model
    b = synthetic_batch(cfg, 10**6, 2, 64)
    assert torch.isfinite(model(b.input_ids, labels=b.labels).lm_loss)
    other = tmp_path / "other.pt"
    payload = torch.load(paths[0], weights_only=False)
    payload["config_fingerprint"] = "different"
    torch.save(payload, other)
    with pytest.raises(ValueError, match="fingerprints"):
        merge_checkpoints([other, paths[1]])
