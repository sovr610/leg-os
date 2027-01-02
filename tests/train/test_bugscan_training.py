"""Regressions from the training/CLI bug scan: resume state, checkpoint retention, router alarms, tournament readouts."""

import contextlib
import io
from pathlib import Path

import pytest
import torch

from m63_omni.cli import main
from m63_omni.config import tiny
from m63_omni.model.m63 import M63Omni
from m63_omni.train.checkpoint import CheckpointManager
from m63_omni.train.encoder_schedule import EncoderSchedule
from m63_omni.train.monitor import SpikeDetector
from m63_omni.train.trainer import Trainer, synthetic_batch

ROOT = Path(__file__).resolve().parents[2]
CFG = tiny(multimodal={"enabled": False}, mtp={"enabled": False})
ROWS, SEQ = 2, 32  # 64 positions per step


def _trainer(cfg=CFG, seed=0, **kw):
    torch.manual_seed(seed)
    kw.setdefault("total_positions", 10**6)
    return Trainer(M63Omni(cfg), lambda c: synthetic_batch(cfg, c, ROWS, SEQ), **kw)


def _train_cli(*argv) -> list[str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert main(["train", *argv]) == 0
    return buf.getvalue().splitlines()


# ------------------------------------------------------------------ m63 train
def test_cli_resume_treats_steps_as_the_total_and_keeps_the_schedule(tmp_path):
    """--steps is the run's total: the same command line plus --resume trains the remaining steps on the same LR
    schedule (a decay inside the run shows a re-planned schedule), and prints exactly the uninterrupted tail."""
    cfg = tmp_path / "decay.yaml"
    cfg.write_text(f"extends: {ROOT / 'configs' / 'tiny.yaml'}\ntraining: {{warmup_positions: 64, decay_fraction: 0.5}}\n")
    common = ["--config", str(cfg), "--batch", "1", "--log-every", "1", "--steps", "4"]
    full = _train_cli(*common)
    assert len(full) == 4
    _train_cli(*common, "--out", str(tmp_path / "ck"), "--checkpoint-every", "2")
    ck = tmp_path / "ck" / "rolling" / "step_000000002.pt"
    assert _train_cli(*common, "--resume", str(ck)) == full[2:]
    with pytest.raises(SystemExit, match="past --steps"):  # a step-2 checkpoint cannot continue a 1-step run
        _train_cli("--config", str(cfg), "--batch", "1", "--steps", "1", "--resume", str(ck))


def test_cli_out_saves_the_final_step_and_flags_are_validated(tmp_path):
    out = tmp_path / "ck"
    _train_cli("--steps", "2", "--batch", "1", "--out", str(out))
    assert [p.name for p in (out / "rolling").glob("*.pt")] == ["step_000000002.pt"]
    _train_cli("--steps", "3", "--batch", "1", "--out", str(out), "--checkpoint-every", "3")  # saved once, not twice
    with contextlib.redirect_stderr(io.StringIO()):
        for bad in (["--log-every", "0"], ["--steps", "0"], ["--batch", "0"], ["--checkpoint-every", "-1"]):
            with pytest.raises(SystemExit):
                main(["train", "--steps", "1", "--batch", "1", *bad])
    with pytest.raises(SystemExit, match="needs --out"):
        main(["train", "--steps", "1", "--batch", "1", "--checkpoint-every", "1"])


# ------------------------------------------------------------------ resume state
def test_cooldown_branch_after_resume_uses_the_last_step_size(tmp_path):
    cfg = tiny(multimodal={"enabled": False}, mtp={"enabled": False}, training={"warmup_positions": 64})
    kw = dict(cfg=cfg, total_positions=10**6, decay_start_positions=10**6)
    a = _trainer(**kw)
    a.fit(8)
    want = a.cooldown_branch(4)
    b = _trainer(**kw, checkpoints=CheckpointManager(tmp_path))
    b.fit(8)
    path = b.save()[0]
    c = _trainer(**kw, seed=5)
    c.resume(path)
    assert c.state.last_step_positions == ROWS * SEQ
    got = c.cooldown_branch(4)  # right after resume: no step of this trainer yet
    assert got.total_positions == want.total_positions == 8 * 64 + 4 * 64
    assert [h["lr"] for h in got.fit(4)] == [h["lr"] for h in want.fit(4)]
    with pytest.raises(ValueError, match="positions_per_step"):
        _trainer(**kw).cooldown_branch(4)


def test_resume_restores_the_spike_detector_and_router_monitor(tmp_path):
    a = _trainer(seed=1, router_window_tokens=4 * 64)
    a.fit(6)
    b = _trainer(seed=1, router_window_tokens=4 * 64, checkpoints=CheckpointManager(tmp_path))
    b.fit(3)
    path = b.save()[0]
    c = _trainer(seed=9, router_window_tokens=4 * 64)
    c.resume(path)
    assert c.spikes.state_dict() == b.spikes.state_dict() and c.spikes.n == 3
    c.fit(3)
    assert c.spikes.state_dict() == a.spikes.state_dict()
    sa, sc = a.monitor.state_dict(), c.monitor.state_dict()
    assert torch.equal(sa["counts"], sc["counts"]) and sa["tokens"] == sc["tokens"] == 2 * 64  # window filled at step 4
    assert sa["overload_streak"] == sc["overload_streak"] and sa["alarms"] == sc["alarms"]
    # a checkpoint written before the detector state was saved still restores the spike list
    payload = torch.load(path, weights_only=False)
    payload["extra"] = {"spikes": [7]}
    old = tmp_path / "old.pt"
    torch.save(payload, old)
    d = _trainer()
    d.resume(old)
    assert d.spikes.spikes == [7] and d.state.last_step_positions == 0


def test_spike_detector_state_round_trips():
    d = SpikeDetector(warmup_steps=2)
    for i, x in enumerate([3.0, 3.1, 2.9, 3.0, 9.0]):
        d.update(i, x)
    e = SpikeDetector(warmup_steps=2)
    e.load_state_dict(d.state_dict())
    assert e.state_dict() == d.state_dict() and e.spikes == [4]
    assert e.update(5, 30.0) == d.update(5, 30.0)


# ------------------------------------------------------------------ checkpoint retention
def test_rolling_checkpoints_follow_a_replay_from_an_older_checkpoint(tmp_path):
    mk = lambda: _trainer(checkpoints=CheckpointManager(tmp_path, keep_rolling=2, milestone_every_positions=128),  # noqa: E731
                          checkpoint_every=1)
    a = mk()
    a.fit(6)
    clean = a.ckpt.milestones()[0]  # step 2; pretend steps 5-6 spiked
    b = mk()
    b.resume(clean)
    b.train_step()
    rolling = lambda: sorted(p.name for p in (tmp_path / "rolling").glob("*.pt"))  # noqa: E731
    assert rolling() == ["step_000000003.pt"]  # the abandoned steps 5-6 are superseded, not kept as the newest
    assert b.ckpt.latest().name == "step_000000003.pt"
    b.train_step()
    assert rolling() == ["step_000000003.pt", "step_000000004.pt"] and b.ckpt.latest().name == "step_000000004.pt"
    assert len(b.ckpt.milestones()) == 3  # milestones are never deleted (step 4's is rewritten by the replay)


def test_a_resumed_run_writes_the_same_milestones(tmp_path):
    def mk(d):
        return _trainer(checkpoints=CheckpointManager(d, keep_rolling=10, milestone_every_positions=256), checkpoint_every=1)

    a = mk(tmp_path / "a")
    a.fit(8)
    b = mk(tmp_path / "b")
    b.fit(5)
    c = mk(tmp_path / "b")
    c.resume(b.ckpt.latest())
    c.fit(3)
    names = [p.name for p in a.ckpt.milestones()]
    assert names == ["pos_000000000000256.pt", "pos_000000000000512.pt"]
    assert [p.name for p in c.ckpt.milestones()] == names


def test_checkpoint_manager_needs_a_rolling_checkpoint(tmp_path):
    with pytest.raises(ValueError, match="keep_rolling"):
        CheckpointManager(tmp_path, keep_rolling=0)


# ------------------------------------------------------------------ router alarms
def _dead_expert_model(cfg=CFG):
    torch.manual_seed(0)
    model = M63Omni(cfg)
    for blk in model.moe_blocks:
        blk.moe.router.bias[0] = -1e6  # expert 0 can never be selected
    return model


def test_router_alarms_fire_within_a_short_run():
    tr = Trainer(_dead_expert_model(), lambda c: synthetic_batch(CFG, c, ROWS, SEQ), total_positions=4 * 64)
    assert tr.monitor.window_tokens == 4 * 64  # the whole run when it is shorter than the monitor's default window
    hist = tr.fit(4)
    assert hist[-1]["alarms"] and set(hist[-1]["alarms"]) == {"dead_expert"}
    tr = Trainer(_dead_expert_model(), lambda c: synthetic_batch(CFG, c, ROWS, SEQ), total_positions=10**6)
    assert all(not h["alarms"] for h in tr.fit(2))  # 128 of 100,000 window tokens
    assert {a.kind for a in tr.monitor.flush()} == {"dead_expert"} and tr.monitor.flush() == []  # the partial window


def test_tournament_dead_expert_gate_can_fail(monkeypatch):
    from m63_omni.train import tournament as T

    monkeypatch.setattr(T, "M63Omni", lambda cfg: _dead_expert_model(cfg))
    rep = T.run_tournament([T.Candidate("base", tiny(), {})], steps=2, batch=2, eval_batches=1, timing_repeats=1)
    r = rep.results[0]
    assert "dead_expert" in r.alarms and "dead experts" in r.gate_failures and not r.systems_pass


# ------------------------------------------------------------------ tournament readouts and variants
def test_loop_eval_reads_the_tables_readout():
    from m63_omni.train.tournament import build_candidates, run_tournament

    cands = build_candidates(tiny(), [ROOT / "configs" / "tournament" / "loop_second_pass.yaml"])
    d = cands[0].cfg.default_loop_passes()
    for kw in ({"readout": "merge", "checkpoint_window": 2, "checkpoint_every": 2}, {"seeds": 2}):
        r = run_tournament(cands, steps=4, batch=2, eval_batches=1, timing_repeats=1, **kw).results[0]
        assert set(r.loop_eval) == {1, 2}
        assert r.loop_eval[d] == pytest.approx(r.eval_loss, abs=1e-9), kw


def test_a_variant_without_warmup_maps_onto_any_base(tmp_path):
    from m63_omni.train.tournament import build_candidates

    v = tmp_path / "no_warmup.yaml"
    v.write_text(f"extends: {ROOT / 'configs' / 'proxy_1b3.yaml'}\ntraining: {{warmup_positions: 0}}\n")
    (c,) = build_candidates(tiny(), [v])
    assert c.cfg.training.warmup_positions == 0 and c.scales == {"warmup_positions": 0.0}


# ------------------------------------------------------------------ encoder schedule
def test_late_audio_freeze_inside_the_absolute_early_freeze_is_rejected():
    cfg = tiny(multimodal={"audio_frontend": "conv2d", "audio_downsample": 16, "audio_init": "aut",
                           "encoder_freeze_positions": 500, "audio_encoder_freeze_from_positions": 600})
    s = EncoderSchedule(cfg)  # media from position 0: the freeze ends at 500, the audio tower trains 500-600
    assert not s.phase(550).audio_frozen and s.phase(600).audio_frozen
    with pytest.raises(ValueError, match="audio_encoder_freeze_from_positions"):
        EncoderSchedule(cfg, media_start_positions=350)  # freeze until 850 > 600: the tower would never train
