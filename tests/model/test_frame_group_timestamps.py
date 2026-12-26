"""Text timestamps on every frame group, one-decimal format, sparse audio stamps, parts on the asset clock
(RESEARCH_2026-12 §6, Track E F8)."""

import pytest
import torch

from m63_omni.common import Modality
from m63_omni.config import ConfigError, tiny
from m63_omni.data.media import SamplingPolicy, estimate_session_tokens, timestamp_positions, timestamp_text
from m63_omni.data.tokenizer import special_ids_for_config
from m63_omni.model.interleave import AVPart, build_sequence, inspection_part
from m63_omni.model.m63 import M63Omni


def _model(**mm):
    torch.manual_seed(0)
    return M63Omni(tiny(multimodal=mm)).eval()


def _stamps(seq, sp):
    """Decoded text stamps (raw byte IDs) in order, with the position of each; "s" ends a decimal stamp."""
    ids, mods = seq.input_ids[0].tolist(), seq.modality_ids[0].tolist()
    out, cur, start = [], [], None
    for i, (t, m) in enumerate([*zip(ids, mods), (-1, -1)]):
        is_char = m == int(Modality.TEXT) and 0 <= t < 128 and chr(t) in "0123456789.s"
        if is_char:
            if not cur:
                start = i
            cur.append(chr(t))
        if cur and (not is_char or cur[-1] == "s"):
            out.append(("".join(cur), start))
            cur = []
    return out


def test_decimal_format_is_floored_to_the_tenth():
    assert timestamp_text(734250, "decimal_s") == "734.2s"
    assert timestamp_text(734299, "decimal_s") == "734.2s"
    assert timestamp_text(0, "decimal_s") == "0.0s"
    assert timestamp_text(1950, "decimal_s") == "1.9s"  # never names a time after the content
    assert timestamp_text(2500) == "2.5" and timestamp_text(12000) == "12"  # plain is unchanged
    assert timestamp_positions(734250, "decimal_s") == 4  # "734" "." "2" "s"
    assert timestamp_positions(1234500, "decimal_s") == 5
    with pytest.raises(ValueError):
        timestamp_text(0, "iso")


def test_frame_group_stamps_precede_each_group_and_skip_duplicates():
    m = _model(timestamp_mode="text", timestamp_format="decimal_s", timestamp_every="frame_group", av_chunk_ms=1280)
    sp = special_ids_for_config(m.cfg)
    frames = torch.randn(4, 3, 16, 16)
    times = torch.tensor([0, 400, 800, 1600])
    with torch.no_grad():
        seq = build_sequence(m, [AVPart("v", frames, times, tokens_per_frame=2)])
    stamps = [s for s, _ in _stamps(seq, sp)]
    # window 0 "0.0s" (its first frame at 0 ms shares the text), frames at 0.4 and 0.8 s; window 1 "1.2s", frame 1.6 s
    assert stamps == ["0.0s", "0.4s", "0.8s", "1.2s", "1.6s"]
    ids, mods = seq.input_ids[0].tolist(), seq.modality_ids[0].tolist()
    for text, pos in _stamps(seq, sp):
        after = pos + len(text)
        assert mods[after] in (int(Modality.VIDEO), int(Modality.TEXT)) or ids[after] == sp["<|/video|>"]
    # every video group is directly preceded by a stamp or by the window stamp after <|av_chunk|>
    video_starts = [i for i in range(len(mods)) if mods[i] == int(Modality.VIDEO) and mods[i - 1] != int(Modality.VIDEO)]
    assert len(video_starts) == 4 and all(mods[i - 1] == int(Modality.TEXT) for i in video_starts)


def _chars(fmt):
    return lambda ms: len(timestamp_text(ms, fmt))  # the tiny model writes stamps as raw bytes: one position each


def _built_markers(seq, sp):
    return seq.input_ids[0].tolist().count(sp["<|av_chunk|>"]) + sum(len(s) for s, _ in _stamps(seq, sp))


def _frame_group_estimate(dur_s, fps, fmt, chunk_s=1.28, **kw):
    return estimate_session_tokens(dur_s, SamplingPolicy("p", fps, 2, 6.25), chunk_seconds=chunk_s, has_audio=False,
                                   timestamp_mode="text", timestamp_format=fmt, timestamp_every="frame_group",
                                   text_allowance=0, **kw)


def test_frame_group_stamps_match_the_estimate_given_frame_times():
    m = _model(timestamp_mode="text", timestamp_format="decimal_s", timestamp_every="frame_group", av_chunk_ms=1280)
    sp = special_ids_for_config(m.cfg)
    fps, dur_s = 2.5, 5.12
    times = torch.tensor([j * 400 for j in range(13)])  # every frame the estimator samples in [0, 5.12 s)
    frames = torch.randn(len(times), 3, 16, 16)
    with torch.no_grad():
        seq = build_sequence(m, [AVPart("v", frames, times, tokens_per_frame=2)])
    markers = _built_markers(seq, sp)
    exact = _frame_group_estimate(dur_s, fps, "decimal_s", timestamp_tokens=_chars("decimal_s"),
                                  frame_times_ms=times.tolist())
    bound = _frame_group_estimate(dur_s, fps, "decimal_s", timestamp_tokens=_chars("decimal_s"))
    assert exact.markers == markers <= bound.markers
    assert exact.video == bound.video == len(times) * 2


@pytest.mark.parametrize("fmt", ["plain", "decimal_s"])
@pytest.mark.parametrize("offset", [0, 17, 33, 120])
def test_frame_group_stamps_stay_an_upper_bound_for_variable_rate_frames(fmt, offset):
    """Real frames sit off the j / fps grid (first source frame per sampling cell): the estimate must still bound
    the builder (``docs/IMPLEMENTATION.md`` decision 7), and it is exact when given the planner's frame times."""
    from m63_omni.data.media import plan_av_chunks

    m = _model(timestamp_mode="text", timestamp_format=fmt, timestamp_every="frame_group", av_chunk_ms=1280)
    sp = special_ids_for_config(m.cfg)
    pol, dur_s = SamplingPolicy("p", 2.5, 2, 6.25), 5.12
    src = [t for t in (offset + round(k * 1000 / 29.97) for k in range(160)) if t < dur_s * 1000]  # 29.97 fps source
    chunks = plan_av_chunks("v", dur_s, pol, 1.28, True, False, frame_times_ms=src)
    times = [t for c in chunks for t in c.frame_times_ms]
    assert any(t % 400 for t in times)  # off the estimator's j / fps grid
    with torch.no_grad():
        seq = build_sequence(m, [AVPart("v", torch.randn(len(times), 3, 16, 16), torch.tensor(times), tokens_per_frame=2)])
    built = _built_markers(seq, sp)
    bound = _frame_group_estimate(dur_s, 2.5, fmt, timestamp_tokens=_chars(fmt))
    exact = _frame_group_estimate(dur_s, 2.5, fmt, timestamp_tokens=_chars(fmt), frame_times_ms=times)
    assert exact.markers == built <= bound.markers


@pytest.mark.parametrize("fmt", ["plain", "decimal_s"])
def test_frame_group_bound_holds_for_random_frame_times(fmt):
    """With the default digit-group counter, the bound covers every variable-rate pick and capped constant rate."""
    import random

    from m63_omni.data.media import plan_av_chunks

    rng = random.Random(7)
    for trial in range(40):
        fps = rng.choice([0.5, 1.0, 2.0, 2.5, 3.0, 7.5])
        chunk_s = rng.choice([0.64, 1.28, 2.0, 4.0])
        dur_s = round(rng.uniform(1.0, 40.0), 3)
        T = rng.choice([1, 2, 3])
        pol = SamplingPolicy("p", fps, 2, 6.25)
        if trial % 2:
            src = sorted(rng.sample(range(int(dur_s * 1000)), k=min(int(dur_s * 1000), rng.randint(1, 400))))
            chunks = plan_av_chunks("v", dur_s, pol, chunk_s, True, False, frame_times_ms=src)
        else:
            chunks = plan_av_chunks("v", dur_s, pol, chunk_s, True, False, source_fps=rng.choice([None, 23.976, 1.7]))
        times = [t for c in chunks for t in c.frame_times_ms]
        kw = dict(chunk_s=chunk_s, temporal_patch_size=T)
        exact = _frame_group_estimate(dur_s, fps, fmt, frame_times_ms=times, **kw)
        bound = _frame_group_estimate(dur_s, fps, fmt, **kw)
        assert exact.markers <= bound.markers, (trial, fps, chunk_s, dur_s, T)


def test_tubelet_groups_get_one_stamp_each():
    m = _model(timestamp_mode="text", timestamp_format="decimal_s", timestamp_every="frame_group",
               av_chunk_ms=1280, temporal_patch_size=2)
    sp = special_ids_for_config(m.cfg)
    times = torch.tensor([0, 400, 800, 1200, 1600, 2000, 2400])
    with torch.no_grad():
        seq = build_sequence(m, [AVPart("v", torch.randn(7, 3, 16, 16), times, tokens_per_frame=2)])
    # tubelets start at 0, 800 (window 0) and 1600, 2400 (window 1; the last repeats its frame)
    assert [s for s, _ in _stamps(seq, sp)] == ["0.0s", "0.8s", "1.2s", "1.6s", "2.4s"]
    kw = dict(temporal_patch_size=2, timestamp_tokens=_chars("decimal_s"))
    exact = _frame_group_estimate(2.56, 2.5, "decimal_s", frame_times_ms=times.tolist(), **kw)
    assert exact.markers == 2 + sum(len(s) for s, _ in _stamps(seq, sp)) <= _frame_group_estimate(2.56, 2.5, "decimal_s", **kw).markers


def test_default_window_stamps_are_unchanged():
    m = _model(timestamp_mode="text", av_chunk_ms=1280)
    sp = special_ids_for_config(m.cfg)
    times = torch.tensor([0, 400, 800, 1600])
    with torch.no_grad():
        seq = build_sequence(m, [AVPart("v", torch.randn(4, 3, 16, 16), times, tokens_per_frame=2)])
    assert [s for s, _ in _stamps(seq, sp)] == ["0", "1.28"]


def test_sparse_audio_stamps_are_reproducible_and_bounded_by_the_estimate():
    m = _model(timestamp_mode="text", timestamp_format="decimal_s", audio_timestamp_interval_ms=[1500, 2500],
               av_chunk_ms=640)
    sp = special_ids_for_config(m.cfg)
    sr = m.cfg.multimodal.audio_sample_rate
    audio = torch.randn(sr * 8)
    with torch.no_grad():
        s1 = build_sequence(m, [AVPart("a", audio=audio)])
        s2 = build_sequence(m, [AVPart("a", audio=audio)])
        s3 = build_sequence(m, [AVPart("b", audio=audio)])
    assert s1.input_ids.tolist() == s2.input_ids.tolist()
    stamps = _stamps(s1, sp)
    ids = s1.input_ids[0].tolist()
    n_windows = ids.count(sp["<|av_chunk|>"])
    assert n_windows == 13 and 3 <= len(stamps) < n_windows  # every window keeps its boundary, stamps are sparse
    secs = [float(s[:-1]) for s, _ in stamps]
    gaps = [b - a for a, b in zip(secs, secs[1:])]
    assert secs[0] == 0.0 and all(1.5 <= g <= 2.5 + 0.64 + 0.1 for g in gaps)  # stamps sit on window starts
    assert _stamps(s3, sp)[0][0] == "0.0s"  # another asset draws its own gaps from its own seed
    est = estimate_session_tokens(8.0, SamplingPolicy("p", 1.0, 1, 6.25), chunk_seconds=0.64, has_video=False,
                                  timestamp_mode="text", timestamp_format="decimal_s",
                                  audio_timestamp_interval_ms=(1500, 2500),
                                  timestamp_tokens=lambda ms: len(timestamp_text(ms, "decimal_s")), text_allowance=0)
    assert est.markers >= n_windows + sum(len(s) for s, _ in stamps)
    dense = estimate_session_tokens(8.0, SamplingPolicy("p", 1.0, 1, 6.25), chunk_seconds=0.64, has_video=False,
                                    timestamp_mode="text", timestamp_format="decimal_s",
                                    timestamp_tokens=lambda ms: len(timestamp_text(ms, "decimal_s")), text_allowance=0)
    assert est.markers < dense.markers  # sparse stamps save positions


def test_parts_on_the_asset_clock_and_inspection_parts():
    m = _model(timestamp_mode="text", timestamp_format="decimal_s", timestamp_every="frame_group", av_chunk_ms=1280)
    sp = special_ids_for_config(m.cfg)
    sr = m.cfg.multimodal.audio_sample_rate
    encode = {"asset_id": "cam_a", "t0_ms": 734000, "t1_ms": 736000, "frame_times_ms": [734000, 734500, 735000, 735500],
              "tokens_per_frame": 2, "high_fidelity_audio": False}
    part = inspection_part(encode, torch.randn(4, 3, 16, 16), torch.randn(2 * sr), sample_rate=sr)
    assert part.start_ms == 734000 and part.trust.value == "untrusted"
    with torch.no_grad():
        seq = build_sequence(m, [part])
    stamps = [s for s, _ in _stamps(seq, sp)]
    assert stamps[0] == "734.0s" and "735.2s" in stamps  # windows start at t0 on the asset clock
    ts = seq.timestamps_ms[0]
    media = ts[seq.modality_ids[0] != int(Modality.TEXT)]
    assert int(media.min()) >= 734000
    assert seq.modality_ids[0].tolist().count(int(Modality.AUDIO)) == 12  # 2 s at 6.25 tokens/s
    with pytest.raises(ValueError, match="frames"):
        inspection_part(encode, torch.randn(3, 3, 16, 16), None, sample_rate=sr)
    with pytest.raises(ValueError, match="audio samples"):
        inspection_part(encode, torch.randn(4, 3, 16, 16), torch.randn(sr), sample_rate=sr)
    with pytest.raises(ValueError, match="inside"):
        inspection_part({**encode, "frame_times_ms": [700000]}, torch.randn(1, 3, 16, 16), None, sample_rate=sr)


def test_start_offset_zero_reproduces_the_default_sequence():
    m = _model()
    frames, times = torch.randn(3, 3, 16, 16), torch.tensor([0, 300, 900])
    audio = torch.randn(16000)
    with torch.no_grad():
        a = build_sequence(m, [AVPart("v", frames, times, audio, tokens_per_frame=2)])
        b = build_sequence(m, [AVPart("v", frames, times, audio, tokens_per_frame=2, start_ms=0)])
    assert a.content_hash == b.content_hash
    torch.testing.assert_close(a.inputs_embeds, b.inputs_embeds, atol=0, rtol=0)


@pytest.mark.parametrize("override, message", [
    ({"timestamp_format": "decimal_s"}, "timestamp_mode: text"),
    ({"timestamp_every": "frame_group"}, "timestamp_mode: text"),
    ({"timestamp_mode": "text", "timestamp_format": "iso"}, "timestamp_format"),
    ({"timestamp_mode": "text", "timestamp_every": "frame"}, "timestamp_every"),
    ({"timestamp_mode": "text", "audio_timestamp_interval_ms": [30000, 10000]}, "audio_timestamp_interval_ms"),
    ({"timestamp_mode": "text", "audio_timestamp_interval_ms": [10000]}, "audio_timestamp_interval_ms"),
])
def test_timestamp_options_are_validated(override, message):
    with pytest.raises(ConfigError, match=message):
        tiny(multimodal=override)


def test_inspection_parts_replay_through_sessions():
    from m63_omni.runtime.session import Session

    m = _model(timestamp_mode="text", timestamp_every="frame_group", timestamp_format="decimal_s", av_chunk_ms=1280)
    sr = m.cfg.multimodal.audio_sample_rate
    encode = {"asset_id": "cam_a", "t0_ms": 90000, "t1_ms": 91000, "frame_times_ms": [90000, 90500],
              "tokens_per_frame": 2, "high_fidelity_audio": True}
    s = Session(m, "t", "s")
    ev = s.ingest_media([inspection_part(encode, torch.randn(2, 3, 16, 16), torch.randn(sr), sample_rate=sr)])
    assert ev.payload["multimodal"][0]["start_ms"] == 90000
    live = s.next_logits().clone()
    r = Session(m, "t", "s", event_log=s.log, artifact_store=s.store)
    r.replay()
    torch.testing.assert_close(r.next_logits(), live, atol=1e-5, rtol=1e-5)
    assert r.tokens == s.tokens
    plain = Session(m, "t", "s2").ingest_media([AVPart("v", audio=torch.randn(sr))])
    assert "start_ms" not in plain.payload["multimodal"][0]  # unchanged event payloads for ordinary parts


def test_sparse_audio_stamps_do_not_move_when_audio_is_appended():
    m = _model(timestamp_mode="text", timestamp_format="decimal_s", audio_timestamp_interval_ms=[1500, 2500],
               av_chunk_ms=640, audio_attention="causal")
    sp = special_ids_for_config(m.cfg)
    sr = m.cfg.multimodal.audio_sample_rate
    audio = torch.randn(sr * 10)
    with torch.no_grad():
        short = build_sequence(m, [AVPart("a", audio=audio[: sr * 6])])
        long = build_sequence(m, [AVPart("a", audio=audio)])
    s_short = [s for s, _ in _stamps(short, sp)]
    assert [s for s, _ in _stamps(long, sp)][: len(s_short)] == s_short
