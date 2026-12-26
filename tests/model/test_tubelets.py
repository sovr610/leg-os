"""Video tubelets: a Conv3d t x p x p patch embed over frames grouped inside AV windows (RESEARCH_2026-12 §6, F7)."""

import pytest
import torch

from m63_omni.common import Modality
from m63_omni.config import ConfigError, tiny
from m63_omni.data.media import LONG_PROXY, SamplingPolicy, estimate_session_tokens, plan_av_chunks
from m63_omni.model.encoders import inflate_patch_embed, tubelet_groups
from m63_omni.model.interleave import AVPart, ImagePart, build_sequence
from m63_omni.model.m63 import M63Omni
from m63_omni.model.manifest import build_manifest


def _model(**mm):
    torch.manual_seed(0)
    return M63Omni(tiny(multimodal=mm)).eval()


def _clip(n=6, step=400, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 3, 16, 16, generator=g), torch.arange(n) * step


def test_default_is_per_frame_patches():
    cfg = tiny()
    assert cfg.multimodal.temporal_patch_size == 1
    m = _model()
    assert isinstance(m.multimodal.vision.patch_embed, torch.nn.Conv2d)
    frames, times = _clip()
    with torch.no_grad():
        a = m.multimodal.encode_video(frames, times.float(), 2, 640)
        b, groups = m.multimodal.encode_video_groups(frames, times.float(), 2, 640)
    assert groups == [[i] for i in range(6)]
    torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_tubelet_groups_stay_inside_windows_and_pad_by_repeating():
    times = [0, 400, 800, 1200, 1300, 2000]  # windows of 640 ms: [0,400] [800,1200] [1300] [2000]
    assert tubelet_groups(times, 640, 2) == [[0, 1], [2, 3], [4, 4], [5, 5]]
    assert tubelet_groups(times, 640, 1) == [[i] for i in range(6)]
    assert tubelet_groups([0, 100, 200], 1000, 2) == [[0, 1], [2, 2]]
    assert tubelet_groups([500, 900], 1000, 2, start_ms=600) == [[0, 0], [1, 1]]  # 500 is window -1, 900 window 0


def test_conv3d_inflated_from_2d_leaves_image_features_unchanged():
    torch.manual_seed(0)
    flat = _model()
    tube = _model(temporal_patch_size=2)
    assert isinstance(tube.multimodal.vision.patch_embed, torch.nn.Conv3d)
    tube.multimodal.vision.load_state_dict(flat.multimodal.vision.state_dict())  # 2-D weight inflated on load
    w2, w3 = flat.multimodal.vision.patch_embed.weight, tube.multimodal.vision.patch_embed.weight
    torch.testing.assert_close(w3, inflate_patch_embed(w2, 2))
    img = torch.randn(2, 3, 16, 16)
    with torch.no_grad():
        torch.testing.assert_close(tube.multimodal.vision(img), flat.multimodal.vision(img), atol=1e-5, rtol=1e-5)
        # a static tubelet (the same frame twice) embeds like the image
        static = img.unsqueeze(1).expand(-1, 2, -1, -1, -1)
        torch.testing.assert_close(tube.multimodal.vision(static), flat.multimodal.vision(img), atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError, match="tubelet input"):
        tube.multimodal.vision(torch.randn(1, 3, 3, 16, 16))


def test_tubelets_halve_video_positions_and_match_the_estimator():
    m = _model(temporal_patch_size=2, av_chunk_ms=2000, audio_attention="causal")
    frames, times = _clip(n=8, step=500)  # 2 fps over 4 s
    with torch.no_grad():
        seq = build_sequence(m, [AVPart("v", frames, times, tokens_per_frame=3)])
    mods = seq.modality_ids[0].tolist()
    assert mods.count(int(Modality.VIDEO)) == 4 * 3  # 8 frames -> 4 tubelets x 3 tokens
    video_ts = sorted(set(seq.timestamps_ms[0][seq.modality_ids[0] == int(Modality.VIDEO)].tolist()))
    assert video_ts == [0, 1000, 2000, 3000]  # a tubelet takes its first frame's time
    pol = SamplingPolicy("p", 2.0, 3, 6.25)
    est = estimate_session_tokens(4.0, pol, chunk_seconds=2.0, has_audio=False, temporal_patch_size=2, text_allowance=0)
    assert est.video == 12
    chunks = plan_av_chunks("v", 4.0, pol, chunk_seconds=2.0, has_audio=False, temporal_patch_size=2)
    assert sum(c.n_tokens for c in chunks) == 12 and [c.n_frames for c in chunks] == [4, 4]
    assert estimate_session_tokens(4.0, pol, chunk_seconds=2.0, has_audio=False, text_allowance=0).video == 24
    # odd frame count per window: the last tubelet repeats its frame (ceil)
    assert estimate_session_tokens(3.0, SamplingPolicy("q", 1.0, 2, 6.25), 3.0, has_audio=False, temporal_patch_size=2,
                                   text_allowance=0).video == 4


def test_tubelets_keep_earlier_windows_fixed():
    """An odd frame count in window 0 (0, 500, 1000 | 1500, 2000, 2500 with 1280 ms windows): grouping across the
    window boundary would fuse frame 2 with frame 3, so perturbing frame 3 must leave window 0 untouched."""
    m = _model(temporal_patch_size=2, av_chunk_ms=1280)
    frames, times = _clip(n=6, step=500)
    f2 = frames.clone()
    f2[3] = torch.randn(3, 16, 16)  # the first frame of window 1
    with torch.no_grad():
        s1 = build_sequence(m, [AVPart("v", frames, times, tokens_per_frame=2)])
        s2 = build_sequence(m, [AVPart("v", f2, times, tokens_per_frame=2)])
        o1 = m(inputs_embeds=s1.inputs_embeds, modality_ids=s1.modality_ids).logits
        o2 = m(inputs_embeds=s2.inputs_embeds, modality_ids=s2.modality_ids).logits
    assert s1.modality_ids[0].tolist().count(int(Modality.VIDEO)) == (2 + 2) * 2  # ceil(3/2) tubelets per window
    ts = s1.timestamps_ms[0]
    pos = int((ts >= 1280).nonzero()[0])  # window 1's <|av_chunk|>: everything before it is window 0 or the preamble
    assert ts[:pos].tolist().count(1000) == 2  # window 0's second tubelet (frame 2) is compared
    torch.testing.assert_close(o1[:, :pos], o2[:, :pos], atol=0, rtol=0)
    assert not torch.equal(o1, o2)
    with torch.no_grad():
        _, groups = m.multimodal.encode_video_groups(frames, times.float(), 2, 1280)
    assert groups == [[0, 1], [2, 2], [3, 4], [5, 5]]  # the short last group of each window repeats its frame


def test_tubelet_gradients_reach_the_conv3d():
    m = _model(temporal_patch_size=2).train()
    frames, times = _clip(n=4)
    feats, _ = m.multimodal.encode_video_groups(frames, times.float(), 2, 640)
    feats.pow(2).mean().backward()
    g = m.multimodal.vision.patch_embed.weight.grad
    assert g is not None and g.shape[2] == 2 and torch.isfinite(g).all() and g.abs().sum() > 0


def test_image_parts_work_with_tubelets():
    m = _model(temporal_patch_size=2)
    with torch.no_grad():
        seq = build_sequence(m, [ImagePart(torch.randn(3, 16, 16), 4, "img")])
    assert seq.modality_ids[0].tolist().count(int(Modality.IMAGE)) == 4


def test_manifest_counts_the_conv3d():
    base, tube = build_manifest(tiny()), build_manifest(tiny(multimodal={"temporal_patch_size": 2}))
    cfg = tiny().multimodal
    extra = cfg.vision_width * 3 * cfg.patch_size ** 2  # one more frame of patch-embed weights
    assert tube.resident["multimodal"] - base.resident["multimodal"] == extra
    assert tube.tensors["multimodal.vision.patch_embed.weight"][2] == 2
    m = _model(temporal_patch_size=2)
    assert tube.total == sum(p.numel() for p in m.parameters())


@pytest.mark.parametrize("value", [0, 9])
def test_temporal_patch_size_is_validated(value):
    with pytest.raises(ConfigError, match="temporal_patch_size"):
        tiny(multimodal={"temporal_patch_size": value})


def test_encode_video_refuses_tubelet_configs():
    m = _model(temporal_patch_size=2)
    frames, times = _clip(n=2)
    with pytest.raises(ValueError, match="encode_video_groups"):
        m.multimodal.encode_video(frames, times.float(), 2, 640)
    assert LONG_PROXY.tokens_per_frame == 16  # policies are unchanged


def test_policy_selection_counts_tubelets():
    from m63_omni.data.media import HIGH_DETAIL, select_policy

    hour = 3600
    kw = dict(chunk_seconds=2.0, timestamp_mode="text", policies=(HIGH_DETAIL,), fallback="working_interval")
    base = select_policy(hour, 262_144, **kw)
    tube = select_policy(hour, 262_144, temporal_patch_size=2, **kw)
    assert tube.mode == "full" and base.mode == "working_interval"  # an hour of high detail now fits 256K
    full = estimate_session_tokens(hour, HIGH_DETAIL, chunk_seconds=2.0, timestamp_mode="text")
    assert tube.estimate.video * 2 == full.video  # 1 fps: two frames per 2-s window become one tubelet
    # at the 0.5 fps long proxy a 2-s window holds one frame: a tubelet saves nothing there
    lean = estimate_session_tokens(hour, LONG_PROXY, chunk_seconds=2.0, text_allowance=0)
    assert estimate_session_tokens(hour, LONG_PROXY, chunk_seconds=2.0, text_allowance=0, temporal_patch_size=2).video == lean.video
