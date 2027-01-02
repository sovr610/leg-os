"""Regression tests for model and kernel bugs found by the January 2027 bug scan: NaN gradients from the chunked
GDN/KDA kernels across a document boundary, the multimodal front end on non-FP32 models, short audio, media content
hashes that ignore shape, segment IDs reused across cached calls, and multimodal.max_frames."""

import pytest
import torch
import torch.nn.functional as F

from m63_omni.config import tiny
from m63_omni.kernels.gdn import gdn_chunked, gdn_recurrent_reference
from m63_omni.kernels.kda import kda_chunked, kda_recurrent_reference
from m63_omni.model.interleave import AVPart, ImagePart, build_sequence, inspection_part, tensor_digest
from m63_omni.model.m63 import M63Omni


def _strong_decay_then_reset():
    torch.manual_seed(0)
    B, T, H, D = 1, 16, 1, 4
    q = F.normalize(torch.randn(B, T, H, D), dim=-1)
    k = F.normalize(torch.randn(B, T, H, D), dim=-1)
    v = torch.randn(B, T, H, D)
    g = torch.full((B, T, H), -10.0)  # 11 tokens of strong decay: -110 cumulative, exp(+110) overflows FP32
    g[:, 12:] = -0.1
    beta = torch.full((B, T, H), 0.5)
    reset = torch.zeros(B, T, dtype=torch.bool)
    reset[:, 12] = True
    return q, k, v, g, beta, reset


@pytest.mark.parametrize("kind", ["gdn", "kda"])
def test_chunked_kernels_give_finite_gradients_equal_to_the_recurrent_reference(kind):
    q, k, v, g, beta, reset = _strong_decay_then_reset()
    if kind == "kda":
        g = g.unsqueeze(-1).expand(*g.shape, q.shape[-1]).contiguous()
    chunked, ref = (gdn_chunked, gdn_recurrent_reference) if kind == "gdn" else (kda_chunked, kda_recurrent_reference)
    grads = []
    for fn, kw in ((chunked, {"chunk_size": 16}), (ref, {})):
        gg, vv = g.clone().requires_grad_(True), v.clone().requires_grad_(True)
        o, S = fn(q, k, vv, gg, beta, reset=reset, **kw)
        (o.sum() + S.sum()).backward()
        grads.append((o.detach(), gg.grad, vv.grad))
    (o1, g1, v1), (o2, g2, v2) = grads
    assert torch.isfinite(g1).all() and torch.isfinite(v1).all()
    assert torch.allclose(o1, o2, atol=1e-5) and torch.allclose(g1, g2, atol=1e-4) and torch.allclose(v1, v2, atol=1e-4)


def _av(model, seconds=2.0, fps=2.0, with_audio=True):
    mm = model.cfg.multimodal
    n = int(seconds * fps)
    frames = torch.rand(n, 3, mm.patch_size * 2, mm.patch_size * 2)
    times = torch.arange(n, dtype=torch.float32) * (1000.0 / fps)
    audio = torch.randn(int(mm.audio_sample_rate * seconds)) * 0.1 if with_audio else None
    return AVPart(frames=frames, frame_times_ms=times, audio=audio, asset_id="clip", tokens_per_frame=2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float64])
def test_the_multimodal_front_end_runs_on_a_cast_model(dtype):
    torch.manual_seed(0)
    model = M63Omni(tiny()).to(dtype).eval()
    mm = model.cfg.multimodal
    image = ImagePart(torch.rand(3, mm.patch_size * 2, mm.patch_size * 2), n_tokens=2, asset_id="img")
    with torch.no_grad():
        seq = build_sequence(model, [image, _av(model)])  # used to fail on FP32 mel / sinusoid / pixels
    assert seq.length > 0 and seq.inputs_embeds.dtype == dtype and torch.isfinite(seq.inputs_embeds.float()).all()


@pytest.mark.parametrize("mm", [{}, {"audio_frontend": "conv2d", "audio_frontend_channels": 8}])
@pytest.mark.parametrize("ms", [5, 50, 75])
def test_short_audio_gives_no_audio_tokens_instead_of_crashing(mm, ms):
    torch.manual_seed(0)
    model = M63Omni(tiny(multimodal=mm)).eval()
    sr = model.cfg.multimodal.audio_sample_rate
    part = inspection_part({"asset_id": "clip", "t0_ms": 1000, "t1_ms": 1000 + ms, "tokens_per_frame": 4},
                           None, torch.randn(sr * ms // 1000), sample_rate=sr)
    with torch.no_grad():
        assert build_sequence(model, [part]).length > 0
    feats, ctc = model.multimodal.audio(torch.randn(1, sr * ms // 1000))
    assert feats.shape[1] == ctc.shape[1] == 0 or ms >= 80


def test_media_digests_cover_shape_and_dtype():
    x = torch.rand(3, 8, 16)
    assert tensor_digest(x) != tensor_digest(x.reshape(3, 16, 8))
    assert tensor_digest(x) != tensor_digest(x.double())
    assert tensor_digest(x) == tensor_digest(x.clone())
    assert tensor_digest(x.bfloat16()) == tensor_digest(x.bfloat16().clone())  # any dtype hashes


def test_a_segment_id_reused_after_a_cached_call_starts_a_new_document():
    torch.manual_seed(0)
    m = M63Omni(tiny(multimodal={"enabled": False}, memory={"enabled": False})).double().eval()
    ids = torch.randint(0, 448, (1, 13), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        c = m(ids[:, :10], segment_ids=torch.tensor([[0] * 5 + [1] * 5]), use_cache=True).cache
        restarted = m(ids[:, 10:], segment_ids=torch.tensor([[0] * 3]), cache=c, use_cache=True).logits
        alone = m(ids[:, 10:]).logits
        c2 = m(ids[:, :10], segment_ids=torch.tensor([[0] * 5 + [1] * 5]), use_cache=True).cache
        continued = m(ids[:, 10:], segment_ids=torch.tensor([[1] * 3]), cache=c2, use_cache=True).logits
        full = m(ids, segment_ids=torch.tensor([[0] * 5 + [1] * 8])).logits[:, 10:]
    assert torch.allclose(restarted, alone, atol=1e-10)  # used to attend to the cached document 0
    assert torch.allclose(continued, full, atol=1e-10)  # continuing the last document is unchanged


def test_max_frames_is_enforced_per_video_part():
    torch.manual_seed(0)
    model = M63Omni(tiny(multimodal={"max_frames": 4})).eval()
    with torch.no_grad():
        build_sequence(model, [_av(model, seconds=2.0, fps=2.0, with_audio=False)])  # 4 frames: fine
        with pytest.raises(ValueError, match="max_frames"):
            build_sequence(model, [_av(model, seconds=4.0, fps=2.0, with_audio=False)])
