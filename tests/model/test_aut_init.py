"""AuT audio front end (Conv2d 8x + learned 2x pool) and the Qwen3-ASR AuT state-dict loader
(RESEARCH_2026-12 §6, Track E F5). No AuT weights ship with the repo: every checkpoint here is synthetic."""

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from m63_omni.common import Modality
from m63_omni.config import ConfigError, load_config, tiny
from m63_omni.model.aut_init import (
    AUT_QWEN3_ASR_1_7B,
    AuTInitError,
    aut_config_mismatches,
    load_aut_audio_encoder,
)
from m63_omni.model.interleave import AVPart, build_sequence
from m63_omni.model.m63 import M63Omni
from m63_omni.model.manifest import build_manifest

ROOT = Path(__file__).resolve().parents[2]
MM = {"audio_frontend": "conv2d", "audio_frontend_channels": 8, "audio_init": "aut", "audio_attention": "causal"}


def _model(**mm):
    torch.manual_seed(0)
    return M63Omni(tiny(multimodal={**MM, **mm})).eval()


def _synthetic_aut(cfg, prefix="thinker.audio_tower.", layers=None, seed=1):
    """An AuT-shaped state dict (Qwen3-ASR parameter names) for the tiny audio shape."""
    g = torch.Generator().manual_seed(seed)
    W, C, Fm, H = cfg.audio_width, cfg.audio_frontend_channels, cfg.mel_bins, cfg.audio_mlp_ratio * cfg.audio_width
    f = Fm
    for _ in range(3):
        f = (f + 1) // 2

    def r(*shape):
        return torch.randn(*shape, generator=g) * 0.1

    sd = {}
    for i, cin in ((1, 1), (2, C), (3, C)):
        sd[f"conv2d{i}.weight"], sd[f"conv2d{i}.bias"] = r(C, cin, 3, 3), r(C)
    sd["conv_out.weight"] = r(W, C * f)
    for i in range(cfg.audio_layers if layers is None else layers):
        p = f"layers.{i}."
        for n in ("q", "k", "v", "out"):
            sd[f"{p}self_attn.{n}_proj.weight"], sd[f"{p}self_attn.{n}_proj.bias"] = r(W, W), r(W)
        for n in ("self_attn_layer_norm", "final_layer_norm"):
            sd[f"{p}{n}.weight"], sd[f"{p}{n}.bias"] = 1 + r(W), r(W)
        sd[f"{p}fc1.weight"], sd[f"{p}fc1.bias"] = r(H, W), r(H)
        sd[f"{p}fc2.weight"], sd[f"{p}fc2.bias"] = r(W, H), r(W)
    sd["ln_post.weight"], sd["ln_post.bias"] = 1 + r(W), r(W)
    sd["proj1.weight"], sd["proj1.bias"] = r(W, W), r(W)
    sd["proj2.weight"], sd["proj2.bias"] = r(2 * W, W), r(2 * W)
    return {prefix + k: v for k, v in sd.items()}


def _reference_layer(sd, p, x, heads, mask):
    """Qwen / Whisper pre-norm encoder layer from separate q/k/v projections (independent of EncoderLayer)."""
    def lin(n, t):
        return F.linear(t, sd[f"{p}{n}.weight"], sd[f"{p}{n}.bias"])

    W = x.shape[-1]
    h = F.layer_norm(x, (W,), sd[f"{p}self_attn_layer_norm.weight"], sd[f"{p}self_attn_layer_norm.bias"])
    B, L, _ = h.shape

    def split(t):
        return t.view(B, L, heads, W // heads).transpose(1, 2)

    q, k, v = (split(lin(f"self_attn.{n}_proj", h)) for n in "qkv")
    att = (q @ k.transpose(-1, -2)) / (W // heads) ** 0.5
    att = att.masked_fill(~mask, float("-inf")).softmax(-1)
    x = x + lin("self_attn.out_proj", (att @ v).transpose(1, 2).reshape(B, L, W))
    h = F.layer_norm(x, (W,), sd[f"{p}final_layer_norm.weight"], sd[f"{p}final_layer_norm.bias"])
    return x + lin("fc2", F.gelu(lin("fc1", h)))


def test_default_front_end_is_unchanged():
    m = M63Omni(tiny())
    assert tiny().multimodal.audio_frontend == "conv1d" and not hasattr(m.multimodal.audio, "frontend")
    assert len(m.multimodal.audio.convs) == 4


def test_conv2d_front_end_rates_and_shapes():
    m = _model()
    a = m.multimodal.audio
    assert a.tokens_per_second() == 6.25 and a.tokens_per_second(True) == 12.5
    with torch.no_grad():
        feats, ctc, ends = m.multimodal.encode_audio(torch.randn(16000 * 2))
        hifi, _, hends = m.multimodal.encode_audio(torch.randn(16000 * 2), high_fidelity=True)
    assert feats.shape[1] == 12 and hifi.shape[1] == 25  # 200 mel frames: //16 pooled, //8 native AuT rate
    assert ends[0] == pytest.approx(160.0) and hends[0] == pytest.approx(80.0)
    native = _model(audio_downsample=8, audio_tokens_per_second=12.5)
    assert native.multimodal.audio.pool is None
    wave = torch.randn(16000)
    with torch.no_grad():
        lean = native.multimodal.encode_audio(wave)
        hifi_native = native.multimodal.encode_audio(wave, high_fidelity=True)
    assert lean[0].shape[1] == 12
    # the native rate already is the 12.5 Hz AuT rate: high fidelity is a no-op, not an error
    assert native.multimodal.audio.tokens_per_second(True) == native.multimodal.audio.tokens_per_second() == 12.5
    torch.testing.assert_close(hifi_native[0], lean[0], atol=0, rtol=0)
    torch.testing.assert_close(hifi_native[2], lean[2], atol=0, rtol=0)


def test_high_fidelity_parts_at_the_native_aut_rate_interleave():
    """A high-fidelity AV part (media.inspect's default request) builds on the downsample-8 AuT config, with the same
    4-s audio chunk and window grid as a lean part."""
    from m63_omni.model.encoders import audio_token_rate

    m = _model(audio_downsample=8, audio_tokens_per_second=12.5)
    mm = m.cfg.multimodal
    assert audio_token_rate(mm, True) == audio_token_rate(mm, False) == 12.5
    assert audio_token_rate(tiny().multimodal, True) == 12.5 and audio_token_rate(tiny().multimodal) == 6.25
    wave = torch.randn(16000 * 2)
    with torch.no_grad():
        hifi = build_sequence(m, [AVPart("a", audio=wave, high_fidelity_audio=True)])
        lean = build_sequence(m, [AVPart("a", audio=wave)])
    audio = int(Modality.AUDIO)
    assert hifi.modality_ids[0].tolist().count(audio) == lean.modality_ids[0].tolist().count(audio) == 25
    assert hifi.input_ids.tolist() == lean.input_ids.tolist()


@pytest.mark.parametrize("hifi", [False, True])
def test_conv2d_front_end_is_causal(hifi):
    m = _model()
    g = torch.Generator().manual_seed(0)
    a1 = torch.randn(16000 * 3, generator=g)
    a2 = a1.clone()
    a2[int(16000 * 1.3):] = torch.randn(a2[int(16000 * 1.3):].shape, generator=g)
    with torch.no_grad():
        f1, _, ends = m.multimodal.encode_audio(a1, hifi)
        f2, _, _ = m.multimodal.encode_audio(a2, hifi)
    keep = int((ends <= 1300).sum())
    assert keep > 0
    torch.testing.assert_close(f1[:, :keep], f2[:, :keep], atol=0, rtol=0)
    assert not torch.equal(f1, f2)


def test_av_parts_interleave_with_the_conv2d_front_end():
    m = _model(av_chunk_ms=1280)
    with torch.no_grad():
        seq = build_sequence(m, [AVPart("a", audio=torch.randn(16000 * 2))])
    assert seq.modality_ids[0].tolist().count(int(Modality.AUDIO)) == 12


def test_synthetic_aut_checkpoint_maps_exactly():
    m = _model(audio_mlp_ratio=4)
    cfg = m.cfg.multimodal
    raw = _synthetic_aut(cfg)
    report = load_aut_audio_encoder(m, raw)
    sd = {k[len("thinker.audio_tower."):]: v for k, v in raw.items()}
    enc = m.multimodal.audio
    assert report.prefix == "thinker.audio_tower."
    assert set(report.fresh) == {"pool.weight", "pool.bias", "ctc_head.weight", "ctc_head.bias"}
    assert report.unused == sorted("thinker.audio_tower." + k for k in ("proj1.weight", "proj1.bias", "proj2.weight", "proj2.bias"))
    # front end: the AuT conv stack plus conv_out over (channel-major, mel-minor) features
    mel = enc.mel(torch.randn(1, 16000))
    x = mel.unsqueeze(1)
    for i in (1, 2, 3):
        x = F.gelu(F.conv2d(F.pad(x, (2, 0, 1, 1)), sd[f"conv2d{i}.weight"], sd[f"conv2d{i}.bias"], stride=2))
    x = x[..., : mel.shape[-1] // 8]
    C, Fm = x.shape[1], x.shape[2]
    ref = torch.einsum("bcft,wcf->btw", x, sd["conv_out.weight"].view(-1, C, Fm))
    with torch.no_grad():
        torch.testing.assert_close(enc.frontend(mel), ref, atol=1e-5, rtol=1e-5)
    # every transformer layer equals the separate-q/k/v reference
    h = torch.randn(1, 10, cfg.audio_width)
    mask = torch.ones(10, 10, dtype=torch.bool).tril()
    with torch.no_grad():
        for i, layer in enumerate(enc.layers):
            torch.testing.assert_close(layer(h, mask), _reference_layer(sd, f"layers.{i}.", h, cfg.audio_heads, mask),
                                       atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(enc.ln_post.weight, sd["ln_post.weight"])
    # gradients still flow through the loaded encoder (re-alignment phase)
    m.train()
    feats, _, _ = m.multimodal.encode_audio(torch.randn(16000))
    feats.pow(2).mean().backward()
    assert enc.frontend.conv2d1.weight.grad is not None and enc.layers[0].qkv.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("prefix", ["audio_tower.", ""])
def test_other_prefixes_are_detected(prefix):
    m = _model()
    assert load_aut_audio_encoder(m.multimodal, _synthetic_aut(m.cfg.multimodal, prefix=prefix)).prefix == prefix


def test_strict_checks_reject_and_copy_nothing():
    m = _model()
    cfg = m.cfg.multimodal
    before = {k: v.clone() for k, v in m.multimodal.audio.state_dict().items()}
    good = _synthetic_aut(cfg)

    def fails(sd, match):
        with pytest.raises(AuTInitError, match=match):
            load_aut_audio_encoder(m, sd)
        after = m.multimodal.audio.state_dict()
        assert all(torch.equal(before[k], after[k]) for k in before)  # all-or-nothing

    fails({k: v for k, v in good.items() if "layers.1.fc2.bias" not in k}, "missing")
    fails(_synthetic_aut(cfg, layers=3), "3 layers")
    fails({**good, "thinker.audio_tower.layers.0.self_attn.k_proj.weight": torch.zeros(cfg.audio_width, cfg.audio_width + 1)},
          "differ in shape")
    fails({**good, "thinker.audio_tower.conv_out.weight": torch.zeros(cfg.audio_width, 7)}, "source shape")
    fails({**good, "thinker.audio_tower.extra_adapter.weight": torch.zeros(1)}, "unexpected")
    fails({**good, "thinker.audio_tower.ln_post.bias": torch.full((cfg.audio_width,), float("nan"))}, "non-finite")
    fails({"model.layers.0.weight": torch.zeros(1)}, "no AuT front end")
    with pytest.raises(AuTInitError, match="conv2d"):
        load_aut_audio_encoder(M63Omni(tiny()), good)


def test_preset_matches_the_published_aut_shape():
    cfg = load_config(ROOT / "configs" / "aut_audio.yaml")
    assert aut_config_mismatches(cfg.multimodal) == []
    assert AUT_QWEN3_ASR_1_7B["audio_layers"] == 24 and cfg.multimodal.audio_downsample == 16
    assert aut_config_mismatches(tiny().multimodal)  # the tiny shape is not AuT's
    arm = load_config(ROOT / "configs" / "tournament" / "aut_audio_init.yaml").multimodal
    assert (arm.audio_layers, arm.audio_width, arm.audio_heads, arm.audio_frontend) == (24, 1024, 16, "conv2d")


def test_manifest_counts_the_aut_shape():
    full, aut = build_manifest(load_config(ROOT / "configs" / "full.yaml")), build_manifest(load_config(ROOT / "configs" / "aut_audio.yaml"))
    W, C = 1024, 480
    layer = 4 * (W * W + W) + 2 * 2 * W + (4 * W * W + 4 * W) + (4 * W * W + W)
    conv1d = (128 * W * 3 + W) + 3 * (W * W * 3 + W)
    conv2d = (C * 9 + C) + 2 * (C * C * 9 + C) + C * 16 * W + (W * W * 3 + W)  # + the learned 2x pool
    assert aut.resident["multimodal"] - full.resident["multimodal"] == 4 * layer + conv2d - conv1d
    assert aut.tensors["multimodal.audio.frontend.conv_out.weight"] == [1024, 480 * 16]
    for k in ("routed_experts", "gdn_mixers", "gqa_mixers", "embedding"):
        assert aut.resident[k] == full.resident[k]
    assert aut.active == full.active  # encoders are input-dependent, not per-text-token active


@pytest.mark.parametrize("override, message", [
    ({"audio_init": "aut"}, "audio_frontend: conv2d"),
    ({"audio_init": "whisper"}, "audio_init"),
    ({"audio_frontend": "fbank"}, "audio_frontend"),
    ({"audio_frontend": "conv2d", "audio_downsample": 4, "audio_tokens_per_second": 25.0}, "audio_downsample must be 8 or 16"),
    ({"audio_frontend_channels": 0}, "audio_frontend_channels"),
])
def test_audio_options_are_validated(override, message):
    with pytest.raises(ConfigError, match=message):
        tiny(multimodal=override)


def test_parameters_the_loader_leaves_fresh_are_never_frozen():
    """Whatever an AuT checkpoint does not provide (the 2x pool, the CTC head) keeps training at the full LR while the
    encoder schedule freezes the loaded tower (train/encoder_schedule.py ALWAYS_TRAINED)."""
    from m63_omni.train.encoder_schedule import EncoderSchedule, encoder_lr_multipliers, encoder_of

    m = _model(audio_init="aut", encoder_freeze_positions=100, encoder_lr_mult=0.1)
    report = load_aut_audio_encoder(m, _synthetic_aut(m.cfg.multimodal))
    assert report.fresh and {k.split(".")[0] for k in report.fresh} == {"pool", "ctc_head"}
    names = ["multimodal.audio." + k for k in report.fresh]
    assert all(encoder_of(n) is None for n in names)
    mult = encoder_lr_multipliers(m, m.cfg)
    assert not set(names) & set(mult) and all(encoder_of(n) == "audio" for n in mult if n.startswith("multimodal.audio."))
    EncoderSchedule(m.cfg).apply(m, 0)
    params = dict(m.named_parameters())
    assert all(params[n].requires_grad for n in names)
    assert not any(params["multimodal.audio." + k].requires_grad for k in report.loaded)
