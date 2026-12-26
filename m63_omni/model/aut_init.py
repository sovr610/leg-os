"""Initialise the audio encoder from a Qwen3-ASR AuT state dict (``docs/RESEARCH_2026-12.md`` §6, Track E F5).

The audio tower of Qwen3-ASR-1.7B (Apache-2.0) is an AuT-family encoder: 24 pre-LayerNorm transformer
layers of width 1024 with 16 heads and a 4096 FFN over 128-bin log-mel input (25 ms window, 10 ms hop),
behind a Conv2d front end (``downsample_hidden_size`` 480) that downsamples time 8x (12.5 tokens/s).
M63's encoder has the same width, heads, MLP ratio, mel bins and framing, so with
``audio_frontend: conv2d`` and ``audio_layers: 24`` (``configs/aut_audio.yaml``) every AuT tensor except the
LLM adapter maps onto it.

Source layout (parameter names of the Qwen3-ASR checkpoint, under ``thinker.audio_tower.``; ``audio_tower.``
or no prefix are accepted too)::

    conv2d{1,2,3}.{weight,bias}          [C, 1|C, 3, 3], [C]          -> frontend.conv2d{1,2,3}
    conv_out.weight                      [W, C * ceil(mel / 8)]       -> frontend.conv_out (no bias)
    layers.{i}.self_attn.{q,k,v}_proj.*  [W, W], [W]                  -> layers.{i}.qkv (concatenated q, k, v)
    layers.{i}.self_attn.out_proj.*      [W, W], [W]                  -> layers.{i}.proj
    layers.{i}.self_attn_layer_norm.*    [W]                          -> layers.{i}.ln1
    layers.{i}.final_layer_norm.*        [W]                          -> layers.{i}.ln2
    layers.{i}.fc1.*, fc2.*              [F, W], [F] / [W, F], [W]    -> layers.{i}.fc1, fc2
    ln_post.*                            [W]                          -> ln_post
    proj1.*, proj2.*                     AuT's adapter to its LLM     -> unused (M63's ``audio_proj`` is its own)

Every mapped tensor must match the target shape exactly and the source must hold exactly
``audio_layers`` layers; missing, unexpected or misshapen tensors raise :class:`AuTInitError` naming them,
and nothing is copied unless the whole map checks out.

What does *not* carry over, so a short re-alignment phase is expected before the encoder is frozen or
trusted (the research's "front-end mismatch"):

* M63's log-mel uses an HTK-style filterbank, n_fft 512 and an absolute ``-8`` clamp; AuT uses Whisper's
  Slaney filterbank, n_fft 400 and a dynamic-range clamp;
* the front end here is causal in time (left padding only); AuT pads symmetrically;
* M63 adds its own sinusoidal positions over the whole stream and attends causally with a two-chunk
  lookback; AuT restarts positions per chunk and uses windowed attention (``n_window`` 50 / 800);
* the learned 2x pool to 6.25 tokens/s and M63's byte-level CTC head are new parameters.
No AuT weights ship with this repository; the loader is exercised with synthetic state dicts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

import torch
import torch.nn as nn

from ..config import MultimodalConfig

__all__ = ["AUT_QWEN3_ASR_1_7B", "AuTInitError", "AuTLoadReport", "aut_config_mismatches", "map_aut_state_dict",
           "load_aut_audio_encoder", "AUT_PREFIXES"]

#: Published shape of the Qwen3-ASR-1.7B audio tower (``thinker_config.audio_config`` of its config.json).
AUT_QWEN3_ASR_1_7B: dict[str, Any] = {
    "audio_layers": 24, "audio_width": 1024, "audio_heads": 16, "audio_mlp_ratio": 4, "mel_bins": 128,
    "audio_frontend_channels": 480, "hop_ms": 10.0, "window_ms": 25.0, "audio_sample_rate": 16000,
    "audio_frontend": "conv2d",
}
AUT_PREFIXES = ("thinker.audio_tower.", "audio_tower.", "")
_UNUSED = ("proj1.weight", "proj1.bias", "proj2.weight", "proj2.bias", "positional_embedding.positional_embedding")
_LAYER_PARTS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj",
                "self_attn_layer_norm", "final_layer_norm", "fc1", "fc2")


class AuTInitError(ValueError):
    """The state dict does not map onto this audio encoder; ``problems`` lists every reason."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = list(problems)
        shown = "; ".join(self.problems[:12]) + (f"; ... ({len(self.problems)} problems)" if len(self.problems) > 12 else "")
        super().__init__(f"AuT state dict does not fit the audio encoder: {shown}")


@dataclass
class AuTLoadReport:
    prefix: str
    loaded: list[str] = field(default_factory=list)  # target parameter names (relative to the AudioEncoder)
    fresh: list[str] = field(default_factory=list)  # target parameters left at their initialisation
    unused: list[str] = field(default_factory=list)  # source keys deliberately not mapped (AuT's LLM adapter)

    def to_dict(self) -> dict[str, Any]:
        return {"prefix": self.prefix, "loaded": len(self.loaded), "fresh": list(self.fresh), "unused": list(self.unused)}


def aut_config_mismatches(mm: MultimodalConfig, dims: Mapping[str, Any] = AUT_QWEN3_ASR_1_7B) -> list[str]:
    """Config fields that differ from the published AuT shape (``[]`` for ``configs/aut_audio.yaml``)."""
    return [f"multimodal.{k}={getattr(mm, k)!r} (AuT: {v!r})" for k, v in dims.items() if getattr(mm, k) != v]


def _detect_prefix(sd: Mapping[str, Any]) -> str:
    for prefix in AUT_PREFIXES:
        if f"{prefix}conv2d1.weight" in sd:
            return prefix
    raise AuTInitError(["no AuT front end found (expected 'conv2d1.weight' under one of "
                        f"{[p or '<no prefix>' for p in AUT_PREFIXES]})"])


def map_aut_state_dict(sd: Mapping[str, torch.Tensor], cfg: MultimodalConfig,
                       prefix: Optional[str] = None) -> tuple[dict[str, torch.Tensor], list[str], str]:
    """Translate AuT keys to ``AudioEncoder`` parameter names: ``(mapped, unused_source_keys, prefix)``.

    Checks key presence, layer count and unexpected keys; shapes are checked by :func:`load_aut_audio_encoder`.
    """
    if cfg.audio_frontend != "conv2d":
        raise AuTInitError(["audio_frontend must be conv2d to take an AuT front end"])
    prefix = _detect_prefix(sd) if prefix is None else prefix
    own = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
    problems: list[str] = []
    layer_ids = sorted({int(k.split(".")[1]) for k in own if k.startswith("layers.") and k.split(".")[1].isdigit()})
    if layer_ids != list(range(len(layer_ids))):
        problems.append(f"source layer indices are not contiguous from 0: {layer_ids[:8]}...")
    if len(layer_ids) != cfg.audio_layers:
        problems.append(f"source has {len(layer_ids)} layers, the encoder has audio_layers={cfg.audio_layers}")
    mapped: dict[str, torch.Tensor] = {}
    used: set[str] = set()

    def take(key: str) -> Optional[torch.Tensor]:
        if key not in own:
            problems.append(f"missing {prefix}{key}")
            return None
        used.add(key)
        t = own[key]
        if not isinstance(t, torch.Tensor) or not t.is_floating_point():
            problems.append(f"{prefix}{key} is not a floating-point tensor")
            return None
        if not bool(torch.isfinite(t).all()):
            problems.append(f"{prefix}{key} has non-finite values")
        return t

    for i in (1, 2, 3):
        for kind in ("weight", "bias"):
            t = take(f"conv2d{i}.{kind}")
            if t is not None:
                mapped[f"frontend.conv2d{i}.{kind}"] = t
    t = take("conv_out.weight")
    if t is not None:
        mapped["frontend.conv_out.weight"] = t
    for i in range(min(len(layer_ids), cfg.audio_layers)):
        src = f"layers.{i}."
        qkv_w = [take(f"{src}self_attn.{n}_proj.weight") for n in "qkv"]
        qkv_b = [take(f"{src}self_attn.{n}_proj.bias") for n in "qkv"]
        if all(x is not None for x in qkv_w) and len({tuple(x.shape) for x in qkv_w}) == 1:
            mapped[f"layers.{i}.qkv.weight"] = torch.cat(qkv_w, dim=0)
        elif all(x is not None for x in qkv_w):
            problems.append(f"{prefix}{src}self_attn q/k/v weights differ in shape")
        if all(x is not None for x in qkv_b) and len({tuple(x.shape) for x in qkv_b}) == 1:
            mapped[f"layers.{i}.qkv.bias"] = torch.cat(qkv_b, dim=0)
        elif all(x is not None for x in qkv_b):
            problems.append(f"{prefix}{src}self_attn q/k/v biases differ in shape")
        for src_name, dst_name in (("self_attn.out_proj", "proj"), ("self_attn_layer_norm", "ln1"),
                                   ("final_layer_norm", "ln2"), ("fc1", "fc1"), ("fc2", "fc2")):
            for kind in ("weight", "bias"):
                t = take(f"{src}{src_name}.{kind}")
                if t is not None:
                    mapped[f"layers.{i}.{dst_name}.{kind}"] = t
    for kind in ("weight", "bias"):
        t = take(f"ln_post.{kind}")
        if t is not None:
            mapped[f"ln_post.{kind}"] = t
    unused = sorted(k for k in own if k in _UNUSED)
    unexpected = sorted(k for k in own if k not in used and k not in _UNUSED
                        and not (k.startswith("layers.") and k.split(".")[1].isdigit() and int(k.split(".")[1]) >= cfg.audio_layers))
    problems.extend(f"unexpected {prefix}{k}" for k in unexpected[:20])
    if problems:
        raise AuTInitError(problems)
    return mapped, [prefix + k for k in unused], prefix


def load_aut_audio_encoder(target: nn.Module, state_dict: Mapping[str, torch.Tensor], *,
                           prefix: Optional[str] = None) -> AuTLoadReport:
    """Copy an AuT state dict into ``target`` (an ``M63Omni``, ``MultimodalFrontEnd`` or ``AudioEncoder``).

    All-or-nothing: every mapped tensor is shape-checked before the first copy. Returns which encoder
    parameters were loaded, which stay at their initialisation (the 2x pool, the CTC head) and which source
    tensors were deliberately left unused.
    """
    from .encoders import AudioEncoder

    encoder = target
    if not isinstance(encoder, AudioEncoder):
        encoder = getattr(getattr(target, "multimodal", target), "audio", None)
    if not isinstance(encoder, AudioEncoder):
        raise TypeError("target must be an M63Omni with a multimodal front end, a MultimodalFrontEnd or an AudioEncoder")
    mapped, unused, prefix = map_aut_state_dict(state_dict, encoder.cfg, prefix)
    params = dict(encoder.named_parameters())
    problems = [f"no target parameter {k}" for k in mapped if k not in params]
    problems += [f"{k}: source shape {tuple(v.shape)} != target shape {tuple(params[k].shape)}"
                 for k, v in mapped.items() if k in params and tuple(v.shape) != tuple(params[k].shape)]
    if problems:
        raise AuTInitError(problems)
    with torch.no_grad():
        for k, v in mapped.items():
            params[k].copy_(v.to(dtype=params[k].dtype, device=params[k].device))
    return AuTLoadReport(prefix, sorted(mapped), sorted(k for k in params if k not in mapped), unused)
