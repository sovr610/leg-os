"""NVFP4 post-training quantisation, simulated (docs/RESEARCH_2026-12.md §11; Track G G5).

NVFP4 stores each weight as a 4-bit FP4 E2M1 value (sign + magnitudes
{0, 0.5, 1, 1.5, 2, 3, 4, 6}) times a per-block scale: one FP8 E4M3 scale per 16
consecutive elements along the GEMM reduction dimension, times one FP32 scale per
tensor. That is 4.5 bits per element plus 32 bits per tensor.

This module is a *fake-quant* reference: :func:`quantize_nvfp4` produces the codes
and scales a kernel would store, :meth:`NVFP4Tensor.dequantize` returns the values
the GEMM would see, and :func:`quant_error` reports the error. It runs on CPU and
measures nothing about speed. Scales follow the PTQ recipe the research cites
(Nemotron 3 Super): the tensor scale maps the largest block scale onto the E4M3
range, block scales are the block absmax over 6 (``"max"``) or the multiple of it
that minimises the block's squared error (``"mse"``), and every block scale is
rounded to E4M3 before use. :func:`quantize_experts_` applies it to the routed
experts only: routers stay FP32 and attention, recurrent mixers, shared experts,
embeddings, the LM head and MTP stay at full precision, as the research recommends.
Capacity accounting lives in :func:`m63_omni.runtime.capacity.quantized_weight_bytes`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Optional

import torch
import torch.nn.functional as F

E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # magnitude of codes 0..7; bit 3 is the sign
FP4_MAX = 6.0
E4M3_MAX = 448.0
BLOCK = 16
BITS_PER_ELEMENT = 4.0 + 8.0 / BLOCK  # FP4 value + its share of one FP8 block scale
_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
MSE_CANDIDATES = tuple(0.70 + 0.025 * i for i in range(13))  # multiples of absmax/6 searched by scale_search="mse"


def e2m1_codes(x: torch.Tensor) -> torch.Tensor:
    """FP4 E2M1 codes (uint8, 0..15) of ``x``: round to nearest, ties to even code, saturating at +-6."""
    mag = x.abs().float().clamp(max=FP4_MAX)
    mids = torch.tensor(_MIDPOINTS, dtype=mag.dtype, device=mag.device)
    idx = torch.bucketize(mag, mids, right=False)  # mag <= mids[i] -> i: a tie lands on the lower code
    tie = (idx < len(_MIDPOINTS)) & (mag == mids[idx.clamp(max=len(_MIDPOINTS) - 1)])
    idx = torch.where(tie & (idx % 2 == 1), idx + 1, idx)  # ties go to the even code
    sign = (x < 0) & (idx > 0)
    return (idx + 8 * sign.long()).to(torch.uint8)


def e2m1_decode(codes: torch.Tensor) -> torch.Tensor:
    vals = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=codes.device)
    c = codes.long()
    mag = vals[c % 8]
    return torch.where(c >= 8, -mag, mag)


def round_e2m1(x: torch.Tensor) -> torch.Tensor:
    """``x`` rounded onto the FP4 E2M1 grid (float32)."""
    return e2m1_decode(e2m1_codes(x))


def round_e4m3(x: torch.Tensor) -> torch.Tensor:
    """Non-negative ``x`` rounded to FP8 E4M3 (``float8_e4m3fn``: max 448, saturating), returned as float32."""
    return x.float().clamp(0.0, E4M3_MAX).to(torch.float8_e4m3fn).float()


@dataclass
class NVFP4Tensor:
    """Codes and scales as a kernel stores them. ``codes`` has the padded blocked shape ``[..., n_blocks, 16]``."""

    codes: torch.Tensor  # uint8 E2M1 codes
    block_scales: torch.Tensor  # float32 values exactly representable in E4M3, [..., n_blocks]
    global_scale: float
    shape: tuple[int, ...]
    block_dim: int

    def dequantize(self) -> torch.Tensor:
        vals = e2m1_decode(self.codes) * (self.block_scales * self.global_scale).unsqueeze(-1)
        return _unblock(vals, self.shape, self.block_dim)

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    def nbytes(self) -> int:
        """Storage: 4 bits per (padded) element, 1 byte per block scale, 4 bytes for the tensor scale."""
        return self.codes.numel() // 2 + self.block_scales.numel() + 4


def _block(x: torch.Tensor, block_dim: int, block: int) -> torch.Tensor:
    x = x.movedim(block_dim, -1)
    pad = (-x.shape[-1]) % block
    if pad:
        x = F.pad(x, (0, pad))
    return x.reshape(*x.shape[:-1], x.shape[-1] // block, block)


def _unblock(x: torch.Tensor, shape: tuple[int, ...], block_dim: int) -> torch.Tensor:
    moved = list(shape)
    n = moved.pop(block_dim % len(shape))
    x = x.reshape(*x.shape[:-2], -1)[..., :n]
    return x.movedim(-1, block_dim % len(shape)).reshape(shape)


def quantize_nvfp4(w: torch.Tensor, *, block_dim: int = -1, block: int = BLOCK, scale_search: str = "max",
                   candidates: tuple[float, ...] = MSE_CANDIDATES) -> NVFP4Tensor:
    """Quantise ``w`` to NVFP4 with blocks of ``block`` elements along ``block_dim`` (the GEMM reduction dim)."""
    if scale_search not in ("max", "mse"):
        raise ValueError("scale_search must be 'max' or 'mse'")
    x = _block(w.detach().float(), block_dim, block)  # [..., n_blocks, block]
    amax = x.abs().amax(-1)  # [..., n_blocks]
    top = float(amax.max()) if amax.numel() else 0.0
    g = top / (FP4_MAX * E4M3_MAX) if top > 0 else 1.0  # the largest block scale maps to E4M3's max

    def attempt(mult: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = round_e4m3(amax * mult / (FP4_MAX * g))  # stored E4M3 block scale
        eff = (s * g).unsqueeze(-1)
        codes = e2m1_codes(torch.where(eff > 0, x / eff.clamp(min=1e-30), torch.zeros_like(x)))
        err = ((e2m1_decode(codes) * eff - x) ** 2).sum(-1)
        return codes, s, err

    codes, scales, err = attempt(1.0)
    if scale_search == "mse":
        for mult in candidates:
            c2, s2, e2 = attempt(mult)
            better = e2 < err
            codes = torch.where(better.unsqueeze(-1), c2, codes)
            scales = torch.where(better, s2, scales)
            err = torch.where(better, e2, err)
    return NVFP4Tensor(codes, scales, g, tuple(w.shape), block_dim)


def fake_quant_nvfp4(w: torch.Tensor, **kw) -> torch.Tensor:
    """``w`` after an NVFP4 round trip, in ``w``'s dtype."""
    return quantize_nvfp4(w, **kw).dequantize().to(w.dtype)


@dataclass(frozen=True)
class QuantError:
    mse: float
    rel_fro: float  # ||q - w|| / ||w||
    max_abs: float
    sqnr_db: float  # 10 log10(||w||^2 / ||q - w||^2)
    cosine: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def quant_error(ref: torch.Tensor, q: torch.Tensor) -> QuantError:
    r, d = ref.detach().double().flatten(), (q.detach().double() - ref.detach().double()).flatten()
    sig, noise = float((r * r).sum()), float((d * d).sum())
    cos = float(F.cosine_similarity(r, q.detach().double().flatten(), dim=0)) if sig > 0 else 1.0
    return QuantError(
        mse=noise / max(r.numel(), 1),
        rel_fro=math.sqrt(noise / sig) if sig > 0 else 0.0,
        max_abs=float(d.abs().max()) if d.numel() else 0.0,
        sqnr_db=10 * math.log10(sig / noise) if noise > 0 and sig > 0 else math.inf,
        cosine=cos,
    )


#: Routed-expert tensors of :class:`~m63_omni.model.moe.MoELayer`, all laid out ``[E, K, N]`` (reduction dim 1).
EXPERT_WEIGHTS = ("w_gate", "w_up", "w_down")


@torch.no_grad()
def quantize_experts_(model: torch.nn.Module, *, scale_search: str = "mse", include_shared: bool = False,
                      block: int = BLOCK) -> dict[str, QuantError]:
    """Replace every routed expert weight with its NVFP4 round trip, in place; return the error per tensor.

    Only routed experts are quantised by default (``include_shared`` adds the shared experts' linears). Routers,
    attention and recurrent projections, norms, embeddings, the LM head and MTP keep full precision. Blocks run
    along each expert matrix's reduction dimension, as an FP4 GEMM consumes them.
    """
    from ..model.moe import MoELayer

    report: dict[str, QuantError] = {}
    for name, mod in model.named_modules():
        if not isinstance(mod, MoELayer) or name.startswith("mtp"):
            continue
        for attr in EXPERT_WEIGHTS:
            p = getattr(mod, attr)
            q = fake_quant_nvfp4(p.data, block_dim=1, block=block, scale_search=scale_search)
            report[f"{name}.{attr}"] = quant_error(p.data, q)
            p.data.copy_(q)
        if include_shared:
            for i, sh in enumerate(mod.shared):
                for lname, lin in sh.named_children():
                    if isinstance(lin, torch.nn.Linear):  # weight [out, in]: the reduction dim is the last one
                        q = fake_quant_nvfp4(lin.weight.data, block_dim=-1, block=block, scale_search=scale_search)
                        report[f"{name}.shared.{i}.{lname}"] = quant_error(lin.weight.data, q)
                        lin.weight.data.copy_(q)
    return report


@torch.no_grad()
def logits_drift(reference: torch.nn.Module, quantized: torch.nn.Module, input_ids: torch.Tensor,
                 temperature: float = 1.0) -> dict[str, float]:
    """Output-level PTQ error on ``input_ids``: mean KL(p_ref || p_quant), top-1 agreement, max |logit diff|."""
    a = reference(input_ids).logits.float()
    b = quantized(input_ids).logits.float()
    lp, lq = torch.log_softmax(a / temperature, -1), torch.log_softmax(b / temperature, -1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    return {"kl_mean": float(kl.mean()), "kl_max": float(kl.max()),
            "top1_agreement": float((a.argmax(-1) == b.argmax(-1)).float().mean()),
            "max_abs_logit_diff": float((a - b).abs().max())}


def summarize_errors(report: dict[str, QuantError]) -> dict[str, Optional[float]]:
    if not report:
        return {"tensors": 0, "worst_rel_fro": None, "mean_sqnr_db": None, "min_cosine": None}
    errs = list(report.values())
    finite = [e.sqnr_db for e in errs if math.isfinite(e.sqnr_db)]
    return {"tensors": len(errs), "worst_rel_fro": max(e.rel_fro for e in errs),
            "mean_sqnr_db": sum(finite) / len(finite) if finite else math.inf,
            "min_cosine": min(e.cosine for e in errs)}


__all__ = ["E2M1_VALUES", "FP4_MAX", "E4M3_MAX", "BLOCK", "BITS_PER_ELEMENT", "e2m1_codes", "e2m1_decode", "round_e2m1",
           "round_e4m3", "NVFP4Tensor", "quantize_nvfp4", "fake_quant_nvfp4", "QuantError", "quant_error",
           "quantize_experts_", "logits_drift", "summarize_errors", "EXPERT_WEIGHTS"]
