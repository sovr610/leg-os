"""Dropless MoE expert computation (blueprint §4, §7).

Token dropping is forbidden: every (token, selected expert) pair is computed.
Three implementations share one contract and are cross-checked in tests:

* :func:`moe_reference`   — naive per-expert masking loop (numerical reference);
* :func:`moe_grouped`     — sort-by-expert permutation + per-group GEMMs
  (MegaBlocks-style grouped GEMM with variable group sizes);
* :func:`moe_padded_bmm`  — block-padded batched GEMM over all experts
  (fast when loads are balanced; padding is masked, never dropped).

Expert weights are stacked: ``w_gate, w_up: [E, d, h]``, ``w_down: [E, h, d]``;
an expert computes ``down(silu(x @ w_gate) * (x @ w_up))`` (SwiGLU). With
``clamp > 0`` every implementation applies the same activation clamp
(:func:`swiglu_act`, DeepSeek-V4): the gate pre-activation is capped at
``+clamp`` and the linear branch is clamped to ``[-clamp, clamp]``.

LatentMoE (:func:`latent_moe`, ``moe.latent_ratio > 0``): any implementation above runs unchanged on a latent
input ``z = x W_down^T`` with expert weights of latent width ``l`` (``[E, l, h]`` / ``[E, h, l]``); the weighted
expert aggregate (optionally RMS-normalised, Kimi K3's Stable LatentMoE) is projected back with ``W_up``.
Because the up-projection is applied once to the aggregate, every implementation still computes exactly the same
function, and all-to-all dispatch moves ``l``-wide activations instead of ``d``-wide ones.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class TokenDropError(RuntimeError):
    """Raised if any routed token-slot would not be computed (a correctness bug)."""


def swiglu_act(gate: torch.Tensor, up: torch.Tensor, clamp: float = 0.0) -> torch.Tensor:
    """``silu(gate) * up``; with ``clamp > 0`` the gate is capped at ``+clamp`` and ``up`` clamped to ``[-clamp, clamp]``.

    DeepSeek-V4 ties MoE loss spikes to activation outliers and bounds them this way at no quality cost;
    bounded activations also suit FP8/FP4. ``clamp = 0`` is the plain SwiGLU.
    """
    if clamp > 0:
        gate = gate.clamp(max=clamp)
        up = up.clamp(-clamp, clamp)
    return F.silu(gate) * up


def _swiglu(x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor, wd: torch.Tensor, clamp: float = 0.0) -> torch.Tensor:
    return swiglu_act(x @ wg, x @ wu, clamp) @ wd


def moe_reference(
    x: torch.Tensor, idx: torch.Tensor, weight: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor,
    *, clamp: float = 0.0,
) -> torch.Tensor:
    """x: [N, d]; idx, weight: [N, k]. Returns [N, d]."""
    out = torch.zeros_like(x)
    for e in range(w_gate.shape[0]):
        hit = idx == e  # [N, k]
        rows = hit.any(dim=-1)
        if not rows.any():
            continue
        w = (weight * hit).sum(dim=-1)[rows].unsqueeze(-1)
        out[rows] += w.to(x.dtype) * _swiglu(x[rows], w_gate[e], w_up[e], w_down[e], clamp)
    return out


def expert_counts(idx: torch.Tensor, num_experts: int) -> torch.Tensor:
    return torch.bincount(idx.reshape(-1), minlength=num_experts)


def moe_grouped(
    x: torch.Tensor, idx: torch.Tensor, weight: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor,
    *, clamp: float = 0.0,
) -> torch.Tensor:
    N, k = idx.shape
    E = w_gate.shape[0]
    flat_idx = idx.reshape(-1)
    order = torch.argsort(flat_idx, stable=True)
    token_of_slot = order // k
    counts = expert_counts(idx, E)
    if int(counts.sum()) != N * k:
        raise TokenDropError("grouped dispatch lost token slots")
    xs = x[token_of_slot]
    ys = torch.empty_like(xs)
    start = 0
    for e, c in enumerate(counts.tolist()):
        if c:
            ys[start : start + c] = _swiglu(xs[start : start + c], w_gate[e], w_up[e], w_down[e], clamp)
            start += c
    ws = weight.reshape(-1)[order].unsqueeze(-1).to(x.dtype)
    out = torch.zeros_like(x)
    out.index_add_(0, token_of_slot, ys * ws)
    return out


def moe_padded_bmm(
    x: torch.Tensor, idx: torch.Tensor, weight: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor,
    *, clamp: float = 0.0,
) -> torch.Tensor:
    N, k = idx.shape
    E, d, _ = w_gate.shape
    counts = expert_counts(idx, E)
    cap = int(counts.max()) if N else 0
    if cap == 0:
        return torch.zeros_like(x)
    flat_idx = idx.reshape(-1)
    order = torch.argsort(flat_idx, stable=True)
    sorted_e = flat_idx[order]
    offsets = torch.cumsum(counts, 0) - counts
    rank_in_group = torch.arange(N * k, device=x.device) - offsets[sorted_e]
    buf = x.new_zeros(E, cap, d)
    buf[sorted_e, rank_in_group] = x[order // k]
    h = swiglu_act(torch.bmm(buf, w_gate), torch.bmm(buf, w_up), clamp)
    yb = torch.bmm(h, w_down)  # [E, cap, d]
    ys = yb[sorted_e, rank_in_group]
    if ys.shape[0] != N * k:
        raise TokenDropError("padded dispatch lost token slots")
    ws = weight.reshape(-1)[order].unsqueeze(-1).to(x.dtype)
    out = torch.zeros_like(x)
    out.index_add_(0, order // k, ys * ws)
    return out


def grouped_mm_available() -> bool:
    return hasattr(torch, "_grouped_mm")


def moe_grouped_mm(
    x: torch.Tensor, idx: torch.Tensor, weight: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor,
    *, clamp: float = 0.0,
) -> torch.Tensor:
    """One grouped GEMM per projection via ``torch._grouped_mm`` (variable-size expert groups).

    Tokens are permuted so each expert's slots are contiguous and the three
    projections each run as a single grouped matmul over all experts — no Python
    loop over experts. On GPU this targets the CUTLASS grouped-GEMM kernels
    (BF16, dims aligned to 16); it is a private PyTorch API, so callers must gate on
    :func:`grouped_mm_available` and keep the reference as the fallback.
    """
    N, k = idx.shape
    E = w_gate.shape[0]
    flat_idx = idx.reshape(-1)
    order = torch.argsort(flat_idx, stable=True)
    counts = expert_counts(idx, E)
    if int(counts.sum()) != N * k:
        raise TokenDropError("grouped-mm dispatch lost token slots")
    offs = torch.cumsum(counts, 0).to(torch.int32)
    xs = x[order // k]
    h = swiglu_act(torch._grouped_mm(xs, w_gate, offs=offs), torch._grouped_mm(xs, w_up, offs=offs), clamp)
    ys = torch._grouped_mm(h, w_down, offs=offs)
    ws = weight.reshape(-1)[order].unsqueeze(-1).to(x.dtype)
    out = torch.zeros_like(x)
    out.index_add_(0, order // k, ys * ws)
    return out


def latent_moe(
    impl, x: torch.Tensor, idx: torch.Tensor, weight: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor,
    w_down: torch.Tensor, *, latent_in: torch.Tensor, latent_out: torch.Tensor, norm_weight: torch.Tensor | None = None,
    eps: float = 1e-6, **kw,
) -> torch.Tensor:
    """LatentMoE around any expert implementation ``impl`` (one of :data:`IMPLEMENTATIONS`).

    ``x [N, d]``; ``latent_in [l, d]`` and ``latent_out [d, l]`` are ``nn.Linear`` weights (the shared down and up
    projections); the expert weights are latent-width. ``norm_weight [l]`` applies an RMSNorm (FP32 statistics) to
    the latent aggregate before the up-projection. ``kw`` (e.g. ``clamp``) goes to ``impl``.
    """
    z = F.linear(x, latent_in)
    y = impl(z, idx, weight, w_gate, w_up, w_down, **kw)
    if norm_weight is not None:
        yf = y.float() if y.dtype in (torch.float16, torch.bfloat16) else y
        y = (yf * torch.rsqrt(yf.pow(2).mean(-1, keepdim=True) + eps) * norm_weight.to(yf.dtype)).to(y.dtype)
    return F.linear(y, latent_out)


IMPLEMENTATIONS = {"reference": moe_reference, "grouped": moe_grouped, "padded": moe_padded_bmm}
if grouped_mm_available():
    IMPLEMENTATIONS["grouped_mm"] = moe_grouped_mm
