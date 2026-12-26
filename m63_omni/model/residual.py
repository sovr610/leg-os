"""Residual-stream variants (docs/RESEARCH_2026-12.md §4.2, Track A §1.2), off by default.

The reference block is pre-norm: ``x <- x + f(RMSNorm(x))`` for each sublayer ``f`` (mixer, then FFN). With
``model.residual`` set, every sublayer instead *reads* its input from a richer residual state and *writes* its
output back into it; the sublayer itself (pre-norm, mixer or FFN) is unchanged::

    u = read(state); y = f(RMSNorm(u)); state = write(state, y)

Every variant is per position (it mixes over depth, never over time), so KV and recurrent caches, prefill +
decode, document packing and causality behave exactly as with pre-norm.

``block_attnres`` -- Block Attention Residuals (Kimi K3; "N ~ 8 recovers most of the benefit"). The layers are
split into ``residual_blocks`` equal blocks. The state is the list of completed block representations (the
token embedding first; a block's representation is the sum of its sublayer outputs) plus the running partial sum
of the current block. Each sublayer reads a softmax over those sources with its own learned pseudo-query
``w`` (keys are the RMS-normalised sources, values the sources)::

    u = sum_s softmax_s(w . RMSNorm(v_s)) v_s

The final hidden state is read the same way with an output pseudo-query. About zero parameters (one d-vector per
sublayer); the queries start at zero, a uniform average, which after the sublayer's RMSNorm equals pre-norm.

``gated`` -- Gated Residual (Qwen4: 4 branches, low-rank gates; this module's formulation, since the report gives
the shape but not every equation). ``residual_branches`` parallel streams ``S_k`` start as copies of the
embedding. Per sublayer, a rank-``residual_rank`` projection of the RMS-normalised stream mean gives per-channel
read gates ``a_k = (2/n) sigmoid(.)`` and write gates ``b_k = 2 sigmoid(.)``::

    u = sum_k a_k * S_k;  S_k <- S_k + b_k * y

At zero gate logits this is exactly pre-norm (a mean read of identical copies, unit writes); random gate weights
break the symmetry between branches. Cost per sublayer: ``d r + 2 n d r + 2 n d`` parameters.

``mhc`` -- manifold-constrained hyper-connections (DeepSeek-V4, GLM-5.3). ``n`` streams ``S`` [n, d]; from the
RMS-normalised flattened streams ``x~`` each sublayer computes::

    H_pre  = sigmoid(a_pre * x~ phi_pre + b_pre)              [n]
    H_post = 2 sigmoid(a_post * x~ phi_post + b_post)         [n]
    H_res  = Sinkhorn(exp(a_res * x~ phi_res + b_res))        [n, n], doubly stochastic
    u = H_pre . S;   S <- H_res S + H_post^T y

The doubly-stochastic ``H_res`` (Sinkhorn-Knopp, ``residual_sinkhorn_iters`` row/column normalisations) keeps the
stream mean's scale, which is what stabilises hyper-connections at depth. Initialised near pre-norm
(``H_pre = 1/n``, ``H_post = 1``, ``H_res ~ I``). About ``n d (2n + n^2)`` parameters per sublayer.

For ``gated`` and ``mhc`` the final hidden state is a learned per-branch weighted sum of the streams (weights start
at ``1/n``). The stream *view* used by memory anchors and the n-gram gate is the pre-norm-equivalent state: the
sum of the AttnRes sources, or the stream mean.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from ..config import BLOCK_ATTNRES, GATED_RESIDUAL, MHC, PRENORM, M63Config
from ..kernels.precision import acc


def _rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Weightless RMS normalisation over the last dim, in FP32 (or the input dtype if wider)."""
    xf = acc(x)
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)


def sinkhorn(logits: torch.Tensor, iters: int) -> torch.Tensor:
    """Project ``exp(logits)`` ([..., n, n]) towards the doubly-stochastic matrices (Sinkhorn-Knopp).

    Alternates row and column normalisation ``iters`` times, ending with columns, so columns sum to one exactly
    and rows to within the residual of the iteration. Every entry stays positive.
    """
    m = torch.exp(logits - logits.amax(dim=(-1, -2), keepdim=True))
    for _ in range(iters):
        m = m / m.sum(dim=-1, keepdim=True)
        m = m / m.sum(dim=-2, keepdim=True)
    return m


# ---------------------------------------------------------------- Block AttnRes
@dataclass
class AttnResState:
    blocks: list[torch.Tensor]  # completed block representations, blocks[0] = the embedding
    partial: Optional[torch.Tensor] = None  # sum of the current block's sublayer outputs (None at a block start)

    def sources(self) -> list[torch.Tensor]:
        return self.blocks + ([self.partial] if self.partial is not None else [])


def attnres_read(sources: list[torch.Tensor], query: torch.Tensor, eps: float) -> torch.Tensor:
    """Softmax over depth: ``sum_s softmax_s(query . RMSNorm(v_s)) v_s``.

    One source gets weight exactly 1 (the value passes through unchanged); it still goes through the softmax so
    every pseudo-query takes part in the graph (a zero gradient, never a missing one).
    """
    v = torch.stack(sources, dim=0)  # [S, B, T, d]
    logits = (_rms(v, eps) * acc(query)).sum(-1)  # [S, B, T]
    w = torch.softmax(logits, dim=0).unsqueeze(-1)
    return (w * acc(v)).sum(0).to(v.dtype)


class AttnResSublayer(nn.Module):
    def __init__(self, d: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.query = nn.Parameter(torch.zeros(d))  # pseudo-query; zero = uniform average over the sources

    def reset_parameters(self, std: float) -> None:
        nn.init.zeros_(self.query)

    def read(self, state: AttnResState) -> tuple[torch.Tensor, None]:
        return attnres_read(state.sources(), self.query, self.eps), None

    def write(self, state: AttnResState, y: torch.Tensor, aux: None = None) -> AttnResState:
        return AttnResState(state.blocks, y if state.partial is None else state.partial + y)


# ---------------------------------------------------------------- Gated Residual
class GatedResidualSublayer(nn.Module):
    def __init__(self, d: int, branches: int, rank: int, eps: float) -> None:
        super().__init__()
        self.n, self.d, self.eps = branches, d, eps
        self.down = nn.Linear(d, rank, bias=False)
        self.up = nn.Linear(rank, 2 * branches * d, bias=True)  # read and write gate logits per branch and channel

    def reset_parameters(self, std: float) -> None:
        nn.init.trunc_normal_(self.down.weight, std=std, a=-3 * std, b=3 * std)
        nn.init.trunc_normal_(self.up.weight, std=std, a=-3 * std, b=3 * std)
        nn.init.zeros_(self.up.bias)

    def read(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = self.n
        ctx = _rms(s.mean(-2), self.eps).to(s.dtype)
        g = acc(self.up(self.down(ctx))).unflatten(-1, (2, n, self.d))
        read = (2.0 / n) * torch.sigmoid(g[..., 0, :, :])
        write = 2.0 * torch.sigmoid(g[..., 1, :, :])
        return (read * acc(s)).sum(-2).to(s.dtype), write

    def write(self, s: torch.Tensor, y: torch.Tensor, write: torch.Tensor) -> torch.Tensor:
        return (acc(s) + write * acc(y).unsqueeze(-2)).to(s.dtype)


# ------------------------------------------------------------------------- mHC
class MHCSublayer(nn.Module):
    def __init__(self, d: int, branches: int, iters: int, eps: float) -> None:
        super().__init__()
        n = branches
        self.n, self.iters, self.eps = n, iters, eps
        self.phi = nn.Linear(n * d, 2 * n + n * n, bias=False)
        self.alpha = nn.Parameter(torch.empty(3))  # gating factors for the dynamic pre / post / res terms
        self.b_pre = nn.Parameter(torch.empty(n))
        self.b_post = nn.Parameter(torch.empty(n))
        self.b_res = nn.Parameter(torch.empty(n, n))
        self.reset_parameters(0.02)

    def reset_parameters(self, std: float) -> None:
        n = self.n
        nn.init.trunc_normal_(self.phi.weight, std=std, a=-3 * std, b=3 * std)
        with torch.no_grad():
            self.alpha.fill_(0.01)
            self.b_pre.fill_(math.log(1.0 / (n - 1)))  # sigmoid(b_pre) = 1/n: a mean read
            self.b_post.zero_()  # 2 sigmoid(0) = 1: unit writes
            self.b_res.fill_(-4.0).fill_diagonal_(0.0)  # Sinkhorn(exp(b_res)) ~ identity, a little mixing

    def coefficients(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(H_pre [.., n], H_post [.., n], H_res [.., n, n])`` for streams ``s [B, T, n, d]`` (FP32)."""
        n = self.n
        z = _rms(s.flatten(-2), self.eps) @ acc(self.phi.weight).t()
        a = acc(self.alpha)
        pre = torch.sigmoid(a[0] * z[..., :n] + acc(self.b_pre))
        post = 2.0 * torch.sigmoid(a[1] * z[..., n : 2 * n] + acc(self.b_post))
        res = sinkhorn(a[2] * z[..., 2 * n :].unflatten(-1, (n, n)) + acc(self.b_res), self.iters)
        return pre, post, res

    def read(self, s: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        pre, post, res = self.coefficients(s)
        return (pre.unsqueeze(-1) * acc(s)).sum(-2).to(s.dtype), (post, res)

    def write(self, s: torch.Tensor, y: torch.Tensor, aux: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        post, res = aux
        mixed = torch.einsum("btij,btjd->btid", res, acc(s))
        return (mixed + post.unsqueeze(-1) * acc(y).unsqueeze(-2)).to(s.dtype)


class GatedRMSNorm(nn.Module):
    """GatedNorm (Qwen; ``model.norm: rmsnorm_gated``): RMSNorm followed by an elementwise low-rank sigmoid gate,
    ``y * 2 sigmoid(up(down(y)))`` with ``y = RMSNorm(x)``. ``up`` starts at zero, so the gate starts at exactly 1
    (plain RMSNorm); ``d r + r d + d`` parameters on top of the norm weight."""

    def __init__(self, d: int, rank: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))
        self.down = nn.Linear(d, rank, bias=False)
        self.up = nn.Linear(rank, d, bias=True)

    def reset_parameters(self, std: float) -> None:
        nn.init.ones_(self.weight)
        nn.init.trunc_normal_(self.down.weight, std=std, a=-3 * std, b=3 * std)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = (_rms(x, self.eps) * acc(self.weight)).to(x.dtype)
        return (acc(y) * 2.0 * torch.sigmoid(acc(self.up(self.down(y))))).to(x.dtype)


def make_sublayer(cfg: M63Config) -> Optional[nn.Module]:
    """The read/write module for one sublayer (None for the pre-norm reference)."""
    m = cfg.model
    d, eps = m.hidden_size, m.norm_eps
    if m.residual == PRENORM:
        return None
    if m.residual == BLOCK_ATTNRES:
        return AttnResSublayer(d, eps)
    if m.residual == GATED_RESIDUAL:
        return GatedResidualSublayer(d, m.residual_branches, m.residual_rank, eps)
    if m.residual == MHC:
        return MHCSublayer(d, m.residual_branches, m.residual_sinkhorn_iters, eps)
    raise ValueError(f"unknown residual kind {m.residual!r}")


class ResidualStream(nn.Module):
    """Model-level residual state handling: start, block boundaries, the stream view and the output read."""

    def __init__(self, cfg: M63Config) -> None:
        super().__init__()
        m = cfg.model
        self.kind, self.eps = m.residual, m.norm_eps
        self.layers_per_block = m.layers // m.residual_blocks if m.residual == BLOCK_ATTNRES else 0
        if self.kind == BLOCK_ATTNRES:
            self.query = nn.Parameter(torch.zeros(m.hidden_size))  # output pseudo-query
        else:
            self.n = m.residual_branches
            self.weight = nn.Parameter(torch.full((self.n,), 1.0 / self.n))  # per-branch output weights

    def reset_parameters(self) -> None:
        with torch.no_grad():
            if self.kind == BLOCK_ATTNRES:
                self.query.zero_()
            else:
                self.weight.fill_(1.0 / self.n)

    def begin(self, x0: torch.Tensor):
        if self.kind == BLOCK_ATTNRES:
            return AttnResState([x0])
        return x0.unsqueeze(-2).expand(*x0.shape[:-1], self.n, x0.shape[-1])

    def before_layer(self, state, layer: int, prev: Optional[int]):
        """Close the current AttnRes block when ``layer`` starts a block or the schedule jumps (a loop restart)."""
        if self.kind != BLOCK_ATTNRES or prev is None or state.partial is None:
            return state
        if layer % self.layers_per_block == 0 or layer != prev + 1:
            return AttnResState(state.blocks + [state.partial])
        return state

    def view(self, state) -> torch.Tensor:
        """The pre-norm-equivalent hidden state (memory anchors, the n-gram gate)."""
        if self.kind == BLOCK_ATTNRES:
            src = state.sources()
            out = src[0]
            for v in src[1:]:
                out = out + v
            return out
        return state.mean(-2)

    def add(self, state, y: torch.Tensor):
        """Add ``y`` like a sublayer output with unit write gates (the n-gram embedding)."""
        if self.kind == BLOCK_ATTNRES:
            return AttnResState(state.blocks, y if state.partial is None else state.partial + y)
        return state + y.unsqueeze(-2)

    def output(self, state) -> torch.Tensor:
        if self.kind == BLOCK_ATTNRES:
            return attnres_read(state.sources(), self.query, self.eps)
        return (acc(self.weight).view(-1, 1) * acc(state)).sum(-2).to(state.dtype)
