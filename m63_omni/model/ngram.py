"""Hashed n-gram embedding (Engram, DeepSeek/PKU 2026; Qwen4 "n-gram embedding"), docs/RESEARCH_2026-12.md §4.4.

For every position ``t`` and order ``n`` the suffix n-gram ``(x_{t-n+1}, ..., x_t)`` of token IDs is hashed by
``heads_per_order`` heads into prime-sized tables (one prime per head, so heads collide independently)::

    row_{n,k}(t) = (XOR_j  x_{t-j} * m_{n,k,j})  mod  M_{n,k}            (multiplicative-XOR hash)

and the rows of all heads are concatenated into ``e_t`` (``len(orders) * heads_per_order * head_dim`` wide).
A context-aware gate uses the hidden state ``h_t`` at the injection layer as the query::

    k_t = W_K e_t,  v_t = W_V e_t,  alpha_t = sigmoid(RMSNorm(h_t) . RMSNorm(k_t) / sqrt(d)),  v~_t = alpha_t v_t

then a short depthwise causal convolution (dilation = the largest order, zero-initialised so it starts as the
identity) and a residual: ``y_t = SiLU(Conv(RMSNorm(v~)))_t + v~_t``, which is added to the residual stream at the
input of ``ngram.layer``.

Document boundaries: tokens of an earlier document are replaced by a sentinel ID (``vocab_size``), so an n-gram
never spans two documents; the convolution never mixes documents either. Media positions hash their
``<|media|>`` placeholder IDs, as Qwen4 does. The decode cache keeps the last ``max_order - 1`` token IDs and the
convolution history (:class:`NgramState`), so prefill + decode equals the full forward.

Extra-parameter mode (Track A): the tables are resident parameters but a lookup is not compute, so only
``W_K``, ``W_V``, the norms and the convolution count as active. Row indices are known before the forward pass,
so a serving engine can prefetch rows from host DRAM (``ngram.offload: host``).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import M63Config, NgramConfig
from ..kernels.gdn import causal_depthwise_conv
from ..kernels.precision import acc
from .layers import RMSNorm

_HASH_SEED = 0x6E6772616D  # fixed: the hash functions are part of the architecture, like the vocabulary
_MAX_MULT = 1 << 40  # multipliers < 2^40 and IDs < 2^22 keep every product inside int64


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    r = int(math.isqrt(n))
    return all(n % f for f in range(3, r + 1, 2))


def next_prime(n: int) -> int:
    n = max(int(n), 2)
    while not _is_prime(n):
        n += 1
    return n


def table_rows(cfg: NgramConfig, vocab_size: int) -> list[int]:
    """Rows of each hash head's table: consecutive primes from the configured base size up."""
    base = cfg.rows_per_head or max(2, int(round(cfg.vocab_multiple * vocab_size)))
    rows, p = [], base
    for _ in range(len(cfg.orders) * cfg.heads_per_order):
        p = next_prime(p)
        rows.append(p)
        p += 1
    return rows


def table_parameters(cfg: M63Config) -> int:
    """Embedding-table parameters (resident, not active)."""
    return sum(table_rows(cfg.ngram, cfg.model.vocab_size)) * cfg.ngram.head_dim


def ngram_parameters(cfg: M63Config) -> int:
    """All parameters of the n-gram module (closed form, cross-checked against the module in tests)."""
    ng, d = cfg.ngram, cfg.model.hidden_size
    mem = len(ng.orders) * ng.heads_per_order * ng.head_dim
    conv = (d + d * ng.conv_kernel) if ng.conv_kernel else 0  # conv norm + taps
    return table_parameters(cfg) + 2 * mem * d + 2 * d + conv


@dataclass
class NgramState:
    ids: torch.Tensor  # [B, max_order - 1] previous token IDs, oldest first; -1 = none in this document
    conv: Optional[torch.Tensor]  # [B, d, (K - 1) * dilation] convolution history

    def clone(self) -> "NgramState":
        return NgramState(self.ids.clone(), None if self.conv is None else self.conv.clone())

    def detach(self) -> "NgramState":
        return NgramState(self.ids, None if self.conv is None else self.conv.detach())

    def nbytes(self) -> int:
        n = self.ids.numel() * self.ids.element_size()
        return n + (0 if self.conv is None else self.conv.numel() * self.conv.element_size())


class NgramEmbedding(nn.Module):
    def __init__(self, cfg: M63Config) -> None:
        super().__init__()
        ng, m = cfg.ngram, cfg.model
        d = m.hidden_size
        self.cfg, self.d, self.eps = ng, d, m.norm_eps
        self.sentinel = m.vocab_size  # stands for "no token of this document" (outside the vocabulary)
        self.max_order = max(ng.orders)
        rows = table_rows(ng, m.vocab_size)
        self.rows = rows
        self.offsets = [sum(rows[:i]) for i in range(len(rows))]
        rng = random.Random(_HASH_SEED)
        # one odd multiplier per (head, lag); head h serves order ng.orders[h // heads_per_order]
        self.multipliers = [[rng.randrange(1, _MAX_MULT) | 1 for _ in range(self.max_order)] for _ in rows]
        self.head_orders = [n for n in ng.orders for _ in range(ng.heads_per_order)]
        mem = len(rows) * ng.head_dim
        self.table = nn.Embedding(sum(rows), ng.head_dim)
        self.w_k = nn.Linear(mem, d, bias=False)
        self.w_v = nn.Linear(mem, d, bias=False)
        self.q_norm = RMSNorm(d, self.eps)
        self.k_norm = RMSNorm(d, self.eps)
        self.dilation = self.max_order
        if ng.conv_kernel:
            self.conv_norm = RMSNorm(d, self.eps)
            self.conv_weight = nn.Parameter(torch.zeros(d, ng.conv_kernel))  # zero: the conv branch starts off
        else:
            self.conv_norm = None
            self.conv_weight = None
        self._consts: dict = {}

    def reset_parameters(self, std: float) -> None:
        nn.init.normal_(self.table.weight, std=std)
        for lin in (self.w_k, self.w_v):
            nn.init.trunc_normal_(lin.weight, std=std, a=-3 * std, b=3 * std)
        if self.conv_weight is not None:
            nn.init.zeros_(self.conv_weight)

    # ----------------------------------------------------------------- hashing
    def _constants(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if device not in self._consts:
            H = len(self.rows)
            mult = torch.tensor(self.multipliers, dtype=torch.long, device=device)  # [H, max_order]
            lag_used = torch.tensor([[j < n for j in range(self.max_order)] for n in self.head_orders], device=device)
            size = torch.tensor(self.rows, dtype=torch.long, device=device).view(1, 1, H)
            off = torch.tensor(self.offsets, dtype=torch.long, device=device).view(1, 1, H)
            self._consts[device] = (mult * lag_used, lag_used, size, off)
        return self._consts[device]

    def row_indices(self, ids: torch.Tensor, reset: torch.Tensor, prev: Optional[torch.Tensor] = None
                    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Table rows ``[B, T, heads]`` for token IDs ``[B, T]`` and the new token history ``[B, max_order - 1]``.

        ``reset[b, t]`` marks a document start; ``prev`` holds the previous call's last tokens (-1 = none).
        """
        B, T = ids.shape
        P = self.max_order - 1
        ids = ids.long()
        if prev is None:
            prev = ids.new_full((B, P), -1)
        hist = torch.cat([prev, ids], dim=1)  # [B, P + T]
        doc = torch.cumsum(reset.long(), dim=1)  # the chunk's tokens before its first reset share doc 0 with prev
        doc_hist = torch.cat([doc.new_zeros(B, P), doc], dim=1)
        mult, lag_used, size, off = self._constants(ids.device)
        h = torch.zeros(B, T, len(self.rows), dtype=torch.long, device=ids.device)
        for j in range(self.max_order):  # lag j: token x_{t-j}
            tok = hist[:, P - j : P - j + T]
            same = (doc_hist[:, P - j : P - j + T] == doc) & (tok >= 0)
            tok = torch.where(same, tok, torch.full_like(tok, self.sentinel))
            h = h ^ (tok.unsqueeze(-1) * mult[:, j])  # heads whose order is <= j contribute 0 (mult zeroed)
        rows = h % size + off
        new_prev = hist[:, -P:] if P else ids.new_zeros(B, 0)
        if P:
            new_prev = torch.where(doc_hist[:, -P:] == doc[:, -1:], new_prev, torch.full_like(new_prev, -1))
        return rows, new_prev

    # ----------------------------------------------------------------- forward
    def _dilated_weight(self) -> torch.Tensor:
        K, dil = self.conv_weight.shape[1], self.dilation
        w = self.conv_weight.new_zeros(self.d, (K - 1) * dil + 1)
        w[:, ::dil] = self.conv_weight  # tap K-1 (the current token) stays last
        return w

    def forward(self, hidden: torch.Tensor, ids: torch.Tensor, reset: torch.Tensor,
                state: Optional[NgramState] = None) -> tuple[torch.Tensor, NgramState]:
        """``hidden [B, T, d]`` (the residual stream at the layer input), ``ids [B, T]`` -> ``(y [B, T, d], state)``."""
        if ids.shape != hidden.shape[:2]:
            raise ValueError(f"n-gram token IDs {tuple(ids.shape)} must match the positions {tuple(hidden.shape[:2])}")
        rows, new_prev = self.row_indices(ids, reset, None if state is None else state.ids)
        e = self.table(rows).flatten(-2).to(hidden.dtype)  # [B, T, heads * head_dim]
        k, v = self.w_k(e), self.w_v(e)
        score = (acc(self.q_norm(hidden)) * acc(self.k_norm(k))).sum(-1, keepdim=True) / math.sqrt(self.d)
        v = (torch.sigmoid(score) * acc(v)).to(hidden.dtype)
        new_conv = None
        if self.conv_weight is not None:
            conv_in = self.conv_norm(v)
            y, new_conv = causal_depthwise_conv(conv_in, self._dilated_weight(),
                                                conv_state=None if state is None else state.conv, reset=reset)
            v = F.silu(y) + v
        return v, NgramState(new_prev, new_conv)
