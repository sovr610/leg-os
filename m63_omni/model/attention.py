"""Gated grouped-query attention (blueprint §3).

Reference shape: 32 query heads, 8 KV heads, 128-dim heads, QK RMSNorm, partial
RoPE on 32 of 128 dims, and an input-dependent sigmoid output gate applied
before the output projection. Neural-memory read tokens (``extra_kv``) are
projected with this layer's own K/V weights, carry no RoPE, and are visible to
every query. The MTP module reuses this class with ``output_gate=False``
("standard GQA").

``attention.sparse.kind: qsa`` turns the layer into QSA-style sparse attention
(``model/sparse_attention.py``, ``kernels/sparse_attention.py``): an MQA indexer
scores average-pooled key blocks, and each query attends exactly to its local
window, its best ``budget_tokens`` worth of blocks, and the blocks it cannot
score yet; memory read tokens stay visible to every query. Decoding gathers only
the selected K/V. ``attention.rotary_dims: 0`` gives NoPE global layers.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ..config import AttentionConfig
from ..kernels.attention import attention, attention_flex, attention_reference, build_attention_mask
from ..kernels.sparse_attention import indexer_kl, qsa_attention, qsa_select
from .cache import KVLayerState, StreamIndex
from .layers import PartialRotary, RMSNorm

ATTENTION_BACKENDS = ("sdpa", "reference", "flex")


class GatedGQA(nn.Module):
    def __init__(self, d_model: int, cfg: AttentionConfig, eps: float = 1e-6, output_gate: Optional[bool] = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.Hq, self.Hkv, self.D = cfg.query_heads, cfg.kv_heads, cfg.head_dim
        self.q_proj = nn.Linear(d_model, self.Hq * self.D, bias=False)
        self.k_proj = nn.Linear(d_model, self.Hkv * self.D, bias=False)
        self.v_proj = nn.Linear(d_model, self.Hkv * self.D, bias=False)
        self.o_proj = nn.Linear(self.Hq * self.D, d_model, bias=False)
        use_gate = cfg.output_gate if output_gate is None else output_gate
        self.gate_proj = nn.Linear(d_model, self.Hq * self.D, bias=False) if use_gate else None
        self.q_norm = RMSNorm(self.D, eps) if cfg.qk_norm else None
        self.k_norm = RMSNorm(self.D, eps) if cfg.qk_norm else None
        self.rope = PartialRotary(cfg.rotary_dims, cfg.rope_theta)
        self.backend = "sdpa"  # "sdpa" | "reference" | "flex" (kernel choice only; numerics must match)
        self.indexer = None
        if cfg.sparse.kind == "qsa":
            from .sparse_attention import QSAIndexer

            self.indexer = QSAIndexer(d_model, cfg, eps)
        self.indexer_losses: list[torch.Tensor] = []  # indexer KL per training forward (collected by the model)
        self.last_kv_tokens_read = 0  # K/V entries (incl. memory) the last call read per query row, at most
        self.last_kv_tokens_attended = 0  # keys the last call attended per query row, at most (QSA: <= read)

    @property
    def use_reference_kernel(self) -> bool:  # backwards-compatible alias
        return self.backend == "reference"

    @use_reference_kernel.setter
    def use_reference_kernel(self, value: bool) -> None:
        self.backend = "reference" if value else "sdpa"

    def _kv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        k = self.k_proj(x).view(B, T, self.Hkv, self.D).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.Hkv, self.D).transpose(1, 2)
        if self.k_norm is not None:
            k = self.k_norm(k)
        return k, v

    def forward(
        self,
        x: torch.Tensor,
        idx: StreamIndex,
        state: Optional[KVLayerState] = None,
        extra_kv: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, KVLayerState]:
        """x: [B, T, d] (already normalised); extra_kv: [B, M, d] memory read tokens."""
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.Hq, self.D).transpose(1, 2)
        if self.q_norm is not None:
            q = self.q_norm(q)
        k, v = self._kv(x)
        cos, sin = self.rope.cos_sin(idx.rope_pos, q.dtype)
        q, k = self.rope.apply(q, cos, sin), self.rope.apply(k, cos, sin)
        ik = None
        if self.indexer is not None:
            x_idx = x.detach() if self.training else x  # the KL trains the indexer only (DSA detaches its input)
            ik = self.indexer.keys(x_idx, idx.rope_pos)
        if state is None:
            new_state = KVLayerState(k, v, idx.stream_pos, idx.seg, ik)
        else:
            new_state = state.append(k, v, idx.stream_pos, idx.seg, ik)
        keys, values = new_state.k, new_state.v
        n_mem = 0
        if extra_kv is not None:
            mk, mv = self._kv(extra_kv)  # memory tokens: no RoPE
            keys, values = torch.cat([mk, keys], dim=2), torch.cat([mv, values], dim=2)
            n_mem = extra_kv.shape[1]
        if self.indexer is not None:
            o = self._sparse(x, q, keys, values, idx, new_state, n_mem)
        elif self.backend == "flex":
            o = attention_flex(q, keys, values, idx.stream_pos, idx.seg, new_state.pos, new_state.seg, n_mem)
            self.last_kv_tokens_read = self.last_kv_tokens_attended = keys.shape[2]
        else:
            mask = build_attention_mask(idx.stream_pos, idx.seg, new_state.pos, new_state.seg, n_mem)
            attn_fn = attention_reference if self.backend == "reference" else attention
            o = attn_fn(q, keys, values, mask)  # [B, Hq, T, D]
            self.last_kv_tokens_read = self.last_kv_tokens_attended = keys.shape[2]
        o = o.transpose(1, 2).reshape(B, T, self.Hq * self.D)
        if self.gate_proj is not None:
            o = o * torch.sigmoid(self.gate_proj(x))
        return self.o_proj(o), new_state

    def _sparse(self, x: torch.Tensor, q: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, idx: StreamIndex,
                state: KVLayerState, n_mem: int) -> torch.Tensor:
        """QSA attention over the selected keys; records the indexer KL when training with a positive weight."""
        sp = self.cfg.sparse
        iq, iw = self.indexer.queries(x.detach() if self.training else x, idx.rope_pos)
        warmup = sp.phase == "warmup"
        sel = qsa_select(idx.stream_pos, idx.seg, state.pos, state.seg, iq, iw, state.ik, n_mem,
                         budget=sp.budget_tokens, ratio=sp.compress_ratio, window=sp.local_window, dense=warmup)
        want_loss = self.training and torch.is_grad_enabled() and sp.indexer_loss_weight > 0
        o, probs, n = qsa_attention(q, keys, values, sel, backend=self.backend, return_probs=want_loss)
        self.last_kv_tokens_read = n  # only the decode gather path reads fewer than all keys
        self.last_kv_tokens_attended = int(sel.attended.sum(-1).max())
        if want_loss:
            kl = indexer_kl(probs, sel, n_mem, restrict_to_selected=not warmup)
            if kl is not None:
                self.indexer_losses.append(kl)
        return o
