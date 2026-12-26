"""QSA sparse attention for the global layers: indexer, dense -> sparse conversion, distillation helpers.

``docs/RESEARCH_2026-12.md`` §4.3 plans the 12 global attention layers (and the MTP layer, so the model stays
KDA + one sparse attention type) to become QSA-style sparse attention during Stage C/D continued pretraining:

1. **Convert** a dense checkpoint (:func:`convert_dense_to_sparse`): the new config differs only in
   ``attention.sparse``; every dense weight is kept and each indexer is initialised from its own layer
   (:func:`init_indexer_from_attention`): the indexer key is KV head 0's key, the indexer queries are the query
   heads that read KV head 0, with the same QK norms and RoPE. The block score is then exactly half the sum, over
   those heads, of the *mean dense attention logit* in the block, so the indexer starts by picking the blocks dense
   attention scores highest, and with a budget that covers the context the converted model is the dense model.
2. **Warm-up** (``attention.sparse.phase: warmup``, about 1-2B tokens at the start of the 128K phase): the layer
   output stays dense while the indexer is distilled towards the dense attention (KL on block-max-pooled
   probabilities); :func:`freeze_all_but_indexers` makes it indexer-only, as in Qwen's stage 1.
3. **Joint sparse training** (``phase: sparse``, about 100-150B tokens): attention runs over the selected tokens and
   the indexer keeps training on the KL restricted to the selected blocks. Indexer inputs are detached, so the KL
   trains only indexer parameters and the LM loss never reaches the (non-differentiable) selection.

The model collects the per-layer KL into ``ModelOutput.indexer_loss`` during training, and
``train.objectives.compute_loss`` adds ``attention.sparse.indexer_loss_weight`` times it. Not covered here: the
fused selection kernels (FlashMLA/DSA-style), MTP reuse of top-k indices across draft steps, and a serving cache
that stores pooled block keys instead of per-token indexer keys.
"""

from __future__ import annotations

from typing import Iterator, Optional

import torch
import torch.nn as nn

from ..config import AttentionConfig, M63Config
from .layers import PartialRotary, RMSNorm


class QSAIndexer(nn.Module):
    """MQA indexer: ``indexer_heads`` query heads and one shared key head of ``indexer_head_dim``, partial RoPE."""

    def __init__(self, d_model: int, cfg: AttentionConfig, eps: float = 1e-6) -> None:
        super().__init__()
        sp = cfg.sparse
        self.Hi, self.Di = sp.indexer_heads, sp.indexer_head_dim or cfg.head_dim
        self.q_proj = nn.Linear(d_model, self.Hi * self.Di, bias=False)
        self.k_proj = nn.Linear(d_model, self.Di, bias=False)
        self.w_proj = nn.Linear(d_model, self.Hi, bias=False)  # per-head weights: sigmoid(w_proj(x))
        self.q_norm = RMSNorm(self.Di, eps) if cfg.qk_norm else None
        self.k_norm = RMSNorm(self.Di, eps) if cfg.qk_norm else None
        rope = cfg.rotary_dims if sp.indexer_rope_dims == -1 else sp.indexer_rope_dims
        self.rope = PartialRotary(rope, cfg.rope_theta)

    def queries(self, x: torch.Tensor, rope_pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(iq [B, T, Hi, Di], iw [B, T, Hi])``."""
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.Hi, self.Di).transpose(1, 2)
        if self.q_norm is not None:
            q = self.q_norm(q)
        cos, sin = self.rope.cos_sin(rope_pos, q.dtype)
        q = self.rope.apply(q, cos, sin).transpose(1, 2)
        return q, torch.sigmoid(self.w_proj(x))

    def keys(self, x: torch.Tensor, rope_pos: torch.Tensor) -> torch.Tensor:
        """Per-token indexer keys ``[B, T, Di]``."""
        B, T, _ = x.shape
        k = self.k_proj(x).view(B, 1, T, self.Di)
        if self.k_norm is not None:
            k = self.k_norm(k)
        cos, sin = self.rope.cos_sin(rope_pos, k.dtype)
        return self.rope.apply(k, cos, sin)[:, 0]


def sparse_attention_layers(model: nn.Module) -> Iterator[nn.Module]:
    """Every attention layer (backbone and MTP) that carries a QSA indexer."""
    from .attention import GatedGQA

    for m in model.modules():
        if isinstance(m, GatedGQA) and m.indexer is not None:
            yield m


def clear_indexer_losses(model: nn.Module) -> None:
    for layer in sparse_attention_layers(model):
        layer.indexer_losses.clear()


def pop_indexer_loss(model: nn.Module) -> Optional[torch.Tensor]:
    """Mean of the indexer KL terms recorded since the last call (``None`` if none), clearing them."""
    losses = []
    for layer in sparse_attention_layers(model):
        losses += layer.indexer_losses
        layer.indexer_losses.clear()
    return torch.stack(losses).mean() if losses else None


def indexer_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [p for layer in sparse_attention_layers(model) for p in layer.indexer.parameters()]


def freeze_all_but_indexers(model: nn.Module) -> int:
    """Warm-up phase: train only the indexers (Qwen stage 1). Returns the number of trainable parameters.

    Frozen routers also stop their auxiliary-loss-free bias updates (``Router.update_bias``), so the whole
    non-indexer state, buffers included, stays the dense checkpoint's. Re-enabling ``requires_grad`` for the joint
    phase resumes both. The trainer clips indexer gradients under their own norm (``train.trainer``).
    """
    keep = {id(p) for p in indexer_parameters(model)}
    if not keep:
        raise ValueError("the model has no QSA indexers (attention.sparse.kind is not 'qsa')")
    for p in model.parameters():
        p.requires_grad_(id(p) in keep)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def init_indexer_from_attention(layer: nn.Module) -> None:
    """Initialise ``layer.indexer`` from the layer's own projections so its block scores track dense attention.

    Indexer key = KV head 0's key projection (and K norm); indexer query head ``j`` = query head ``j mod G`` (the
    ``G`` query heads that read KV head 0) with the Q norm; head weights ``w_proj = 0`` (so every head weighs 0.5).
    Then ``score(t, block) = 0.5 * sum_j mean_{s in block} logit_j(t, s)``, the dense attention logits of those
    heads. Requires ``indexer_head_dim == head_dim`` and the indexer's RoPE dims equal to the layer's.
    """
    idx = layer.indexer
    if idx is None:
        raise ValueError("layer has no indexer")
    D, Hkv, Hq = layer.D, layer.Hkv, layer.Hq
    if idx.Di != D or idx.rope.rotary_dims != layer.rope.rotary_dims or idx.rope.theta != layer.rope.theta:
        raise ValueError("dense -> sparse initialisation needs indexer_head_dim == head_dim and the layer's RoPE "
                         f"(indexer {idx.Di}d / {idx.rope.rotary_dims} rotary vs layer {D}d / {layer.rope.rotary_dims})")
    group = Hq // Hkv
    idx.k_proj.weight.copy_(layer.k_proj.weight[:D])
    heads = [j % group for j in range(idx.Hi)]
    idx.q_proj.weight.copy_(torch.cat([layer.q_proj.weight[h * D : (h + 1) * D] for h in heads], dim=0))
    idx.w_proj.weight.zero_()
    if idx.q_norm is not None and layer.q_norm is not None:
        idx.q_norm.weight.copy_(layer.q_norm.weight)
        idx.k_norm.weight.copy_(layer.k_norm.weight)


def convert_dense_to_sparse(dense: nn.Module, sparse_cfg: M63Config) -> nn.Module:
    """Stage C/D conversion: a QSA model carrying every weight of ``dense``, indexers initialised from attention.

    ``sparse_cfg`` must equal the dense model's config except for ``attention.sparse`` (``kind: qsa``).
    """
    from .m63 import M63Omni

    if sparse_cfg.attention.sparse.kind != "qsa":
        raise ValueError("sparse_cfg must set attention.sparse.kind: qsa")
    a, b = dense.cfg.to_dict(), sparse_cfg.to_dict()
    a["attention"].pop("sparse")
    b["attention"].pop("sparse")
    if a != b:
        diff = sorted(k for k in a if a[k] != b.get(k))
        raise ValueError(f"dense and sparse configs may differ only in attention.sparse (also differ: {diff})")
    ref = next(dense.parameters())
    with torch.device(ref.device):
        model = M63Omni(sparse_cfg)
    model.to(ref.dtype)
    missing, unexpected = model.load_state_dict(dense.state_dict(), strict=False)
    stray = [k for k in missing if ".indexer." not in k]
    if unexpected or stray:
        raise ValueError(f"unexpected state-dict mismatch: missing {stray}, unexpected {list(unexpected)}")
    for layer in sparse_attention_layers(model):
        init_indexer_from_attention(layer)
    model.train(dense.training)
    return model
