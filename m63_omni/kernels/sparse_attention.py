"""QSA-style block-sparse attention for the global layers (``docs/RESEARCH_2026-12.md`` §4.3).

Selection (Qwen Sparse Attention template; DeepSeek DSA and MiniMax MSA use the same 2048-token budget):

* keys are split into **blocks** of ``r`` consecutive stream positions (block ``b`` holds positions
  ``[b*r, (b+1)*r)``); an MQA indexer key per token is **average-pooled** per block;
* a query at stream position ``p`` in document ``s`` may *score* a block only if it is a **candidate**: complete
  (all ``r`` positions present, the last one ``<= p``), pure (every token in document ``s``) and not entirely
  inside the local window ``(p - W, p]``;
* the indexer score is ``sum_j w_j(x_p) * (q_j(x_p) . kbar_b) / sqrt(d_i)``; the ``budget / r`` best candidates
  are selected by a **stable** top-k (ties toward the lower block, so trainer and engine select identically);
* the query then attends **exactly** (plain softmax) to the visible tokens (causal, same document, plus any
  memory prefix) that are in the local window, in a selected block, or in a block it cannot score (the
  incomplete tail block, a document's leading partial block). If every candidate fits the budget, the attended
  set is every visible token, so the layer *is* dense attention.

Selection depends only on keys at positions ``<= p``, so prefill, chunked prefill and token-by-token decode select
the same tokens. :func:`qsa_attention` evaluates training/prefill as masked attention (the reference spends dense
FLOPs; the mask is the semantics) and decode (one query) by **gathering only the selected K/V**; the two paths
agree (tested). ``backend="flex"`` hands the selection to FlexAttention as a block-sparse mask.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from .attention import attention, attention_reference
from .precision import acc_dtype


@dataclass
class BlockLayout:
    """Block structure of the cached keys (identical across the batch: stream positions advance in lock-step)."""

    block_of_key: torch.Tensor  # [Tk] local block index of every key
    n_blocks: int
    counts: torch.Tensor  # [nb] keys present per block
    start: torch.Tensor  # [nb] first stream position of each block
    end: torch.Tensor  # [nb] last stream position of each block


def block_layout(k_pos: torch.Tensor, ratio: int) -> BlockLayout:
    pos = k_pos[0]
    if k_pos.shape[0] > 1 and not torch.equal(k_pos, pos.expand_as(k_pos)):
        raise ValueError("sparse attention expects lock-step stream positions across the batch")
    bid = torch.div(pos, ratio, rounding_mode="floor")
    b0 = int(bid.min()) if bid.numel() else 0
    lb = bid - b0
    nb = int(lb.max()) + 1 if lb.numel() else 0
    counts = torch.bincount(lb, minlength=nb)
    start = (b0 + torch.arange(nb, device=pos.device)) * ratio
    return BlockLayout(lb, nb, counts, start, start + ratio - 1)


def pool_keys(ik: torch.Tensor, layout: BlockLayout) -> torch.Tensor:
    """Average-pool per-token indexer keys ``[B, Tk, Di]`` into block keys ``[B, nb, Di]`` (>= FP32)."""
    B, _, Di = ik.shape
    cd = acc_dtype(ik)
    out = ik.new_zeros(B, layout.n_blocks, Di, dtype=cd).index_add_(1, layout.block_of_key, ik.to(cd))
    return out / layout.counts.clamp(min=1).to(cd).view(1, -1, 1)


def candidate_blocks(layout: BlockLayout, ratio: int, window: int, q_pos: torch.Tensor, q_seg: torch.Tensor,
                     k_seg: torch.Tensor) -> torch.Tensor:
    """``[B, Tq, nb]`` True where the query may score the block (complete, pure, same document, outside the window)."""
    B, Tk = k_seg.shape
    nb = layout.n_blocks
    idx = layout.block_of_key.view(1, Tk).expand(B, Tk)
    big = torch.iinfo(k_seg.dtype).max
    seg_min = torch.full((B, nb), big, dtype=k_seg.dtype, device=k_seg.device).scatter_reduce(1, idx, k_seg, "amin")
    seg_max = torch.full((B, nb), -big, dtype=k_seg.dtype, device=k_seg.device).scatter_reduce(1, idx, k_seg, "amax")
    whole = (layout.counts == ratio).view(1, nb) & (seg_min == seg_max)  # [B, nb]
    qp = q_pos.unsqueeze(-1)  # [B, Tq, 1]
    reachable = (layout.end.view(1, 1, nb) <= qp) & (layout.start.view(1, 1, nb) <= qp - window)
    return whole.unsqueeze(1) & reachable & (seg_min.unsqueeze(1) == q_seg.unsqueeze(-1))


def indexer_scores(iq: torch.Tensor, iw: torch.Tensor, kbar: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
    """``score[b, t, n] = sum_j iw[b,t,j] * iq[b,t,j] . kbar[b,n] / sqrt(Di)``, ``-inf`` off-candidate. iq ``[B,Tq,Hi,Di]``."""
    cd = acc_dtype(iq, kbar)
    s = torch.einsum("btjd,bnd->btjn", iq.to(cd), kbar.to(cd)) * iq.shape[-1] ** -0.5
    s = (s * iw.to(cd).unsqueeze(-1)).sum(2)
    return s.masked_fill(~cand, float("-inf"))


def select_blocks(scores: torch.Tensor, cand: torch.Tensor, k_blocks: int) -> torch.Tensor:
    """``[B, Tq, nb]`` mask of the ``k_blocks`` best candidates (stable: ties toward the lower block index)."""
    nb = scores.shape[-1]
    if nb <= k_blocks:
        return cand.clone()
    top = torch.sort(scores, dim=-1, descending=True, stable=True).indices[..., :k_blocks]
    chosen = torch.zeros_like(cand).scatter_(-1, top, True)
    return chosen & cand


@dataclass
class Selection:
    attended: torch.Tensor  # [B, Tq, n_mem + Tk] keys each query attends to (memory prefix included)
    layout: BlockLayout
    candidates: torch.Tensor  # [B, Tq, nb]
    selected: torch.Tensor  # [B, Tq, nb] selected candidate blocks
    scores: torch.Tensor  # [B, Tq, nb] indexer scores (-inf off-candidate)


def qsa_select(q_pos: torch.Tensor, q_seg: torch.Tensor, k_pos: torch.Tensor, k_seg: torch.Tensor,
               iq: torch.Tensor, iw: torch.Tensor, ik: torch.Tensor, n_mem: int, *, budget: int, ratio: int,
               window: int, dense: bool = False) -> Selection:
    """Choose each query's keys. ``dense=True`` scores the blocks but attends to every visible key (warm-up phase)."""
    layout = block_layout(k_pos, ratio)
    cand = candidate_blocks(layout, ratio, window, q_pos, q_seg, k_seg)
    scores = indexer_scores(iq, iw, pool_keys(ik, layout), cand)
    visible = (k_pos.unsqueeze(1) <= q_pos.unsqueeze(2)) & (k_seg.unsqueeze(1) == q_seg.unsqueeze(2))
    if dense:
        chosen, attended = cand, visible
    else:
        chosen = select_blocks(scores, cand, budget // ratio)
        B, Tq, nb = cand.shape
        tok = layout.block_of_key.view(1, 1, -1).expand(B, Tq, -1)
        in_window = k_pos.unsqueeze(1) > q_pos.unsqueeze(2) - window
        attended = visible & (in_window | ~cand.gather(-1, tok) | chosen.gather(-1, tok))
    if n_mem:
        attended = torch.cat([attended.new_ones(*attended.shape[:2], n_mem), attended], dim=-1)
    return Selection(attended, layout, cand, chosen, scores)


def _flex_masked(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    B, _, Tq, _ = q.shape
    Tk = k.shape[2]

    def mask_mod(b, h, qi, ki):
        return mask[b, qi, ki]

    block_mask = create_block_mask(mask_mod, B, None, Tq, Tk, device=q.device)
    return flex_attention(q, k, v, block_mask=block_mask, enable_gqa=q.shape[1] != k.shape[1])


def masked_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attended: torch.Tensor,
                     backend: str = "sdpa") -> torch.Tensor:
    """Exact attention restricted to ``attended [B, Tq, Tk]`` (shared by every head)."""
    if backend == "flex":
        return _flex_masked(q, k, v, attended)
    fn = attention_reference if backend == "reference" else attention
    return fn(q, k, v, attended.unsqueeze(1))


def attention_probs(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attended: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Explicit-softmax masked attention returning ``(out, probs [B, Hq, Tq, Tk])`` (for indexer distillation)."""
    groups = q.shape[1] // k.shape[1]
    kk = k.repeat_interleave(groups, dim=1) if groups > 1 else k
    vv = v.repeat_interleave(groups, dim=1) if groups > 1 else v
    cd = acc_dtype(q, k, v)
    scores = (q.to(cd) @ kk.to(cd).transpose(-1, -2)) * q.shape[-1] ** -0.5
    probs = torch.softmax(scores.masked_fill(~attended.unsqueeze(1), float("-inf")), dim=-1)
    probs = torch.nan_to_num(probs, nan=0.0)
    return (probs @ vv.to(cd)).to(q.dtype), probs


def gather_decode_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attended: torch.Tensor,
                            backend: str = "sdpa") -> tuple[torch.Tensor, int]:
    """Decode path: read only the attended K/V (``attended [B, 1, Tk]``). Returns ``(out, keys read per row)``.

    The attended keys of each row are gathered to the front (stable order), padded to the row maximum, and
    attended with a validity mask, so only ``max_b |attended_b|`` K/V entries per KV head are touched.
    """
    if q.shape[2] != 1:
        raise ValueError("the gather path serves one query position (decode)")
    sel = attended[:, 0]  # [B, Tk]
    n = int(sel.sum(-1).max()) if sel.numel() else 0
    order = torch.sort((~sel).to(torch.int8), dim=-1, stable=True).indices[:, :n]  # selected keys first
    valid = sel.gather(-1, order)
    idx = order.view(order.shape[0], 1, n, 1)
    kg = k.gather(2, idx.expand(-1, k.shape[1], -1, k.shape[-1]))
    vg = v.gather(2, idx.expand(-1, v.shape[1], -1, v.shape[-1]))
    fn = attention_reference if backend == "reference" else attention
    return fn(q, kg, vg, valid.view(valid.shape[0], 1, 1, n)), n


def qsa_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sel: Selection, *, backend: str = "sdpa",
                  return_probs: bool = False, gather_decode: bool = True) -> tuple[torch.Tensor, Optional[torch.Tensor], int]:
    """Attention over ``sel.attended``. Returns ``(out [B,Hq,Tq,D], probs or None, K/V entries read per query row)``.

    ``k``/``v`` include any memory prefix (matching ``sel.attended``). One query position with
    ``gather_decode`` reads only the selected K/V; otherwise the selection is applied as a mask, which touches
    every key (the count says so: ``k.shape[2]``). The attended count is ``sel.attended.sum(-1)``.
    """
    if return_probs:
        out, probs = attention_probs(q, k, v, sel.attended)
        return out, probs, k.shape[2]
    if gather_decode and q.shape[2] == 1:
        out, n = gather_decode_attention(q, k, v, sel.attended, "reference" if backend == "reference" else "sdpa")
        return out, None, n
    return masked_attention(q, k, v, sel.attended, backend), None, k.shape[2]


def indexer_kl(probs: torch.Tensor, sel: Selection, n_mem: int, restrict_to_selected: bool) -> Optional[torch.Tensor]:
    """KL(attention target || softmax(indexer scores)) over each query's candidate blocks.

    The target is the head-averaged attention probability **max-pooled** to blocks (Qwen's QSA distillation),
    renormalised over the scored set: every candidate in the warm-up phase, the selected candidates in the
    sparse phase (DSA's stage-2 form, so no extra dense pass is needed). Queries with fewer than two blocks in
    the set carry no ranking signal and are skipped. Returns ``None`` when no query qualifies.
    """
    p = probs[..., n_mem:].mean(1)  # [B, Tq, Tk]
    B, Tq, Tk = p.shape
    nb = sel.layout.n_blocks
    if nb == 0:
        return None
    idx = sel.layout.block_of_key.view(1, 1, Tk).expand(B, Tq, Tk)
    pooled = p.new_zeros(B, Tq, nb).scatter_reduce(-1, idx, p, "amax", include_self=True)
    scored = sel.selected if restrict_to_selected else sel.candidates
    rows = scored.sum(-1) >= 2
    if not bool(rows.any()):
        return None
    target = pooled.masked_fill(~scored, 0.0).detach()
    target = target / target.sum(-1, keepdim=True).clamp(min=1e-12)
    # A large finite fill (not -inf) keeps rows without scored blocks finite in the forward and the backward.
    logits = sel.scores.masked_fill(~scored, torch.finfo(sel.scores.dtype).min / 4)
    logq = torch.log_softmax(logits, dim=-1)
    keep = scored & (target > 0)
    kl = (target * (torch.log(target.clamp(min=1e-12)) - logq)).masked_fill(~keep, 0.0)
    return kl.sum(-1)[rows].mean()
