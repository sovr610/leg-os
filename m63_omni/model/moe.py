"""Sparse MoE FFN with shared expert and bias-balanced router (§4, §7; DeepSeek-V4.1-style, decision 24).

Router: ``s = sqrt(softplus(W h))`` (DeepSeek-V4 / V4.1; ``moe.router`` selects DeepSeek-V3's ``sigmoid``) in
FP32. Selection uses the top-k of ``s + b`` where ``b`` is a load-balancing bias (a buffer, not a gradient-trained
parameter, checkpointed with the model). With ``moe.modality_bias`` vision (image, video) and audio positions
select with their own bias vectors, each updated from its own modality's loads (DeepSeek-V4.1 gives image-span
tokens a separate bias); text, tool and memory positions use ``b``. Output weights use the *original*
affinities normalised over the selected experts, so no bias ever scales expert outputs, then multiplied by
``routed_scaling_factor`` (1.5 by default, DeepSeek-V4's value at top-6). The slight balancing loss is computed
per sequence (DeepSeek-V3/V4) or over the whole batch (``moe.balance_loss``).
Node-limited routing restricts each token to experts on at most
``max_nodes_per_token`` expert-parallel nodes. Computation is dropless.

With ``moe.latent_ratio > 0`` (LatentMoE) the routed experts run in a latent of width
``d_model / latent_ratio`` behind a shared
down-projection and up-projection (``kernels.moe.latent_moe``, optionally with Kimi K3's RMSNorm on the latent
aggregate); routing, gating and the shared experts stay at full width.

Selection breaks ties toward the lower expert index (:func:`stable_topk_indices`)
instead of relying on ``torch.topk``, whose tie order is unspecified and can
differ between devices and kernels: a rollout engine and the trainer must route
identical logits identically, or RL sees a train/inference mismatch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from ..common import Modality
from ..config import SQRT_SOFTPLUS_ROUTER, MoEConfig
from ..kernels.precision import acc
from ..kernels.moe import IMPLEMENTATIONS, TokenDropError, expert_counts, latent_moe
from .layers import SwiGLU

NUM_MODALITIES = len(Modality)
# modality -> balancing group with ``moe.modality_bias``: 0 text (text, tool, memory), 1 vision (image, video), 2 audio
BIAS_GROUPS = ("text", "vision", "audio")
_BIAS_GROUP = torch.tensor([{Modality.IMAGE: 1, Modality.VIDEO: 1, Modality.AUDIO: 2}.get(Modality(m), 0)
                            for m in range(NUM_MODALITIES)], dtype=torch.long)


def stable_topk_indices(x: torch.Tensor, k: int) -> torch.Tensor:
    """Indices of the ``k`` largest entries along the last dim, largest first, ties toward the lower index."""
    return torch.sort(x, dim=-1, descending=True, stable=True).indices[..., :k]


@dataclass
class RouterStats:
    counts: torch.Tensor  # [E] selected-slot counts over valid tokens
    modality_counts: torch.Tensor  # [M, E]
    tokens: int
    aux_loss: torch.Tensor  # global-batch balancing loss (scalar)
    z_loss: torch.Tensor
    entropy: torch.Tensor  # mean entropy of normalised affinities

    def detach(self) -> "RouterStats":
        return RouterStats(self.counts, self.modality_counts, self.tokens, self.aux_loss.detach(), self.z_loss.detach(), self.entropy.detach())


class Router(nn.Module):
    def __init__(self, d_model: int, cfg: MoEConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.weight = nn.Parameter(torch.empty(cfg.routed_experts, d_model))
        self.register_buffer("bias", torch.zeros(cfg.routed_experts, dtype=torch.float32))  # text (and tool, memory)
        if cfg.modality_bias:  # vision and audio selection biases (BIAS_GROUPS[1:])
            self.register_buffer("media_bias", torch.zeros(len(BIAS_GROUPS) - 1, cfg.routed_experts, dtype=torch.float32))

    def affinity(self, logits: torch.Tensor) -> torch.Tensor:
        """Expert affinities from FP32 router logits: Sqrt(Softplus(x)) (DeepSeek-V4) or Sigmoid(x) (DeepSeek-V3)."""
        return torch.nn.functional.softplus(logits).sqrt() if self.cfg.router == SQRT_SOFTPLUS_ROUTER else torch.sigmoid(logits)

    def forward(self, h: torch.Tensor, modality_ids: Optional[torch.Tensor] = None
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """h: [N, d] (``modality_ids`` [N] picks each position's selection bias) -> (idx [N,k], weights [N,k] fp32,
        affinity [N,E] fp32, logits [N,E] fp32)."""
        cfg = self.cfg
        logits = acc(h) @ acc(self.weight).t()
        s = self.affinity(logits)
        if cfg.modality_bias and modality_ids is not None:
            table = torch.cat([self.bias.unsqueeze(0), self.media_bias])  # [groups, E]
            sel = s + table[_BIAS_GROUP.to(modality_ids.device)[modality_ids.long().clamp(0, NUM_MODALITIES - 1)]]
        else:
            sel = s + self.bias
        n_nodes = cfg.routed_experts // cfg.experts_per_node
        if self.node_limited:
            per_node = sel.view(-1, n_nodes, cfg.experts_per_node)
            m = min(cfg.experts_per_node, max(1, math.ceil(cfg.top_k / cfg.max_nodes_per_token)))
            node_score = per_node.topk(m, dim=-1).values.sum(-1)  # [N, nodes]
            keep_nodes = stable_topk_indices(node_score, cfg.max_nodes_per_token)
            node_mask = torch.zeros_like(node_score, dtype=torch.bool).scatter_(1, keep_nodes, True)
            sel = sel.masked_fill(~node_mask.repeat_interleave(cfg.experts_per_node, dim=1), float("-inf"))
        idx = stable_topk_indices(sel, cfg.top_k)
        w = s.gather(-1, idx)
        w = w / w.sum(-1, keepdim=True).clamp(min=1e-9)
        if cfg.routed_scaling_factor != 1.0:
            w = w * cfg.routed_scaling_factor
        return idx, w, s, logits

    @property
    def node_limited(self) -> bool:
        """Whether node-limited routing can change any selection.

        With ``top_k <= max_nodes_per_token`` the top-k experts occupy at most
        ``top_k`` nodes, and each of those nodes scores at least as high as any
        node without a top-k expert, so the restriction never binds (the
        reference top-2 / 2-node setting). It is skipped then, which also
        avoids tie-breaking differences against the unrestricted top-k.
        """
        cfg = self.cfg
        return cfg.routed_experts // cfg.experts_per_node > cfg.max_nodes_per_token and cfg.top_k > cfg.max_nodes_per_token

    @torch.no_grad()
    def update_bias(self, counts: torch.Tensor, modality_counts: Optional[torch.Tensor] = None) -> None:
        """Auxiliary-loss-free balancing: raise the bias of under-loaded experts (DeepSeek-V3).

        With ``moe.modality_bias`` and ``modality_counts`` [M, E], each bias group (text, vision, audio) moves by its
        own modality loads, and a group with no tokens in the step keeps its bias. A frozen router
        (``weight.requires_grad`` False, e.g. the QSA indexer-only warm-up) keeps its routing.
        """
        if not self.weight.requires_grad:
            return
        rate = self.cfg.bias_update_rate

        def step(bias: torch.Tensor, c: torch.Tensor) -> None:
            c = c.to(device=bias.device, dtype=bias.dtype)
            if c.sum() > 0:
                bias.add_(rate * torch.sign(c.mean() - c))

        if not self.cfg.modality_bias or modality_counts is None:
            step(self.bias, counts)
            return
        by_group = torch.zeros(len(BIAS_GROUPS), counts.shape[-1], dtype=torch.float64)
        by_group.index_add_(0, _BIAS_GROUP, modality_counts.detach().cpu().to(torch.float64))
        step(self.bias, by_group[0])
        for g in range(1, len(BIAS_GROUPS)):
            step(self.media_bias[g - 1], by_group[g])


class MoELayer(nn.Module):
    def __init__(self, d_model: int, cfg: MoEConfig) -> None:
        super().__init__()
        self.cfg = cfg
        E, h = cfg.routed_experts, cfg.expert_hidden
        self.latent_dim = d_model // cfg.latent_ratio if cfg.latent_ratio else 0
        de = self.latent_dim or d_model  # width the routed experts read and write
        self.router = Router(d_model, cfg)
        self.w_gate = nn.Parameter(torch.empty(E, de, h))
        self.w_up = nn.Parameter(torch.empty(E, de, h))
        self.w_down = nn.Parameter(torch.empty(E, h, de))
        self.shared = nn.ModuleList([SwiGLU(d_model, h, clamp=cfg.ffn_clamp) for _ in range(cfg.shared_experts)])
        self.impl = "grouped"
        if self.latent_dim:
            self.latent_down = nn.Linear(d_model, self.latent_dim, bias=False)
            self.latent_up = nn.Linear(self.latent_dim, d_model, bias=False)
            self.latent_norm = nn.Parameter(torch.ones(self.latent_dim)) if cfg.latent_norm == "rmsnorm" else None
            self.latent_eps = 1e-6

    def reset_parameters(self, std: float, out_std: float) -> None:
        for p, s in ((self.w_gate, std), (self.w_up, std), (self.w_down, out_std), (self.router.weight, std)):
            nn.init.trunc_normal_(p, std=s, a=-3 * s, b=3 * s)
        if self.latent_dim:
            # the experts' own down-projections already carry the depth-scaled std
            for lin in (self.latent_down, self.latent_up):
                nn.init.trunc_normal_(lin.weight, std=std, a=-3 * std, b=3 * std)
            if self.latent_norm is not None:
                nn.init.ones_(self.latent_norm)

    def forward(
        self, x: torch.Tensor, modality_ids: Optional[torch.Tensor] = None, valid: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, RouterStats]:
        B, T, d = x.shape
        flat = x.reshape(-1, d)
        N = flat.shape[0]
        mod_flat = None if modality_ids is None else modality_ids.reshape(-1)
        idx, w, s, logits = self.router(flat, mod_flat)
        # ``clamp`` is passed only when on, so a registered kernel without clamp support keeps working
        # unclamped and fails loudly (TypeError) rather than silently ignoring a requested clamp.
        kw = {"clamp": self.cfg.ffn_clamp} if self.cfg.ffn_clamp > 0 else {}
        if self.latent_dim:
            out = latent_moe(IMPLEMENTATIONS[self.impl], flat, idx, w, self.w_gate, self.w_up, self.w_down,
                             latent_in=self.latent_down.weight, latent_out=self.latent_up.weight,
                             norm_weight=self.latent_norm, eps=self.latent_eps, **kw)
        else:
            out = IMPLEMENTATIONS[self.impl](flat, idx, w, self.w_gate, self.w_up, self.w_down, **kw)
        for sh in self.shared:
            out = out + sh(flat)
        # ---- statistics and balancing losses (valid tokens only)
        E = self.cfg.routed_experts
        vmask = torch.ones(N, dtype=torch.bool, device=x.device) if valid is None else valid.reshape(-1)
        idx_v = idx[vmask]
        counts = expert_counts(idx_v, E)
        if int(counts.sum()) != idx_v.numel():
            raise TokenDropError("router statistics disagree with dispatched slots")
        mod = torch.zeros(N, dtype=torch.long, device=x.device) if modality_ids is None else modality_ids.reshape(-1).long()
        mod_v = mod[vmask].unsqueeze(-1).expand_as(idx_v)
        modality_counts = torch.zeros(NUM_MODALITIES * E, dtype=torch.long, device=x.device)
        modality_counts.index_add_(0, (mod_v * E + idx_v).reshape(-1), torch.ones(idx_v.numel(), dtype=torch.long, device=x.device))
        n_valid = int(vmask.sum())
        if n_valid:
            s_v = s[vmask]
            p = s_v / s_v.sum(-1, keepdim=True).clamp(min=1e-9)
            if self.cfg.balance_loss == "sequence":
                aux = _sequence_balance_loss(s, idx, vmask.view(B, T), E, self.cfg.top_k)
            else:
                f = counts.float() * (E / (self.cfg.top_k * n_valid))
                aux = (f * p.mean(0)).sum()
            z = torch.logsumexp(logits[vmask], dim=-1).pow(2).mean()
            ent = -(p * p.clamp(min=1e-9).log()).sum(-1).mean()
        else:
            aux = z = ent = flat.new_zeros((), dtype=torch.float32)
        stats = RouterStats(counts, modality_counts.view(NUM_MODALITIES, E), n_valid, aux, z, ent)
        return out.view(B, T, d), stats


def _sequence_balance_loss(s: torch.Tensor, idx: torch.Tensor, valid: torch.Tensor, E: int, k: int) -> torch.Tensor:
    """DeepSeek-V3's sequence-wise balance loss, averaged over the rows that hold valid tokens.

    For row b with T_b valid tokens: ``f_i = E / (k T_b) * #{t : i in topk(t)}`` and ``P_i = mean_t s'_{i,t}`` with
    ``s'`` the affinities normalised over all experts; the row's loss is ``sum_i f_i P_i`` (1 when balanced).
    ``s`` [N, E], ``idx`` [N, k], ``valid`` [B, T].
    """
    B, T = valid.shape
    vm = valid.to(s.dtype)
    n = vm.sum(1)  # [B]
    hits = torch.zeros(B, E, dtype=s.dtype, device=s.device)
    hits.scatter_add_(1, idx.reshape(B, T * k), vm.repeat_interleave(k, dim=1))
    p = s / s.sum(-1, keepdim=True).clamp(min=1e-9)
    P = (p.view(B, T, E) * vm.unsqueeze(-1)).sum(1) / n.clamp(min=1).unsqueeze(-1)
    f = hits * (E / (k * n.clamp(min=1))).unsqueeze(-1)
    rows = n > 0
    return (f * P).sum(-1)[rows].mean() if rows.any() else s.new_zeros(())
