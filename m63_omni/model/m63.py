"""M63-Omni backbone (blueprint §3, §4, §6, Appendix A).

48 pre-RMSNorm residual blocks arranged as 12 x ``[GDN, GDN, GDN, Gated GQA]``
(``kda`` may replace ``gdn`` in the pattern for the proxy tournament);
every block's mixer is followed by a sparse MoE FFN (64 routed + 1 shared,
top-2). Embeddings are tied with the LM head. With ``loop.enabled`` a middle
block of layers can run a second time with the same weights; each execution
keeps its own cache slot (see :meth:`M63Config.loop_schedule`). Neural-memory anchors sit at
attention layers 16/32/48 (1-indexed) and append their read tokens to that
layer's attention context. Per block::

    h_l     = x_l + Mixer_l(RMSNorm(x_l))
    x_{l+1} = h_l + MoE_l(RMSNorm(h_l))

This module is the *naive reference implementation*: optimised kernels may
replace pieces only after matching it (§11).

December 2026 research options (docs/RESEARCH_2026-12.md §4-§5, §9; all off by default):
``model.residual`` replaces the pre-norm residual with Block AttnRes, Gated Residual or mHC
(``model/residual.py``); ``moe.first_dense_layers`` gives the first layers a dense FFN; ``moe.latent_ratio``
runs the routed experts in a latent (LatentMoE); ``ngram`` adds a hashed n-gram embedding at one layer
(``model/ngram.py``); ``loop.mode: always`` makes the loop an always-on SMELT-style loop with scaled looped
residuals; ``model.trust_conditioning`` applies a per-token trust signal (``trust_ids``) to the input vectors
(``model/trust.py``).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import GATED_GQA, GDN, KDA, RECURRENT_KINDS, M63Config
from .attention import GatedGQA
from .cache import HybridCache, StreamIndex, resolve_stream
from .encoders import MultimodalFrontEnd
from .gdn import GatedDeltaNet
from .kda import KimiDeltaAttention
from .layers import RMSNorm, SwiGLU
from .memory import MemoryState, NeuralMemoryAnchor
from .moe import MoELayer, RouterStats
from .mtp import MTPStack
from .sparse_attention import clear_indexer_losses, pop_indexer_loss
from .ngram import NgramEmbedding
from .residual import GatedRMSNorm, ResidualStream, make_sublayer
from .trust import NUM_TRUST_LEVELS, USER_ID, rotate_untrusted

IGNORE_INDEX = -100


class ContextLengthError(ValueError):
    """The stream would exceed the largest configured context target (never truncated silently, §5)."""


class HybridBlock(nn.Module):
    def __init__(self, cfg: M63Config, layer_idx: int, kind: str) -> None:
        super().__init__()
        d, eps = cfg.model.hidden_size, cfg.model.norm_eps
        self.layer_idx, self.kind = layer_idx, kind
        gated_norm = cfg.model.norm == "rmsnorm_gated"  # GatedNorm on the sublayer pre-norms (model/residual.py)
        self.mixer_norm = GatedRMSNorm(d, cfg.model.gated_norm_rank, eps) if gated_norm else RMSNorm(d, eps)
        if kind == GDN:
            self.mixer = GatedDeltaNet(d, cfg.gdn, eps)
        elif kind == KDA:
            self.mixer = KimiDeltaAttention(d, cfg.gdn, eps)
        else:
            self.mixer = GatedGQA(d, cfg.attention, eps)
        self.moe_norm = GatedRMSNorm(d, cfg.model.gated_norm_rank, eps) if gated_norm else RMSNorm(d, eps)
        if layer_idx < cfg.moe.first_dense_layers:  # dense first layer(s): matched active parameters by default
            self.moe = None
            self.ffn = SwiGLU(d, cfg.dense_ffn_hidden(), clamp=cfg.moe.ffn_clamp)
        else:
            self.moe = MoELayer(d, cfg.moe)
        # Residual read/write modules per sublayer (None: the pre-norm reference, see model/residual.py).
        self.res_mixer = make_sublayer(cfg)
        self.res_moe = make_sublayer(cfg)

    def _mix(self, u, idx, state, extra_kv, gdn_mode):
        if self.kind in RECURRENT_KINDS:
            return self.mixer(self.mixer_norm(u), state, idx.reset, gdn_mode)
        return self.mixer(self.mixer_norm(u), idx, state, extra_kv)

    def _ffn(self, u, modality_ids, valid):
        if self.moe is None:
            return self.ffn(self.moe_norm(u)), None
        return self.moe(self.moe_norm(u), modality_ids, valid)

    def forward(
        self,
        x,
        idx: StreamIndex,
        state,
        extra_kv: Optional[torch.Tensor],
        modality_ids: Optional[torch.Tensor],
        valid: Optional[torch.Tensor],
        gdn_mode: str,
        scale: float = 1.0,
    ):
        """``x`` is the residual state (a tensor for pre-norm); ``scale`` multiplies both sublayer updates
        (the always-on loop's looped residual scale). Returns ``(state, layer cache state, router stats or None)``."""
        if self.res_mixer is None:
            m, new_state = self._mix(x, idx, state, extra_kv, gdn_mode)
            h = x + m if scale == 1.0 else x + scale * m
            moe_out, stats = self._ffn(h, modality_ids, valid)
            return (h + moe_out if scale == 1.0 else h + scale * moe_out), new_state, stats
        u, aux = self.res_mixer.read(x)
        m, new_state = self._mix(u, idx, state, extra_kv, gdn_mode)
        x = self.res_mixer.write(x, m if scale == 1.0 else scale * m, aux)
        u, aux = self.res_moe.read(x)
        f, stats = self._ffn(u, modality_ids, valid)
        x = self.res_moe.write(x, f if scale == 1.0 else scale * f, aux)
        return x, new_state, stats


@dataclass
class ModelOutput:
    logits: Optional[torch.Tensor]
    hidden: torch.Tensor  # after final norm
    hidden_raw: torch.Tensor  # before final norm (MTP input)
    router_stats: list[RouterStats]
    anchor_hidden: dict[int, torch.Tensor] = field(default_factory=dict)
    cache: Optional[HybridCache] = None
    stream: Optional[StreamIndex] = None
    lm_loss: Optional[torch.Tensor] = None
    lm_tokens: int = 0
    mtp_logits: Optional[torch.Tensor] = None
    mtp_loss: Optional[torch.Tensor] = None
    mtp_tokens: int = 0
    memory_loss: Optional[torch.Tensor] = None
    memory_states: Optional[dict[int, MemoryState]] = None
    memory_info: list = field(default_factory=list)
    loop_passes: int = 1
    indexer_loss: Optional[torch.Tensor] = None  # QSA indexer KL (training with attention.sparse.kind: qsa)

    def router_aux_loss(self) -> torch.Tensor:
        return torch.stack([s.aux_loss for s in self.router_stats]).sum()

    def router_z_loss(self) -> torch.Tensor:
        return torch.stack([s.z_loss for s in self.router_stats]).sum()


class M63Omni(nn.Module):
    def __init__(self, cfg: M63Config) -> None:
        super().__init__()
        self.cfg = cfg
        m = cfg.model
        d = m.hidden_size
        self.embed = nn.Embedding(m.vocab_size, d)
        self.blocks = nn.ModuleList([HybridBlock(cfg, i, k) for i, k in enumerate(cfg.layer_kinds())])
        self.final_norm = RMSNorm(d, m.norm_eps)
        self.lm_head = None if m.tie_embeddings else nn.Linear(d, m.vocab_size, bias=False)
        self.memory = nn.ModuleDict({str(i): NeuralMemoryAnchor(d, cfg.memory, m.norm_eps) for i in cfg.memory_anchor_indices()})
        self.mtp = MTPStack(cfg) if cfg.mtp.enabled else None
        self.multimodal = MultimodalFrontEnd(cfg.multimodal, d) if cfg.multimodal.enabled else None
        self.residual_out = None if m.residual == "prenorm" else ResidualStream(cfg)
        self.ngram = NgramEmbedding(cfg) if cfg.ngram.enabled else None
        self.trust_embed = nn.Embedding(NUM_TRUST_LEVELS, d) if m.trust_conditioning == "additive" else None
        self.reset_parameters()

    # ------------------------------------------------------------------ init
    def reset_parameters(self) -> None:
        std = self.cfg.model.init_std
        out_std = std / math.sqrt(2 * self.cfg.model.layers)
        nn.init.normal_(self.embed.weight, std=std)
        if self.lm_head is not None:
            nn.init.normal_(self.lm_head.weight, std=std)
        for block in self.blocks:
            for name, mod in block.mixer.named_modules():
                if isinstance(mod, nn.Linear):
                    s = out_std if name == "o_proj" else std
                    nn.init.trunc_normal_(mod.weight, std=s, a=-3 * s, b=3 * s)
            if block.moe is not None:
                block.moe.reset_parameters(std, out_std)
            for sh in (block.moe.shared if block.moe is not None else [block.ffn]):
                nn.init.trunc_normal_(sh.gate.weight, std=std, a=-3 * std, b=3 * std)
                nn.init.trunc_normal_(sh.up.weight, std=std, a=-3 * std, b=3 * std)
                nn.init.trunc_normal_(sh.down.weight, std=out_std, a=-3 * out_std, b=3 * out_std)
        for anchor in self.memory.values():
            anchor.reset_parameters(std)
        if self.mtp is not None:
            for name, mod in self.mtp.named_modules():
                if isinstance(mod, nn.Linear):
                    s = out_std if name.endswith(("o_proj", "down")) else std
                    nn.init.trunc_normal_(mod.weight, std=s, a=-3 * s, b=3 * s)
        if self.multimodal is not None:
            self.multimodal.reset_parameters(std)
        # December 2026 research options (absent by default, so the reference init sequence is unchanged)
        for block in self.blocks:
            for res in (block.res_mixer, block.res_moe):
                if res is not None:
                    res.reset_parameters(std)
            for norm in (block.mixer_norm, block.moe_norm):
                if isinstance(norm, GatedRMSNorm):
                    norm.reset_parameters(std)
        if self.residual_out is not None:
            self.residual_out.reset_parameters()
        if self.ngram is not None:
            self.ngram.reset_parameters(std)
        if self.trust_embed is not None:
            nn.init.zeros_(self.trust_embed.weight)  # no offset until trained

    # ----------------------------------------------------------------- utils
    @property
    def anchor_indices(self) -> list[int]:
        return [int(k) for k in self.memory.keys()]

    def head_weight(self) -> torch.Tensor:
        return self.embed.weight if self.lm_head is None else self.lm_head.weight

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden @ self.head_weight().t()

    def condition_trust(self, x: torch.Tensor, trust_ids: Optional[torch.Tensor]) -> torch.Tensor:
        """Apply ``model.trust_conditioning`` to input vectors ``x [B, T, d]`` (``trust_ids=None``: all USER)."""
        mode = self.cfg.model.trust_conditioning
        if mode == "aside_rotate":
            return rotate_untrusted(x, trust_ids)
        if mode == "additive":
            if trust_ids is None:
                return x + self.trust_embed.weight[USER_ID].to(x.dtype)
            return x + self.trust_embed(trust_ids).to(x.dtype)
        return x

    def embed_tokens(self, ids: torch.Tensor, trust_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Token embeddings with the trust signal applied (the input path; the tied head is unaffected)."""
        return self.condition_trust(self.embed(ids), trust_ids)

    @property
    def moe_blocks(self) -> list[HybridBlock]:
        return [b for b in self.blocks if b.moe is not None]

    def init_memory(self, batch: int, dtype: torch.dtype = torch.float32) -> dict[int, MemoryState]:
        return {i: self.memory[str(i)].init_state(batch, self.embed.weight.device, dtype) for i in self.anchor_indices}

    def set_kernel_mode(self, *, moe_impl: Optional[str] = None, reference_attention: Optional[bool] = None,
                        attention_backend: Optional[str] = None, gdn_backend: Optional[str] = None) -> None:
        """Select kernels (never numerics): every backend must match the naive reference in tests."""
        from ..kernels.moe import IMPLEMENTATIONS
        from .attention import ATTENTION_BACKENDS
        from .gdn import GDN_BACKENDS

        if moe_impl is not None and moe_impl not in IMPLEMENTATIONS:
            raise ValueError(f"unknown MoE implementation {moe_impl!r}; available: {sorted(IMPLEMENTATIONS)}")
        if attention_backend is not None and attention_backend not in ATTENTION_BACKENDS:
            raise ValueError(f"unknown attention backend {attention_backend!r}")
        if gdn_backend is not None and gdn_backend not in GDN_BACKENDS:
            raise ValueError(f"unknown GDN backend {gdn_backend!r}")
        attn = attention_backend or (None if reference_attention is None else ("reference" if reference_attention else "sdpa"))
        mtp_attn = [m.attn for m in self.mtp.depths] if self.mtp is not None else []
        for b in self.blocks:
            if moe_impl is not None and b.moe is not None:
                b.moe.impl = moe_impl
            if attn is not None and b.kind == GATED_GQA:
                b.mixer.backend = attn
            if gdn_backend is not None and b.kind == GDN:
                b.mixer.backend = gdn_backend
        for a in mtp_attn:
            if attn is not None:
                a.backend = attn

    def resolve_loop_passes(self, loop_passes: Optional[int], cache: Optional[HybridCache]) -> int:
        """Pass count for a forward call: fixed by an existing cache, else ``loop_passes`` or the default."""
        if cache is not None:
            if loop_passes is not None and loop_passes != cache.loop_passes:
                raise ValueError(f"this cache was built with {cache.loop_passes} loop pass(es); re-read the context "
                                 f"(re-prefill) to run {loop_passes}")
            passes = cache.loop_passes
        else:
            passes = loop_passes if loop_passes is not None else self.cfg.default_loop_passes()
        self.cfg.loop_schedule(passes)  # validates the count
        return passes

    @torch.no_grad()
    def update_router_biases(self, stats: list[RouterStats]) -> None:
        """Apply the auxiliary-loss-free bias update from (globally reduced) per-MoE-layer loads."""
        for block, s in zip(self.moe_blocks, stats):
            block.moe.router.update_bias(s.counts, s.modality_counts)

    # --------------------------------------------------------------- forward
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        *,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        segment_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        reset_mask: Optional[torch.Tensor] = None,
        modality_ids: Optional[torch.Tensor] = None,
        cache: Optional[HybridCache] = None,
        use_cache: bool = False,
        memory: Optional[dict[int, MemoryState]] = None,
        memory_enabled: bool = True,
        gdn_mode: str = "auto",
        compute_logits: bool = True,
        compute_mtp: bool = False,
        loop_passes: Optional[int] = None,
        trust_ids: Optional[torch.Tensor] = None,
        ngram_ids: Optional[torch.Tensor] = None,
    ) -> ModelOutput:
        """Run the backbone.

        ``labels[b, t]`` is the target for position ``t`` (already shifted, see
        ``data.packing``), ``-100`` where no loss applies. ``memory`` maps anchor
        layer index -> :class:`MemoryState`; when omitted, anchors read from the
        learned initial state ``M0``. ``memory_enabled=False`` is the memory-off
        fallback path (no memory tokens at all). ``loop_passes`` selects how often
        the looped block runs (fixed by ``cache`` once a session has started).
        ``trust_ids [B, T]`` carries each position's trust rank (``model/trust.py``;
        None = all USER); it only matters with ``model.trust_conditioning``.
        ``ngram_ids [B, T]`` gives the n-gram embedding its token IDs when the input
        is ``inputs_embeds`` (media placeholders included); it defaults to ``input_ids``.
        """
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("pass exactly one of input_ids / inputs_embeds")
        x = self.embed(input_ids) if inputs_embeds is None else inputs_embeds
        x = self.condition_trust(x, trust_ids)
        B, T, _ = x.shape
        dtype = x.dtype
        end = (cache.next_pos if cache is not None else 0) + T
        max_ctx = max(self.cfg.model.context_targets)
        if end > max_ctx:
            raise ContextLengthError(
                f"stream position {end} exceeds the supported context of {max_ctx}; use the extended-context "
                "configuration, a shorter working interval, or memory-backed chunked ingestion (§5)")
        idx = resolve_stream(B, T, x.device, cache, reset_mask, segment_ids, position_ids)
        valid = idx.seg >= 0
        use_memory = memory_enabled and self.cfg.memory.enabled and len(self.memory) > 0
        mem_states = None
        if use_memory:
            mem_states = memory if memory is not None else {
                i: self.memory[str(i)].initial_state_differentiable(B) for i in self.anchor_indices
            }
        passes = self.resolve_loop_passes(loop_passes, cache)
        schedule = self.cfg.loop_schedule(passes)
        sparse = self.cfg.attention.sparse.kind == "qsa"
        if sparse:
            clear_indexer_losses(self)
        if cache is not None and len(cache.layers) != len(schedule):
            raise ValueError(f"cache has {len(cache.layers)} state slots; {passes} loop pass(es) need {len(schedule)}")
        ng_ids = ngram_ids if ngram_ids is not None else input_ids
        if self.ngram is not None and ng_ids is None:
            raise ValueError("the n-gram embedding needs token IDs: pass ngram_ids with inputs_embeds")
        ng_layer = self.cfg.ngram.layer - 1 if self.ngram is not None else -1
        ng_state = None
        lp = self.cfg.loop
        looped = range(lp.first_layer - 1, lp.last_layer) if self.cfg.loop_always else range(0)
        res = self.residual_out  # None: the pre-norm reference, x is the residual stream itself
        if res is not None:
            x = res.begin(x)
        new_layers: list = []
        by_layer: list[list[RouterStats]] = [[] for _ in self.blocks]
        anchor_hidden: dict[int, torch.Tensor] = {}
        prev = None
        for slot, i in enumerate(schedule):
            block = self.blocks[i]
            if res is not None:
                x = res.before_layer(x, i, prev)
            if i == ng_layer and ng_state is None:  # injected once, on the first execution of the layer
                y, ng_state = self.ngram(x if res is None else res.view(x), ng_ids, idx.reset,
                                         cache.ngram if cache is not None else None)
                x = x + y if res is None else res.add(x, y)
            extra = None
            if use_memory and i in mem_states:
                extra = self.memory[str(i)].read(mem_states[i]).to(dtype)
            state = cache.layers[slot] if cache is not None else None
            scale = lp.residual_scale if i in looped else 1.0
            x, new_state, st = block(x, idx, state, extra, modality_ids, valid, gdn_mode, scale)
            new_layers.append(new_state)
            if st is not None:
                by_layer[i].append(st)
            if use_memory and i in mem_states:
                anchor_hidden[i] = x if res is None else res.view(x)
            prev = i
        # per MoE layer (dense layers have no router), passes combined
        stats = [s[0] if len(s) == 1 else _merge_stats(s) for s in by_layer if s]
        hidden_raw = x if res is None else res.output(x)
        hidden = self.final_norm(hidden_raw)
        out = ModelOutput(logits=None, hidden=hidden, hidden_raw=hidden_raw, router_stats=stats,
                          anchor_hidden=anchor_hidden, stream=idx, memory_states=mem_states, loop_passes=passes)
        if use_cache or cache is not None:
            last_rope = idx.rope_pos[:, -1] + 1
            out.cache = HybridCache(layers=new_layers, next_pos=(cache.next_pos if cache else 0) + T,
                                    last_seg=idx.seg[:, -1].clone(), next_rope=last_rope,
                                    mtp=cache.mtp if cache is not None else None,
                                    meta=dict(cache.meta) if cache is not None else {}, loop_passes=passes,
                                    ngram=ng_state)
        if compute_logits or labels is not None:
            out.logits = self.logits(hidden)
        if labels is not None:
            mask = labels != IGNORE_INDEX
            out.lm_tokens = int(mask.sum())
            out.lm_loss = F.cross_entropy(out.logits.float().reshape(-1, out.logits.shape[-1]), labels.reshape(-1),
                                          ignore_index=IGNORE_INDEX, reduction="sum") / max(out.lm_tokens, 1)
        if compute_mtp and self.mtp is not None:
            if input_ids is None:
                raise ValueError("MTP training needs input_ids for next-token embeddings")
            # Depth j at position t: fuse depth j-1's output with Emb(x_{t+j}), predict x_{t+j+1} = labels[t+j].
            # A target counts only if every intermediate label is valid, i.e. inside the same document.
            h, losses = hidden_raw, []
            valid = None if labels is None else labels != IGNORE_INDEX
            for j in range(1, self.mtp.depth + 1):
                nxt = torch.cat([input_ids[:, j:], input_ids[:, -1:].expand(-1, min(j, T))], dim=1)[:, :T]
                nxt_trust = None if trust_ids is None else \
                    torch.cat([trust_ids[:, j:], trust_ids[:, -1:].expand(-1, min(j, T))], dim=1)[:, :T]
                h, _ = self.mtp.at(j)(h, self.embed_tokens(nxt, nxt_trust), idx)
                logits_j = self.logits(h)
                if j == 1:
                    out.mtp_logits = logits_j
                if labels is None:
                    continue
                lab = torch.cat([labels[:, j:], torch.full_like(labels[:, : min(j, T)], IGNORE_INDEX)], dim=1)[:, :T]
                valid = valid & (lab != IGNORE_INDEX)
                n = int(valid.sum())
                if j == 1:
                    out.mtp_tokens = n
                losses.append(F.cross_entropy(logits_j.float().reshape(-1, logits_j.shape[-1]),
                                              lab.masked_fill(~valid, IGNORE_INDEX).reshape(-1),
                                              ignore_index=IGNORE_INDEX, reduction="sum") / max(n, 1))
            if losses:
                out.mtp_loss = torch.stack(losses).mean()  # L_MTP = (1/D) sum_j L_j
        if sparse:
            out.indexer_loss = pop_indexer_loss(self)
        return out

    # ------------------------------------------------------ segmented memory
    def forward_segmented(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        *,
        segment_len: Optional[int] = None,
        bptt_segments: int = 2,
        memory: Optional[dict[int, MemoryState]] = None,
        reset_prob: float = 0.0,
        rng: Optional[random.Random] = None,
        compute_mtp: bool = False,
        loop_passes: Optional[int] = None,
        trust_ids: Optional[torch.Tensor] = None,
    ) -> ModelOutput:
        """Process an *unpacked* session sequence segment by segment (Stage D, §6, §8).

        Segment ``j`` reads memory written by segments ``< j`` only. After each
        complete segment, each anchor updates from its own detached hidden
        states. Gradients flow through at most ``bptt_segments`` memory updates
        (truncated BPTT); ``reset_prob`` randomly resets memory to ``M0`` to
        teach forgetting as well as retention.
        """
        if not (self.cfg.memory.enabled and len(self.memory)):
            return self.forward(input_ids, labels=labels, compute_mtp=compute_mtp, loop_passes=loop_passes,
                                trust_ids=trust_ids)
        passes = self.resolve_loop_passes(loop_passes, None)
        B, T = input_ids.shape
        S = segment_len or self.cfg.memory.update_segment_tokens
        rng = rng or random.Random(0)
        mem = memory if memory is not None else {i: self.memory[str(i)].initial_state_differentiable(B) for i in self.anchor_indices}
        cache: Optional[HybridCache] = HybridCache.empty(len(self.cfg.loop_schedule(passes)), passes)
        logits, hidden, raw, stats_all, infos = [], [], [], [], []
        lm_sum = input_ids.new_zeros((), dtype=torch.float32)
        mtp_sum = input_ids.new_zeros((), dtype=torch.float32)
        lm_tokens = mtp_tokens = 0
        mem_losses, idx_losses = [], []
        for j, s in enumerate(range(0, T, S)):
            ids = input_ids[:, s : s + S]
            lab = None if labels is None else labels[:, s : s + S]
            seg_trust = None if trust_ids is None else trust_ids[:, s : s + S]
            if j and bptt_segments and j % bptt_segments == 0:
                mem = {i: st.detach() for i, st in mem.items()}
                cache = cache.detach_()
            if j and reset_prob and rng.random() < reset_prob:
                mem = {i: self.memory[str(i)].initial_state_differentiable(B) for i in self.anchor_indices}
            out = self.forward(ids, labels=lab, cache=cache, use_cache=True, memory=mem, compute_mtp=compute_mtp,
                               trust_ids=seg_trust)
            cache = out.cache
            logits.append(out.logits)
            hidden.append(out.hidden)
            raw.append(out.hidden_raw)
            stats_all.append(out.router_stats)
            if out.lm_loss is not None:
                lm_sum = lm_sum + out.lm_loss * out.lm_tokens
                lm_tokens += out.lm_tokens
            if out.mtp_loss is not None:
                mtp_sum = mtp_sum + out.mtp_loss * out.mtp_tokens
                mtp_tokens += out.mtp_tokens
            if out.indexer_loss is not None:
                idx_losses.append(out.indexer_loss)
            if ids.shape[1] == S:  # update only at complete segment boundaries
                new_mem = {}
                for i, st in mem.items():
                    h = out.anchor_hidden[i].detach()
                    if j:  # predictive retrieval loss: memory from earlier segments vs this segment
                        mem_losses.append(self.memory[str(i)].retrieval_loss(st, h).mean())
                    new_mem[i], info = self.memory[str(i)].update(st, h)
                    infos.append({"segment": j, "anchor": i, **{k: v.detach() for k, v in info.items()}})
                mem = new_mem
        merged_stats = [_merge_stats([s[l] for s in stats_all]) for l in range(len(stats_all[0]))]
        out = ModelOutput(
            logits=torch.cat(logits, dim=1), hidden=torch.cat(hidden, 1), hidden_raw=torch.cat(raw, 1),
            router_stats=merged_stats, cache=cache, memory_states=mem, memory_info=infos, loop_passes=passes,
        )
        if labels is not None:
            out.lm_tokens = lm_tokens
            out.lm_loss = lm_sum / max(lm_tokens, 1)
        if compute_mtp and mtp_tokens:
            out.mtp_loss = mtp_sum / mtp_tokens
        if mem_losses:
            out.memory_loss = torch.stack(mem_losses).mean()
        if idx_losses:
            out.indexer_loss = torch.stack(idx_losses).mean()
        return out

    # ---------------------------------------------------------------- decode
    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor, memory: Optional[dict[int, MemoryState]] = None, **kw) -> ModelOutput:
        """Prefill; pass ``loop_passes`` to choose the session's pass count (fixed for its cache)."""
        return self.forward(input_ids, use_cache=True, memory=memory, **kw)

    @torch.no_grad()
    def step(self, token_ids: torch.Tensor, cache: HybridCache, memory: Optional[dict[int, MemoryState]] = None,
             memory_enabled: bool = True) -> ModelOutput:
        """Decode ``token_ids [B, n]`` continuing ``cache`` (recurrent GDN path when n == 1)."""
        return self.forward(token_ids, cache=cache, use_cache=True, memory=memory, memory_enabled=memory_enabled)


def _merge_stats(stats: list[RouterStats]) -> RouterStats:
    counts = torch.stack([s.counts for s in stats]).sum(0)
    mc = torch.stack([s.modality_counts for s in stats]).sum(0)
    tokens = sum(s.tokens for s in stats)
    w = [s.tokens / max(tokens, 1) for s in stats]
    aux = sum(wi * s.aux_loss for wi, s in zip(w, stats))
    z = sum(wi * s.z_loss for wi, s in zip(w, stats))
    ent = sum(wi * s.entropy for wi, s in zip(w, stats))
    return RouterStats(counts, mc, tokens, aux, z, ent)
