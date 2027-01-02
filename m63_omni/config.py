"""Configuration schema for M63-Omni.

The dataclass defaults ARE the blueprint reference configuration (§11). Every
YAML file under ``configs/`` is applied as a strict override on top of these
defaults: unknown keys are rejected, so a typo cannot silently fall back to a
default. A run's configuration is immutable and identified by
:meth:`M63Config.fingerprint`.
"""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Mapping

from .common import content_hash

GDN = "gdn"
KDA = "kda"  # Kimi Delta Attention: channel-wise-gated GDN (tournament alternative)
GATED_GQA = "gated_gqa"
MIXER_KINDS = (GDN, KDA, GATED_GQA)
RECURRENT_KINDS = (GDN, KDA)  # constant-size state; share the ``gdn`` shape section
# Residual-stream kinds (docs/RESEARCH_2026-12.md §4.2; implemented in ``model/residual.py``).
PRENORM, BLOCK_ATTNRES, GATED_RESIDUAL, MHC = "prenorm", "block_attnres", "gated", "mhc"
RESIDUAL_KINDS = (PRENORM, BLOCK_ATTNRES, GATED_RESIDUAL, MHC)
# MoE router affinity: Sqrt(Softplus(x)) (DeepSeek-V4 / V4.1, the default) or Sigmoid(x) (DeepSeek-V3, the blueprint)
SIGMOID_ROUTER, SQRT_SOFTPLUS_ROUTER = "normalized_sigmoid_with_load_bias", "normalized_sqrt_softplus_with_load_bias"
ROUTER_KINDS = (SQRT_SOFTPLUS_ROUTER, SIGMOID_ROUTER)
TRUST_CONDITIONING = ("none", "aside_rotate", "additive")  # §9 per-token trust signal (``model/trust.py``)
LOOP_MODES = ("optional", "always")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class BackboneConfig:
    name: str = "m63_omni"
    hidden_size: int = 4096
    layers: int = 48
    hybrid_pattern: tuple[str, ...] = (GDN, GDN, GDN, GATED_GQA)  # repeated layers/len times
    vocab_size: int = 131072
    special_tokens: int = 256  # reserved special IDs at the top of the vocabulary
    tie_embeddings: bool = True
    norm: str = "rmsnorm_pre"
    norm_eps: float = 1e-6
    context_targets: tuple[int, ...] = (131072, 262144)
    init_std: float = 0.02
    # Residual stream (docs/RESEARCH_2026-12.md §4.2, ``model/residual.py``): "prenorm" (reference),
    # "block_attnres" (Kimi K3 Block Attention Residuals: softmax over block outputs, ~0 parameters),
    # "gated" (Qwen4-style Gated Residual: parallel branches with low-rank read/write gates) or
    # "mhc" (DeepSeek-V4 / GLM-5.3 manifold-constrained hyper-connections: Sinkhorn doubly-stochastic stream mixing).
    residual: str = PRENORM
    residual_blocks: int = 8  # block_attnres: the layers are split into this many equal blocks (Kimi K3: N = 8)
    residual_branches: int = 4  # gated / mhc: number of parallel residual streams
    residual_rank: int = 256  # gated: rank of the low-rank read/write gates (Qwen4: 256)
    residual_sinkhorn_iters: int = 20  # mhc: Sinkhorn-Knopp iterations projecting stream mixing onto doubly-stochastic
    # Per-token trust signal (§9, ASIDE; ``model/trust.py``): "none", "aside_rotate" (fixed 90-degree rotation
    # (x1, x2) -> (-x2, x1) of every UNTRUSTED input position, text embeddings and projected media alike;
    # parameter-free and exact in FP8) or "additive" (a learned offset per trust level, the ISE-style control).
    trust_conditioning: str = "none"
    # GatedNorm (Qwen, §4.2 sub-arm) with ``norm: rmsnorm_gated`` (``norm`` is rmsnorm_pre | rmsnorm_gated): an
    # elementwise low-rank sigmoid gate after each sublayer pre-norm, ``y * 2 sigmoid(up(down(y)))``, identity at init.
    gated_norm_rank: int = 16  # rank of that gate


@dataclass(frozen=True)
class GDNConfig:
    heads: int = 16
    key_dim: int = 128
    value_dim: int = 128
    inner_width: int = 2048
    conv_kernel: int = 4
    train_chunk: int = 64
    decode_mode: str = "recurrent"
    decay_gate_dtype: str = "float32"
    output_gate: bool = True
    kda_low_rank: int = 0  # KDA forget/output-gate projection rank; 0 = key_dim (Kimi Linear)
    # KDA decay g = lb * sigmoid(exp(A) * z) when < 0 (Kimi K3 / Ling-3.2 / GLM-5.3 use -5): every retention
    # factor stays above exp(lb). 0 keeps the unbounded Kimi Linear form g = -exp(A) * softplus(z).
    kda_decay_lower_bound: float = 0.0
    output_gate_activation: str = "silu"  # GDN output gate: "silu" (reference) or "sigmoid" (bounded, Qwen3.5-style)
    # Grouped value heads (Qwen3.5 "GVA"): 0 = ``heads``. With value_heads = G * heads, each key head (q/k) is shared by
    # G value heads, each with its own decay, beta and [key_dim, value_dim] state; inner_width = value_heads * value_dim.
    value_heads: int = 0

    @property
    def num_value_heads(self) -> int:
        return self.value_heads or self.heads


@dataclass(frozen=True)
class SparseAttentionConfig:
    """QSA-style sparse attention for the global attention layers (``docs/RESEARCH_2026-12.md`` §4.3; off by default).

    Each query attends exactly to (a) the last ``local_window`` tokens, (b) the ``budget_tokens / compress_ratio``
    complete key blocks with the highest indexer scores (keys average-pooled in blocks of ``compress_ratio``), and
    (c) visible tokens whose block cannot be scored yet (the incomplete tail block, a document's leading partial
    block). When every candidate block fits the budget, this is exactly dense attention.
    """

    kind: str = "dense"  # "dense" (blueprint) | "qsa"
    budget_tokens: int = 2048  # tokens chosen by the indexer per query (Qwen4 QSA, DSA, MSA all use 2048)
    compress_ratio: int = 4  # block size of the average-pooled indexer keys
    local_window: int = 128  # most recent tokens always attended (>= compress_ratio covers the incomplete tail block)
    indexer_heads: int = 4  # MQA indexer: this many query heads, one shared key head
    indexer_head_dim: int = 0  # 0 = attention.head_dim (128 at reference shape, as in QSA)
    # -1 = attention.rotary_dims (so NoPE globals get a NoPE indexer). Track A's spec says 64, which is Qwen's own
    # attention RoPE width; M63's analogue is 32, and the exact dense -> sparse init needs the layer's RoPE.
    indexer_rope_dims: int = -1
    phase: str = "sparse"  # "warmup": dense output, indexer distilled (Stage C start) | "sparse": joint training
    indexer_loss_weight: float = 1.0  # weight of the indexer KL term (indexer parameters only; inputs detached)


@dataclass(frozen=True)
class AttentionConfig:
    query_heads: int = 32
    kv_heads: int = 8
    head_dim: int = 128
    rotary_dims: int = 32  # partial RoPE; 0 = NoPE (ablate only behind the post-SFT termination gate)
    rope_theta: float = 1_000_000.0
    qk_norm: bool = True
    output_gate: bool = True
    sparse: SparseAttentionConfig = field(default_factory=SparseAttentionConfig)


@dataclass(frozen=True)
class MoEConfig:
    # DeepSeek-V4.1-Flash's MoE (docs/IMPLEMENTATION.md decision 24) at this model's budget: every layer MoE, one
    # shared expert as wide as a routed expert, top-6 of fine-grained routed experts, Sqrt(Softplus) affinities,
    # auxiliary-loss-free bias balancing plus a slight sequence-wise loss, normalised top-k weights x 1.5, no node
    # limit, a separate bias per media group, SwiGLU clamp 10. 160 x 640 top-6 keeps the blueprint's 64 x 1536
    # top-2 + 1 x 1536 active parameters (-1%) and routed parameters (+4%); DeepSeek's own widths (384 x 2304 at
    # d = 5120) would need about twice the active parameters at top-6.
    routed_experts: int = 160
    shared_experts: int = 1
    top_k: int = 6
    expert_hidden: int = 640
    activation: str = "swiglu"
    router: str = "normalized_sqrt_softplus_with_load_bias"  # or normalized_sigmoid_with_load_bias (DeepSeek-V3)
    max_nodes_per_token: int = 8  # = every node: DeepSeek-V4 removed the node limit
    experts_per_node: int = 20  # 160 experts over 8 expert-parallel nodes
    token_dropping: bool = False
    bias_update_rate: float = 1e-3  # auxiliary-loss-free balancing step (DeepSeek-V3/V4: 0.001)
    aux_loss_coef: float = 1e-4  # slight balancing loss (DeepSeek-V4: 0.0001), per sequence by default
    balance_loss: str = "sequence"  # "sequence" (DeepSeek-V3/V4: per row, averaged) or "batch" (over all valid tokens)
    # Separate load-balancing biases for media tokens (DeepSeek-V4.1's image-span bias): text (and tool / memory
    # positions), vision (image and video) and audio each select with their own bias, updated from their own loads.
    modality_bias: bool = True
    z_loss_coef: float = 0.0  # enabled if router logits drift
    routed_scaling_factor: float = 1.5  # multiplies the normalised routed weights (DeepSeek-V4: 1.5 at top-6)
    ffn_clamp: float = 10.0  # > 0: SwiGLU gate capped at +c and linear branch clamped to [-c, c] (DeepSeek-V4: 10)
    # LatentMoE (NVIDIA; Nemotron 3 Super alpha = 4, Kimi K3 alpha = 2): routed experts run in a latent of width
    # hidden_size / latent_ratio behind shared down/up projections; the router and shared experts stay at hidden_size.
    # 0 = off. A ratio (not a width) so a tournament variant keeps its compression on every base shape.
    latent_ratio: int = 0
    # "rmsnorm": Kimi K3's Stable LatentMoE norm on the latent aggregate before the up-projection. The norm is
    # scale-invariant, so routed_scaling_factor then only acts while eps dominates the aggregate (e.g. at init).
    latent_norm: str = "none"
    first_dense_layers: int = 0  # the first N layers use a dense SwiGLU FFN instead of MoE (Kimi Linear / K3, Ling)
    # Dense FFN width; 0 = matched to an MoE layer's active FFN parameters (router excluded): (top_k + shared_experts)
    # * expert_hidden, or with LatentMoE the latent routed experts + full-width shared experts + latent projections.
    dense_ffn_hidden: int = 0


@dataclass(frozen=True)
class MemoryConfig:
    enabled: bool = True
    anchors: tuple[int, ...] = (16, 32, 48)  # 1-indexed layer numbers; must be attention layers
    read_tokens_per_anchor: int = 8
    update_segment_tokens: int = 2048
    mlp_shape: tuple[int, ...] = (256, 512, 256)
    freeze_during_decode: bool = True
    untrusted_persistent_writes: bool = False
    max_eta: float = 0.9  # momentum gate bound
    max_theta: float = 0.1  # inner learning-rate bound
    max_alpha: float = 0.1  # forgetting gate bound
    grad_clip: float = 1.0  # per-tensor inner-gradient norm clip
    state_dtype: str = "bfloat16"  # storage dtype for session snapshots
    decay_target: str = "zero"  # forgetting pulls M toward "zero" (blueprint §6) or the learned "init" M0 (ablation)


@dataclass(frozen=True)
class MTPConfig:
    enabled: bool = True
    layers: int = 1  # trained sequential MTP depth D (DeepSeek-V3 uses D = 1)
    mixer: str = "standard_gqa"
    dense_ffn_hidden: int = 11008
    draft_tokens: int = 1  # <= layers: each draft uses the depth trained for it (blueprint §11 says 2; see IMPLEMENTATION.md)
    share_weights: bool = False  # one module reused at every depth (parameters shared, compute per depth)
    # Adaptive speculation (docs/RESEARCH_2026-12.md §11): draft_tokens becomes the cap and each step drafts
    # k in [adaptive_min_draft, draft_tokens], chosen from online acceptance statistics and the MoE verification
    # cost (runtime.speculative.AdaptiveDraftPolicy). Exactness is unchanged: the target verifies every draft.
    adaptive_draft: bool = False
    adaptive_min_draft: int = 1
    # RoPE dims of the MTP attention layer: -1 = attention.rotary_dims. Lets a position-encoding ablation of the
    # backbone's global layers (attention.rotary_dims: 0, NoPE) keep the MTP draft layer as it was.
    rotary_dims: int = -1

    def attention_rotary_dims(self, attention: "AttentionConfig") -> int:
        return attention.rotary_dims if self.rotary_dims == -1 else self.rotary_dims


@dataclass(frozen=True)
class LoopConfig:
    """Optional second pass over a middle block of layers with shared weights (off by default).

    When enabled, layers ``first_layer..last_layer`` (1-indexed, whole hybrid
    groups) can run up to ``max_passes`` times. Training samples the pass count
    per step from ``train_pass_probabilities`` so one checkpoint serves every
    count; a session runs ``default_passes`` and can switch to more ("think
    harder") by re-reading its context. Each pass keeps its own KV cache and
    recurrent state, so the looped layers' cache and compute scale with passes.
    """

    enabled: bool = False
    first_layer: int = 13
    last_layer: int = 36  # the middle 24 of 48 layers
    max_passes: int = 2
    train_pass_probabilities: tuple[float, ...] = (0.5, 0.5)  # P(1 pass), P(2 passes), ...
    default_passes: int = 1
    # "optional": the reference "think harder" loop above. "always": SMELT-style always-on loop (§4.5): every forward,
    # training and serving, runs max_passes; train_pass_probabilities and default_passes are not used.
    mode: str = "optional"
    residual_scale: float = 1.0  # always mode: scale on every looped sublayer's residual update (SMELT: 1 / passes)


@dataclass(frozen=True)
class NgramConfig:
    """Hashed n-gram embedding (Engram / Qwen4 "n-gram embedding", §4.4; ``model/ngram.py``), off by default.

    The suffix n-grams of the token IDs (one table group per order, ``heads_per_order`` hash heads each) are
    multiplicative-XOR hashed into prime-sized tables, concatenated, gated by the hidden state (sigmoid of a
    normalised dot product), passed through a short dilated causal convolution and added to the residual stream at
    the input of ``layer``. Extra-parameter mode: the tables add resident parameters, the lookups no compute.
    """

    enabled: bool = False
    layer: int = 2  # 1-indexed: added to the residual stream before this layer (Qwen4 / Engram: layer 2)
    orders: tuple[int, ...] = (2, 3)
    heads_per_order: int = 8
    head_dim: int = 128  # width of one table row
    rows_per_head: int = 0  # > 0: rows per hash head (rounded up to a prime); 0 = vocab_multiple * vocab_size
    vocab_multiple: float = 20.0
    conv_kernel: int = 4  # depthwise causal conv taps (dilation = max order); 0 = no conv
    offload: str = "none"  # "host": served from host DRAM (indices are known before the forward); not GPU-resident


@dataclass(frozen=True)
class MultimodalConfig:
    enabled: bool = True
    # vision (shared by image and video)
    vision_layers: int = 24
    vision_width: int = 1024
    vision_heads: int = 16
    vision_mlp_ratio: int = 4
    patch_size: int = 14
    max_patch_grid: int = 64  # factorised 2-D learned positions up to 64x64 patches (896 px)
    resampler_layers: int = 1
    resampler_max_queries: int = 256
    # video
    temporal_layers: int = 4
    max_frames: int = 1024
    # audio
    audio_layers: int = 20
    audio_width: int = 1024
    audio_heads: int = 16
    audio_mlp_ratio: int = 4
    audio_sample_rate: int = 16000
    mel_bins: int = 128
    window_ms: float = 25.0
    hop_ms: float = 10.0
    audio_downsample: int = 16
    audio_tokens_per_second: float = 6.25
    audio_chunk_tokens: int = 25  # chunk-aware attention window (4 s at 6.25 tok/s)
    ctc_vocab: int = 257  # byte-level CTC targets + blank
    explicit_timestamps: bool = True
    # AV interleaving (§5). The blueprint: 4-s windows, <|av_chunk|> + <|ts|> carrying a learned time embedding.
    av_chunk_ms: int = 0  # AV window length; 0 = the audio encoder chunk (4 s). 2000 needs audio_attention: causal
    timestamp_mode: str = "embedding"  # "embedding" (blueprint) | "text": <|av_chunk|> + the window start in seconds as text
    audio_attention: str = "chunk"  # "chunk": block-causal over current + previous chunk | "causal": token-causal, 2-chunk lookback
    # December 2026 research (docs/RESEARCH_2026-12.md §6; Track E F5, F7, F8, F11). All off by default.
    temporal_patch_size: int = 1  # video tubelets: frames fused by one Conv3d t x p x p patch embed; 1 = per-frame patches
    timestamp_format: str = "plain"  # text stamps: "plain" ("12", "2.5") | "decimal_s" (one decimal, floored: "734.2s")
    timestamp_every: str = "window"  # text stamps: "window" (after <|av_chunk|>) | "frame_group" (also one per frame group)
    audio_timestamp_interval_ms: tuple[int, ...] = ()  # audio-only parts: () = a stamp per window | [lo, hi]: random gaps
    audio_frontend: str = "conv1d"  # "conv1d" (stride-2 Conv1d stack) | "conv2d" (AuT: Conv2d 8x, plus a learned 2x pool)
    audio_frontend_channels: int = 480  # conv2d front-end channels (Qwen3-ASR downsample_hidden_size)
    audio_init: str = "none"  # "none" | "aut": the audio tower is meant to load a Qwen3-ASR AuT state dict (model/aut_init.py)
    encoder_freeze_positions: int = 0  # ViT (and a pretrained audio encoder) frozen for the first N media-era positions (projectors train)
    encoder_lr_mult: float = 1.0  # encoder learning-rate multiplier once unfrozen (research: 0.1-0.2)
    encoder_layer_decay: float = 1.0  # layer-wise LR decay inside each encoder (top layer x1, each layer below x decay)
    audio_encoder_freeze_from_positions: int = 0  # 0 = never; the audio encoder is frozen again from this position
    encoder_schedule_audio: str = "auto"  # audio tower in the freeze/LR warm-up: "auto" = only when audio_init loads weights | "on" | "off"


@dataclass(frozen=True)
class MuonConfig:
    """Muon hyper-parameters (``training.optimizer: muon``; docs/RESEARCH_2026-12.md §5, Track B §1.3).

    Defaults follow DeepSeek-V4 as the research reports it: momentum 0.95 with Nesterov, update RMS 0.18 (the
    orthogonalised update is rescaled to AdamW's typical update RMS, so Muon shares ``peak_lr`` and
    ``weight_decay``), and a hybrid Newton-Schulz of 10 iterations whose last 2 are stabilising (train/muon.py).
    """

    momentum: float = 0.95
    nesterov: bool = True
    ns_steps: int = 10  # Newton-Schulz iterations in total
    ns_stabilize_steps: int = 2  # trailing iterations with p(x) = 2x - 1.5x^3 + 0.5x^5 (singular values -> 1)
    update_rms: float = 0.18  # target RMS of each orthogonalised update (Moonshot/NVIDIA use 0.2)
    per_head_qkv: bool = True  # orthogonalise Q/K/V projections head by head (Kimi K3, GLM-5)
    per_expert: bool = True  # orthogonalise each routed expert's matrix separately


@dataclass(frozen=True)
class TrainingConfig:
    precision: str = "bf16"
    optimizer: str = "adamw"
    peak_lr: float = 2e-4
    min_lr_ratio: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.1
    clip_grad_norm: float = 1.0
    global_batch_tokens: int = 8_388_608
    batch_ramp_start_tokens: int = 2_097_152
    batch_ramp_positions: int = 100_000_000_000
    warmup_positions: int = 1_000_000_000
    decay_fraction: float = 0.1  # final fraction of a stage spent in the decay phase
    schedule: str = "warmup_stable_decay"
    token_dropping: bool = False
    seq_len: int = 4096
    seed: int = 1234
    # loss weights (L = L_AR + λ_ctc L_CTC + λ_align L_align + λ_time L_time + λ_bal L_bal + λ_MTP L_MTP + λ_mem L_mem)
    lambda_ctc: float = 0.1
    lambda_align: float = 0.05
    lambda_time: float = 0.05
    lambda_balance: float = 1.0  # multiplies the (already small) router aux loss
    lambda_mtp: float = 0.3
    lambda_memory: float = 0.01
    # December 2026 research (§5): decay shape of the WSD schedule; "minus_sqrt" is lr = peak + (floor - peak) * sqrt(f)
    # over the decay window (Nemotron 3 Super decays that way over the final 20%). "linear" is the blueprint schedule.
    # The window is still decay_fraction (default 0.1, unchanged for full.yaml): pair minus_sqrt with
    # decay_fraction: 0.2 for the research schedule, as configs/recommended.yaml does.
    decay_shape: str = "linear"
    muon: MuonConfig = field(default_factory=MuonConfig)  # used when optimizer == "muon"


@dataclass(frozen=True)
class RuntimeConfig:
    paged_kv: bool = True
    kv_block_tokens: int = 256
    kv_dtype: str = "bfloat16"
    recurrent_state_manager: bool = True
    multimodal_prefix_hash: bool = True
    copy_on_write_branches: bool = True
    memory_off_fallback: bool = True
    session_ttl_seconds: int = 7200
    # Long sessions and planning (docs/RESEARCH_2026-12.md §7.2-§7.3); all off by default.
    compaction: bool = False  # event-log-anchored context compaction (runtime.compaction), a derived view
    compaction_context_tokens: int = 0  # working-context budget for compaction; 0 = the largest context target
    compaction_trigger_fraction: float = 0.65  # compact once the working context passes this share of the budget
    compaction_target_fraction: float = 0.35  # tiers escalate (mask -> summary -> discard) until below this share
    compaction_tail_events: int = 4  # most recent non-pinned context events kept verbatim (retained_tail_k)
    compactor: str = "heuristic"  # "heuristic" (deterministic rules) | "trained" (model-written; supply the compactor)
    reasoning_budget_tokens: int = 0  # bounded free-text reasoning before the action envelope (0 = off)


@dataclass(frozen=True)
class M63Config:
    model: BackboneConfig = field(default_factory=BackboneConfig)
    gdn: GDNConfig = field(default_factory=GDNConfig)
    attention: AttentionConfig = field(default_factory=AttentionConfig)
    moe: MoEConfig = field(default_factory=MoEConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    mtp: MTPConfig = field(default_factory=MTPConfig)
    loop: LoopConfig = field(default_factory=LoopConfig)
    multimodal: MultimodalConfig = field(default_factory=MultimodalConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    ngram: NgramConfig = field(default_factory=NgramConfig)

    def __post_init__(self) -> None:
        validate(self)

    # ------------------------------------------------------------------ helpers
    def layer_kinds(self) -> list[str]:
        p = self.model.hybrid_pattern
        return [p[i % len(p)] for i in range(self.model.layers)]

    @property
    def loop_always(self) -> bool:
        """True for the SMELT-style always-on loop (every forward runs ``max_passes``)."""
        return self.loop.enabled and self.loop.mode == "always"

    def default_loop_passes(self) -> int:
        """Pass count a forward call or session uses when none is given."""
        if self.loop_always:
            return self.loop.max_passes
        return self.loop.default_passes if self.loop.enabled else 1

    def loop_pass_counts(self) -> list[int]:
        """Every pass count this model can run (only ``max_passes`` for the always-on loop)."""
        if self.loop_always:
            return [self.loop.max_passes]
        return list(range(1, (self.loop.max_passes if self.loop.enabled else 1) + 1))

    def loop_schedule(self, passes: int = 1) -> list[int]:
        """0-indexed layer executed at each step of one forward pass (a looped block repeats)."""
        L, lp = self.model.layers, self.loop
        if self.loop_always and passes != lp.max_passes:
            raise ConfigError(f"loop passes must be {lp.max_passes} for the always-on loop (loop.mode: always), got {passes}")
        if passes < 1 or passes > (lp.max_passes if lp.enabled else 1):
            raise ConfigError(f"loop passes must be in 1..{lp.max_passes if lp.enabled else 1}, got {passes}")
        if passes == 1:
            return list(range(L))
        s, e = lp.first_layer - 1, lp.last_layer
        return list(range(e)) + list(range(s, e)) * (passes - 1) + list(range(e, L))

    def execution_kinds(self, passes: int = 1) -> list[str]:
        kinds = self.layer_kinds()
        return [kinds[i] for i in self.loop_schedule(passes)]

    def expected_train_passes(self) -> float:
        if not self.loop.enabled:
            return 1.0
        if self.loop_always:
            return float(self.loop.max_passes)
        return sum((k + 1) * p for k, p in enumerate(self.loop.train_pass_probabilities))

    def moe_layer_indices(self) -> list[int]:
        """0-indexed layers with an MoE FFN (the first ``moe.first_dense_layers`` are dense)."""
        return list(range(self.moe.first_dense_layers, self.model.layers))

    def moe_latent_dim(self) -> int:
        """Width the routed experts run in: hidden_size / moe.latent_ratio (LatentMoE), 0 when off."""
        return self.model.hidden_size // self.moe.latent_ratio if self.moe.latent_ratio else 0

    def dense_ffn_hidden(self) -> int:
        """Width of the dense FFN in the first ``moe.first_dense_layers`` layers.

        Default (``moe.dense_ffn_hidden: 0``): the SwiGLU width ``3 d H`` whose parameters equal an MoE layer's
        active FFN parameters (router excluded): ``top_k`` routed experts at their input width (the latent with
        LatentMoE), the full-width shared experts and the latent down/up projections (+ norm), rounded to the
        nearest integer. Without LatentMoE that is exactly ``(top_k + shared_experts) * expert_hidden``.
        """
        moe = self.moe
        if moe.dense_ffn_hidden:
            return moe.dense_ffn_hidden
        d, h, latent = self.model.hidden_size, moe.expert_hidden, self.moe_latent_dim()
        if not latent:
            return (moe.top_k + moe.shared_experts) * h
        active = (3 * moe.top_k * latent * h + 3 * moe.shared_experts * d * h + 2 * d * latent
                  + (latent if moe.latent_norm == "rmsnorm" else 0))
        return max(1, round(active / (3 * d)))

    def memory_anchor_indices(self) -> list[int]:
        """0-indexed layer indices that host a neural-memory anchor."""
        if not self.memory.enabled:
            return []
        return [a - 1 for a in self.memory.anchors]

    def to_dict(self) -> dict[str, Any]:
        return _to_plain(dataclasses.asdict(self))

    def fingerprint(self) -> str:
        return content_hash(self.to_dict())

    def replace(self, **sections: Mapping[str, Any]) -> "M63Config":
        """Return a new config with per-section overrides, e.g. ``cfg.replace(moe={"top_k": 1})``."""
        return from_dict(_deep_merge(self.to_dict(), sections))


# ---------------------------------------------------------------------- loading
def _to_plain(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    return obj


def _deep_merge(base: dict, override: Mapping) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _build(cls: type, data: Mapping[str, Any], path: str) -> Any:
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path}: expected a mapping, got {type(data).__name__}")
    known = {f.name: f for f in fields(cls)}
    unknown = sorted(set(data) - set(known))
    if unknown:
        raise ConfigError(f"{path}: unknown key(s) {unknown}")
    kwargs = {}
    for name, value in data.items():
        f = known[name]
        default = f.default if f.default is not dataclasses.MISSING else f.default_factory()  # type: ignore[misc]
        if is_dataclass(default):
            kwargs[name] = _build(type(default), value, f"{path}.{name}")
        elif isinstance(default, tuple):
            if not isinstance(value, (list, tuple)):
                raise ConfigError(f"{path}.{name}: expected a list")
            kwargs[name] = tuple(value)
        elif isinstance(default, bool):
            if not isinstance(value, bool):
                raise ConfigError(f"{path}.{name}: expected bool")
            kwargs[name] = value
        elif isinstance(default, int):
            if isinstance(value, float) and value.is_integer():
                value = int(value)
            if not isinstance(value, int) or isinstance(value, bool):  # YAML true/yes is not an integer
                raise ConfigError(f"{path}.{name}: expected int")
            kwargs[name] = value
        elif isinstance(default, float):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ConfigError(f"{path}.{name}: expected number")
            kwargs[name] = float(value)
        else:
            kwargs[name] = value
    return cls(**kwargs) if cls is not M63Config else kwargs


def from_dict(data: Mapping[str, Any]) -> M63Config:
    kwargs = _build(M63Config, data, "config")
    return M63Config(**kwargs)


#: Keys of a config's top-level ``tournament:`` mapping: proxy-tournament runner directives (``train/tournament.py``)
#: that :func:`load_config` validates and then ignores. ``match_active: <variant>`` re-fits ``moe.expert_hidden`` on the
#: current base so the candidate's active parameters (excluding the head) match that sibling variant's on the same base.
TOURNAMENT_DIRECTIVES = frozenset({"match_active"})


def tournament_directives(data: Mapping[str, Any], where: Any) -> dict[str, Any]:
    """The validated ``tournament:`` mapping of a config file's top-level ``data`` (``{}`` when it has none)."""
    d = data.get("tournament")
    if d is None:
        return {}
    if not isinstance(d, Mapping) or set(d) - TOURNAMENT_DIRECTIVES:
        raise ConfigError(f"{where}: tournament directives must be a mapping with keys in {sorted(TOURNAMENT_DIRECTIVES)}")
    if "match_active" in d and not (isinstance(d["match_active"], str) and d["match_active"]):
        raise ConfigError(f"{where}: tournament.match_active must name a sibling variant file (without .yaml)")
    return dict(d)


def match_active_reference(path: str | Path) -> Path | None:
    """The sibling variant file a config's ``tournament.match_active`` names (``None`` when it names none), checked as
    the tournament runner uses it: the file must exist and must not use ``match_active`` itself."""
    path = Path(path)
    name = tournament_directives(_read(path), path).get("match_active")
    if not name:
        return None
    ref = path.parent / f"{name}.yaml"
    if not ref.is_file():
        raise ConfigError(f"{path}: tournament.match_active names {name!r}, but {ref} does not exist")
    if tournament_directives(_read(ref), ref).get("match_active"):
        raise ConfigError(f"{path}: match_active reference {name!r} must not itself use match_active")
    return ref


def load_config(path: str | Path) -> M63Config:
    """Load a YAML/JSON config as a strict override of the reference defaults.

    A top-level ``extends: other.yaml`` key (relative to the file) is applied first (an ``extends`` cycle is a
    :class:`ConfigError`). A top-level ``scale:`` section multiplies values of that parent (:func:`apply_scale`)
    before the file's explicit keys are merged.
    A top-level ``tournament:`` mapping holds proxy-tournament directives (``train/tournament.py``, e.g.
    ``match_active``): it is validated (:func:`tournament_directives`) and otherwise ignored here.
    """
    return _load_config(Path(path), ())


def _load_config(path: Path, chain: tuple[Path, ...]) -> M63Config:
    """:func:`load_config` with the files already on the ``extends`` chain, so a cycle is a ConfigError."""
    key = path.resolve()
    if key in chain:
        raise ConfigError(f"{path}: extends cycle: " + " -> ".join(str(p) for p in (*chain, key)))
    data = _read(path)
    base: dict[str, Any] = {}
    tournament_directives(data, path)
    data.pop("tournament", None)
    parent = data.pop("extends", None)
    if parent is not None:
        base = _load_config(path.parent / parent, (*chain, key)).to_dict()
    if "scale" in data:
        return from_dict(merge_overrides(base or from_dict({}).to_dict(), data, where=f"{path.name}: scale"))
    return from_dict(_deep_merge(base, data))


def apply_scale(base: dict, scale: Any, where: str = "scale") -> dict:
    """Multiply numeric keys of the config dict ``base`` by ``scale`` (``{section: {key: factor}}``).

    A config file's ``scale:`` section makes values relative to the config it extends (or to the reference
    defaults), so a tournament variant keeps its intended ratios on whatever base it is applied to: e.g.
    ``scale: {moe: {routed_experts: 2, expert_hidden: 0.5}}`` doubles the experts and halves their width.
    Integer keys must stay integers (``33 x 0.5`` is an error, never rounded).
    """
    if not isinstance(scale, Mapping):
        raise ConfigError(f"{where}: expected a mapping of sections to {{key: factor}}")
    out = {k: dict(v) if isinstance(v, dict) else v for k, v in base.items()}
    for sec, keys in scale.items():
        if not isinstance(out.get(sec), dict) or not isinstance(keys, Mapping):
            raise ConfigError(f"{where}.{sec}: not a config section with {{key: factor}} entries")
        for key, f in keys.items():
            if key not in out[sec]:
                raise ConfigError(f"{where}.{sec}.{key}: unknown key")
            v = out[sec][key]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ConfigError(f"{where}.{sec}.{key}: only numeric keys can be scaled")
            if isinstance(f, bool) or not isinstance(f, (int, float)) or not 0 < f < float("inf"):
                raise ConfigError(f"{where}.{sec}.{key}: the factor must be a positive number, got {f!r}")
            new = v * f
            if isinstance(v, int):
                if abs(new - round(new)) > 1e-9 * max(1.0, abs(new)):
                    raise ConfigError(f"{where}.{sec}.{key}: {v} x {f} = {new:g} is not an integer")
                new = int(round(new))
            out[sec][key] = new
    return out


def merge_overrides(base: dict, data: Mapping[str, Any], where: str = "scale") -> dict:
    """Apply a config file's body (``extends`` already removed) to the config dict ``base``.

    Its ``scale:`` section multiplies ``base``'s values first (:func:`apply_scale`), then the explicit keys are
    merged on top. A key may be scaled or set explicitly, not both.
    """
    body = dict(data)
    scale = body.pop("scale", None)
    if scale is None:
        return _deep_merge(base, body)
    if isinstance(scale, Mapping):
        both = sorted(f"{sec}.{k}" for sec, keys in scale.items() if isinstance(keys, Mapping)
                      for k in keys if isinstance(body.get(sec), Mapping) and k in body[sec])
        if both:
            raise ConfigError(f"{where}: {', '.join(both)} both scaled and set explicitly; use one")
    return _deep_merge(apply_scale(base, scale, where), body)


def _read(path: Path) -> dict[str, Any]:
    text = path.read_text()
    if path.suffix == ".json":
        return json.loads(text)
    import yaml

    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return data


# ------------------------------------------------------------------- validation
def validate(cfg: M63Config) -> None:
    m, g, a, moe, mem = cfg.model, cfg.gdn, cfg.attention, cfg.moe, cfg.memory
    # divisors the rules below use: a zero here is reported, never a ZeroDivisionError
    shape = [msg for bad, msg in (
        (not m.hybrid_pattern, "model.hybrid_pattern must not be empty"),
        (g.heads < 1, "gdn.heads must be >= 1"),
        (a.kv_heads < 1, "attention.kv_heads must be >= 1"),
        (moe.experts_per_node < 1, "moe.experts_per_node must be >= 1"),
    ) if bad]
    if shape:
        raise ConfigError("; ".join(shape))
    errs: list[str] = []
    if any(k not in MIXER_KINDS for k in m.hybrid_pattern):
        errs.append(f"hybrid_pattern entries must be in {MIXER_KINDS}")
    if m.layers % len(m.hybrid_pattern) != 0:
        errs.append("layers must be a multiple of the hybrid pattern length")
    if m.special_tokens >= m.vocab_size:
        errs.append("special_tokens must be smaller than vocab_size")
    if g.value_heads < 0 or (g.value_heads and g.value_heads % g.heads):
        errs.append("gdn.value_heads must be 0 (= heads) or a positive multiple of gdn.heads (grouped value heads)")
    elif g.inner_width != g.num_value_heads * g.value_dim:
        errs.append("gdn.inner_width must equal gdn.heads * gdn.value_dim" if not g.value_heads else
                    "gdn.inner_width must equal gdn.value_heads * gdn.value_dim (the recurrent value width)")
    if g.kda_low_rank < 0:
        errs.append("gdn.kda_low_rank must be >= 0 (0 = key_dim)")
    if not g.kda_decay_lower_bound <= 0 or g.kda_decay_lower_bound != g.kda_decay_lower_bound:
        errs.append("gdn.kda_decay_lower_bound must be <= 0 (0 = unbounded softplus decay; Kimi K3 uses -5)")
    if g.output_gate_activation not in ("silu", "sigmoid"):
        errs.append("gdn.output_gate_activation must be 'silu' or 'sigmoid'")
    if g.decay_gate_dtype != "float32":
        errs.append("gdn.decay_gate_dtype must be float32 (§4: cumulative decay in FP32)")
    if a.query_heads % a.kv_heads != 0:
        errs.append("attention.query_heads must be divisible by kv_heads")
    if a.rotary_dims % 2 or a.rotary_dims > a.head_dim:
        errs.append("attention.rotary_dims must be even and <= head_dim")
    errs += _validate_sparse(a)
    if moe.top_k > moe.routed_experts or moe.top_k < 1:
        errs.append("moe.top_k must be in [1, routed_experts]")
    if moe.router not in ROUTER_KINDS:
        errs.append(f"moe.router must be one of {ROUTER_KINDS}")
    if moe.balance_loss not in ("sequence", "batch"):
        errs.append("moe.balance_loss must be 'sequence' or 'batch'")
    if moe.routed_experts % moe.experts_per_node != 0:
        errs.append("moe.routed_experts must be divisible by experts_per_node")
    if moe.max_nodes_per_token * moe.experts_per_node < moe.top_k:
        errs.append("node-limited routing cannot satisfy top_k")
    if not moe.routed_scaling_factor > 0:
        errs.append("moe.routed_scaling_factor must be > 0")
    if not moe.ffn_clamp >= 0:
        errs.append("moe.ffn_clamp must be >= 0 (0 = off)")
    if moe.token_dropping or cfg.training.token_dropping:
        errs.append("token dropping is forbidden in training and inference (§4, §7)")
    if moe.latent_ratio < 0 or (moe.latent_ratio and m.hidden_size % moe.latent_ratio):
        errs.append("moe.latent_ratio must be 0 (off) or divide hidden_size (latent width = hidden_size / latent_ratio)")
    if moe.latent_norm not in ("none", "rmsnorm"):
        errs.append("moe.latent_norm must be 'none' or 'rmsnorm'")
    elif moe.latent_norm != "none" and moe.latent_ratio == 0:
        errs.append("moe.latent_norm needs moe.latent_ratio > 0 (it normalises the latent expert aggregate)")
    if not 0 <= moe.first_dense_layers < m.layers:
        errs.append(f"moe.first_dense_layers must be in [0, {m.layers - 1}] (at least one MoE layer must remain)")
    if moe.dense_ffn_hidden < 0:
        errs.append("moe.dense_ffn_hidden must be >= 0 (0 = (top_k + shared_experts) * expert_hidden)")
    if m.residual not in RESIDUAL_KINDS:
        errs.append(f"model.residual must be one of {RESIDUAL_KINDS}")
    elif m.residual == BLOCK_ATTNRES and not (1 <= m.residual_blocks <= m.layers and m.layers % m.residual_blocks == 0):
        errs.append(f"model.residual_blocks must divide the {m.layers} layers into equal blocks (block_attnres)")
    elif m.residual in (GATED_RESIDUAL, MHC):
        if m.residual_branches < 2:
            errs.append("model.residual_branches must be >= 2 for gated / mhc residual streams")
        if m.residual == GATED_RESIDUAL and m.residual_rank < 1:
            errs.append("model.residual_rank must be >= 1 (gated residual gate rank)")
        if m.residual == MHC and m.residual_sinkhorn_iters < 1:
            errs.append("model.residual_sinkhorn_iters must be >= 1 (mhc)")
    if m.norm not in ("rmsnorm_pre", "rmsnorm_gated"):
        errs.append("model.norm must be 'rmsnorm_pre' or 'rmsnorm_gated' (GatedNorm)")
    elif m.norm == "rmsnorm_gated" and m.gated_norm_rank < 1:
        errs.append("model.gated_norm_rank must be >= 1")
    if m.trust_conditioning not in TRUST_CONDITIONING:
        errs.append(f"model.trust_conditioning must be one of {TRUST_CONDITIONING}")
    elif m.trust_conditioning == "aside_rotate" and m.hidden_size % 2:
        errs.append("model.trust_conditioning: aside_rotate rotates channel pairs, so hidden_size must be even")
    ng = cfg.ngram
    if ng.enabled:
        if not 1 <= ng.layer <= m.layers:
            errs.append(f"ngram.layer must be in 1..{m.layers}")
        if (not ng.orders or any(isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 8 for n in ng.orders)
                or len(set(ng.orders)) != len(ng.orders)):
            errs.append("ngram.orders must be distinct integer n-gram orders in 1..8")
        if ng.heads_per_order < 1 or ng.head_dim < 1:
            errs.append("ngram.heads_per_order and ngram.head_dim must be >= 1")
        if ng.rows_per_head < 0 or (ng.rows_per_head == 0 and not ng.vocab_multiple > 0):
            errs.append("ngram table size: set rows_per_head > 0, or rows_per_head: 0 with vocab_multiple > 0")
        if ng.conv_kernel < 0:
            errs.append("ngram.conv_kernel must be >= 0 (0 = no convolution)")
    if ng.offload not in ("none", "host"):
        errs.append("ngram.offload must be 'none' or 'host'")
    if mem.enabled:
        kinds = [m.hybrid_pattern[i % len(m.hybrid_pattern)] for i in range(m.layers)]
        for anchor in mem.anchors:
            if not 1 <= anchor <= m.layers:
                errs.append(f"memory anchor {anchor} outside 1..{m.layers}")
            elif kinds[anchor - 1] != GATED_GQA:
                errs.append(f"memory anchor {anchor} is not an attention layer")
        if len(mem.mlp_shape) != 3 or mem.mlp_shape[0] != mem.mlp_shape[2]:
            errs.append("memory.mlp_shape must be [d_mem, d_hidden, d_mem]")
        if mem.decay_target not in ("zero", "init"):
            errs.append("memory.decay_target must be 'zero' or 'init'")
        if mem.untrusted_persistent_writes:
            errs.append("memory.untrusted_persistent_writes must be false (§6 memory governance)")
    if cfg.mtp.enabled and cfg.mtp.mixer != "standard_gqa":
        errs.append("mtp.mixer must be standard_gqa")
    if cfg.mtp.enabled and cfg.mtp.layers < 1:
        errs.append("mtp.layers (trained depth) must be >= 1")
    if cfg.mtp.rotary_dims != -1 and (cfg.mtp.rotary_dims < 0 or cfg.mtp.rotary_dims % 2 or cfg.mtp.rotary_dims > a.head_dim):
        errs.append("mtp.rotary_dims must be -1 (= attention.rotary_dims) or even and <= attention.head_dim")
    elif (cfg.mtp.rotary_dims != -1 and a.sparse.kind == "qsa" and a.sparse.indexer_rope_dims == -1
          and cfg.mtp.rotary_dims > (a.sparse.indexer_head_dim or a.head_dim)):
        errs.append("mtp.rotary_dims must be <= the QSA indexer head dim (the MTP layer's indexer follows its RoPE)")
    if cfg.mtp.enabled and not 0 <= cfg.mtp.draft_tokens <= cfg.mtp.layers:
        errs.append(f"mtp.draft_tokens must be in [0, mtp.layers={cfg.mtp.layers}]: a depth-{cfg.mtp.layers} MTP "
                    "was never trained to draft further (raise mtp.layers, optionally with share_weights)")
    mtp_cfg = cfg.mtp
    if mtp_cfg.adaptive_min_draft < 0:
        errs.append("mtp.adaptive_min_draft must be >= 0")
    if mtp_cfg.adaptive_draft and (not mtp_cfg.enabled or mtp_cfg.draft_tokens < 1):
        errs.append("mtp.adaptive_draft needs an enabled MTP with draft_tokens >= 1 (draft_tokens is the cap)")
    elif mtp_cfg.adaptive_draft and mtp_cfg.adaptive_min_draft > mtp_cfg.draft_tokens:
        errs.append("mtp.adaptive_min_draft must be <= mtp.draft_tokens (the adaptive cap)")
    rt = cfg.runtime
    max_ctx = max(m.context_targets) if m.context_targets else 0
    if rt.compaction_context_tokens < 0:
        errs.append("runtime.compaction_context_tokens must be >= 0 (0 = the largest context target)")
    elif rt.compaction_context_tokens > max_ctx:
        errs.append(f"runtime.compaction_context_tokens={rt.compaction_context_tokens} exceeds the largest context "
                    f"target {max_ctx}: the model refuses streams past it, so compaction must trigger earlier")
    if not 0 < rt.compaction_target_fraction < rt.compaction_trigger_fraction <= 1:
        errs.append("runtime compaction fractions must satisfy 0 < compaction_target_fraction < "
                    "compaction_trigger_fraction <= 1")
    if rt.compaction_tail_events < 0:
        errs.append("runtime.compaction_tail_events must be >= 0")
    if rt.compactor not in ("heuristic", "trained"):
        errs.append("runtime.compactor must be 'heuristic' or 'trained'")
    if rt.reasoning_budget_tokens < 0:
        errs.append("runtime.reasoning_budget_tokens must be >= 0 (0 = no reasoning slot)")
    elif rt.reasoning_budget_tokens > max_ctx // 2:
        errs.append(f"runtime.reasoning_budget_tokens must be <= half the largest context target ({max_ctx // 2})")
    lp = cfg.loop
    if lp.mode not in LOOP_MODES:
        errs.append(f"loop.mode must be one of {LOOP_MODES}")
    elif lp.mode == "always" and not lp.enabled:
        errs.append("loop.mode: always needs loop.enabled: true")
    if not lp.residual_scale > 0:
        errs.append("loop.residual_scale must be > 0")
    elif lp.residual_scale != 1.0 and not (lp.enabled and lp.mode == "always"):
        errs.append("loop.residual_scale only applies to the always-on loop (loop.mode: always); "
                    "an optional loop must run its single pass unscaled")
    if lp.enabled:
        P = len(m.hybrid_pattern)
        if not 1 <= lp.first_layer <= lp.last_layer <= m.layers:
            errs.append(f"loop layers must satisfy 1 <= first_layer <= last_layer <= {m.layers}")
        elif (lp.first_layer - 1) % P or lp.last_layer % P:
            errs.append(f"the loop must cover whole hybrid groups of {P} layers (first_layer = k*{P}+1, last_layer = j*{P})")
        if lp.max_passes < 2:
            errs.append("loop.max_passes must be >= 2 when the loop is enabled")
        probs = lp.train_pass_probabilities
        if lp.mode == "always":
            pass  # every step trains max_passes; the sampling probabilities do not apply
        elif len(probs) != lp.max_passes or any(p < 0 for p in probs) or abs(sum(probs) - 1.0) > 1e-6:
            errs.append("loop.train_pass_probabilities needs one non-negative probability per pass count, summing to 1")
        elif probs[0] <= 0 or probs[-1] <= 0:
            errs.append("train with both 1 pass and max_passes, or the unused count is never learned")
        if not 1 <= lp.default_passes <= lp.max_passes:
            errs.append("loop.default_passes must be in 1..max_passes")
        if mem.enabled and any(lp.first_layer <= a <= lp.last_layer for a in mem.anchors):
            errs.append("memory anchors must lie outside the looped layers (each anchor reads and writes once)")
    elif lp.default_passes != 1:
        errs.append("loop.default_passes must be 1 while the loop is disabled")
    errs += _validate_training(cfg.training)
    mm = cfg.multimodal
    if mm.enabled:
        if not mm.hop_ms > 0 or mm.audio_downsample < 1:
            errs.append("multimodal.hop_ms must be > 0 and multimodal.audio_downsample >= 1")
        else:
            frames_per_sec = 1000.0 / mm.hop_ms
            derived = frames_per_sec / mm.audio_downsample
            if abs(derived - mm.audio_tokens_per_second) > 1e-6:
                errs.append(f"audio_tokens_per_second {mm.audio_tokens_per_second} != derived {derived}")
        if mm.audio_downsample & (mm.audio_downsample - 1):
            errs.append("audio_downsample must be a power of two")
        if mm.timestamp_mode not in ("embedding", "text"):
            errs.append("multimodal.timestamp_mode must be 'embedding' or 'text'")
        if mm.audio_attention not in ("chunk", "causal"):
            errs.append("multimodal.audio_attention must be 'chunk' or 'causal'")
        if mm.av_chunk_ms < 0:
            errs.append("multimodal.av_chunk_ms must be >= 0 (0 = the audio encoder chunk)")
        elif mm.av_chunk_ms and mm.audio_attention == "chunk":
            if mm.audio_chunk_tokens < 1 or not mm.audio_tokens_per_second > 0:
                errs.append("multimodal.av_chunk_ms with chunked audio attention needs audio_chunk_tokens >= 1 and "
                            "audio_tokens_per_second > 0")
            else:
                chunk_ms = mm.audio_chunk_tokens / mm.audio_tokens_per_second * 1000.0
                ratio = mm.av_chunk_ms / chunk_ms
                if abs(ratio - round(ratio)) > 1e-6 or round(ratio) < 1:
                    errs.append(f"multimodal.av_chunk_ms={mm.av_chunk_ms} is not a multiple of the {chunk_ms:g} ms audio "
                                "chunk: chunked audio attention would see later windows; set audio_attention: causal")
        errs.extend(_validate_multimodal_research(mm))
    if errs:
        raise ConfigError("; ".join(errs))


OPTIMIZERS = ("adamw", "muon")
SCHEDULES = ("warmup_stable_decay", "cosine")  # cosine: the control arm of docs/RESEARCH_2026-12.md §5
DECAY_SHAPES = ("linear", "minus_sqrt")


def _validate_training(t: TrainingConfig) -> list[str]:
    errs = []
    if t.optimizer not in OPTIMIZERS:
        errs.append(f"training.optimizer must be one of {OPTIMIZERS}")
    if t.schedule not in SCHEDULES:
        errs.append(f"training.schedule must be one of {SCHEDULES}")
    if t.decay_shape not in DECAY_SHAPES:
        errs.append(f"training.decay_shape must be one of {DECAY_SHAPES}")
    if not 0.0 <= t.decay_fraction <= 1.0:
        errs.append("training.decay_fraction must be in [0, 1]")
    if not 0.0 < t.peak_lr < math.inf:
        errs.append("training.peak_lr must be a positive finite number")
    if not 0.0 <= t.min_lr_ratio <= 1.0:
        errs.append("training.min_lr_ratio must be in [0, 1] (the floor is min_lr_ratio x peak_lr)")
    if len(t.betas) != 2 or any(isinstance(b, bool) or not isinstance(b, (int, float)) or not 0.0 <= b < 1.0
                                for b in t.betas):
        errs.append("training.betas must be two numbers in [0, 1)")
    if not 0.0 < t.eps < math.inf:
        errs.append("training.eps must be > 0")
    if not t.weight_decay >= 0.0:
        errs.append("training.weight_decay must be >= 0")
    if not t.clip_grad_norm > 0.0:  # clip_grad_norm_ with max_norm 0 zeroes every gradient; .inf never clips
        errs.append("training.clip_grad_norm must be > 0 (.inf disables clipping)")
    if t.seq_len < 1:
        errs.append("training.seq_len must be >= 1")
    if t.global_batch_tokens < 1 or t.batch_ramp_start_tokens < 1:
        errs.append("training.global_batch_tokens and batch_ramp_start_tokens must be >= 1")
    if t.warmup_positions < 0 or t.batch_ramp_positions < 0:
        errs.append("training.warmup_positions and batch_ramp_positions must be >= 0")
    lambdas = ("lambda_ctc", "lambda_align", "lambda_time", "lambda_balance", "lambda_mtp", "lambda_memory")
    negative = [k for k in lambdas if not 0.0 <= getattr(t, k) < math.inf]
    if negative:
        errs.append(f"training loss weights must be finite and >= 0: {', '.join(negative)}")
    mu = t.muon
    if not 0.0 <= mu.momentum < 1.0:
        errs.append("training.muon.momentum must be in [0, 1)")
    if mu.ns_steps < 1:
        errs.append("training.muon.ns_steps must be >= 1")
    if not 0 <= mu.ns_stabilize_steps <= mu.ns_steps:
        errs.append("training.muon.ns_stabilize_steps must be in [0, ns_steps]")
    if not mu.update_rms > 0:
        errs.append("training.muon.update_rms must be > 0 (the RMS each orthogonalised update is scaled to)")
    return errs


def _validate_multimodal_research(mm: MultimodalConfig) -> list[str]:
    """Rules for the December 2026 encoder and timestamp options (tubelets, stamps, AuT, freezing)."""
    errs: list[str] = []
    if not 1 <= mm.temporal_patch_size <= 8:
        errs.append("multimodal.temporal_patch_size must be in 1..8 (1 = per-frame patches, 2 = tubelets of two frames)")
    if mm.timestamp_format not in ("plain", "decimal_s"):
        errs.append("multimodal.timestamp_format must be 'plain' or 'decimal_s'")
    if mm.timestamp_every not in ("window", "frame_group"):
        errs.append("multimodal.timestamp_every must be 'window' or 'frame_group'")
    iv = mm.audio_timestamp_interval_ms
    if iv and (len(iv) != 2 or any(isinstance(v, bool) or not isinstance(v, int) for v in iv) or not 0 < iv[0] <= iv[1]):
        errs.append("multimodal.audio_timestamp_interval_ms must be [] or [lo, hi] integers with 0 < lo <= hi")
    text_only = {"timestamp_format": mm.timestamp_format != "plain", "timestamp_every": mm.timestamp_every != "window",
                 "audio_timestamp_interval_ms": bool(iv)}
    for key, used in text_only.items():
        if used and mm.timestamp_mode != "text":
            errs.append(f"multimodal.{key} applies to text timestamps only: set timestamp_mode: text")
    if mm.audio_frontend not in ("conv1d", "conv2d"):
        errs.append("multimodal.audio_frontend must be 'conv1d' or 'conv2d'")
    elif mm.audio_frontend == "conv2d" and mm.audio_downsample not in (8, 16):
        errs.append("multimodal.audio_frontend: conv2d downsamples 8x (12.5 Hz) plus an optional learned 2x pool: "
                    "audio_downsample must be 8 or 16")
    if mm.audio_frontend_channels < 1:
        errs.append("multimodal.audio_frontend_channels must be >= 1")
    if mm.audio_init not in ("none", "aut"):
        errs.append("multimodal.audio_init must be 'none' or 'aut'")
    elif mm.audio_init == "aut" and mm.audio_frontend != "conv2d":
        errs.append("multimodal.audio_init: aut needs audio_frontend: conv2d (the AuT front end is a Conv2d stack)")
    if mm.encoder_freeze_positions < 0 or mm.audio_encoder_freeze_from_positions < 0:
        errs.append("multimodal.encoder_freeze_positions and audio_encoder_freeze_from_positions must be >= 0")
    elif 0 < mm.audio_encoder_freeze_from_positions <= mm.encoder_freeze_positions:
        # necessary, not sufficient: the early freeze ends at the run's first media position + encoder_freeze_positions,
        # which only the trainer knows (train.encoder_schedule.EncoderSchedule checks that absolute bound)
        errs.append("multimodal.audio_encoder_freeze_from_positions must come after encoder_freeze_positions")
    if not mm.encoder_lr_mult > 0:
        errs.append("multimodal.encoder_lr_mult must be > 0")
    if not 0 < mm.encoder_layer_decay <= 1:
        errs.append("multimodal.encoder_layer_decay must be in (0, 1]")
    if mm.encoder_schedule_audio not in ("auto", "on", "off"):
        errs.append("multimodal.encoder_schedule_audio must be 'auto' (only a pretrained audio tower, audio_init != none, "
                    "is frozen and LR-scaled), 'on' or 'off'")
    return errs


def _validate_sparse(a: AttentionConfig) -> list[str]:
    sp, errs = a.sparse, []
    if sp.kind not in ("dense", "qsa"):
        errs.append("attention.sparse.kind must be 'dense' or 'qsa'")
    if sp.phase not in ("warmup", "sparse"):
        errs.append("attention.sparse.phase must be 'warmup' (dense output, indexer distillation) or 'sparse'")
    if sp.compress_ratio < 1:
        errs.append("attention.sparse.compress_ratio must be >= 1")
    elif sp.budget_tokens < sp.compress_ratio or sp.budget_tokens % sp.compress_ratio:
        errs.append("attention.sparse.budget_tokens must be a positive multiple of compress_ratio (whole blocks)")
    if sp.local_window < sp.compress_ratio:
        errs.append("attention.sparse.local_window must be >= compress_ratio (it covers the incomplete tail block)")
    if sp.indexer_heads < 1:
        errs.append("attention.sparse.indexer_heads must be >= 1")
    if sp.indexer_head_dim < 0:
        errs.append("attention.sparse.indexer_head_dim must be >= 0 (0 = attention.head_dim)")
    di = sp.indexer_head_dim or a.head_dim
    rope = a.rotary_dims if sp.indexer_rope_dims == -1 else sp.indexer_rope_dims
    if sp.indexer_rope_dims < -1 or rope % 2 or rope > di:
        errs.append("attention.sparse.indexer_rope_dims must be -1 (= rotary_dims) or even and <= the indexer head dim")
    if not sp.indexer_loss_weight >= 0:
        errs.append("attention.sparse.indexer_loss_weight must be >= 0")
    return errs


# ---------------------------------------------------------------------- presets
def reference() -> M63Config:
    """The full reference configuration: the blueprint with DeepSeek-V4.1-style MoE (about 64.4B resident)."""
    return M63Config()


#: The blueprint's MoE, which decision 24 replaced: 64 x 1536 top-2 + 1 shared on 8 nodes with at most 2 per token,
#: DeepSeek-V3 sigmoid routing, unscaled weights, a batch-wide balance loss, one bias, no SwiGLU clamp.
BLUEPRINT_MOE: Mapping[str, Any] = {
    "routed_experts": 64, "top_k": 2, "expert_hidden": 1536, "experts_per_node": 8, "max_nodes_per_token": 2,
    "router": SIGMOID_ROUTER, "routed_scaling_factor": 1.0, "balance_loss": "batch", "modality_bias": False,
    "ffn_clamp": 0.0,
}


def blueprint() -> M63Config:
    """The blueprint's own 62.48B-resident configuration (its MoE, :data:`BLUEPRINT_MOE`); everything else as
    :func:`reference`."""
    return reference().replace(moe=dict(BLUEPRINT_MOE))


def tiny(**sections: Mapping[str, Any]) -> M63Config:
    """A CPU-sized configuration that preserves every structural feature.

    8 layers (two hybrid groups), memory anchors on both attention layers,
    small MoE with node-limited routing, small encoders.
    """
    base = {
        "model": {
            "hidden_size": 64,
            "layers": 8,
            "vocab_size": 512,
            "special_tokens": 64,
            "context_targets": [1024, 2048],
        },
        "gdn": {"heads": 2, "key_dim": 16, "value_dim": 16, "inner_width": 32, "train_chunk": 8},
        "attention": {"query_heads": 4, "kv_heads": 2, "head_dim": 16, "rotary_dims": 8, "rope_theta": 10000.0},
        "moe": {"routed_experts": 8, "top_k": 2, "expert_hidden": 32, "experts_per_node": 2, "max_nodes_per_token": 4},
        "memory": {"anchors": [4, 8], "read_tokens_per_anchor": 4, "update_segment_tokens": 16, "mlp_shape": [16, 32, 16]},
        "mtp": {"dense_ffn_hidden": 96},
        "multimodal": {
            "vision_layers": 2,
            "vision_width": 32,
            "vision_heads": 2,
            "patch_size": 4,
            "max_patch_grid": 8,
            "resampler_max_queries": 16,
            "temporal_layers": 1,
            "max_frames": 32,
            "audio_layers": 2,
            "audio_width": 32,
            "audio_heads": 2,
            "mel_bins": 16,
            "audio_chunk_tokens": 4,
        },
        "training": {"seq_len": 64, "global_batch_tokens": 512, "batch_ramp_start_tokens": 512,
                     "warmup_positions": 2048, "batch_ramp_positions": 1, "peak_lr": 3e-3},
        "runtime": {"kv_block_tokens": 8},
    }
    return from_dict(_deep_merge(base, sections))
