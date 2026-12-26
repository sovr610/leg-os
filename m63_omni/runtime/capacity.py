"""Capacity planning arithmetic (blueprint §4, §14).

Every number here is *derived from configuration*, never a benchmark. Two
levels are provided:

* the blueprint's own arithmetic (:func:`training_flops`, the default
  :func:`session_footprint`), kept so the §4/§14 tables stay reproducible; and
* the corrected estimates from ``docs/IMPROVEMENTS.md`` §9:
  :func:`training_compute` adds the MTP, attention, recurrent-mixer, and
  encoder terms that ``6·N·D`` omits and pairs them with named hardware
  throughput profiles (which already include utilisation losses, so no extra
  allowance is stacked on top); :func:`session_footprint` takes separate KV,
  recurrent-state, and memory dtypes and can add MTP KV, recurrent-state
  checkpoints, and page padding.

Production capacity planning must still add multimodal caches, fragmentation,
and activations, and must be measured (§14).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from ..config import GATED_GQA, RECURRENT_KINDS, M63Config

GiB = 1024**3
MiB = 1024**2
DTYPE_BYTES = {"float32": 4, "bfloat16": 2, "float16": 2, "fp8": 1, "int4": 0.5,
               # block-scaled FP4 with scales included: NVFP4 = E2M1 + one E4M3 scale per 16 elements (4.5 bits);
               # MXFP4 = E2M1 + one E8M0 scale per 32 (4.25 bits). NVFP4's FP32 per-tensor scale is counted separately.
               "nvfp4": 4.5 / 8, "mxfp4": 4.25 / 8}


def _passes(cfg: M63Config, loop_passes: Optional[int]) -> int:
    """``loop_passes`` or, when None, 1 (``max_passes`` for the always-on loop, which never runs fewer)."""
    if loop_passes is not None:
        return loop_passes
    return cfg.loop.max_passes if cfg.loop_always else 1


def kv_bytes_per_token(cfg: M63Config, dtype_bytes: float = 2, loop_passes: Optional[int] = None) -> float:
    """GQA KV bytes per token: layers x (K and V) x kv_heads x head_dim x bytes (48 KiB in the reference).

    With ``loop_passes`` > 1 every pass over the looped block keeps its own KV.
    """
    n_attn = sum(k == GATED_GQA for k in cfg.execution_kinds(_passes(cfg, loop_passes)))
    a = cfg.attention
    return n_attn * 2 * a.kv_heads * a.head_dim * dtype_bytes


def kv_bytes(cfg: M63Config, tokens: int, dtype_bytes: float = 2, loop_passes: Optional[int] = None) -> float:
    return kv_bytes_per_token(cfg, dtype_bytes, loop_passes) * tokens


def sparse_kv_tokens_read(cfg: M63Config, context_tokens: int) -> int:
    """KV tokens one decode step reads per global layer: all of them when dense, else at most
    ``budget_tokens + local_window`` under QSA (``attention.sparse``; a document starting mid-block adds up to
    ``compress_ratio - 1`` leading tokens). The warm-up phase still attends densely."""
    sp = cfg.attention.sparse
    if sp.kind != "qsa" or sp.phase == "warmup":
        return context_tokens
    return min(context_tokens, sp.budget_tokens + sp.local_window)


def indexer_key_bytes_per_token(cfg: M63Config, dtype_bytes: float = 1, loop_passes: Optional[int] = None,
                                include_mtp: bool = False) -> float:
    """QSA indexer cache per token: one pooled ``indexer_head_dim`` key per ``compress_ratio`` tokens per global layer.

    This is the serving layout (one key per complete block; the at most ``r - 1`` per-token keys of the open block
    are ignored). The reference cache keeps per-token keys and pools on the fly. ``include_mtp`` adds the MTP
    attention layer(s), which are sparse too. 0 for dense attention.
    """
    a = cfg.attention
    if a.sparse.kind != "qsa":
        return 0.0
    n_attn = sum(k == GATED_GQA for k in cfg.execution_kinds(_passes(cfg, loop_passes)))
    if include_mtp and cfg.mtp.enabled:
        n_attn += cfg.mtp.layers
    return n_attn * (a.sparse.indexer_head_dim or a.head_dim) * dtype_bytes / a.sparse.compress_ratio


def decode_kv_bytes_read(cfg: M63Config, context_tokens: int, kv_dtype_bytes: float = 2, indexer_dtype_bytes: float = 1,
                         loop_passes: Optional[int] = None) -> float:
    """Attention bytes one decode step reads per sequence: the attended K/V of every global layer plus, under QSA,
    every pooled indexer key (``docs/RESEARCH_2026-12.md`` §4.3: 3 GiB dense at 128K with 4 KV heads in BF16).

    The MTP layer(s) and memory read tokens are not included (the MTP layer reads the same budget when drafting).
    Bandwidth, not capacity: QSA leaves the stored KV unchanged.
    """
    a = cfg.attention
    n_attn = sum(k == GATED_GQA for k in cfg.execution_kinds(_passes(cfg, loop_passes)))
    kv = n_attn * sparse_kv_tokens_read(cfg, context_tokens) * 2 * a.kv_heads * a.head_dim * kv_dtype_bytes
    if a.sparse.kind != "qsa":
        return kv
    blocks = context_tokens // a.sparse.compress_ratio
    return kv + n_attn * blocks * (a.sparse.indexer_head_dim or a.head_dim) * indexer_dtype_bytes


def full_attention_kv_bytes_per_token(cfg: M63Config, dtype_bytes: float = 2) -> float:
    """Matched control: every layer is GQA with the same shape (4x the hybrid's KV)."""
    a = cfg.attention
    return cfg.model.layers * 2 * a.kv_heads * a.head_dim * dtype_bytes


def mtp_kv_bytes_per_token(cfg: M63Config, dtype_bytes: float = 2) -> float:
    """KV of the MTP attention layer(s), kept per session when drafting with an incremental MTP cache."""
    if not cfg.mtp.enabled:
        return 0
    a = cfg.attention
    return cfg.mtp.layers * 2 * a.kv_heads * a.head_dim * dtype_bytes


def gdn_state_bytes(cfg: M63Config, dtype_bytes: float = 2, include_conv: bool = False,
                    loop_passes: Optional[int] = None) -> float:
    """Recurrent (GDN and KDA) state per session (18 MiB at BF16 in the reference), per loop pass.

    One ``[key_dim, value_dim]`` matrix per *value* head: ``gdn.value_heads: 32`` doubles it (36 MiB at BF16).
    """
    n_gdn = sum(k in RECURRENT_KINDS for k in cfg.execution_kinds(_passes(cfg, loop_passes)))
    g = cfg.gdn
    b = n_gdn * g.num_value_heads * g.key_dim * g.value_dim * dtype_bytes
    if include_conv:
        b += n_gdn * (2 * g.heads * g.key_dim + g.inner_width) * (g.conv_kernel - 1) * dtype_bytes
    return b


def memory_state_bytes(cfg: M63Config, dtype_bytes: float = 2) -> float:
    """Neural-memory weights + momentum per session (~3 MiB at BF16 in the reference)."""
    if not cfg.memory.enabled:
        return 0
    d, h, _ = cfg.memory.mlp_shape
    return len(cfg.memory.anchors) * 2 * (2 * d * h) * dtype_bytes


def ngram_state_bytes(cfg: M63Config, dtype_bytes: float = 2) -> float:
    """Per-session n-gram embedding state: ``max_order - 1`` token IDs (int64) + the dilated conv history."""
    ng = cfg.ngram
    if not ng.enabled:
        return 0
    conv = cfg.model.hidden_size * (ng.conv_kernel - 1) * max(ng.orders) * dtype_bytes if ng.conv_kernel > 1 else 0
    return (max(ng.orders) - 1) * 8 + conv


def host_offloaded_params(cfg: M63Config) -> int:
    """Parameters served from host DRAM instead of GPU memory (the n-gram tables with ``ngram.offload: host``)."""
    if not (cfg.ngram.enabled and cfg.ngram.offload == "host"):
        return 0
    from ..model.ngram import table_parameters

    return table_parameters(cfg)


def residual_stream_bytes_per_token(cfg: M63Config, dtype_bytes: float = 2, loop_passes: Optional[int] = None) -> float:
    """Residual-state activations one position carries between sublayers (no cache; decode scratch and
    per-layer training activations). Pre-norm: one d-vector; Block AttnRes: up to the embedding, every completed
    block and the partial sum, counted from the execution schedule: ``residual_blocks + 1`` without a loop (72 KiB
    at the reference width with 8 blocks), and each restart of the looped block closes another block
    (``loop_passes`` as in :func:`kv_bytes_per_token`); gated / mhc: ``residual_branches`` streams, which is also
    the factor on residual memory traffic."""
    m = cfg.model
    if m.residual == "block_attnres":  # ResidualStream.before_layer closes a block at a boundary or a schedule jump
        per_block = m.layers // m.residual_blocks
        s = cfg.loop_schedule(_passes(cfg, loop_passes))
        n = 2 + sum(1 for prev, i in zip(s, s[1:]) if i % per_block == 0 or i != prev + 1)
    else:
        n = 1 if m.residual == "prenorm" else m.residual_branches
    return n * m.hidden_size * dtype_bytes


def weight_bytes(total_params: float, dtype: str) -> float:
    return total_params * DTYPE_BYTES[dtype]


@dataclass
class SessionFootprint:
    context_tokens: int
    kv: float
    gdn: float  # recurrent (GDN/KDA) state, plus conv state when requested
    memory: float
    mtp_kv: float = 0.0
    checkpoints: float = 0.0  # recurrent-state snapshots for prefix reuse and branches
    indexer: float = 0.0  # QSA pooled indexer keys, MTP layers included with include_mtp (0 for dense attention)
    ngram: float = 0.0  # n-gram embedding token + convolution history (ngram.enabled)

    @property
    def total(self) -> float:
        return self.kv + self.gdn + self.memory + self.mtp_kv + self.checkpoints + self.indexer + self.ngram


def session_footprint(
    cfg: M63Config,
    context_tokens: int,
    dtype_bytes: float = 2,
    *,
    kv_dtype_bytes: Optional[float] = None,
    state_dtype_bytes: Optional[float] = None,
    memory_dtype_bytes: Optional[float] = None,
    include_conv: bool = False,
    include_mtp: bool = False,
    state_checkpoints: int = 0,
    page_tokens: int = 0,
    loop_passes: Optional[int] = None,
) -> SessionFootprint:
    """Per-session bytes. With only ``dtype_bytes`` this is the blueprint's lower bound (KV + state + memory).

    The keyword arguments give the serving view: KV may be FP8 while recurrent
    and memory state stay at >= 2 bytes (no engine stores them in FP8),
    ``include_mtp`` adds the MTP layers' KV, ``state_checkpoints`` adds that many
    recurrent-state snapshots (prefix-cache alignment points, branch heads), and
    ``page_tokens`` rounds the KV up to whole pages. ``loop_passes`` counts each
    pass over the looped block as its own KV and recurrent state.
    """
    kv_b = dtype_bytes if kv_dtype_bytes is None else kv_dtype_bytes
    st_b = dtype_bytes if state_dtype_bytes is None else state_dtype_bytes
    mem_b = dtype_bytes if memory_dtype_bytes is None else memory_dtype_bytes
    explicit_state = state_dtype_bytes is not None or memory_dtype_bytes is not None
    if explicit_state and min(st_b, mem_b) < 2:
        raise ValueError("recurrent and memory state need >= 2 bytes per element (no FP8 state in any engine)")
    tokens = -(-context_tokens // page_tokens) * page_tokens if page_tokens else context_tokens
    state = gdn_state_bytes(cfg, st_b, include_conv=include_conv, loop_passes=loop_passes)
    return SessionFootprint(
        context_tokens,
        kv=kv_bytes(cfg, tokens, kv_b, loop_passes),
        gdn=state,
        memory=memory_state_bytes(cfg, mem_b),
        mtp_kv=mtp_kv_bytes_per_token(cfg, kv_b) * tokens if include_mtp else 0.0,
        checkpoints=state_checkpoints * gdn_state_bytes(cfg, st_b, include_conv=True, loop_passes=loop_passes),
        indexer=indexer_key_bytes_per_token(cfg, kv_b, loop_passes, include_mtp=include_mtp) * tokens,
        ngram=ngram_state_bytes(cfg, st_b),
    )


def serving_footprint(cfg: M63Config, context_tokens: int, *, kv_dtype: str = "fp8", state_dtype: str = "float32",
                      checkpoint_every: int = 8192, loop_passes: Optional[int] = None) -> SessionFootprint:
    """The serving view: FP8 KV, FP32 recurrent and memory state, MTP KV, periodic state checkpoints.

    State defaults to FP32 (``docs/RESEARCH_2026-12.md`` §11): storing a hybrid's recurrent state in FP16 left
    accuracy flat but made Nemotron 3 Super's outputs 37-40% longer, and BF16 has fewer mantissa bits than
    FP16; SGLang also defaults GDN/KDA state to FP32. Pass ``state_dtype="bfloat16"`` only for an engine
    configuration that has passed an output-length (verbosity) gate.
    """
    return session_footprint(
        cfg, context_tokens, kv_dtype_bytes=DTYPE_BYTES[kv_dtype], state_dtype_bytes=DTYPE_BYTES[state_dtype],
        memory_dtype_bytes=DTYPE_BYTES[state_dtype], include_conv=True, include_mtp=True,
        state_checkpoints=context_tokens // checkpoint_every if checkpoint_every else 0,
        page_tokens=cfg.runtime.kv_block_tokens, loop_passes=loop_passes,
    )


def quantized_weight_bytes(cfg: M63Config, manifest=None, *, expert_dtype: str = "nvfp4", dtype: str = "bfloat16",
                           router_dtype: str = "float32") -> dict[str, float]:
    """Serving weight bytes with the routed experts in ``expert_dtype`` (``docs/RESEARCH_2026-12.md`` §11).

    The research's PTQ recipe puts routed experts in NVFP4 and keeps the router in FP32 and attention,
    recurrent mixers, shared experts, embeddings, the LM head and MTP in higher precision (``dtype``). NVFP4
    adds one FP32 scale per expert matrix. Returns the GPU bytes per part, the total, and the saving against
    storing them in ``dtype``; n-gram tables served from host DRAM (``ngram.offload: host``) are reported
    apart as ``host_dram``. Activations, KV and recurrent state are not weights (see
    :func:`serving_footprint`). The PTQ itself is simulated in :mod:`m63_omni.kernels.nvfp4`.
    """
    from ..model.manifest import build_manifest

    m = manifest if manifest is not None else build_manifest(cfg)
    n_moe, E = len(cfg.moe_layer_indices()), cfg.moe.routed_experts  # first_dense_layers have no experts or router
    routed = m.resident["routed_experts"]
    routers = n_moe * E * cfg.model.hidden_size  # the manifest folds routers into "routers_memory"
    host = host_offloaded_params(cfg)  # n-gram tables in host DRAM: not GPU weights, not quantized
    other = m.total - routed - routers - host
    tensor_scales = 4 * 3 * n_moe * E if expert_dtype == "nvfp4" else 0  # one FP32 scale per gate/up/down matrix
    parts = {"routed_experts": routed * DTYPE_BYTES[expert_dtype] + tensor_scales,
             "routers": routers * DTYPE_BYTES[router_dtype], "other": other * DTYPE_BYTES[dtype]}
    total = sum(parts.values())
    out = {**parts, "total": total, "saving": (m.total - host) * DTYPE_BYTES[dtype] - total}
    if host:
        out["host_dram"] = host * DTYPE_BYTES[dtype]
    return out


def sessions_per_deployment(
    cfg: M63Config, total_params: float, gpus: int, gpu_bytes: float, context_tokens: int,
    weight_dtype: str = "bfloat16", reserve_fraction: float = 0.2, footprint: Optional[SessionFootprint] = None,
    weights: Optional[float] = None,
) -> int:
    """Upper bound on concurrent full-context sessions after weights and a scratch reserve.

    Uses the blueprint lower-bound footprint unless ``footprint`` is given (e.g.
    :func:`serving_footprint`). ``weights`` overrides the GPU weight bytes (e.g. the ``total`` of
    :func:`quantized_weight_bytes` for NVFP4 experts). N-gram tables served from host DRAM
    (``ngram.offload: host``) do not count against GPU memory. Ignores encoder buffers, activations, and
    fragmentation; real capacity must be measured (§14).
    """
    w = weight_bytes(total_params - host_offloaded_params(cfg), weight_dtype) if weights is None else weights
    usable = gpus * gpu_bytes * (1 - reserve_fraction) - w
    if usable <= 0:
        return 0
    per = footprint if footprint is not None else session_footprint(cfg, context_tokens)
    return int(usable // per.total)


def training_flops(active_params: float, positions: float, overhead: float = 0.30) -> tuple[float, float]:
    """The blueprint's §14 estimate: dense 6·N·D and the version with a fractional overhead allowance.

    Kept to reproduce the blueprint table. It omits MTP and attention compute
    and, combined with a *sustained* throughput, double-counts inefficiency;
    prefer :func:`training_compute` with a :data:`HARDWARE` profile.
    """
    base = 6.0 * active_params * positions
    return base, base * (1.0 + overhead)


def training_days(flops: float, gpus: int, sustained_tflops_per_gpu: float) -> float:
    """Idealised wall-clock days at a *sustained effective* per-GPU throughput."""
    return flops / (gpus * sustained_tflops_per_gpu * 1e12) / 86400.0


#: Sustained *effective* dense TFLOP/s per GPU for a ~5B-active MoE at this shape,
#: as (low, typical, high). Planning assumptions from docs/IMPROVEMENTS.md §2
#: (public Megatron-style MoE throughput tables), not measurements of this code.
#: They already include utilisation losses: do not add an overhead allowance on top.
HARDWARE: dict[str, tuple[float, float, float]] = {
    "h100_bf16": (150.0, 180.0, 210.0),
    "h100_fp8": (220.0, 250.0, 280.0),
    "b200_bf16": (300.0, 350.0, 400.0),
    "b200_mxfp8": (420.0, 480.0, 540.0),
}


@dataclass
class TrainingCompute:
    """Training FLOPs by term. Every term is 6 x (forward multiply-adds) per position unless noted."""

    positions: float
    backbone: float  # 6 · active parameters (incl. the tied head) · positions
    mtp: float  # MTP depth(s): module + tied head per depth
    attention: float  # causal score/value products of every GQA layer (backbone + MTP) at the stage's packed length
    recurrent: float  # chunked GDN/KDA intra-chunk and state terms (not in the parameter count)
    encoders: float  # vision tower over patches (assumption-driven; 0 when frozen and cached)

    @property
    def total(self) -> float:
        return self.backbone + self.mtp + self.attention + self.recurrent + self.encoders

    @property
    def overhead_vs_6nd(self) -> float:
        """Fraction the omitted terms add on top of 6·N·D."""
        return self.total / self.backbone - 1.0

    def days(self, gpus: int, hardware: str = "h100_bf16", which: int = 1) -> float:
        """Wall-clock days on ``gpus`` GPUs at the low (0), typical (1), or high (2) profile throughput."""
        return training_days(self.total, gpus, HARDWARE[hardware][which])

    def gpu_hours(self, hardware: str = "h100_bf16", which: int = 1) -> float:
        return self.total / (HARDWARE[hardware][which] * 1e12) / 3600.0

    def to_dict(self) -> dict[str, float]:
        return {"positions": self.positions, "backbone_6ND": self.backbone, "mtp": self.mtp,
                "attention": self.attention, "recurrent": self.recurrent, "encoders": self.encoders,
                "total": self.total, "overhead_vs_6ND": self.overhead_vs_6nd}


def _visual_fraction(sp) -> float:
    """Visual-position fraction of a mixture in percent (keys ``data.mixture.MIXTURE_KEYS``): image + video + half
    of synchronized-AV positions. Indexed, so a renamed key raises instead of counting 0."""
    return (sp["image"] + sp["video"] + 0.5 * sp["av_sync"]) / 100.0


def _stage_rows(stages: Optional[Sequence]) -> list[tuple[float, float, float]]:
    """(positions, mean packed length, visual-position fraction) per curriculum stage."""
    if stages is None:
        from ..data.mixture import STAGES

        stages = STAGES
    rows = []
    for st in stages:
        visual = _visual_fraction(st.effective_percent)  # includes any text-only warm-up
        rows.append((float(st.positions), (st.seq_len_start + st.seq_len_end) / 2.0, visual))
    return rows


def _visual_segments(stages: Optional[Sequence]) -> list[tuple[float, float]]:
    """(positions, visual-position fraction) in curriculum order, each stage's warm-up as its own segment."""
    if stages is None:
        from ..data.mixture import STAGES

        stages = STAGES
    out: list[tuple[float, float]] = []
    for st in stages:
        warm = min(getattr(st, "warmup_positions", 0), st.positions)
        if warm:
            out.append((float(warm), _visual_fraction(st.warmup_percent)))
            out.append((float(st.positions - warm), _visual_fraction(st.sampling_percent)))
        else:
            out.append((float(st.positions), _visual_fraction(st.effective_percent)))
    return out


def training_compute(
    cfg: M63Config,
    stages: Optional[Sequence] = None,
    *,
    manifest=None,
    patches_per_visual_position: float = 4.0,
    encoders_trainable: bool = True,
) -> TrainingCompute:
    """Corrected training-compute estimate for the curriculum ``stages`` (default: the §8 Stage A–D table).

    * backbone: ``6 · N_active · D`` with the tied head included (the head runs on every position), plus the
      looped layers once more per expected extra pass (``loop.train_pass_probabilities``);
    * MTP: each depth runs its module and the tied head on every position (weights may be shared, compute is not);
    * attention: ``6 · n_ctx · d_q`` per GQA layer per position (Kaplan et al.'s causal term, x3 for training),
      with ``n_ctx`` the stage's mean packed length — an upper bound when document masking skips blocks;
    * recurrent: per GDN/KDA layer ``6 · H_v · (2·C·d_k + 3·d_k·d_v)`` (intra-chunk scores plus state reads/writes,
      per value head: an upper bound for grouped value heads, whose raw q·k products are shared within a group);
    * encoders: the vision tower over ``patches_per_visual_position`` patches per visual position, where visual
      positions are image + video + half of synchronized-AV positions; forward-only (2x) when frozen, and for the
      first ``multimodal.encoder_freeze_positions`` positions after the curriculum first samples media (a text-only
      warm-up does not count; ``train.encoder_schedule.first_media_position``) when that schedule is set.
    """
    from ..model.manifest import build_manifest

    m = manifest if manifest is not None else build_manifest(cfg)
    rows = _stage_rows(stages)
    D = sum(r[0] for r in rows)
    extra = cfg.expected_train_passes() - 1.0  # expected additional passes over the looped block per step
    backbone = 6.0 * (m.active_incl_head + extra * m.loop_extra_active(cfg)) * D
    depth = cfg.mtp.layers if cfg.mtp.enabled else 0
    mtp_modules = 1 if cfg.mtp.share_weights else max(depth, 1)
    mtp_per_depth = m.resident["mtp"] / mtp_modules + m.head
    mtp = 6.0 * depth * mtp_per_depth * D
    a, g = cfg.attention, cfg.gdn
    looped = _looped_kinds(cfg)
    n_attn = sum(k == GATED_GQA for k in cfg.layer_kinds()) + extra * looped.count(GATED_GQA) + depth
    n_rec = sum(k in RECURRENT_KINDS for k in cfg.layer_kinds()) + extra * sum(k in RECURRENT_KINDS for k in looped)
    qd = a.query_heads * a.head_dim
    attention = sum(6.0 * n_attn * ctx * qd * pos for pos, ctx, _ in rows)
    recurrent = 6.0 * n_rec * g.num_value_heads * (2 * g.train_chunk * g.key_dim + 3 * g.key_dim * g.value_dim) * D
    encoders = 0.0
    if cfg.multimodal.enabled:
        vision = sum(_numel(shape) for name, shape in m.tensors.items() if name.startswith("multimodal.vision."))
        visual_positions = sum(pos * vis for pos, _, vis in rows)
        encoders = (6.0 if encoders_trainable else 2.0) * vision * patches_per_visual_position * visual_positions
        frozen = cfg.multimodal.encoder_freeze_positions  # the ViT runs forward-only (2x) while frozen
        if encoders_trainable and frozen > 0:
            from ..train.encoder_schedule import first_media_position

            until = float(first_media_position(stages) + frozen)  # the freeze counts media-era positions only
            encoders, start = 0.0, 0.0
            for pos, vis in _visual_segments(stages):  # warm-ups apart: a text-only warm-up has no visual positions
                f = min(max(until - start, 0.0), pos)
                encoders += vision * patches_per_visual_position * vis * (2.0 * f + 6.0 * (pos - f))
                start += pos
    return TrainingCompute(D, backbone, mtp, attention, recurrent, encoders)


def _looped_kinds(cfg: M63Config) -> list[str]:
    if not cfg.loop.enabled:
        return []
    return cfg.layer_kinds()[cfg.loop.first_layer - 1 : cfg.loop.last_layer]


def _numel(shape: Sequence[int]) -> int:
    n = 1
    for s in shape:
        n *= s
    return n
