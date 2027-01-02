"""Model-card config generated from the same source of truth as the checkpoint (§11).

Documentation drawn from here cannot disagree with the implemented model: every
number is computed from the config and the code-generated parameter manifest.
"""

from __future__ import annotations

from ..config import GATED_GQA, GDN, KDA, SQRT_SOFTPLUS_ROUTER, M63Config
from ..runtime import capacity as cap
from .manifest import BLUEPRINT_REFERENCE, ParameterManifest, build_manifest


def _gib(x: float) -> str:
    return f"{x / cap.GiB:.2f} GiB"


def model_card(cfg: M63Config, manifest: ParameterManifest | None = None) -> dict:
    m = manifest or build_manifest(cfg)
    kinds = cfg.layer_kinds()
    total = m.total
    flops, flops_allow = cap.training_flops(5e9, 4.75e12)
    q = cap.quantized_weight_bytes(cfg, m)
    return {
        "name": cfg.model.name,
        "config_fingerprint": cfg.fingerprint(),
        "backbone": {
            "layers": cfg.model.layers,
            "pattern": list(cfg.model.hybrid_pattern),
            "gdn_layers": kinds.count(GDN),
            "kda_layers": kinds.count(KDA),
            "attention_layers": kinds.count(GATED_GQA),
            "hidden_size": cfg.model.hidden_size,
            "vocab_size": cfg.model.vocab_size,
            "context_targets": list(cfg.model.context_targets),
        },
        "moe": {"routed": cfg.moe.routed_experts, "shared": cfg.moe.shared_experts, "top_k": cfg.moe.top_k,
                "expert_hidden": cfg.moe.expert_hidden, "token_dropping": cfg.moe.token_dropping,
                "latent_dim": cfg.moe_latent_dim(), "latent_norm": cfg.moe.latent_norm,
                "first_dense_layers": cfg.moe.first_dense_layers,
                "dense_ffn_hidden": cfg.dense_ffn_hidden() if cfg.moe.first_dense_layers else 0,
                "router": cfg.moe.router, "routed_scaling_factor": cfg.moe.routed_scaling_factor,
                "balance_loss": cfg.moe.balance_loss, "modality_bias": cfg.moe.modality_bias,
                "ffn_clamp": cfg.moe.ffn_clamp,
                "nodes": cfg.moe.routed_experts // cfg.moe.experts_per_node,
                "max_nodes_per_token": cfg.moe.max_nodes_per_token},
        "residual": {"kind": cfg.model.residual,
                     "bytes_per_token_bf16": cap.residual_stream_bytes_per_token(cfg, loop_passes=cfg.default_loop_passes()),
                     **({"blocks": cfg.model.residual_blocks} if cfg.model.residual == "block_attnres" else {}),
                     **({"branches": cfg.model.residual_branches} if cfg.model.residual in ("gated", "mhc") else {}),
                     **({"rank": cfg.model.residual_rank} if cfg.model.residual == "gated" else {})},
        "gated_norm_rank": cfg.model.gated_norm_rank if cfg.model.norm == "rmsnorm_gated" else 0,
        "trust_conditioning": cfg.model.trust_conditioning,
        "ngram": None if not cfg.ngram.enabled else {
            "layer": cfg.ngram.layer, "orders": list(cfg.ngram.orders), "heads_per_order": cfg.ngram.heads_per_order,
            "table_params": m.resident["ngram"] - int(m.active["ngram"]), "offload": cfg.ngram.offload,
            "state_bytes_bf16": cap.ngram_state_bytes(cfg)},
        "memory": {"enabled": cfg.memory.enabled, "anchors": list(cfg.memory.anchors),
                   "read_tokens": cfg.memory.read_tokens_per_anchor, "segment_tokens": cfg.memory.update_segment_tokens},
        "parameters": m.to_dict(cfg),
        "kv_bytes_per_token_bf16": cap.kv_bytes_per_token(cfg),
        "session_bytes_bf16": {str(t): cap.session_footprint(cfg, t).total for t in (32768, 131072, 262144)},
        "gdn_state_bytes_bf16": cap.gdn_state_bytes(cfg),
        "memory_state_bytes_bf16": cap.memory_state_bytes(cfg),
        "weights_bytes": {d: cap.weight_bytes(total, d) for d in ("bfloat16", "fp8", "int4")},
        "weights_bytes_nvfp4_routed_experts": q["total"],  # GPU bytes; host-DRAM n-gram tables apart
        "weights_bytes_host_dram": q.get("host_dram", 0.0),
        "training_flops_reference": {"dense_6ND": flops, "with_30pct_allowance": flops_allow},
        "training_compute": cap.training_compute(cfg, manifest=m).to_dict(),
        "mtp": {"depth": cfg.mtp.layers if cfg.mtp.enabled else 0, "draft_tokens": cfg.mtp.draft_tokens,
                "share_weights": cfg.mtp.share_weights, "adaptive_draft": cfg.mtp.adaptive_draft},
        "session": {"compaction": cfg.runtime.compaction, "compactor": cfg.runtime.compactor,
                    "reasoning_budget_tokens": cfg.runtime.reasoning_budget_tokens},
        "sparse_attention": _sparse_card(cfg),
        "loop": None if not cfg.loop.enabled else {
            "layers": [cfg.loop.first_layer, cfg.loop.last_layer], "max_passes": cfg.loop.max_passes,
            "default_passes": cfg.default_loop_passes(), "mode": cfg.loop.mode,
            "residual_scale": cfg.loop.residual_scale,
            "active_per_pass_count": {p: m.active_with_passes(cfg, p, include_head=False)
                                      for p in cfg.loop_pass_counts()},
            "kv_bytes_per_token_bf16": {p: cap.kv_bytes_per_token(cfg, loop_passes=p)
                                        for p in cfg.loop_pass_counts()},
            "residual_bytes_per_token_bf16": {p: cap.residual_stream_bytes_per_token(cfg, loop_passes=p)
                                              for p in cfg.loop_pass_counts()},
        },
    }


def _sparse_card(cfg: M63Config) -> dict | None:
    sp = cfg.attention.sparse
    if sp.kind != "qsa":
        return None
    ctx = 131072
    return {"budget_tokens": sp.budget_tokens, "compress_ratio": sp.compress_ratio, "local_window": sp.local_window,
            "indexer_heads": sp.indexer_heads, "phase": sp.phase,
            "decode_bytes_read_128k_bf16": cap.decode_kv_bytes_read(cfg, ctx),
            "dense_decode_bytes_read_128k_bf16": cap.kv_bytes(cfg, ctx)}


def _sparse_lines(sp: dict | None) -> list[str]:
    if sp is None:
        return []
    r, d = sp["decode_bytes_read_128k_bf16"], sp["dense_decode_bytes_read_128k_bf16"]
    return [f"- QSA sparse global attention ({sp['phase']} phase): {sp['budget_tokens']}-token budget in blocks of "
            f"{sp['compress_ratio']} + {sp['local_window']}-token window, {sp['indexer_heads']}-head indexer; a 128K decode "
            f"step reads {r / cap.MiB:.0f} MiB of KV and indexer keys vs {d / cap.MiB:.0f} MiB dense ({d / r:.0f}x less)"]


def _loop_lines(loop: dict | None) -> list[str]:
    if loop is None:
        return []
    a, kv = loop["active_per_pass_count"], loop["kv_bytes_per_token_bf16"]
    if loop.get("mode") == "always":
        p = loop["max_passes"]
        return [f"- Always-on loop (SMELT-style): layers {loop['layers'][0]}-{loop['layers'][1]} run {p}x on every "
                f"token, looped residual updates scaled by {loop['residual_scale']:g}; {a[p] / 1e9:.2f}B active, "
                f"{kv[p] / 1024:.0f} KiB KV/token"]
    res = loop.get("residual_bytes_per_token_bf16", {})  # varies with the pass count only under Block AttnRes
    res_note = {p: f", {res[p] / 1024:.0f} KiB residual state" if len(set(res.values())) > 1 else "" for p in a}
    return [f"- Second-pass loop: layers {loop['layers'][0]}-{loop['layers'][1]} run up to {loop['max_passes']}x "
            f"(sessions start at {loop['default_passes']}); "
            + "; ".join(f"{p} pass(es): {a[p] / 1e9:.2f}B active, {kv[p] / 1024:.0f} KiB KV/token{res_note[p]}"
                        for p in sorted(a))]


def _session_lines(sess: dict) -> list[str]:
    out = []
    if sess["compaction"]:
        out.append(f"- Long sessions: event-log-anchored compaction ({sess['compactor']} compactor), a derived view")
    if sess["reasoning_budget_tokens"]:
        out.append(f"- Reasoning slot: up to {sess['reasoning_budget_tokens']} untrusted, unparsed tokens before each envelope")
    return out


def _research_lines(c: dict) -> list[str]:
    """Backbone lines for the December 2026 research options (none for the reference configuration)."""
    out = []
    r = c["residual"]
    if r["kind"] != "prenorm":
        shape = ", ".join(f"{k} {v}" for k, v in r.items() if k not in ("kind", "bytes_per_token_bf16"))
        out.append(f"- Residual stream: {r['kind']} ({shape}); {r['bytes_per_token_bf16'] / 1024:.0f} KiB of residual "
                   "state per position (BF16, activations only, no cache)")
    if c["gated_norm_rank"]:
        out.append(f"- GatedNorm: rank-{c['gated_norm_rank']} sigmoid gates after the sublayer pre-norms")
    if c["trust_conditioning"] != "none":
        out.append(f"- Trust conditioning: {c['trust_conditioning']} on untrusted input positions (trust_ids)")
    ng = c["ngram"]
    if ng is not None:
        out.append(f"- N-gram embedding at layer {ng['layer']}: orders {ng['orders']} x {ng['heads_per_order']} hash heads, "
                   f"{ng['table_params'] / 1e9:.3f}B table parameters (resident, not active)"
                   + (", served from host DRAM" if ng["offload"] == "host" else ""))
    return out


def _compute_lines(tc: dict) -> str:
    b = tc["backbone_6ND"]
    lines = [f"- 6·N·D with the tied head: {b:.3e} FLOPs over {tc['positions'] / 1e12:.2f}T positions",
             f"- Terms 6·N·D omits: MTP +{tc['mtp'] / b:.1%}, attention +{tc['attention'] / b:.1%}, "
             f"recurrent mixers +{tc['recurrent'] / b:.1%}, vision encoder +{tc['encoders'] / b:.1%} "
             "(assumes 4 patches per visual position)",
             f"- Total {tc['total']:.3e} FLOPs: "
             + ", ".join(f"{hw} ~{cap.training_days(tc['total'], 256, typ):.0f} days on 256 GPUs"
                         for hw, (_, typ, _) in cap.HARDWARE.items())]
    return "\n".join(lines)


def model_card_markdown(cfg: M63Config) -> str:
    m = build_manifest(cfg)
    c = model_card(cfg, m)
    kv = c["kv_bytes_per_token_bf16"]
    lines = [
        f"# Model card config — {cfg.model.name}",
        "",
        f"Config fingerprint: `{c['config_fingerprint']}`  ",
        "Generated from code; do not edit by hand. Values are derived from configuration, not measured.",
        "",
        "## Parameters (code-generated manifest)",
        "",
        m.to_markdown(cfg),
        "",
        f"Blueprint reference: {BLUEPRINT_REFERENCE['total'] / 1e9:.3f}B resident, "
        f"{BLUEPRINT_REFERENCE['active_excl_head'] / 1e9:.2f}B active excl. head, "
        f"{BLUEPRINT_REFERENCE['active_incl_head'] / 1e9:.3f}B incl. head.",
        "",
        "## Backbone",
        "",
        f"- {c['backbone']['layers']} blocks, pattern `{c['backbone']['pattern']}` "
        f"({c['backbone']['gdn_layers']} GDN, "
        + (f"{c['backbone']['kda_layers']} KDA, " if c["backbone"]["kda_layers"] else "")
        + f"{c['backbone']['attention_layers']} gated GQA)",
        f"- MoE: {c['moe']['routed']} x {c['moe']['expert_hidden']} routed + {c['moe']['shared']} shared, "
        f"top-{c['moe']['top_k']}, dropless; "
        + ("Sqrt(Softplus)" if c["moe"]["router"] == SQRT_SOFTPLUS_ROUTER else "sigmoid")
        + f" router, normalised top-k weights x {c['moe']['routed_scaling_factor']:g}, bias balancing"
        + (" with vision and audio biases" if c["moe"]["modality_bias"] else "")
        + f" and a {c['moe']['balance_loss']}-wise balance loss"
        + (", no node limit" if c["moe"]["max_nodes_per_token"] >= c["moe"]["nodes"] else
           f", at most {c['moe']['max_nodes_per_token']} of {c['moe']['nodes']} nodes per token"
           + (f" (never binding at top-{c['moe']['top_k']})" if c["moe"]["top_k"] <= c["moe"]["max_nodes_per_token"] else ""))
        + (f", SwiGLU clamp {c['moe']['ffn_clamp']:g}" if c["moe"]["ffn_clamp"] else "")
        + (f"; routed experts in a {c['moe']['latent_dim']}-wide latent (LatentMoE"
           + (", RMSNorm" if c["moe"]["latent_norm"] == "rmsnorm" else "") + ")" if c["moe"]["latent_dim"] else "")
        + (f"; first {c['moe']['first_dense_layers']} layer(s) dense (FFN {c['moe']['dense_ffn_hidden']})"
           if c["moe"]["first_dense_layers"] else ""),
        *_research_lines(c),
        f"- Neural memory: {'anchors ' + str(c['memory']['anchors']) if c['memory']['enabled'] else 'disabled'}",
        "",
        "## State and serving arithmetic (BF16)",
        "",
        f"- GQA KV per token: {kv:,.0f} bytes ({kv / 1024:.0f} KiB)",
        "- Per-session KV: " + ", ".join(f"{int(k) // 1024}K → {_gib(cap.kv_bytes(cfg, int(k)))}" for k in c["session_bytes_bf16"]),
        f"- Recurrent (GDN/KDA) state: {c['gdn_state_bytes_bf16'] / cap.MiB:.1f} MiB per session",
        f"- Neural memory weights + momentum: {c['memory_state_bytes_bf16'] / cap.MiB:.1f} MiB per session",
        "- Raw weights: " + ", ".join(f"{k} {v / 1e9:.2f} GB ({_gib(v)})" for k, v in c["weights_bytes"].items()),
        f"- NVFP4 routed experts by PTQ (router FP32, everything else BF16): "
        f"{c['weights_bytes_nvfp4_routed_experts'] / 1e9:.2f} GB ({_gib(c['weights_bytes_nvfp4_routed_experts'])})"
        + (f" on GPU (+ {c['weights_bytes_host_dram'] / 1e9:.2f} GB BF16 n-gram tables in host DRAM)"
           if c["weights_bytes_host_dram"] else ""),
        f"- MTP: depth {c['mtp']['depth']}, drafts up to {c['mtp']['draft_tokens']} token(s) per step"
        + (" (adaptive: k chosen per step from acceptance statistics)" if c["mtp"]["adaptive_draft"] else ""),
        *_session_lines(c["session"]),
        *_sparse_lines(c["sparse_attention"]),
        *_loop_lines(c["loop"]),
        "",
        "## Training compute (derived, §8 curriculum)",
        "",
        _compute_lines(c["training_compute"]),
        "",
        "## Limitations (always stated)",
        "",
        "- Sparse activation reduces per-token expert compute, not resident checkpoint size.",
        "- Adaptive video sampling is a budget policy; long-video detail can be missed.",
        "- Neural memory is approximate and opaque; the event log is the source of truth.",
        "- No benchmark claims: this card reports derived quantities only.",
    ]
    return "\n".join(lines)
