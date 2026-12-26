"""Parameter manifest generated from code (blueprint §3, §11, Step 1 gate).

The manifest instantiates the real :class:`M63Omni` on PyTorch's ``meta``
device (no memory is allocated, so the full 62B-parameter shape is cheap),
groups every parameter into the blueprint's budget categories, and reports
resident and active-per-text-token counts. An independent analytic formula
cross-checks the backbone. Documentation (model card) is generated from the
same source of truth so the two cannot disagree.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch

from ..common import content_hash
from ..config import GDN, KDA, M63Config

# Blueprint §3 reference table (resident parameters, billions).
BLUEPRINT_REFERENCE = {
    "routed_experts": 57.982e9,
    "shared_experts": 0.906e9,
    "gdn_mixers": 1.516e9,
    "gqa_mixers": 0.705e9,
    "embedding": 0.537e9,
    "multimodal": 0.630e9,
    "mtp": 0.180e9,
    "routers_memory": 0.026e9,
    "total": 62.481e9,
    "active_excl_head": 4.96e9,
    "active_incl_head": 5.501e9,
}

CATEGORIES = (
    "routed_experts",
    "shared_experts",
    "gdn_mixers",
    "kda_mixers",
    "gqa_mixers",
    "norms",
    "embedding",
    "multimodal",
    "mtp",
    "routers_memory",
    # December 2026 research options (zero, and hidden from the table, unless enabled)
    "dense_ffn",  # moe.first_dense_layers
    "moe_latent",  # LatentMoE down/up projections (+ latent norm); routed experts stay in routed_experts
    "residual",  # model.residual: AttnRes pseudo-queries, gated-residual gates, mHC mixing
    "ngram",  # n-gram embedding: tables (resident, not active) + key/value projections, norms, conv
)


@dataclass
class ParameterManifest:
    config_fingerprint: str
    resident: dict[str, int]
    active: dict[str, float]  # per text token, excluding the tied head
    head: int
    tensors: dict[str, list[int]] = field(default_factory=dict)
    layer_active: list[float] = field(default_factory=list)  # active per text token, per backbone layer

    def per_token_active(self, cfg: M63Config, include_head: bool = True) -> float:
        """Active parameters per text token at the model's default pass count (the always-on loop included)."""
        return self.active_with_passes(cfg, cfg.default_loop_passes(), include_head)

    def loop_extra_active(self, cfg: M63Config) -> float:
        """Active parameters one extra pass over the looped block adds per token (0 without a loop)."""
        if not cfg.loop.enabled:
            return 0.0
        return float(sum(self.layer_active[cfg.loop.first_layer - 1 : cfg.loop.last_layer]))

    def active_with_passes(self, cfg: M63Config, passes: int, include_head: bool = True) -> float:
        cfg.loop_schedule(passes)  # validates
        base = self.active_incl_head if include_head else self.active_excl_head
        return base + (passes - 1) * self.loop_extra_active(cfg)

    @property
    def total(self) -> int:
        return sum(self.resident.values())

    @property
    def active_excl_head(self) -> float:
        return sum(self.active.values())

    @property
    def active_incl_head(self) -> float:
        return self.active_excl_head + self.head

    def to_dict(self, cfg: Optional[M63Config] = None) -> dict:
        """``active_*`` count one pass; with ``cfg`` and a loop, ``active_per_token_default_passes_*`` add the
        looped layers at the default pass count (:meth:`per_token_active`)."""
        out = {
            "config_fingerprint": self.config_fingerprint,
            "resident": self.resident,
            "active_per_text_token": self.active,
            "tied_head": self.head,
            "total": self.total,
            "active_excl_head": self.active_excl_head,
            "active_incl_head": self.active_incl_head,
            "tensor_count": len(self.tensors),
            "manifest_hash": content_hash({k: v for k, v in self.tensors.items()}),
        }
        if cfg is not None and cfg.loop.enabled:
            out.update(default_loop_passes=cfg.default_loop_passes(),
                       active_per_token_default_passes_excl_head=self.per_token_active(cfg, include_head=False),
                       active_per_token_default_passes_incl_head=self.per_token_active(cfg))
        return out

    def to_markdown(self, cfg: Optional[M63Config] = None) -> str:
        """The table counts one pass; with ``cfg`` and a loop that changes the default pass count's active
        parameters (always-on, or an optional loop starting above 1 pass), a last row gives that count."""
        looped = cfg is not None and cfg.loop.enabled and self.per_token_active(cfg) != self.active_incl_head
        rows = [f"| Component | Resident | Active per text token{', one pass' if looped else ''} |", "|---|---:|---:|"]
        for c in CATEGORIES:
            if not self.resident[c] and c not in BLUEPRINT_REFERENCE:
                continue  # e.g. no KDA layers in the blueprint pattern
            rows.append(f"| {c} | {self.resident[c] / 1e9:.3f}B | {self.active[c] / 1e9:.3f}B |")
        untied = self.resident.get("embedding", 0) >= 2 * self.head > 0  # an untied head is resident in "embedding"
        label = "LM head (untied; resident in embedding)" if untied else "tied LM head (shares embedding)"
        rows.append(f"| {label} | — | {self.head / 1e9:.3f}B when included |")
        rows.append(f"| **total** | **{self.total / 1e9:.3f}B** | **{self.active_excl_head / 1e9:.3f}B** "
                    f"(**{self.active_incl_head / 1e9:.3f}B** incl. head) |")
        if looped:
            rows.append(f"| at the default pass count ({cfg.default_loop_passes()} passes) | — | "
                        f"**{self.per_token_active(cfg, include_head=False) / 1e9:.3f}B** "
                        f"(**{self.per_token_active(cfg) / 1e9:.3f}B** incl. head) |")
        return "\n".join(rows)


def categorize(name: str, cfg: M63Config) -> str:
    parts = name.split(".")
    if parts[0] in ("embed", "lm_head", "trust_embed"):
        return "embedding"
    if parts[0] == "residual_out":
        return "residual"
    if parts[0] == "ngram":
        return "ngram"
    if parts[0] == "final_norm":
        return "norms"
    if parts[0] == "memory":
        return "routers_memory"
    if parts[0] == "mtp":
        return "mtp"
    if parts[0] == "multimodal":
        return "multimodal"
    if parts[0] == "blocks":
        layer = int(parts[1])
        sub = parts[2]
        if sub in ("mixer_norm", "moe_norm"):
            return "residual" if len(parts) > 4 else "norms"  # GatedNorm's gate projections compute like a sublayer
        if sub in ("res_mixer", "res_moe"):
            return "residual"
        if sub == "ffn":
            return "dense_ffn"
        if sub == "mixer":
            kind = cfg.layer_kinds()[layer]
            return "gdn_mixers" if kind == GDN else "kda_mixers" if kind == KDA else "gqa_mixers"
        if sub == "moe":
            if parts[3] == "router":
                return "routers_memory"
            if parts[3] == "shared":
                return "shared_experts"
            if parts[3].startswith("latent_"):
                return "moe_latent"
            return "routed_experts"
    raise ValueError(f"uncategorised parameter {name}")


def build_manifest(cfg: M63Config, model: Optional[torch.nn.Module] = None) -> ParameterManifest:
    from .m63 import M63Omni

    if model is None:
        with torch.device("meta"):
            model = M63Omni(cfg)
    resident = {c: 0 for c in CATEGORIES}
    tensors: dict[str, list[int]] = {}
    frac = cfg.moe.top_k / cfg.moe.routed_experts
    layer_active = [0.0] * cfg.model.layers
    for name, p in model.named_parameters():
        cat = categorize(name, cfg)
        resident[cat] += p.numel()
        tensors[name] = list(p.shape)
        if name.startswith("blocks.") and cat != "norms":
            layer_active[int(name.split(".")[1])] += p.numel() * (frac if cat == "routed_experts" else 1.0)
    active = {c: float(resident[c]) for c in CATEGORIES}
    active["routed_experts"] = resident["routed_experts"] * frac
    active["embedding"] = 0.0  # lookup, not compute; the tied head is reported separately
    active["multimodal"] = 0.0  # input-dependent
    active["mtp"] = 0.0  # zero during ordinary decoding
    if cfg.ngram.enabled:  # table rows are lookups, like the embedding; the projections, norms and conv compute
        from .ngram import table_parameters

        active["ngram"] = float(resident["ngram"] - table_parameters(cfg))
    head = cfg.model.vocab_size * cfg.model.hidden_size
    return ParameterManifest(cfg.fingerprint(), resident, active, head, tensors, layer_active)


def analytic_backbone(cfg: M63Config) -> dict[str, int]:
    """Closed-form counts for the backbone categories (independent of module code)."""
    d, L = cfg.model.hidden_size, cfg.model.layers
    g, a, moe = cfg.gdn, cfg.attention, cfg.moe
    kinds = cfg.layer_kinds()
    n_gdn = sum(k == GDN for k in kinds)
    n_kda = sum(k == KDA for k in kinds)
    n_gqa = L - n_gdn - n_kda
    n_moe = len(cfg.moe_layer_indices())
    n_dense = L - n_moe
    latent = cfg.moe_latent_dim() or d
    expert = 3 * d * moe.expert_hidden
    hv = g.num_value_heads  # grouped value heads: v, decay, beta, gate and state per value head
    routed_expert = 3 * latent * moe.expert_hidden
    gdn = (2 * d * g.heads * g.key_dim + d * g.inner_width  # q, k, v
           + 2 * d * hv  # a, b
           + (d * g.inner_width if g.output_gate else 0)  # output gate
           + g.inner_width * d  # o
           + (2 * g.heads * g.key_dim + g.inner_width) * g.conv_kernel  # short convs
           + 2 * hv + g.value_dim)  # A_log, dt_bias, output norm
    rank = g.kda_low_rank or g.key_dim
    kda = (2 * d * g.heads * g.key_dim + d * g.inner_width  # q, k, v
           + d * rank + rank * hv * g.key_dim  # channel-wise forget gate (low rank), per value head
           + d * hv  # beta
           + ((d + g.inner_width) * rank if g.output_gate else 0)  # low-rank sigmoid output gate
           + g.inner_width * d  # o
           + (2 * g.heads * g.key_dim + g.inner_width) * g.conv_kernel  # short convs
           + hv + hv * g.key_dim + g.value_dim)  # A_log, per-channel dt_bias, output norm
    qd, kvd = a.query_heads * a.head_dim, a.kv_heads * a.head_dim
    gqa = d * qd + 2 * d * kvd + qd * d + (d * qd if a.output_gate else 0) + (2 * a.head_dim if a.qk_norm else 0)
    gqa += indexer_parameters(cfg)
    return {
        "routed_experts": n_moe * moe.routed_experts * routed_expert,
        "shared_experts": n_moe * moe.shared_experts * expert,
        "gdn_mixers": n_gdn * gdn,
        "kda_mixers": n_kda * kda,
        "gqa_mixers": n_gqa * gqa,
        "embedding": cfg.model.vocab_size * d * (1 if cfg.model.tie_embeddings else 2)
        + (5 * d if cfg.model.trust_conditioning == "additive" else 0),
        "routers": n_moe * moe.routed_experts * d,
        "dense_ffn": n_dense * 3 * d * cfg.dense_ffn_hidden(),
        "moe_latent": n_moe * (2 * d * latent + (latent if moe.latent_norm == "rmsnorm" else 0)) if moe.latent_ratio else 0,
        "residual": _residual_parameters(cfg),
        "ngram": _ngram_parameters(cfg),
    }


def indexer_parameters(cfg: M63Config) -> int:
    """Parameters of one QSA indexer (0 for dense attention): MQA queries, the shared key, head weights, QK norms."""
    a = cfg.attention
    sp = a.sparse
    if sp.kind != "qsa":
        return 0
    di = sp.indexer_head_dim or a.head_dim
    d = cfg.model.hidden_size
    return d * sp.indexer_heads * di + d * di + d * sp.indexer_heads + (2 * di if a.qk_norm else 0)


def _residual_parameters(cfg: M63Config) -> int:
    m = cfg.model
    d, L, n = m.hidden_size, m.layers, m.residual_branches
    gated_norm = 2 * L * (2 * d * m.gated_norm_rank + d) if m.norm == "rmsnorm_gated" else 0  # GatedNorm gates
    if m.residual == "block_attnres":
        return gated_norm + 2 * L * d + d  # a pseudo-query per sublayer + the output query
    if m.residual == "gated":
        return gated_norm + 2 * L * (d * m.residual_rank + m.residual_rank * 2 * n * d + 2 * n * d) + n
    if m.residual == "mhc":
        return gated_norm + 2 * L * (n * d * (2 * n + n * n) + 3 + 2 * n + n * n) + n
    return gated_norm


def _ngram_parameters(cfg: M63Config) -> int:
    if not cfg.ngram.enabled:
        return 0
    from .ngram import ngram_parameters

    return ngram_parameters(cfg)
