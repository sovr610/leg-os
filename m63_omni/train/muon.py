"""Muon with AdamW for the rest (``training.optimizer: muon``; docs/RESEARCH_2026-12.md §5, Track B §1.3).

Muon (Jordan et al. 2024) replaces each hidden weight matrix's update by the
orthogonalised Nesterov momentum ``O = NS(m)``: the nearest semi-orthogonal
matrix, computed with a few Newton–Schulz iterations instead of an SVD. The
update is rescaled so its RMS equals ``muon.update_rms`` (*update-RMS
matching*, Moonshot "Muon is scalable" and NVIDIA's LR transfer): an
orthogonal ``m x n`` matrix has RMS ``1/sqrt(max(m, n))``, so the scale is
``update_rms * sqrt(max(m, n))`` and Muon can share AdamW's ``peak_lr``,
schedule and decoupled weight decay.

Parameter routing (:func:`route_parameters`, after DeepSeek-V4 and the M63
specifics in Track B §1.3):

* **Muon**: 2-D projection matrices of the backbone mixers (GDN/KDA q, k, v,
  o, output-gate and low-rank gate factors; attention q, k, v, o and output
  gate), the shared experts, the MTP module and the encoder transformers;
  routed-expert stacks ``[E, in, out]`` are orthogonalised **per expert**
  (``muon.per_expert``); Q/K/V projections are orthogonalised **per head**
  (``muon.per_head_qkv``, Kimi K3 / GLM-5).
* **AdamW**: embeddings and the LM head, every norm gain, bias (mHC's 2-D
  ``b_res`` included) and other 1-D parameter (``A_log``, ``dt_bias``), the
  MoE router, GDN/KDA conv1d weights (AdamW is better for conv1d, NVIDIA), the
  per-head decay/beta gate projections (``a_proj``, ``b_proj``), learned
  positional tables and queries, convolutional encoder stems, the CTC head, and
  the whole neural-memory module. No-decay rules for these are the AdamW path's (``build_optimizer``).

QK-clip is not implemented: gated attention has QK-norm and GDN/KDA q/k are
L2-normalised, which DeepSeek-V4 reports makes it unnecessary.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable, Optional

import torch

from ..config import RECURRENT_KINDS, M63Config

#: Quintic Newton–Schulz coefficients that push singular values towards ~1 fast (Jordan et al.).
NS_AGGRESSIVE = (3.4445, -4.7750, 2.0315)
#: p(x) = 2x - 1.5x^3 + 0.5x^5: p(1) = 1 and p'(1) = 0, so trailing iterations settle singular values at 1.
#: The split (8 aggressive + 2 stabilising) is DeepSeek-V4's as the research reports it; the research does not give
#: its stabilising coefficients, so this classical polynomial is this implementation's choice.
NS_STABILIZE = (2.0, -1.5, 0.5)


def newton_schulz(G: torch.Tensor, steps: int = 5, stabilize_steps: int = 0, eps: float = 1e-7) -> torch.Tensor:
    """Approximately orthogonalise the last two dimensions of ``G`` (leading dimensions are a batch).

    Returns ``U V^T`` up to the iteration's tolerance for ``G = U S V^T``: the aggressive quintic leaves
    singular values in roughly [0.7, 1.2]; trailing stabilising iterations bring them to 1. Runs in FP32.
    """
    if G.dim() < 2:
        raise ValueError("Newton-Schulz needs a matrix (or a batch of matrices)")
    if not 0 <= stabilize_steps <= steps:
        raise ValueError("stabilize_steps must be in [0, steps]")
    X = G.float()
    transposed = X.shape[-2] > X.shape[-1]
    if transposed:  # iterate on the wide orientation so X X^T is the small Gram matrix
        X = X.mT
    X = X / (torch.linalg.matrix_norm(X, keepdim=True) + eps)  # spectral norm <= Frobenius norm <= 1
    for i in range(steps):
        a, b, c = NS_AGGRESSIVE if i < steps - stabilize_steps else NS_STABILIZE
        A = X @ X.mT
        X = a * X + (b * A + c * (A @ A)) @ X
    return X.mT if transposed else X


@dataclass(frozen=True)
class Route:
    """Where one parameter goes: ``muon`` with a matrix view, ``adamw`` or ``adamw_no_decay``."""

    name: str
    kind: str
    row_blocks: int = 1  # Muon: split the output rows into this many equal blocks (one per head)
    batched: bool = False  # Muon: leading dimension is a stack of independent matrices (routed experts)
    reason: str = ""


#: Parameters that stay on AdamW whatever their shape (matched against the full name).
_ADAMW_PREFIXES = ("embed.", "lm_head.", "memory.", "ngram.table.", "trust_embed.")
#: ``.b_res`` is mHC's [n, n] static stream-mixing bias (model/residual.py), a bias like its 1-D siblings b_pre / b_post.
_ADAMW_SUFFIXES = ("conv_weight", "router.weight", "a_proj.weight", "b_proj.weight", "row_pos", "col_pos", "queries",
                   "modality_embed.weight", "ctc_head.weight", ".b_res")
_NO_DECAY_SUFFIXES = ("A_log", "dt_bias", "W1_0", "W2_0", "slots", ".b_res")
_NO_DECAY_PREFIXES = ("embed", "ngram.table", "trust_embed")
_EXPERT_STACK = re.compile(r"\.moe\.w_(gate|up|down)$")
_BLOCK_QKV = re.compile(r"^blocks\.(\d+)\.mixer\.([qkv])_proj\.weight$")
_MTP_QKV = re.compile(r"^mtp\.depths\.\d+\.attn\.([qkv])_proj\.weight$")


def no_weight_decay(name: str, p: torch.Tensor) -> bool:
    """The AdamW path's rule: no decay on norms, biases (mHC's 2-D ``b_res`` too), embeddings (token, n-gram tables,
    additive trust offsets), decay parameters, memory initial state."""
    return p.dim() < 2 or name.startswith(_NO_DECAY_PREFIXES) or name.endswith(_NO_DECAY_SUFFIXES)


def _head_rows(name: str, cfg: M63Config) -> Optional[int]:
    """Rows per head of a backbone/MTP Q, K or V projection; ``None`` for any other parameter."""
    m = _BLOCK_QKV.match(name)
    if m:
        kind = cfg.layer_kinds()[int(m.group(1))]
        if kind in RECURRENT_KINDS:
            return cfg.gdn.value_dim if m.group(2) == "v" else cfg.gdn.key_dim
        return cfg.attention.head_dim
    if _MTP_QKV.match(name):
        return cfg.attention.head_dim
    return None


def route_parameter(name: str, p: torch.Tensor, cfg: M63Config) -> Route:
    mu = cfg.training.muon
    adam = "adamw_no_decay" if no_weight_decay(name, p) else "adamw"
    if p.dim() < 2:
        return Route(name, adam, reason="1-D (norm gain, bias, decay scalar)")
    if name.startswith(_ADAMW_PREFIXES) or name.endswith(_ADAMW_SUFFIXES):
        return Route(name, adam, reason="embedding/head/router/conv/gate scalar/positional/memory")
    if p.dim() == 3 and _EXPERT_STACK.search(name):
        return Route(name, "muon", batched=mu.per_expert, reason="routed-expert stack")
    if p.dim() != 2:
        return Route(name, adam, reason=f"{p.dim()}-D tensor that is not an expert stack (convolution)")
    rows = _head_rows(name, cfg) if mu.per_head_qkv else None
    if rows and p.shape[0] % rows == 0 and p.shape[0] > rows:
        return Route(name, "muon", row_blocks=p.shape[0] // rows, reason="Q/K/V projection, per head")
    return Route(name, "muon", reason="2-D projection")


def route_parameters(model: torch.nn.Module, cfg: M63Config) -> dict[str, Route]:
    return {n: route_parameter(n, p, cfg) for n, p in model.named_parameters() if p.requires_grad}


def matrix_view(t: torch.Tensor, route: Route) -> torch.Tensor:
    """The batch of matrices Muon orthogonalises for a parameter (or its gradient) ``t``."""
    if t.dim() == 3:
        return t if route.batched else t.reshape(t.shape[0] * t.shape[1], t.shape[2])
    if route.row_blocks > 1:
        return t.reshape(route.row_blocks, t.shape[0] // route.row_blocks, t.shape[1])
    return t


def muon_update(grad_like: torch.Tensor, route: Route, *, ns_steps: int, stabilize_steps: int,
                update_rms: float) -> torch.Tensor:
    """Orthogonalised update with RMS ``update_rms`` per matrix, in the parameter's shape."""
    view = matrix_view(grad_like, route)
    O = newton_schulz(view, ns_steps, stabilize_steps)
    scale = update_rms * math.sqrt(max(view.shape[-2], view.shape[-1]))
    return (O * scale).reshape(grad_like.shape)


class Muon(torch.optim.Optimizer):
    """Muon for groups with ``use_muon=True``, AdamW (decoupled weight decay, bias-corrected) for the others.

    One optimizer object, so the trainer's schedule (``group["lr"]``), gradient clipping, checkpointing and
    resume work unchanged. Muon groups carry one :class:`Route` per parameter in ``group["routes"]``.
    """

    def __init__(self, groups: list[dict], *, lr: float, betas: tuple[float, float] = (0.9, 0.95), eps: float = 1e-8,
                 momentum: float = 0.95, nesterov: bool = True, ns_steps: int = 10, ns_stabilize_steps: int = 2,
                 update_rms: float = 0.18) -> None:
        defaults = dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=0.0, use_muon=False, momentum=momentum,
                        nesterov=nesterov, ns_steps=ns_steps, ns_stabilize_steps=ns_stabilize_steps,
                        update_rms=update_rms, routes=None)
        super().__init__(groups, defaults)
        for g in self.param_groups:
            if g["use_muon"] and (g["routes"] is None or len(g["routes"]) != len(g["params"])):
                raise ValueError("every Muon group needs one Route per parameter")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for g in self.param_groups:
            lr, wd = g["lr"], g["weight_decay"]
            if g["use_muon"]:
                mu = g["momentum"]
                for p, route in zip(g["params"], g["routes"]):
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    buf = st.get("momentum_buffer")
                    if buf is None:
                        buf = st["momentum_buffer"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    buf.mul_(mu).add_(p.grad)
                    d = p.grad.add(buf, alpha=mu) if g["nesterov"] else buf
                    u = muon_update(d, route, ns_steps=g["ns_steps"], stabilize_steps=g["ns_stabilize_steps"],
                                    update_rms=g["update_rms"])
                    if wd:
                        p.mul_(1.0 - lr * wd)
                    p.add_(u.to(p.dtype), alpha=-lr)
                continue
            b1, b2 = g["betas"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["step"] = torch.tensor(0.0)
                    st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                st["step"] += 1
                t = float(st["step"])
                st["exp_avg"].lerp_(p.grad, 1.0 - b1)
                st["exp_avg_sq"].mul_(b2).addcmul_(p.grad, p.grad, value=1.0 - b2)
                denom = (st["exp_avg_sq"].sqrt() / math.sqrt(1.0 - b2 ** t)).add_(g["eps"])
                if wd:
                    p.mul_(1.0 - lr * wd)
                p.addcdiv_(st["exp_avg"], denom, value=-lr / (1.0 - b1 ** t))
        return loss


def build_muon(model: torch.nn.Module, cfg: M63Config, lr_mult: Optional[dict[str, float]] = None) -> Muon:
    """Muon + AdamW parameter groups for ``model`` under ``cfg.training`` (see the module docstring).

    ``lr_mult`` (parameter name -> multiplier, e.g. :func:`~m63_omni.train.encoder_schedule.encoder_lr_multipliers`)
    moves those parameters to extra groups carrying an ``lr_mult``, after the three base groups.
    """
    t, mu = cfg.training, cfg.training.muon
    lr_mult = lr_mult or {}
    order = {"muon": 0, "adamw": 1, "adamw_no_decay": 2}
    buckets: dict[tuple[float, str], tuple[list, list]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        r = route_parameter(name, p, cfg)
        kind = r.kind if r.kind in ("muon", "adamw") else "adamw_no_decay"
        params, routes = buckets.setdefault((lr_mult.get(name), kind), ([], []))
        params.append(p)
        routes.append(r)
    groups = []
    # Base groups (no multiplier) first, in the original order, so default checkpoints keep their group layout.
    for (m, kind), (ps, rs) in sorted(buckets.items(), key=lambda kv: (kv[0][0] is not None, -(kv[0][0] or 0.0),
                                                                        order[kv[0][1]])):
        g = {"params": ps, "use_muon": kind == "muon", "weight_decay": 0.0 if kind == "adamw_no_decay" else t.weight_decay}
        if kind == "muon":
            g["routes"] = rs
        if m is not None:
            g["lr_mult"] = m
        groups.append(g)
    return Muon(groups, lr=t.peak_lr, betas=tuple(t.betas), eps=t.eps, momentum=mu.momentum, nesterov=mu.nesterov,
                ns_steps=mu.ns_steps, ns_stabilize_steps=mu.ns_stabilize_steps, update_rms=mu.update_rms)


def muon_fraction(routes: Iterable[Route], model: torch.nn.Module) -> float:
    """Share of trainable parameters (by count) that Muon updates."""
    sizes = {n: p.numel() for n, p in model.named_parameters()}
    routes = list(routes)
    total = sum(sizes[r.name] for r in routes)
    return sum(sizes[r.name] for r in routes if r.kind == "muon") / max(total, 1)
