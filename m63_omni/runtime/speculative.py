"""Target-verified MTP speculative decoding with complete state rollback (§14, Appendix A).

The MTP module only *proposes* tokens. The target model verifies every draft;
rejected drafts roll back every recurrent, attention, and neural-memory state by
restoring the pre-verification snapshot and replaying the accepted tokens, so
the cache always reflects exactly the visible transcript. A target-only path is
always available (``draft_tokens=0``) and must produce identical greedy output.

Speed must be reported as completed-response latency under mixed traffic, not
accepted tokens per step (§14); :class:`SpecStats` records both.

**Adaptive draft length** (``docs/RESEARCH_2026-12.md`` §11, Track G G4): with an
:class:`AdaptiveDraftPolicy` (or ``mtp.adaptive_draft``), each step drafts ``k`` tokens
chosen from online, per-depth acceptance statistics and a cost model of the
verification step, capped by ``draft_tokens``. ``k`` depends only on earlier steps,
never on the current step's drafts, so greedy output is still identical to the
target-only path and sampled output still has the target distribution (speculative
sampling is exact for any draft length fixed before drafting).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence, Union

import torch

from ..model.cache import HybridCache, resolve_stream
from ..model.m63 import M63Omni
from ..model.memory import MemoryState
from ..model.trust import USER_ID


@dataclass
class SpecStats:
    steps: int = 0
    drafted: int = 0
    accepted: int = 0
    rollbacks: int = 0
    target_forwards: int = 0
    mtp_positions: int = 0  # MTP positions computed (the work the MTP cache removes)
    accept_history: list[int] = field(default_factory=list)
    draft_history: list[int] = field(default_factory=list)  # drafts per verification step (varies when adaptive)

    @property
    def mean_acceptance_length(self) -> float:
        """Tokens emitted per verification step (accepted drafts + the target's own token)."""
        return (self.accepted + self.steps) / self.steps if self.steps else 0.0

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.drafted if self.drafted else 0.0


def expected_distinct_experts(routed: int, top_k: int, tokens: int) -> float:
    """Expected distinct routed experts ``tokens`` tokens select under uniform routing: N(1 - (1 - k/N)^n) (MoESD)."""
    if tokens <= 0:
        return 0.0
    return routed * (1.0 - (1.0 - top_k / routed) ** tokens)


def moe_verify_cost(model: M63Omni, k: int, *, batch: int = 1, manifest=None) -> float:
    """Weight bytes one verification step with ``k`` drafts reads, relative to plain decoding (1.0 at ``k = 0``).

    Memory-bound decoding at small batch: the dense active weights and the LM head are read once per step,
    each MoE layer reads every distinct routed expert the step's ``batch * (k + 1)`` tokens select, and each
    draft runs one MTP depth plus the head. Uniform routing ignores expert reuse between neighbouring tokens,
    so real costs are lower (``docs/RESEARCH_2026-12.md`` §11: k=1 ~ +35% bytes, k=3 ~ 2x at reference shape).
    """
    from ..model.manifest import build_manifest

    cfg = model.cfg
    m = manifest if manifest is not None else build_manifest(cfg, model)
    N, top_k, L = cfg.moe.routed_experts, cfg.moe.top_k, cfg.model.layers
    per_expert = m.resident["routed_experts"] / (L * N)
    dense = m.active_incl_head - m.active["routed_experts"]
    modules = 1 if cfg.mtp.share_weights else max(cfg.mtp.layers, 1)
    draft = (m.resident["mtp"] / modules + m.head) if cfg.mtp.enabled else 0.0

    def step(n_tokens: int) -> float:
        return dense + L * per_expert * expected_distinct_experts(N, top_k, n_tokens)

    return (step(batch * (k + 1)) + k * draft) / step(batch)


@dataclass
class AdaptiveDraftPolicy:
    """Chooses each step's draft length from acceptance statistics (vLLM-style adaptive verification).

    Per-depth conditional acceptance rates are tracked online (exponentially decayed counts with a Beta
    prior). Draft ``j`` survives with ``s_j = a_1 ... a_j``, so a step with ``k`` drafts emits
    ``E(k) = 1 + s_1 + ... + s_k`` tokens on average; the policy picks ``k`` in ``[min_draft, max_draft]``
    maximising ``E(k) / step_cost(k)`` (ties to the smaller ``k``). Every ``explore_every`` steps it drafts
    ``max_draft`` so deeper depths keep fresh statistics. Choices depend only on past steps.
    """

    max_draft: int
    min_draft: int = 1
    step_cost: Callable[[int], float] = lambda k: 1.0 + 0.25 * k
    prior_accept: float = 0.6
    prior_strength: float = 2.0
    decay: float = 0.9
    explore_every: int = 16
    _succ: list[float] = field(default_factory=list, repr=False)
    _trials: list[float] = field(default_factory=list, repr=False)
    _steps: int = field(default=0, repr=False)

    def __post_init__(self) -> None:
        if self.max_draft < 1 or not 0 <= self.min_draft <= self.max_draft:
            raise ValueError("need max_draft >= 1 and 0 <= min_draft <= max_draft")
        if not 0 < self.prior_accept < 1 or self.prior_strength <= 0 or not 0 < self.decay <= 1:
            raise ValueError("prior_accept in (0, 1), prior_strength > 0 and decay in (0, 1] are required")
        self._succ = [0.0] * self.max_draft
        self._trials = [0.0] * self.max_draft

    @classmethod
    def for_model(cls, model: M63Omni, *, max_draft: Optional[int] = None, min_draft: Optional[int] = None,
                  batch: int = 1, **kw) -> "AdaptiveDraftPolicy":
        """A policy with the MoE expert-byte cost model of ``model`` (cap: ``mtp.draft_tokens``)."""
        mtp = model.cfg.mtp
        cap = mtp.draft_tokens if max_draft is None else max_draft
        low = min(mtp.adaptive_min_draft, cap) if min_draft is None else min_draft
        from ..model.manifest import build_manifest

        man = build_manifest(model.cfg, model)
        costs = [moe_verify_cost(model, k, batch=batch, manifest=man) for k in range(cap + 1)]
        return cls(cap, low, step_cost=costs.__getitem__, **kw)

    def acceptance(self) -> list[float]:
        """Current conditional acceptance estimate per depth."""
        a, n = self.prior_accept * self.prior_strength, self.prior_strength
        return [(s + a) / (t + n) for s, t in zip(self._succ, self._trials)]

    def survival(self) -> list[float]:
        out, s = [], 1.0
        for a in self.acceptance():
            s *= a
            out.append(s)
        return out

    def expected_tokens(self, k: int) -> float:
        return 1.0 + sum(self.survival()[:k])

    def choose(self) -> int:
        self._steps += 1
        if self.explore_every and self._steps % self.explore_every == 0:
            return self.max_draft
        best_k, best = self.min_draft, -math.inf
        for k in range(self.min_draft, self.max_draft + 1):
            v = self.expected_tokens(k) / self.step_cost(k)
            if v > best + 1e-12:
                best_k, best = k, v
        return best_k

    def update(self, drafted: int, accepted: int) -> None:
        """Record a step: depths ``1..accepted`` were accepted, depth ``accepted + 1`` (if drafted) was rejected."""
        for j in range(min(drafted, accepted + 1)):
            self._succ[j] = self.decay * self._succ[j] + (1.0 if j < accepted else 0.0)
            self._trials[j] = self.decay * self._trials[j] + 1.0


def _sample(logits: torch.Tensor, temperature: float, gen: Optional[torch.Generator]) -> torch.Tensor:
    if temperature <= 0:
        return logits.argmax(-1)
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    return torch.multinomial(probs, 1, generator=gen).squeeze(-1)


@dataclass
class MTPCache:
    """Per-depth MTP attention KV and outputs for *committed* positions only.

    Depth ``j`` (1-based) at position ``i`` is committed once its inputs are final:
    depth ``j-1``'s output at ``i`` and token ``x_{i+j}``. With ``L`` committed
    transcript positions plus the target's next token ``x_L``, depth ``j`` commits
    positions ``< max(0, L - j + 1)``; its remaining positions (the last ``j - 1``,
    or all ``L`` when the transcript is that short) depend on drafts and are computed
    functionally on top of the cache, never stored, so a rejected draft needs no MTP
    rollback.
    """

    states: list = field(default_factory=list)  # per depth: Optional[KVLayerState]
    hidden: list = field(default_factory=list)  # per depth: committed outputs [n_j, d] (input to depth j+1)
    n: list = field(default_factory=list)  # per depth: committed positions

    def ensure(self, depth: int) -> None:
        while len(self.n) < depth:
            self.states.append(None)
            self.hidden.append(None)
            self.n.append(0)


def _stream_at(n: int, length: int, device: torch.device):
    if n == 0:
        return resolve_stream(1, length, device)
    pseudo = HybridCache(layers=[], next_pos=n, last_seg=torch.zeros(1, dtype=torch.long, device=device),
                         next_rope=torch.tensor([n], device=device))
    return resolve_stream(1, length, device, pseudo)


def _emit(model: M63Omni, h: torch.Tensor, temperature: float, gen: Optional[torch.Generator]):
    logits = model.logits(h)
    tok = _sample(logits, temperature, gen)
    return tok, (torch.softmax(logits.float() / temperature, -1) if temperature > 0 else None)


def _embed(model: M63Omni, ext: list[int], ext_trust: Optional[list[int]], a: int, b: int, dev) -> torch.Tensor:
    """MTP next-token embeddings of ``ext[a:b]`` with the same trust conditioning as training."""
    tok = torch.tensor([ext[a:b]], device=dev)
    return model.embed_tokens(tok, None if ext_trust is None else torch.tensor([ext_trust[a:b]], device=dev))


def _draft_cached(model: M63Omni, mc: MTPCache, hidden: torch.Tensor, ids: list[int], k: int, temperature: float,
                  gen: Optional[torch.Generator], trust: Optional[list[int]] = None
                  ) -> tuple[list[int], list[Optional[torch.Tensor]], int]:
    """Draft ``k`` tokens, one per MTP depth, reusing committed MTP state.

    ``hidden``: [L, d] target hidden_raw for the committed positions; ``ids``: the
    L+1 transcript tokens (the last is the target's chosen next token); ``trust``: their
    trust ids (None = all USER). Equal to :func:`_draft` (full recompute); returns
    ``(drafts, draft probs, MTP positions computed)``.
    """
    L, dev = hidden.shape[0], hidden.device
    mc.ensure(k)
    ext = list(ids)
    ext_trust = None if trust is None else list(trust)
    drafts: list[int] = []
    qs: list[Optional[torch.Tensor]] = []
    spec_prev = hidden.new_zeros(0, hidden.shape[1])  # depth j-1 outputs at its speculative positions
    computed = 0
    for j in range(1, k + 1):
        mod = model.mtp.at(j)
        prev = hidden if j == 1 else mc.hidden[j - 2]  # None while depth j-1 has committed nothing
        c, n = max(0, L - j + 1), mc.n[j - 1]  # depth j commits positions [0, c)
        if c > n:
            out, mc.states[j - 1] = mod(prev[n:c].unsqueeze(0), _embed(model, ext, ext_trust, n + j, c + j, dev),
                                        _stream_at(n, c - n, dev), mc.states[j - 1])
            mc.hidden[j - 1] = out[0] if mc.hidden[j - 1] is None else torch.cat([mc.hidden[j - 1], out[0]], 0)
            mc.n[j - 1] = c
            computed += c - n
        if j == 1:
            spec, h_last = spec_prev, mc.hidden[0][-1]
        else:  # positions c..L-1: depth j-1 committed up to its own count (c or c + 1), speculative after
            spec_in = spec_prev if prev is None else torch.cat([prev[c:], spec_prev], 0)
            out, _ = mod(spec_in.unsqueeze(0), _embed(model, ext, ext_trust, c + j, L + j, dev),
                         _stream_at(c, L - c, dev), mc.states[j - 1])
            spec, h_last = out[0], out[0, -1]
            computed += L - c
        t, q = _emit(model, h_last, temperature, gen)
        drafts.append(int(t))
        qs.append(q)
        ext.append(int(t))
        if ext_trust is not None:
            ext_trust.append(USER_ID)
        spec_prev = spec
    return drafts, qs, computed


@torch.no_grad()
def generate(
    model: M63Omni,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    *,
    draft_tokens: int = 0,
    temperature: float = 0.0,
    memory: Optional[dict[int, MemoryState]] = None,
    memory_enabled: bool = True,
    cache: Optional[HybridCache] = None,
    generator: Optional[torch.Generator] = None,
    eos_id: Optional[int] = None,
    use_mtp_cache: bool = True,
    loop_passes: Optional[int] = None,
    adaptive: Union[None, bool, AdaptiveDraftPolicy] = None,
    trust_ids: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, HybridCache, SpecStats]:
    """Generate for a single sequence (B=1). Returns (new token IDs [n], final cache, stats).

    The returned cache holds exactly the prompt plus the returned tokens, on every path; with ``eos_id`` the
    output ends at the first EOS, and that EOS is committed to the cache (as :meth:`Session.generate` feeds it),
    while accepted drafts after it are not. Neural memory is read-only throughout (states are marked frozen).
    ``use_mtp_cache=False`` selects the full-recompute drafter (the reference).
    ``adaptive``: an :class:`AdaptiveDraftPolicy`, ``True`` for one built from the model, ``False`` for a fixed
    ``draft_tokens``; ``None`` follows ``mtp.adaptive_draft``. ``draft_tokens`` caps the adaptive choice.
    ``trust_ids [1, T]`` labels the prompt for trust conditioning; generated tokens are USER.
    """
    if prompt_ids.shape[0] != 1:
        raise ValueError("reference speculative decoder supports batch size 1")
    if draft_tokens and model.mtp is None:
        raise ValueError("model has no MTP module")
    if model.mtp is not None and draft_tokens > model.mtp.depth:
        raise ValueError(f"draft_tokens={draft_tokens} exceeds the trained MTP depth {model.mtp.depth}")
    policy = _resolve_policy(model, draft_tokens, adaptive)
    frozen = None
    if memory is not None:
        frozen = {i: MemoryState(**{**s.__dict__, "frozen": True}) for i, s in memory.items()}
    stats = SpecStats()
    out = model.forward(prompt_ids, cache=cache, use_cache=True, memory=frozen, memory_enabled=memory_enabled,
                        loop_passes=loop_passes, trust_ids=trust_ids)
    stats.target_forwards += 1
    cache = out.cache
    if draft_tokens and cache is not None and cache.next_pos != prompt_ids.shape[1]:
        raise ValueError("speculative drafting needs the full transcript; pass the whole prompt without a prior cache")
    hist_ids = list(prompt_ids[0].tolist())
    hist_trust = None if trust_ids is None else list(trust_ids[0].tolist())

    def trust_kw(t: Optional[list[int]]) -> dict:  # the drafter sees the next token too, generated (USER)
        return {} if t is None else {"trust": t + [USER_ID]}
    hist_h = [out.hidden_raw[0]]
    next_tok = _sample(out.logits[0, -1], temperature, generator)
    mtp_cache = MTPCache()
    produced: list[int] = []
    while len(produced) < max_new_tokens:
        produced.append(int(next_tok))
        if len(produced) >= max_new_tokens or (eos_id is not None and int(next_tok) == eos_id):
            # commit the final token (an EOS included) to the cache so the cache matches the transcript
            o = model.forward(next_tok.view(1, 1), cache=cache, use_cache=True, memory=frozen, memory_enabled=memory_enabled)
            stats.target_forwards += 1
            cache = o.cache
            hist_ids.append(int(next_tok))
            break
        k = min(draft_tokens, max_new_tokens - len(produced))
        if policy is not None and k:
            k = min(k, policy.choose())
        H = torch.cat(hist_h, 0)
        if k == 0:
            drafts, q_probs = [], []
        elif use_mtp_cache:
            drafts, q_probs, computed = _draft_cached(model, mtp_cache, H, hist_ids + [int(next_tok)], k, temperature,
                                                      generator, **trust_kw(hist_trust))
            stats.mtp_positions += computed
        else:
            stats.mtp_positions += H.shape[0] * k
            drafts, q_probs = _draft(model, H, hist_ids + [int(next_tok)], k, temperature, generator, **trust_kw(hist_trust))
        stats.drafted += len(drafts)
        snapshot = cache.clone()
        block = torch.tensor([[int(next_tok)] + drafts], device=prompt_ids.device)
        o = model.forward(block, cache=cache, use_cache=True, memory=frozen, memory_enabled=memory_enabled)
        stats.target_forwards += 1
        stats.steps += 1
        n_acc, replacement = _verify(o.logits[0], drafts, q_probs, temperature, generator)
        stats.accepted += n_acc
        stats.accept_history.append(n_acc)
        stats.draft_history.append(len(drafts))
        if policy is not None and drafts:
            policy.update(len(drafts), n_acc)
        accepted = [int(next_tok)] + drafts[:n_acc]
        hit_eos = eos_id is not None and eos_id in accepted
        if hit_eos:  # the transcript ends at the EOS: accepted drafts after it are dropped, cache included
            accepted = accepted[: accepted.index(eos_id) + 1]
        if len(accepted) == 1 + len(drafts):
            cache = o.cache
            hist_h.append(o.hidden_raw[0])
        else:
            stats.rollbacks += 1
            cache = snapshot
            o2 = model.forward(torch.tensor([accepted], device=prompt_ids.device), cache=cache, use_cache=True,
                               memory=frozen, memory_enabled=memory_enabled)
            stats.target_forwards += 1
            cache = o2.cache
            hist_h.append(o2.hidden_raw[0])
        hist_ids.extend(accepted)
        if hist_trust is not None:
            hist_trust.extend([USER_ID] * len(accepted))
        produced.extend(accepted[1:])
        next_tok = replacement
        if hit_eos:
            break
    produced = produced[:max_new_tokens]
    return torch.tensor(produced, dtype=torch.long), cache, stats


def _resolve_policy(model: M63Omni, draft_tokens: int,
                    adaptive: Union[None, bool, AdaptiveDraftPolicy]) -> Optional[AdaptiveDraftPolicy]:
    if adaptive is None:
        adaptive = model.cfg.mtp.adaptive_draft
    if isinstance(adaptive, AdaptiveDraftPolicy):
        if model.mtp is None or adaptive.max_draft > model.mtp.depth:
            raise ValueError(f"adaptive max_draft={adaptive.max_draft} exceeds the trained MTP depth")
        return adaptive
    if not adaptive or not draft_tokens:
        return None
    return AdaptiveDraftPolicy.for_model(model, max_draft=draft_tokens)


def acceptance_lengths(stats: Sequence[SpecStats]) -> list[float]:
    """Mean acceptance length per run (for the post-quantisation acceptance gate)."""
    return [s.mean_acceptance_length for s in stats]


def _draft(model: M63Omni, hidden: torch.Tensor, ids: list[int], k: int, temperature: float,
           gen: Optional[torch.Generator], trust: Optional[list[int]] = None) -> tuple[list[int], list[Optional[torch.Tensor]]]:
    """Reference drafter: recompute every MTP depth over the whole transcript.

    ``hidden``: [L, d] target hidden_raw for positions 0..L-1; ``ids``: L+1 tokens
    (the last is the target's chosen next token). Draft ``j`` comes from depth
    ``j`` at the last position, which fuses depth ``j-1``'s output with token
    ``x_{L-1+j}`` (the target's token for ``j = 1``, draft ``j-1`` after that).
    """
    drafts: list[int] = []
    qs: list[Optional[torch.Tensor]] = []
    L, dev = hidden.shape[0], hidden.device
    h, ext = hidden.unsqueeze(0), list(ids)
    ext_trust = None if trust is None else list(trust)
    for j in range(1, k + 1):
        h, _ = model.mtp.at(j)(h, _embed(model, ext, ext_trust, j, L + j, dev), resolve_stream(1, L, dev))
        t, q = _emit(model, h[0, -1], temperature, gen)
        drafts.append(int(t))
        qs.append(q)
        ext.append(int(t))
        if ext_trust is not None:
            ext_trust.append(USER_ID)
    return drafts, qs


def _verify(target_logits: torch.Tensor, drafts: list[int], q_probs: list[Optional[torch.Tensor]],
            temperature: float, gen: Optional[torch.Generator]) -> tuple[int, torch.Tensor]:
    """Returns (number of accepted drafts, the token to emit after them).

    Greedy: accept while the draft equals the target argmax. Stochastic: standard
    speculative sampling (accept with min(1, p/q), else resample from
    norm(max(0, p - q))), which preserves the target distribution exactly.
    """
    for j, d in enumerate(drafts):
        if temperature <= 0:
            pred = target_logits[j].argmax(-1)
            if int(pred) != d:
                return j, pred
            continue
        p = torch.softmax(target_logits[j].float() / temperature, -1)
        q = q_probs[j]
        ratio = (p[d] / q[d].clamp(min=1e-12)).clamp(max=1.0)
        u = torch.rand((), generator=gen)
        if u > ratio:
            resid = (p - q).clamp(min=0)
            resid = resid / resid.sum() if resid.sum() > 0 else p
            return j, torch.multinomial(resid, 1, generator=gen).squeeze(-1)
    last = target_logits[len(drafts)]
    return len(drafts), _sample(last, temperature, gen)
