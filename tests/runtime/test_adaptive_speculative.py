"""Adaptive MTP draft length (docs/RESEARCH_2026-12.md §11, Track G G4): exactness is unchanged, k follows acceptance."""

import math

import pytest
import torch

from m63_omni.config import ConfigError, blueprint, reference, tiny
from m63_omni.model.m63 import M63Omni
from m63_omni.runtime import speculative
from m63_omni.runtime.speculative import AdaptiveDraftPolicy, SpecStats, expected_distinct_experts, moe_verify_cost


@pytest.fixture(scope="module")
def deep():
    torch.manual_seed(0)
    c = tiny(multimodal={"enabled": False}, mtp={"layers": 3, "draft_tokens": 3, "share_weights": True})
    return c, M63Omni(c).eval()


def _ids(cfg, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, cfg.model.vocab_size - cfg.model.special_tokens, (1, n), generator=g)


# ------------------------------------------------------------------- policy
def test_expert_byte_arithmetic_matches_the_research():
    assert expected_distinct_experts(64, 2, 2) == pytest.approx(3.94, abs=0.01)  # k = 1 drafts 2 tokens
    assert expected_distinct_experts(64, 2, 4) == pytest.approx(7.63, abs=0.01)  # k = 3 drafts 4 tokens
    with torch.device("meta"):
        m = M63Omni(blueprint())  # the research's arithmetic is for the blueprint's 64 x 1536 top-2
        ref = M63Omni(reference())
    costs = [moe_verify_cost(m, k) for k in range(4)]
    assert costs[0] == 1.0 and all(a < b for a, b in zip(costs, costs[1:]))
    assert 1.3 < costs[1] < 1.6 and 2.0 < costs[3] < 2.5  # verification + one MTP depth and the head per draft
    # decision 24's top-6 of 160 touches more distinct experts per verified token: drafts cost a little more
    ref_costs = [moe_verify_cost(ref, k) for k in range(4)]
    assert ref_costs[0] == 1.0 and all(r > c for r, c in zip(ref_costs[1:], costs[1:])) and ref_costs[3] < 2.7


def test_policy_maximises_expected_tokens_per_unit_cost():
    p = AdaptiveDraftPolicy(3, 1, step_cost=lambda k: 1.0 + 0.45 * k, explore_every=0)
    assert p.choose() == 1  # prior acceptance 0.6 does not pay for deeper drafts at this cost
    for _ in range(40):
        p.update(3, 3)  # every draft accepted
    assert p.acceptance()[0] > 0.9 and p.choose() == 3
    for _ in range(40):
        p.update(3, 0)  # first draft always rejected
    assert p.acceptance()[0] < 0.15 and p.choose() == 1  # never below min_draft (decayed counts + prior)
    zero = AdaptiveDraftPolicy(3, 0, step_cost=lambda k: 1.0 + 0.45 * k, explore_every=0)
    for _ in range(40):
        zero.update(1, 0)
    assert zero.choose() == 0  # acceptance collapsed: fall back to target-only steps


def test_update_counts_only_depths_that_were_evaluated():
    p = AdaptiveDraftPolicy(3, 1, decay=1.0)
    p.update(3, 1)  # depth 1 accepted, depth 2 rejected, depth 3 never evaluated
    assert p._trials == [1.0, 1.0, 0.0] and p._succ == [1.0, 0.0, 0.0]
    p.update(2, 2)  # both drafted depths accepted
    assert p._trials == [2.0, 2.0, 0.0] and p._succ == [2.0, 1.0, 0.0]
    s = p.survival()
    assert s[0] > s[1] > s[2] and math.isclose(p.expected_tokens(2), 1 + s[0] + s[1])


def test_exploration_refreshes_deep_depths():
    p = AdaptiveDraftPolicy(3, 1, step_cost=lambda k: 1.0 + 5.0 * k, explore_every=4)
    assert [p.choose() for _ in range(8)] == [1, 1, 1, 3, 1, 1, 1, 3]


def test_policy_validation():
    for kw in ({"max_draft": 0}, {"max_draft": 2, "min_draft": 3}, {"max_draft": 2, "decay": 0.0},
               {"max_draft": 2, "prior_accept": 1.0}):
        with pytest.raises(ValueError):
            AdaptiveDraftPolicy(**kw)


# ---------------------------------------------------------------- exactness
def test_off_by_default_fixed_k(deep):
    cfg, model = deep
    assert not cfg.mtp.adaptive_draft
    _, _, st = speculative.generate(model, _ids(cfg, 10), 9, draft_tokens=2)
    assert set(st.draft_history[:-1]) == {2}


@pytest.mark.parametrize("use_cache", [True, False])
def test_greedy_adaptive_equals_target_only(deep, use_cache):
    cfg, model = deep
    p = _ids(cfg, 14)
    ref, cref, _ = speculative.generate(model, p, 16, draft_tokens=0)
    policy = AdaptiveDraftPolicy(3, 1, step_cost=lambda k: 1.0 + 0.45 * k, explore_every=3)  # starts at k = 1
    out, cout, st = speculative.generate(model, p, 16, draft_tokens=3, adaptive=policy, use_mtp_cache=use_cache)
    assert out.tolist() == ref.tolist() and cout.next_pos == cref.next_pos
    assert len(set(st.draft_history)) > 1  # k really varied
    nxt = torch.tensor([[out[-1]]])
    with torch.no_grad():
        torch.testing.assert_close(model.step(nxt, cout).logits, model.step(nxt, cref).logits, atol=1e-5, rtol=1e-5)


def test_varying_k_keeps_the_mtp_cache_equal_to_full_recompute(deep):
    cfg, model = deep
    p = _ids(cfg, 20, seed=2)
    runs = []
    for use_cache in (False, True):
        policy = AdaptiveDraftPolicy(3, 1, step_cost=lambda k: 1.0 + 0.45 * k, explore_every=2)
        runs.append(speculative.generate(model, p, 18, draft_tokens=3, temperature=1.0, adaptive=policy,
                                         use_mtp_cache=use_cache, generator=torch.Generator().manual_seed(5)))
    (a, _, sa), (b, _, sb) = runs
    assert a.tolist() == b.tolist() and sa.draft_history == sb.draft_history and sa.accept_history == sb.accept_history
    assert len(set(sa.draft_history)) > 1


def test_rejected_drafts_drive_k_down_and_still_roll_back(deep, monkeypatch):
    cfg, model = deep
    real = speculative._draft_cached

    def bad(m, mc, h, nxt, k, t, g):
        d, q, n = real(m, mc, h, nxt, k, t, g)
        return [(x + 1) % 50 for x in d], q, n  # always wrong

    monkeypatch.setattr(speculative, "_draft_cached", bad)
    p = _ids(cfg, 9)
    ref, cref, _ = speculative.generate(model, p, 12, draft_tokens=0)
    policy = AdaptiveDraftPolicy.for_model(model, max_draft=3, min_draft=1, explore_every=0)
    out, cout, st = speculative.generate(model, p, 12, draft_tokens=3, adaptive=policy)
    assert out.tolist() == ref.tolist() and st.rollbacks > 0 and st.accepted == 0
    assert st.draft_history[-2] == 1 and policy.acceptance()[0] < 0.6


def test_config_switch_builds_a_policy_from_the_model():
    torch.manual_seed(0)
    c = tiny(multimodal={"enabled": False}, mtp={"layers": 2, "draft_tokens": 2, "adaptive_draft": True})
    m = M63Omni(c).eval()
    p = _ids(c, 8)
    out, _, st = speculative.generate(m, p, 10, draft_tokens=2)
    ref, _, _ = speculative.generate(m, p, 10, draft_tokens=0)
    assert out.tolist() == ref.tolist() and st.draft_history and max(st.draft_history) <= 2
    fixed = speculative.generate(m, p, 10, draft_tokens=2, adaptive=False)[2]
    assert set(fixed.draft_history[:-1]) == {2}
    with pytest.raises(ValueError, match="trained MTP depth"):
        speculative.generate(m, p, 4, draft_tokens=2, adaptive=AdaptiveDraftPolicy(3))


def test_sampled_adaptive_is_seeded_and_mean_acceptance_length_is_reported(deep):
    cfg, model = deep
    p = _ids(cfg, 8)
    runs = [speculative.generate(model, p, 10, draft_tokens=3, temperature=1.0, generator=torch.Generator().manual_seed(3),
                                 adaptive=AdaptiveDraftPolicy(3, 1, step_cost=lambda k: 1 + 0.2 * k)) for _ in range(2)]
    assert runs[0][0].tolist() == runs[1][0].tolist()
    st: SpecStats = runs[0][2]
    assert st.mean_acceptance_length == pytest.approx((st.accepted + st.steps) / st.steps)
    assert speculative.acceptance_lengths([st]) == [st.mean_acceptance_length]


@pytest.mark.parametrize("override, message", [
    ({"adaptive_draft": True, "draft_tokens": 0}, "adaptive_draft"),
    ({"adaptive_draft": True, "adaptive_min_draft": 2}, "adaptive_min_draft"),
    ({"adaptive_min_draft": -1}, "adaptive_min_draft"),
])
def test_adaptive_config_validation(override, message):
    with pytest.raises(ConfigError, match=message):
        tiny(mtp=override)


@pytest.mark.slow
def test_sampled_adaptive_preserves_the_target_distribution():
    """Homogeneity of the 2nd and 3rd tokens: target-only vs adaptive-k speculative (chi-square, alpha 0.001)."""
    def chi2_critical(df: int, z: float = 3.0902) -> float:  # Wilson-Hilferty, alpha = 0.001
        a = 2.0 / (9.0 * df)
        return df * (1.0 - a + z * math.sqrt(a)) ** 3

    torch.manual_seed(0)
    cfg = tiny(model={"vocab_size": 80, "special_tokens": 64}, multimodal={"enabled": False},
               mtp={"layers": 2, "draft_tokens": 2})
    m = M63Omni(cfg).eval()
    with torch.no_grad():
        m.embed.weight.mul_(8.0)
    prompt = torch.randint(0, 16, (1, 6), generator=torch.Generator().manual_seed(1))
    N, V = 2500, cfg.model.vocab_size
    counts = torch.zeros(2, 2, V)
    for arm in (0, 1):
        g = torch.Generator().manual_seed(200 + arm)
        policy = AdaptiveDraftPolicy(2, 0, step_cost=lambda k: 1 + 0.3 * k, explore_every=3)
        for _ in range(N):
            kw = {"draft_tokens": 0} if arm == 0 else {"draft_tokens": 2, "adaptive": policy}
            out, _, _ = speculative.generate(m, prompt, 3, temperature=1.0, generator=g, **kw)
            counts[arm, 0, out[1]] += 1
            counts[arm, 1, out[2]] += 1
    for pos in range(2):
        a, b = counts[0, pos], counts[1, pos]
        keep = (a + b) >= 10
        a, b = torch.cat([a[keep], a[~keep].sum(0, keepdim=True)]), torch.cat([b[keep], b[~keep].sum(0, keepdim=True)])
        tot = a + b
        nz = tot > 0
        ea, eb = tot * (a.sum() / tot.sum()), tot * (b.sum() / tot.sum())
        stat = float((((a - ea) ** 2 / ea.clamp(min=1e-9)) + ((b - eb) ** 2 / eb.clamp(min=1e-9)))[nz].sum())
        assert stat < chi2_critical(int(nz.sum()) - 1), (pos, stat)
