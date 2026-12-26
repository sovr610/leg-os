"""NoPE global layers behind the post-SFT termination gate (docs/RESEARCH_2026-12.md §4.4, §14 #21)."""

import pytest
import torch

from m63_omni.config import reference, tiny
from m63_omni.eval.termination import (
    POST_SFT_TERMINATION,
    TerminationGate,
    gate_nope_candidate,
    greedy_generations,
    is_looping,
    required_post_sft_gates,
    termination_stats,
)
from m63_omni.model.attention import GatedGQA
from m63_omni.model.cache import resolve_stream
from m63_omni.model.m63 import M63Omni


def _nope():
    return tiny(multimodal={"enabled": False}, attention={"rotary_dims": 0})


def test_nope_attention_ignores_rope_positions():
    cfg = _nope().attention
    torch.manual_seed(0)
    layer = GatedGQA(64, cfg).eval()
    x = torch.randn(1, 9, 64)
    idx = resolve_stream(1, 9, x.device)
    shifted = resolve_stream(1, 9, x.device, position_ids=torch.arange(100, 127, 3).view(1, 9))  # new distances
    with torch.no_grad():
        a, _ = layer(x, idx)
        b, _ = layer(x, shifted)
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        rope = GatedGQA(64, tiny().attention).eval()
        rope.load_state_dict(layer.state_dict())
        assert not torch.allclose(rope(x, idx)[0], rope(x, shifted)[0])  # the RoPE layer does depend on them


def test_nope_backbone_prefill_decode_and_causality(rand_ids):
    cfg = _nope()
    torch.manual_seed(0)
    model = M63Omni(cfg).eval()
    ids = rand_ids(cfg, 2, 31)
    with torch.no_grad():
        full = model(ids).logits
        out = model(ids[:, :12], use_cache=True)
        cache, pieces = out.cache, [out.logits]
        for t in range(12, 31):
            o = model.step(ids[:, t : t + 1], cache)
            cache = o.cache
            pieces.append(o.logits)
        alt = ids.clone()
        alt[:, 20:] = rand_ids(cfg, 2, 11, seed=4)
        prefix = model(alt).logits[:, :20]
    torch.testing.assert_close(torch.cat(pieces, 1), full, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(prefix, full[:, :20], atol=1e-6, rtol=0)


def test_only_nope_configs_need_the_termination_gate():
    assert required_post_sft_gates(reference()) == []
    assert required_post_sft_gates(reference().replace(attention={"rotary_dims": 0})) == [POST_SFT_TERMINATION]


def test_loop_detection():
    assert is_looping([1, 2, 3] + [7, 8] * 4)
    assert is_looping([5] * 4)
    assert not is_looping([1, 2, 3, 4, 5, 6, 7, 8, 9])
    assert not is_looping([7, 8] * 3)  # three copies is below the default four


def test_termination_stats_count_endless_and_looping_generations():
    eos = 2
    gens = [[5, 6, eos], [9] * 8, [1, 3, 4, 5, 6, 7, 8, 9], [4, 5, eos, 9]]
    s = termination_stats(gens, eos_id=eos, max_new_tokens=8)
    assert s.endless == [False, True, True, False]
    assert s.looping == [False, True, False, False]
    assert s.lengths == [2, 8, 8, 2] and s.endless_rate == 0.5 and s.loop_rate == 0.25
    with pytest.raises(ValueError, match="more than max_new_tokens"):
        termination_stats([[1] * 9], eos_id=eos, max_new_tokens=8)


def _stats(n, endless):
    return termination_stats([[3] * 16 if i < endless else [3, 2] for i in range(n)], eos_id=2, max_new_tokens=16)


def test_gate_passes_fails_or_is_inconclusive():
    gate = TerminationGate()
    control = _stats(400, 4)  # 1% endless
    ok = gate.evaluate(_stats(400, 4), control)
    assert ok.verdict == "pass" and ok.passed
    bad = gate.evaluate(_stats(400, 40), control)  # 10% endless: Qwen's failure mode
    assert bad.verdict == "fail" and any("endless rate" in r for r in bad.reasons)
    few = gate.evaluate(_stats(50, 1), _stats(50, 1))
    assert few.verdict == "inconclusive" and any("prompts" in r for r in few.reasons)
    with pytest.raises(ValueError, match="paired"):
        gate.evaluate(_stats(10, 1), _stats(11, 1))


def test_gate_applies_only_to_nope_configs():
    nope = reference().replace(attention={"rotary_dims": 0})
    assert gate_nope_candidate(nope, _stats(300, 3), _stats(300, 3)).passed
    with pytest.raises(ValueError, match="does not need"):
        gate_nope_candidate(reference(), _stats(300, 3), _stats(300, 3))


def test_greedy_generations_stop_at_eos_or_the_cap(rand_ids):
    cfg = _nope()
    torch.manual_seed(0)
    model = M63Omni(cfg).eval()
    prompts = rand_ids(cfg, 3, 6).tolist()
    gens = greedy_generations(model, prompts, eos_id=-1, max_new_tokens=5)  # an id the model never emits
    s = termination_stats(gens, eos_id=-1, max_new_tokens=5)
    assert [len(g) for g in gens] == [5, 5, 5] and s.endless_rate == 1.0
    first = gens[0][0]
    stopped = greedy_generations(model, prompts[:1], eos_id=first, max_new_tokens=5)
    assert stopped == [[first]]
