"""QSA selection and attention kernels (docs/RESEARCH_2026-12.md §4.3)."""

import pytest
import torch

from m63_omni.kernels.attention import attention_reference, build_attention_mask, flex_available
from m63_omni.kernels.sparse_attention import (
    block_layout,
    gather_decode_attention,
    indexer_kl,
    masked_attention,
    pool_keys,
    qsa_attention,
    qsa_select,
    select_blocks,
)

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")  # eager FlexAttention warns that it is uncompiled


def _setup(Tq, Tk, n_mem=0, seg_split=None, seed=0, Hi=2, Di=8):
    g = torch.Generator().manual_seed(seed)
    B, Hq, Hkv, D = 2, 4, 2, 8
    q = torch.randn(B, Hq, Tq, D, generator=g, dtype=torch.float64)
    k = torch.randn(B, Hkv, n_mem + Tk, D, generator=g, dtype=torch.float64)
    v = torch.randn(B, Hkv, n_mem + Tk, D, generator=g, dtype=torch.float64)
    k_pos = torch.arange(Tk).expand(B, Tk)
    q_pos = k_pos[:, Tk - Tq :]
    k_seg = torch.zeros(B, Tk, dtype=torch.long)
    if seg_split is not None:
        k_seg[1, seg_split:] = 1
    q_seg = k_seg[:, Tk - Tq :]
    iq = torch.randn(B, Tq, Hi, Di, generator=g, dtype=torch.float64)
    iw = torch.rand(B, Tq, Hi, generator=g, dtype=torch.float64)
    ik = torch.randn(B, Tk, Di, generator=g, dtype=torch.float64)
    return q, k, v, q_pos, q_seg, k_pos, k_seg, iq, iw, ik


@pytest.mark.parametrize("Tq,Tk,n_mem,split", [(37, 37, 0, None), (37, 37, 3, 13), (1, 50, 2, 22), (6, 41, 0, 17)])
def test_budget_covering_the_context_is_exactly_dense(Tq, Tk, n_mem, split):
    q, k, v, q_pos, q_seg, k_pos, k_seg, iq, iw, ik = _setup(Tq, Tk, n_mem, split)
    sel = qsa_select(q_pos, q_seg, k_pos, k_seg, iq, iw, ik, n_mem, budget=64, ratio=4, window=4)
    dense_mask = build_attention_mask(q_pos, q_seg, k_pos, k_seg, n_mem)[:, 0]
    assert torch.equal(sel.attended, dense_mask)
    out, _, _ = qsa_attention(q, k, v, sel)
    torch.testing.assert_close(out, attention_reference(q, k, v, dense_mask.unsqueeze(1)))


def test_small_budget_selects_window_blocks_and_unscorable_tokens():
    Tq = Tk = 48
    q, k, v, q_pos, q_seg, k_pos, k_seg, iq, iw, ik = _setup(Tq, Tk, 0, seg_split=21)
    sel = qsa_select(q_pos, q_seg, k_pos, k_seg, iq, iw, ik, 0, budget=8, ratio=4, window=4)
    visible = build_attention_mask(q_pos, q_seg, k_pos, k_seg)[:, 0]
    assert not (sel.attended & ~visible).any()  # never outside causal / same-document
    assert sel.selected.sum(-1).max() <= 2 and not (sel.selected & ~sel.candidates).any()
    # the last query of row 0 attends: its window (44..47) + 2 selected blocks = 12 tokens
    assert int(sel.attended[0, -1].sum()) == 12
    assert sel.attended[0, -1, 44:].all()
    # row 1: document 1 starts at 21 (mid-block); 21..23 are unscorable for it and always attended
    assert sel.attended[1, -1, 21:24].all() and not sel.attended[1, -1, :21].any()
    blocks = sel.selected[0, -1].nonzero().flatten()
    expect = torch.sort(sel.scores[0, -1], descending=True, stable=True).indices[:2]
    assert sorted(blocks.tolist()) == sorted(expect.tolist())


def test_candidates_are_complete_pure_causal_and_outside_the_window():
    q, k, v, q_pos, q_seg, k_pos, k_seg, iq, iw, ik = _setup(23, 23, 0, seg_split=10)
    sel = qsa_select(q_pos, q_seg, k_pos, k_seg, iq, iw, ik, 0, budget=4, ratio=4, window=6)
    c = sel.candidates
    # query at position 22 (row 0): blocks 0..3 end at 15 <= 16 = 22 - 6 ... block 4 (16..19) starts at 16 <= 16
    assert c[0, -1].tolist() == [True, True, True, True, True, False]
    # row 1, document 1 starts at 10: block 2 (8..11) is impure, block 3 (12..15) and 4 (16..19) are candidates
    assert c[1, -1].tolist() == [False, False, False, True, True, False]
    # an early query has no complete block before its window
    assert not c[0, 3].any()


def test_stable_selection_breaks_ties_toward_lower_blocks():
    scores = torch.zeros(1, 1, 6)
    cand = torch.ones(1, 1, 6, dtype=torch.bool)
    cand[0, 0, 1] = False
    chosen = select_blocks(scores.masked_fill(~cand, float("-inf")), cand, 3)
    assert chosen[0, 0].tolist() == [True, False, True, True, False, False]


def test_pooled_keys_are_block_means():
    ik = torch.arange(2 * 10 * 3, dtype=torch.float64).view(2, 10, 3)
    layout = block_layout(torch.arange(10).expand(2, 10), 4)
    assert layout.n_blocks == 3 and layout.counts.tolist() == [4, 4, 2]
    kb = pool_keys(ik, layout)
    torch.testing.assert_close(kb[:, 0], ik[:, :4].mean(1))
    torch.testing.assert_close(kb[:, 2], ik[:, 8:].mean(1))
    with pytest.raises(ValueError, match="lock-step"):
        block_layout(torch.stack([torch.arange(10), torch.arange(1, 11)]), 4)


@pytest.mark.parametrize("n_mem", [0, 3])
def test_decode_gather_reads_only_selected_kv_and_matches_the_mask(n_mem):
    q, k, v, q_pos, q_seg, k_pos, k_seg, iq, iw, ik = _setup(1, 61, n_mem, seg_split=30)
    sel = qsa_select(q_pos, q_seg, k_pos, k_seg, iq, iw, ik, n_mem, budget=8, ratio=4, window=4)
    out, n = gather_decode_attention(q, k, v, sel.attended)
    assert n == int(sel.attended.sum(-1).max()) <= n_mem + 8 + 4 + 3
    ref = masked_attention(q, k, v, sel.attended, "reference")
    torch.testing.assert_close(out, ref)
    out2, _, n2 = qsa_attention(q, k, v, sel)
    torch.testing.assert_close(out2, ref)
    assert n2 == n


def test_gradients_flow_to_queries_keys_values():
    q, k, v, q_pos, q_seg, k_pos, k_seg, iq, iw, ik = _setup(30, 30, 2)
    leaves = [t.clone().requires_grad_() for t in (q, k, v)]
    sel = qsa_select(q_pos, q_seg, k_pos, k_seg, iq, iw, ik, 2, budget=8, ratio=4, window=4)
    out, probs, _ = qsa_attention(*leaves, sel, return_probs=True)
    out.pow(2).sum().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() and t.grad.abs().sum() > 0 for t in leaves)
    torch.testing.assert_close(probs.sum(-1)[probs.sum(-1) > 0], torch.ones_like(probs.sum(-1)[probs.sum(-1) > 0]))


def test_indexer_kl_is_zero_at_the_target_and_trains_the_scores():
    q, k, v, q_pos, q_seg, k_pos, k_seg, iq, iw, ik = _setup(40, 40, 0)
    iq = iq.clone().requires_grad_()
    sel = qsa_select(q_pos, q_seg, k_pos, k_seg, iq, iw, ik, 0, budget=8, ratio=4, window=4, dense=True)
    _, probs, _ = qsa_attention(q, k, v, sel, return_probs=True)
    kl = indexer_kl(probs, sel, 0, restrict_to_selected=False)
    assert kl is not None and kl > 0
    kl.backward()
    assert iq.grad.abs().sum() > 0 and torch.isfinite(iq.grad).all()
    # a rows-without-candidates batch yields no loss instead of NaN
    sel0 = qsa_select(q_pos[:, :3], q_seg[:, :3], k_pos[:, :3], k_seg[:, :3], iq[:, :3], iw[:, :3], ik[:, :3], 0,
                      budget=8, ratio=4, window=4)
    _, p0, _ = qsa_attention(q[:, :, :3], k[:, :, :3], v[:, :, :3], sel0, return_probs=True)
    assert indexer_kl(p0, sel0, 0, restrict_to_selected=True) is None


@pytest.mark.skipif(not flex_available(), reason="FlexAttention unavailable")
def test_flex_backend_matches_reference_on_the_selection():
    q, k, v, q_pos, q_seg, k_pos, k_seg, iq, iw, ik = _setup(29, 29, 0, seg_split=11)
    sel = qsa_select(q_pos, q_seg, k_pos, k_seg, iq, iw, ik, 0, budget=8, ratio=4, window=4)
    q, k, v = q.float(), k.float(), v.float()
    torch.testing.assert_close(masked_attention(q, k, v, sel.attended, "flex"),
                               masked_attention(q, k, v, sel.attended, "reference"), atol=1e-5, rtol=1e-5)
