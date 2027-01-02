"""MoE router semantics (blueprint §4, §7, Appendix B "MoE routing")."""

import torch

from m63_omni.config import tiny
from m63_omni.model.moe import MoELayer, Router


def _router(**moe):
    cfg = tiny(moe=moe).moe
    torch.manual_seed(0)
    r = Router(16, cfg)
    torch.nn.init.normal_(r.weight, std=0.5)
    return r, cfg


def test_bias_changes_selection_not_output_weights():
    r, cfg = _router()
    h = torch.randn(64, 16)
    idx0, w0, s, _ = r(h)
    r.bias[3] = 10.0  # force expert 3 into every selection
    idx1, w1, s1, _ = r(h)
    assert (idx1 == 3).any(-1).all()
    expected = s1.gather(-1, idx1)
    sf = cfg.routed_scaling_factor  # 1.5 (DeepSeek-V4) by default
    torch.testing.assert_close(w1, sf * expected / expected.sum(-1, keepdim=True))
    torch.testing.assert_close(w1.sum(-1), torch.full((64,), sf))


def test_node_limited_routing():
    r, cfg = _router(routed_experts=8, experts_per_node=2, max_nodes_per_token=1, top_k=2)
    idx, *_ = r(torch.randn(128, 16))
    nodes = idx // cfg.experts_per_node
    assert (nodes == nodes[:, :1]).all()  # both experts on a single node


def test_node_limit_is_skipped_exactly_when_it_cannot_bind():
    """top-k <= max_nodes (the reference top-2 / 2 nodes) never changes a selection; top-4 / 2 nodes does."""
    h = torch.randn(512, 16)
    r, _ = _router(routed_experts=16, experts_per_node=2, max_nodes_per_token=2, top_k=2)
    assert not r.node_limited
    sel = torch.sigmoid(h @ r.weight.t()) + r.bias
    assert torch.equal(r(h)[0], sel.topk(2, dim=-1).indices)
    r4, cfg4 = _router(routed_experts=16, experts_per_node=2, max_nodes_per_token=2, top_k=4)
    assert r4.node_limited
    idx, *_ = r4(h)
    nodes = idx // cfg4.experts_per_node
    assert max(len(set(row.tolist())) for row in nodes) <= 2
    unrestricted = (torch.sigmoid(h @ r4.weight.t()) + r4.bias).topk(4, dim=-1).indices // cfg4.experts_per_node
    assert any(len(set(row.tolist())) > 2 for row in unrestricted)  # the limit binds for some tokens


def test_bias_update_favours_underloaded_experts():
    r, cfg = _router()
    counts = torch.tensor([100, 0, 50, 50, 50, 50, 50, 50])
    r.update_bias(counts)
    assert r.bias[1] > 0 and r.bias[0] < 0 and r.bias[2] == 0


def test_layer_stats_are_dropless_and_exclude_padding():
    cfg = tiny().moe
    torch.manual_seed(0)
    layer = MoELayer(16, cfg)
    layer.reset_parameters(0.1, 0.1)
    x = torch.randn(2, 10, 16)
    valid = torch.ones(2, 10, dtype=torch.bool)
    valid[1, 7:] = False
    mods = torch.zeros(2, 10, dtype=torch.long)
    mods[0, :4] = 2  # video
    _, st = layer(x, mods, valid)
    assert int(st.counts.sum()) == 17 * cfg.top_k
    assert int(st.modality_counts[2].sum()) == 4 * cfg.top_k
    assert st.tokens == 17 and torch.isfinite(st.aux_loss)


def test_selection_breaks_ties_toward_the_lower_expert_index():
    """Identical logits must route identically in a rollout engine and the trainer (RL parity)."""
    from m63_omni.model.moe import stable_topk_indices

    x = torch.tensor([[0.5, 0.9, 0.9, 0.1, 0.9, 0.2, 0.0, 0.0]])
    assert stable_topk_indices(x, 3).tolist() == [[1, 2, 4]]
    r, cfg = _router()
    with torch.no_grad():
        r.weight.zero_()  # every affinity equal: all ties
    idx, *_ = r(torch.randn(5, 16))
    assert idx.tolist() == [[0, 1]] * 5
    h = torch.randn(64, 16)
    r2, _ = _router()
    ref = r2(h)[0]
    s = torch.sigmoid(h @ r2.weight.t()) + r2.bias
    assert (ref.sort(-1).values == s.topk(cfg.top_k, dim=-1).indices.sort(-1).values).all()  # same set as topk off ties


def test_routed_scaling_factor_scales_only_the_routed_path():
    torch.manual_seed(0)
    base = tiny(moe={"shared_experts": 0, "routed_scaling_factor": 1.0}).moe
    layer = MoELayer(16, base)
    layer.reset_parameters(0.3, 0.3)
    x = torch.randn(2, 5, 16)
    out1, _ = layer(x)
    layer.cfg = layer.router.cfg = tiny(moe={"shared_experts": 0, "routed_scaling_factor": 2.5}).moe
    out2, _ = layer(x)
    torch.testing.assert_close(out2, 2.5 * out1)
    _, w, *_ = layer.router(x.reshape(-1, 16))
    torch.testing.assert_close(w.sum(-1), torch.full((10,), 2.5))


def test_ffn_clamp_bounds_routed_and_shared_experts():
    torch.manual_seed(0)
    cfg = tiny(moe={"ffn_clamp": 0.05}).moe
    layer = MoELayer(16, cfg)
    layer.reset_parameters(1.0, 1.0)
    x = torch.randn(2, 5, 16) * 4
    clamped, _ = layer(x)
    layer.cfg = tiny(moe={"ffn_clamp": 0.0}).moe
    for sh in layer.shared:
        sh.clamp = 0.0
    plain, _ = layer(x)
    assert not torch.allclose(clamped, plain)
    layer.cfg = tiny(moe={"ffn_clamp": 1e9}).moe  # a clamp nothing reaches is the plain SwiGLU
    for sh in layer.shared:
        sh.clamp = 1e9
    torch.testing.assert_close(layer(x)[0], plain)
