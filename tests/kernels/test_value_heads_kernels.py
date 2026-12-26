"""Grouped value heads and d_v != d_k in every recurrent kernel path (docs/RESEARCH_2026-12.md §4.1)."""

import pytest
import torch
import torch.nn.functional as F

from m63_omni.kernels.gdn import expand_key_heads, gdn_chunked, gdn_recurrent_reference
from m63_omni.kernels.gdn_fla import gdn_fla, varlen_reference
from m63_omni.kernels.kda import kda_chunked, kda_recurrent_reference


def _inputs(B=2, T=13, H=2, G=3, Dk=4, Dv=6, kda=False, seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    Hv = H * G
    q = F.normalize(torch.randn(B, T, H, Dk, generator=g, dtype=dtype), dim=-1)
    k = F.normalize(torch.randn(B, T, H, Dk, generator=g, dtype=dtype), dim=-1)
    v = torch.randn(B, T, Hv, Dv, generator=g, dtype=dtype)
    shape = (B, T, Hv, Dk) if kda else (B, T, Hv)
    decay = -torch.rand(*shape, generator=g, dtype=dtype) * 0.5
    beta = torch.rand(B, T, Hv, generator=g, dtype=dtype)
    reset = torch.zeros(B, T, dtype=torch.bool)
    if T > 6:
        reset[1, 6] = True
    return q, k, v, decay, beta, reset


@pytest.mark.parametrize("kernel", [gdn_recurrent_reference, gdn_chunked])
def test_gdn_grouped_value_heads_equal_explicitly_repeated_keys(kernel):
    q, k, v, g, beta, reset = _inputs()
    qr, kr = expand_key_heads(q, k, v.shape[2])
    assert qr.shape[2] == 6 and torch.equal(qr[:, :, 3], q[:, :, 1])  # value head j reads key head j // G
    # indices that tell j // G (grouped, Qwen3.5/Qwen3-Next GVA) apart from j % H (tiled)
    assert torch.equal(qr[:, :, 1], q[:, :, 0]) and torch.equal(qr[:, :, 4], q[:, :, 1])
    assert torch.equal(kr[:, :, 2], k[:, :, 0]) and torch.equal(kr[:, :, 5], k[:, :, 1])
    kw = {"chunk_size": 4} if kernel is gdn_chunked else {}
    o1, s1 = kernel(q, k, v, g, beta, reset=reset, **kw)
    o2, s2 = kernel(qr, kr, v, g, beta, reset=reset, **kw)
    assert o1.shape == (2, 13, 6, 6) and s1.shape == (2, 6, 4, 6)
    torch.testing.assert_close(o1, o2)
    torch.testing.assert_close(s1, s2)


@pytest.mark.parametrize("T,chunk", [(1, 4), (13, 4), (16, 8), (21, 5)])
def test_gdn_chunked_matches_recurrent_with_value_groups_and_wider_values(T, chunk):
    q, k, v, g, beta, reset = _inputs(T=T, G=2, Dk=4, Dv=8)
    if T <= 6:
        reset = None
    init = torch.randn(2, 4, 4, 8, dtype=torch.float64)
    a, sa = gdn_recurrent_reference(q, k, v, g, beta, initial_state=init, reset=reset)
    b, sb = gdn_chunked(q, k, v, g, beta, chunk_size=chunk, initial_state=init, reset=reset)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(sa, sb)


@pytest.mark.parametrize("T,chunk", [(1, 4), (13, 4), (17, 6)])
def test_kda_chunked_matches_recurrent_with_value_groups(T, chunk):
    q, k, v, g, beta, reset = _inputs(T=T, G=2, Dk=4, Dv=6, kda=True)
    if T <= 6:
        reset = None
    a, sa = kda_recurrent_reference(q, k, v, g, beta, reset=reset)
    b, sb = kda_chunked(q, k, v, g, beta, chunk_size=chunk, reset=reset)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(sa, sb)
    qr, kr = expand_key_heads(q, k, v.shape[2])
    c, _ = kda_chunked(qr, kr, v, g, beta, chunk_size=chunk, reset=reset)
    torch.testing.assert_close(b, c)


def test_split_state_continuation_with_value_groups():
    """Decode continuity: two chunked calls carrying the [Hv, Dk, Dv] state equal one call (GDN and KDA)."""
    for kda, (chunked, ref) in ((False, (gdn_chunked, gdn_recurrent_reference)), (True, (kda_chunked, kda_recurrent_reference))):
        q, k, v, g, beta, _ = _inputs(T=12, G=2, kda=kda)
        whole, s_whole = chunked(q, k, v, g, beta, chunk_size=4)
        a, s = chunked(q[:, :7], k[:, :7], v[:, :7], g[:, :7], beta[:, :7], chunk_size=4)
        b, s2 = ref(q[:, 7:], k[:, 7:], v[:, 7:], g[:, 7:], beta[:, 7:], initial_state=s)
        torch.testing.assert_close(torch.cat([a, b], 1), whole)
        torch.testing.assert_close(s2, s_whole)


def test_fla_adapter_with_value_groups_matches_chunked():
    q, k, v, g, beta, reset = _inputs(T=11, G=2, Dk=4, Dv=8)
    init = torch.randn(2, 4, 4, 8, dtype=torch.float64)
    ref, s_ref = gdn_chunked(q, k, v, g, beta, chunk_size=4, initial_state=init, reset=reset)
    seen = {}

    def kernel(*args, **kw):  # the adapter must hand the kernel equal key/value head counts
        seen["heads"] = (args[0].shape[2], args[2].shape[2])
        return varlen_reference(*args, **kw)

    out, s = gdn_fla(q, k, v, g, beta, initial_state=init, reset=reset, kernel=kernel)
    assert seen["heads"] == (4, 4)
    torch.testing.assert_close(out, ref)
    torch.testing.assert_close(s, s_ref.float())  # the adapter returns FP32 state, like the fla kernel


def test_gradients_flow_through_grouped_heads():
    q, k, v, g, beta, reset = _inputs(T=9, G=2, kda=True)
    leaves = [t.clone().requires_grad_() for t in (q, k, v, g, beta)]
    o, s = kda_chunked(*leaves, chunk_size=4, reset=reset)
    (o.pow(2).sum() + s.pow(2).sum()).backward()
    for t in leaves:
        assert t.grad is not None and torch.isfinite(t.grad).all() and t.grad.abs().sum() > 0


def test_bad_value_head_shapes_are_rejected():
    q, k, v, g, beta, _ = _inputs(G=2)
    with pytest.raises(ValueError, match="multiple of the key heads"):
        gdn_chunked(q, k, v[:, :, :3], g[:, :, :3], beta[:, :, :3])
    with pytest.raises(ValueError, match="one decay and beta per value head"):
        gdn_recurrent_reference(q, k, v, g[:, :, :2], beta)
    q, k, v, g, beta, _ = _inputs(G=2, kda=True)
    with pytest.raises(ValueError, match="per value head"):
        kda_chunked(q, k, v, g[:, :, :2], beta)


@pytest.mark.parametrize("kda", [False, True])
@pytest.mark.parametrize("kernel_kind", ["recurrent", "chunked"])
def test_value_head_j_reads_key_head_j_div_g(kda, kernel_kind):
    """Each value head equals a single-head run on key head ``j // G`` (the GVA weight layout of Qwen3.5/Qwen3-Next)."""
    H, G = 2, 3
    q, k, v, g, beta, reset = _inputs(H=H, G=G, kda=kda)
    init = torch.randn(2, H * G, 4, 6, dtype=torch.float64)
    ref = kda_recurrent_reference if kda else gdn_recurrent_reference
    kernel = {"recurrent": ref, "chunked": kda_chunked if kda else gdn_chunked}[kernel_kind]
    kw = {"chunk_size": 4} if kernel_kind == "chunked" else {}
    out, state = kernel(q, k, v, g, beta, initial_state=init, reset=reset, **kw)
    for j in range(H * G):
        h = j // G
        oj, sj = ref(q[:, :, h : h + 1], k[:, :, h : h + 1], v[:, :, j : j + 1], g[:, :, j : j + 1], beta[:, :, j : j + 1],
                     initial_state=init[:, j : j + 1], reset=reset)
        torch.testing.assert_close(out[:, :, j : j + 1], oj)
        torch.testing.assert_close(state[:, j : j + 1], sj)
