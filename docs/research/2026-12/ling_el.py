"""Ling MoE efficiency-leverage law evaluated for M63 geometries (Track B, §1.2).

Law: "Towards Greater Leverage: Scaling Laws for Efficient Mixture-of-Experts Language Models"
(arXiv 2507.17702), Eq. 13 with the Table 2 coefficients. The paper does not state the log bases;
log10 for compute C and log2 for granularity G reproduce its own checkpoints (EL ~7.24 at A=3.1%,
G=12, C=1e22, and G_opt ~11.3), so they are used here. Granularity is G = 2 * d_model / d_expert.
The law was fitted at 3e17-3e20 FLOPs on text-only attention transformers; treat these numbers as a
prior, not a prediction for a hybrid multimodal model at 2.1e23 FLOPs.

Run: python docs/research/2026-12/ling_el.py
"""

import math

A_COEF, D_COEF, GAMMA, BETA, A_START, A_MAX = 1.23, -7.61e-2, 1.67e-2, -1.17e-1, 1.63e-2, 5.28e16
D_MODEL = 4096
C_M63 = 2.1e23  # re-derived training FLOPs (docs/IMPROVEMENTS.md §2)


def a_hat(a: float) -> float:
    """Saturating transform of the activation ratio."""
    return 1.0 / (1.0 / (a + 1.0 / (1.0 / A_START - 1.0 / A_MAX)) + 1.0 / A_MAX)


def leverage(a: float, g: float, c: float) -> float:
    """Efficiency leverage EL = C_dense / C_moe at equal loss."""
    alpha = A_COEF + D_COEF * math.log10(c)
    lg = math.log2(g)
    return a_hat(a) ** (alpha + GAMMA * lg * lg + BETA * lg)


def geometry(name: str, experts: int, top_k: int, shared: int, d_expert: int, shared_width: int = 0) -> float:
    shared_width = shared_width or d_expert
    act = (top_k * d_expert + shared * shared_width) / (experts * d_expert + shared * shared_width)
    g = 2 * D_MODEL / d_expert
    el = leverage(act, g, C_M63)
    print(f"{name:44s} A={act * 100:5.2f}%  G={g:5.2f}  EL={el:5.2f}")
    return el


if __name__ == "__main__":
    print("paper check, A=3.1% G=12 C=1e22 ->", round(leverage(0.031, 12, 1e22), 2))
    print("G_opt =", round(2 ** (-BETA / (2 * GAMMA)), 2))
    base = geometry("M63: 64x1536 top-2 + 1 shared", 64, 2, 1, 1536)
    for args in [
        ("128x768 top-4 + 2 shared (768)", 128, 4, 2, 768),
        ("128x768 top-4 + 1 shared (1536)", 128, 4, 1, 768, 1536),
        ("192x512 top-6 + 3 shared", 192, 6, 3, 512),
        ("256x384 top-8 + 4 shared", 256, 8, 4, 384),
        ("32x3072 top-1 + 1 shared (1536)", 32, 1, 1, 3072, 1536),
        ("1.5x total: 192x768 top-4 + 2 shared", 192, 4, 2, 768),
        ("2x total: 128x1536 top-2 + 1 shared", 128, 2, 1, 1536),
    ]:
        el = geometry(*args)
        print(f"{'':44s} {100 * (el / base - 1):+.1f}% vs M63")
