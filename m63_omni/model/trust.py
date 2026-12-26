"""Per-token trust signal for the backbone (docs/RESEARCH_2026-12.md §9, Track F F3; ASIDE, ICLR 2026).

Every input position carries a ``trust_id`` beside its ``modality_id``: the :class:`~m63_omni.common.Trust`
rank (``SYSTEM`` 0 ... ``UNTRUSTED`` 4). ``model.trust_conditioning`` decides what the model does with it:

* ``none`` (reference): nothing; trust reaches the model only through the ``<|trust_untrusted|>`` markers;
* ``aside_rotate``: ASIDE's fixed 90-degree isoclinic rotation of every UNTRUSTED input vector, channel pair
  ``(x[2i], x[2i+1]) -> (-x[2i+1], x[2i])``. It is applied to the token embedding of untrusted text *and* to
  projected media features (after the modality embedding is added), so untrusted data is separable from
  instructions from layer 0 onward and the KDA write/decay gates can condition on trust at every token. It is a
  permute-and-negate: parameter-free and exact in any dtype, FP8 included, and compatible with tied embeddings
  because only the input path changes;
* ``additive``: a learned offset per trust level added to every input vector (the ISE-style control arm).

``trust_ids=None`` means every position is ``USER`` (the default role), so model output fed back during decoding
is never rotated. Training data should label trust from Stage C on and rotate 10-20% of ordinary spans from
Stage B (Track F) so reading rotated text costs no capability; ``train.trainer.synthetic_batch`` marks 15% of
its documents untrusted for that reason.
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

import torch

from ..common import Trust

#: Trust label -> integer id carried per position (the trust rank, most privileged first).
TRUST_IDS = {t: t.rank for t in Trust}
NUM_TRUST_LEVELS = len(TRUST_IDS)
UNTRUSTED_ID = TRUST_IDS[Trust.UNTRUSTED]
USER_ID = TRUST_IDS[Trust.USER]


def trust_ids_from_labels(labels: Sequence[Union[str, Trust]], device: Optional[torch.device] = None) -> torch.Tensor:
    """``[1, T]`` long tensor of trust ids for one sequence of labels (``Trust`` members or their values)."""
    return torch.tensor([[TRUST_IDS[Trust(t)] for t in labels]], dtype=torch.long, device=device)


_FP8 = tuple(getattr(torch, n) for n in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz")
             if hasattr(torch, n))


def rotate90(x: torch.Tensor) -> torch.Tensor:
    """ASIDE rotation of the last dim: each channel pair ``(x1, x2)`` becomes ``(-x2, x1)`` (exact).

    FP8 tensors are rotated on their bytes (a permutation plus a sign-bit flip), so the result is bit-exact even
    where FP8 arithmetic is not implemented.
    """
    if x.dtype in _FP8:
        return _rotate_fp8(x)
    pairs = x.unflatten(-1, (x.shape[-1] // 2, 2))
    return torch.stack([-pairs[..., 1], pairs[..., 0]], dim=-1).flatten(-2)


def _rotate_fp8(x: torch.Tensor) -> torch.Tensor:
    b = x.view(torch.uint8).unflatten(-1, (x.shape[-1] // 2, 2))
    neg = b[..., 1] ^ 0x80  # flip the sign bit
    if str(x.dtype).endswith("fnuz"):  # no negative zero there: 0x80 is NaN, so zero stays zero
        neg = torch.where(b[..., 1] == 0, b[..., 1], neg)
    return torch.stack([neg, b[..., 0]], dim=-1).flatten(-2).view(x.dtype)


def rotate_untrusted(x: torch.Tensor, trust_ids: Optional[torch.Tensor]) -> torch.Tensor:
    """Rotate the positions of ``x [B, T, d]`` whose trust id is UNTRUSTED; every other position is untouched."""
    if trust_ids is None:
        return x
    if trust_ids.shape != x.shape[:2]:
        raise ValueError(f"trust_ids {tuple(trust_ids.shape)} must match the input positions {tuple(x.shape[:2])}")
    mask = (trust_ids == UNTRUSTED_ID).unsqueeze(-1)
    if x.dtype in _FP8:
        return torch.where(mask, rotate90(x).view(torch.uint8), x.view(torch.uint8)).view(x.dtype)
    return torch.where(mask, rotate90(x), x)
