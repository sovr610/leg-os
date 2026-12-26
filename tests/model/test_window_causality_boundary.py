"""Later media never changes earlier AV windows, compared up to the real window boundary.

``tests/model/test_multimodal.py`` locates the boundary as ``((ts >= lo) | (ts == -1)).nonzero()[1]``. Since media
parts carry an untrusted marker, the preamble holds two ``ts == -1`` positions, so that index is 1 and those tests
compare only the first position. These tests repeat the two properties with the boundary taken as the first position
whose timestamp is at or after the changed window (``model.interleave``; RESEARCH_2026-12 review follow-up).
"""

import torch

from m63_omni.common import Modality
from m63_omni.config import tiny
from m63_omni.model.interleave import AVPart, build_sequence
from m63_omni.model.m63 import M63Omni


def _av(cfg, seed=0):
    g = torch.Generator().manual_seed(seed)
    audio = torch.randn(int(cfg.audio_sample_rate * 2.5), generator=g)
    return audio, torch.randn(4, 3, 16, 16, generator=g), torch.tensor([0, 400, 800, 1600])


def _logits(m, frames, times, audio):
    with torch.no_grad():
        s = build_sequence(m, [AVPart("v", frames, times, audio, tokens_per_frame=2)])
        return s, m(inputs_embeds=s.inputs_embeds, modality_ids=s.modality_ids).logits


def _boundary(seq, lo):
    ts = seq.timestamps_ms[0]
    pos = int((ts >= lo).nonzero()[0])
    assert int((ts[:pos] >= 0).sum()) > 4  # earlier windows' media really are compared
    return pos


def test_later_media_cannot_change_earlier_windows_up_to_the_boundary():
    torch.manual_seed(0)
    m = M63Omni(tiny()).eval()
    audio, frames, times = _av(m.cfg.multimodal)
    sr = m.cfg.multimodal.audio_sample_rate
    a2, f2 = audio.clone(), frames.clone()
    a2[int(sr * 1.3):] = torch.randn(a2[int(sr * 1.3):].shape)
    f2[3] = torch.randn(3, 16, 16)
    s1, o1 = _logits(m, frames, times, audio)
    _, o2 = _logits(m, f2, times, a2)
    pos = _boundary(s1, 1280)  # 1.3 s and the 1.6 s frame lie in window [1280, 1920)
    torch.testing.assert_close(o1[:, :pos], o2[:, :pos], atol=0, rtol=0)
    assert not torch.equal(o1, o2)


def test_short_causal_audio_windows_stay_fixed_up_to_the_boundary():
    torch.manual_seed(0)
    m = M63Omni(tiny(multimodal={"av_chunk_ms": 400, "audio_attention": "causal"})).eval()
    audio, frames, times = _av(m.cfg.multimodal)
    sr = m.cfg.multimodal.audio_sample_rate
    a2 = audio.clone()
    a2[int(sr * 1.3):] = torch.randn(a2[int(sr * 1.3):].shape)
    s1, o1 = _logits(m, frames, times, audio)
    _, o2 = _logits(m, frames, times, a2)
    pos = _boundary(s1, 1200)  # 1.3 s lies in window [1200, 1600)
    assert int((s1.modality_ids[0][:pos] == int(Modality.AUDIO)).sum()) == 7  # 2 + 3 + 2 earlier audio tokens
    torch.testing.assert_close(o1[:, :pos], o2[:, :pos], atol=0, rtol=0)
    assert not torch.equal(o1, o2)
