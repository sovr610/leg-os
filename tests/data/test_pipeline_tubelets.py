"""The reference data pipeline reserves video positions per tubelet when the model fuses frames
(``multimodal.temporal_patch_size``; RESEARCH_2026-12 §6, Track E F7), as the model's sequence builder emits them."""

from __future__ import annotations

import pytest
import torch

from m63_omni.common import Modality
from m63_omni.config import tiny
from m63_omni.data.manifest import ProvenanceLedger, SourceRecord
from m63_omni.data.media import SamplingPolicy
from m63_omni.data.pipeline import AlignmentStage, Document, MediaMeta, build_default_pipeline
from m63_omni.model.interleave import AVPart, build_sequence
from m63_omni.model.m63 import M63Omni

POLICY = SamplingPolicy("p2", 2.0, 4, 6.25)  # 2 fps, 4 tokens per frame group
CHUNK_S = 2.0


def _ledger() -> ProvenanceLedger:
    led = ProvenanceLedger()
    led.register(SourceRecord(source_id="av", version="v1", license="licensed", rights_status="cleared",
                              modality=Modality.VIDEO, uri="s3://av", consent="obtained"))
    return led


def _docs() -> list[Document]:
    return [
        Document("cfr", "av", Modality.VIDEO, source_event="e1",
                 media=MediaMeta(duration_s=5.0, has_video=True, width=320, height=240, fps=30.0)),
        Document("vfr", "av", Modality.VIDEO, source_event="e2", media=MediaMeta(
            duration_s=5.0, has_video=True, width=320, height=240,
            frame_times_ms=(0, 17, 520, 1033, 1490, 2010, 2600, 3100, 4480))),
    ]


def _run(tokenizer, T):
    pipe = build_default_pipeline(tokenizer, seq_len=256, policy=POLICY, chunk_seconds=CHUNK_S, temporal_patch_size=T)
    return {d.doc_id: d for d in pipe.run(_docs(), _ledger()).documents}


def test_packed_video_positions_count_tubelets_per_window(tiny_tokenizer):
    flat, tube = _run(tiny_tokenizer, 1), _run(tiny_tokenizer, 2)
    torch.manual_seed(0)
    model = M63Omni(tiny(multimodal={"temporal_patch_size": 2, "av_chunk_ms": 2000, "audio_attention": "causal"})).eval()
    for doc_id in ("cfr", "vfr"):
        d1, d2 = flat[doc_id], tube[doc_id]
        frames = [c.n_frames for c in d2.av_chunks]
        assert frames == [c.n_frames for c in d1.av_chunks] and max(frames) > 1
        expect = sum(-(-n // 2) for n in frames) * POLICY.tokens_per_frame
        video = d2.modality_ids.count(int(Modality.VIDEO))
        assert video == expect < d1.modality_ids.count(int(Modality.VIDEO))
        # the model's sequence builder emits exactly the positions the packed row reserves
        times = [t for c in d2.av_chunks for t in c.frame_times_ms]
        with torch.no_grad():
            seq = build_sequence(model, [AVPart(doc_id, torch.randn(len(times), 3, 16, 16), torch.tensor(times),
                                                tokens_per_frame=POLICY.tokens_per_frame)])
        assert seq.modality_ids[0].tolist().count(int(Modality.VIDEO)) == video


def test_default_alignment_parameters_are_unchanged():
    assert "temporal_patch_size" not in AlignmentStage().params()  # default fingerprints stay as before
    assert AlignmentStage(temporal_patch_size=2).params()["temporal_patch_size"] == 2
    with pytest.raises(ValueError, match="temporal_patch_size"):
        AlignmentStage(temporal_patch_size=0)
