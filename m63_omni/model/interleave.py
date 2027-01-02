"""Time-aligned multimodal sequence construction (blueprint §5).

All modalities map into the residual stream annotated with modality IDs, asset
IDs, trust labels, and explicit timestamps. Audio and video are interleaved in
timestamp order per AV window (``multimodal.av_chunk_ms``; default the 4-s audio
chunk)::

    <|video|> ( <|av_chunk|> <|ts|> [video tokens of window w] [audio tokens of window w] )* <|/video|>

which costs exactly two marker positions per window (§5's 3,600 markers for a
two-hour session). ``<|ts|>`` carries a learned time embedding of the window
start. With ``multimodal.timestamp_mode: text`` the window start is written as
text instead — ``<|av_chunk|> 12`` (seconds) — so the recurrent layers, which
never see RoPE or time embeddings, read time the same way as any other token.
Audio tokens join the window that contains their *end* time, the last instant
of audio they depend on, so any window length keeps earlier windows invariant to
later media. Media positions hold ``<|media|>`` placeholder IDs whose
embeddings are replaced by encoder outputs. Raw binary assets never enter the
stream — only encoder representations plus typed references (asset IDs,
content hashes).

Trust: every untrusted part, text or media, is wrapped as
``<|trust_untrusted|> ... <|/trust_untrusted|>`` so the model sees where
untrusted content starts and ends. Media parts default to ``Trust.UNTRUSTED``:
uploaded footage, subtitles, speech and images routinely carry third-party text,
so they must not inherit the user's authority unless the caller grants it
explicitly (pass ``trust=Trust.USER`` for media the user vouches for, e.g. a brief).
Text parts default to ``Trust.USER`` (the typed request); label transcripts,
OCR and tool output explicitly. :attr:`MultimodalSequence.trust_ids` carries the
labels per position, beside ``modality_ids``, for ``model.trust_conditioning``
(ASIDE rotation of untrusted text embeddings and projected media features).

December 2026 timestamp options (``docs/RESEARCH_2026-12.md`` §6, Track E F8), text mode only:

* ``timestamp_format: decimal_s`` writes one-decimal seconds (``734.2s``, floored so a stamp never
  names a time after the content it precedes);
* ``timestamp_every: frame_group`` also stamps every frame group (each frame, or each tubelet with
  ``temporal_patch_size`` > 1) inside a window, skipping a stamp whose text equals the one just written;
* ``audio_timestamp_interval_ms: [lo, hi]`` stamps audio-only parts at random gaps of ``lo..hi`` ms
  (Qwen3.5-Omni) instead of every window; ``<|av_chunk|>`` boundaries stay. The gaps come from an RNG
  seeded by the asset ID and start, so the sequence is reproducible and a longer recording never moves an
  earlier stamp (earlier windows stay invariant to later media).

``AVPart.start_ms`` places a part on the asset's own clock (windows start at ``start_ms``): the
``media.inspect`` zoom tool re-encodes a sub-span at a higher rate and :func:`inspection_part` builds
that part from the tool's ``encode`` request.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import torch

from ..common import Modality, Trust, content_hash
from ..data.media import timestamp_text
from ..data.tokenizer import TRUST_TOKENS, UNTRUSTED_CLOSE_TOKEN
from .encoders import audio_high_fidelity
from .m63 import M63Omni
from .trust import trust_ids_from_labels

NO_TIME = -1


@dataclass
class TextPart:
    ids: Sequence[int]
    trust: Trust = Trust.USER


@dataclass
class ImagePart:
    image: torch.Tensor  # [3, H, W]
    n_tokens: int = 64
    asset_id: str = ""
    trust: Trust = Trust.UNTRUSTED  # media carries third-party content; grant USER explicitly


@dataclass
class AVPart:
    asset_id: str
    frames: Optional[torch.Tensor] = None  # [F, 3, H, W]
    frame_times_ms: Optional[torch.Tensor] = None  # [F]
    audio: Optional[torch.Tensor] = None  # [S] at the configured sample rate
    tokens_per_frame: int = 16
    window_ms: Optional[int] = None  # default: multimodal.av_chunk_ms, else the audio encoder's chunk (4 s)
    high_fidelity_audio: bool = False
    trust: Trust = Trust.UNTRUSTED  # media carries third-party content; grant USER explicitly
    start_ms: int = 0  # the part's first instant on the asset clock; audio starts here, frame times are absolute


Part = Union[TextPart, ImagePart, AVPart]


@dataclass
class MultimodalSequence:
    input_ids: torch.Tensor  # [1, T] with <|media|> placeholders
    inputs_embeds: torch.Tensor  # [1, T, d]
    modality_ids: torch.Tensor  # [1, T]
    timestamps_ms: torch.Tensor  # [1, T] (-1 where not applicable)
    trust: list[str]
    asset_ids: list[Optional[str]]
    content_hash: str
    ctc_logits: list[torch.Tensor] = field(default_factory=list)

    @property
    def length(self) -> int:
        return self.input_ids.shape[1]

    @property
    def trust_ids(self) -> torch.Tensor:
        """``[1, T]`` per-position trust ranks for ``model(..., trust_ids=)`` (``model/trust.py``): every position
        of an untrusted part, its markers and projected media features included, is UNTRUSTED."""
        return trust_ids_from_labels(self.trust, self.input_ids.device)

    def text_labels(self) -> torch.Tensor:
        """Next-token labels that only supervise text/tool positions (media targets are ignored)."""
        ids = self.input_ids[0]
        mod = self.modality_ids[0]
        lab = torch.cat([ids[1:], ids.new_full((1,), -100)])
        nxt_mod = torch.cat([mod[1:], mod.new_full((1,), int(Modality.TEXT))])
        lab = lab.masked_fill(nxt_mod != int(Modality.TEXT), -100)
        return lab.unsqueeze(0)


class _Builder:
    def __init__(self, model: M63Omni) -> None:
        from ..data.tokenizer import special_ids_for_config

        self.model = model
        self.sp = special_ids_for_config(model.cfg)
        self.ids: list[int] = []
        self.mod: list[int] = []
        self.ts: list[int] = []
        self.trust: list[str] = []
        self.assets: list[Optional[str]] = []
        self.embeds: list[torch.Tensor] = []  # [n, d] runs
        self.pending_text: list[int] = []
        self.hash_parts: list = []
        self.text_encoder: Optional[TextEncoder] = None

    def _flush_text(self) -> None:
        if self.pending_text:
            t = torch.tensor(self.pending_text, dtype=torch.long, device=self.model.embed.weight.device)
            self.embeds.append(self.model.embed(t))
            self.pending_text = []

    def token(self, name_or_id: Union[str, int], trust: Trust, modality: Modality = Modality.TEXT,
              asset: Optional[str] = None, ts: int = NO_TIME, extra: Optional[torch.Tensor] = None) -> None:
        tid = self.sp[name_or_id] if isinstance(name_or_id, str) else int(name_or_id)
        self.ids.append(tid)
        self.mod.append(int(modality))
        self.ts.append(ts)
        self.trust.append(trust.value)
        self.assets.append(asset)
        if extra is None:
            self.pending_text.append(tid)
        else:
            self._flush_text()
            t = torch.tensor([tid], dtype=torch.long, device=self.model.embed.weight.device)
            self.embeds.append(self.model.embed(t) + extra.unsqueeze(0))

    def media(self, feats: torch.Tensor, modality: Modality, trust: Trust, asset: str, ts: int) -> None:
        self._flush_text()
        mm = self.model.multimodal
        n = feats.shape[0]
        self.embeds.append(feats + mm.modality_embed.weight[int(modality)])
        self.ids.extend([self.sp["<|media|>"]] * n)
        self.mod.extend([int(modality)] * n)
        self.ts.extend([ts] * n)
        self.trust.extend([trust.value] * n)
        self.assets.extend([asset] * n)


TextEncoder = Callable[[str], Sequence[int]]


def tensor_digest(t: torch.Tensor) -> str:
    """Content hash of a media tensor that also covers its shape and dtype (an 8x16 image and the same bytes read as
    16x8 encode differently, so they must not share a segment hash) and works for any dtype, bfloat16 included."""
    t = t.detach().cpu().contiguous()
    raw = t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b""
    return content_hash([list(t.shape), str(t.dtype).removeprefix("torch."), content_hash(raw)])


def build_sequence(model: M63Omni, parts: Sequence[Part], *, text_encoder: Optional[TextEncoder] = None) -> MultimodalSequence:
    """Build the interleaved sequence. ``text_encoder`` (e.g. ``tokenizer.encode_ordinary``) spells text
    timestamps; without one they are written with the raw byte IDs ``0..255`` (tokenizer-independent)."""
    if model.multimodal is None:
        raise ValueError("model was built without the multimodal front end")
    mm = model.multimodal
    b = _Builder(model)
    b.text_encoder = text_encoder
    ctc: list[torch.Tensor] = []
    for part in parts:
        if not isinstance(part, (TextPart, ImagePart, AVPart)):
            raise TypeError(f"unknown part {type(part).__name__}")
        untrusted = part.trust is Trust.UNTRUSTED
        asset = None if isinstance(part, TextPart) else part.asset_id
        if untrusted:
            b.token(TRUST_TOKENS[Trust.UNTRUSTED], part.trust, asset=asset)
        if isinstance(part, TextPart):
            for t in part.ids:
                b.token(int(t), part.trust)
            b.hash_parts.append(["text", list(map(int, part.ids)), part.trust.value])
        elif isinstance(part, ImagePart):
            b.token("<|image|>", part.trust, asset=part.asset_id)
            feats = mm.encode_image(part.image.unsqueeze(0), part.n_tokens)[0]
            b.media(feats, Modality.IMAGE, part.trust, part.asset_id, NO_TIME)
            b.token("<|/image|>", part.trust, asset=part.asset_id)
            b.hash_parts.append(["image", part.asset_id, tensor_digest(part.image),
                                 part.n_tokens, part.trust.value])
        else:
            ctc.extend(_add_av(b, mm, part))
        if untrusted:
            b.token(UNTRUSTED_CLOSE_TOKEN, part.trust, asset=asset)
    b._flush_text()
    dev = model.embed.weight.device
    preprocessing = {"patch": mm.cfg.patch_size, "sr": mm.cfg.audio_sample_rate, "hop_ms": mm.cfg.hop_ms,
                     "timestamps": mm.cfg.timestamp_mode, "audio_attention": mm.cfg.audio_attention}
    return MultimodalSequence(
        input_ids=torch.tensor([b.ids], dtype=torch.long, device=dev),
        inputs_embeds=torch.cat(b.embeds, dim=0).unsqueeze(0),
        modality_ids=torch.tensor([b.mod], dtype=torch.long, device=dev),
        timestamps_ms=torch.tensor([b.ts], dtype=torch.long, device=dev),
        trust=b.trust,
        asset_ids=b.assets,
        content_hash=content_hash([model.cfg.fingerprint(), preprocessing, b.hash_parts]),
        ctc_logits=ctc,
    )


def _stamp(b: _Builder, part: AVPart, ms: int, fmt: str) -> str:
    """Write a text timestamp for ``ms`` (TEXT positions carrying the time) and return its text."""
    text = timestamp_text(ms, fmt)
    for t in (b.text_encoder(text) if b.text_encoder is not None else text.encode("ascii")):
        b.token(int(t), part.trust, asset=part.asset_id, ts=ms)
    return text


def _audio_stamp_rng(part: AVPart) -> random.Random:
    """Seeded by the asset and its start only (not its length), so more audio never moves an earlier stamp."""
    seed = int.from_bytes(hashlib.sha256(f"{part.asset_id}:{part.start_ms}".encode()).digest()[:8], "big")
    return random.Random(seed)


def _add_av(b: _Builder, mm, part: AVPart) -> list[torch.Tensor]:
    cfg = mm.cfg
    has_v, has_a = part.frames is not None, part.audio is not None
    if not (has_v or has_a):
        raise ValueError(f"AV asset {part.asset_id} has neither frames nor audio")
    start = int(part.start_ms)
    if start < 0:
        raise ValueError("start_ms must be >= 0")
    a_rate = mm.audio.tokens_per_second(part.high_fidelity_audio)
    chunk_ms = cfg.audio_chunk_tokens * (2 if audio_high_fidelity(cfg, part.high_fidelity_audio) else 1) / a_rate * 1000.0
    window = part.window_ms or cfg.av_chunk_ms or int(round(chunk_ms))
    ratio = window / chunk_ms
    if has_a and cfg.audio_attention == "chunk" and (abs(ratio - round(ratio)) > 1e-6 or round(ratio) < 1):
        raise ValueError("AV window must be a multiple of the audio encoder chunk so windows stay causal "
                         "(or set multimodal.audio_attention: causal)")
    end = float(start)
    vfeats = None
    group_times: list[float] = []
    ctc: list[torch.Tensor] = []
    if has_v:
        if part.frame_times_ms is None or len(part.frame_times_ms) != len(part.frames):
            raise ValueError("frame_times_ms must align with frames")
        times = part.frame_times_ms.float()
        if bool((times[1:] < times[:-1]).any()):
            raise ValueError("frame timestamps must be non-decreasing")
        vfeats, groups = mm.encode_video_groups(part.frames, times, part.tokens_per_frame, window, start)
        group_times = [float(part.frame_times_ms[g[0]]) for g in groups]
        end = max(end, float(times.max()) + 1.0)
    if has_a:
        afeats, actc, a_end = mm.encode_audio(part.audio, part.high_fidelity_audio)
        afeats = afeats[0]
        a_end = a_end + start
        ctc.append(actc[0])
        end = max(end, start + part.audio.shape[-1] / cfg.audio_sample_rate * 1000.0)
    open_tok, close_tok = ("<|video|>", "<|/video|>") if has_v else ("<|audio|>", "<|/audio|>")
    b.token(open_tok, part.trust, asset=part.asset_id)
    n_windows = max(1, math.ceil((end - start) / window))
    text_mode, fmt = cfg.timestamp_mode == "text", cfg.timestamp_format
    per_group = text_mode and cfg.timestamp_every == "frame_group"
    sparse = text_mode and not has_v and bool(cfg.audio_timestamp_interval_ms)
    rng = _audio_stamp_rng(part) if sparse else None
    next_due = start
    gi = 0
    for w in range(n_windows):
        lo, hi = start + w * window, start + (w + 1) * window
        b.token("<|av_chunk|>", part.trust, asset=part.asset_id, ts=lo)
        last_text = None
        if text_mode:
            if rng is None or lo >= next_due:
                last_text = _stamp(b, part, lo, fmt)
                if rng is not None:
                    gap_lo, gap_hi = cfg.audio_timestamp_interval_ms
                    next_due = lo + rng.randint(gap_lo, gap_hi)
        else:
            b.token("<|ts|>", part.trust, asset=part.asset_id, ts=lo,
                    extra=mm.time_embedding(torch.tensor([float(lo)], device=b.model.embed.weight.device))[0])
        if has_v:
            while gi < len(group_times) and group_times[gi] < hi:
                if group_times[gi] >= lo:  # a frame before the part's start is never emitted (as before)
                    t = int(group_times[gi])
                    if per_group:
                        text = timestamp_text(t, fmt)
                        if text != last_text:
                            last_text = _stamp(b, part, t, fmt)
                    b.media(vfeats[gi], Modality.VIDEO, part.trust, part.asset_id, t)
                gi += 1
        if has_a:  # by end time: a token depends on audio up to its end, never beyond
            sel = ((a_end > lo) & (a_end <= hi)).nonzero().squeeze(-1)
            if sel.numel():
                b.media(afeats[sel], Modality.AUDIO, part.trust, part.asset_id, lo)
    b.token(close_tok, part.trust, asset=part.asset_id)
    meta = {"frames": None if not has_v else part.frame_times_ms.tolist(), "audio_len": None if not has_a else int(part.audio.shape[-1]),
            "tpf": part.tokens_per_frame, "window": window, "hifi": part.high_fidelity_audio}
    if start:
        meta["start_ms"] = start
    digest = [tensor_digest(part.frames) if has_v else None, tensor_digest(part.audio) if has_a else None]
    b.hash_parts.append(["av", part.asset_id, digest, meta, part.trust.value])
    return ctc


def inspection_part(encode: Mapping[str, Any], frames: Optional[torch.Tensor], audio: Optional[torch.Tensor], *,
                    sample_rate: int, trust: Trust = Trust.UNTRUSTED, window_ms: Optional[int] = None) -> AVPart:
    """An :class:`AVPart` for a ``media.inspect`` re-encode request (the tool result's ``encode`` object).

    ``frames`` must be the decoded frames at exactly ``encode["frame_times_ms"]`` ([F, 3, H, W]) and ``audio``
    the samples of ``[t0_ms, t1_ms)`` at ``sample_rate``; either may be ``None`` when the request asks for no
    frames or the asset has no audio. The part starts at ``t0_ms`` on the asset clock, so its text timestamps
    and window grid name absolute asset times. Inspected media stays untrusted unless the caller says otherwise.
    """
    t0, t1 = int(encode["t0_ms"]), int(encode["t1_ms"])
    if not 0 <= t0 < t1:
        raise ValueError("inspection window must satisfy 0 <= t0_ms < t1_ms")
    times = [int(t) for t in encode.get("frame_times_ms", [])]
    if any(not t0 <= t < t1 for t in times) or times != sorted(times):
        raise ValueError("frame_times_ms must be sorted and inside [t0_ms, t1_ms)")
    if frames is not None:
        if frames.dim() != 4 or frames.shape[0] != len(times):
            raise ValueError(f"expected frames [{len(times)}, 3, H, W] for the requested frame times, got {tuple(frames.shape)}")
    elif times:
        raise ValueError("the request names frame times but no frames were given")
    if audio is not None:
        want = round((t1 - t0) * sample_rate / 1000)
        if audio.dim() != 1 or abs(int(audio.shape[0]) - want) > 1:
            raise ValueError(f"expected {want} audio samples for [t0_ms, t1_ms) at {sample_rate} Hz, got {tuple(audio.shape)}")
    has_v = frames is not None and len(times) > 0
    return AVPart(
        str(encode["asset_id"]),
        frames=frames if has_v else None,
        frame_times_ms=torch.tensor(times, dtype=torch.long) if has_v else None,
        audio=audio,
        tokens_per_frame=int(encode["tokens_per_frame"]),
        window_ms=window_ms,
        high_fidelity_audio=bool(encode.get("high_fidelity_audio", False)),
        trust=trust,
        start_ms=t0,
    )
