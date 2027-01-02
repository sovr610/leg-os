"""Regression tests for the data-pipeline bug scan (one test per confirmed bug)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from m63_omni.common import Modality
from m63_omni.data.decontam import Decontaminator
from m63_omni.data.dedup import optimal_lsh_params
from m63_omni.data.filters import (
    SafetyConfig,
    detect_script,
    quality_check,
    redact_pii,
    whitespace_delimited,
)
from m63_omni.data.manifest import ProvenanceLedger, SourceRecord
from m63_omni.data.media import (
    LONG_PROXY,
    SamplingPolicy,
    estimate_session_tokens,
    interleave_av_tokens,
    plan_av_chunks,
    select_policy,
    timestamp_positions,
)
from m63_omni.data.pipeline import (
    DecontaminationStage,
    Document,
    MediaMeta,
    Pipeline,
    PipelineContext,
    SafetyPrivacyStage,
    Stage,
    TimedSegment,
    build_default_pipeline,
)
from m63_omni.data.tokenizer import TokenizerError, special_id

TEXT_A = ("The data pipeline has ten mandatory transformations, including provenance, deduplication, quality "
          "filtering, privacy filtering, and decontamination. Each stage records what it kept or dropped.")
TEXT_B = ("Audio and video chunks are interleaved in timestamp order rather than concatenated, so the model sees "
          "each window of sound next to the frames that were captured during the same few seconds of time.")


def _ledger(*sources: tuple[str, Modality]) -> ProvenanceLedger:
    led = ProvenanceLedger()
    for sid, mod in sources:
        led.register(SourceRecord(sid, "v1", "licensed", rights_status="cleared", modality=mod))
    return led


def _ctx() -> PipelineContext:
    return PipelineContext(ledger=ProvenanceLedger(), seed=0)


# 1 ------------------------------------------------------------ packed == manifest
def test_documents_dropped_at_manifest_time_are_not_packed(tiny_tokenizer):
    class TakedownSync(Stage):  # a custom stage between packing and the manifest
        name = "takedown_sync"

        def setup(self, ctx):
            ctx.ledger.request_takedown("revoked_src", reason="rights holder request received during the run")

    base = build_default_pipeline(tiny_tokenizer, seq_len=64)
    pipe = Pipeline(base.stages[:-1] + [TakedownSync(), base.stages[-1]], seed=0)
    led = _ledger(("good_src", Modality.TEXT), ("revoked_src", Modality.TEXT))
    res = pipe.run([Document("a", "good_src", Modality.TEXT, TEXT_A), Document("b", "revoked_src", Modality.TEXT, TEXT_B)], led)
    assert res.report("manifest").dropped_ids == [("b", "rights_revoked_before_manifest")]
    assert res.manifest.doc_ids == ("a",)
    res.packed.validate()
    assert {d for row in res.packed.doc_ids for d in row} == {"a"}
    assert res.packed.n_tokens == res.manifest.stats["packing"]["tokens"] == sum(e.n_tokens for e in res.manifest.entries)


# 2 --------------------------------------------------------------- lone surrogates
def test_lone_surrogate_is_dropped_at_inventory_not_fatal(tiny_tokenizer):
    cut = json.loads('"' + TEXT_A.replace("dropped.", "dropped \\ud83d") + '"')  # crawled JSON with a cut-off emoji
    docs = [
        Document("ok", "web", Modality.TEXT, TEXT_A),
        Document("broken", "web", Modality.TEXT, cut),
        Document("broken-seg", "av", Modality.AUDIO, media=MediaMeta(duration_s=4.0, has_audio=True, sample_rate=16000),
                 segments=[TimedSegment(0, 2000, "fine"), TimedSegment(2000, 4000, "bad \udc00 tail")]),
    ]
    res = build_default_pipeline(tiny_tokenizer, seq_len=64).run(docs, _ledger(("web", Modality.TEXT), ("av", Modality.AUDIO)))
    assert dict(res.report("inventory_provenance").dropped_ids) == {"broken": "invalid_unicode", "broken-seg": "invalid_unicode"}
    (drop,) = res.ledger.decisions(doc_id="broken-seg", action="dropped")
    assert drop.payload["field"] == "segments[1]" and drop.payload["code_point"] == "U+DC00"
    assert res.manifest.doc_ids == ("ok",)
    with pytest.raises(TokenizerError, match="lone surrogate U\\+D83D"):
        tiny_tokenizer.encode(cut)


# 3 ------------------------------------------------- media indexes per (modality, dim)
def test_media_near_dup_is_per_modality_and_width_and_bad_embeddings_drop_the_doc(tiny_tokenizer):
    rng = np.random.default_rng(0)
    frames = rng.standard_normal((4, 64))
    video = MediaMeta(duration_s=8.0, has_video=True, fps=30, width=640, height=360)
    audio = MediaMeta(duration_s=8.0, has_audio=True, sample_rate=16000)
    silence = np.vstack([rng.standard_normal(32), np.zeros(32)])
    docs = [
        Document("clip", "media", Modality.VIDEO, media=video, embeddings=frames),
        Document("podcast", "media", Modality.AUDIO, media=audio, embeddings=rng.standard_normal((2, 32))),
        Document("silent-window", "media", Modality.AUDIO, media=audio, embeddings=silence),
        Document("all-silent", "media", Modality.AUDIO, media=audio, embeddings=np.zeros((2, 32))),
        Document("nan", "media", Modality.AUDIO, media=audio, embeddings=np.full((1, 32), np.nan)),
        Document("clip-reupload", "media", Modality.VIDEO, media=video, embeddings=frames + 1e-3 * rng.standard_normal((4, 64))),
    ]
    res = build_default_pipeline(tiny_tokenizer, seq_len=512).run(docs, _ledger(("media", Modality.VIDEO)))
    rep = res.report("dedup")
    assert dict(rep.dropped_ids) == {"all-silent": "invalid_embeddings", "nan": "invalid_embeddings",
                                     "clip-reupload": "near_duplicate"}
    assert rep.flags == {"zero_embedding_rows_skipped": 1}
    assert set(res.manifest.doc_ids) == {"clip", "podcast", "silent-window"}

    dec = Decontaminator()
    dec.add_holdout_media("eval-clip", frames, modality=Modality.VIDEO)
    dec.add_holdout_media("eval-blank", np.zeros((1, 64)), modality=Modality.VIDEO)
    assert dec.skipped_media == ["eval-blank"]
    assert not dec.check_media(rng.standard_normal((2, 32)), Modality.AUDIO).contaminated  # other width: no crash
    frame_as_image = np.vstack([np.zeros(64), frames[2] + 1e-3 * rng.standard_normal(64)])
    assert dec.check_media(frame_as_image, Modality.IMAGE).holdout_ids == ("eval-clip",)  # visual: frame re-uploaded
    assert not dec.check_media(frames, Modality.AUDIO).contaminated  # other encoder space
    assert dec.check_media(frames).contaminated  # modality unknown: compared with everything of that width
    stage = DecontaminationStage(dec)
    bad = Document("bad", "media", Modality.VIDEO, media=video, embeddings=np.full((2, 64), np.inf))
    assert stage.process(bad, _ctx()).reasons == ("invalid_embeddings",)


# 4 ------------------------------------------------------------- numpy 1.x support
def test_lsh_params_fall_back_to_trapz_without_np_trapezoid(monkeypatch):
    expected = optimal_lsh_params.__wrapped__(0.8, 16)
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    monkeypatch.delattr(np, "trapezoid", raising=False)  # numpy < 2.0 has only np.trapz
    monkeypatch.setattr(np, "trapz", trapezoid, raising=False)
    assert optimal_lsh_params.__wrapped__(0.8, 16) == expected


# 5 ----------------------------------------------------- short transcript segments
def test_holdout_transcript_of_short_segments_is_indexed_joined():
    lines = ["so today we are going to look", "at how the harbour kite hunts", "it circles twice above the boats",
             "and then it dives toward the water", "while the gulls scatter across the sky", "and that is the whole trick"]
    segs = [TimedSegment(i * 2000, i * 2000 + 1900, t) for i, t in enumerate(lines)]
    media = MediaMeta(duration_s=12.0, has_video=True, has_audio=True, fps=30, sample_rate=16000, content_hash="sha256:aa")
    dec = Decontaminator.from_holdout([Document("eval-clip", "eval", Modality.VIDEO, media=media, segments=segs)])
    assert all(len(line.split()) < dec.text_index.min_tokens for line in lines)
    reupload = Document("train-copy", "web_video", Modality.VIDEO, media=media,
                        segments=[TimedSegment(s.start_ms, s.end_ms, s.text) for s in segs])
    d = DecontaminationStage(dec).process(reupload, _ctx())
    assert d.action == "drop" and d.reasons == ("contaminated_text",) and d.detail["holdout_ids"] == ["eval-clip#all"]


# 6 -------------------------------------------------- redaction before decontamination
def test_pii_redaction_does_not_hide_a_benchmark_item(tiny_tokenizer):
    item = "What is the next number in the sequence 11 22 33 44 55?"
    assert redact_pii(item).text != item  # the phone rule rewrites the benchmark item
    post = ("Here is a puzzle that was posted on our forum last week by one of the regular members. "
            + item + " Several people answered within minutes and most of them got it right.")
    dec = Decontaminator()
    dec.add_holdout_text("bench-17", item)
    clean = Document("clean", "web", Modality.TEXT, TEXT_A + " Reach the team at team@example.org for details.")
    res = build_default_pipeline(tiny_tokenizer, dec, seq_len=128).run(
        [Document("post", "web", Modality.TEXT, post), clean], _ledger(("web", Modality.TEXT)))
    assert res.report("decontamination").dropped_ids == [("post", "contaminated_text")]
    (drop,) = res.ledger.decisions(doc_id="post", action="dropped")
    assert drop.payload["matched_before_redaction"] is True and drop.payload["holdout_ids"] == ["bench-17"]
    assert res.manifest.doc_ids == ("clean",)
    assert "[EMAIL]" in res.documents[0].text  # the kept doc stays redacted


# 7 --------------------------------------------- chunked ingestion with text stamps
def _segment_cost(start_s: float, length_s: float) -> int:
    """Exact positions of one ingested segment on the asset clock: media + <|av_chunk|> + text stamp per window."""
    chunks = plan_av_chunks("a", length_s, LONG_PROXY, 4.0, True, True, start_s=start_s)
    return sum(c.n_tokens for c in chunks) + sum(1 + timestamp_positions(s) for s in sorted({c.start_ms for c in chunks}))


def test_chunked_ingestion_sizes_for_the_most_expensive_segment():
    duration, ctx = 7200.0, 32768
    d = select_policy(duration, ctx, (LONG_PROXY,), fallback="chunked_ingestion", timestamp_mode="text", text_allowance=0)
    costs = [_segment_cost(k * d.interval_s, min(d.interval_s, duration - k * d.interval_s)) for k in range(d.n_segments)]
    assert d.n_segments * d.interval_s >= duration and max(costs) <= ctx
    assert d.estimate.total == max(costs) and d.remaining == ctx - max(costs)
    # one more window per segment would overflow some segment
    longer = d.interval_s + 4.0
    n = -(-int(duration) // int(longer))
    assert max(_segment_cost(k * longer, min(longer, duration - k * longer)) for k in range(n)) > ctx
    # the estimate on the asset clock matches the planner there
    est = estimate_session_tokens(8.0, LONG_PROXY, 4.0, text_allowance=0, timestamp_mode="text", start_s=4000.0)
    assert est.total == _segment_cost(4000.0, 8.0)
    # embedding stamps do not grow with time: chunked ingestion keeps the working-interval length
    kw = dict(chunk_seconds=4.0)
    assert (select_policy(4 * 3600, 131072, fallback="chunked_ingestion", **kw).interval_s
            == select_policy(4 * 3600, 131072, fallback="working_interval", **kw).interval_s)


# 8 -------------------------------------------------------------- non-printables
def test_non_printable_counts_controls_not_typographic_spaces():
    fr = ("Bonjour\u202f! Comment allez-vous\u202f? Nous avons trois points\u00a0: la qualité, la sûreté et le coût\u202f; "
          "ensuite nous verrons le reste du programme avec toute l'équipe de recherche cette semaine.")
    ja = ("データ品質は最大のリスクです。\u3000音声と映像はタイムスタンプ順に並べます。\u3000学習は段階的に進めます。"
          "\u3000評価は別の場所で行います。\u3000結果は毎週まとめて報告します。")
    emoji = ("Our family trip was great \U0001F468\u200d\U0001F469\u200d\U0001F467 and we will definitely come back "
             "again next summer with friends.")
    for text in (fr, ja, emoji):
        res = quality_check(text)
        assert res.passed and res.metrics["non_printable_frac"] == 0.0, res.reasons
    for junk in ("\x00\x07\x1b", "\ue000\ue001\ue002", "\U000e0080\U000e0081\U000e0082"):  # Cc, Co, Cn
        assert "non_printable" in quality_check(TEXT_A + junk).reasons
    assert quality_check("line one of the text\n\tline two\r\n" * 3 + TEXT_A).metrics["non_printable_frac"] == 0.0


# 9 ------------------------------------------------------------------ phone rule
@pytest.mark.parametrize("text", [
    "The job ran at 2024-01-15 12:30 and finished.",
    "Logged 2024-01-15 12:30:45 UTC",
    "Logged 15/01/2024 09:05 local time",
    "On 2024-01-15 10 people came.",
    "Population grew to 10 000 000 people.",
    "The budget is 12.345.678 euros.",
    "About 100 000 000 000 stars.",
])
def test_phone_rule_leaves_datetimes_and_grouped_numbers(text):
    assert redact_pii(text).text == text


@pytest.mark.parametrize("text", [
    "Call me at +1 415 555 0100.", "Call 555-867-5309 now.", "Tel +1 (555) 123-4567.",
    "Appelez le 01.23.45.67.89.", "Appelez le 06 12 34 56 78.", "Mi móvil es 612 345 678.", "Ring 020 7946 0958.",
])
def test_phone_rule_still_redacts_phones(text):
    assert [f.kind for f in redact_pii(text).findings] == ["phone"]


# 10 ------------------------------------------------ manifest pins exact parameters
def test_manifest_records_blocked_terms_and_holdout_set(tiny_tokenizer):
    def run(holdout_text, blocked):
        dec = Decontaminator()
        dec.add_holdout_text("eval-1", holdout_text)
        pipe = build_default_pipeline(tiny_tokenizer, dec, seq_len=64, safety=SafetyConfig(blocked_terms=blocked))
        return pipe.run([Document("a", "web", Modality.TEXT, TEXT_A)], _ledger(("web", Modality.TEXT))).manifest

    q1 = "a benchmark question about the capital city of france and its long history of art"
    q2 = "an entirely different holdout item about protein folding and its energy landscape"
    base = run(q1, ("alpha", "beta"))
    params = {t.name: t.params for t in base.transformations}
    for other in (run(q2, ("alpha", "beta")), run(q1, ("gamma", "delta"))):
        assert other.manifest_hash != base.manifest_hash
    assert run(q1, ("Beta", "ALPHA")).manifest_hash == base.manifest_hash  # same effective terms
    assert params["safety_privacy"]["blocked_terms"] == 2 and params["safety_privacy"]["blocked_terms_digest"].startswith("sha256:")
    # the holdout digest is order-independent and covers text, media and events
    rng = np.random.default_rng(3)
    emb = rng.standard_normal((2, 8))
    a, b = Decontaminator(), Decontaminator()
    a.add_holdout_text("t1", q1); a.add_holdout_media("m1", emb); a.add_holdout_events(["ev"])  # noqa: E702
    b.add_holdout_events(["ev"]); b.add_holdout_media("m1", emb); b.add_holdout_text("t1", q1)  # noqa: E702
    assert a.params() == b.params()
    b.add_holdout_events(["ev-2"])
    assert a.params()["holdout_digest"] != b.params()["holdout_digest"]


# 11 ------------------------------------------------------------ unspaced scripts
@pytest.mark.parametrize("script,text", [
    ("Khmer", "ភាសាខ្មែរគឺជាភាសាដែលសរសេរដោយមិនដកឃ្លារវាងពាក្យ ហើយប្រើការដកឃ្លាដើម្បីបំបែកឃ្លាប៉ុណ្ណោះ អ្នកអានត្រូវបំបែកពាក្យដោយខ្លួនឯង"),
    ("Lao", "ພາສາລາວເປັນພາສາທີ່ຂຽນໂດຍບໍ່ມີການເວັ້ນວັກລະຫວ່າງຄຳ ແລະໃຊ້ການເວັ້ນວັກເພື່ອແບ່ງປະໂຫຍກເທົ່ານັ້ນ ຜູ້ອ່ານຕ້ອງແຍກຄຳເອງ"),
    ("Myanmar", "မြန်မာဘာသာစကားသည်စကားလုံးများကြားတွင်နေရာလွတ်မထားဘဲရေးသားသောဘာသာစကားဖြစ်သည် စာဖတ်သူသည်စကားလုံးများကိုကိုယ်တိုင်ခွဲခြားရသည်"),
    ("Tibetan", "བོད་ཀྱི་ཡི་གེ་ནི་ཚིག་གི་བར་ལ་བར་སྟོང་མི་འཇོག་པར་ཚེག་གིས་ཚིག་ཕྲད་སོ་སོར་འབྱེད། ཀློག་མཁན་གྱིས་ཚིག་རང་ཉིད་ཀྱིས་དབྱེ་དགོས།"),
])
def test_unspaced_southeast_asian_scripts_skip_word_rules(script, text):
    assert detect_script(text)[0] == script and not whitespace_delimited(script)
    res = quality_check(text)
    assert res.passed, res.reasons
    assert not quality_check(text[:12] * 12).passed  # the character-repetition proxy still applies


# 12 -------------------------------------------------------- PII limit per document
def test_max_pii_findings_counts_the_whole_document():
    stage = SafetyPrivacyStage(SafetyConfig(max_pii_findings=3))
    audio = MediaMeta(duration_s=40, has_audio=True, sample_rate=16000)

    def segs(n):  # fresh objects: the stage redacts segments in place
        return [TimedSegment(i * 1000, i * 1000 + 900, f"next customer is user{i}@example.com") for i in range(n)]

    d = stage.process(Document("call", "calls", Modality.AUDIO, media=audio, segments=segs(40)), _ctx())
    assert d.action == "drop" and d.reasons == ("pii_dump",) and d.detail["n_findings"] == 4
    mixed = Document("mixed", "calls", Modality.AUDIO, media=audio, text="Host: host@example.com, backup@example.com",
                     segments=segs(2))
    assert stage.process(mixed, _ctx()).reasons == ("pii_dump",)  # 2 in the text + 2 in segments > 3
    assert stage.process(Document("few", "calls", Modality.AUDIO, media=audio, segments=segs(3)), _ctx()).action == "modify"


# 13 ------------------------------------------------ markers for every AV window
@pytest.mark.parametrize("duration,chunk,video,audio", [(4.0, 1.0, True, False), (1.093, 0.5, True, True), (12.0, 4.0, True, True)])
def test_interleave_marks_every_planned_window(duration, chunk, video, audio):
    est = estimate_session_tokens(duration, LONG_PROXY, chunk, text_allowance=0, has_video=video, has_audio=audio)
    toks, mods, times = interleave_av_tokens(plan_av_chunks("a", duration, LONG_PROXY, chunk, video, audio), 512, 64)
    assert len(toks) == len(mods) == len(times) == est.total
    marker_times = [t for tok, t in zip(toks, times) if tok == special_id("<|av_chunk|>", 512, 64)]
    assert marker_times == [int(k * chunk * 1000) for k in range(est.n_windows)]


def test_pipeline_row_marks_windows_without_sampled_frames(tiny_tokenizer):
    policy = SamplingPolicy("p2", 2.0, 4, 6.25)
    frames = (0, 500, 1000, 1500, 6000, 6500, 7000, 7500)  # camera paused for 4.5 s
    doc = Document("vfr", "av", Modality.VIDEO, media=MediaMeta(duration_s=8.0, has_video=True, width=320, height=240,
                                                                frame_times_ms=frames),
                   segments=[TimedSegment(2500, 3000, "paused here"), TimedSegment(6100, 6400, "back again")])
    res = build_default_pipeline(tiny_tokenizer, seq_len=256, policy=policy, chunk_seconds=2.0).run(
        [doc], _ledger(("av", Modality.VIDEO)))
    d = res.documents[0]
    assert sorted({c.window for c in d.av_chunks}) == [0, 3]  # windows 1 and 2 sampled no frame
    av_chunk = tiny_tokenizer.special_id("<|av_chunk|>")
    est = estimate_session_tokens(8.0, policy, 2.0, text_allowance=0, has_audio=False)
    assert d.tokens.count(av_chunk) == est.n_windows == 4
    marks = [i for i, t in enumerate(d.tokens) if t == av_chunk]
    paused = tiny_tokenizer.encode("paused here")
    at = next(i for i in range(len(d.tokens)) if d.tokens[i:i + len(paused)] == paused)
    assert marks[1] < at < marks[2]  # a caption in an empty window follows that window's markers
