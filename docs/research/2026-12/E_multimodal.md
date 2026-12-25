# Track E: multimodal design for M63-Omni (encoders, video and audio tokenisation, temporal grounding, omni training, editing data and evals)

Research date: 2026-12-25. Baseline compared against: `docs/IMPROVEMENTS.md` (2026-11-01 snapshot) and the code in
`m63_omni/model/encoders.py`, `m63_omni/model/interleave.py`, `m63_omni/data/mixture.py`, `configs/{full,recommended}.yaml`.

Tags: **[P]** I read the number in the primary source (paper full text through the HF papers mirror, model card or
config file). **[S]** search snippet or secondary source only. **[U]** unverified or conflicting. **[D]** my own
derivation from [P] numbers. Unless marked "independent", every benchmark number is **author-reported**.

---

## 0. Summary (the ten things that matter most)

1. **The main architecture bet is now in production elsewhere.** Qwen3.5 (Feb 2026) is a 3:1 Gated-DeltaNet : gated-attention
   hybrid with sparse MoE, trained with early fusion on multimodal tokens. Its card claims "cross-generational parity with Qwen3"
   on text [P]. Kimi K2.5 ran a controlled ablation: vision tokens injected **early at a low ratio (10%)** beat injection at
   mid-training (20%) or late (50%) on five of six axes, including OCR (65.7 vs 61.5) and text knowledge (45.5 vs 43.1).
   Text reasoning was a tie (58.5 vs 58.6) [P].
   → Replace the 0.35T text-only warm-up in `STAGE_A` with early, low-ratio media (keep the warm-up as an ablation arm).
2. **Text and tool regression is still real, and IFEval alone does not show it.** Qwen3.5-Omni-Plus ties its text
   sibling on IFEval (89.7 vs 89.7) but loses 2.8 points on BFCL-V4, 1.7 on TAU2 and 5.0 on AA-LCR [P].
   Nemotron 3 Nano Omni used only ~6–7% text in its omni SFT stages and lost 7.0 points on AIME25 and 5.1 on LiveCodeBench [P].
   Qwen3.8-Omni-Flash kept ~44% text in its general stage, distilled from multiple teachers, and reached parity
   (IFBench 81.5 vs 81.3; SWE-bench Pro 63.3 vs 62.5) [P]. The M63 parity gate (2-point margin on BFCL) is at real risk.
   Fixes that worked elsewhere: high text share, specialist or multi-teacher on-policy distillation, text-to-media
   on-policy self-distillation, and joint RL. In Kimi K2.5, visual RL *raised* MMLU-Pro by 1.7 points [P].
3. **For hour-long footage, an agent that zooms in beats packing everything into context.** On LVOmniBench, Qwen3.8-Omni-Flash
   gains 10.3 points (63.3 → 73.6) when it plans, calls tools and fetches segments on demand instead of reading the whole input
   statically. On OmniVideoBench this cut tokens per query by 45.7% while gaining 4.4 points [P]. M63 is an orchestrator that
   already has tools. → Add a `media.inspect` re-encode tool and train glance-then-zoom trajectories. This is the best
   quality-per-token lever found for long footage.
4. **Model-side temporal grounding is accurate to about 1–2 s, not ±160 ms.** The best open 8B model scores mIoU 55.2 on
   re-annotated Charades and R1@0.7 of 35.2 [P]. Charades-STA itself has annotation-accuracy problems in 34.9% of samples [P].
   → Change the timing contract. The model emits *anchored* edit points (word, shot, beat or silence, plus an approximate
   time) and the sidecars snap them to frames. Sidecar accuracy is now good enough: Qwen3-ForcedAligner-0.6B has a mean
   word-boundary shift of 32.4 ms on human-labelled data (Apache-2.0) [P], about one frame at 30 fps [D].
5. **Interleaved text timestamps are confirmed, and the format should be tightened.** Qwen3.5-Omni moved from absolute-time
   position IDs to a text timestamp in seconds before *every temporal patch*, plus timestamps at random intervals inside audio.
   Its stated reason: absolute-time position IDs become "excessively sparse" for long inputs [P]. TimeLens: interleaved text
   timestamps in raw-seconds format ("10.2s") beat position-embedding and visual-overlay methods [P].
   Keye-VL-2.0, LongCat-Flash-Omni and Molmo2 all use per-frame text timestamps [P].
   → Keep `timestamp_mode: text`, switch to one-decimal seconds, and stamp every frame group rather than every 2-s window.
6. **A near-exact shape match exists for audio-encoder init.** The audio encoder inside Qwen3-ASR-1.7B (Apache-2.0) is
   24 layers × 1024 wide × 16 heads with a 4096 FFN and 128-bin mel input (25 ms window, 10 ms hop) [P]. M63's encoder is
   20 × 1024 × 16 heads, MLP ratio 4, 128 mel, 25/10 ms. It is an AuT-family encoder (12.5 Hz, 80 ms per token), trained on
   tens of millions of pseudo-labelled hours [P].
   → Replace the "Whisper init" ablation with an "AuT init" arm (`audio_layers: 24`), with Parakeet-TDT (CC-BY-4.0, 12.5 Hz,
   used by Nemotron Omni) as the alternative.
7. **Vision encoders.** No newer Perception Encoder (PE) image tower was found through Dec 2026. The newest PE releases are
   PE-AV and PE-A-Frame (Dec 2025, Apache-2.0) [P].
   - Licences [P]: PE Apache-2.0; SigLIP 2 Apache-2.0; C-RADIOv4 NVIDIA Open Model License (commercial use allowed, but
     distilled from DINOv3-7B and SAM3); DINOv3 custom gated licence; Web-SSL CC-BY-NC-4.0 (**reject**); AIMv2 apple-amlr
     (**reject**).
   - LongCat-ViT (637M) was trained **from scratch** on 14.6B samples, with a decaying feature-distillation loss from a frozen
     pretrained model [P]. That is a governance-friendly middle path.
   → Keep PE-L/14 init as the default. Add a "from scratch + decaying distillation from PE" arm.
8. **Video tokenisation can be cheaper without loss.**
   - Conv3D tubelets (2 frames → 1) cut LLM tokens by 47%, at −0.08 to −0.17 average points [P].
   - Efficient Video Sampling (EVS) pruning is flat up to q = 0.7 [P].
   - MiniCPM-V 4.5's 3D resampler encodes 6 s of 2-fps 448² video in 128 tokens [P].
   - Qwen3.5 **removed DeepStack** (`deepstack_visual_indexes: []`; Qwen3-VL used [8, 16, 24]) [P].
   → Make M63's temporal aggregator a window-level 3D resampler, add tubelets, defer DeepStack.
9. **Editing benchmarks now exist, and agents score badly on them.**
   - Timeline-Bench (Sep 2026): the best agent resolves 26.8% of 56 real edit jobs. 562 of 771 unresolved runs fail *only*
     the craft-quality test, and agents "perceive footage through stills and transcripts" [P].
   - FrontierCutBench (Dec 2026): no agent reaches 60/100, and 65.4% of runs lose points to temporal boundary errors [P].
   - Also new: RoughCut-Bench, ChatVE-Bench (VideoBanana), StudioBench and CutCraft (§4.4).
10. **Licensing correction.** LAION-BVD (80M videos, ~13.5M h) is CC-BY-4.0 **for the URL metadata only**. The media is
    available only to academic and non-commercial researchers [P]. Pexels and Pixabay terms prohibit at-scale ML training or
    scraping [S]. No new commercially clean large video corpus was found.

---

## 1. Top findings, ranked by expected impact on M63

### F1. Early, low-ratio media from step 0 beats a text-only warm-up (curriculum) — ADOPT as default, ABLATE the warm-up

**Evidence**
- **Kimi K2.5 tech report** (arXiv 2602.02276, 2026-02-03), Table 1 [P]. The total vision and text budgets were held fixed;
  only injection time and ratio varied.

  | Injection | Vision : text | Vision knowledge | Vision reasoning | OCR | Text knowledge | Text reasoning | Code |
  |---|---|---|---|---|---|---|---|
  | Early (0%) | 10:90 | 25.8 | 43.8 | 65.7 | 45.5 | 58.5 | 24.8 |
  | Mid (50%) | 20:80 | 25.0 | 40.7 | 64.1 | 43.9 | 58.6 | 24.0 |
  | Late (80%) | 50:50 | 24.2 | 39.0 | 61.5 | 43.1 | 57.8 | 24.0 |

  "Vision ratio has minimal impact on final multimodal performance… early fusion with a lower vision ratio yields better
  results" [P]. Ablation model scale is not given [U]. The production model then added 15T vision-text tokens on top of a
  near-final K2 checkpoint [P].
- **Qwen3.5** model card (Feb 2026): "Early fusion training on multimodal tokens achieves cross-generational parity with Qwen3
  and outperforms Qwen3-VL" [P]. The 9B config shows hidden size 4096 and a layout of 8 × (3 GDN + 1 gated attention),
  the same family as M63 [P].
- **"Scaling Native Multimodal Pre-Training From Scratch"** (Tencent, arXiv 2607.22043, 2026-07) [P]:
  - Setup: encoder-free MoE models up to ~3B active, trained from scratch; 250B text tokens held fixed while 0–75B
    multimodal tokens were added.
  - "Introducing multimodal data leaves aggregate text performance unaffected" across six scales (71M upward).
  - Text-pure spatial reasoning improved.
  - The language compute-allocation law does not depend on mixture; the multimodal law does. Text-heavy mixtures become
    compute-efficient only at larger model sizes.
  - Scale caveat: ≤A3B and ≤325B tokens.
- **Counterexamples to IMPROVEMENTS' premise that "every peer started from a pretrained text model"** [P]:
  - Qwen3.5 (vision-language, not omni) is trained early-fusion.
  - LongCat-Flash-Omni did start from 16T tokens of text pretraining, then added speech (text:audio 2:1), then vision
    (text:vision 2:1).

**M63 change**
- `m63_omni/data/mixture.py::STAGE_A`: set `warmup_positions=0`. Start at roughly 85/10/0/5/0
  (text/image/video/audio/AV) and ramp linearly to the supply-capped Stage A mix by ~0.5T positions.
- Keep the current 0.35T text-only warm-up as the **control arm** in the proxy tournament.
- Keep the text *token budget* fixed and add media on top (the Tencent result), instead of displacing text.

**Expected effect:** small vision gains (+1.6 knowledge, +4.8 reasoning, +4.2 OCR in K2.5's ablation, early vs late) and
no text loss (text knowledge +2.4).
**Cost:** none (a schedule change). **Risk:** K2.5's ablation scale is unknown, and M63 is trained from scratch
(K2.5's ablation pre-trained text first by a calculated amount). The proxy tournament has to decide.

### F2. Instruction-following and tool-calling regression: what actually prevented it in 2026 — ADOPT a bundle, and widen the parity gate

**Evidence** [P unless noted]

| Model (date) | Text share in main multimodal stage | IFEval / IFBench vs text sibling | Tool, agent and long-context vs text sibling | Post-training |
|---|---|---|---|---|
| Qwen3-Omni-30B-A3B (2025-09) | 0.57T of ~2.26T ≈ 25% [D] | claims "no degradation" | — | SFT → strong-to-weak distillation (off- then on-policy) |
| Qwen3.5-Omni-Plus (2026-04) | 0.92T of ~4.29T ≈ 21% [D] | IFEval 89.7 = 89.7; IFBench 52.6 vs 51.1 | **BFCL-V4 63.3 vs 66.1 (−2.8)**; TAU2 81.0 vs 82.7; **AA-LCR 57.0 vs 62.0**; MMLU-Pro 85.9 vs 86.8 | specialist distillation → text→audio on-policy distillation → interaction RL |
| Qwen3.8-Omni-Flash (2026-09) | **1.1T of 2.5T = 44%** | IFBench 81.5 vs 81.3 | SWE-bench Pro 63.3 vs 62.5; DeepSWE 57.8 vs 58.7; GPQA 91.0 vs 91.7 | multi-teacher distillation → unified RL with modality-consistency rewards |
| Nemotron 3 Nano Omni (2026-04) | SFT only: text 6.1% (16K stage), 7.2% (48K), ~9% (256K) | IFBench 74.2 vs 71.5 (+2.7) | **AIME25 82.1 vs 89.1 (−7.0)**; **LiveCodeBench 63.2 vs 68.3 (−5.1)**; MMLU-Pro −1.0; TauBench V2 +0.5 | staged SFT, then text, image and omni RL |
| MiniCPM-o 4.5 (2026-04) | text instruction data mixed in | IFEval-PLS 84.7 vs 83.0 | **MMLU 77.0 vs 81.7; Math500 77.0 vs 84.0** | frozen speech pretraining, then joint SFT |
| Keye-VL-2.0 (2026-06) | ~40% text-only of a ~500B-token SFT corpus | — | — | cross-modal MOPD with **13 RL-trained domain teachers** routed by task and modality |
| Kimi K2.5 (2026-02) | — | — | after visual RL: **MMLU-Pro 84.7 → 86.4, GPQA-D 84.3 → 86.4, LongBench v2 56.7 → 58.9** | "zero-vision SFT" (text-only SFT activates visual tool use), then joint text and vision RL organised by ability, not modality |

What the table shows:
1. **IFEval-style instruction following is now usually preserved.** The losses have moved to function calling (BFCL),
   long-context reasoning, maths and code. M63's gate (`eval/parity.py`: IFEval + BFCL) is pointed at the right skills, but
   BFCL alone at a 2-point margin would *fail* Qwen3.5-Omni-Plus [D].
2. **Text share correlates with parity:** 44% (Qwen3.8) gives parity; ~21% (Qwen3.5-Omni) and 6–9% (Nemotron SFT) give
   regressions [D]. This is confounded by different post-training recipes.
3. **Multi-teacher on-policy distillation is the 2026 consensus** (Qwen3.5-Omni, Qwen3.8-Omni, Keye-VL-2.0, Talker MOPD).
   Qwen3.8 says it "reduces interference among modalities and task domains" compared with fine-tuning on a mixed set [P].
4. **Modality-specific routers** exist (Ming-Flash-Omni: "a sparse MoE language model with distinct routers per modality"
   [P]), but no 2026 paper reported a text-parity ablation for them [U]. Qwen and Kimi did not use them.

**M63 changes**
- Curriculum: keep text ≥ ~45% of positions in Stages A–C, and ≥ ~40% of SFT tokens (Keye) [D from peers].
  The supply cap in IMPROVEMENTS §2 (text ~79%) already satisfies this.
- Post-training (Track on post-training owns details):
  1. *Modality-consistency self-distillation* (Qwen3.5-Omni Stage 2). For every media-conditioned tool-call prompt that has
     a text-equivalent rendering, use the model's own text-conditioned response as the target. The equivalent comes from
     the sidecar transcript, shot list or caption. No external teacher is needed, so the flagship-ToS issue does not arise.
  2. Multi-teacher on-policy distillation from in-house specialists (text-tool, grounding, audio) trained from the same base.
  3. "Zero-vision SFT" for tool use, then joint RL (Kimi K2.5).
- Parity gate: add **TAU2-style multi-turn tool use** and **AA-LCR / LongBench v2** to `m63 parity` alongside IFEval and BFCL.
  Report per-category BFCL drops (multi-turn, parallel), since those are where omni models slip.

**Risk:** the text-share/parity correlation is observational. Effect sizes are in the 1–7 point range.

### F3. Glance-then-zoom: tool-driven evidence gathering for long footage — ADOPT (tool plus SFT/RL data)

**Evidence**
- **Qwen3.8-Omni** (arXiv 2609.25611, 2026-09-22), §6.2.2 [P]. "Static" means direct ingestion; "Qwen Code" means an agent
  that plans, calls tools and iteratively locates and verifies evidence.
  - OmniVideoBench 63.4 → 67.8; Video-MME-v2 65.0 → 71.3; LVOmniBench 63.3 → 73.6.
  - Tokens per query on OmniVideoBench: 145,736 → 79,117 (−45.7%).
  - Gemini 3.8 Flash also gains on two of the three benchmarks, so the effect is not specific to Qwen.
- **Timeline-Bench** (arXiv 2609.35143, 2026-09-28) [P]: frontier agents fail mostly on craft because they "perceive footage
  through stills and transcripts and check their renders for defects, not craft". That argues for native AV perception
  *inside* the agent loop, not only at ingest.

**M63 change**
- New control-plane tool `media.inspect{asset_id, t0, t1, fps, tokens_per_frame, audio_hifi}`. It returns encoder tokens for a
  sub-span at a higher rate: e.g. 2–4 fps, 64–256 tokens per frame, audio at 12.5 Hz. The tool result is interleaved as an
  AV part.
- The global first pass stays at the lean inference rate (video ~8 positions/s, audio 6.25 Hz).
- Synthetic training trajectories: question or brief → global pass → `inspect` calls → answer or edit plan, with verifiable
  rewards (grounding IoU, answer correctness).
- Serving: encoder embeddings for re-inspected spans are cached by (asset hash, span, rate). The EPD cache already exists in
  the plan.

**Expected effect:** +4 to +10 points on long-video QA at about half the tokens [P, Qwen-specific]. It also directly enables
zooming on on-screen text (titles, lower thirds), which an 8 positions/s stream cannot read.
**Cost:** one tool, plus trajectory data generation. **Risk:** extra latency per extra tool round-trip. Qwen did not report
latency [P].

### F4. Temporal grounding precision: the model gives anchors, sidecars give frames — ADOPT (contradicts the ±160 ms contract)

**Evidence**
- **TimeLens** (arXiv 2512.14698, 2025-12-16) [P]:
  - Legacy benchmarks are noisy. In Charades-STA, 20.6% of samples violate query uniqueness and 34.9% have
    annotation-accuracy issues.
  - On the re-annotated TimeLens-Bench, mIoU on Charades / ActivityNet / QVHighlights:
    - TimeLens-8B: 55.2 / 53.2 / 65.5
    - Qwen3-VL-8B: 48.3 / 46.8 / 59.4
    - Gemini-2.5-Pro: 52.8 / 58.1 / 70.4
  - R1@0.7 on Charades-TimeLens is at most 35.2 (open models).
  - In the timestamp-encoding ablation, "interleaved textual prefix with raw timestamps is the most effective approach";
    position-embedding methods "yield unsatisfactory results".
  - Thinking-free RL with verifiable rewards beat SFT and thinking-RL.
- **Keye-VL-2.0** (arXiv 2606.10651, 2026-06) [P]: mIoU 58.5 (ActivityNet), 70.1 (QVHighlights), 58.4 (Charades), on the
  TimeLens versions. Qwen3.5-35B-A3B scores 53.2 / 65.7 / 49.1. Keye prepends a natural-language timestamp to each frame.
- **TimeLens2** (arXiv 2607.17423, 2026-07) [P]: treats evidence as *interval sets* and uses an exact 1-D Wasserstein reward
  plus tIoU. Gains over Qwen3-VL backbones are +14.2 / +13.0 / +18.1 mIoU (2B / 4B / 8B).
- **FrontierCutBench** (arXiv 2612.29424, 2026-12-17) [P]: "temporal boundary errors (65.4%)" of applicable runs. Event
  extraction peaks at 37.51/100.
- Derived [D]: an mIoU of ~0.55 on ~30-s Charades clips with ~8-s moments implies boundary errors of roughly 1–2 s. That is
  more than an order of magnitude looser than ±160 ms, and ±1 frame is 33–42 ms.

**Sidecar accuracy (2026)**
- **Qwen3-ForcedAligner-0.6B** (Qwen3-ASR report, arXiv 2601.21337, 2026-01-30) [P]. Mean absolute word-boundary shift (AAS)
  on human-labelled sets is **32.4 ms**, against 101.2 ms (NFA) and 141.3 ms (Monotonic-Aligner). On 300-s concatenations
  it is 24.8 ms. It covers 11 languages, up to 300 s per call, at RTF ~0.001. Licence: Apache-2.0 (model card) [P].
- **PE-A-Frame** (Meta, 2025-12, Apache-2.0) [P]: frame-level audio–text embeddings every 40 ms, returning start/end spans
  for free-text sound-event queries. Useful as an SFX-boundary sidecar.
- **OmniShotCut** (arXiv 2604.24762, 2026-04) [P]: relational shot-boundary detection trained on *synthetic* transitions with
  exact boundaries, plus a new wide-domain benchmark. The transition taxonomy fits editing (hard cut, jump cut, dissolve,
  fade, wipe).
- **Beat This!** (2024) beat and downbeat tracker: MIT licence [P from LICENSE file]. **TransNetV2**: MIT [P].

**M63 change** (actions schema plus control plane)
- Replace the "model gives ±160 ms, sidecars snap" rule with anchored time references in `m63.actions/v1`. For example:
  `{"at": {"anchor": "word_end|word_start|shot_boundary|beat|downbeat|silence_start|sfx_onset", "ref": "<token or label>", "near_s": 734.2, "window_s": 1.5}}`.
- The control plane resolves each reference deterministically inside the window: aligner words, shot list, beat grid. It
  returns the resolved frame in the tool result, so the model sees the actual cut point.
- Keep raw `t_s` only for "free" cuts, snapped to the nearest frame.
- Training: an RL reward on resolved-frame error (frames), plus a tIoU / temporal-Wasserstein reward for spans (TimeLens2).
- Eval: report (a) model raw-time error in seconds and (b) post-snap frame error, as % within ±1 frame (§4.4).

**Expected effect:** frame accuracy becomes a guarantee of the tools, as IMPROVEMENTS intended, but without assuming model
precision that no 2026 model has. **Risk:** the schema change touches the validator and the synthetic-edit generator
(`agent/timeline.py`).

### F5. Audio encoder: initialise from an AuT-family encoder (Apache-2.0), keep 12.5 Hz for training — ABLATE (replaces the Whisper arm)

**Evidence** [P]
- Qwen3-Omni (arXiv 2509.17765, 2025-09): AuT trained from scratch on **20M h** of supervised audio, **12.5 Hz** (80 ms),
  ~0.6B parameters, dynamic attention windows of 1–8 s. It "replace[d] Whisper".
- Qwen3.5-Omni (arXiv 2604.15804, 2026-04): AuT at **6.25 Hz** (160 ms), **40M h** of audio–text pairs generated by Qwen3-ASR,
  zh:en:multilingual = 3.5:3.5:3. Qwen3.8-Omni (2026-09) keeps 6.25 Hz and adds a Spatial-AuT for first-order ambisonics.
- **Qwen3-ASR-1.7B** config (Apache-2.0): audio encoder with 24 layers, d_model 1024, 16 heads, FFN 4096, 128 mel bins,
  windowed attention (`n_window` 50 train / 800 infer). Qwen3-ForcedAligner discretises at 80 ms with this AuT encoder.
- Nemotron 3 Nano Omni (arXiv 2604.24954, 2026-04): Parakeet-TDT-0.6B-v2 FastConformer, ~12.5 tokens/s, 30-s segments,
  trained on inputs from 0.5 s to 20 min. Licence CC-BY-4.0 (model card), **English-only** (a multilingual v3 exists).
- MiniCPM-o 4.5 (arXiv 2604.27393, 2026-04): Whisper-medium at 50 Hz → MLP 5× → **10 tokens/s**.
- LongCat-Flash-Omni (arXiv 2511.00279, 2025-10): streaming FSMN encoder at 80 ms, trained with CTC.
- Ming-Flash-Omni (arXiv 2510.24821, 2025-10): Whisper encoder.

**Reading**
- 12.5 Hz is the modal choice. 6.25 Hz is used only by Qwen, with 40M h behind it [P]. M63's plan (train at 12.5 Hz,
  infer at 6.25 Hz via a learned 2× pool) stays reasonable. In editing, word-level timing comes from the aligner sidecar
  (F4), so a 160-ms token rate is acceptable at inference [D].
- Shape fit: M63 `AudioEncoder` is 20 × 1024, 16 heads, `audio_mlp_ratio` 4, `mel_bins` 128, `window_ms` 25, `hop_ms` 10.
  That matches the Qwen3-ASR AuT except for depth (24) and the front-end. AuT uses Conv2D blocks with
  `downsample_hidden_size` 480 for 8×; M63 uses stride-2 Conv1d [P config vs code].

**M63 change** (`m63_omni/model/encoders.py`, `config.py`)
- Add `audio_init: none|aut|parakeet|whisper`. For `aut`:
  - set `audio_layers: 24` and `audio_downsample: 8` (12.5 Hz native);
  - port the Conv2D front-end;
  - keep M63's causal / two-chunk-lookback mask (AuT was trained with dynamic windows, so it should adapt);
  - keep the CTC head and the learned 2× pool for 6.25 Hz inference.
- Governance: AuT's training audio is undisclosed and pseudo-labelled [U]. This is the same "web-crawl provenance" question
  as PE. Parakeet (CC-BY-4.0; Granary plus NeMo ASR set) has better-documented data [P card lists datasets].

**Expected effect:** avoids training a 20-layer encoder on ~2.5–3M cleared hours when peers used 20–40M h.
**Risk:** licence and provenance review; front-end mismatch costs a short re-alignment phase.

### F6. Vision encoder choice and the "from scratch" governance question — keep PE-L/14 default; add two arms

**Evidence** [P unless noted]
- **PE family on HF:** PE-Core, PE-Lang and PE-Spatial (Apr–Jul 2025, Apache-2.0), including `PE-Lang-L14-448-Tiling`.
  New since IMPROVEMENTS: **PE-AV** (small/base/large; contrastive audio-video-text on PE-L frames at 30 fps plus DAC-VAE audio
  at 25 Hz; ~O(100M) captioned AV pairs) and **PE-A-Frame** (40 ms audio frames). Both are Apache-2.0, paper arXiv 2512.19687
  (2025-12-22). No "PE 2" image tower found (search of `hf://models/facebook` and HF papers, Dec 2026).
- **SigLIP 2 So400m:** Apache-2.0. It is the base of the Qwen3-VL and Qwen3.5 ViT (27 layers × 1152, patch 16, temporal patch 2,
  2×2 merge), of Kimi's MoonViT-3D (SigLIP-SO-400M init) and of Keye-VL's ViT (SigLIP-400M-384-14).
- **C-RADIOv4** (2026-01-27): SO400M 431M and H 653M; teachers SigLIP2-g, DINOv3-7B and SAM3; up to 2048 px; NVIDIA Open
  Model License ("ready for commercial/non-commercial use"). Nemotron 3 Nano Omni uses C-RADIOv4-H. Whether the DINOv3/SAM3
  teacher licences flow down is unverified [U].
- **DINOv3:** custom `dinov3-license`, gated. **Web-SSL:** CC-BY-NC-4.0 → **REJECT**. **AIMv2:** `apple-amlr` → **REJECT**.
- **OCR quality.** A controlled LLaVA-NeXT swap (IronViT, arXiv 2609.29252, 2026-09) reportedly scores OCR/document:
  DINOv3-L ~41.9, PE-Core-L ~57.4, SigLIP2 ~57.9, C-RADIOv4 ~57.7 [S]. The full text was not on the mirror, so this is
  unverified. Direction: DINOv3 is weak on OCR; the other three are tied.
- **From-scratch precedent:** LongCat-ViT, 637M, patch 14, 32 layers × 1280, 2D-RoPE, trained **from scratch** on 14.6B
  samples with feature distillation from a frozen pretrained vision model, weighted down over training. This contradicts
  IMPROVEMENTS' "none of 7 open omni models trains its ViT from scratch".

**M63 change**
- Default: PE-L/14 init (exact 24 × 1024 / 4096 / 16 heads / p14 match, as IMPROVEMENTS says).
- Arm B (governance-friendly): from-scratch ViT with a decaying cosine-distillation loss to frozen PE-L features for the
  first ~20–30% of encoder training (LongCat recipe).
- Arm C (video-tuned): Qwen3.5 ViT (Apache-2.0, 27 × 1152, p16). Shape change; provenance [U].
- PE-Lang vs PE-Core for OCR and UI: PE-Lang is the variant aligned for MLLM use (per the PE paper; not re-read this
  pass) [S]. Its weights are Apache-2.0 [P], so prefer `PE-Lang-L14-448(-Tiling)` if the tournament ties.

### F7. Video tokens: tubelets, a window-level 3D resampler, inference pruning; DeepStack deferred — ABLATE (3D resampler and EVS), DEFER (DeepStack)

**Evidence: token savings at measured quality** [P]

| Method (source, date) | Mechanism | Token or compute saving | Quality effect |
|---|---|---|---|
| Conv3D tubelet T = 2 (Nemotron 3 Nano Omni, 2026-04; also LongCat, Qwen3-VL/3.5 `temporal_patch_size: 2`) | fuse 2 frames before the ViT | 512-frame video: 141K → 75K tokens (−47%); TTFT −25% | average over 4 benchmarks −0.17 (128f) / −0.08 (256f) |
| EVS (runtime, same paper) | drop tokens that change least between tubelets, keep first tubelet | with Conv3D, q = 0.5: 75K → ~42K (−70% vs baseline); TTFT −33% | about −0.4 average; flat through q = 0.7; LongVideoBench drops at q ≥ 0.9 |
| 3D resampler (MiniCPM-V 4.5, 2025-09) | learned queries over 6 frames | 6-s 2-fps 448² clip → 128 tokens (12–24× fewer than Qwen2.5-VL / InternVL3) | Video-MME state of the art under 30B at 8.7% of Qwen2.5-VL-7B's inference time |
| MoonViT-3D (Kimi K2.5, 2026-02) | 4 frames as one spatiotemporal volume, patch-level temporal average | 4× longer videos in the same context | LongVideoBench 79.8 (K2.5) |
| STORM (NVIDIA, 2025-03) | Mamba temporal encoder, then temporal and spatial pooling | up to 8× compute, 2.4–2.9× decode latency | >5% better on MLVU / LongVideoBench |
| Training-free pruning on pretrained VLMs (FastV, VisionZip, DyCoke, FastVID, HoliTom) | attention or similarity pruning | variable | at very low retention FastV and VisionZip lose ~15–19%; FastVID and HoliTom hold better [S]; no single fair comparison exists [S] |
| Agentic zoom (Qwen3.8-Omni, F3) | fetch only the spans needed | −45.7% tokens | +4.4 to +10.3 points |

- **DeepStack:** Qwen3-VL-8B `deepstack_visual_indexes: [8, 16, 24]`; Qwen3.5-9B `[]` [P config].
  No ablation was published for the removal [U].
- **Rate check** [D]:
  - Qwen3.5-Omni handles 400 s of 720p at 1 fps in 256K, about 450 tokens/s.
  - Nemotron is ~275 tokens/frame before Conv3D and EVS.
  - MiniCPM-V 4.5 is ~21 tokens/s.
  - M63's planned ~8 video positions/s at inference is about 2.6× leaner than the leanest peer. Without zoom (F3) it will
    miss small on-screen text.

**M63 change** (`encoders.py`)
1. `VisionEncoder.patch_embed`: add `temporal_patch_size: 2`. Implement it as a Conv3d initialised from the 2-D weights ÷ 2
   (Qwen convention). Images are duplicated to 2 frames.
2. Turn `TemporalAggregator` into a **window-level 3D resampler**: learned queries cross-attend over all tubelet patches in
   one AV window (frame-causal across windows, as now) and emit `tokens_per_window` (16–64 per 2-s window), instead of
   per-frame tokens. Keep the per-frame path behind a flag for image-like keyframes (shot-aware sampling).
3. Optional EVS-style runtime pruning in `MultimodalFrontEnd.encode_video` (`video_keep_ratio`, default 1.0). Text timestamps
   carry time, so dropping tokens does not break temporal reference.
4. DeepStack: DEFER (was "ablate").

### F8. Interleave format: per-frame-group decimal timestamps, audio stamps, explicit boundaries, sidecar text — ADOPT

**Evidence** [P]
- Qwen3.5-Omni prepends "each video or audio-video temporal patch with an explicit timestamp represented as a formatted text
  string in seconds". For audio it inserts "timestamps at random intervals". It keeps TM-RoPE (160 ms per temporal ID) in
  attention. Qwen3.8-Omni keeps this "without modification".
- TimeLens implementation: one decimal ("10.2s") prepended to each frame's tokens.
- LongCat: "Second{i}" before each frame; streaming chunks `<timestamp>: <video> <audio-start> <audio> …`; 1-s chunks while
  the user is speaking, 2-s chunks at 0.5 fps while the model responds.
- MiniCPM-o 4.5, full-duplex ablation: 1.0-s chunks with **explicit** boundary tokens are best (IFEval 0.29). At 0.2 s:
  0.10; at 0.1 s: 0.10. Implicit boundaries: 0.22.
- Molmo2: subtitles "marked with text timestamps" are added as text after the visual input; 2 fps; 3×3 pooling per frame;
  384 frames at inference.

**M63 change** (`interleave.py`, `data/media.py::timestamp_text`)
- Change `timestamp_text` to one-decimal seconds (`"734.2s"`). Emit one per **frame group or tubelet** inside a window, not
  only `<|av_chunk|> <start>`. Cost: about +0.5–1.5 positions/s at 0.5–1 fps [D].
- For audio-only parts, emit a stamp every N windows at random intervals of 10–30 s (Qwen3.5-Omni).
- Keep explicit `<|av_chunk|>` boundaries (MiniCPM-o). Keep `av_chunk_ms: 2000` offline. Add `av_chunk_ms: 1000` for the live
  or streaming mode (LongCat, MiniCPM-o).
- **Sidecar text in-window** (new): aligner words with times, shot-boundary markers and beat or downbeat markers become text
  tokens inside the window they belong to (Molmo2-style). This gives the 36 recurrent layers direct access to the timing
  anchors that F4 resolves against. ABLATE density, e.g. words always and beats only for music assets.

### F9. Editing-specific benchmarks and their failure modes (eval suite) — ADOPT (details in §4.4)

All [P]:
- **Timeline-Bench** (2026-09-28): 56 real tasks; ~33 h of source footage (2.3–240 min); deliverables of 25–315 s; tests for
  delivery, content and brief compliance, plus a quality test calibrated on 2,582 blind judgments by 43 editors.
  - Best agent 26.8% (GPT-6 Astra in Codex with editorial guidance); average 14.0%.
  - Editors prefer the reference edit in 83.5% of judgments.
  - Computer-use (DaVinci Resolve) agent: 3.6%.
  - Source mix: EditStock (purchased), Cinestudy and agency-commissioned projects.
- **FrontierCutBench** (2026-12-17): 225 tasks in 9 categories (highlight extraction, interview fine cut, music-beat editing,
  multi-camera directing, long-form summarisation, restoration, matting, motion-graphics replication, doc-to-video);
  three determinacy tiers.
  - Top score 56.82/100.
  - Failure causes: signal or collateral defects in 75.8% of runs, temporal boundary errors in 65.4%, narrative omissions
    in 52.9%.
- **RoughCut-Bench** (2026-11-18): 101 visually driven cases (831 raw videos, 1,476 highlight annotations; highlight
  selection and ordering) and 84 speech-driven transcript cases (filler removal, deduplication, trimming).
- **ChatVE-Bench / VideoBanana** (2026-11-26): 144 multi-turn sessions of 5–8 turns with revise, undo and redo, each turn
  scored against the expected *state*. A checkpoint-tree agent lifts final-turn accuracy from 50.6 to 85.3. This matches
  M63's timeline/undo semantics, though the benchmark edits are generative.
- **StudioBench** (2026-11-21): 160 tasks, 33 atomic tools, no shell. Finding: "the missing quality loop of effective
  inspection, selection, and revision" is the bottleneck; extra tool calls alone do not raise quality.
- **CutCraft** (2026-09): an editing-technique vocabulary (J-cuts, L-cuts, transition timing, montage) with a rubric.
  Its target is generators, but the technique taxonomy and rubric transfer.

### F10. Data and licensing updates — ADOPT corrections

- **LAION-BVD** (HF `laion/BVD-URLs` card, updated 2026-11-07; paper arXiv 2608.24845) [P]: 1.3B URLs from CommonCrawl;
  80M downloaded videos totalling ~13.5M h; 55M captioned scene clips (BVD-V-55M). The CC-BY-4.0 tag covers the URL and
  crawl metadata. **The raw media and gated subsets are "available to academic and non-commercial researchers"** → AVOID for
  training. A secondary blog's claim of "80M videos under CC-BY-4.0" [S] is wrong about the media.
- **Pexels:** at-scale API collection "to train, fine-tune, evaluate, or otherwise develop ML/AI models or datasets" needs
  explicit permission [S]. **Pixabay:** its IP guide says content cannot be used to train ML models; its terms ban scraping
  [S]. Neither primary page was reachable from this session (host blocked) [U]. Treat both as "licence by agreement only".
- **Prelinger Archives open subset** on HF: 1,902 files, ~143 GB, PD/CC0/CC-BY/CC-BY-SA, non-commercial excluded [S].
  Small, but clean.
- **EditStock-style packages** (raw multi-take footage plus a reference edit, sold for editor training) are the closest
  match to M63's edit supervision. Timeline-Bench bought 11 of them [P]. Training rights would need a separate negotiation
  [U]. Add to the procurement list next to broker footage.
- Annotation pipelines worth copying [P]:
  - Keye-VL-2.0 "scene-wise dense captions" with start/end times, plus diverse temporal-grounding data;
  - TimeLens-100K re-annotation pipeline;
  - TimeLens2-93K multi-span consensus labelling;
  - OmniShotCut synthetic transitions with exact boundaries, which is what M63's synthetic-edit generator should emit as
    labels too.

### F11. Encoder freezing schedule (IMPROVEMENTS §5 said "not researched") — ADOPT as starting point, ABLATE lengths

**Evidence** [P]
- **Qwen3-Omni / 3.5-Omni / 3.8-Omni stage S1:** LLM frozen; adapters trained first, then encoders.
  Qwen3-Omni abandoned joint encoder+adapter training on a frozen LLM because "the encoder [may] compensate for the
  limitations of the frozen LLM, which can lead to degraded perception".
- **Nemotron 3 Nano Omni:**
  1. vision projector warm-up with everything else frozen (15.5B tokens);
  2. LLM and ViT unfrozen together;
  3. audio projector warm-up (encoder and LLM frozen);
  4. audio encoder unfrozen with the LLM frozen;
  5. joint training;
  6. **audio encoder and projector frozen during the 256K stage**.
- **LongCat:** ViT and projector trained jointly with the LLM through stage 2 at a near-constant learning rate, with vision
  loss weight 0.25.
- **MiniCPM-o 4.5:** froze the pretrained components while aligning Whisper features, then trained jointly.

**M63 (backbone from scratch, encoders pretrained)** [D]
- Stage A, first ~1–2% of positions: freeze the ViT and audio encoder and train only `vision_proj`, `audio_proj`,
  `resampler` and `temporal`. A random backbone would otherwise push noisy gradients into pretrained features.
- Then unfreeze at 0.1–0.2× backbone LR with layer-wise decay, optionally with the decaying feature-distillation loss (F6).
- Freeze the audio encoder in Stages C–D (Nemotron).
- New config keys: `multimodal.encoder_freeze_positions`, `multimodal.encoder_lr_mult`, `multimodal.encoder_distill_weight`.

### F12. Streaming video LLMs — DEFER (M63's recurrent layers already make streaming cheap)

[P] StreamingVLM (arXiv 2510.09608, 2025-10):
- keeps attention sinks plus a short vision window and a long text window, with SFT on short overlapping chunks;
- runs at 8 fps on one H100; Inf-Streams-Eval videos average >2 h;
- 66.18% win rate vs GPT-4o-mini; LongVideoBench +4.30.

Qwen3.8-Omni reports StreamingBench 80.8 and ProactiveVideoQA 61.5. These are built for live assistants. M63 edits uploaded
media; a live "watch the timeline playback" mode is the only use. Revisit only if the product adds live review.

---

## 2. Model survey (item 1): encoders, rates, timestamps, length limits, text regression

| Model (date; source) | Vision encoder (init) | Audio encoder (init, rate) | Video tokens | Timestamp method | Max video / context | Text or IF regression |
|---|---|---|---|---|---|---|
| **Qwen3-Omni-30B-A3B** (2025-09; 2509.17765) [P] | Qwen3-VL ViT, SigLIP2-So400m init, 540M | AuT from scratch, 20M h, **12.5 Hz**, 650M | dynamic fps; 2 frames per temporal patch | TM-RoPE, 80 ms per temporal ID; dropped Qwen2.5-Omni's fixed 2-s chunks | 40-min audio; 32K pretraining context | claims "no degradation" vs same-size Qwen |
| **Qwen3-VL-8B** (2025-10; HF config) [P] | 27 × 1152, p16, temporal patch 2, merge 2, **DeepStack [8, 16, 24]** | — | 128–768 tokens per 2-frame group (IMPROVEMENTS [GH]) | text timestamps (IMPROVEMENTS [GH]) | 256K | — |
| **Qwen3.5** (2026-02; HF card and config) [P] | same ViT shape, **DeepStack removed** | — | as Qwen3-VL | as Qwen3-VL | 262K native, 1M extensible | "cross-generational parity with Qwen3" (early fusion) |
| **Qwen3.5-Omni-Plus** (2026-04; 2604.15804) [P] | Qwen3.5 ViT, image and video trained | AuT from scratch, 40M h, **6.25 Hz** | 720p at 1 fps, dynamic fps | **text stamp per temporal patch** + random audio stamps + TM-RoPE (160 ms) | 400 s of 720p, 10 h audio, 256K | IFEval tie; **BFCL −2.8, AA-LCR −5.0, TAU2 −1.7** |
| **Qwen3.8-Omni-Flash** (2026-09; 2609.25611) [P] | from Qwen3.8-Next | AuT 6.25 Hz + Spatial-AuT (FOA) | dynamic fps | as Qwen3.5-Omni | 256K pretraining → 1M | parity (IFBench 81.5 vs 81.3) |
| **Ming-Flash-Omni** (2025-10; 2510.24821) [P] | Qwen2.5-VL ViT | Whisper | — | VideoRoPE | — | not reported; **per-modality routers** |
| **MiniCPM-o 4.5** (2026-04; 2604.27393) [P] | SigLIP 0.4B; 1024 → 64 tokens per 448 slice | Whisper-medium 50 Hz → **10 tokens/s** | resampler | millisecond timeline, explicit chunk boundaries | — | IFEval +1.7; **MMLU −4.7; Math500 −7.0** |
| **MiniCPM-V 4.5** (2025-09; 2509.18154) [P] | SigLIP + **3D resampler** | — | 6 s @ 2 fps → 128 tokens | — | — | — |
| **Nemotron 3 Nano Omni** (2026-04; 2604.24954) [P] | **C-RADIOv4-H**, dynamic resolution 1,024–13,312 patches, pixel shuffle 4× | **Parakeet-TDT-0.6B-v2**, ~12.5 Hz | **Conv3D T = 2 + EVS** | temporal-order interleave | audio >5 h in context; 256K | **AIME −7.0, LCB −5.1**; IFBench +2.7 |
| **LongCat-Flash-Omni** (2025-10; 2511.00279) [P] | **LongCat-ViT from scratch** (637M, p14, 2D-RoPE, 14.6B samples) | FSMN streaming, 80 ms, CTC | 2 fps default, ≥16 frames; Conv3D stride 2; interpolation cap | **"Second{i}" text per frame**; 1-s chunks while user speaks | 128K | claims "without degradation" |
| **Keye-VL-2.0-30B-A3B** (2026-06; 2606.10651) [P] | SigLIP-400M-384-14 native-resolution ViT (500B tokens of ViT pretraining) | — | frame-as-image; DSA for 256K | **natural-language timestamp per frame** | 256K | ~40% text-only SFT; MOPD (13 teachers) |
| **Kimi K2.5** (2026-02; 2602.02276) [P] | MoonViT-3D (SigLIP-SO-400M init), 4-frame volumes | — | 4× longer via temporal averaging | — | — | visual RL **improved** text (MMLU-Pro +1.7) |
| **Molmo2** (2026-01; 2601.10611) [P] | ViT, mid-layer features, 3×3 pooling per frame | — | 2 fps; 384 frames at inference | text timestamps; subtitles as timestamped text | 36,864-token long SFT | Tülu text SFT mixed in |
| InternVL3.5, Seed1.5-VL / Seed 2.0, Baichuan-Omni-1.5, Apple AFM | not verified this pass. TimeLens cites Seed1.5-VL as an interleaved-text-timestamp model [P via TimeLens]. Apple's 2025 report: ViTDet-L 300M on device, ViT-g 1B on server [S]; no video results found [S] | | | | | |

---

## 3. What this changes in IMPROVEMENTS.md

| IMPROVEMENTS item | New evidence | Update |
|---|---|---|
| §4 Stage A: "0.35T text-only warm-up, then 70/12/5/8/5" | Kimi K2.5: early, low-ratio media beats delayed injection at a fixed budget, including on text [P]. Tencent native from-scratch scaling: text unaffected when media is added on top of a fixed text budget [P] | **Contradicts.** Make early low-ratio media the default; the warm-up becomes a tournament arm |
| §1.6 "Every peer omni model started from a pretrained text model" | Qwen3.5 is early fusion with text parity [P]; LongCat started from text (16T) [P] | **Qualify.** True for omni, false for the newest VL; Qwen's own line has moved to native |
| §1.6 "IFEval −3.7 to −7.2 points" | 2026 omni models now hold IFEval (Qwen3.5-Omni tie, Nemotron +2.7, MiniCPM-o +1.7) but lose on **BFCL (−2.8), AA-LCR (−5), AIME (−7), LCB (−5.1), MMLU (−4.7)** [P] | **Update.** The parity gate must add multi-turn tool use and long-context reasoning, not only IFEval and BFCL |
| §4 "Timing contract: model gives ±160 ms" | Best open models are at roughly 1–2-s boundary error (mIoU ~0.55); 65.4% of agent runs hit boundary errors [P/D] | **Contradicts.** Use anchored references resolved by sidecars (F4) |
| §4 DeepStack "Ablate" | Qwen3.5 removed DeepStack [P] | **Downgrade to DEFER** |
| §4 "Audio 12.5 Hz train / 6.25 infer; Qwen 6.25 Hz saw ~40M h [S/GH]" | Verified: Qwen3-Omni 12.5 Hz / 20M h; Qwen3.5-Omni 6.25 Hz / 40M h [P] | **Verified [P]**; plan stands |
| §4 "Audio encoder init from Whisper — Ablate" | Qwen3-ASR's AuT encoder (Apache-2.0) is a near-exact shape match to M63's encoder [P]; Parakeet (CC-BY-4.0) used by Nemotron [P] | **Replace** the Whisper arm with AuT; keep Parakeet as second arm; drop Whisper (50 Hz, shape mismatch) |
| §4 "None of 7 open omni models trains its ViT from scratch" | LongCat-ViT trained from scratch (14.6B samples, with distillation) [P] | **Contradicts.** Gives the governance arm a precedent |
| §4 "Interleaved text timestamps; TimeLens [S]" | TimeLens ablation read [P]; Qwen3.5-Omni switched from absolute-time RoPE [P]; Keye, LongCat and Molmo2 all use text stamps [P] | **Verified and strengthened.** Tighten the format (F8) |
| §4 "2-second AV chunks" | Qwen3-Omni dropped fixed chunks for time-ID alignment [P]; MiniCPM-o: 1.0 s explicit best for duplex [P]; LongCat: 1 s for streaming input [P] | **Keep 2 s offline; add 1 s for live**; per-frame-group stamps |
| §4 "Richer training rates: video ~32 positions/s train, 8/s infer" | Peers at inference: MiniCPM-V 4.5 ~21 tokens/s, Qwen3.5-Omni ~450 tokens/s (720p, 1 fps), Nemotron ~275 tokens/frame [D] | **Keep, but add a zoom tool (F3).** 8/s alone will miss small text |
| §4 "Qwen3-Omni general stage ~2.5% each for video and AV [S]" | 0.05T + 0.05T of ~2.26T ≈ 2.2% each [P/D] | **Verified** |
| §5 "Encoder freezing schedule: Not researched" | Qwen S1 recipe; Nemotron's 7-stage schedule incl. audio frozen at 256K; LongCat joint [P] | **Filled** (F11) |
| DATASETS / §6 media procurement | LAION-BVD media non-commercial [P]; Pexels/Pixabay forbid ML training [S]; EditStock packages as a lead [P/U] | **Add** to the avoid / procure lists |
| §7 post-training (cross-track) | Multi-teacher on-policy distillation (Qwen3.5/3.8-Omni, Keye), text→audio self-distillation (Qwen3.5-Omni), zero-vision SFT + visual RL improving text (K2.5) [P] | **Add** as the omni-specific anti-regression bundle |

---

## 4. Concrete recommendations

### 4.1 `m63_omni/model/encoders.py`

| # | Change | Config keys | Rec. |
|---|---|---|---|
| E1 | PE-L/14 weight loader. Map PE's positional scheme on load: PE uses RoPE-style positions [U, check the PE repo] and M63 uses factorised learned 2-D positions. Either adopt 2D-RoPE (native resolution; LongCat, Keye and Qwen all use 2D-RoPE or interpolated positions [P]) or interpolate PE's absolute positions | `vision_init: pe_lang_l14`, `vision_pos: rope2d` | ADOPT |
| E2 | Conv3D tubelet patch embed for video (T = 2; images duplicated) | `temporal_patch_size: 2` | ADOPT (−47% tokens at ≤0.2 points [P]) |
| E3 | `TemporalAggregator` → window-level **3D resampler** (queries over all tubelets of a 2-s window, frame-causal across windows, time features kept) emitting `tokens_per_window` | `video_tokens_per_window: 16..64`, `video_tokenizer: per_frame\|window3d` | ABLATE (MiniCPM-V 4.5 6× temporal compression [P]) |
| E4 | Runtime EVS-style pruning after projection | `video_keep_ratio: 1.0` (try 0.5–0.7) | ABLATE (flat to q = 0.7 [P]) |
| E5 | AuT-init audio path: Conv2D 8× front-end, 24 layers, 12.5 Hz native; learned 2× pool for 6.25 Hz inference; keep CTC head and causal two-chunk mask | `audio_init: aut\|parakeet\|none`, `audio_layers: 24`, `audio_downsample: 8` | ABLATE as primary arm (replaces Whisper) |
| E6 | Freezing and distillation controls | `encoder_freeze_positions`, `encoder_lr_mult` (0.1–0.2), `encoder_distill_weight` (decaying) | ADOPT starting point, ABLATE lengths |
| E7 | 2-layer MLP projector instead of LN + Linear (all peers use an MLP projector [P]) | `projector: mlp2` | ABLATE (cheap) |
| E8 | DeepStack | — | DEFER |
| E9 | From-scratch ViT arm with decaying distillation from frozen PE-L | `vision_init: scratch_distill_pe` | ABLATE (governance arm) |

### 4.2 Interleave settings (`interleave.py`, `data/media.py`, `configs/recommended.yaml`)

- `timestamp_mode: text` (keep). New `timestamp_format: "{:.1f}s"`. New `timestamp_every: frame_group` (default) instead of
  per window. Audio-only parts get random-interval stamps every 10–30 s.
- `av_chunk_ms: 2000` offline (keep). Add `live_av_chunk_ms: 1000`.
- Keep explicit `<|av_chunk|>` boundaries.
- New `sidecar_text: [asr_words, shots, beats]`: aligner words with one-decimal times, `<|shot|>` markers with transition type,
  and `<|beat|>` / `<|downbeat|>` markers, placed in the window they belong to. Cost is about 2–3 tokens/s for speech-dense
  assets [D].
- Training rates: keep the multi-rate scheme (32/s train, 8/s infer). Add *zoom episodes*: 5–20% of video samples where a
  short span (10–30 s) is re-encoded at 2–4 fps and 64–256 tokens per frame after a low-rate global pass (F3).

### 4.3 Curriculum and post-training

- **Stage A:** `warmup_positions: 0`. Media ramps in from step 0 at a low ratio (≈10% image, ≈5% audio, 0% video at start),
  reaching the supply-capped mix by ~0.5T. Hold the text token budget fixed (media is additive). Arm: the current 0.35T
  text-only warm-up.
- **Stages B–C:** keep text ≥ ~45% (Qwen3.8 44% at parity; LongCat 50%) [P]. Freeze the audio encoder in C–D (Nemotron).
- **Grounding data:** scene-wise dense captions with start/end times (Keye); TimeLens-100K-style re-annotation of in-house
  data; synthetic edits that emit exact boundary labels (OmniShotCut-style) and anchor-typed references (F4).
- **Post-training anti-regression bundle:**
  1. specialist RL teachers (text-tool, grounding, audio, editing) → multi-teacher on-policy distillation;
  2. text→media self-distillation on paired prompts;
  3. zero-vision SFT for tool formats;
  4. joint RL by *ability*, not modality, with rewards for tIoU, temporal-Wasserstein, resolved-frame error, BFCL-style
     schema validity and Timeline-Bench-style delivery tests.

### 4.4 Video-editing eval suite (add as cohorts in `eval/harness.py` and gates in `eval/gates.py`)

| Cohort or benchmark | What it measures | Size | Licence / use | Gate idea |
|---|---|---|---|---|
| **Timeline-Bench** (2026-09) | end-to-end brief → final cut; delivery, content, brief and a calibrated craft test | 56 tasks, 33 h of source | tasks, verifier and per-run results released; EditStock material likely restricted → **internal eval only** [U] | resolution rate vs flagship cascade; per-skill breakdown |
| **FrontierCutBench** (2026-12) | 9 categories incl. highlight extraction, interview fine cut, music-beat editing, multi-cam; L1/L2/L3 tiers | 225 tasks | check licence [U] | L1 (deterministic) as a hard regression gate; L2/L3 tracked |
| **RoughCut-Bench** (2026-11) | highlight selection and ordering; filler, duplicate and low-value trimming from ASR | 101 + 84 cases | released code and prompts; licence [U] | cut-plan F1 vs annotations |
| **ChatVE-Bench** protocol (2026-11) | multi-turn revise, undo and redo, scored against expected session state | 144 sessions | re-implement the protocol on M63 timelines (OTIO) | state-checklist accuracy at the final turn; undo fidelity |
| **StudioBench** (2026-11) | tool orchestration over 33 tools; inspection, selection and revision | 160 tasks | code released [P] | quality vs tool-call count (penalise blind tool spam) |
| **CutCraft** taxonomy (2026-09) | J/L-cut, transition timing, montage | — | rubric reuse | technique-recognition QA on in-house edits |
| **TimeLens-Bench** (+ TimeLens2 multi-span) | temporal grounding on re-annotated Charades, ActivityNet and QVHighlights | 4,279 videos, 9,404 queries | source datasets non-commercial → internal eval only | mIoU, R1@0.7; never train on them |
| **VEU-Bench** (2025-04) | edit-element understanding QA (cut types, shot sizes, transitions) | 50K+ QA, 19 tasks (DATASETS [GH]) | [U] | accuracy per element |
| **Sidecar gates**: OmniShotCutBench, FA-Bench (2026-10), SpotSoundBench, PE-A-Frame localisation | shot-boundary F1; word-boundary error (ms); sound-event span IoU | — | mixed | sidecar must stay ≤1 frame median error on in-house clips |
| **In-house EditGround** (new) | for instruction-specified edit points: (a) anchor-type accuracy, (b) model raw error (s), (c) **post-snap error (frames), % within ±1 frame** | ≥1,000 points on licensed footage, split by source event | owned | release blocker: ≥95% within ±1 frame post-snap [D target] |
| **In-house B-roll selection** (new; no public benchmark found [U]) | pick B-roll for narration segments from a licensed stock pool | ≥300 segments | owned | editor pairwise preference + PE-AV retrieval recall |
| **Long-video budget test** | accuracy vs tokens: static ingest vs `media.inspect` agent on 1–2 h assets (LVOmniBench / LongVideoBench test) | — | academic eval | Pareto check; agentic mode must not use more tokens than static |
| **Parity gate** (existing `m63 parity`) | add TAU2-style multi-turn tool use and AA-LCR / LongBench v2 to IFEval + BFCL | — | — | non-inferiority as now; per-BFCL-category floor |

---

## 5. Open questions and what could not be verified

1. **Kimi K2.5's early-fusion ablation scale** (model size, tokens) is not stated in the text I read [U]. M63 should reproduce
   it at proxy scale before dropping the warm-up entirely.
2. **IronViT encoder comparison numbers** (OCR: PE-Core ≈ SigLIP2 ≈ C-RADIOv4 ≫ DINOv3) come only from a search snippet; the
   full text was not on the HF mirror [S].
3. **Pexels and Pixabay current terms:** primary pages were not reachable (hosts blocked in this session; they would need
   allow-listing). The claims are [S].
4. **AuT training-data provenance** (Qwen3-ASR / Qwen3-Omni): undisclosed, pseudo-labelled. Same governance class as PE's
   web crawl [U].
5. **C-RADIOv4 licence inheritance** from its DINOv3-7B and SAM3 teachers [U].
6. **PE positional scheme on load** (RoPE vs absolute) needs checking in `facebookresearch/perception_models` before writing
   the loader [U]. GitHub API access for third-party repos was refused in this session.
7. **DeepStack removal** in Qwen3.5 is visible in the config, but no ablation was published [U].
8. **Timeline-Bench and FrontierCutBench licences** for commercial internal evaluation [U].
9. **No public B-roll-selection benchmark** was found [U].
10. The **text-share → parity** relationship (F2) is cross-model and confounded by post-training [D].
11. **Qwen3.8-Omni's gains from agentic zoom** come with no latency or cost numbers; the paper says it "does not establish a
    corresponding reduction in end-to-end latency or monetary cost" [P].
12. **Not covered in depth this pass:** InternVL3.5 (ViCO), Seed1.5-VL / Seed 2.0, Baichuan-Omni-1.5, Apple AFM 3, and
    Dispider / VideoLLM-online (streaming).

---

## 6. Sources (all accessed 2026-12-25)

Primary (read):
- Qwen3.5-Omni Technical Report — arXiv 2604.15804 (2026-04-20) — https://arxiv.org/abs/2604.15804 (via `hf://papers/2604.15804/paper.md`)
- Qwen3.8-Omni: Towards Native Omni-Modal Agents — arXiv 2609.25611 (2026-09-22) — https://arxiv.org/abs/2609.25611
- Qwen3-Omni Technical Report — arXiv 2509.17765 (2025-09-23) — https://arxiv.org/abs/2509.17765
- Qwen3.5-9B-Base model card and config (Feb 2026) — https://huggingface.co/Qwen/Qwen3.5-9B-Base
- Qwen3-VL-8B-Instruct config (2025) — https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct
- Qwen3-ASR Technical Report (incl. Qwen3-ForcedAligner) — arXiv 2601.21337 (2026-01-30) — https://arxiv.org/abs/2601.21337
- Qwen3-ASR-1.7B config and card (Apache-2.0) — https://huggingface.co/Qwen/Qwen3-ASR-1.7B ; Qwen3-ForcedAligner-0.6B card — https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B
- Nemotron 3 Nano Omni — arXiv 2604.24954 (2026-04-27) — https://arxiv.org/abs/2604.24954
- C-RADIOv4-H model card (2026-01-27) — https://huggingface.co/nvidia/C-RADIOv4-H ; C-RADIOv4 tech report arXiv 2601.17237
- Parakeet-TDT-0.6B-v2 model card (CC-BY-4.0) — https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2
- MiniCPM-o 4.5 — arXiv 2604.27393 (2026-04-30) — https://arxiv.org/abs/2604.27393
- MiniCPM-V 4.5 — arXiv 2509.18154 (2025-09-16) — https://arxiv.org/abs/2509.18154
- LongCat-Flash-Omni Technical Report — arXiv 2511.00279 (2025-10-31) — https://arxiv.org/abs/2511.00279
- Kwai Keye-VL-2.0 Technical Report — arXiv 2606.10651 (2026-06-09) — https://arxiv.org/abs/2606.10651
- Kimi K2.5: Visual Agentic Intelligence — arXiv 2602.02276 (2026-02-02) — https://arxiv.org/abs/2602.02276
- Molmo2 — arXiv 2601.10611 (2026-01-15) — https://arxiv.org/abs/2601.10611
- Ming-Flash-Omni — arXiv 2510.24821 (2025-10-28, v2 2025-11-26) — https://arxiv.org/abs/2510.24821
- Scaling Native Multimodal Pre-Training From Scratch — arXiv 2607.22043 (2026-07-24) — https://arxiv.org/abs/2607.22043
- TimeLens — arXiv 2512.14698 (2025-12-16) — https://arxiv.org/abs/2512.14698
- TimeLens2 — arXiv 2607.17423 (2026-07-19) — https://arxiv.org/abs/2607.17423
- STORM (Token-Efficient Long Video Understanding) — arXiv 2503.04130 (2025-03-06) — abstract only — https://arxiv.org/abs/2503.04130
- StreamingVLM — arXiv 2510.09608 (2025-10-10) — abstract — https://arxiv.org/abs/2510.09608
- PE-AV ("Pushing the Frontier of Audiovisual Perception…") — arXiv 2512.19687 (2025-12-22) — https://arxiv.org/abs/2512.19687
- PE-AV / PE-A-Frame / PE-Lang model cards (Apache-2.0) — https://huggingface.co/facebook/pe-av-large , https://huggingface.co/facebook/pe-a-frame-large , https://huggingface.co/facebook/PE-Lang-L14-448-Tiling
- DINOv3 card (dinov3-license) — https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m ; SigLIP 2 card (Apache-2.0) — https://huggingface.co/google/siglip2-so400m-patch16-naflex ; Web-SSL card (CC-BY-NC-4.0) — https://huggingface.co/facebook/webssl-dino1b-full2b-224 ; AIMv2 card (apple-amlr) — https://huggingface.co/apple/aimv2-large-patch14-native
- Timeline-Bench — arXiv 2609.35143 (2026-09-28) — https://arxiv.org/abs/2609.35143
- FrontierCutBench — arXiv 2612.29424 (2026-12-17) — https://arxiv.org/abs/2612.29424
- RoughCut-Bench — arXiv 2611.24098 (2026-11-18), abstract — https://arxiv.org/abs/2611.24098
- VideoBanana / ChatVE-Bench — arXiv 2611.35928 (2026-11-26) — https://arxiv.org/abs/2611.35928
- StudioBench — arXiv 2611.28902 (2026-11-21) — https://arxiv.org/abs/2611.28902
- CutCraft — arXiv 2609.08275 (2026-09-08) — https://arxiv.org/abs/2609.08275
- OmniShotCut — arXiv 2604.24762 (2026-04-27) — https://arxiv.org/abs/2604.24762
- LAION-BVD URL dataset card (updated 2026-11-07) — https://huggingface.co/datasets/laion/BVD-URLs ; paper arXiv 2608.24845
- Beat This! LICENSE (MIT) — https://raw.githubusercontent.com/CPJKU/beat_this/main/LICENSE ; TransNetV2 LICENSE (MIT) — https://raw.githubusercontent.com/soCzech/TransNetV2/master/LICENSE

Secondary or search-only [S]:
- Video token compression comparisons (ONCE 2608.01271; LLMC+ 2508.09981; 2603.21957; Re2Re 2612.03818; KiToke 2604.03414) — search summaries
- IronViT encoder comparison — arXiv 2609.29252 (2026-09-24) — abstract only on mirror; numbers from snippet
- Pexels help-centre and terms pages; Pixabay terms and IP guide — search snippets (hosts blocked)
- LAION-BVD secondary blog (aiweekly.co) — contradicted by the primary card
- Prelinger open subset (HF `davanstrien/prelinger-archives-open`) — snippet
- Apple Intelligence Foundation Language Models 2025 (arXiv 2507.13575) and Apple ML research pages — snippet
- Ming-flash-omni 2.0 release (2026-02-11), MIT weights — Baidu Baike and Artifacts Hub snippets
