# Track G: looped depth, test-time memory, speculative decoding, serving and quantization for M63-Omni

Research date: 2026-12-25. Baseline: `docs/IMPROVEMENTS.md` (snapshot 2026-11-01), `configs/full.yaml`,
`configs/recommended.yaml`, `configs/serving.yaml`, `m63_omni/config.py` (`LoopConfig`, `MTPConfig`,
`MemoryConfig`), `m63_omni/runtime/{session,capacity,speculative,prefix_cache}.py`.

How this was done: about 30 web searches, then primary sources. I read papers through the Hugging Face
paper mirror, model cards on the Hub, and **the current docs and source of vLLM (main @ `0aa7fa1`,
committed 2026-12-25) and SGLang (main, committed 2026-12-24)**, taken as sparse shallow clones.

Tags: **[P]** I read it in the primary source. **[S]** search snippet or secondary source only.
**[U]** unverified or conflicting. **[D]** my own arithmetic from M63 config values. Every paper result is
reported by its authors unless the text says otherwise. None of the looped-model results below has an
independent replication at scale.

M63 numbers used throughout [D]. With KDA at 16 heads × 128 × 128, the 36 recurrent layers hold 9.44 M
state elements per session: **36 MiB in FP32, 18 MiB in BF16**. With `kv_heads: 4` on the 12 gated-GQA
layers, KV is **12 KiB per token in FP8**, or 1.5 GiB at 128K. Each routed SwiGLU expert has
3 × 4096 × 1536 = 18.9 M parameters, so the top-2 routed share of the ~5.0 B active parameters is
about 1.8 B.

---

## 1. Top findings, ranked by expected impact on M63

### G1. The serving engines now cover most of M63's hybrid path. The serving plan should be rewritten around what exists, and the real gaps are narrower than IMPROVEMENTS.md says. Impact ★★★

What vLLM main documents today, all **[P]** from the docs in the repo (2026-12-25):

- **Hybrid KV manager.** It supports "full attention + X", where X is sliding-window, local or Mamba-type.
  KDA, GDN, Mamba2 and linear attention are all `MambaSpec` layers. The recurrent state is cached at block
  boundaries. There is a hard limit: it "doesn't support models without full attention layers, and models
  with more than 2 types of attention" (`docs/design/hybrid_kv_cache_manager.md`).
- **Prefix caching for hybrids.**
  - `--prefix-match-unit 64` with `--enable-mamba-shared-prefix-checkpoint` keeps a checkpoint at the point
    where two requests' shared prefix ends.
  - Superseded-state deprioritization keeps the t-1 state "as a one-turn rollback fallback (such as tool
    retries)" and moves states two or more turns old to a low-priority eviction tier
    (`docs/features/automatic_prefix_caching.md`).
- **ReplaySSM for Gated DeltaNet hybrids** (Qwen3.5, Qwen4Exp).
  - It works with prefix caching and with speculative decoding of up to 7 draft tokens.
  - It is 1.1–1.3× faster at 64–512 concurrent requests, and **3–7% slower with a single request**.
  - It adds 16–19% to each request's state.
  - KDA is not listed (same doc).
- **8-bit recurrent state** exists only for Mamba2, through FlashInfer ReplaySSM. There is no 8-bit state
  for GDN or KDA (same doc).
- **P/D disaggregation for hybrids.**
  - NIXL and Mooncake transfer the recurrent state and verify it per request.
  - GDN, Mamba2, linear attention and short-conv layers can use different TP sizes on the prefill and decode
    sides.
  - `mamba_checkpoint_backoff` stops the prefill worker at the last checkpoint, so the decode worker holds a
    reusable state for the next turn (`docs/features/disagg_prefill.md`, `nixl_connector_compatibility.md`,
    `mooncake_connector_usage.md`).
  - A prefill-only instance can run **MTP on a hybrid** with `"prefill_skip_draft_verification": true`
    (`docs/features/speculative_decoding/README.md`).
- **KV offloading and KV events for recurrent groups.**
  - The offloading connectors announce recurrent-state checkpoints as `kv_cache_spec_kind: mamba`.
  - "A hybrid prefix is reusable only up to a boundary where every group has a residency"
    (`docs/features/kv_offloading_usage.md`).
- **KDA + MTP models are supported** through `KimiLinearForCausalLM` and Kimi-K3 with `KimiK3MTP`
  (`vllm/models/kimi_k3/__init__.py`). This supports the KDA choice: an engine path for KDA + MTP exists.

What SGLang main documents today, **[P]** (2026-12-24):

- Separate state and KV pools for "Mamba / GDN / KDA" models, split by `--mamba-full-memory-ratio`.
- **A running request holds 5 state slots** with the default `extra_buffer` strategy, plus speculative
  draft states.
- Idle sessions need "about two checkpoints per session" (`hybrid_model_memory.mdx`).
- Checkpoint level 2 is the default. It keeps branch points, the prompt state and the state at request
  finish. On a Qwen3.8-27B multi-turn trace it held the same continuation hit rate (0.993) as level 3 with
  half the host write bytes (33.4 vs 66.7 GB) (`hybrid_cache_checkpoints.mdx`).
- **The default KDA and GDN state dtype is float32.** FlashInfer linear-attention decode on SM100 needs a
  BF16 state (`attention_backend.mdx`).

Gaps that block or complicate serving M63:

1. **No engine runs M63 as designed.** The custom pieces need a model port: KDA + gated-GQA with sigmoid
   output gate and partial RoPE, 64-expert top-2 MoE with shared expert, the MTP module, the encoders, and
   the action envelope. The Kimi-Linear and Qwen3.5 modules can be reused. This is a port, not new kernels.
   [P for the existing modules; D for the effort]
2. **Looped depth has no engine support in main.**
   - vLLM main has no SenseNova-Loop model; it lives in vLLM PR #64832 and SGLang PR #47281, which the
     model card points to (model card, 2026-10-30 [P]).
   - vLLM *removed* Ouro: `OuroForCausalLM` was last supported in 0.26.0 (`registry.py`
     `_PREVIOUSLY_SUPPORTED_MODELS` [P]).
   - Ouro's adaptive exit "is not supported" in vLLM (Ouro model card [P]).
   - One looped model is supported in main: IQuest LoopCoder [P].
3. **Neural memory has no engine support** (unchanged).
4. **ReplaySSM is documented only for GDN and Mamba2 in vLLM.** An NVIDIA write-up says it runs in
   Kimi-K3 [S], so KDA support is likely but unconfirmed in the docs [U].
5. **The two-attention-type limit.** If the MSA/DSA block-sparse ablation in IMPROVEMENTS.md adds sparse
   or sliding-window attention to some global layers, M63 would have three attention types: KDA, full and
   sparse. vLLM's hybrid KV manager does not support that today. [P doc; D implication]
6. **Dynamic speculation by batch size is off for MoE + DP > 1** in vLLM: "ranks can pick different K
   values, causing DP collective divergence and deadlocks" (`dynamic_speculative_decoding.md` [P]). This
   is harmless for M63's plan of independent TP1 replicas, but it rules out DP-attention/EP layouts if K
   must vary.
7. **KV-aware routers.** Dynamo's router scored hybrid workers by attention blocks only. PRs to forward
   recurrent-state events landed or are in flight (Dynamo PR #16876, issue #12169, SGLang PR #51647) [S].
   I found nothing on llm-d [U].

**Recommendation: ADOPT.** Rewrite §8 of IMPROVEMENTS.md:

- (a) vLLM is the primary engine, using the Kimi-Linear/K3 path, prefix caching with
  `--prefix-match-unit 64`, shared-prefix checkpoints, and superseded-state eviction. SGLang is second,
  with checkpoint level 2 and `extra_buffer`.
- (b) Drop "hybrid + MTP + P/D is not validated". It is documented now. Keep "defer P/D until ≥4 replicas"
  on cost grounds only.
- (c) Size the state pool from engine rules, not from one state per session. See G2 for the numbers.
- (d) Before the block-sparse ablation is allowed to win, require it to stay within two attention types,
  or budget engine work.

### G2. Recurrent-state precision affects output *length*, not just accuracy. Store KDA state in FP32 (or FP16 with stochastic rounding) and add a verbosity gate. Impact ★★★, risk if ignored: high

- **Nemotron 3 Super** (NVIDIA, Apr 2026, author-reported [P]), Table 9:
  - Casting the Mamba SSM cache from FP32 to FP16 left LiveCodeBench accuracy flat: 72.91 → 73.24.
  - But it raised completion tokens by **+36.95%** with BF16 weights, and by **+40.27%** with W8A8.
  - FP16 with stochastic rounding (Philox 5) brought the change back to −1.7% / +1.8%.
  - The released FP8 and NVFP4 checkpoints keep the SSM cache in FP16 with this fix.
- **ReplaySSM** (Princeton/NVIDIA, 2026-10-12 [P]): quantizing the state "feeds rounding error into
  subsequent recurrent updates". Keeping a separate high-precision checkpoint "reduce[s] output KL
  divergence and downstream accuracy losses compared with a shared low-precision checkpoint."
- **STEPQuant** (2026-09-30 [P]), on Kimi-Linear-48B-A3B (KDA) and Qwen3.8-27B:
  - Uniform state quantization "drops sharply at 4 and 6 bits… a clear gap remains even at 8 bits".
  - Their non-uniform 6-bit scheme matches FP32 and cuts total serving memory by up to 68.7%.
  - In official SGLang deployment, Qwen's FP32 state pool exceeds the BF16 weights at 70 concurrent
    requests.

What this costs M63 [D]:

| Item | Size |
|---|---|
| FP32 KDA state per session | 36 MiB |
| 128K-token FP8 KV per session | 1.5 GiB (FP32 state is 2.3% of it) |
| SGLang running request (5 slots) | 180 MiB, 12% of the 128K KV |
| Two idle checkpoints | 72 MiB |

For M63's long sessions, FP32 state is cheap. For many short requests, the state pool limits concurrency
first, and STEPQuant-style compression would pay off.

BF16 has only 8 mantissa bits, against 11 for FP16. A BF16 state cache is very likely *worse* than the FP16
case that caused +37% verbosity [D, inference].

**Recommendation: ADOPT.**

- `configs/serving.yaml`: set `memory.state_dtype` (and the KDA state dtype) to `float32`.
  `capacity.session_footprint` already rejects FP8 state; make FP32 the default for KDA state.
- Add a **verbosity and output-length regression gate**, alongside the accuracy gate, for any state or
  weight quantization: median completion tokens on the action/JSON suite and on a long-generation suite,
  within ±5% of FP32.
- Allow BF16 state (for the FlashInfer SM100 fast path) only after that gate passes.
- DEFER STEPQuant-style 6-bit state until concurrency of short requests is the binding constraint.

### G3. The looped "think harder" second pass: drop it as a product feature. One redesigned, compute-matched, always-on loop is worth a proxy ablation. Impact ★★ (cost avoided), plus a possible ★★ training-efficiency gain

New evidence since 2026-11-01. All are author-reported **[P]** unless tagged.

- **SMELT** (ByteDance Seed + Tsinghua, arXiv 2609.01343, v3 2026-09-14). This is the first multi-scale
  study that matches **per-token FLOPs, total non-embedding parameters and KV cache** together.
  - The recipe: loop the **middle 50% of layers twice, always on**. Narrow the hidden size and raise the
    expert count to recover total parameters. Scale looped residuals by 1/r. Use a smaller head size at a
    higher GQA ratio to hold KV.
  - Example at 200 M active: H 1280 → 1056, experts 192 → 288. FLOPs +2.9%, parameters +0.4%, KV within 4%.
  - Scale: up to 1.6 B active / **54 B total**, about 215 B tokens, 4K context.
  - Result: saves **6.8–10.0%** of training compute at 1e20 FLOPs and **14.7–18.0%** at 1e21.
  - It wins DCLM-Completion in 96/96 matched pairs, DCLM-Core in 83/96, and MMLU in 29/30 pairs.
  - Two passes beat three or four. 50% span beats full looping.
  - Caveat: the fit covers 1.3e19–2.2e21 FLOPs. M63's ~1.4e23 FLOPs (6 × 5 B × 4.75 T [D]) is 60× beyond
    it, and the authors warn against extrapolating.
- **Scaling Laws for Looped MoE** (Meta, arXiv 2609.40316, 2026-09-30).
  - The capacity gain from recurrence is bounded and saturates. Sparsity raises and sustains it.
  - "At matched training compute, a looped MoE (0.3B active/1.3B total) … matches … a larger non-looped
    MoE (0.6B active/2.9B total)" at trillion-token scale, "trading additional inference compute for ~2×
    parameter efficiency".
- **Towards Looped Models Done Right, Part I** (IFM/CMU/USC, arXiv 2610.23036, Oct 2026).
  - Huginn-style prelude/loop/coda beats Ouro-style full-stack looping, including in MoE at 8B-A0.8B on
    500 B tokens.
  - **Under matched training *and* inference FLOPs**, the looped MoE only "outperforms … on DROP and GSM8K,
    matches it on MATH500, and remains competitive on the other benchmarks". It does this with 75% fewer
    resident parameters.
  - So at matched FLOPs the main win is memory, not quality.
- **Sparse layers are critical** (USC, arXiv 2605.09165).
  - Looped *dense* models do not scale better than the baseline. Looped *MoE* models do, because routing
    differs between passes.
  - Loop boundaries are better early-exit points.
  - SMELT finds that expert choices overlap substantially across the two passes, while the residual updates
    grow. MoE and looping are complementary, not in conflict. There is no evidence that looping breaks MoE
    routing.
- **SenseNova-Loop-9B-Preview** (model card [P], 2026-10-30): the model M63's loop copies.
  - It is **dense** (FFN 12288), not MoE.
  - It runs layers [4, 28) twice, **always**, with 2-stream mHC. That is 56 layer executions from
    32 stored layers.
  - It uses a 3:1 linear/full hybrid, with loop boundaries "aligned with complete four-layer groups".
  - Technical report: "TBD". Serving: unmerged PRs, or LightLLM.
  - It shows that looping works with a 3:1 linear-attention hybrid. It is not evidence for an *optional*
    second pass.
- **LoopKV** (Harvard/UCSD/UChicago, arXiv 2611.04137, 2026-11-04), measured on Ouro-1.4B:
  - Per-loop KV makes Ouro-1.4B store **768 KiB per token in BF16, 4× a same-layer dense model**.
  - KV accounts for 84% of the bytes read per decode step at peak batch.
  - **Errors compound across loops.** Page skipping in all loops costs 1.8× the sum of its one-loop damage,
    against ≤1.17× in plain models.
  - Loop-1 layers cannot share KV; later loops can.
  - Implication: FP8 KV must be re-gated on any looped model.
- **Variable pass counts.** Parcae samples depth from a Poisson distribution per micro-batch.
  Fully-Looped Transformer checkpoints "degrade or stay below matched-depth results when run deeper" [S].
  Retrofitted recurrence, with a curriculum of increasing recurrences on a pretrained model, gives better
  math per compute than plain post-training (arXiv 2511.07384 [P], small scale).

Why the current M63 loop design (`LoopConfig`: layers 13–36, `max_passes: 2`, train P = (0.5, 0.5),
`default_passes: 1`, `Session.think_harder()`) is the wrong shape:

- **Compute and memory are not matched.** If the loop is enabled during pretraining, it costs about **+25%**
  backbone training FLOPs in expectation: 50% of steps run 24 extra layers out of 48 [D]. And it buys a mode
  that is off by default.
- When on, it costs +50% active compute, +50% KV (18 KiB/token FP8) and +50% state (54 MiB FP32) [D]. None
  of the matched studies tested this configuration.
- **Switching mid-session forces a full re-prefill.** `Session._rebuild` replays the whole lineage at the
  new pass count and skips checkpoints taken at another count. At 120K positions that is seconds of GPU
  time per switch [D].
- **The prefix cache splits by pass count.** `prefix_cache.py` notes that "a 1-pass prefix state cannot
  serve a 2-pass request".
- **No engine supports it.** See G1, gap 2.
- **Untested evidence base.** The studies test always-on loops. None shows that a model trained at
  P(1) = P(2) = 0.5 matches a never-looped baseline at 1 pass.

**Recommendations:**

- **REJECT** the optional "think harder" loop for v1. Keep `loop.enabled: false`. Remove
  `PlannerConfig.think_harder_on_repair` from v1 planning. The product already has cheaper ways to spend
  more compute on hard cases: verifier-gated escalation to the flagship, and validator-checked resampling.
- **ABLATE** one SMELT-style variant (call it `loop_smelt`) in the 1.3 B proxy tournament. It must be
  *always on* and matched on FLOPs, total parameters and KV:
  - Loop layers 13–36 twice (whole 4-layer hybrid groups, as SenseNova does).
  - Hidden 4096 → about 3600 [D estimate], with experts raised to restore ~62.5 B total.
  - Fewer or smaller KV heads to hold 12 KiB per token.
  - Residual scale 1/2.
  - Score multi-hop, ICL and structured-output metrics as well as loss. SMELT's gain is largest on code,
    ICL and long samples.
  - **Adopt only if** the compute saving is ≥5% at the proxy scale **and** a vLLM or SGLang port is funded.
    The loop would be architecture-wide, not a runtime toggle.
- Also report SMELT's caveats: pure-attention MoE, 4K context, top-8 routing, no linear-attention layers.
  M63 is a 3:1 KDA hybrid with top-2 routing at 128K, so transfer is uncertain [U].

### G4. MTP: keep one module, but train it as a shared-weight multi-depth drafter. Make k load-adaptive (1–3). Add schema-forced tokens and suffix drafting for the action envelope. Impact ★★

- **Shared-weight MTP.**
  - Nemotron 3 Super trains **2 shared-weight MTP layers**. The shared head is "applied recursively at
    inference" with "substantially milder" acceptance decay. Its mean acceptance length is **3.45** at draft
    length 7 on SPEED-Bench, against 3.33 for Qwen3-Next and 2.70 for DeepSeek-R1 (Table 2 [P]).
  - Its post-training ends with an **"MTP healing" phase** after RL [P].
  - FastMTP reports first-token acceptance rising from 70% to 81%, later tokens from 11% to 56%, and a
    2.03× speedup with a shared-weight head [S].
- **Verification cost on a GDN-MoE hybrid** (HybridSpec, Meta/NYU, arXiv 2611.04055, 2026-11-04 [P]).
  - On Qwen3.6-35B-A3B at batch 1, verification time grows **+71% from 4 to 16 verified tokens**. Almost all
    of it is in the GDN and MoE layers. A dense Qwen3-4B grows only 4–6%.
  - The default SGLang verifier "stores a full [state] copy after each update".
  - Block-parallel GDN verification with one-launch state reconstruction is 1.54–4.04× faster.
  - End to end: 1.75–1.88× over autoregressive decoding.
  - ReplaySSM makes rollback "a buffer-pointer operation" and gives about 1.8× vLLM's speculative throughput
    on two 120B-class hybrids at batch 256 [P].
- **Expert-byte cost for M63's coarse top-2-of-64 MoE at batch 1** [D]. The expected number of distinct
  experts that n tokens touch under uniform routing is N(1 − (1 − k/N)^n), the MoESD formula as cited in
  arXiv 2610.34440 [P].
  - k = 1 drafts 2 tokens, touching 3.94 experts per layer instead of 2. That is **+35%** weight bytes per
    step. At ~80% first-draft acceptance, the net gain is about 1.33×.
  - k = 3 drafts 4 tokens, touching 7.63 experts, about **2.0×** bytes. With acceptances of 0.8/0.7/0.6,
    the net is about 1.34×.
  - Deeper drafts therefore buy little at low batch for coarse MoE. This ignores expert reuse between
    consecutive tokens, which makes the real numbers better.
  - Fine-grained MoEs reportedly gain *more* at low batch, through routing overlap (arXiv 2610.38981 [S]).
- **Engine support.**
  - vLLM supports MTP on hybrids, adaptive verification (per-slot survival scoring with an online
    acceptance estimator), `draft_early_exit`, and a quantized drafter LM head
    (`--quantization-config.draft_lm_head fp8_per_channel`, "without changing outputs"; useful with a 131K
    vocabulary) [P].
  - Pitfall: when a GPTQ target was paired with a BF16 MTP head, a community model card reported **0%
    acceptance**, because the draft weights were silently skipped [S].
- **Structured outputs.**
  - Tool-call traces are schema-constrained and repetitive. ToolSpec fills deterministic schema tokens with
    an FSM and drafts only the variable fields, reaching up to 4.2× speedup (arXiv 2604.13519 [P]).
  - vLLM suffix decoding matches against the request's own output and against a 1 M-token corpus of earlier
    responses, aimed at "agentic loops" [P].
  - Grammar masks should also apply to drafts, with grammar-state rollback (TensorRT-LLM/XGrammar blog [S];
    the 2.33 → 2.55 acceptance gain is already cited in IMPROVEMENTS.md).

**Recommendations:**

- **ADOPT:** `mtp.layers: 2, mtp.share_weights: true`. Train with loss over both depths. This is already
  implemented in `MTPConfig`.
- Serve with **k = 1 by default and k = 2–3 at low load** through vLLM adaptive verification. Do not
  hand-tune a static K. Cap k at 3, per HybridSpec and the expert-byte arithmetic.
- Add an **MTP-healing step after RL**: re-train the MTP head on the final policy's outputs.
- Add a **post-quantization acceptance gate**: mean acceptance length within 5% of BF16, and non-zero.
- **ABLATE** schema-forced filling of the `m63.actions/v1` envelope: keys, enum tool names and punctuation
  inserted without drafting. Also ablate suffix decoding for repeated timeline JSON. Measure the gain on
  the action suite. These are cheap and orthogonal to MTP.
- **DEFER** EAGLE-3, DFlash and DSpark drafters. MTP is native, and parallel drafters shift cost into
  verification, which HybridSpec shows is the expensive part on GDN-MoE.

### G5. Quantization: NVFP4 experts by PTQ plus mixed-precision search are near-lossless on a hybrid MoE. QAT is a fallback, not a prerequisite. FP8 KV held up to 1M on a hybrid with few attention layers. Impact ★★

- **Nemotron 3 Super** (Apr 2026, author-reported [P]), §4 and Tables 6–8:
  - FP8 W8A8: MoE GEMMs (routed and shared) and Mamba linears in FP8, **FP8 KV cache**, FP16 SSM cache.
    Attention QKV/output, router (FP32), embeddings and output layers stay in higher precision.
  - NVFP4 by **PTQ only**, with three parts:
    - per-block weight scales chosen to minimize MSE;
    - max-based activation scales;
    - Model-Optimizer **AutoQuantize** with a 4.75-bit budget, which kept routed experts NVFP4 and put
      attention and Mamba projections in FP8 or BF16.
  - This reached **99.8% median accuracy** relative to BF16. Calibration used 512 samples and took under
    2 h on one 8×B200 node.
  - RULER-128K: BF16 97.04, FP8 97.17, NVFP4 96.89. RULER-1M: 91.64 / 91.43 / 91.60.
  - TauBench average: 61.15 / 61.07 / 60.46.
  - The report says NVFP4 "delivers better accuracy than … MXFP4".
- **QAT precedents.**
  - Kimi K2 Thinking applied INT4 weight-only QAT to MoE components in post-training. Its stated reason:
    "thinking models use excessive decoding lengths, and thus quantization often results in substantial
    performance drops". It reports "lossless 2x speed-up" (model card [P]).
  - gpt-oss was "post-trained with MXFP4 quantization of the MoE weights", and every eval used MXFP4
    (model card [P]).
- **MoE PTQ calibration.** Rare experts get too little calibration data. Expert-balanced self-sampling
  (MoEQuant) reports more than 10 HumanEval points recovered at 4 bits on DeepSeekMoE-16B [S].

**Recommendations:**

- **UPDATE** IMPROVEMENTS.md §8 phase 2 to "NVFP4 routed experts by **PTQ** (MSE weight scales +
  AutoQuantize mixed precision + expert-balanced calibration), with QAT only if the release gate fails".
  M63's outputs are short JSON and text. The case Kimi K2 used QAT for, very long generations, matters
  less here [D, inference].
- Keep attention projections, router (FP32), MTP and LM head out of FP4.
- **KEEP** FP8 KV with the per-engine 128K gate.
- Add **NIAH and RULER at 128K and 256K, plus the action suite**, to the quantization release gate. Add the
  verbosity gate from G2.

### G6. Neural (test-time) memory: keep it off. Nothing since November justifies turning it on. If the research track continues, swap the Titans anchors for an In-Place-TTT retrofit and gate it on a memory benchmark plus a poisoning suite. Impact ★ (avoids cost and risk)

- **TTT with KV binding is linear attention** (arXiv 2602.21204, Feb 2026 [P]).
  - "A broad class of TTT architectures can be expressed as a form of learned linear attention operator."
  - Replacing inner-loop gradient descent with gradient *ascent* "always preserves, and in some cases even
    improves, task performance."
  - The paper names Titans among the KV-binding designs it covers.
  - M63 already has 36 KDA layers, which are gated delta-rule linear attention. Titans-style anchors at
    layers 16/32/48 are therefore largely redundant with what the backbone already does [D, inference].
- **TTT-E2E** (Stanford/NVIDIA/Astera, Dec 2025 [P]).
  - At 3 B parameters and 164 B tokens it scales with context like full attention, and is 2.7× faster at 128K.
  - But on RULER NIAH, "Transformer with full attention dramatically outperforms the other methods,
    including ours, especially in long context".
  - M63 needs exact recall of timeline IDs and tool results. That is the failure mode.
- **In-Place TTT** (ByteDance Seed, ICLR 2026, arXiv 2604.06169 [P]).
  - It treats "the final projection matrix of the ubiquitous MLP blocks as its adaptable fast weights",
    as a **drop-in** enhancement that avoids retraining from scratch.
  - It improves a 4 B model on tasks up to 128K.
  - This is the only 2026 design that can be added *after* pretraining, so the base model carries no risk.
- **E2-TTT** (Aug 2026, ≤1.3 B [P]): it matches TTT and hybrid baselines on language modeling and keeps
  over 90% on passkey NIAH at 8× the training length. Small scale.
- **Titans Revisited** found no consistent gain, attributed to chunking [S].
- **ATLAS** (ICML 2026) reports more than 80% on BABILong at 10M tokens [S].
- **Nested Learning / HOPE** has had no 2026 follow-up or release that I could find [S].
- **No production model ships test-time memory** as of December 2026. I found no deployment, and the
  serving engines have no support [S/U].

**Recommendations:**

- **KEEP** `memory.enabled: false`. Treat "functional memory-off path" as the product, not the fallback.
- **REDESIGN** the research track:
  - Replace the Titans anchors with In-Place-TTT fast weights on the **shared-expert down-projection** of
    a few late blocks. Train as a post-pretraining retrofit on a frozen M63 checkpoint, with the
    next-token-aligned objective.
  - Eval gate for turning it on:
    1. MemoryAgentBench (ICLR 2026): accurate retrieval, test-time learning, long-range understanding,
       selective forgetting [S].
    2. An in-house multi-session timeline-edit suite against the event-log + compaction baseline at equal
       latency.
    3. A memory-poisoning red-team, since fast weights are a persistent write channel.
    4. The blueprint's existing thresholds: +3 points on the 128K/256K session suite, ≤10% latency,
       ≤0.5 points short-context regression.
  - Delete Stage D's "multi-segment memory" objective from the curriculum. See G7.

### G7. Long context: M63's long-context budget is about 10× what text-model references spend, and Stage D's memory purpose is gone. NoPE globals gain more support. Treat the KDA decay spectrum as a context-extension knob. Impact ★★ (cost)

- **Token budgets.**
  - Nemotron 3 Super, a hybrid with **NoPE** attention, reached 1M context with **34 B tokens at 1M** plus
    **17 B tokens alternating 1M/4K**, at constant LR 4.5e-6, 20% document QA and 80% downscaled phase-2
    data. Base RULER: 128K 88.26, 1M 71.00. After post-training: RULER-1M 91.64 [P].
  - Ouro's long-context stage was 20 B tokens (model card [P]).
  - Qwen3.5-Omni raised the length from 32K to 262,144 in a final stage, but reports no token count [P].
  - M63's blueprint allocates **0.35 T (Stage C, 32K → 128K) + 0.15 T (Stage D, 128K → 256K)**, i.e.
    **0.5 T** [P blueprint]. Part of this is media that is supply-capped and expensive.
- **Linear-attention hybrids benefit more from long-context continued pretraining than sliding-window
  hybrids** (the "seesaw effect"). Sliding-Window Linear Attention gives 16× training-free extrapolation
  (Fudan, arXiv 2610.10114 [P], small scale).
- **SpectralShift** (arXiv 2609.14320 [P]): GDN context extension depends on "a sufficiently broad slow
  spectral band aligned with the target dependency length". It works by re-initializing the decay (alpha)
  projections and scaling their learning rate during long-context continued pretraining. KDA has the same
  per-channel decay, so this should transfer [D, inference].
- **YaRN.** Qwen3.5 enables YaRN to about 1M but reportedly warns that static YaRN hurts short context [S].
  NoPE attention (Nemotron 3, Kimi Linear) avoids the question.

**Recommendations:**

- **ABLATE** a reduced long-context budget in the pilot: Stage C at ≤100 B positions and Stage D at
  ≤50 B positions, gated on RULER and the session suite. Move the savings to Stages A/B, or keep them as
  media-licensing savings.
- **Drop** Stage D's "multi-segment memory" content.
- If RoPE (32 partial dims) stays in the globals, apply YaRN **only** at the 256K stage, as dynamic scaling.
- Keep the NoPE-globals ablation. Nemotron 3 Super's 1M-capable NoPE attention adds support.
- **ABLATE** SpectralShift-style decay re-initialization for the KDA alpha projections in Stage C.

### G8. Prefix-cache and checkpoint policy should follow M63's session model: event log, branches, tool retries. Impact ★

- M63's runtime has copy-on-write branches, tool-repair loops and replay from an event log. Both engines'
  defaults fit this. vLLM keeps the t-1 state for tool retries and protects fork points. SGLang level 2
  keeps branch points, the prompt state and the state at request finish [P].
- `configs/serving.yaml` uses `kv_block_tokens: 256`, and `capacity.session_footprint` defaults to a
  checkpoint every 8192 tokens. SGLang's per-path cap is two states, and vLLM's sparse retention keeps the
  latest decode checkpoint.
- At FP32, 16 checkpoints per 128K session would be 576 MiB, which is 38% of the KV [D]. Policy, not
  interval, sets the cost.
- SuffixReplay rebuilds states approximately (91.4–100% of full-prefill quality) [P]. That is not
  acceptable for an orchestrator that must be deterministic. **REJECT** for M63.

**Recommendation: ADOPT.**

- Replace the fixed `checkpoint_every` with engine-policy accounting: running request = 5 slots (SGLang)
  or 1 + draft (vLLM ReplaySSM); idle session = 2 checkpoints.
- Use `--prefix-match-unit 64`, so the 2,048-token memory-segment alignment rule in IMPROVEMENTS.md
  becomes moot once memory is off.
- Make the runtime's branch points match engine fork points. Send `session_id` affinity through the
  router.

---

## 2. Changes to IMPROVEMENTS.md that new evidence requires

| IMPROVEMENTS.md (2026-11-01) says | New evidence | Change |
|---|---|---|
| §8: "hybrid + MTP + P/D is not validated" | vLLM documents P/D for GDN/Mamba hybrids (NIXL, Mooncake, heterogeneous TP), recurrent-state verification, `mamba_checkpoint_backoff`, and prefill-only instances running MTP on hybrids [P] | **Contradicted.** Keep deferring P/D, for cost reasons only. |
| §8: "GDN/KDA state BF16 or FP32" | FP16 SSM cache without stochastic rounding gives +37–40% verbosity at flat accuracy (Nemotron 3 Super [P]). SGLang's default KDA state is FP32 [P]. | **Correct** to FP32 (or FP16 + stochastic rounding). Allow BF16 only after a verbosity gate. |
| §8: "never FP8 (engines don't support it)" | vLLM has int8/fp8 state for **Mamba2** only, through FlashInfer ReplaySSM [P]. STEPQuant shows 6-bit KDA state can match FP32 with non-uniform allocation [P]. | **Update:** still no engine 8-bit state for KDA/GDN; research option later. |
| §8 phase 2: "NVFP4 experts after QAT" | NVFP4 PTQ + AutoQuantize reached 99.8% median accuracy on a 120B hybrid MoE, including RULER-1M and TauBench [P] | **Update:** PTQ first, QAT as fallback. |
| §8: "MTP k=1, load-gated" | Shared-weight 2-layer MTP is standard (Nemotron 3 Super [P]). vLLM adaptive verification exists [P]. Verification cost grows fast with length on GDN-MoE (+71% from 4 to 16 [P]). | **Extend:** train 2 shared depths; k 1–3 adaptive; MTP healing after RL; acceptance gate after quantization. |
| §8: prefix caching in "Align" mode, 2,048-token segment a multiple of block size | Memory is off. Both engines now support sub-block prefix matching and branch-aware checkpoint policies [P]. | **Simplify:** `--prefix-match-unit 64`; checkpoint policy as in G8. |
| §9 / status: loop "stays an experiment" | Compute-matched always-on loops help MoE by 7–18% of training compute (SMELT [P]). Optional loops have no support. vLLM removed Ouro [P]. | **Sharpen:** reject optional think-harder for v1; ablate an always-on SMELT variant only. |
| §1 item 8: memory as research track; "Titans Revisited found no consistent gain" | TTT with KV binding is a form of linear attention [P]; TTT-E2E loses NIAH [P]; In-Place TTT allows a retrofit [P] | **Keep off.** Redesign the track as a post-pretraining retrofit with the eval gate in G6. |
| §8: "Hopper FP8-KV once dropped 128K NIAH 91% → 13%" | vLLM blog of 2026-04-22 attributes this to FP32 accumulation in the FA3 FP8 kernel; two-level accumulation restored 89% [S]. Nemotron 3 Super's FP8 KV holds RULER up to 1M [P]. | Keep the per-engine gate. Add the looped-KV compounding caveat (LoopKV [P]) if the loop is adopted. |
| §1/§3: block-sparse attention (MSA/DSA) ablation | vLLM's hybrid KV manager supports only two attention types [P] | Add a serving constraint to that ablation. |
| Blueprint Stage D "memory and ultra-long adaptation", 0.15 T | Memory is off. References use about 20–50 B tokens for long-context extension [P]. | Cut and repurpose. See G7. |

---

## 3. Concrete config and code actions (summary)

| Item | Config / module | Action | Expected effect | Cost / risk |
|---|---|---|---|---|
| Optional second pass | `loop.enabled` stays `false`; drop `think_harder_on_repair` from v1 | **REJECT** for v1 | Avoids +25% pretraining FLOPs (if the loop were trained), +50% KV/state when on, cache fragmentation, and engine work | None |
| SMELT-style loop | new tournament variant `loop_smelt` (always on, matched on FLOPs, parameters and KV) | **ABLATE** at 1.3 B proxy | Possible 7–18% training-compute saving (author-reported, extrapolation risk) | Needs an engine port if adopted |
| MTP | `mtp.layers: 2`, `share_weights: true`, `draft_tokens ≤ 2` at launch | **ADOPT** | Acceptance length about 2.5–3.5 at low load | Small training cost; healing step after RL |
| Spec policy | vLLM adaptive verification, cap 3; acceptance gate after quantization | **ADOPT** | Speed-up at low and medium load without hurting peak throughput | Engine-version dependent |
| Action-envelope drafting | schema-forced tokens + suffix decoding | **ABLATE** | Up to 4.2× on tool-call segments (ToolSpec, author-reported) | Low |
| State dtype | `serving.yaml` KDA state `float32`; verbosity gate | **ADOPT** | Avoids silent +37–40% output-length inflation | 36 MiB per session |
| NVFP4 | PTQ + AutoQuantize; QAT as fallback | **ADOPT later** (B200 phase) | About 99.8% median retention (reference model) | Calibration < 2 GPU-node-hours |
| Neural memory | stays off; research = In-Place-TTT retrofit | **DEFER** / redesign | Removes risk from the v1 path | Research only |
| Long-context budget | Stage C ≤ 100 B, Stage D ≤ 50 B positions; drop the memory objective | **ABLATE** in pilot | Saves several hundred B positions, including media | Must pass RULER and session gates |
| KDA decay re-init | SpectralShift-style alpha init and LR scaling in Stage C | **ABLATE** | Better use of long-context continued pretraining | Low |
| Checkpoint accounting | `capacity.session_footprint`: engine-policy slots instead of `checkpoint_every` | **ADOPT** | Realistic concurrency numbers | None |

---

## 4. Open questions and what I could not verify

- **Optional loops at 1 pass.** No paper tests whether a model trained with P(1) = P(2) = 0.5 matches a
  never-looped baseline at 1 pass, at matched compute. All the matched studies use always-on loops.
- **SMELT transfer** to a 3:1 linear-attention hybrid with top-2 routing at 128K context is untested.
  SMELT used pure attention, top-8 routing and 4K context. Its gains are fitted only up to 2.2e21 FLOPs.
- **Loopie** (arXiv 2607.16051; 20B-A2B against 30B-A3B under matched per-step wall time). Only metadata
  and secondary summaries were available. No numbers verified [S].
- **ReplaySSM for KDA in vLLM.** The docs list GDN and Mamba2 only. A secondary source says Kimi-K3 uses
  it [S/U].
- **Status of the vLLM PR #64832 and SGLang PR #47281 (SenseNova-Loop).** The GitHub API was not
  available to this session. I verified only that neither model is in vLLM main's registry.
- **Dynamo and llm-d recurrent-state routing**: PR and issue state seen in search snippets only [S].
  Nothing found for llm-d.
- **Acceptance on JSON and tool calls for MTP specifically.** No primary MTP-on-JSON numbers beyond what
  IMPROVEMENTS.md already cites. ToolSpec's numbers are for training-free drafting on Llama-3.1-8B-class
  models.
- **FastMTP, MoESD, MoE-Spec, TreeWY, DFlash and Parcae** numbers are from search snippets [S].
- **DeepSeek-V3's MTP acceptance** (85–90% for the second token) is from memory of the report and was not
  re-read here [S].
- **Token budget of Qwen3.5-Omni's 262K stage** is not reported.
- **ATLAS, HOPE and Titans Revisited**: numbers from snippets [S]. MesaNet: nothing found.

---

## 5. Sources

Papers. Dates are arXiv or HF publication dates. All are author-reported unless noted.

- SMELT: Scaling Laws for Compute-Matched MoE Looped Transformers. arXiv 2609.01343, v3 2026-09-14. https://arxiv.org/abs/2609.01343 [P]
- Scaling Laws for Looped Mixture of Experts (Meta). arXiv 2609.40316, 2026-09-30. https://arxiv.org/abs/2609.40316 [P]
- Towards Looped Models Done Right, Part I. arXiv 2610.23036, 2026-10-19. https://arxiv.org/abs/2610.23036 [P]
- Sparse Layers are Critical to Scaling Looped Language Models. arXiv 2605.09165, May 2026. https://arxiv.org/abs/2605.09165 [P]
- Loop the Loopies! (Loopie). arXiv 2607.16051, 2026-07-17. https://arxiv.org/abs/2607.16051 [S, metadata only]
- Scaling Latent Reasoning via Looped Language Models (Ouro). arXiv 2510.25741, Oct 2025. https://arxiv.org/abs/2510.25741 [S]
- LoopKV: Loop-Aware KV Cache Compression for Serving Looped Transformers. arXiv 2611.04137, 2026-11-04. https://arxiv.org/abs/2611.04137 [P]
- Teaching Pretrained LMs to Think Deeper with Retrofitted Recurrence. arXiv 2511.07384, 2025-11-11. https://arxiv.org/abs/2511.07384 [P]
- Retrofitting Recurrent Depth into a Pretrained LM. arXiv 2608.11233, Aug 2026. https://arxiv.org/abs/2608.11233 [P]
- Parcae: Scaling Laws for Stable Looped LMs. arXiv 2604.12946, Apr 2026. https://arxiv.org/abs/2604.12946 [S]
- Simply Stabilizing the Loop via Fully Looped Transformer. arXiv 2605.18797. https://arxiv.org/abs/2605.18797 [S]
- Mixture-of-Recursions. arXiv 2507.10524, Jul 2025. https://arxiv.org/abs/2507.10524 [S]
- ReplaySSM: Cache SSM Inputs, Not State. arXiv 2610.13778, 2026-10-12. https://arxiv.org/abs/2610.13778 [P]
- HybridSpec: Throughput-Aware Speculative Decoding for Hybrid GDN–MoE Models. arXiv 2611.04055, 2026-11-04. https://arxiv.org/abs/2611.04055 [P]
- Speculative Decoding for MoE Models: Expert Bytes, Kernel Bandwidth and the Best Draft Length. arXiv 2610.34440, 2026-10-27. https://arxiv.org/abs/2610.34440 [P]
- MoESD. arXiv 2505.19645. https://arxiv.org/abs/2505.19645 [S]
- MoE-Spec: Expert Budgeting for Efficient Speculative Decoding. arXiv 2602.16052, Feb 2026. https://arxiv.org/abs/2602.16052 [S]
- Why Speculative Decoding Works Better Than Predicted on Sparse MoE Models. arXiv 2610.38981. https://arxiv.org/abs/2610.38981 [S]
- TreeWY: Speculative Verification for Gated DeltaNet Hybrids. arXiv 2608.20961. https://arxiv.org/abs/2608.20961 [S]
- Nemotron 3 Super technical report. arXiv 2604.12374, Apr 2026. https://arxiv.org/abs/2604.12374 [P]
- FastMTP. arXiv 2509.18362, Sep 2025. https://arxiv.org/abs/2509.18362 [S]
- ToolSpec: Schema-Aware and Retrieval-Augmented Speculative Decoding. arXiv 2604.13519, Apr 2026 (v2 Aug 2026). https://arxiv.org/abs/2604.13519 [P]
- DFlash: Block Diffusion for Flash Speculative Decoding. arXiv 2602.06036, Feb 2026. https://arxiv.org/abs/2602.06036 [S]
- STEPQuant: Delta-Rule Recurrent State Quantization. arXiv 2609.38169, 2026-09-30. https://arxiv.org/abs/2609.38169 [P]
- SuffixReplay: Prefix Caching via Suffix Replay for Hybrid LLMs. arXiv 2609.33477, 2026-09-29. https://arxiv.org/abs/2609.33477 [P]
- MoEQuant. arXiv 2505.03804. https://arxiv.org/abs/2505.03804 [S]
- End-to-End Test-Time Training for Long Context (TTT-E2E). arXiv 2512.23675, Dec 2025. https://arxiv.org/abs/2512.23675 [P]
- In-Place Test-Time Training. arXiv 2604.06169, 2026-04-07 (ICLR 2026). https://arxiv.org/abs/2604.06169 [P]
- Test-Time Training with KV Binding Is Secretly Linear Attention. arXiv 2602.21204, 2026-02-24. https://arxiv.org/abs/2602.21204 [P]
- Rethinking Expressivity and Efficiency in TTT (E2-TTT). arXiv 2608.21308, 2026-08-28. https://arxiv.org/abs/2608.21308 [P]
- Titans Revisited. arXiv 2510.09551, Oct 2025. https://arxiv.org/abs/2510.09551 [S]
- ATLAS: Learning to Optimally Memorize the Context at Test Time. arXiv 2505.23735 (ICML 2026). https://arxiv.org/abs/2505.23735 [S]
- Introducing Nested Learning (Google Research blog), Nov 2025. https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning/ [S]
- MemoryAgentBench. arXiv 2507.05257 (ICLR 2026). https://arxiv.org/abs/2507.05257 [S]
- Mechanics of Long-Context Hybrid Models, Part 1.1. arXiv 2610.10114, 2026-10-08. https://arxiv.org/abs/2610.10114 [P]
- SpectralShift: Context Window Extension of Gated DeltaNet. arXiv 2609.14320, 2026-09-15. https://arxiv.org/abs/2609.14320 [P]
- Qwen3.5-Omni Technical Report. arXiv 2604.15804, 2026-04-20. https://arxiv.org/abs/2604.15804 [P]

Model cards:

- SenseNova-Loop-9B-Preview, 2026-10-30. https://huggingface.co/sensenova/SenseNova-Loop-9B-Preview [P]
- Ouro-2.6B (ByteDance). https://huggingface.co/ByteDance/Ouro-2.6B [P]
- Kimi K2 Thinking, Nov 2025. https://huggingface.co/moonshotai/Kimi-K2-Thinking [P]
- gpt-oss-120b, Aug 2025. https://huggingface.co/openai/gpt-oss-120b [P]

Engine docs and code, read from the repositories [P]:

- vLLM main @ 0aa7fa1 (2026-12-25):
  - `docs/design/hybrid_kv_cache_manager.md`
  - `docs/features/automatic_prefix_caching.md`
  - `docs/features/speculative_decoding/{README,mtp,adaptive_verification,dynamic_speculative_decoding,suffix}.md`
  - `docs/features/disagg_prefill.md`, `nixl_connector_compatibility.md`, `nixl_connector_usage.md`,
    `mooncake_connector_usage.md`, `kv_offloading_usage.md`
  - `docs/features/quantization/quantized_kvcache.md`
  - `vllm/model_executor/models/registry.py`, `vllm/models/kimi_k3/__init__.py`
  - https://github.com/vllm-project/vllm
- SGLang main (2026-12-24): `docs/docs/advanced_features/{hybrid_model_memory,hybrid_cache_checkpoints,attention_backend,speculative_decoding,server_arguments}.mdx`. https://github.com/sgl-project/sglang

Secondary [S]:

- vLLM blog, "The State of FP8 KV-Cache and Attention Quantization in vLLM", 2026-04-22. https://vllm.ai/blog/2026-04-22-fp8-kvcache
- NVIDIA blog, "ReplaySSM: Rethinking State Storage for Faster Hybrid-Model Decoding". https://developer.nvidia.com/blog/replayssm-rethinking-state-storage-for-faster-hybrid-model-decoding/
- PyTorch blog, "Hybrid Models Meet SGLang". https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/
- TensorRT-LLM blog, "Combining Guided Decoding and Speculative Decoding". https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog12_Combining_Guided_Decoding_and_Speculative_Decoding.html
- Dynamo PR #16876 (https://github.com/ai-dynamo/dynamo/pull/16876), issue #12169 (https://github.com/ai-dynamo/dynamo/issues/12169), SGLang PR #51647 (https://github.com/sgl-project/sglang/pull/51647)
