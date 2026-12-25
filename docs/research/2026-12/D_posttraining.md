# Track D: post-training, RL for MoE and hybrid models, calibration, and escalation (M63-Omni)

Research date: 2026-12-25. Baseline document: `docs/IMPROVEMENTS.md` (snapshot 2026-11-01), §7.

**How the research was done.** I ran 24 web searches and read about 30 papers, model cards, and technical reports in full text through the Hugging Face papers mirror, plus two PDFs fetched from GitHub raw (the Qwen3 and Kimi K3 reports). `thinkingmachines.ai`, `arxiv.org` and `web.archive.org` could not be reached from this session. As a result:
- the Thinking Machines blog's own numbers could not be read;
- papers missing from the HF index carry [S] (Arctic-SWE, "Cannot Forget, Cannot Stop", "Act or Escalate?", "Evaluating Escalation Signals", Conformal Cascade).

**Tags.**
- **[P]** I read the number in the primary source.
- **[S]** search snippet or secondary source only.
- **[U]** unverified or conflicting.
- **[D]** my own arithmetic.

Unless marked otherwise, every result is reported by the authors themselves.

---

## 0. Executive summary (ranked by expected impact on M63)

1. **The 2026 frontier recipe is SFT → RL specialists → multi-teacher on-policy distillation (MOPD) that merges them.** DeepSeek-V4, Kimi K3 and GLM-5 all do this [P], and Qwen3, MiMo and GLM credit on-policy distillation (OPD) as their capability-merging tool [P]. M63 should copy a scaled-down version: three specialists, then one MOPD merge. This replaces the "OPD ≈ 10% of the RL budget" framing in IMPROVEMENTS.
2. **The "~10× cheaper than RL" claim is resolved.** Qwen3 Table 21 [P]: on Qwen3-8B, starting from the same off-policy-distilled checkpoint on math and code prompts only:
   - RL cost 17,920 GPU-h and reached AIME'24 67.6;
   - OPD cost 1,800 GPU-h and reached AIME'24 74.4 (a ratio of 9.96×).

   The teacher's own training cost is excluded, and the report does not say whether teacher inference is counted. The ratio only holds where a teacher already has the skill. No teacher has M63's timeline-editing skill, so that skill still needs RL.
3. **Cross-tokenizer OPD is now on-policy and works (2026).** This contradicts IMPROVEMENTS §7.1, which said it is "off-policy only".
   - Strict 1:1 token alignment covers 85.6–97.0% of student tokens even when vocabulary overlap is only 39–65%.
   - Distilling on just the top-16 shared tokens keeps ≥96% of the gain from full shared-vocabulary OPD [P].
   - Byte-Prefix Marginalization beats earlier cross-tokenizer baselines by 3.7–6.6 avg@8 points [P].

   Matching the tokenizer to a teacher is therefore a preference, no longer a blocker.
4. **The RL objective consensus is not GSPO.** What each lab uses:
   - Qwen's own Dec-2025 study (30B MoE, hundreds of thousands of GPU-h): token-level policy gradient with importance-sampling (IS) correction, plus clipping and truncated IS; routing replay only when updates are off-policy [P];
   - GLM-5: GRPO + IcePop;
   - DeepSeek V3.2/V4: GRPO + Keep Routing + off-policy sequence masking;
   - MiniMax M2: CISPO;
   - Kimi K3: Kimi K2.5's per-token-regularised algorithm [P].

   GSPO becomes an ablation arm, not the default.
5. **Hybrid linear-attention RL fails mainly on numerics, and the fixes are known.**
   - Keep the recurrent state in FP32 in the inference engine.
   - Keep the decay parameter (A_log) in FP32 through weight sync.
   - Use an FP32 LM head, FP32 RMSNorm and residual, a stable top-k, deterministic MoE reduction, and check prefill-vs-decode parity [P Ring-linear; S Arctic-SWE].
   - For M63, FP32 state costs +19.3 MiB per sequence, against 3 GiB of KV cache at 128K [D]. Adopt it.
6. **Calibration must be trained in.** Plain correctness-reward RL makes calibration worse. RLCR (Brier-augmented reward) cut ECE from 0.37 to 0.03 on HotpotQA and from 0.26 to 0.10 on math, with no accuracy loss, on Qwen2.5-7B [P]. M63's escalation depends on calibrated self-assessment, so this is not optional.
7. **Escalation: decide per action step, target "does escalating help?", and use a simple router with conformal thresholds.**
   - Step-level handoff: 69.0% trajectory success, against 57.0% for query-level routing, at about 30% cloud actions (small scale) [P].
   - A large router benchmark finds commercial routers fail to beat a simple baseline [P].
   - Labelling "does escalation help" versus "is the small model wrong" changes AUROC by more than 0.2 [S].

   This implies concrete changes to `escalation.py` (§3).
8. **Hybrid thinking: the industry reconverged on one checkpoint with effort levels** (Qwen3.5 and Qwen4, DeepSeek-V4, Kimi K3, GLM-5) [P]. For M63 v1, ship one checkpoint with two levels, `off` and `low`, trained with budget-controlled RL. The flagship serves as the high-effort tier. This updates IMPROVEMENTS §7.6.
9. **Run quantisation-aware training (QAT) through post-training so that rollout precision equals deployment precision.** Kimi K3 runs MXFP4 QAT from SFT onward, DeepSeek-V4 uses FP4 QAT, and both use native FP4 in RL rollouts [P]. This moves IMPROVEMENTS' "NVFP4 experts after QAT later" into post-training.

---

## 1. Top findings in detail

### F1. Specialists then MOPD is the 2026 post-training architecture. **ADOPT, scaled down.**

| Lab / model (date) | Pipeline | Merge details |
|---|---|---|
| **DeepSeek-V4** (2026-04) [P] | SFT then GRPO per domain specialist; specialists also trained at three reasoning-effort modes with different length penalties and context windows | "The mixed RL stage was entirely replaced by OPD"; more than 10 teachers; **full-vocabulary** logit distillation. They rejected the sampled-token log-ratio estimator because of "high variance … training instability". Teacher last-layer hidden states are cached and logits rebuilt on the fly. |
| **Kimi K3** (2026-07; 2.8T total / 104B active; 3:1 KDA : MLA) [P] | SFT, then **9 RL experts** (3 domains × effort levels low/high/max), then MOPD | Per-token reward `clip(sg log π_teacher/π_θ, −R_max, R_max)`. "We also experimented with more fine-grained top-k distillation objectives, [but] observed no clear advantage." |
| **GLM-5** (2026-02) [P] | SFT → Reasoning RL → Agentic RL → General RL → **on-policy cross-stage distillation** | Teachers are the final checkpoints of earlier stages. The advantage is `sg[log π_teacher/π_train]`, with group size 1 and batch 1024. |
| **DeepSeek-V3.2** (2025-12) [P] | Specialists, then distilled data, then one mixed GRPO stage | The RL budget "already exceeds 10% of the pre-training cost". |

**Why this fits M63.**
- M63 needs skills no open teacher has: timeline-state editing, render-probe-verified actions, and escalation judgement. It also needs generic skills that open teachers do have: instruction following, tool syntax, and multimodal question answering.
- Specialist RL learns the first group; OPD brings in the second and merges everything without the forgetting that sequential RL causes, which GLM-5 explicitly cites as its motivation [P].

**Two failure modes to design around.**
- **Compatible thinking patterns are required.** OPD fails unless student and teacher think in compatible ways and the teacher offers genuinely new capability. Same-family 1.5B and 7B teachers were "distributionally indistinguishable" from the student's point of view. The proposed fixes are an off-policy cold start and teacher-aligned prompt selection [P, Rethinking OPD, 2026-04, ≤7B scale].
- **The top-K loss can collapse.** In SWE-OPD, the top-K reverse-KL loss gave a GLM student "severe repetition even as its training loss decreases", while the sampled-token loss stayed stable [P, SWE-OPD, 2026-11].

  Kimi K3 found sampled-token loss as good as top-k; DeepSeek-V4 found full-vocabulary loss more stable [P]. **ABLATE** sampled-token-clipped against full-vocabulary. Do not use top-K.

### F2. The OPD cost claim, resolved

**Qwen3 Table 21** (2025-05; PDF from GitHub) [P]:

| Qwen3-8B | AIME'24 (pass@64) | AIME'25 (pass@64) | MATH500 | LCB v5 | MMLU-Redux | GPQA-D | GPU-h |
|---|---|---|---|---|---|---|---|
| Off-policy distillation | 55.0 (90.0) | 42.8 (83.3) | 92.4 | 42.0 | 86.4 | 55.6 | – |
| + RL | 67.6 (90.0) | 55.5 (83.3) | 94.8 | 52.9 | 86.9 | 61.3 | **17,920** |
| + On-policy distillation | 74.4 (93.3) | 65.5 (86.7) | 97.0 | 60.3 | 88.3 | 63.3 | **1,800** |

**Conditions, all [P] from §4.5–4.6.**
- Both arms start from the same off-policy-distilled 8B checkpoint.
- "For simplicity, we focus solely on math and code-related queries."
- The teacher is Qwen3-32B or Qwen3-235B-A22B; the table does not say which.
- RL did not improve pass@64; OPD did.
- Neither the GPU type nor whether teacher-inference GPU-hours are counted is stated.
- A separate pipeline-level claim: distilling logits "requir[es] only 1/10 of the GPU hours compared to the four-stage training method".

**The Thinking Machines blog** (Kevin Lu, 2025-10-27) replicated "the Qwen3 OPD recipe at a fraction of the RL compute cost" [S, quoted by Rethinking OPD]. Its specific figures (9–30× FLOP reduction against SFT extrapolation; 50–100×; AIME 60% → 70%) **could not be read** here because the site is blocked; they stay [U].

**2026 follow-ups that further cut OPD cost.**
- **Lightning OPD** (NVIDIA, 2026-04) [P]: offline OPD with precomputed teacher log-probabilities reaches 69.9% on AIME'24 in **30 GPU-h** from an SFT-initialised Qwen3-8B-Base, 4.0× faster than standard OPD. The key condition is **teacher consistency**: the same teacher must produce the SFT data and score the OPD rollouts, or an "irreducible gradient bias" appears.
- **SWE-OPD** (2026-11) [P]: offline agentic OPD cut end-to-end GPU-h by 59.4% (Qwen) and 72.6% (GLM). Qwen3.5-9B went from 35.9% to 39.4% on SWE-bench Pro with a Qwen3.6-27B teacher.

**Implication for M63.**
- The 10× ratio is real but conditional: same tokenizer (now relaxable, see F3), a strong teacher that already solves the prompts, and verifiable math or code.
- For generic skills, budget OPD at about 1–2K GPU-h-equivalent per capability area [D, scaled from 1,800 GPU-h at 8B].
- Spend RL where no teacher exists.
- **A media-specific caveat** [D]: a teacher must condition on the same inputs. For video- and audio-conditioned prompts, the teacher must be omni-capable or must receive text renderings (transcripts, shot lists). Otherwise restrict OPD to text and tool-only contexts.

### F3. Cross-tokenizer OPD is viable. **Update IMPROVEMENTS §7.1 from "choose the tokenizer now" to "prefer a match; ablate cross-tokenizer OPD".**

- **Rethinking Cross-Tokenizer OPD** (Alibaba Cloud, 2026-10) [P]:
  - three teacher–student pairs, for example Qwen2.5-7B-Instruct → Llama-3.2-3B-Instruct, on math and code;
  - strict 1:1 alignment covers 85.57–96.98% of student tokens despite static vocabulary Jaccard overlap of 39.49–64.87%;
  - a student-selected top-16 subset of the shared vocabulary keeps ≥96% of the full-average improvement of full shared-vocabulary OPD;
  - adding span-MSE supervision to reach full coverage *lowered* accuracy in all 18 positive-weight settings tested.
- **BPM, Byte-Prefix Marginalization** (2026-07) [P]: teachers Qwen3-32B, GLM-Z1-9B and MiniMax-M2.7; +3.7–6.6 avg@8 over the strongest cross-tokenizer baselines; the byte-prefix marginal is exact at more than 99% of positions.
- **SWE-OPD** [P]: a GLM-4.5-Air student distilled from DeepSeek-V4-Flash (a different tokenizer, using GOLD span merging) improved on all three SWE benchmarks.
- **Scale caveat:** students ≤9B, teachers ≤32B dense or MoE, mostly math and code. Nothing has been tested yet on multimodal or tool-call tokens.

**For M63.**
- Keep the 131K tokenizer if it is already tuned for timestamps and JSON.
- A shared tokenizer is still needed for DeepSeek-style full-vocabulary OPD.
- Qwen3.5 and Qwen4 use a 248,320-entry vocabulary [P model cards], so "matching Qwen" would now mean doubling M63's vocabulary.
- **ABLATE** strict cross-tokenizer OPD (top-16, reverse KL) at proxy scale before committing to a tokenizer change.

### F4. RL objective for MoE: what labs use, and M63's default

| Source (date) | Base objective | Mismatch / staleness handling | MoE routing | Other |
|---|---|---|---|---|
| Qwen, "Stabilizing RL with LLMs" (2025-12, v3) [P] | **MiniRL**: token-level REINFORCE, group-normalised advantage, IS weight π/μ with stop-gradient | TIS cap 5; clip ε_low 0.2 / ε_high 0.27 | On-policy: R3 gives **no gain**. Off-policy: R2 is best at global batch = 2× mini-batch; R3 is needed at 4–8×. | Length normalisation is "suboptimal" (biased). Different cold starts converge to "comparable final performance" once training is stable. Cost 5–6 GPU-h per gradient step at 30B-A3B with 32K generations. |
| GLM-5 (2026-02) [P] | GRPO, no KL | IcePop `pop(ρ, 1/β, β)` with β=2 on train/infer ratio; ε 0.2/0.28; fully on-policy, group 32. Async agentic RL: ratio π_θ/π_rollout, tokens outside [1−ε_l, 1+ε_h] masked; samples staler than τ versions dropped | Deterministic `torch.topk` in the DSA indexer, which is frozen during RL. Non-deterministic top-k caused "drastic performance degradation … after only a few steps". | Token-in-token-out (TITO) gateway; environment-crash failures excluded from groups. |
| DeepSeek-V3.2 (2025-12) [P] and V4 (2026-04) | GRPO with unbiased KL estimator; per-domain KL strength (weak or none for math) | **Off-policy sequence masking**: drop negative-advantage sequences whose KL(μ‖π) > δ | **Keep Routing** (rollout routing replayed in training) "since DeepSeek-V3-0324" | **Keep Sampling Mask**: reuse top-p/top-k truncation masks during training. |
| MiniMax M2 series (2026-05) [P] | **CISPO**: stop-gradient IS weight clipped to [0, 1+ε_high], normalised by total tokens in the group | – | – | Composite reward: process penalties + completion-time reward + outcome; reward-to-go. |
| Kimi K3 (2026-07) [P] | Kimi K2.5 algorithm, "per-token regularization" | Partial rollouts span iterations; the regulariser "tolerates such an extreme off-policy regime" | – | QAT shared by rollout and training removes the quantisation mismatch. |
| R3 paper (Xiaomi/PKU, 2025-10) [P] | – | – | Rollout Routing Replay | Reports R3 "outperforming methods such as GSPO and TIS". |
| GSPO (Qwen, 2025-07) [P] | Sequence-level ratio and clipping | – | Claimed to stabilise MoE without replay | Used for Qwen3 (2025) and Qwen3.5-Omni [S]. |
| FP16 paper (Sea AI, 2025-10) [P] | – | Using FP16 throughout "effectively eliminates this mismatch"; tested on Dense-14B and MoE, VeRL and Oat | – | – |
| DLC (2026-11) [P] | – | IS fails once the effective sample size (ESS) of the lag ratio drops below 0.5 (Qwen3-1.7B); fix: centre the numeric discrepancy, clip the lag ratio, resync when ESS < 0.5 | – | – |
| Sampler Replay (Mila, 2026-12) [P] | – | Replay the sampler's hidden states, logits and routing in the trainer; score centering is a special case | Covers routing | – |

**M63 default.** Every item below is an ADOPT unless marked ABLATE.
- **Objective:** token-level IS-corrected policy gradient (MiniRL / CISPO family). Use the **rollout engine's log-probabilities as the behaviour policy** (GLM-5, Ring-linear).
- **IS correction:** TIS cap 5 *or* IcePop mask with β=2. ABLATE the two against each other.
- **Clipping:** clip-higher, ε 0.2 / 0.28.
- **Normalisation:** no per-sequence length normalisation (normalise by a constant or total tokens). No reward-standard-deviation normalisation: a [S] paper links GRPO's std term to overconfidence on stochastic outcomes.
- **Routing:** R3 (Keep Routing) always on in async or partial-rollout mode, because that is the high-off-policiness regime; it is optional only in strictly on-policy synchronous runs.
- **Sampling and staleness:** Keep Sampling Mask; off-policy negative-sequence masking; drop rollouts staler than τ (start τ=2 versions).
- **Monitoring:** track ESS per batch and force a resync when ESS < 0.5.
- **GSPO:** one arm of the proxy tournament. It is not the default, because the R3 paper reports R3 beats it and the GSPO authors' later study prefers token-level IS correction [P].
- **FP16:** worth a one-week check at proxy scale [P claim]. Watch its interaction with FP8 or FP4 QAT; untested on hybrid linear models.

### F5. RL for hybrid linear-attention models: recurrent-state mismatch is real. **ADOPT the parity checklist.**

- **Ring-linear** (Ling, 2025-10; 104B total / 6.1B active, hybrid linear and softmax) [P]:
  - It identifies "the root cause of the prevalent problem of training collapse in RL: training-inference disparity."
  - "If the KVCache is initialized as BF16 in the inference engine, errors will accumulate progressively during the recurrent process."
  - Fixes:
    - FP32 linear-attention state;
    - FP32 LM head through a custom GEMM with BF16 inputs;
    - FP32 RMSNorm with matching epsilon, and an FP32 residual that is not fused with the norm;
    - identical RoPE and attention backends;
    - prefill-vs-decode alignment ("disparity [worsens] with longer outputs");
    - stable top-k and deterministic permutation and summation in the MoE layers.
  - After alignment, "no additional algorithmic modifications are necessary." Using rollout probabilities directly gave higher late-training reward.
- **Arctic-SWE** (Snowflake, 2026-10) [S]:
  - the default inference engine stores the Gated DeltaNet state in a BF16 cache after every decoded token, while the trainer accumulates in FP32;
  - keeping A_log in its own FP32 parameter group *through weight transfer to the inference engines* cut mean rollout–trainer KL from about 3×10⁻⁴ to 1.2×10⁻⁴;
  - a related Snowflake PR shows the β gate being computed in BF16 on one code path [S].
- **"Cannot Forget, Cannot Stop"** (2026-12) [S]: round-to-nearest BF16 storage of Gated DeltaNet state mainly destroys *decay*. Stochastic rounding or an FP32-scale format recovers FP32 accuracy.
- **Framework status (update to IMPROVEMENTS' "No framework supports this architecture yet").**
  - NeMo RL ships long-run-convergence-validated GRPO recipes for Qwen3.5 GDN-hybrid MoE (9B, 35B-A3B, 397B-A17B) [S, NVIDIA docs].
  - slime v0.3.1 adds a FlashQLA backend for Qwen GDN [S].
  - Kimi open-sourced FlashKDA [P, K3 references].
  - M63's combination (KDA + MoE + omni encoders) still needs custom glue, but the core layer types are now supported.

**For M63.**
- The reference code already uses FP32 recurrent state (`model/gdn.py`, `model/kda.py`) and `decay_gate_dtype: float32` (`configs/full.yaml`).
- The risk is in the **rollout and serving engines**, where `runtime/capacity.py` sizes state at 2 bytes by default.
- **Cost of FP32 state:** 38.5 MiB per sequence, against 19.3 MiB in BF16 [D, `capacity.gdn_state_bytes` with conv, recommended.yaml]. That is negligible next to the 3.0 GiB of KV cache at 128K.
- **ADOPT:**
  - FP32 state in vLLM/SGLang (the `mamba_ssm_dtype` equivalent);
  - FP32 decay and β parameters through weight sync;
  - FP32 LM head;
  - stable top-k in `model/moe.py` (which currently calls `torch.topk`, whose tie-breaking is not guaranteed stable);
  - a gate: KDA chunked-prefill output must match token-by-token decode before RL starts.

### F6. Reward design for agentic and tool tasks. **ADOPT a hybrid reward system with render-grounded checks.**

- **The labs' patterns are consistent.**
  - GLM-5: rule-based rewards, ORMs ("more susceptible to reward hacking") and GRMs ("more robust … higher variance"), blended [P].
  - DeepSeek-V4: drops scalar reward models; uses a rubric-guided GRM that is the actor itself, jointly RL-trained [P].
  - Kimi K3: an agentic GRM with a mandatory protocol (read output, write rubric, score, record) and tournament binary comparisons. Any candidate longer than σ·ℓ₀ automatically loses its comparison, which controls verbosity [P].
- **Rubrics as Rewards** (Scale AI, 2025-07, v2 2025-10) [P]: up to 31% relative improvement on HealthBench and 7% on GPQA-Diamond over Likert LLM-judge rewards. Rubrics also help smaller judges more and reduce variance across judge sizes.
- **Process rewards** (MiniMax M2) [P]: dense penalties for tool-format errors and language mixing, plus a wall-clock completion-time reward computed with reward-to-go. Directly applicable to M63: penalise invalid envelopes, unauthorised tools and redundant calls, and reward parallel, idempotent plans.
- **Render-grounded verification beats static checks.** GLM-5's slide RL used runtime DOM rendering (bounding boxes, layout metrics) and showed static-inspection rewards being hacked [P]. M63's render probes are the same idea; keep them as hard gates.
- **What multi-turn RL actually improves** (2026-11) [P]: it does not consistently improve next-step action quality. It mainly improves error recovery and late-trajectory execution, and its advantage "shrinks considerably and can even … reverse" under tight interaction budgets. For M63, train with realistic repair budgets (`max_repair_attempts`) and report pass@T over T.
- **Reward hacking.** CATCH (2026-10) [P]: a chain-of-thought monitor "initially suppresses hacking, but this protection erodes as the policy model learn[s] to mislead the monitor with code comments". For M63:
  - keep an **independent audit verifier** that never enters the reward;
  - track the gap between proxy and audit success per run;
  - exclude environment crashes from groups (GLM-5 [P]).

### F7. Calibration and abstention. **ADOPT a calibration reward.**

- **RLCR** (MIT, 2025-07; ICLR 2026; Qwen2.5-7B base) [P]:
  - reward = 1[correct] − (q − 1[correct])²;
  - ECE fell from 0.37 to 0.03 on HotpotQA and from 0.26 to 0.10 on math, at matched accuracy;
  - "While ordinary RL hurts calibration, RLCR improves it";
  - out of domain, RLVR "substantially worsens calibration relative to the base model".
  - A replication on Qwen3-14B reportedly failed to move stated confidence [S], so treat RLCR as an ablation at M63 scale.
- **DCPO** (2026-03) [P abstract]: accuracy and calibration gradients conflict; decoupling them keeps GRPO's accuracy with the best calibration.
- **"Act or Escalate?"** (2026-03; 8 models from 4 families) [S]:
  - the direction of miscalibration varies by model and domain, and is unrelated to size;
  - overconfident models "implement" too aggressively, and underconfident ones escalate too often;
  - cost framing in the prompt alone had no effect;
  - SFT on chain-of-thought targets worked best and generalised to held-out domains.
- **For M63:**
  - give the envelope a numeric `confidence` (or read it from a probe token, §3);
  - add a Brier term to the RL reward on the verifiable-outcome specialists;
  - gate each RL checkpoint on ECE drift, because RL is expected to make it worse.

### F8. Escalation, routing and cascades as of 2026

- **Step-level handoff.** StepGate (2026-10; Qwen2.5-1.5B small model with a 7B "cloud" model; scripted BFCL-derived tasks; small test sets) [P]:
  - multi-turn trajectory success:
    - small model alone: 48.0%;
    - query-level routing: 57.0%;
    - random escalation: 60.0%;
    - StepGate: **69.0%**, at 30.0% cloud actions;
    - strong model alone: 82.0%, at 100% cloud actions;
  - 55% of successful trajectories mixed local and cloud steps;
  - its gate was "positive but not clearly separated from random escalation" on one split.
- **Simple routers win.** LLMRouterBench (2026-01; 400K instances, 21 datasets, 33 models) [P]: "many routing methods exhibit similar performance … several recent approaches, including commercial routers, fail to reliably outperform a simple baseline." M63's numpy logistic router is the right complexity. Do not build a learned matrix-factorisation router before the data exists.
- **The label target matters.** "Evaluating Escalation Signals" (2026-10) [S]:
  - AUROC against "does escalation help" and against "is the small model wrong" differs by more than 0.2 on the same data;
  - neg-logprob falls below chance in every measurement;
  - semantic entropy reached AUROC 0.871 on GSM8K;
  - it recommends a question-only difficulty control alongside every signal.
- **Confidence tokens** (Self-REF, ICML 2025) [S]: fine-tune the model to emit `<CN>`/`<UN>` after an answer and read confidence as P(CN)/(P(CN)+P(UN)); best for both routing and rejection on 4 datasets.
- **Cheap auxiliary predictions** (DeepSeek-V4 "Quick Instruction") [P]: dedicated special tokens appended to the input run auxiliary classifiers (search trigger, intent and so on) from the existing KV cache, which "completely avoids redundant prefilling". This is the mechanism for an in-model escalation probe.
- **Conformal thresholds** [S]: Conformal Cascade (2026-07) turns a held-out set into per-tier thresholds with distribution-free coverage that depends only on the error budget α. Conformal risk control for cascades (2026-03) argues for high-probability rather than expected-risk guarantees.
- **The best method for the M63 → flagship handoff [D, synthesising the above]:**
  - a deterministic, versioned logistic router (as now) evaluated **per decision point**;
  - its features include an **in-model calibrated probe** (`self_p_fail`), trained with Brier loss;
  - it is labelled with **paired** M63 and flagship outcomes;
  - its threshold is set by **per-family conformal risk control**;
  - on escalation, the flagship **continues from the current branch state** rather than restarting.

### F9. Hybrid thinking versus separate models in 2026. **Update IMPROVEMENTS §7.6.**

- **Qwen moved back to a unified model.**
  - Qwen3 (2025-05) was hybrid; Qwen3-2507 split Instruct and Thinking models.
  - Qwen3.5 (2026-02/03) "operate[s] in thinking mode by default", with thinking switchable off [P model card].
  - Qwen4-35B-A3B (2026-12) exposes `reasoning_effort` ∈ {xhigh, high, low, off}; the model "may judge a task simple enough to answer directly"; and "lower reasoning effort does not always reduce overall task completion time" in multi-turn agentic tasks [P].
- **Other labs.**
  - DeepSeek-V4: three effort modes in one model, via per-mode RL specialists merged by OPD [P].
  - Kimi K3: always thinking, effort low/high/max [P].
  - GLM-5: per-turn thinking control [P].
- **Thinking pays in tool use.** DeepSeek-V3.2 non-thinking versus thinking [P, Table 9]:

  | Benchmark | Non-thinking | Thinking |
  |---|---|---|
  | τ²-bench | 77.2 | 80.3 |
  | MCP-Universe | 38.6 | 45.9 |
  | MCP-Mark | 26.5 | 38.0 |
  | Tool-Decathlon | 25.6 | 35.2 |
  | SWE-bench Verified | 72.1 | 73.1 |
  | Terminal Bench 2.0 | 37.1 | 46.4 |

- **Keep reasoning across tool turns.** MiniMax: stripping prior-turn thinking hurts agentic benchmarks [P]. DeepSeek-V3.2/V4: keep reasoning across tool-result turns; drop it at a new user message in chat [P].
- **Budget training.** Kimi K3 sets reward = −1 if tokens exceed τ·b₀(x), and anneals τ from max effort down to high and low [P].
- **M63 v1 recommendation:**
  - one checkpoint, efforts `off` (the bounded plan field, as now) and `low` (about 1K thinking tokens per turn; tune);
  - interleaved thinking kept within a task;
  - the **flagship serves as the "high/xhigh" tier**, so M63 does not need a max-effort mode;
  - training cost: a single specialist trained at two τ levels, or effort as an input flag inside one RL run. Separate per-effort specialists only if the merged model shows interference [D].
  - **ABLATE** `auto` (model-chosen effort) after v1.

### F10. Deployment-aware post-training. **ADOPT QAT in post-training.**

- Kimi K3 [P]: MXFP4 expert weights and MXFP8 activations, QAT "throughout the entire post-training stage, covering both SFT and RL … rollout and training share the same quantization scheme — eliminating the train–inference mismatch." The MTP layer is fine-tuned into an EAGLE-3 draft.
- DeepSeek-V4 [P]: FP4 QAT on experts. FP4 dequantises to FP8 losslessly under a scale-ratio condition, so the FP8 training stack is reused. RL rollouts use native FP4.
- DeepSeek-V4 [P]: token-granular write-ahead-log (WAL) rollouts for preemption, because "regenerat[ing] unfinished requests from scratch … introduces length bias".
- **For M63:** move IMPROVEMENTS' "NVFP4 experts after QAT later" into post-training stage P1, and run RL rollouts in the deployment format. Also fine-tune the MTP head as the draft model at the end of post-training.

---

## 2. Proposed post-training pipeline for M63

All data volumes extend the blueprint §9 ranges. GPU-h are rough [D] estimates. They scale Qwen's 5–6 GPU-h per gradient step at 30B-A3B by about 1.7× for M63's 5B-active, then add agentic latency, so read them as ±2×.

| Stage | Content | Algorithm | Volume / compute | Gate to exit |
|---|---|---|---|---|
| **P0 Parity (before any RL)** | Train/infer numeric parity across Megatron or FSDP and vLLM or SGLang | – | ~1–2 engineer-weeks | Mean per-token KL(μ‖π) ≤ 2×10⁻⁴ over 32K-token decodes. Arctic-SWE reached 1.2×10⁻⁴ on Gated DeltaNet [S]; this target is [D]. Fraction of tokens with \|Δp\| > 0.8 ≤ 10⁻⁴. Chunked prefill = token-by-token decode for KDA. Bit-identical routing on replay. FP32 state, decay parameters and LM head; stable top-k. |
| **P1 SFT (+QAT)** | General + multimodal + orchestrator + long-session SFT (blueprint: 1–5B positions); escalation-labelled traces; `off` and `low` formats; prompt distillation (expert system prompts given at sampling, dropped in training, as in MiniMax M2 [P]) | SFT with expert QAT on | Blueprint ranges | Schema-valid envelopes ≥ 99.5%; IFEval/BFCL parity with the text-control run; no modality regression. |
| **P2 Generic OPD** | Bring generic instruction, tool and multimodal QA skills from a permissive open teacher; offline Lightning-style OPD with teacher consistency (the same teacher generated the P1 data for that slice) | Reverse KL. Same tokenizer: full vocabulary. Different tokenizer: strict top-16 cross-tokenizer. | ~1–3K GPU-h [D] | Closes ≥ 50% of the teacher–student gap on held-out general evals; no drop on timeline tasks. |
| **P3 Specialist RL (3 runs, parallel)** | (a) **Timeline agent**: terminal timeline-state verification + render probes + process penalties; (b) **Multimodal grounding**: timestamp, caption and shot QA with verifiable answers + **RLCR Brier term**; (c) **General tool use / IF / safety**: rubric GRM + rules | Token-level IS-PG (F4); R3; TIS or IcePop; ε 0.2/0.28; async with staleness ≤ 2; partial rollouts; effort `off` + `low` via budget-override reward | Blueprint 100K–1M trajectories in total. About 500–1,500 steps per run at ~8–15 GPU-h/step gives **~5–20K GPU-h per specialist** [D]. RL total ≈ 2–8% of pretraining GPU-h [D]; DeepSeek spends >10% [P]. | Held-out workflow-family success rises monotonically. Audit-versus-proxy success gap ≤ 2 pp. ECE of `confidence` ≤ 0.10 and not worse than P2. Pass@T curve reported. |
| **P4 MOPD merge** | Student = P2 checkpoint (or P1); teachers = the 3 specialists (and P2 for general chat) | Sampled-token clipped log-ratio (Kimi K3 [P]) as default; ABLATE full vocabulary (DeepSeek-V4 [P]); group size 1, batch ~1024 (GLM-5 [P]); no top-K | ~2–5K GPU-h [D] | Each specialist's headline metric within 1–2 points of its teacher; `off`-mode latency SLO met; no repetition (n-gram repeat rate tracked). |
| **P5 Calibration + escalation** | Train the probe-token head (`<\|esc\|>`, see §3) with Brier loss on verifier outcomes; collect **paired** M63/flagship outcomes; fit the router; set the conformal threshold | Logistic router (existing) + per-family conformal | ~10K paired tasks (about 1K per family gives ±3 pp, 95% CI at p≈0.5 [D]) | Router ECE ≤ 0.05. Beats question-only, random-at-matched-rate and query-level routing on the cost–quality curve. Hard-task recall and unnecessary-escalation rate reported per family. |
| **P6 Safety / release** | Blueprint safety tuning; re-run P5 metrics after any weight change | – | – | Blueprint release gates. Policy fingerprint re-fit when the checkpoint changes. |

**Proposed config section** (a new `post_training:` block; it does not exist in the repo today):

```yaml
post_training:
  precision: {lm_head: fp32, recurrent_state: fp32, decay_params: fp32, rmsnorm_residual: fp32, router_topk: stable}
  qat: {experts: mxfp4, activations: mxfp8, from_stage: sft}   # or nvfp4; rollout uses same format
  rl:
    objective: is_pg            # ablate: gspo, grpo_icepop, cispo
    behavior_logprobs: rollout
    is_correction: {type: tis, cap: 5.0}   # ablate: {type: icepop, beta: 2.0}
    clip: {low: 0.2, high: 0.28}
    length_norm: constant
    adv_std_norm: false
    routing_replay: r3
    keep_sampling_mask: true
    offpolicy_negative_seq_mask: {kl_delta: 0.01}
    max_staleness_versions: 2
    resync_on_ess_below: 0.5
    kl_coef: 0.0
    calibration_reward: {type: brier, weight: 1.0, specialists: [grounding, timeline]}
  effort_levels: {off: 0, low: 1024}
  opd: {mode: multi_teacher, estimator: sampled_token_clipped, r_max: 5.0, group_size: 1, cross_tokenizer: strict_top16}
```

---

## 3. Changes to the design of `m63_omni/agent/escalation.py`

The current design is: one logistic `p_fail` over 6 features, with Platt scaling; escalate if `p_fail·C_fail + gain > C_esc`; hard rules; labels y=1 when "the mid-tier failed"; `evaluate_policy` assumes `flagship_success` is a constant 1.0. Proposed changes, in priority order:

1. **Change the target from "M63 fails" to "escalation helps".**
   - Fit two calibrated heads on **paired** runs: `p_m63 = P(M63 succeeds | state)` and `p_flag = P(flagship succeeds | state)`.
   - Escalate if `(p_flag − p_m63)·V − C_esc − λ·latency > 0`, subject to the hard rules.
   - This removes the hand-set `expected_quality_gain`.
   - Evidence: target choice moves AUROC by more than 0.2 [S].
   - In `evaluate_policy`, replace the scalar `flagship_success` with a per-item array, and fail loudly if paired labels are missing.
2. **Decide per decision point, not per task.**
   - Add `EscalationContext.decision_point` ∈ {`pre_plan`, `pre_execute_risky`, `post_verify_fail`, `pre_finalize`}, plus `task_family`.
   - On escalation, hand the flagship the branch snapshot, trajectory and verifier logs so it **continues** the task. Runtime copy-on-write branches already support this.
   - Evidence: step-level beats query-level at matched cloud rate [P, small scale].
3. **New features**, keeping the closed-world `FEATURE_NAMES` validation:
   - `self_p_fail`: the probability from an `<|esc|>` probe token appended after an action proposal. It reuses the KV cache and a copy of the recurrent state, so there is no extra prefill (DeepSeek-V4 Quick Instruction [P]; Self-REF [S]). Train it with Brier loss in P5, or as RLCR-style confidence in P3.
   - `difficulty_prior`: a question-only, pre-generation estimate (family base rate + brief features). This is the required **control** signal [S].
   - `action_risk`: a destructive or irreversible operation tier taken from the control plane's tool metadata.
   - `budget_used_frac`: calls and repairs used versus `budget`.
   - `effort_level`: whether `low` thinking was already tried.
   - Keep `model_disagreement`, preferably as semantic disagreement across 2–4 samples rather than token log-probabilities (neg-logprob is below chance [S]).
   - Keep `lm_uncertainty` (the hedge regex) only if it survives the ablation report.
4. **Threshold by conformal risk control, per family.**
   - Keep Platt or isotonic scaling to produce probabilities.
   - Choose each family's threshold so that `P(unescalated failure) ≤ α_family` holds with a finite-sample bound on a held-out split (Mondrian split-conformal) [S, Conformal Cascade; conformal risk control].
   - Store `α` and the per-family thresholds in `EscalationPolicy` so that they are versioned with the fingerprint.
5. **Labels without selection bias.**
   - Production logs only reveal the flagship outcome when escalation happened.
   - Add a small randomised exploration rate (for example 2–5% of eligible non-hard-rule decisions; [D]) and an `exploration` flag in `EscalationDecision`.
   - Have `fit_policy` accept inverse-propensity weights through the existing `sample_weight` path.
6. **Evaluation report** (`RouterMetrics`): add
   - AUROC against both targets;
   - rows for question-only, random-at-matched-rate, always-escalate, never-escalate and oracle;
   - the cost–quality curve across thresholds;
   - per-family ECE and hard-task recall;
   - the risk–coverage curve.
   
   Report these per policy version, since rollbacks already exist.
7. **Keep the language model's flag as a feature, but make it trainable.** In P3, treat `escalation.required=true` as an action with reward `(p_flag_prior − 1[M63 would have succeeded])·V − C_esc`, using a per-family flagship prior. The flag then carries signal without having a veto. Monitor that RL does not learn to escalate as a way to avoid hard tasks: the cost term must be strictly positive.
8. **Keep the hard rules; add two.** `verifier_unavailable` (cannot verify, so do not act silently) and `budget_exhausted`.

---

## 4. What new evidence changes in IMPROVEMENTS.md

| IMPROVEMENTS §7 item | Status | New evidence |
|---|---|---|
| 1. "Cross-tokenizer distillation is off-policy only", so choose the tokenizer now | **Contradicted** | On-policy cross-tokenizer OPD works: 85.6–97.0% strict coverage, top-16 keeps ≥96% of the gain [P], BPM +3.7–6.6 points [P]. Downgrade to "prefer a match; ablate cross-tokenizer OPD". Note Qwen's vocabulary is now 248K [P]. |
| 2. OPD "~10× cheaper than RL [U]"; size OPD at ~10% of the RL budget | **Resolved, reframed** | Qwen3 Table 21: 1,800 vs 17,920 GPU-h, 74.4 vs 67.6 AIME'24, Qwen3-8B, math and code only [P]. OPD is now the **merge stage** (DeepSeek-V4, Kimi K3, GLM-5 [P]), not a side budget. Lightning OPD: 30 GPU-h and teacher consistency [P]. |
| 3. GSPO as default; "sequence-level ratios stabilise MoE without routing replay" | **Contradicted / outdated** | Qwen's own later study recommends token-level IS-corrected PG; routing replay + clipping are essential off-policy; R3 gives no gain on-policy [P]. GLM-5 uses GRPO+IcePop, DeepSeek GRPO+Keep Routing, MiniMax CISPO [P]. R3 paper: beats GSPO and TIS [P]. Make GSPO an ablation arm. |
| 3. R3 "when KL exceeds a threshold" | **Refined** | Use R2 at low off-policiness and R3 at high; async or partial rollouts count as high, so default R3 [P]. |
| 3. Dr.GRPO length normalisation | **Confirmed** | Length normalisation biases the objective [P]; also drop std normalisation [S]. |
| 3. FP32 LM head | **Confirmed and extended** | Ring-linear [P]. Add: FP32 recurrent state in the inference engine; FP32 A_log/decay through weight sync [S]; FP32 RMSNorm and residual; stable top-k; deterministic MoE reduction [P]. |
| 3. "No framework supports this architecture yet" | **Partly outdated** | NeMo RL validated Qwen3.5 GDN-MoE GRPO recipes [S]; slime FlashQLA GDN backend [S]; FlashKDA open-sourced [P]. Omni + KDA glue is still custom. |
| 4. Async RL, 2–3× | **Confirmed, add safeguards** | Kimi K3 partial rollouts; GLM-5 TITO, staleness drop, environment-failure filtering [P]; ESS-triggered resync [P]. |
| 6. "No hybrid thinking in v1" (Qwen split) | **Updated** | Qwen reunified with Qwen3.5 and Qwen4 (effort levels); DeepSeek-V4, Kimi K3 and GLM-5 are all single models with effort levels [P]. Recommend one checkpoint with `off`/`low`, with the flagship as the high tier. |
| 7. RouteLLM-style matrix-factorisation router | **Revised** | Simple baselines match complex routers [P]; step-level > query-level [P]; target = escalation helps [S]; conformal thresholds [S]. Keep the logistic router; change labels, decision points and thresholds (§3). |
| Serving: "NVFP4 experts after QAT later" | **Move earlier** | QAT from SFT onward, with rollouts in deployment precision (Kimi K3, DeepSeek-V4 [P]). |
| Blueprint: reward tied to terminal state + small cost penalty | **Extended** | Add process penalties and completion-time reward (MiniMax [P]), a rubric GRM with verbosity control (Kimi K3 [P]), render-grounded checks (GLM-5 [P]), an independent audit verifier (CATCH [P]), and a calibration reward (RLCR [P]). |

---

## 5. Open questions and what could not be verified

- **The Thinking Machines OPD blog figures** (9–30×, 50–100×, AIME 60→70%, personalisation results) could not be read because `thinkingmachines.ai` is blocked; marked [U]. The resolved cost ratio relies on Qwen3 Table 21 instead.
- **Qwen3 Table 21:** whether teacher-inference GPU-h are counted, the GPU type, and which teacher (32B or 235B) are all unstated in the report.
- **Kimi K2.5's RL algorithm** ("per-token regularization") was not read; K3 only cites it.
- **Qwen3.5 / Qwen3.6 / Qwen4 RL algorithms are unpublished.** The Qwen3.8-Next design report (2026-08) has no full text on the HF mirror. GSPO use by Qwen3.5-Omni is [S].
- **MiniMax M3:** no report found. The M2-series paper (2026-05) is the latest primary source.
- **Not indexed on HF, so only [S]:** Arctic-SWE KL numbers, "Cannot Forget, Cannot Stop", "Act or Escalate?", "Evaluating Escalation Signals" (AUROC numbers), and Conformal Cascade.
- **Scale limits.** Cross-tokenizer OPD is shown only at ≤9B students, on math, code and SWE. StepGate is 1.5B/7B on scripted tasks. RLCR is 7B and a 14B replication reportedly failed [S].
- **KDA-specific RL mismatch has not been measured publicly.** Kimi K3 reports no KDA rollout issues, but publishes no mismatch numbers. M63 must measure it in P0.
- **FP16 RL** has not been tested together with FP8 or FP4 QAT or with linear-attention recurrent state.
- **Rollout and RL cost for M63** (§2) is an extrapolation from a 30B-A3B math setup; agentic rollouts with render probes may be several times slower per step.
- **Licence and terms of potential teachers** (Qwen Apache-2.0 per model cards [P]; DeepSeek-V4, Kimi K3 and GLM-5 not checked) still need legal confirmation. IMPROVEMENTS item 8 is unchanged.

---

## 6. Sources

Dates are publication or version dates as shown. All results are author-reported unless noted.

**On-policy distillation**
- Qwen3 Technical Report, arXiv 2505.09388 (2025-05-14); PDF via https://raw.githubusercontent.com/QwenLM/Qwen3/main/Qwen3_Technical_Report.pdf. §4.5, Table 21 [P].
- Thinking Machines, "On-Policy Distillation", https://thinkingmachines.ai/blog/on-policy-distillation/ (2025-10-27). Not reachable [U/S].
- Lightning OPD, https://huggingface.co/papers/2604.13010 (2026-04-14) [P].
- Rethinking On-Policy Distillation: Phenomenology, Mechanism, and Recipe, https://huggingface.co/papers/2604.13016 (2026-04-15) [P].
- SWE-OPD: On-Policy Distillation for Agentic Coding, https://huggingface.co/papers/2611.21020 (2026-11-17) [P].
- Rethinking Cross-Tokenizer OPD: From Alignment Coverage to Supervision Reliability, https://huggingface.co/papers/2610.08448 (2026-10-07) [P].
- Cross-Tokenizer OPD via Byte-Prefix Marginalization, https://huggingface.co/papers/2607.22334 (2026-07-24) [P].
- SimCT, arXiv 2605.07711 (2026-05); Breaking the Tokenizer Barrier, arXiv 2606.09456 (2026-06) [S].
- Self-Distilled RLVR (RLSD), https://huggingface.co/papers/2604.03128 (2026-04-03) [P].
- Denser ≠ Better: Limits of On-Policy Self-Distillation, https://huggingface.co/papers/2607.01763 (2026-07-02) [P, abstract].

**Frontier lab reports**
- DeepSeek-V4, https://huggingface.co/papers/2606.19348 (2026-04-26). §5 [P].
- DeepSeek-V3.2, https://huggingface.co/papers/2512.02556 (2025-12-02). §3, Table 9 [P].
- Kimi K3: Open Frontier Intelligence, https://huggingface.co/papers/2607.24653 (2026-07-27); PDF via https://raw.githubusercontent.com/MoonshotAI/Kimi-K3/main/k3_tech_report.pdf. §4 [P].
- GLM-5: from Vibe Coding to Agentic Engineering, https://huggingface.co/papers/2602.15763 (2026-02). §3 [P].
- The MiniMax-M2 Series, https://huggingface.co/papers/2605.26494 (2026-05-26). §6–7 [P].
- MiniMax M2.5 news and Forge blog, https://www.minimax.io/news/minimax-m25 (2026) [S].
- Qwen3.5-35B-A3B model card, https://huggingface.co/Qwen/Qwen3.5-35B-A3B (2026-03 / 2026-11) [P].
- Qwen4-35B-A3B model card, https://huggingface.co/Qwen/Qwen4-35B-A3B (2026-12-07) [P].
- Qwen3.8-Next design report, https://huggingface.co/papers/2608.30320 (2026-08-31). Abstract only [P].

**RL algorithms and training–inference mismatch**
- Stabilizing RL with LLMs: Formulation and Practices (Qwen), https://huggingface.co/papers/2512.01374 (2025-12, v3) [P].
- Group Sequence Policy Optimization, https://huggingface.co/papers/2507.18071 (2025-07) [P].
- Stabilizing MoE RL by Aligning Training and Inference Routers (R3), https://huggingface.co/papers/2510.11370 (2025-10) [P].
- Defeating the Training-Inference Mismatch via FP16, https://huggingface.co/papers/2510.26788 (2025-10-31) [P].
- Every Attention Matters (Ring-linear), https://huggingface.co/papers/2510.19338 (2025-10-22). §5.2 [P].
- On the Origin and Evolution of Training-Inference Mismatch (DLC), https://huggingface.co/papers/2610.40945 (2026-11-02) [P].
- Sampler Replay, https://huggingface.co/papers/2611.41862 (2026-12-01) [P].
- MIPU: Monotonic Inference Policy Improvement, https://huggingface.co/papers/2606.29526 (2026-06) [P, abstract].
- Arctic-SWE, https://arxiv.org/abs/2610.24914 (2026-10) [S].
- Cannot Forget, Cannot Stop: Rounding to Nearest Stalls the Recurrent State of Hybrid Reasoning Models, https://arxiv.org/abs/2612.29580 (2026-12) [S].
- NeMo RL Qwen3.5 guide, https://docs.nvidia.com/nemo/rl/latest/guides/models/qwen/qwen3-5.html; slime releases, https://github.com/THUDM/slime/releases [S].

**Rewards and reward hacking**
- Rubrics as Rewards, https://huggingface.co/papers/2507.17746 (2025-07; v2 2025-10) [P].
- What Does Multi-Turn RL Really Improve in LLM Agents?, https://huggingface.co/papers/2611.06483 (2026-11-05) [P].
- CATCH: Controllable Analysis Testbed for Reward Hacking in Coding RL, https://huggingface.co/papers/2609.39533 (2026-10-05) [P].

**Calibration**
- Beyond Binary Rewards (RLCR), https://huggingface.co/papers/2507.16806 (2025-07; ICLR 2026) [P].
- DCPO: Decoupling Reasoning and Confidence, https://huggingface.co/papers/2603.09117 (2026-03-11) [P, abstract].
- Uncalibrated Reasoning: GRPO Induces Overconfidence, arXiv 2508.11800 (2025-08) [S].
- Act or Escalate?, https://arxiv.org/abs/2604.08588 (2026-03) [S].

**Escalation and routing**
- StepGate: Do I Need the Cloud?, https://huggingface.co/papers/2610.07816 (2026-10-07) [P].
- LLMRouterBench, https://huggingface.co/papers/2601.07206 (2026-01-12) [P].
- Evaluating Escalation Signals for LLM Routing, https://arxiv.org/abs/2610.07354 (2026-10) [S].
- Learning to Route LLMs with Confidence Tokens (Self-REF), arXiv 2410.13284 (ICML 2025) [S].
- Conformal Cascade, arXiv 2607.25018 (2026-07) [S]; conformal risk control for LLM cascades, arXiv 2603.14623 (2026-03) [S].
- Arch-Router, https://huggingface.co/papers/2506.16655 (2025-06) [S, title and abstract only].

**Repository files consulted (read-only):** `docs/IMPROVEMENTS.md` §7 and §11; `docs/blueprint.md` §9–10; `m63_omni/agent/escalation.py`; `m63_omni/model/{gdn,kda,moe}.py`; `m63_omni/runtime/capacity.py`; `configs/{full,recommended,serving}.yaml`.
