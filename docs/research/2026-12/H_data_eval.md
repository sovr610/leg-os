# Track H: pretraining data, synthetic data, mixture search, small-scale evaluation, tokenizer

Research date: 2026-12-25. Scope: text/code/math pretraining data for M63-Omni, synthetic and
mid-training data, mixture optimisation, how to evaluate the proxy tournament
(`m63_omni/train/tournament.py`), multilingual share, and the tokenizer/teacher choice.
This report adds to `docs/DATASETS.md` (data survey) and `docs/IMPROVEMENTS.md` (2026-11-01 review);
it does not repeat their dataset tables except where a number changed.

Tags: **[P]** read in the primary source (paper full text, abstract, model/dataset card or config);
**[S]** search snippet or secondary source only; **[U]** unverified or conflicting; **[D]** my own
derivation from cited numbers. Unless stated, results are author-reported, not independent.
"5xC" means five times the Chinchilla token budget (~100 tokens per parameter).

---

## 0. Summary in one paragraph

The largest gains available from this track are in **how M63 decides**, not in new corpora. The
tournament currently ranks candidates by one held-out LM loss with an 8-batch bootstrap and a
single seed; 2025–2026 evidence says decisions at proxy scale should use **bits-per-byte (BPB) on
gold answers of capability-specific tasks**, with noise measured from **last-k checkpoints and
seeds**, compared only **at the end of the decay**, on proxies that keep the **target's MoE
activation ratio** (M63's 1.3B proxy uses 2/16 experts; the target uses 2/64). Mixture search can
be much cheaper than planned (Olmix: 30M-parameter proxies at 5xC rank mixtures with Spearman
0.896 against 1B targets), but no study has validated transfer to a 5B-active multimodal MoE, so
keep a 1B-active confirmation. Synthetic rephrasing is cheap when done right (structured formats
with a **1–2B generator**, ~30 H100-hours per billion output tokens), which cuts the rephrasing
cost estimate in IMPROVEMENTS.md by roughly an order of magnitude. Cross-tokenizer on-policy
distillation became workable in 2026, so a teacher-matched tokenizer is no longer mandatory, but an
unusually good match now exists: the **Qwen3.5/3.6/3.8 tokenizer (248,320 entries)**, shared by
Apache-2.0 teachers whose architecture is nearly the same as M63's (hidden 4096, 3:1 Gated
DeltaNet : gated attention, MoE, MTP).

---

## 1. Top findings, ranked by expected impact on M63

### 1.1 Replace the tournament's single LM-loss score with capability BPB, SNR-aware tolerances and end-of-decay comparison — ADOPT

**Evidence**

- *DataDecide* (AI2, ICML 2025, arXiv 2504.11393, Apr 2025) [P]: 1,050 models, 25 corpora, 14 sizes
  (4M–1B), 3 seeds, all at 100 tokens/parameter. Ranking corpora with a single small scale
  (150M) predicts the 1B winner in **~80% of pairwise comparisons**; **none of 8 scaling-law
  methods beat single-scale ranking** on the compute/decision-accuracy frontier. Continuous
  likelihood metrics make MMLU, ARC, HellaSwag, MBPP and HumanEval **>80% predictable at 1B with
  0.01% of the compute**. Seed-to-seed standard deviation at 1B is **up to 2 accuracy points** on
  most tasks. Some tasks (SocialIQA) are hard to predict at any scale.
- *Signal and Noise* (AI2, arXiv 2508.13144, Aug 2025) [P]: 465 models, 30 benchmarks, 60M–32B.
  Signal-to-noise ratio (SNR, spread across models ÷ checkpoint-to-checkpoint noise) correlates
  with decision accuracy (**R = 0.791**); signal or noise alone does not. Switching the metric from
  accuracy to **BPB** raises decision accuracy (small models predicting 1B rankings) from
  **46 → 76.7 (GSM8K), 51 → 90 (Minerva MATH), 74.3 → 95.7 (HumanEval), 68.3 → 95.3 (MBPP),
  89 → 92 (MMLU), 55 → 80 (SocialIQA)**. Averaging the final checkpoints lifts the 30-task decision
  accuracy by **+2.4 points**; an SNR-selected **16-subtask MMLU subset beats full MMLU by +2.6
  points**. Larger benchmarks are not automatically better.
- *Olmo 3 / OlmoBaseEval* (AI2, arXiv 2512.13961, Dec 2025) [P]: tasks are clustered by how they
  rank 70 external models; a **"Base Easy" BPB suite** is used for decisions below ~1B parameters
  (their largest ablation scale is 1B parameters × 100B tokens) and a "Base Main" suite for the
  real run; noisy tasks are removed (BoolQ oscillates between majority and minority class) or kept
  out of the average (CruxEval); 1K-item subsets were replaced by full sets after SNR analysis;
  4 held-out benchmarks guard against overfitting the development suite; a **masked perplexity**
  metric on WildChat/UltraChat tracks chat-style data during pretraining.
- *Fantastic Pretraining Optimizers* (Stanford/Marin, arXiv 2509.02046, Sep 2025) [P]: across
  0.1–1.2B models and 1–8× Chinchilla, **rankings between optimizers flip during training because
  of learning-rate decay**; comparisons must be made at the end of training. Matrix-optimizer
  speed-ups shrink from 1.4× (0.1B) to 1.1× (1.2B).
- *OLMES* (AI2, arXiv 2406.08446) [P, abstract]: small base models need the cloze formulation of
  multiple-choice questions; the lettered multiple-choice format only works for larger models.

**What M63 does now** (read in `m63_omni/train/tournament.py`): every candidate trains with one
seed; `eval_loss` is mean token cross-entropy over `eval_batches=8` held-out batches (by default
from `synthetic_batch`); the dominance tolerance is the median bootstrap half-width over those 8
batches, which measures evaluation-sampling noise only, not seed, data-order or checkpoint noise.
Per-token loss also cannot compare candidates with different vocabularies (the runner refuses
them).

**Change**

1. Add a `bits_per_byte` metric (loss × tokens ÷ (bytes × ln 2)) to `eval/harness.py` and report it
   per domain: web, code, math, multilingual (per language), chat, tool/structured output. This
   also lets a tokenizer tournament run (relax the shared-vocabulary check when the metric is BPB).
2. Build an **M63 Base-Easy suite** of BPB-on-gold-answer tasks: OlmoBaseEval-Easy-style knowledge,
   math and code items; **gold `m63.actions/v1` envelopes** for held-out synthetic timeline tasks;
   gold BFCL / When2Call answers (evaluation only); gold IFEval-style constrained responses; and
   masked perplexity on chat. At proxy scale, generative accuracy on IFEval/BFCL sits near the floor,
   so the IFEval/BFCL **parity gate should use BPB on gold responses in the tournament** and keep
   accuracy-based gates for the pilot and the full run.
3. Estimate noise per metric from the **last 5–10 checkpoints in the final 10% of the decay**, and
   from a **second seed for the top 3 candidates and for any pair closer than 2σ**. Set the
   dominance tolerance to the largest of bootstrap CI, checkpoint σ and seed σ. Drop or
   down-weight metrics whose SNR is low at proxy scale.
4. Compare candidates **only at the end of a completed decay** (WSD with a short decay is fine),
   never at intermediate checkpoints.
5. Keep the systems axes (TPOT, KV bytes, recurrent bytes) and add **synthetic in-context recall**
   (multi-query associative recall, multi-key needle) accuracy; these give signal at small scale
   for hybrid/linear-attention variants, unlike RULER-level long-context tasks.

**Expected effect / cost / risk.** Higher probability that proxy winners are pilot winners (the
literature moves decision accuracy from ~50–75% to ~90% on math/code when switching to BPB).
Cost: one engineering week for BPB and the suite, ~10–20% more proxy compute for checkpoint
evaluation and second seeds. Risk: BPB on gold answers rewards likelihood, not instruction
following; keep generative gates at pilot scale.

### 1.2 Make proxies faithful to the target MoE and set minimum scales — ADOPT

**Evidence**

- *Hyperparameter Scaling Laws Across MoE Sparsity* (Ant Group Ling team, arXiv 2609.08690,
  Sep 2026) [P, abstract]: 1,800 runs up to 6B total parameters, ~20T tokens. **Optimal learning
  rate and batch size depend on the activation ratio A**, not on total or active parameter count
  alone; A enters both laws as a multiplicative power-law factor; predictions held for a 12B,
  A = 1/64 MoE.
- *Scaling Laws for Multimodal Data Mixtures* (EPFL/ETH/Mila/UW, arXiv 2610.14423, Nov 2026) [P]
  cite Wan et al. that in MoEs varying d_model is rank-preserving, and fix the expert count/top-k
  while scaling width.
- *Olmix* (AI2/Stanford, arXiv 2602.12237, Feb 2026) [P]: for **mixture** decisions measured by BPB,
  proxies of **≥15M parameters reach Spearman > 0.89** against 1B targets on the same mixtures;
  **1M proxies degrade (0.73)**; their default is **30M parameters × 3B tokens (5xC), Spearman 0.896**.
- DataDecide [P]: for corpus decisions measured by accuracy, **150M at 100 tokens/parameter**
  gives ~80% decision accuracy against 1B.

**M63 gap.** `configs/full.yaml`: 64 routed experts, top-2 (A = 1/32). `configs/proxy_1b3.yaml`:
16 routed, top-2 (A = 1/8). `configs/proxy_300m.yaml`: 8 routed, top-2 (A = 1/4). The proxies
are therefore in a different hyperparameter regime from the target, and architecture variants
such as `top1`, `top4` and `no_shared_expert` are judged at the wrong sparsity.

**Change.** Keep 64 routed experts top-2 (plus the shared expert) in every proxy and shrink width
and `expert_hidden` instead; or, if memory forbids, fit LR and batch with the Ling law at the proxy's
A. Minimum scales [D, from the cited evidence]:

| Decision | Proxy | Tokens | Metric | Confirm at |
|---|---|---|---|---|
| Data source / filter / rephrase on-off | ≥150M active (or 30M for BPB-only screens) | 5xC (~100 tokens/param) | domain + task BPB | 1B-active, ≥50B tokens |
| Mixture weights (swarm) | 30–60M, same sparsity as target | 3–6B each | per-task BPB, log-linear regression | top 3 mixes at 1B-active |
| Architecture variants (current tournament) | `proxy_1b3` (~0.23B active) | ≥20B (≈100/active param) | Base-Easy BPB + recall + systems | pilot |
| Stage B (mid-training) sources | stable-phase checkpoint of proxy/pilot | 5B target + 5B web vs 10B web | Base-Main + BPB | 100B integration run |

Cost [D]: a 0.23B-active proxy at 23B tokens is ~3.2e19 FLOPs ≈ 22 H100-hours at 400 TFLOP/s
effective (double it for MoE inefficiency); a 30M × 3B swarm member is ~0.4 H100-hours. A 15-variant
tournament with second seeds for finalists is ~1–1.5K H100-hours; a 63-run swarm is under 100.

### 1.3 Mixture search: use the Olmix recipe, expect cheaper swarms, but distrust transfer to the 5B-active multimodal MoE — ADOPT with a confirmation run

**Evidence**

- *Olmix* [P]: recipe used for Olmo 3. **Swarm size K ≥ 3(m+1)** for m domains (sample complexity
  is linear in m, contradicting earlier quadratic assumptions); **log-linear regression per task**
  (different regressors win at different swarm sizes, which explains disagreement in earlier
  papers); Dirichlet swarm around the natural distribution (weak priors do worse: BPB 0.797 vs
  0.765); **repetition constraints inside the optimisation** (unconstrained optima over-repeat small
  domains); **mixture reuse** when domains change: 95% of full recomputation's gain with 74% fewer
  runs; best mix is **3.05× more data-efficient than the natural distribution** (1B, 100B tokens,
  64 domains; +11.6% over natural).
- *RegMix* (Sea AI Lab, arXiv 2407.01492) [P, abstract]: 512 proxies (stated 1M; Olmix notes the code
  is closer to 15M) for 1B tokens picked the best of 64 candidate mixes at 1B × 25B tokens and beat
  human selection up to 7B × 100B; web corpora correlated with downstream more than Wikipedia.
- *Aioli* (Stanford/NYU, arXiv 2411.05735, ICLR 2025) [P, abstract]: **no existing mixing method
  consistently beat stratified sampling** on average test perplexity across 6 datasets, because each
  method's implicit "mixing law" parameters are mis-set.
- *Scaling Laws for Optimal Data Mixtures* (Apple, arXiv 2507.09404, rev. Oct 2025) [P, abstract]:
  mixture laws fitted below 1B predicted the optimal mixture at 8B for LLMs, native multimodal and
  vision models.
- *Data Mixing Can Induce Phase Transitions* (Tsinghua, arXiv 2505.18091, rev. Aug 2026) [P, abstract]:
  for knowledge-dense data mixed into web data, below a **critical mixing ratio the model memorises
  almost nothing**, and the critical ratio follows a power law in model size, so "a good recipe for
  large models may not be optimal for small models".
- *CLIMB* (NVIDIA, arXiv 2504.13161) [P, abstract]: cluster-then-search; a 1B model on 400B
  ClimbMix tokens beats Llama-3.2-1B by 2.0%.
- *Scaling Laws for Multimodal Data Mixtures* [P]: 268 MoE runs (457M–8.3B total, up to 150B tokens,
  ~300K GH200-hours). **Repeating vision or audio beyond ~2× gives negligible benefit**; audio is
  model-heavy (N_opt ∝ C^0.62); text and vision interfere (v ≈ −0.56), driven mainly by image
  *generation* (for image **understanding**, text→vision transfer is **+0.40**); **vision strongly
  interferes with audio (−0.795)**; audio is roughly inert for text. 8 of 9 held-out modality
  losses were predicted within 2.6%.
- *Scaling Laws for Mixture Pretraining Under Data Constraints* (arXiv 2605.12715, May 2026) [P,
  abstract]: >2,000 runs (small models, e.g. 143M–539M); in mixtures, **scarce target corpora can be
  reused 15–20×**, far beyond single-source tolerance (~4 epochs).

**M63 implications**

- Domains: split text by source × topic (WebOrganizer-style, as in Olmo 3's 24 topics × 20 quality
  tiers), plus code, math, multilingual, chat/tool, timeline-edit. With m ≈ 20–30 domains,
  K ≈ 63–93 proxies.
- Optimise per-task BPB including the **orchestrator tasks** (action envelopes, tool calls) so the
  swarm does not starve them; the phase-transition result says to put a floor on small,
  knowledge-dense or skill-dense domains rather than trust a 30M proxy that "ignores" them.
- Run a stratified-sampling baseline arm (Aioli) and confirm the top 3 mixes plus stratified at
  1B-active.
- Multimodal: cap image and video repetition at ~2 epochs (DATASETS.md assumes 2–4 for images);
  schedule audio away from vision-heavy batches or test whether the 3:1 hybrid MoE shows the same
  vision→audio interference (ablate in the media tournament).
- Scarce edit/tool/timeline sources may be repeated well beyond 4× inside the mixture; encode the
  cap per source in Olmix's constraint (start at 8–10×, ablate 4/10/20).

### 1.4 Synthetic rephrasing: structured formats, small generators, 10–20% share — ADOPT format choice, keep the 0/15/30% ablation

**Evidence**

- *FinePhrase* (Hugging Face, arXiv 2604.13977, Apr 2026) [P]: >1T generated tokens of ablations at
  1.2B × 21B tokens. Prompt format dominates; **structured pedagogical formats (math, table, FAQ,
  tutorial) beat DCLM by +0.5 to +1.5 macro points**; of Nemotron-CC's five prompts only *Diverse QA
  Pairs* beats DCLM (14.58 vs 13.77); *Extract Knowledge* and *Knowledge List* are worse. **Generator
  size beyond ~1B gives no gain** (Gemma-3 1B 15.31 vs 27B 14.76), except for complex multi-step
  prompts (REWIRE's guided rewrite needed 4B). *Template collapse*: a very consistent generator
  (Qwen3 1.7B) produced worse data than a messier one (SmolLM2 1.7B). Synthetic data hurts HellaSwag
  and PIQA; web mix-in restores them; source quality matters little when the mix-in is high quality.
  **Cost: SmolLM2-1.7B with suffix speculative decoding ran at ~9,200 output tokens/s per H100;
  486B tokens took ~14,700 H100-hours (≈30 H100-hours per billion tokens), ~30× cheaper per token
  than REWIRE (Llama-3.3-70B).** Caveat: small scale (1.2B, 21B tokens; macro scores 13–17).
- *Olmo 3* [P]: in 10B microanneals, **only Nemotron-CC "diverse QA pairs" beat natural top-5% web;
  "distill", "extract knowledge", "knowledge list" and "wrap medium" did worse**; rewriting curated
  math (SwallowMath-style, regenerated with Qwen3 as "CraneMath") lifted MATH +18.5 and GSM8K +27.4
  over the pre-anneal baseline.
- *BeyondWeb* (DatologyAI, arXiv 2508.10975, Aug 2025) [P]: up to **7.7× faster than RedPajama and
  2.7× faster than Nemotron-Synth** at 8B × 180B tokens (+2.6 points over Nemotron-Synth); **rephraser
  gains diminish beyond 3B**; diversity of strategies matters when scaling to trillions. Caveats: weak
  baseline (RedPajama), dataset not released.
- *Kimi K2* (arXiv 2507.20534, Jul 2025) [P]: on wiki text, SimpleQA **23.76** (raw, 10 epochs) →
  **27.39** (1 rephrasing, 10 epochs) → **28.94** (10 rephrasings, 1 epoch); each corpus rephrased at
  most twice in production; math rewritten in "learning-note" style.
- *Nemotron 3 Nano* (NVIDIA, arXiv 2512.20848, Dec 2025) [P]: rephrased the medium-high bucket of 110
  Common Crawl snapshots with **Qwen3-30B-A3B → 2.1T new tokens**; translated 9 languages to English
  then quality-filtered (an extra LLM filter later removed 10.6% of tokens that classifiers had
  wrongly scored high); Python code rephrased (SGCR/SCOR prompts) and transpiled Python→C++, which
  improved C++ generation.
- Limits: a Pythia study (independent small group, arXiv 2510.05133, Oct 2025) [P, abstract] finds
  stable performance **up to ~20% synthetic, faster degradation beyond 30%**, larger models more robust;
  *Rethinking Pre-pretraining* (UCL/Cohere/MIT, arXiv 2610.40051, Oct 2026) [P, abstract]: synthetic
  "pre-pretraining" never beat natural text under matched compute (881M × 50B); *Thinking-augmented
  pretraining* (Microsoft, arXiv 2509.20186) [P, abstract] reports ~3× data efficiency up to 100B
  tokens; *SYNTH* (Pleias, Nov 2025) [P card] shows fully synthetic training works only for <350M
  models so far.

**M63 change**

- Generator: a **1–2B permissive model** (SmolLM2-1.7B or Gemma-3-1B under Apache-2.0 / Gemma
  terms; check flow-down) for FAQ/table/math/tutorial/QA formats; a 4–8B model only for complex
  rewrites (code rewriting, reasoning-trace synthesis).
- Share: rephrased text at **10–20% of text positions**, mixed with top-quality natural web; keep
  0/15/30% in the tournament but drop the generator-size dimension.
- Cost [D]: 15–30% of the supply-capped 3.76T text positions is 0.56–1.13T synthetic tokens →
  **~17–34K H100-hours at FinePhrase efficiency**, versus ~0.5–1M H100-hours at REWIRE efficiency.
- Orchestrator-specific: rephrase tool documentation, API references and editing tutorials into
  FAQ/table/tutorial formats; keep generated tool-call trajectories for Stage B and SFT, not Stage A
  (see 1.5).
- Watch for template collapse: sample temperature 1.0, several prompt families, measure n-gram
  diversity of outputs before training.

### 1.5 Stage B (mid-training/decay) recipe — ADOPT the microanneal protocol and the special-token lesson

**Evidence**

- *Olmo 3 Dolmino* [P]: 100B-token mid-training mix; a distributed loop of **microanneals (5B target
  + 5B web, compared with a 10B web-only anneal)** plus 5 rounds of **100B integration tests**, each
  followed by quick SFT. Final mix: web/PDF continuity data (~22.5% high-quality CC, 5% STEM crawl,
  5% PDFs), synthetic math (TinyMATH: MATH +13.2; CraneMath: MATH +18.5), code (Stack-Edu with 50%
  FIM; CraneCode), QA (Reddit-to-Flashcards, Wiki-to-RCQA, Nemotron diverse QA), Tulu 3 SFT and Flan
  (5%), thinking traces (meta-reasoning: Minerva Math +14, HumanEval +14, MBPP +20 in microanneals).
  **Including instruction/thinking data improved every base metric** in 100B integration tests.
  Domain skews trade off sharply (math/code-heavy mix: math 60.8 vs 57.3 but MC_NonSTEM 69.6 vs 77.4).
  **Chat special tokens unseen in pretraining but introduced in mid-training made the base model
  emit them, collapsing GSM8K 49.4 → 0**; plain-text chat formatting did not (46.0). Decontamination
  (`decon`) was applied to mid-training data, where memorisation is strongest.
- *Nemotron 3 Nano* [P]: 25T tokens, **phase 2 (high quality) for the last 6% (1.5T)**, WSD decay over
  the last 20%; SFT-style code/math/STEM data inside pretraining; STEM reasoning QA (RQA) of **31.7B
  tokens** from Qwen3-235B-Thinking on Essential-Web STEM seeds; long-context phase of 121B tokens with
  a 512K/4K length mix to protect short-context scores.
- *Front-Loading Reasoning* (NVIDIA/CMU, arXiv 2510.03264) [P]: 8B hybrid Mamba trained 1T tokens;
  reasoning data in pretraining gives a **+19% average lead after SFT/RL** that SFT cannot recover;
  pretraining benefits from **diversity**, SFT from **quality**; naive SFT scaling hurt math by −5%.
- *SmolLM3* (Hugging Face blog, Jul 2025) [S]: 11.2T tokens in 3 stages; decay stage upsamples math
  and code and adds reasoning data; separate ~140B-token reasoning mid-training. Stage boundaries and
  shares conflict between sources [U].

**M63 change (Stage B in `data.mixture.STAGES`)**

1. Adopt the microanneal + integration-test loop on proxy or pilot checkpoints.
2. Front-load **diverse** tool-use and planning traces (timeline edits, tool calls, escalations) as
   plain text in late Stage A and Stage B; keep the highest-quality, verifier-checked trajectories
   for SFT.
3. Decide the special-token policy now: either (a) put the 256 M63 special tokens (roles, tool,
   timestamp, `<|media|>`) into pretraining data from Stage A at a low rate, so they are not new in
   Stage B, or (b) keep them out until SFT and format Stage B tool data with plain-text delimiters.
   M63 needs (a) because the action envelope and media placeholders are part of every multimodal
   sample; ensure base-model evaluation parsers tolerate the tokens.
4. Run `m63_omni/data/decontam.py` on Stage B/C/D sources against the eval suite, including the
   gold action-envelope tasks.

### 1.6 Tokenizer: teacher matching is now optional, but the Qwen3.5-family tokenizer is a strong default — ABLATE (BPB-normalised tokenizer tournament), decide before the pilot

**Evidence**

- Cross-tokenizer on-policy distillation (OPD) in 2026:
  - *Rethinking Cross-Tokenizer OPD* (Alibaba Cloud, arXiv 2610.08448, Oct 2026) [P]: across three
    heterogeneous pairs (e.g. Qwen2.5-7B → Llama-3.2-3B) on math and code, **strict 1:1 aligned
    positions cover 85.6–97.0% of student tokens** despite 39–65% static vocabulary overlap; reverse
    KL on a **student-selected top-16 shared-vocabulary subset keeps ≥96% of full shared-vocabulary
    OPD's gain** and beats the tested cross-tokenizer baselines; adding span supervision on
    misaligned groups lowered accuracy in all 18 settings.
  - *Byte-Prefix Marginalization* (Kuaishou/UCAS, arXiv 2607.22334, Jul 2026) [P, abstract]:
    mass-preserving byte-space mapping; **+3.7–6.6 avg@8 points** over the strongest cross-tokenizer
    baselines with Qwen3-32B, GLM-Z1-9B and MiniMax-M2.7 teachers.
  - *Breaking the Tokenizer Barrier* (HKUST-GZ/Tencent, arXiv 2606.09456, Aug 2026) [P, abstract]:
    cross-tokenizer OPD is more compute-efficient than SFT on teacher outputs.
  - None of these compare cross-tokenizer OPD with same-tokenizer OPD on the same teacher [U].
- Open teacher tokenizers (configs and cards read on Hugging Face, Dec 2026) [P]:

| Family (teacher examples) | Vocab | License of the named teachers | Notes |
|---|---:|---|---|
| Qwen3.5 / 3.6 / 3.8 (Qwen3.5-397B-A17B, Qwen3.5-35B-A3B, Qwen3.6-35B-A3B, Qwen3.8-27B) | 248,320 (padded) | **Apache-2.0** | 397B-A17B: hidden 4096, 15 × (3 GDN + 1 gated attention), 512 experts 10+1 shared, MTP; native image/video; 201 languages [P card]; 10–60% encoding-efficiency gain over Qwen3's ~151K vocab [S, vendor]. Qwen3.8-Flash-Next uses "qwen-community-1.0" and Qwen3.8-2.4T-A95B "qwen3.8-max" licenses, so not every family member is Apache. |
| DeepSeek V4 / V4.1 (V4-Pro-0813, V4.1-Flash) | 129,280 | **MIT** | Same size class as M63's 131,072; tokenizer is zh/en-centric [U for other languages]. |
| gpt-oss (20B, 120B) | 201,088 (o200k_harmony) | Apache-2.0 | Older and weaker teacher by Dec 2026. |
| Gemma 4 (31B, 12B, E4B) | 262,144 | **Apache-2.0** (card, 2026) | Multimodal; tied embeddings. |
| Kimi K3 / K3.1 | — | custom "kimi-k3" | Check terms. |
| GLM-5.4 | — | "other" | Check terms. |

- *SuperBPE* (UW/NVIDIA/AI2, arXiv 2503.13423) [P, abstract]: superword merges in a second BPE stage;
  at 8B with fixed vocabulary (200K) and compute, **+4.0% average over 30 tasks (+8.2 MMLU)** and
  **27% less inference compute**; up to 33% fewer tokens. Cross-lingual study (arXiv 2510.21909) [P,
  abstract]: superword tokenizers reduce token premiums across languages.
- *Scaling laws with vocabulary* (arXiv 2407.13623) [P, abstract]: optimal vocabulary grows with
  compute (e.g. ≥216K predicted for Llama-2-70B).

**M63 trade-offs [D]**

- 248,320 × 4096 tied embedding ≈ **1.02B parameters** (vs 0.54B at 131K); LM-head forward cost
  **2.03 vs 1.07 GFLOP/token**, roughly +9–10% of a 5B-active forward pass, partly offset by 10–25%
  fewer tokens on multilingual and technical text [S]. Decode reads ~0.5 GB more (FP8) per step at
  batch 1.
- Matching the Qwen3.5 tokenizer gives same-tokenizer OPD and logit KD from Apache-2.0 teachers that
  are architecturally almost identical to M63, including **multimodal teachers** (image/video) for
  Stage-D/SFT distillation. SuperBPE gives a better tokenizer but forfeits teacher matching.
- DeepSeek's 129K keeps embedding cost unchanged and has MIT-licensed teachers, but weaker coverage
  outside zh/en is likely [U].

**Recommendation.** Run a tokenizer tournament **before** the architecture tournament (the
architecture tournament requires a fixed vocabulary): candidates (a) M63's own 131K byte-BPE trained
on the M63 mixture with the 256 specials, (b) own 131K SuperBPE, (c) Qwen3.5 248K plus M63 specials
in reserved IDs, (d) DeepSeek V4 129K. Score by Base-Easy **BPB** (vocabulary-insensitive), fertility
on the product languages, tokens per timeline/action JSON, and LM-head cost. Default if (c) is within
noise of the best on BPB: **adopt (c)**, because it unlocks same-tokenizer OPD from Apache-2.0
multimodal teachers. Keep cross-tokenizer strict-alignment OPD as the fallback for any other teacher.

### 1.7 Multilingual share and curse of multilinguality — ABLATE a lower, curated share

**Evidence**

- *ATLAS* (Google/MIT/Stanford, arXiv 2510.22037, Oct 2025) [P]: 774 runs, 10M–8B, 400+ training
  languages, 48 evaluation languages. Curse-of-multilinguality law with capacity exponent **φ = 0.11**
  and data exponent **ψ = −0.04** (mild capacity cost, positive transfer). **Serving 4× more languages
  at equal loss needs ~1.4× parameters and ~2.74× total tokens** (32% fewer tokens per language);
  compute grows ~r^0.97 for r× languages. A 38×38 transfer matrix is released. Dense models with a 64K
  SentencePiece vocabulary.
- *ÜberWeb* (DatologyAI, arXiv 2602.15210, Feb 2026) [P, abstract]: across 13 languages, regressions
  attributed to multilinguality are mostly **data-quality problems**; curating English improves
  non-English in 12 of 13 languages (+3.9% relative); bespoke per-language curation gives up to
  +16.9%; **curated multilingual allocations under 8% of tokens** remain effective; 3B/8B models on
  1T tokens match strong baselines with 4–10× fewer FLOPs.
- *Nemotron 3 Nano* [P]: 19 pretraining languages; English translations of 9-language web data as
  extra high-quality English tokens; post-training translated into 5 languages.

**M63 change.** DATASETS.md proposes ~15% multilingual. For a 5B-active model whose product needs
briefs, captions and subtitles in a bounded set of languages, ablate **8% vs 15%**, with the 8% arm
built from **per-language quality-filtered** FineWeb2/FinePDFs/HPLT for the top ~20 product
languages plus a long tail at low weight, and translated briefs/captions as synthetic task data.
Report per-language BPB (vocabulary-insensitive) in the tournament. The tokenizer choice (1.6)
interacts: a 248K multilingual vocabulary lowers the token premium for non-Latin scripts.

### 1.8 New or updated corpora since mid-2025 (additions to DATASETS.md)

| Corpus (date) | Size | License / terms | Measured value | Verdict for M63 |
|---|---|---|---|---|
| **Atlantic-CC v1.0** (Marin/Stanford with Common Crawl, Dec 2026) [P card, abstract] | **17.1T tokens**, 9.95B docs after global dedup, 2013–2026 crawls; decontaminated split kept separate; DCLM-pool-scale subsets (400M-1x … 7B-2x) | Common Crawl terms of use (no ODC-By layer) | LLM "generative curation" yields **13.5× DCLM's and 1.3× Nemotron-CC's tokens** on the same pool; distilled cascade lowers best bpb **5.3–9.1%** at 1B/2.9B (bpb only in the abstract) | **Review → likely core web backbone** (largest fresh, deduplicated English-centric pool; 2026 cutoff). Run a corpus-level proxy comparison vs FineWeb-Edu/DCLM on Base-Easy. |
| **The Stack v3** (Hugging Face, v3.1 Dec 2026) [P card] | **~3.6T tokens** train subset (v3.1 removed leaked duplicates: 4.9T → 3.6T), 713 languages, repo-grouped, GitHub Aug 2025 | ODC-By + per-file detected licenses; opt-out honoured per patch release | — | Core: permissive-tagged files only (DATASETS.md's ~4.9T [U] should read 3.6T). |
| **FinePhrase** (Hugging Face, Mar 2026) [P card/paper] | 486B tokens (FAQ/math/table/tutorial) | ODC-By; generated by SmolLM2-1.7B (Apache-2.0) from FineWeb-Edu | +3.4 macro over DCLM at 1.2B×21B | **Core synthetic** (cheapest permissive rephrase source); also a recipe to rerun on M63's own pools. |
| **Dolma 3.5 pool** (AI2, Jul 2026) [P card] | ~10T tokens; olmOCR-2 re-OCR of PDFs (olmOCR-bench 82.4 vs 68.4), S2ORC-style academic PDFs, FinePDFs English, Stack v2, Swallow code/math, Common Pile subsets | ODC-By | — | Review (replaces Dolma 3 pool entry). |
| **Nemotron-CC-v2.1** (NVIDIA, Dec 2025) [P paper; S license] | 2.5T new English tokens (3 new snapshots, 2.1T rephrased medium-high, translated-to-English) | **NVIDIA Data Access Agreement for Model Training** (not the older Open Data License) [S] | used in Nemotron 3 Nano | Review the agreement; synthetic parts generated by Qwen3-30B-A3B (Apache-2.0). |
| **Nemotron-CC-Code-v1 / Pretraining-Code-v2 / Pretraining-Specialized-v1** (Dec 2025) [P paper; S license] | 428B code-page tokens; ~340B new GitHub-file tokens [S]; Specialized: RQA 31.7B, STEM DQA 8B, synthetic Wikipedia, math textbooks, scientific coding | Code-v1/Code-v2: Data Access Agreement; Specialized: **CC-BY-4.0 except Wiki-Rewrite and Scientific-Coding** [S] | — | Specialized RQA/DQA: Stage B candidates (microanneal first). |
| **Essential-Web v1.0** (Essential AI, Jun 2025) [P] | 24T tokens, 23.6B docs, 12-category taxonomy labels per document | ODC-By | SQL-style filters: math −8.0% vs SOTA, web code +14.3%, STEM +24.5%, medical +8.6% | Core as a **labelled pool for domain definition** in the mixture swarm (topic × complexity × reasoning depth). |
| **Ultra-FineWeb** (OpenBMB, May 2025) [P] | ~1T English + 120B Chinese | Card says Apache-2.0, but the English part derives from FineWeb (ODC-By + CC ToU) and the Chinese part from many corpora with their own terms [D] | gains reported on the authors' benchmarks | Review; likely redundant with FineWeb-Edu/Atlantic-CC. |
| **SYNTH** (Pleias + AI Alliance, Nov 2025) [P card] | 79.6M samples, ~75B tokens, ~20% non-English (European) | CC-BY-4.0; seeds CC-BY-SA Wikipedia "vital articles" | SOTA only for <350M models [S] | Method reference (RAG/reasoning-style exercises); small Stage B share at most. |
| **Common Pile v0.1** (Jun 2025) [P] | 8TB, 30 openly licensed sources | per-document open licenses | Comma 7B at 1T/2T tokens competitive with Llama 1/2 7B | Unchanged from DATASETS.md: rights-safe core, repeatable. |
| **OpenCodeReasoning** (NVIDIA) [P card] | 735,255 Python samples, 28,319 problems | CC-BY-4.0; DeepSeek-R1-generated | used in Nemotron SFT-in-pretraining | Stage B code-reasoning candidate (check DeepSeek-R1 terms: MIT). |
| Nemotron-Pretraining-Indic (NVIDIA + AI4Bharat, Oct 2026) [S] | ~2.8T tokens, 22 Indic languages | [U] | [U] | Only if Indic languages are product targets. |

---

## 2. What new evidence changes in IMPROVEMENTS.md

| IMPROVEMENTS.md item | New evidence | Update |
|---|---|---|
| §7.1 "On-policy distillation needs a shared tokenizer; cross-tokenizer distillation is off-policy only [GH]" | 2026 strict-alignment and byte-prefix OPD work across tokenizers (85.6–97% aligned coverage; top-16 subset keeps ≥96% of gain; +3.7–6.6 points over earlier cross-tokenizer methods) [P] | **Contradicted.** Matching is now an efficiency/simplicity choice, not a requirement. Still prefer matching: an Apache-2.0, architecture-matched family (Qwen3.5/3.6/3.8, 248K) exists. |
| §6 rephrasing: "Generation could cost 50–330K GPU-h … use an ≤8B permissive generator; cap ~25% of pretraining GPU-h" | FinePhrase: 1–2B generators match or beat 27B for structured formats; ~30 H100-hours per billion tokens [P]; BeyondWeb: gains flatten beyond 3B [P] | **Cost estimate too high by ~3–10×** for structured formats: ~17–34K H100-hours for 15–30% of 3.76T text positions. Drop generator size as an ablation axis; ablate prompt formats instead; avoid "extract knowledge / knowledge list" style prompts (worse than natural web in Olmo 3 and FinePhrase). |
| §6 swarm "128 × 300M proxies ≈ 0.75% of the main run" | Olmix: ≥15M proxies rank mixtures (Spearman > 0.89 vs 1B); K ≥ 3(m+1) runs suffice [P] | Swarm can be **30–60M proxies, ~3(m+1) runs** (tens of GPU-hours), but keep target MoE sparsity and confirm the top 3 plus a stratified baseline at 1B-active (Aioli, phase transitions) [P]. |
| §6 "Ensemble quality classifiers … ≤4 epochs on the top tier" | Mixture repetition tolerance 15–20× for scarce targets (small scale) [P]; Olmix repetition constraints [P]; Olmo 3 quality-aware upsampling [P]; Atlantic-CC LLM-curation beats classifier pipelines on yield and bpb [P] | Keep ≤4× for large web tiers; allow 8–20× for scarce, high-value sources inside the mix (ablate); evaluate Atlantic-CC's cascade before building in-house classifiers. |
| §6 tinyBenchmarks "Adopt for tracking only" | Signal and Noise: SNR-selected subsets can beat full benchmarks (+2.6 decision accuracy on MMLU) [P] | Consistent; add SNR-based subtask selection for decision suites, not only random ~100-item subsets. |
| §1/§4 IFEval/BFCL parity gate | At proxy scale, accuracy on generative tasks is near floor and noisy; BPB on gold answers gives much higher decision accuracy [P] | Use BPB-on-gold IFEval/BFCL in the tournament; keep the accuracy-based non-inferiority gate for the pilot and release. |
| §5 Muon ablate, expected 1.1–1.25× | Matrix-optimizer speed-up falls to 1.1× at 1.2B; rankings flip mid-training [P] | Lower expectation toward ~1.1×; compare only at end of decay; tune LR per optimizer at the proxy's MoE sparsity (Ling law). |
| Tournament scoring "must include multi-hop and in-context learning" (§9 item 10) | OlmoBaseEval clusters + Base-Easy BPB; synthetic recall tasks give small-scale signal [P/D] | Concrete metric set in §3.C below. |
| DATASETS.md Stack v3 "~4.9T [U]" | v3.1 changelog: 4.9T → 3.6T after removing leaked duplicates [P] | Correct the number. |
| DATASETS.md images "2–4 epochs"; Stage A media mix | Vision/audio repetition beyond ~2× negligible; vision→audio interference −0.795; audio inert for text; text→image-understanding positive [P] | Cap image/video repetition at ~2; test vision–audio batch separation in the media tournament. |
| DATASETS.md multilingual ~15% | ATLAS law; ÜberWeb <8% curated effective [P] | Ablate 8% curated vs 15%. |

---

## 3. Concrete recommendations

### A. Text data pipeline (Stages A–D)

1. **Web backbone:** evaluate Atlantic-CC v1.0 against FineWeb-Edu(+score-2), DCLM-Baseline and
   Dolma 3.5 at 150M-active × 15B tokens on Base-Easy BPB (3 corpora × 2 seeds ≈ 100 H100-hours).
   Prefer the winner as 40–50% of Stage A text; check the Common Crawl terms with legal (same issue as
   FineWeb).
2. **Domain labels:** tag every text document with Essential-Web-style taxonomy (topic, format,
   complexity, reasoning depth) or WebOrganizer topics × 20 quality tiers; these become the mixture
   swarm's domains (m ≈ 20–30).
3. **Synthetic:** 10–20% structured rephrasing (FAQ/table/math/tutorial/QA) with a 1–2B Apache-2.0
   generator, temperature 1.0, several prompt families, output-diversity checks; start with FinePhrase
   (486B, ODC-By) and regenerate on M63's own top pools. Code: SwallowCode/CraneCode-style rewrites of
   permissive Python plus Python→other-language transpilation (Nemotron) for the languages M63 needs.
   Budget ~20–40K H100-hours.
4. **Orchestrator text:** tool documentation, API references, NLE manuals and editing tutorials
   (licensed or permissive) rephrased into FAQ/tutorial/table formats in Stage A; diverse, plain-text
   tool-call and timeline-edit traces from late Stage A; verifier-checked high-quality trajectories in
   SFT (front-loading result).
5. **Stage B:** microanneal every candidate source (5B + 5B web vs 10B web) on a stable-phase
   checkpoint; integrate in 2–3 rounds of 100B-scale runs at pilot scale; include instruction and
   thinking data (as plain text unless the specials are already in Stage A), decontaminate.
6. **Repetition caps (Olmix constraints):** web tiers ≤4×; scarce high-value sources up to 8–20×
   (ablate); images/video ≤2×.
7. **Multilingual:** per-language quality filtering; ablate 8% curated vs 15%; English translations of
   high-quality non-English web as additional English tokens (Nemotron) only if licenses allow.

### B. Mixture search protocol

1. Domains from A.2 plus code, math, multilingual, chat/tool, timeline-edit; m ≈ 25.
2. Swarm: K = 3(m+1) ≈ 78 proxies at 30–60M active, **same 64-expert top-2 sparsity as the target**,
   5xC tokens each; Dirichlet around the natural distribution (sparse for topics, dense for sources).
3. Targets: per-task BPB on Base-Easy plus orchestrator BPB tasks; log-linear regression per task;
   optimise average BPB with Olmix repetition constraints and KL regularisation to the natural mix;
   floors on small high-value domains (phase-transition risk).
4. Confirm the top 3 mixes, the natural mix and stratified sampling at 1B-active × 50–100B tokens;
   adopt only if the winner beats stratified sampling outside the noise band.
5. When sources change, use Olmix mixture reuse instead of a full recompute.
6. Media shares stay on the supply-capped curriculum; fit the multimodal mixture law (2610.14423 form)
   on the native-multimodal proxies before the pilot.

### C. Tournament metrics and gates (code changes in `train/tournament.py`, `eval/harness.py`)

| Change | Detail |
|---|---|
| Metric | Replace `eval_loss` with a vector: domain BPB (web, code, math, chat masked-PPL, per-language), Base-Easy task-BPB clusters (knowledge, math, code), **orchestrator BPB** (gold action envelopes, BFCL/When2Call gold, IFEval gold), synthetic recall accuracy, systems metrics. |
| Data | Feed real held-out data through `batch_fn`; never `synthetic_batch` for decisions. Decontaminate the training stream against all eval items. |
| Noise | Evaluate the last 5–10 checkpoints of the decay; tolerance = max(bootstrap CI, checkpoint σ, seed σ); second seed for the top 3 and for near-ties. |
| Timing | Compare only end-of-decay checkpoints. |
| Faithfulness | Proxies keep 64 routed experts, top-2, shared expert; LR/batch from the MoE-sparsity law. |
| Decision rule | Pareto front over (BPB clusters, TPOT, KV bytes) with a **non-inferiority floor per cluster** (no candidate may lose more than its noise band on orchestrator BPB or IFEval-gold BPB). |
| Minimum scale | Architecture: ~0.23B active × ≥20B tokens; data decisions: ≥150M × 5xC (accuracy-like) or ≥30M × 5xC (BPB screens); confirm at ≥1B active × ≥50–100B tokens. |
| Report | Add an SNR column per metric and flag metrics with SNR below a threshold as "not decision-grade". |

### D. Tokenizer

1. Decide before the architecture tournament and the pilot (it is fixed for all later runs).
2. Run the 4-way BPB-normalised tokenizer tournament in §1.6 at ~0.23B active × 20B tokens, with
   fertility and JSON/timeline token counts.
3. Default: Qwen3.5-family 248,320 vocabulary with M63's specials in reserved IDs, enabling
   same-tokenizer OPD/KD from Apache-2.0 teachers (Qwen3.5-397B-A17B, Qwen3.6-35B-A3B, Qwen3.8-27B).
   Accept the ~+0.5B embedding parameters and ~+10% LM-head FLOPs unless the tournament shows a
   ≥1-noise-band BPB loss versus the 131K alternatives.
4. If another tokenizer wins, plan cross-tokenizer strict-alignment OPD (top-16 shared vocabulary,
   reverse KL at aligned positions; no span supervision).
5. Legal check: the tokenizer files ship under the teacher's license (Apache-2.0 for the named Qwen
   models); some Qwen 3.8 models use other licenses, so pin teacher repos.

---

## 4. Open questions and items not verified

- No published study validates small-proxy **mixture transfer to a 5B-active, 62B-total hybrid
  multimodal MoE**; evidence stops at 1B dense (Olmix), 8B dense (Apple), 8.3B-total MoE
  (multimodal mixture law).
- Whether BPB-on-gold for **tool calls and action envelopes** has high SNR and predicts later
  BFCL/agent accuracy is untested; M63 must measure SNR itself on its first proxy runs.
- Same-tokenizer vs cross-tokenizer OPD has not been compared head-to-head on one teacher.
- Qwen3.5 tokenizer efficiency gains (10–60%, 15–25% on technical text) are vendor claims [S]; measure
  fertility on M63's languages and JSON.
- Licenses: Nemotron-CC-v2.1 / Code-v2 "NVIDIA Data Access Agreement for Model Training" text not
  read [S]; Atlantic-CC carries only Common Crawl terms; Ultra-FineWeb's Apache-2.0 tag conflicts with
  its sources; Institutional Books was re-released as gated `institutional-books-hl` (Aug 2026),
  terms not read [U].
- FinePDFs benchmark numbers (1.67B models roughly on par with SmolLM3-Web) are from secondary
  coverage [S].
- SmolLM3 stage boundaries/shares conflict across sources [U].
- FinePhrase, the Pythia synthetic-ratio study and the data-constrained mixture law are small-scale
  (≤1.2B or smaller); the 15–20× repetition tolerance needs confirmation at M63 proxy scale.
- Atlantic-CC's gains are reported in bpb only (abstract); downstream accuracy not yet read.
- My cost figures [D] assume 400 TFLOP/s effective per H100; MoE proxies may run at half that.

---

## 5. Sources

| Source | Date | Tag |
|---|---|---|
| DataDecide: How to Predict Best Pretraining Data with Small Experiments — https://arxiv.org/abs/2504.11393 | 2025-04 | P |
| Signal and Noise: A Framework for Reducing Uncertainty in LM Evaluation — https://arxiv.org/abs/2508.13144 | 2025-08 | P |
| Olmix: A Framework for Data Mixing Throughout LM Development — https://arxiv.org/abs/2602.12237 | 2026-02 | P |
| Olmo 3 (OlmoBaseEval, Dolma 3, Dolmino) — https://arxiv.org/abs/2512.13961 | 2025-12 | P |
| OLMES: A Standard for Language Model Evaluations — https://arxiv.org/abs/2406.08446 | 2024-06 | P (abstract) |
| Nemotron 3 Nano technical report — https://arxiv.org/abs/2512.20848 | 2025-12 | P |
| BeyondWeb: Lessons from Scaling Synthetic Data for Trillion-scale Pretraining — https://arxiv.org/abs/2508.10975 | 2025-08 | P |
| How Can We Synthesize High-Quality Pretraining Data? (FinePhrase) — https://arxiv.org/abs/2604.13977 | 2026-04 | P |
| FinePhrase dataset card — https://huggingface.co/datasets/HuggingFaceFW/finephrase | 2026-03 | P |
| Kimi K2: Open Agentic Intelligence — https://arxiv.org/abs/2507.20534 | 2025-07 | P |
| Front-Loading Reasoning — https://arxiv.org/abs/2510.03264 | 2025-09 | P |
| Thinking Augmented Pre-training — https://arxiv.org/abs/2509.20186 | 2025-09 | P (abstract/intro) |
| Characterizing Model Behavior Under Synthetic Data Training — https://arxiv.org/abs/2510.05133 | 2025-10 | P (abstract) |
| Rethinking Pre-pretraining — https://arxiv.org/abs/2610.40051 | 2026-10 | P (abstract) |
| Scaling Laws for Multimodal Data Mixtures — https://arxiv.org/abs/2610.14423 | 2026-11 | P |
| Scaling Laws for Optimal Data Mixtures — https://arxiv.org/abs/2507.09404 | 2025-07 | P (abstract) |
| Scaling Laws for Mixture Pretraining Under Data Constraints — https://arxiv.org/abs/2605.12715 | 2026-05 | P (abstract) |
| Data Mixing Can Induce Phase Transitions in Knowledge Acquisition — https://arxiv.org/abs/2505.18091 | 2025-05 / rev. 2026-08 | P (abstract) |
| Aioli: A Unified Optimization Framework for LM Data Mixing — https://arxiv.org/abs/2411.05735 | 2024-11 | P (abstract) |
| RegMix: Data Mixture as Regression — https://arxiv.org/abs/2407.01492 | 2024-07 | P (abstract) |
| CLIMB — https://arxiv.org/abs/2504.13161 | 2025-04 | P (abstract) |
| Hyperparameter Scaling Laws Across MoE Sparsity — https://arxiv.org/abs/2609.08690 | 2026-09 | P (abstract) |
| Fantastic Pretraining Optimizers and Where to Find Them — https://arxiv.org/abs/2509.02046 | 2025-09 | P (abstract) |
| ATLAS: Adaptive Transfer Scaling Laws for Multilingual Pretraining — https://arxiv.org/abs/2510.22037 | 2025-10 | P |
| ÜberWeb: Insights from Multilingual Curation — https://arxiv.org/abs/2602.15210 | 2026-02 | P (abstract) |
| SuperBPE: Space Travel for Language Models — https://arxiv.org/abs/2503.13423 | 2025-03 | P (abstract) |
| Explaining and Mitigating Crosslingual Tokenizer Inequities — https://arxiv.org/abs/2510.21909 | 2025-10 | P (abstract) |
| Scaling Laws with Vocabulary — https://arxiv.org/abs/2407.13623 | 2024-07 | P (abstract) |
| Rethinking Cross-Tokenizer On-Policy Distillation — https://arxiv.org/abs/2610.08448 | 2026-10 | P |
| Cross-Tokenizer OPD via Byte-Prefix Marginalization — https://arxiv.org/abs/2607.22334 | 2026-07 | P (abstract) |
| Breaking the Tokenizer Barrier: OPD across Model Families — https://arxiv.org/abs/2606.09456 | 2026-06/08 | P (abstract) |
| Generative Curation Yields Bigger and Better Data (Atlantic-CC) — https://arxiv.org/abs/2612.02061 | 2026-12 | P (abstract) |
| Atlantic-CC v1.0 dataset card — https://huggingface.co/datasets/commoncrawl/atlantic-cc-v1.0 | 2026-12 | P |
| The Stack v3 dataset card — https://huggingface.co/datasets/HuggingFaceCode/stack-v3-train | 2026-12 | P |
| Dolma 3.5 pool card — https://huggingface.co/datasets/allenai/dolma3.5_pool | 2026-07 | P |
| Essential-Web v1.0 — https://arxiv.org/abs/2506.14111 ; card https://huggingface.co/datasets/EssentialAI/essential-web-v1.0 | 2025-06 | P |
| Ultra-FineWeb — https://arxiv.org/abs/2505.05427 ; card https://huggingface.co/datasets/openbmb/Ultra-FineWeb | 2025-05 | P |
| SYNTH dataset card — https://huggingface.co/datasets/PleIAs/SYNTH ; blog https://huggingface.co/blog/Pclanglais/synth-data-frontier | 2025-11 | P / S |
| The Common Pile v0.1 — https://arxiv.org/abs/2506.05209 | 2025-06 | P (abstract) |
| OpenCodeReasoning card — https://huggingface.co/datasets/nvidia/OpenCodeReasoning | 2025 | P |
| Nemotron-CC-v2.1 card (gated) and license summary — https://huggingface.co/datasets/nvidia/Nemotron-CC-v2.1 | 2025-12 | S |
| Nemotron-Pretraining-Code-v2 card (gated) — https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Code-v2 | 2025-12 | S |
| SmolLM3 blog — https://huggingface.co/blog/smollm3 | 2025-07 | S |
| FinePDFs coverage — https://infoq.com/news/2025/09/finepdfs/ | 2025-09 | S |
| Qwen3.5-397B-A17B card — https://huggingface.co/Qwen/Qwen3.5-397B-A17B | 2026-02/04 | P |
| Qwen3.5-35B-A3B card — https://huggingface.co/Qwen/Qwen3.5-35B-A3B | 2026 | P |
| Qwen3.8-27B card/config — https://huggingface.co/Qwen/Qwen3.8-27B | 2026-11 | P |
| Qwen3.8-Flash-Next card — https://huggingface.co/Qwen/Qwen3.8-Flash-Next | 2026-11 | P |
| Qwen3.5 tokenizer claims — https://www.alibabacloud.com/blog/602894 ; https://www.together.ai/models/qwen3-5-397b-a17b | 2026-02 | S |
| DeepSeek-V4.1-Flash card/config — https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash ; V4-Pro-0813 card | 2026-08/10 | P |
| Gemma 4 31B card/config — https://huggingface.co/google/gemma-4-31B-it | 2026-07 | P |
| gpt-oss-20b config — https://huggingface.co/openai/gpt-oss-20b | 2025-08 | P |
| Kimi K3 card — https://huggingface.co/moonshotai/Kimi-K3 ; GLM-5.4 card — https://huggingface.co/zai-org/GLM-5.4 | 2026-12 | P (license field only) |
| Nemotron Indic pretraining coverage — https://explainx.ai/blog/nvidia-indic-pretraining-2-8-trillion-tokens-open-pipeline-2026 | 2026-10 | S |
| Repository files read: `m63_omni/train/tournament.py`, `configs/full.yaml`, `configs/proxy_1b3.yaml`, `configs/proxy_300m.yaml`, `m63_omni/data/mixture.py`, `m63_omni/data/tokenizer.py`, `docs/DATASETS.md`, `docs/IMPROVEMENTS.md` | — | P |
