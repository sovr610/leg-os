# Track B: MoE design, optimizers, precision and training efficiency (evidence to 2026-12-25)

Scope: MoE geometry and scaling laws, load balancing and router stability, optimizers (Muon family),
low precision (FP8, MXFP8, NVFP4), hyperparameter transfer and schedules, and initialisation shortcuts
(upcycling, starting from open weights). Baseline: `configs/full.yaml` (48 blocks, d=4096, 64 routed
experts × 1536 + 1 shared, top-2, ~62.5B total / ~5.0B active, AdamW, lr 2e-4, 8.4M-token batch, WSD
with `decay_fraction: 0.1`) and `configs/recommended.yaml` (KDA 3:1, kv_heads 4).

Tags: **[P]** I read the number in the primary source (paper text, model config or card, or the issue
page); **[S]** search snippet or secondary source only; **[U]** unverified or conflicting; **[D]** my own
derivation from [P] inputs. "Author" means author-reported; "indep." means a third party measured it.
Limits: arxiv.org, export.arxiv.org and pytorch.org are blocked from this session. Papers were read
through the Hugging Face paper mirror. A few 2026 papers exist there only as abstracts; these are
marked "abstract only".

---

## 0. TL;DR (ranked by expected impact on M63)

| # | Finding | Recommendation |
|---|---|---|
| 1 | Apache-2.0 / MIT hybrid-MoE **base checkpoints with M63's architecture already exist**. Qwen3.5-35B-A3B-Base has 3:1 Gated DeltaNet : gated attention, 256×512 top-8 + shared, MTP and early-fusion vision. Kimi-Linear-48B-A3B-Base is KDA 3:1, trained on 5.7T tokens. An open omni model aimed at M&E (Nemotron 3 Nano Omni, video/audio/image in, JSON and tool calls out) also exists. Pretraining 62.5B/5B from scratch buys *less* text pretraining than these bases already contain. | **ABLATE as a mandatory pilot arm**: open-weight init plus M63 audio/AV/timeline continued pretraining (CPT), against the from-scratch pilot at matched GPU-hours. |
| 2 | **64×1536 top-2 is coarse.** Every 2026 hybrid MoE uses ≥256 experts with top-6 to top-22. Ling's law, with granularity re-derived as G = 2·d_model/d_expert: M63 has G=5.3 and A=4.6%. Moving to G≈11 at fixed total and active parameters gains only **~6% compute-equivalent [D]**, so the current config is mildly, not clearly, suboptimal. Lower activation (more total parameters) matters far more: 1.5× total gives +30% EL [D]. **LatentMoE** gives fine-grained routing at *equal* FLOPs, parameters and all-to-all volume: +4.6 MMLU-Pro and +3.2 Code at 73B-A8B over 1T tokens [P, author]. Nemotron 3 Super/Ultra and Kimi K3 adopted it. | **ABLATE**, 3-way: baseline / 128×768 top-4 / LatentMoE ℓ=1024 (256×1536 top-8). First fix the proxy's sparsity, which is 17.6% against 4.6% at full scale. |
| 3 | **Muon is the 2026 default** at frontier scale (DeepSeek-V4, Kimi K2/K3, GLM-4.5/5, Qwen3.8-Next). Equal-batch token gain against a well-tuned AdamW is **~1.1× at 1.2B** [P, indep.], and Muon still wins against AdamW at 72B-A8B hybrid MoE [P, NVIDIA]. The main win is **2–3× larger usable batch, no batch warmup needed, and fewer loss spikes**. QK-clip is unnecessary because M63 has QK-norm. | **ABLATE → likely ADOPT.** Planning number: 1.1× tokens plus fewer steps. |
| 4 | **Batch 8.4M and LR 2e-4 both look low.** MoE LR and batch laws at 2.1e23 FLOPs give B≈12–22M tokens and η≈3.1–3.8e-4 [D]. Peers at 3–13B active run 25M (AdamW, Nemotron 3 Super), 32M (Muon, Kimi Linear) and 75M (Muon, DeepSeek-V4-Flash) [P]. | **ADOPT** proxy fits. Priors: ramp to 16M (AdamW) or 32M (Muon); LR 3–4.5e-4. |
| 5 | **Stability kit used by 2026 MoEs:** SwiGLU clamp at ±10 (DeepSeek-V4) or SiTU-GLU (K3); bias 1e-3 + sequence aux 1e-4 (DeepSeek-V4, Nemotron 3 Super; M63 already matches); FP32 router; Anticipatory Routing as an on-spike remedy (~20% overhead only while active); a dense or hash-routed first layer; MTP weight 0.3 → 0.1 at decay. | **ADOPT** clamp and MTP decay; **ABLATE** first-layer dense or hash. |
| 6 | **NVFP4 pretraining** now works on a real MoE (Nemotron 3 Super 120B-A12B, 25T tokens) [P]. Measured Megatron throughput against MXFP8 is **+2.5% on GB300 and −3.1% on GB200** [P]. NVFP4 produces ~3× more zero weight-gradients [P]. **NVFP4 costs 4.5 bits per value** (MXFP4 4.25, MXFP8 8.25) [D from P]. | Pretraining: **REJECT NVFP4 for v1**, ADOPT FP8/MXFP8. Serving: FP4 via QAT **from SFT onward** (K3, DeepSeek-V4 precedent). |
| 7 | **Schedules:** Kimi K3 found **cosine beat WSD** once each had independently tuned LR and batch [P]. Nemotron 3 Super used WSD with minus-sqrt decay over the last 20%, plus **checkpoint merging** for readouts (+2–4 benchmark points during the stable phase; ~16% of FLOPs saved on decay probes) [P]. | **ADOPT** minus-sqrt decay over 20% and merge readouts. **ABLATE** cosine at proxy scale with separate tuning. |
| 8 | **Hyperparameter transfer:** Complete(d)P transfers per-module hyperparameters across ~600× FLOPs for a 1.32× speed-up [P abstract, author]. There is a CompleteP extension for MoE (ICML 2026). Plain µP for MoE does **not** transfer the LR reliably (MSSP paper). | **ADOPT** CompleteP-MoE for the proxy ladder. |
| 9 | Adaptive compute (zero-compute experts, dynamic top-p, elastic top-k) shows real but small end-to-end gains (NuXS: −8.4% step time). | **DEFER.** |
| 10 | Distillation conversion of dense transformers to hybrids (PostNAS, KL-guided layer selection, on-policy linearization) is unnecessary now that natively hybrid bases exist. | **REJECT for v1.** |

---

## 1. Top findings in detail

### 1.1 Start from an open-weight hybrid-MoE base instead of from scratch (highest impact; ABLATE in pilot)

**Evidence**
- **Qwen3.5-35B-A3B-Base** (Feb 2026; card updated Apr 2026), Apache-2.0, a "pre-trained only" checkpoint [P]:
  - d=2048, 40 layers, layout "10 × (3 × (Gated DeltaNet → MoE) → 1 × (Gated Attention → MoE))";
  - GDN with 16 QK and 32 V heads; gated attention with 16 Q and 2 KV heads, head_dim 256, partial RoPE (factor 0.25);
  - 256 experts × 512, top-8 + 1 shared (512); MTP trained with multiple steps; 262K native context;
  - early-fusion vision; `router_aux_loss_coef` 0.001; vocab 248,320.
  - Card: https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base.
  - The token count is not stated. Qwen3 used ~36T [S]. Either way, the base embodies far more than M63's ~4.75T-position budget.
  - *This is M63's backbone design almost exactly*: 3:1 linear : gated attention, output gate, partial RoPE, shared expert, MTP.
- **Qwen3.5-122B-A10B**, Apache-2.0 [P card]. Post-trained only; no Base repo exists [P: stat].
- **Kimi-Linear-48B-A3B-Base**, MIT licence [P card]:
  - KDA : MLA 3:1, 256 experts × 1024, top-8 + 1 shared, first layer dense [P config];
  - MuonClip, lr 1.1e-3, 32M-token batch, 5.7T tokens [P, arXiv 2510.26692, Oct 2025].
  - Matches `recommended.yaml`'s KDA choice.
- **Nemotron-3-Nano-Omni-30B-A3B** (Apr 28 2026), NVIDIA Open Model Agreement, commercial use allowed [P card]:
  - inputs video, audio, image and text; output text; JSON output, tool calling, word-level timestamps;
  - target uses include "Media and Entertainment (M&E) — video and speech analysis, dense captions, video search";
  - built on Nemotron 3 Nano 30B-A3B with C-RADIOv4-H vision and Parakeet speech encoders;
  - the card says it "was improved using" Qwen3.5-122B/397B and gpt-oss-120b outputs.
  - Of all open models, this is the closest to M63's product spec. Only reasoning-tuned variants were found; a text Base exists.
- Upcycling evidence (all author-reported, small scale):
  - **Expert upcycling** (duplicate experts and keep top-k fixed): 7B→13B total matched the fixed-size baseline at **~32% fewer GPU-hours** [P abstract, arXiv 2604.19835, Apr 2026].
  - **Drop-Upcycling**: a 5.9B-active MoE matched a 13B dense model at ~1/4 of the training FLOPs [P abstract, arXiv 2502.19261, 2025].
  - LongCat-Flash initialised its 560B model from a "half-scale checkpoint" via model growth and reports better results than conventional init [P, arXiv 2509.01322].
- Converting a dense transformer to a hybrid (Jet-Nemotron PostNAS 2B/4B [P abstract]; 2025–26 distillation papers) is demonstrated only at small dense scale and is not needed when hybrid bases exist.

**What it would save [D]**
- M63's re-derived pretraining budget is ~2.1e23 FLOPs.
- A 3B-active model trained on even 15T tokens embodies 6 × 3e9 × 1.5e13 ≈ 2.7e23 FLOPs of text and vision pretraining, more than M63's whole plan.
- Starting from such a base removes most of Stage A (text-heavy) and much image-text alignment. The budget goes to audio, AV interleaving, timeline/tool CPT and post-training.
- Rough saving: 40–70% of pretraining GPU-hours and weeks of schedule, plus lower risk (known-good stability recipe). [D, wide error bars]
- Media licensing, the dominant cost, falls only to the extent that a strong VL base needs fewer licensed hours. The pilot measures that.

**Costs and risks**
- Shape lock-in:
  - Qwen3.5-35B is d=2048 / 35B total / 3B active, below M63's 62.5B / 5B. Growing it needs expert upcycling (e.g. 256→512 experts at fixed top-8 gives ~65B total and 3B active) or width/depth growth.
- Tokenizer:
  - 248K vocab against M63's planned 131K. IMPROVEMENTS already wants a tokenizer matched to an open teacher, so this is consistent.
- GDN, not KDA:
  - KDA's per-channel decay Diag(α_t) reduces to GDN's scalar α_t when all channels are equal.
  - A function-preserving GDN→KDA initialisation is therefore possible in principle [D, untested].
- Provenance:
  - Training data of open bases is undisclosed, which matters for a media company.
  - The Nemotron Omni licence and its distillation-from-Qwen lineage need legal review (cross-track item).
- The `m63_omni` code would need weight loaders for these architectures (model/gdn.py, model/kda.py, model/moe.py).

**Recommendation.** Add a pilot arm `configs/pilot_init_qwen35.yaml` (or a Kimi-Linear variant) and compare at matched GPU-hours against `pilot.yaml`. Gates: IFEval/BFCL parity, media QA, timeline-edit success, AV grounding.

### 1.2 MoE geometry: Ling law resolved, 2026 configs, and LatentMoE (ABLATE)

**Ling "Towards Greater Leverage"** (arXiv 2507.17702; Jul 2025, v4 Oct 2025; ICLR 2026). Author-reported, over 300 models up to 28B parameters, fits at 3e17–3e20 FLOPs [P].
- Definitions [P]:
  - **Granularity G = 2·d_model / d_expert.** This is explicitly half of Krajewski et al.'s 4·d_model/d_expert.
  - **Activation ratio A = (E_a + E_s) / (E + E_s).**
  - **Sharing ratio S = E_s / (E_a + E_s).**
  - **Efficiency leverage EL = C_dense / C_moe** at equal loss.
- Joint law, Eq. 13 [P]: EL(A,G,C) = Â^(α + γ(log G)² + β log G), with α = a + d·log C and Â a saturating transform of A.
  - Coefficients: a=1.23, d=−7.61e-2, γ=1.67e-2, β=−1.17e-1, A_start=1.63e-2, A_max=5.28e16.
- The paper does not state the log bases. With log10 for C and log2 for G, the law reproduces the paper's own claim (EL=7.24 at A=3.1%, G=12, C=1e22; paper says ">7×") and its stated optimum (G_opt = 2^(−β/2γ) = 11.3; paper says "around 12") [D].
- Other findings [P]:
  - The G optimum is 8–12 "with a standard load-balancing loss", and "poor routing balance shifts the optimal point towards coarser granularities".
  - One shared expert is best above 1e20 FLOPs (S≈8%).
  - Replacing the first 1–3 layers with dense layers has EL≈1 and "mitigates routing imbalances".
  - MoE prefers larger batches and slightly lower LR than dense.
- Validation: Ling-mini-beta (0.85B active / 17.5B total, G=12, A=3.4%) matched a 6.1B dense model on 1T tokens (average 45.5 vs 44.0) [P].

**M63 under the law at C=2.1e23 [D]** (calculation: [`ling_el.py`](ling_el.py)):

| Geometry (fixed d=4096) | A | G | EL vs dense | Δ vs M63 |
|---|---:|---:|---:|---:|
| M63: 64×1536 top-2 + 1 shared | 4.62% | 5.33 | 7.57 | — |
| 128×768 top-4 + shared (1536 or 2×768) | 4.62% | 10.67 | 8.00 | **+5.7%** |
| 192×512 top-6 + 3 shared | 4.62% | 16 | 7.91 | +4.5% |
| 256×384 top-8 + 4 shared | 4.62% | 21.3 | 7.70 | +1.7% |
| 32×3072 top-1 + shared | 4.62% | 2.67 | 6.54 | −14% |
| 1.5× total (~90B): 192×768 top-4 + 2 shared | 3.09% | 10.67 | 9.86 | +30% |
| 2× total (~120B): 128×1536 top-2 + shared | 2.33% | 5.33 | 10.57 | +40% |

Reading:
- At fixed 62.5B / 5B, the activation ratio is pinned at ~4.6%. Granularity is the only lever, and it is worth ~5–6% compute-equivalent.
- **64×1536 top-2 is mildly but not "clearly" suboptimal.** IMPROVEMENTS' ">7× leverage" citation describes MoE against dense, which M63 already gets (~7.6×). It is not a gain over M63.
- The law is extrapolated ~700× beyond its fits, is for text-only dense-attention transformers, and assumed aux-loss balancing. Treat it as a prior.

**What 2026 models actually use** [P, HF config.json files]:

| Model | d | Routed E × width | top-k | Shared | Ling G | Notes |
|---|---:|---|---:|---|---:|---|
| Qwen3.5-35B-A3B | 2048 | 256×512 | 8 | 1×512 | 8 | GDN 3:1, all layers MoE |
| Qwen3.5-122B-A10B | 3072 | 256×1024 | 8 | 1×1024 | 6 | GDN 3:1 |
| Kimi-Linear-48B-A3B | 2304 | 256×1024 | 8 | 1 | 4.5 | KDA 3:1, first layer dense |
| Ling-flash-2.0 (100B / 6.1B) | 4096 | 256×1024 | 8 | 1×1024 | 8 | first layer dense; FP32 router; routed scale 2.5; group-limited routing |
| DeepSeek-V4-Flash (284B / 13B) | 4096 | 256×2048 | 6 | 1 | 4 | hash routing in first 3 MoE layers; sqrt-softplus scores; routed scale 1.5; SwiGLU limit 10 |
| DeepSeek-V4-Pro (1.6T / 49B) | 7168 | 384×3072 | 6 | 1 | 4.7 | same recipe |
| Nemotron 3 Super (120B / 12B) | 4096 | 512×2688 in latent 1024 | 22 | 5376 wide | — | LatentMoE α=4 |
| Kimi K3 (2.8T / 104B) | 7168 | 896×3072 in latent 3584 | 16 | 2 full-width | — | normalised LatentMoE α=2, Quantile Balancing |
| **M63** | 4096 | 64×1536 | 2 | 1×1536 | 5.3 | coarse outlier |

Every 2026 hybrid uses ≥256 experts with top-6 or more. Most also use lower A (2–3.5%) through more total parameters.

**LatentMoE** (NVIDIA, arXiv 2601.18089, Jan 2026; author-reported) [P]
- Routed experts run in a latent ℓ = d/α. Experts and top-k are multiplied by α. Routing, gating and shared experts stay at full d.
- So parameters, active FLOPs and all-to-all bytes stay ~constant.
- Compression α≤4 preserves quality.

| Model (tokens) | Variant | MMLU-Pro | MMLU | Code | Math | Commonsense |
|---|---|---:|---:|---:|---:|---:|
| 95B-8B transformer (300B) | baseline | 29.26 | 58.95 | 40.33 | 64.39 | 74.32 |
| | ℓ-MoE_acc | 34.91 | 62.23 | 41.50 | 64.88 | 75.18 |
| 73B-8B hybrid Mamba (1T) | baseline | 48.30 | 70.10 | 51.95 | 78.32 | 81.73 |
| | ℓ-MoE_acc | 52.87 | 72.11 | 55.14 | 80.19 | 82.10 |

- Inference (H100, vLLM FP8) [P]: −12% tokens/s/GPU at concurrency 1 (181.6 vs 206.6) and −6% at concurrency 128.
  - This matters for M63's low-concurrency single-GPU serving.
- Adopted by Nemotron 3 Super (512 experts, top-22, latent 1024) [P, arXiv 2604.12374, Apr 2026].
- Adopted by **Kimi K3** (Jul 2026) as "Stable LatentMoE" [P, tech report PDF]:
  - adds RMSNorm between expert aggregation and W↑, which "consistently improves validation loss and downstream benchmarks";
  - SiTU-GLU to bound activations;
  - Quantile Balancing because sign-step aux-free bias "exceeds the regime" at ~10³ experts.
  - K3 claims 2.5× scaling efficiency over K2. That figure is the joint effect of KDA, AttnRes, LatentMoE, data and recipe, so it is not attributable to LatentMoE alone.

**M63 instantiation [D]**
- LatentMoE ℓ=1024 (α=4): 256 routed experts × 1536 (latent space), top-8, plus the full-width shared expert.
  - Routed parameters per layer 1.208B, identical to the baseline. Active routed FLOPs identical. All-to-all dispatch 8×1024 equals 2×4096.
  - Plus 8.4M parameters per layer for W↓/W↑ (~0.4B total).
- Plain fine-grained 128×768 top-4 **doubles** all-to-all bytes per token (4×4096). LatentMoE gets granularity without that.
- Top-8 with normalised sigmoid weights needs `routed_scaling_factor` (DeepSeek/Ling 2.5, Kimi Linear 2.446, DeepSeek-V4 1.5) [P configs]. `m63_omni/model/moe.py` normalises weights to sum 1 and has no such factor.

**Proxy problem (blocks valid tournament conclusions) [D]**
- `proxy_1b3.yaml`: 16 experts × 1024 at d=1024 → A=3/17=17.6%, G=2.
- `pilot.yaml`: 16 × 2816 at d=2048 → A=17.6%, G=1.45.
- The full model is A=4.6%, G=5.3. Ling (and the MoE CompleteP work) scale at *fixed* activation ratio.
- MoE-geometry results from the current proxies will not transfer. A proxy with A≈4.6% and G≈5.3 at d=1024 is 64 experts × 384, top-2 + 1 shared (~1.2B routed parameters, similar to today's proxy).

### 1.3 Optimizer: Muon at 5B active, resolved (ABLATE → likely ADOPT)

**Independent evidence**
- **Wen et al.**, "Fantastic Pretraining Optimizers" (arXiv 2509.02046, Sep 2025; ICLR 2026) [P]:
  - 10 optimizers, 0.1–1.2B parameters, 1–8× Chinchilla, each tuned by coordinate descent;
  - matrix optimizers' speedup "decreas[es] from 1.4× over AdamW for 0.1B … to merely 1.1× for 1.2B";
  - checkpoints compared before decay can flip rankings.
- **Fantastic II, Hyperball** (arXiv 2606.16899, Jun 2026; same Stanford group) [P]:
  - MuonW ≈ **10%** token-equivalent speedup at 1.2B;
  - Muon + Hyperball (fixed weight and update Frobenius norms) gives **20–30%**, growing with duration;
  - LR drift across depth and width 1.4× against 2–4× for AdamW/MuonW;
  - "scaling MuonH to 8B yields a further 0.04 loss improvement over AdamW" with hand-picked hyperparameters.
- **NorMuon** (arXiv 2510.05491; ICML 2026) [P abstract]: +21.74% efficiency against Adam and +11.31% against Muon at 1.1B.
  - At 5.4B: 13.91% against Adam and 7.88% against Muon [S]. That implies Muon is only ~1.06× over Adam at 5.4B dense (author-tuned baselines) [D/S].

**Large-scale industry evidence**
- **NVIDIA "SOAP, Muon, and Beyond"** (arXiv 2607.20548, Aug 2026) [P]:
  - 30B-A3B (3T tokens) and 72B-A8B hybrid LatentMoE+MTP (1T tokens), 25M-token baseline batch;
  - "Muon consistently matches or outperforms AdamW at baseline batch size and continues to improve as batch size scales, whereas AdamW does not";
  - up to 100M-token batches; validated at ~5e22 FLOPs and under MXFP8;
  - **AdamW is better than Muon for Mamba conv1d weights**;
  - Nesterov did not help;
  - LR transfer via update-RMS matching (factor ≈0.2);
  - layer-wise distributed optimizer for Megatron (NVIDIA-NeMo/Emerging-Optimizers).
  - The text gives no single token-efficiency multiplier.
- **DeepSeek-V4** (arXiv 2606.19348, Jun 2026) [P]:
  - Muon for "the majority of modules"; AdamW for embedding, prediction head, RMSNorm weights and mHC gating factors;
  - momentum 0.95, weight decay 0.1, update RMS 0.18, Nesterov;
  - hybrid Newton-Schulz with 10 iterations (8 aggressive + 2 stabilising);
  - "we do not employ the QK-Clip technique" because Q and KV get RMSNorm;
  - Flash: 32T tokens.
- **Kimi K3** [P]: per-head Muon (Q/K/V orthogonalised per head) for stability at scale, plus K2 weight clipping. Kimi Linear (KDA hybrid MoE) trained with MuonClip [P].
- **Qwen3.8-Flash-Next** (125B / 6B active, GDN 3:1; arXiv 2608.30320, Aug 2026) [P abstract only]: "The architecture and the Muon optimizer together shift the optimal learning rate and batch size upwards, render batch-size warmup unnecessary, and substantially improve stability under stress tests."
- GLM-4.5 and GLM-5 use Muon; GLM-5 added "Muon Split" per-head orthogonalisation after MLA lagged GQA under Muon [S].
- **Muon in sparse MoE: risk** — EnergyCal (arXiv 2610.37062, Oct 2026; 4B MoE, single industry author) [P abstract]:
  - Muon and MuonH show intermittent loss spikes in DeepSeekMoE-style models;
  - experts with zero tokens still apply momentum updates;
  - damping routed-expert updates by post-Newton-Schulz energy cut spike burden 96–99.5%. Small evidence.

**Resolution of the "Muon gain at 5B-active" [U] item [D]**
- Expect **~1.05–1.15× token efficiency at equal, tuned batch.**
- The larger and better-evidenced benefits:
  1. Training stays efficient at 2–3× the batch (fewer steps, better MFU).
  2. Fewer spikes.
  3. No batch-size warmup needed.
- Do not bake more than 1.1× into compute plans. MuonH is the variant to test if more is wanted.

**M63 specifics**
- Muon parameter groups:
  - all 2D projections: GDN/KDA q, k, v, o and gate projections, attention q, k, v, o, MTP;
  - routed experts orthogonalised **per expert**;
  - the shared expert.
- AdamW: embeddings and head (tied today), all norm gains, router weights, GDN/KDA conv1d, A_log/dt-bias style decay scalars, gate biases, output-gate scalars, Titans memory if enabled.
- Q/K/V per-head orthogonalisation (K3, GLM-5).
- No QK-clip: gated GQA has QK-norm, and GDN/KDA q/k are L2-normalised. Do monitor max attention logit.
- Code: `m63_omni/train/trainer.py::build_optimizer` is AdamW-only, and `training.optimizer` is an unvalidated string.

### 1.4 Batch size, LR and their laws (ADOPT fits; priors below)

**Laws evaluated at M63's ~2.1e23 FLOPs [D]**
- **Ling MoE law** [P] (fit 3e17–3e20; B in tokens, consistent with the 2^18–2^21 sweep):
  - η_opt = 1.1576·C^−0.1529 → **3.1e-4** (3.7e-4 if C counts forward FLOPs only);
  - B_opt = 0.0694·C^0.3644 → **21.9M tokens** (14.7M).
- **DeepSeek LLM law**:
  - B_opt = 0.292·C^0.3271 [P, as quoted in arXiv 2601.05034] → **12.4M**;
  - η_opt = 0.3118·C^−0.125 [S] → **3.8e-4**.
- Both put M63's 8.4M batch and 2e-4 LR on the low side. Both are AdamW, text-only and extrapolated.

**Peers [P]**

| Model | Active | Optimizer | Batch (tokens) | Peak LR |
|---|---:|---|---:|---:|
| Nemotron 3 Super | 12B | AdamW | 25.17M | 4.5e-4 |
| LatentMoE 8B hybrid | 8B | AdamW | ~6M | 8e-4 |
| Kimi Linear | 3B | Muon | 32M | 1.1e-3 |
| DeepSeek-V4-Flash | 13B | Muon | ramped to 75.5M | 2.7e-4 (decay to 2.7e-5 at the end) |

**Critical batch**
- Starts near 0, rises fast, then plateaus.
- Batch warmup trained OLMo-1B with **43% fewer steps** at slightly better loss [S, arXiv 2505.23971, NeurIPS 2025].
- Under WSD, classic CBS theory breaks down. A Qwen3-MoE ablation found a stepwise 2M→6M batch beat a fixed 4M batch [S, arXiv 2601.05034, Jan 2026].
- Steps for 4.75T positions [D]: 566K at 8.4M, 283K at 16.8M, 142K at 33.5M.

**Recommendation**
- Fit LR and batch on a CompleteP-MoE proxy ladder.
- Prior for AdamW: lr 3e-4–4.5e-4, `global_batch_tokens` 16,777,216 after a ramp.
- Prior for Muon: 33,554,432, with the ramp optional.
- Measure CBS by branched training at 3 checkpoints in the pilot.

### 1.5 Load balancing and router stability (ADOPT cheap items)

M63 already matches the 2026 consensus:
- `bias_update_rate` 1e-3 and `aux_loss_coef` 1e-4, as in DeepSeek-V4-Flash/Pro ("slight sequence-wise balance loss … 0.0001") and Nemotron 3 Super (update rate 1e-3 + LBL 1e-4) [P];
- FP32 sigmoid router;
- global-batch aux (RouterStats).

Global-batch LBL evidence: ~0.1 lower perplexity in Qwen's study and much stronger domain specialisation, up to 42.8B / 400B tokens [P, arXiv 2501.11873].

New since the last review:
- **SwiGLU clamping** (DeepSeek-V4) [P]:
  - DeepSeek "identified that the occurrence of spikes is consistently tied to outliers in the MoE layers, and the routing mechanism itself appears to exacerbate" them;
  - fix: clamp the linear branch to [−10, 10] and cap the gate at 10, "without compromising performance".
  - **SiTU-GLU** (K3) is a smooth alternative (β1=4, β2=25, |f|≤100) [P].
  - Bounded activations also help FP8/FP4. **ADOPT** clamp (new key).
- **Anticipatory Routing** (DeepSeek-V4) [P]:
  - routing indices come from parameters θ_{t−Δt};
  - auto-triggered after a detected spike, with rollback;
  - ~20% wall-clock overhead only while active.
  - **ADOPT as runbook remedy**, not always-on.
- **Early layers** [P]:
  - DeepSeek-V4 uses hash routing (expert = f(token id)) in the first 3 MoE layers;
  - Kimi Linear, Kimi K3 and Ling-flash use 1 dense first layer;
  - Ling found EL≈1 for dense early layers;
  - Sigma-MoE-Tiny saw collapse in the lowest layers at extreme sparsity (min-loaded expert ≈0 tokens) [P, arXiv 2512.16248].
  - Qwen3.5 keeps MoE everywhere.
  - **ABLATE** `first_dense_layers: 1` (matched active parameters) for M63, where layer 1 sees raw modality embeddings.
- **Quantile Balancing** (K3) [P]: each expert's bias is set from the router-score quantile matching its target load, estimated by histogram across ranks. Needed only at ≥~500 experts. **DEFER**, or ADOPT only with LatentMoE at 256+ experts.
- **Modality-aware routing**:
  - ERNIE 5.0 (text/image/video/audio, trained from scratch) uses modality-*agnostic* routing; experts specialise "by task requirements rather than modality boundaries" [P abstract, arXiv 2602.04705, Feb 2026];
  - ERNIE 4.5 used modality-isolated expert pools [S].
  - M63 already logs `modality_counts`; keep shared routing and add a gate on per-modality load skew.
- Bias freeze for the final ~3% (IMPROVEMENTS) remains reasonable. K3 freezes the bias at inference [P].

### 1.6 Low precision (ADOPT FP8/MXFP8; REJECT NVFP4 pretraining for v1; FP4 via QAT for serving)

**NVFP4 bit overhead (resolves the [U] item)**
- Format [P, arXiv 2509.25149]: E2M1 elements in **16-element blocks** with an **E4M3 (8-bit)** block scale, plus one FP32 per-tensor scale.
- Cost per value [D]:
  - NVFP4: 4 + 8/16 = **4.5 bits** (0.5625 B/param); the per-tensor term is negligible.
  - MXFP4 (32-element blocks, UE8M0 scale): 4.25 bits.
  - MXFP8: 8.25 bits.
  - DeepSeek blockwise FP8 weights (128×128 tiles, FP32 scale): ~8.002 bits; activations (1×128, FP32 scale): 8.25 bits.
- M63 footprint [D]: routed experts ≈ 57.98B of 62.5B parameters.
  - NVFP4 experts + FP8 rest ≈ **37.1 GB**; all FP8 ≈ 62.5 GB; MXFP4 experts ≈ 30.8 + 4.5 GB.
  - So FP4 compresses experts **1.78×** relative to FP8, not 2×.

**Quality**
- 12B hybrid Mamba-Transformer on 10T tokens [P]:
  - NVFP4 against FP8: MMLU-Pro 62.58 vs 62.62;
  - relative loss error <1% in the stable phase, ~1.5% after decay;
  - switching to BF16 at decay narrows the gap;
  - MXFP4 needed 36% more tokens to match NVFP4 at 8B / 1T.
- **Nemotron 3 Super** (120B-A12B LatentMoE, 25T tokens) was pretrained in NVFP4 end-to-end [P]. Kept higher precision:
  - final 15% of the network (BF16);
  - latent projections (BF16);
  - MTP (BF16);
  - QKV and attention projections (BF16);
  - **Mamba output projection (MXFP8, because of NVFP4 underflow)**;
  - embeddings (BF16).
- Side effects [P]:
  - ~3× more zero weight-gradients than BF16 at 1T tokens; 7% of parameters had zero wgrad by the end;
  - expert channel norms collapse (FC1 output channels aligned with FC2 input channels);
  - promoting to MXFP8 for the last stretch improved loss but **no downstream metric**.

**Speed (the deciding factor)**
- Megatron-Bridge issue #6353 (Oct 8 2026), Nemotron 3 Super pretraining on 64 GPUs [P]:
  - NVFP4 **871 vs MXFP8 850 TFLOP/s/GPU on GB300 (+2.5%)**;
  - **616 vs 636 on GB200 (−3.1%)**.
- MXFP8 against BF16 for MoE: +30.2% end-to-end for Llama 4 Scout on GB200 (TorchTitan) [S]; Cursor's custom kernels 1.5× [S]; Marin JAX +7% [S].
- NVIDIA reports Muon's advantage also holds under MXFP8 [P].

**Which parts stay BF16/FP32 in a linear-attention MoE** [P across sources; consolidated D]:
- Embeddings and LM head (FP32 head in RL per IMPROVEMENTS).
- All norms and nonlinearities.
- Router and `shared_expert_gate`.
- Attention softmax plus QKᵀ and SV batched matmuls.
- **GDN/KDA gate projections** — Qwen3.5's FP8 release leaves `linear_attn.in_proj_a`, `in_proj_b` and `conv1d` unconverted [P, Qwen3.5-122B-A10B-FP8 config].
- Short conv.
- Decay/A_log math in FP32 (`gdn.decay_gate_dtype: float32` already; Qwen3.5 ships `mamba_ssm_dtype: float32`) [P].
- Recurrent state never in FP8.
- MTP head; for FP4, also the last ~15% of blocks and any latent projections.
- Master weights, gradient accumulation and optimizer state in FP32.

**Serving FP4 via QAT, with precedent**
- K3: QAT from SFT onward, MXFP4 weights / MXFP8 activations on routed experts only [P].
- DeepSeek-V4: FP4 expert QAT in post-training [P].

### 1.7 Schedule, checkpoint merging and MTP weight (ADOPT merge readouts; ABLATE cosine)

- **Nemotron 3 Super** [P]: WSD, 200B-token warmup, peak 4.5e-4, minus-sqrt decay over the final 5T of 25T (20%) to 4.5e-6.
  - Checkpoint merging (minus-sqrt emulation; 125/250/500B windows; checkpoints every ~25B tokens) beat the raw checkpoint by **2–4 points** on a 12-benchmark average during the stable phase.
  - The gap closes after real decay. Merging "could reach ~4T tokens of compute … roughly 16% of the total pretraining FLOP budget" in avoided decay probes.
  - On 30B-A3B, merges beat 500B decays but not 1–1.5T decays. The final base was itself a 500B merge.
- **WSM** (Ling, arXiv 2507.17634) [P abstract, author]: merging instead of decay beat WSD by +3.5 MATH, +2.9 HumanEval and +5.5 MMLU-Pro. Merge *duration* is the key knob.
- **Kimi K3** [P]: "Our scaling-law study consistently favors cosine decay over WSD". Each schedule needs its own tuned LR and batch, and under those optima cosine reached lower loss. K3 used cosine with 1% warmup.
  - This contradicts IMPROVEMENTS' "WSD adopt". It does not override it, because M63's staged, supply-capped curriculum benefits from WSD's resumability.
- **MTP**: DeepSeek-V4 uses 0.3, then **0.1 from the start of decay** [P]; Nemotron 3 Super uses 0.3 [P]. M63 `lambda_mtp: 0.3` → add 0.1 at decay.
- **Recommendation**:
  - `decay_fraction` 0.1 → 0.2 with a minus-sqrt shape;
  - continuous merge readouts replace decay probes;
  - final base = best of a ~5–10%-of-tokens merge window and the decayed checkpoint;
  - proxy ablation of cosine against WSD with separately tuned LR and batch.

### 1.8 Hyperparameter transfer (ADOPT for the proxy ladder)

- **Jiang, Bordelon, Pehlevan, Hanin**, ICML 2026 (arXiv 2601.20205) [P abstract]:
  - CompleteP extended to MoE (router, experts, expert biases), scaling width, depth, expert count and expert width at *fixed active-expert sparsity*;
  - reliable LR and init transfer from 51M to over 2B parameters;
  - training stability in MoEs is "more sensitive to constant-scale HPs".
- **MSSP** (arXiv 2605.14200, May 2026) [P abstract]: the µP prescription for MoE "does not reliably induce monotonic improvement with scale or robust learning-rate transfer". It proposes a maximally scale-stable parameterisation.
- **Complete(d)P** (Apple, arXiv 2512.22382, Aug 2026 version) [P abstract]: width, depth, batch and duration, plus per-module hyperparameters, transfer to ~600× larger FLOPs with a **1.32× speed-up**.
- u-µP: tensors near unit scale allow plain-cast FP8 with "minimal degradation" [S].
- Hyperball (MuonH) also reduces LR drift (1.4× against 2–4×) [P].
- **Recommendation**: implement the MoE-CompleteP parameterisation in `m63_omni/model` init and multipliers. Run a 3-point proxy ladder at fixed A≈4.6% and G (see 1.2). Per-module LR search for router, experts, GDN/KDA gates and embeddings.

### 1.9 Adaptive compute and zero-compute experts (DEFER)

- LongCat-Flash: zero-computation experts plus a PID-controlled bias give 18.6–31.3B active, averaging ~27B, with "superior performance under the same computational capacity" (a figure; no number in the text) [P, arXiv 2509.01322].
- DTop-p (ICML 2026) claims consistent gains over top-k at equal average FLOPs [S].
- **NuXS** (Dec 2026): null routing removes 42.7% of routed-expert kernel time but cuts step time only **8.43%** [S].
- ERNIE 5.0: cutting top-k to 25% at inference gives >15% decode speed-up with "only minor accuracy loss" after elastic training [P abstract].
- AV positions dominate M63's sequences, so adaptive compute is attractive later. It adds expert-parallel load variance and kernel complexity. **DEFER to v2**; consider elastic top-k (k ∈ {1,2} or {4,8}) training as a cheap hedge.

---

## 2. Updates and contradictions to `docs/IMPROVEMENTS.md`

| IMPROVEMENTS item | New evidence | Change |
|---|---|---|
| "Fine-grained 128×768 top-4 ablate (prior 128/4)"; "Ling: >7× leverage at 3.1%" [S] | Granularity definition now [P]: G = 2·d_model/d_expert. M63 already has EL≈7.6 against dense. G≈11 adds only ~6% [D]. 128×768 top-4 doubles all-to-all bytes. LatentMoE gives granularity at equal comm (+4.6 MMLU-Pro at 8B active [P]) and is used by Nemotron 3 Super and Kimi K3 [P]. | Make it a **3-way ablation including LatentMoE**. Add `routed_scaling_factor`. **Fix proxy sparsity first.** Total-parameter (activation-ratio) increases are the bigger lever if serving memory allows (NVFP4 experts make ~90B fit in ~55 GB [D]). |
| Balancing: aux-free bias + global batch + seq aux 1e-4 + freeze last 3% | Confirmed by DeepSeek-V4 and Nemotron 3 Super with identical coefficients [P]. | Keep. **Add** SwiGLU clamp, the Anticipatory Routing runbook, and a first-layer dense/hash ablation. |
| FP8 blockwise / MXFP8 +13–28% | MXFP8 MoE +30% on GB200 (TorchTitan) [S]. Muon holds under MXFP8 [P]. | Keep. Add the explicit high-precision module list (§1.6). |
| NVFP4 pretraining: "matches FP8 on 12B hybrid [S]; ~2% MoE speedup [GH]" → Defer | Now [P]: 12B/10T MMLU-Pro 62.58 vs 62.62. **Nemotron 3 Super MoE fully NVFP4 for 25T tokens.** Throughput against MXFP8: +2.5% GB300, −3.1% GB200. 3× zero-wgrad underflow. **4.5 bits/value.** | Keep DEFER for pretraining. Move FP4 QAT to **start at SFT** (K3, DeepSeek-V4). |
| Muon: "realistically 1.1–1.25× [U]" | Independent 1.1× at 1.2B [P]; MuonW ~10% and MuonH 20–30% at 1.2B [P]; NorMuon implies ~1.06× at 5.4B [S]; Muon ≥ AdamW at 72B-A8B and scales to 2–3× batch [P]; frontier adoption [P]. | Planning number **~1.1× tokens + 2–3× batch headroom**. Adjust §4's "+ Muon ~17–18 days" row to ~18–19 days unless the batch is raised. |
| CompleteP +12–34% [S] | MoE-CompleteP (ICML 2026) [P abstract]; Complete(d)P per-module 1.32× at ~600× FLOPs [P abstract]; plain µP-MoE LR transfer unreliable [P abstract]. | ADOPT MoE-CompleteP, not plain µP. |
| Measure CBS; ramp to 16M | Laws give 12–22M at 2.1e23 [D]. Peers use 25–75M [P]. Muon removes the need for batch warmup (Qwen3.8-Next [P abstract]). | Target 16M (AdamW) / 32M (Muon) after fits. |
| WSD with 20–30% decay | K3: cosine beat WSD under separately tuned hyperparameters [P]. Nemotron: WSD + merging works; merges ≈ short decays [P]. | Keep WSD for staging. Minus-sqrt shape, merge readouts, cosine control at proxy. `decay_fraction` 0.1 → 0.2. |
| "Encoder freezing / PE-L/14 ViT init" (track A) | Cross-track note: K3 trained its vision encoder **from scratch** with next-token prediction instead of initialising from a pretrained encoder [P]. Nemotron 3 Nano Omni uses pretrained C-RADIOv4-H + Parakeet [P]. | Flag to track A. Not resolved here. |
| (absent) Initialise from open weights | Qwen3.5-35B-A3B-Base (Apache-2.0), Kimi-Linear-48B-A3B-Base (MIT), Nemotron 3 Nano Omni (NVIDIA OMA) [P]. | **New mandatory pilot arm.** |
| UNVERIFIED: "Ling MoE granularity definition" | Resolved [P] (§1.2). | — |
| UNVERIFIED: "NVFP4 bit overhead" | Resolved: 4.5 bits/value; MXFP4 4.25 [D from P]. | — |
| UNVERIFIED: "Muon gain at 5B-active" | Resolved to a range: ~1.05–1.15× equal-batch, plus large-batch headroom [D from P]. | — |

---

## 3. Open questions and what could not be verified

1. **Log bases in Ling Eq. 13** are inferred: log10 for C, log2 for G. This choice reproduces the paper's two stated checkpoints, but the paper does not state them. The law is also extrapolated ~700× in compute and to hybrid linear-attention and multimodal tokens.
2. LatentMoE gains are author-reported only. There is no independent replication, and no Ling-style law exists for latent experts. Its −12% low-concurrency serving throughput needs measuring on M63's 1-GPU path.
3. Qwen3.8-Flash-Next (arXiv 2608.30320) and the Kimi K3 scaling-law curves give no per-component numbers in what I could read; the Qwen paper's full text was not reachable. The Muon "no batch warmup" claim is from the abstract only.
4. NorMuon's 5.4B numbers [S]. DeepSeek LLM η-law coefficients [S]. GLM-4.5/5 Muon details [S]. MXFP8 MoE speedups (PyTorch, Cursor, Marin) [S].
5. Kimi K3's exact LR, batch and token count; the PDF section I read does not give them.
6. Qwen3.5-35B-A3B-Base's pretraining token count and data provenance are undisclosed. The legal fit of Nemotron 3 Nano Omni (NVIDIA OMA, Qwen-distilled) needs counsel.
7. Whether **Muon + NVFP4** or **Muon + KDA gate parameters** need special handling: which KDA parameters Kimi keeps on AdamW is not stated [U].
8. How much licensed-media demand falls when starting from a strong VL base [U]. Only the pilot can answer.
9. The Megatron Core MoE report (arXiv 2603.07685) MXFP8 table was not read, because the document was too long to page within budget.

---

## 4. Concrete recommendations

### 4.1 Config keys
**Existing keys** (change values):
- `training.peak_lr`: set from proxy fits. Prior 3e-4–4.5e-4 (AdamW); Muon via update-RMS matching at 0.18–0.2.
- `training.global_batch_tokens`: 16,777,216 (AdamW) or 33,554,432 (Muon). Keep `batch_ramp_*` for AdamW only.
- `training.decay_fraction`: 0.1 → 0.2.
- `training.schedule`: keep `warmup_stable_decay`.
- `moe.z_loss_coef`: keep 0, but alert on router-logit drift.
- `moe.bias_update_rate: 1e-3` and `moe.aux_loss_coef: 1e-4`: keep (they match DeepSeek-V4 and Nemotron 3 Super).
- `training.lambda_mtp`: 0.3; add a decay value (below).
- `training.precision`: `fp8_blockwise` (H100) or `mxfp8` (B200).

**New keys** (need `m63_omni/config.py` and module changes):
- `moe.routed_scaling_factor` (1.0; ~2.5 if top-k ≥ 4).
- `moe.latent_dim` (0 = off; 1024 for the ablation) and `moe.latent_norm: rmsnorm`.
- `moe.ffn_clamp: 10.0` (SwiGLU linear ±10, gate ≤ 10), or `moe.activation: situ_glu`.
- `moe.first_dense_layers` (0 | 1) or `moe.hash_routed_layers` (0 | 2).
- `moe.bias_freeze_fraction: 0.03`.
- `training.optimizer: muon` and a `training.muon` block: `momentum 0.95`, `update_rms 0.18`, `ns_steps 5–10`, `per_head_qkv: true`, `per_expert: true`. The `adamw_params` group covers embed, head, norms, router, conv1d, decay scalars and gate biases.
- `training.decay_shape: minus_sqrt`.
- `training.lambda_mtp_decay: 0.1`.
- `training.checkpoint_merge: {interval_tokens, windows: [..]}`.
- `training.high_precision_modules` (list per §1.6).

### 4.2 Tournament variants (`configs/tournament/`)
**Prerequisite:** add `proxy_moe_1b.yaml` with `moe: {routed_experts: 64, expert_hidden: 384, top_k: 2, shared_experts: 1}` at d=1024, to match the full model's A≈4.6% and G≈5.3. Run MoE variants on it, not on `proxy_1b3.yaml`. The existing `top4.yaml` also changes active FLOPs, so it is not iso-compute.

| Variant | Settings |
|---|---|
| `moe_fine_128x192_top4` | Proxy analogue of 128×768: E=128, width 192, top-4, scale 2.5 |
| `moe_latent_a4` | latent 256, 256 experts × 384, top-8, RMSNorm |
| `moe_latent_a2` | latent 512, 128 × 384, top-4 |
| `optimizer_muon` | Muon with param groups as in §1.3 |
| `optimizer_muonh` | Hyperball variant |
| `optimizer_muon_2xbatch` | Muon at 2× batch |
| `batch_2x` / `batch_4x` | AdamW controls, LR √-scaled |
| `schedule_cosine` | separately tuned LR and batch, per K3 |
| `ffn_clamp10` | SwiGLU clamp |
| `first_block_dense` | matched active parameters |
| `hash_first2` | hash routing in the first 2 MoE layers |

### 4.3 Pilot gates (add to the pilot plan / `m63_omni/eval/gates.py`)
1. **Init gate (new, decisive).**
   - Arms: the open-weight-init arm (Qwen3.5-35B-A3B-Base or Kimi-Linear-48B-A3B-Base, plus M63 encoders and AV/timeline CPT) against the from-scratch pilot, at matched GPU-hours.
   - Evals: IFEval/BFCL parity, media QA, timeline-edit success, AV grounding, escalation calibration.
   - Decision: adopt init if it wins or ties.
2. **Router health.** Global-batch max/mean expert load < 2.0 after warmup. No expert < 0.2× uniform for > 1K steps. Per-modality load skew logged from `RouterStats.modality_counts`. Zero dead experts. A loss-spike runbook (rollback + Anticipatory Routing).
3. **Optimizer gate.** On a 2-size proxy ladder, adopt Muon if it shows ≥3% token-equivalent gain at equal batch, or no loss at 2× batch, with no more spikes than AdamW.
4. **Precision gate.** FP8/MXFP8 against BF16 loss gap < 0.5% (DeepSeek reported < 0.25%). Monitor the zero-wgrad fraction. Run 128K NIAH with FP8 KV.
5. **Batch gate.** Branched-training critical-batch measurement at 3 checkpoints; raise the batch where CBS allows.
6. **Schedule gate.** Merge readout against the decayed checkpoint at the end of each stage; keep whichever is better.

---

## 5. Sources (URL, title, date)

Primary sources read ([P]):
- https://arxiv.org/abs/2507.17702 — Towards Greater Leverage: Scaling Laws for Efficient MoE LMs (Ling Team) — Jul 2025, v4 Oct 2025; ICLR 2026
- https://arxiv.org/abs/2601.18089 — LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in MoE (NVIDIA) — Jan 27 2026
- https://arxiv.org/abs/2604.12374 — Nemotron 3 Super technical report (NVIDIA) — Apr 2026
- https://arxiv.org/abs/2509.25149 — Pretraining LLMs with NVFP4 (NVIDIA) — Sep 29 2025, v2 Mar 2026
- https://github.com/MoonshotAI/Kimi-K3 (k3_tech_report.pdf; arXiv 2607.24653) — Kimi K3: Open Frontier Intelligence — Jul 27 2026
- https://arxiv.org/abs/2606.19348 — DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence — Jun 19 2026
- https://arxiv.org/abs/2607.20548 — SOAP, Muon, and Beyond: Pushing LLM Pretraining Scales (NVIDIA) — Aug 2026
- https://arxiv.org/abs/2509.02046 — Fantastic Pretraining Optimizers and Where to Find Them — Sep 2025; ICLR 2026
- https://arxiv.org/abs/2606.16899 — Fantastic Pretraining Optimizers II: Hyperball Optimization — Jun 2026
- https://arxiv.org/abs/2510.26692 — Kimi Linear: An Expressive, Efficient Attention Architecture — Oct 30 2025
- https://arxiv.org/abs/2501.11873 — Demons in the Detail: global-batch load-balancing loss (Qwen) — Jan 2025
- https://arxiv.org/abs/2512.16248 — Sigma-MoE-Tiny Technical Report — Dec 2025
- https://arxiv.org/abs/2509.01322 — LongCat-Flash Technical Report — Sep 2025
- https://arxiv.org/abs/2604.19835 — Expert Upcycling (Amazon) — Apr 21 2026 (abstract)
- https://arxiv.org/abs/2502.19261 — Drop-Upcycling — Feb 2025 (abstract)
- https://arxiv.org/abs/2508.15884 — Jet-Nemotron: PostNAS — Aug 2025 (abstract)
- https://arxiv.org/abs/2507.17634 — WSM: Decay-Free LR Schedule via Checkpoint Merging — Jul 2025 (abstract)
- https://arxiv.org/abs/2601.20205 — Hyperparameter Transfer with Mixture-of-Experts Layers — Jan 2026; ICML 2026 (abstract and intro)
- https://arxiv.org/abs/2605.14200 — How to Scale MoE: From µP to MSSP — May 13 2026 (abstract)
- https://arxiv.org/abs/2512.22382 — Completed Hyperparameter Transfer across Modules, Width, Depth, Batch & Duration (Apple) — Aug 2026 version (abstract)
- https://arxiv.org/abs/2601.05034 — How to Set the Batch Size for Large-Scale Pre-training? — Jan 2026 (intro)
- https://arxiv.org/abs/2510.05491 — NorMuon — Oct 2025; ICML 2026 (abstract)
- https://arxiv.org/abs/2610.37062 — EnergyCal: Taming Loss Spikes in Muon-Family Optimizers for Sparse MoE — Oct 28 2026 (abstract)
- https://arxiv.org/abs/2608.30320 — On the Design of Qwen3.8-Next Architecture — Aug 31 2026 (abstract only)
- https://arxiv.org/abs/2602.04705 — ERNIE 5.0 Technical Report — Feb 5 2026 (intro)
- https://arxiv.org/abs/2604.15804 — Qwen3.5-Omni Technical Report — Apr 20 2026 (abstract)
- https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base and https://huggingface.co/Qwen/Qwen3.5-35B-A3B — model card and config — Feb–Nov 2026
- https://huggingface.co/Qwen/Qwen3.5-122B-A10B-FP8 — config (FP8 modules_to_not_convert) — Apr 2026
- https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash — config — Jun 2026
- https://huggingface.co/moonshotai/Kimi-K3 — config — Dec 2026
- https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Base — card (MIT) and config — Jan 2026
- https://huggingface.co/inclusionAI/Ling-flash-base-2.0 — config — 2025
- https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16 — model card — Apr 28 2026
- https://github.com/NVIDIA-NeMo/Megatron-Bridge/issues/6353 — NVFP4 vs FP8-MX throughput for Nemotron 3 Super — Oct 8 2026

Secondary sources ([S]):
- https://pytorch.org/blog/mxfp8-training-for-moes-1-3x-training-speedup-vs-bf16-for-llama4-scout-on-gb200-cluster-using-torchao-and-torchtitan/ — MXFP8 MoE 1.3× (TorchTitan) — 2025/26
- https://cursor.com/blog/kernels — 1.5× faster MoE training with MXFP8 kernels
- https://github.com/marin-community/marin/issues/7282 — MXFP8 on Blackwell experiments (Marin)
- https://arxiv.org/abs/2505.23971 — Critical Batch Size Revisited (AI2) — May 2025; NeurIPS 2025
- https://arxiv.org/abs/2611.18956 — Supercharging Olmo-core for Efficient MoE Training — Nov 2026
- https://arxiv.org/abs/2512.13996 — DTop-p MoE — ICML 2026
- https://arxiv.org/abs/2612.27681 — NuXS: Efficient Execution of Adaptive-Compute MoEs — Dec 2026
- https://arxiv.org/abs/2602.15763 — GLM-5 — Feb 2026
- https://arxiv.org/abs/2508.06471 — GLM-4.5 — Aug 2025
- https://arxiv.org/abs/2407.17465 — u-µP — ICLR 2025
- https://arxiv.org/abs/2603.07685 — Scalable Training of MoE Models with Megatron Core — Mar 2026 (not read in full)
- https://arxiv.org/abs/2512.20856 — NVIDIA Nemotron 3 white paper — Dec 2025 (NVFP4 MoE <0.6% loss gap claim, snippet only)
