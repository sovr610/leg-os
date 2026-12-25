# Track A — Backbone architecture: hybrid linear + sparse attention, residual stream, n-gram memory

*Research date 2026-12-25. Baseline compared against: `configs/full.yaml`, `configs/recommended.yaml`,
`docs/IMPROVEMENTS.md` (2026-11-01 snapshot). Nothing in the repository was edited.*

Tags: **[P]** read in the primary source (paper text, tech-report PDF, config.json, model card, source code);
**[S]** search snippet / secondary only; **[U]** unverified or conflicting; **[D]** my arithmetic from M63's
configs. Unless stated otherwise, all results are **author-reported** (no independent replication).

Access notes: arxiv.org and several blogs could not be reached from this environment. Full text was read through the
Hugging Face paper mirror. The Qwen3.8-Next and Kimi K3 tech-report PDFs came from the labs' GitHub repos. Configs
came from HF model repos. Where only an abstract was available, the tag says so.

---

## 0. The December 2026 landscape in one table

All values are from config.json or model cards [P] unless marked.

| Model (date) | Total / active | Token mixer and ratio | Global layer type | KV / head dim | Recurrent value width ÷ hidden | Residual stream | Extra |
|---|---|---|---|---|---|---|---|
| **Qwen4-35B-A3B** (2026-12-03/08) | 35B / 3B + 20B n-gram + 2B MTP | GDN : QSA = 3:1, 40 layers | **Qwen Sparse Attention** (budget 2048 tokens, 4× key compression, 4-head MQA indexer) | 16 q / 2 kv, d=256, RoPE 64 dims | 32 v-heads × 128 = 4096 ÷ 2048 = **2.0×** | **Gated Residual, 4 branches**, rank 256 | n-gram embedding at layer 2 (2- and 3-grams, 8 hash heads each, ~10M rows per head); untied; 256 experts, top-8 |
| **Qwen3.5-397B-A17B** | 397B / 17B | GDN : full = 3:1, 60 layers | gated GQA | 32 q / 2 kv, d=256, 25% RoPE | 64 × 128 = 8192 ÷ 4096 = **2.0×** | pre-norm | untied |
| **Qwen3.5-122B-A10B** (closest in size to M63) | 122B / 10B | 3:1, 48 layers | gated GQA | 32 q / 2 kv, d=256 | 8192 ÷ 3072 = **2.7×** | pre-norm | untied |
| **Kimi K3** (2026-07-27) | 2.78T / 104B | KDA : MLA = 3:1, plus a final MLA layer (69 + 24) | Gated MLA, **NoPE**, full-rank sigmoid gate | MLA latent 512 + 64 | 96 × 128 = 12288 ÷ 7168 = **1.7×** | **Block AttnRes** (8 blocks of 12 layers) | KDA decay **lower-bounded at −5**; full-rank KDA output gate; LatentMoE 896/16 |
| **GLM-5.3-Flash** (2026-10-15) | 320B / 18B, native multimodal | KDA : DSA = 3:1, 45 layers | DeepSeek Sparse Attention on MLA (top-2048, 4× key pooling), NoPE | MLA | 64 × 128 = 8192 ÷ 4096 = **2.0×** | **mHC ×4** | KDA gate lower bound −5; ViT 24 layers × 1024, patch 14 (the same shape as M63's ViT) |
| **Ling-3.2-flash** (2026-12-23) | 560B / 25B, native multimodal | KDA : MLA = **7:1** (63 + 9) | Gated MLA, partial RoPE (YaRN to 1M) | MLA | 64 heads at hidden 4096 (**~2×**) [P config; head mapping inferred] | pre-norm | KDA lower bound −5, no LoRA on the gates |
| **MiniMax-M3** (2026-11) | — | **no linear layers**: GQA with MSA in layers 4–60 | MSA: 128-token blocks, top-16 (2048 tokens) | 64 q / 4 kv, d=128 | n/a | pre-norm | first 3 layers dense |
| **MiniMax-M4** (2026-12-07) | 2.74T / 66B | **pure sparse**: MSA2 in every layer | MQA with 1 shared KV head of d=256; 16-token blocks, top-128 (2048 tokens); 4× compressed indexer | 128 q / 1 kv | n/a | — | KV offloaded to SSD |
| **DeepSeek-V4** (2026-06-19) | 1.6T / 49B and 284B / 13B | CSA + HCA (compressed sparse + heavily compressed dense) | DSA-style | — | n/a | **mHC** | no Engram in V4 [P abstract; S for "no Engram"] |
| **Nemotron-3.5-Lightning-30B-A3B** | 30B / 3B | Mamba-2 : attention ≈ 23:6; no attention in the last 9 layers | GQA | 32 q / 2 kv | — | pre-norm | MTP layer is attention |
| **MiniCPM-SALA** (2026-02) | 9B dense | Lightning : InfLLM-v2 sparse = 3:1, placement chosen by a layer-selection algorithm (first layer and last 3 layers sparse) | sparse attention, **NoPE**; linear layers use RoPE ("HyPE") | 32 q / 2 kv | 1× | — | converted from a Transformer at ~25% of from-scratch cost |
| **Arcee Trinity-Large** | — | SWA(4096) : full = 3:1 | GQA | 48 q / 8 kv | n/a | — | not a linear hybrid |
| **M63 (full / recommended)** | 62.5B / 5.0B | GDN→KDA : GQA = 3:1, 48 layers | gated GQA, 32 q / 8→4 kv, d=128, RoPE 32 dims | — | 16 × 128 = 2048 ÷ 4096 = **0.5×** | pre-norm | tied embeddings |

**What the frontier converged on by December 2026:**
- a 3:1 linear : global ratio (7:1 at Ling's 560B scale);
- KDA or GDN as the recurrent mixer;
- the global layers made sparse with a ~2048-token budget (QSA, DSA, MSA and MSA2 all landed on 2048) and a compressed indexer;
- a widened or attention-routed residual stream (GR, mHC, AttnRes);
- untied embeddings;
- 2 KV heads;
- recurrent value width of **1.7–2.7× hidden**.

M63 matches the first two. It is an outlier on recurrent width (0.5×), on residual design, and on tied embeddings.

---

## 1. Top findings, ranked by expected impact on M63

### 1.1 M63's recurrent mixer is 3–5× narrower than every peer, and the proxy hides it (new finding)

**Evidence [P, configs]:**
- At hidden 4096, Qwen3.5-397B, GLM-5.3-Flash and Ling-3.2 all use 64 value heads × 128 = **8192** recurrent value width.
- Qwen3.5-122B-A10B uses 8192 at hidden 3072; Qwen4-35B uses 4096 at hidden 2048; Kimi K3 uses 12288 at 7168; Kimi Linear 48B uses 4096 at 2304.
- M63 uses `gdn.heads: 16 × 128 = 2048` at hidden 4096, i.e. **0.5× hidden**.
- Its recurrent state is 36 × 16 × 128 × 128 × 2 B = 18 MiB. Qwen3.5-122B's is 36 × 64 × 128² × 2 B = 72 MiB.
- Mechanistic work supports giving the recurrent layers capacity. In Qwen3.5 and Granite-4 hybrids, the linear layers construct the retrieval *query* that the softmax layers then look up ("Encode–Address circuit"; transplanting that state redirects retrieval in 0.97–0.99 of cases) [P abstract, 2611.01909, 2026-11-01].
- No paper isolates value-head count at scale. This is design consensus, not an ablation [U].

**Proxy mismatch [D]:**
- `proxy_1b3.yaml` has `gdn.heads: 8 × 128 = 1024` at hidden 1024 (1.0×). `proxy_300m` is also 1.0×.
- The full model halves that ratio, so every mixer result from the tournament is measured at twice the relative recurrent width the 62B model will have.

**Cost [D]:**
- Grouped value heads (Qwen-style: keep 16 key heads, raise value heads to 32): adds v-proj 4096×2048, output projection 2048×4096 and the gate's up-projection. That is **+17M params per layer → +0.61B active (5.0 → 5.6B, +12%)** with the low-rank KDA gate, and about +0.9B with a full-rank gate (matching IMPROVEMENTS' estimate).
- Matching peers at 64 value heads costs about +1.8B active (+37%), too much without trimming the MoE.
- The state goes 18 → 36 MiB, which is negligible next to 1.5–3 GiB of KV at 128K.

**Recommendation: ABLATE, top priority, and fix the proxy.**
- Add `gdn.value_heads` (new key; key heads stay at `heads`).
- Run three arms at proxy scale: 0.5× (`heads: 4`, the current full-model ratio), 1× (current proxy), and 2× grouped value heads.
- Run them **iso-active**: trim `moe.expert_hidden` about 1536 → ~1190 at full scale to pay for +0.6B, and report the un-trimmed arm too.
- Prior: adopt `value_heads: 32` at full scale if 1× beats 0.5× at the proxy.

### 1.2 Upgrade the residual stream: the biggest new backbone lever of 2026 (IMPROVEMENTS had AttnRes as a ★ ablation)

**Evidence:**
- **Qwen Gated Residual (GR)**, 25B-A3B MoE, 560B tokens [P, Qwen3.8-Next report Tab. 5]:

  | Residual | Loss | Average of 9 benchmarks |
  |---|---:|---:|
  | Pre-norm | 1.617 | 50.91 |
  | mHC (static) | 1.596 | 52.49 |
  | mHC (dynamic) | 1.594 | 54.47 |
  | **GR** | **1.590** | **54.66** (+3.75 over pre-norm) |

  Further detail from the same report:
  - Widening alone (4 branches, static scalars) cuts loss by about 0.01 at 400B tokens.
  - GR made the 4×-optimal learning rate stable where Qwen3.5 spiked. The full run had **no loss spikes and no QK-clip**.
  - The model learns one "long-range branch" that carries layer-0 output to the softmax-attention layers (layer-0 GDN → layer-15 attention share goes 0.020 → 0.138).
  - A cheaper sparse-read variant looked free in pre-training but **degraded after post-training**, so it was dropped.
- **GR vs AttnRes, head to head** (Qwen's measurement; Qwen designed GR, so possible bias) [P Tab. 6], 28 layers:

  | Residual | Loss |
  |---|---:|
  | Pre-norm | 1.789 |
  | Block AttnRes, 4 sublayers per block | 1.773 |
  | Block AttnRes, 2 sublayers per block | 1.770 |
  | Full AttnRes | **1.762** |
  | GR | **1.762** |

  At 48 layers: Block AttnRes (4 per block) 1.711 vs GR 1.707. GatedNorm (an elementwise low-rank sigmoid gate after RMSNorm) lowers every variant's loss by 0.002–0.005.
- **Adopted in production:** Kimi K3 ships Block AttnRes (N=8; "N≈8 recovers most of the benefit across scales") [P K3 §2.2]. DeepSeek-V4 and GLM-5.3-Flash ship mHC [P]. Qwen4 ships GR [P].
- **MSAR** (Multi-Stream AttnRes), 18B and 28B MoE: iso-loss compute speedup 1.58× vs 1.35× for AttnRes and 1.30× for mHC [P abstract, 2610.13630, 2026-10-09].
- **Caveat:** AttnRes's depth-softmax worsens attention sinks and outliers and hurts W8A8/W4A4 robustness (OASIS paper) [P abstract, 2605.17887]. This matters for M63's FP8 and NVFP4 serving plan.

**Cost for M63 [D]:**
- **Block AttnRes** adds about 0 parameters (one d-vector pseudo-query per layer) and O(N·d) memory per token: 8 × 4096 × 2 B = 64 KB of activations per token.
- **GR at the Qwen rank (d/8 = 512):** about 16.8M params per module × 96 modules (separate modules for attention and MLP) = **1.6B active, +32%**. That is far too expensive at 5B active. At rank 128–256 it costs +8–16%, plus 4× residual memory traffic (Qwen stores the branches in FP8).
- **mHC ×4:** cheap in parameters (about 0.4M per module) but the same 4× residual traffic, plus Sinkhorn normalisation.

**Recommendation: ABLATE, top priority.**
- New `residual:` section, `kind: prenorm | block_attnres | gated_residual | mhc`.
- Prior: **Block AttnRes with `blocks: 8`** as the cheap first bet for a 5B-active model. GR at `branches: 4, rank: 256` and mHC ×4 as iso-FLOP arms.
- Add GatedNorm as a sub-arm.
- Gate on post-SFT evals (Qwen's sparse-read lesson) and on FP8 robustness (the OASIS caveat).

### 1.3 Sparse attention in the 12 global layers is now the standard path, and Qwen4 is the template

**Qwen Sparse Attention (QSA)** — Qwen3.8-Flash-Next, 125B-A6B; shipped in Qwen4 [P report §2.1.2].
- **Design:**
  - MQA indexer with 4 query heads and 1 key head, d=128, RoPE on 64 dims.
  - Keys are average-pooled in blocks of r=4 before scoring; the query is scored against complete blocks.
  - Token budget K=2048, so up to 512 blocks, plus the incomplete tail block.
  - Indexer cost falls from O(n²) to O(n²/r).
  - Applied to all full-attention layers and to the MTP layer. MTP reuses the top-k indices across draft steps.
- **Training:** QSA is introduced only at **continued pre-training (256K sequences)** after dense pre-training.
  - Stage 1: KL-distil the dense attention (max-pooled to blocks) into the indexer, indexer only: 1000 steps × 8 × 256K ≈ 2B tokens.
  - Stage 2: joint sparse training, 8000 steps × 96 × 256K ≈ **201B tokens** [D from the stated numbers], LR 2.5e-5. Loss gap to dense about 1e-4.
  - Applying the indexer straight after dense initialisation causes "a clear performance drop" that joint training recovers.
- **Quality vs full attention:**

  | Benchmark | Full attention | QSA |
  |---|---:|---:|
  | Short-context average (8 benchmarks) | 75.9 | 76.8 |
  | RULER ≤128K | 99.84 | 99.89 |
  | RULER 128–256K | 99.81 | 99.62 |
  | MRCR-8 needle @128K | 97.14 | 95.98 |
  | MRCR-8 needle @256K | 94.20 | 93.00 |
  | MRCR-8 needle @512K | 30.66 | 40.53 |
  | MRCR-8 needle @1M | 20.71 | 26.44 |

  So at M63's **128–256K the effect is roughly neutral** (about −1.2 MRCR); gains appear only past 512K.
- **Speed:** kernel speedups start at 64K and reach 7.6× (prefill) and 4.9× (decode) at 1M.
- **Indexer variants:** 4× compression matched full attention at 0.25 relative indexer latency. Cross-layer IndexShare stayed below baseline at 0.5, because index similarity across layers is low in hybrids.

**Other systems:**
- **MSA**, 109B multimodal MoE, 3T tokens from scratch: on par with GQA; 14.2× prefill and 7.6× decode at 1M on H800 [P abstract 2606.13392].
- **MSA2 / M4:** sparse from scratch at 24K; shared-KV MQA; 16-token blocks [P 2612.11484].
- **DeepSeek-V4:** dense for the first 1T tokens, sparse introduced at 64K [S].
- **GLM-5.3-Flash:** KDA + DSA at 3:1 [P config].
- **Oracle study** on Qwen3.5 GQA layers (independent of Qwen): an attention-mass top-k oracle stays within 0.48 points of dense on RULER 4K–100K [P abstract 2606.07703].
- **20 models, 5 families:** robust to inference-time decode sparsity, including multi-hop and agentic coding [P abstract 2605.24168, position paper].

**M63 effect [D]:**
- **Decode at 128K:**
  - Dense, `kv_heads: 4` in BF16: each sequence reads 12 layers × 131072 × 2 KiB = 3 GiB of KV per step.
  - QSA-style: 12 × (2048 × 2 KiB + 32768 compressed keys × 64 B) ≈ 72 MiB per step, about **40× less KV traffic**.
  - With 5 GB of FP8 active weights shared by about 13 sequences, bytes per token-step fall about 3.6 GB → 0.45 GB, so the bandwidth-bound decode floor drops about 5–8×.
  - KV *capacity* is unchanged unless KV is offloaded (MiniMax MFlashKV and DeepSeek both offload to SSD once attention is sparse).
- **Prefill at 128K:** attention is about 54% of FLOPs (IMPROVEMENTS). The attention-core FLOP ratio is about 21× at an average position of 64K, but realised kernel gains are much lower. Expect about 1.4–1.8× end-to-end.
- **Short context:** when n ≤ 2048, QSA selects every token, so behaviour is identical to dense.
- **Extra state:** indexer params about 31M in total; indexer key cache about 32–64 B per token per layer, under 3% of KV.

**Recommendation:** upgrade from "ablate as a Stage C conversion" to **ADOPT as the planned Stage C/D conversion, behind a parity gate**. The dense checkpoint stays as the fallback.
- **Spec:** `attention.sparse: {kind: qsa, budget_tokens: 2048, compress_ratio: 4, indexer_heads: 4, indexer_head_dim: 128, indexer_rope_dims: 64}`.
- **Schedule:** about 1–2B tokens of indexer distillation at the start of Stage C's 128K phase, then about 100–150B joint tokens across late Stage C and Stage D (0.5T total).
- **Gate:** RULER and MRCR-8 at 128K and 256K within 1.5 points of dense; the video-QA long-context suite within 1 point.
- **Not testable at the 4K text proxy**, so this belongs in the pilot.

### 1.4 KDA stays the right mixer; adopt Kimi K3's two KDA fixes; downgrade GDN-2 to DEFER

**KDA keeps winning or being chosen:**
- Kimi K3 (2.8T), Ling-3.2 (560B, 7:1) and GLM-5.3-Flash (320B) all ship KDA [P configs]. Qwen stays on GDN, with its own FlashQLA kernels (MIT; 1.7–3.1× forward and up to 4.4× backward over FLA Triton, **GDN only**) [P].
- KDA now has **FlashKDA** (CUTLASS, **MIT**), auto-dispatched as an FLA backend [P K3 §5.1, LICENSE].
- Independent ETH study, 350M / 15B tokens, hybrid 2:1 [P 2607.07953, 2026-07-08]:

  | Mixer (hybrid, Muon) | Final validation loss |
  |---|---:|
  | **KDA** | **2.273** (best) |
  | DeltaNet | 2.299 |
  | GDN-2 | 2.345 |

  Further findings from the same study:
  - Muon improved every architecture.
  - The best learning rate depends on the mixer: about 1e-3 for AdamW with DeltaNet and GDN vs about 3e-4 for the others. **Compare mixers only after a per-mixer LR sweep.**
  - Single seeds, small scale.

**GDN-2** [P 2605.22791, NVIDIA, 2026-05-21]:
- 1.3B / 100B FineWeb-Edu tokens, **hybrid with a 2K sliding window, trained at 4K**. Average: GDN-2 53.97, KDA 52.68, GDN 52.25, Mamba-3 MIMO 52.72.
- Best on multi-key NIAH ≤8K. The erase gate carries most of the gain.

**Stable GDN-2** [P 2611.34051, 2026-11-25]:
- GDN-2's asymmetric erase is non-normal. It produces **training failures at 64K context** in both pre-training and post-training, with state entries above 1e36 even in runs that finish.
- The symmetric fix gains +6.80 RULER@128K (pure recurrent) and +0.62 downstream (hybrid) at 1.6B.

**Licensing (resolves an IMPROVEMENTS open item) [P]:**
- The official `NVlabs/GatedDeltaNet-2` code is under the **NVIDIA Source Code License-NC** ("non-commercially … research or evaluation purposes only").
- FLA added `fla/ops/gdn2` in May 2026. Its files (`chunk.py`, `fused_recurrent.py`, `naive.py`, `__init__.py`) carry **MIT headers** and contain no NVIDIA notice.
- The paper itself is CC BY 4.0. This is not legal advice; patents are not addressed.

**Kimi K3's KDA changes [P K3 §2.1.1]:**
1. **Lower-bounded decay**: g = −5·sigmoid(e^A·z) instead of −e^A·softplus(z). Every retention factor stays above e^−5. This lets all chunk tiles run as dense Tensor-Core matmuls, removing the slow diagonal path, and bounds BF16 range. Ling-3.2 (`kda_lower_bound: -5`) and GLM-5.3 (`gate_lower_bound: -5.0`) do the same.
2. **Full-rank sigmoid output gate** instead of low rank.

M63's `model/kda.py` uses the unbounded softplus decay and a low-rank gate.

**Others:**
- **Complex KDA** [P abstract 2609.24797, 2026-09-22; the NeurIPS venue is unverified]: gates in [−1, 1] and β in [0, 2] reach DeltaProduct-2 state tracking, with language modelling "similar to KDA" → DEFER.
- **FG²-GDN** [S, EMNLP 2026]: a channel-wise β; GDN-2 reports beating it → DEFER.
- **Muir** and **Sparse Delta Memory** (Nov/Jul 2026): research only → DEFER.

**Recommendations:**
- KDA stays the default.
- **ADOPT** a new key `gdn.kda_decay_lower_bound: -5.0`. It is low risk, already used by three production models, and gives a kernel speed-up.
- **ABLATE** `gdn.kda_full_rank_gate: true`: +7.6M params per layer → +0.27B active [D].
- **GDN-2 → DEFER.** If it is ever tested, use the Stable GDN-2 form and the MIT FLA kernel, and train at ≥64K.
- Swap the GDN control arm's SiLU output gate for sigmoid. Qwen reports "consistent improvements" with a bounded sigmoid gate [P]; M63's `model/gdn.py` uses `F.silu(g_proj(x))`.

### 1.5 N-gram embedding (Engram / Qwen4 "n-gram embedding"): promising, with contested iso-parameter gains; ABLATE in extra-parameter mode

**What it is [P, Engram paper + transformers `qwen4_exp`]:**
- 2- and 3-gram suffixes of token IDs are multiplicative-XOR-hashed by K heads into prime-sized tables, and the rows are concatenated.
- A context-aware sigmoid gate uses the current hidden state as query and the memory as key and value.
- A short dilated causal convolution follows, then the result is added to the residual at one early layer.
- Qwen4's version: 16 heads (8 per order) × ~10M rows × 128 dims at layer 2 → **20B params**. Only 16 rows are read per token. Ablations used 300 tokens per active parameter.
- Qwen4 computes the n-gram IDs from the raw input IDs, so in its multimodal model, **image and video positions hash placeholder IDs** [P code]. That is a working precedent for M63's media positions.
- Training: tables sharded, with an all-to-all exchange; Adam, no weight decay.
- Serving: indices are known before the forward pass, so rows can be **prefetched from host DRAM**. A 100B-param table offloaded costs **<3% throughput** (2.8% on an 8B dense model, H800) [P Engram Tab. 4].

**Gains:**
- **Engram** (DeepSeek/PKU, 2026-01-12) [P 2601.07372]: iso-param and iso-FLOP with MoE-27B (3.8B active, 262B tokens, mHC backbone, Muon). Moving 5.7B params from experts (72 → 55) into Engram gave:
  - MMLU 57.4 → 60.4; BBH 50.9 → 55.9; ARC-C 70.1 → 73.8; HumanEval 37.8 → 40.8; MATH 28.3 → 30.7;
  - multi-query NIAH 84.2 → 97.0 at iso-loss.
  - U-shaped allocation with the optimum at about 20–25% of the sparse budget.
  - Layer 2 was the best single placement. **Removing multi-branch (mHC) integration was among the largest regressions.**
  - Turning Engram off at inference keeps only 29–44% of factual-knowledge scores.
- **Qwen** [P report §2.3]:
  - **Under a fixed total-parameter budget**, trading experts for n-gram slots gave "**no clear improvement over the MoE-only baseline**" downstream (Tab. 8). That contradicts Engram's iso-param claim.
  - **With extra parameters**, scaling n-gram vocabulary from 20× to 200× lowered loss monotonically (1.585 → 1.526), but benchmarks saturated around 50× (Tab. 9).

    | Benchmark | No n-gram | 50× n-gram vocabulary |
    |---|---:|---:|
    | MMLU | 62.8 | 64.7 |
    | GSM8K | 59.2 | 64.0 |
    | BBH | 53.4 | 57.6 |
    | MATH | 32.5 | 37.3 |

  - Placement mattered little, and one layer was enough.
  - Token normalisation, non-uniform orders and frequency partitioning gave "no consistent gains".
- **Memory Grafting** (Tsinghua/MSRA) [P abstract 2605.20948]: at 2.8B, vanilla Engram gave only **+0.48** average (51.95 → 52.43) over MoE. Its own offline-memory method gave 53.86. The authors call from-scratch Engram "expensive and sometimes ineffective".

**Fit for M63 (62B / 5B) [D]:**
- Active cost is negligible: W_K and W_V are about 34M params.
- A 16 × 2.5M × 256-dim table is about 10B params (about 20 GB BF16) in host DRAM. Per-token reads are about 8 KB; prefill of 128K tokens moves about 1 GB over PCIe (about 20–40 ms).
- Training adds about 16 B per table param of optimiser and master state: about 160 GB over 256 GPUs.
- It fits the 1-GPU FP8 replica plan. **Whether vLLM/SGLang host-offload Qwen4's table is unverified [U].**
- Likely benefit: formulaic text (JSON keys, tool names, schema fragments, entities) and knowledge.
- Risks:
  - the gain may need a multi-branch residual (see 1.2);
  - media positions get nothing;
  - tables are tokenizer-locked (fine if the tokenizer is fixed now for OPD);
  - pre-training loss overstates benefit (Qwen).

**Recommendation: ABLATE, medium priority, after the residual decision.**
- New `ngram:` section with `layer: 2` (a KDA layer; Qwen requires a linear layer), `orders: [2, 3]`, `heads_per_order: 8`, about 40–50× vocabulary per head, `offload: host`.
- Test in **extra-parameter** mode, not iso-param.
- Score on downstream metrics and BFCL/JSON validity, not loss.

### 1.6 Hybrid failure modes, and what actually mitigates them

**Evidence:**
- **Post-training breaks recall ("Attention Amnesia")** [P abstract 2606.11052, 2026-06-09; EMNLP 2026]:
  - CoT-SFT degrades NIAH in hybrid linear models; for example HypeNet-9B NIAH-S2@256K falls 67.2% → 9.4%.
  - The cause is a short-range bias in the gradients of the softmax layers' W_Q and W_K.
  - **QK-Restore**: copy only W_Q and W_K back from the pre-SFT checkpoint, at zero cost. On HypeNet-5B, S3@256K goes 65.4 → 76.4 with reasoning intact.
  - The tested models were *distilled* hybrids, not natively pre-trained ones [U for M63].
- **Pre-training metrics miss post-training failures** — three separate Qwen findings [P]:
  - NoPE globals were indistinguishable in pre-training but gave a "substantially higher rate of endless generation after post-training";
  - sparse GR reads degraded after post-training;
  - the n-gram loss/benchmark mismatch.
- **Hybrids converge given enough training.** Efficient-mixer choice mainly changes *how fast* long-context retrieval emerges. Retrieval is carried by the full-attention layers [P abstract 2606.15378].
- Language-modelling quality does not predict recall in hybrids [S 2507.06457].
- **Theory:** a hybrid with L−1 full-attention layers plus ~(2/3)L² linear layers cannot do (L+1)-step sequential function composition that L+1 full-attention layers can [P abstract 2602.01763]. This is a depth argument for keeping global layers distributed through the stack.
- **Mitigations seen in shipped models [P]:**
  - keep 3:1 (7:1 only at 560B scale);
  - end on a global layer (K3 adds an extra final MLA; M63's pattern already ends on attention at layer 48);
  - widen the recurrent state (1.1);
  - multi-branch residual paths that carry early-layer output to the attention layers (GR analysis);
  - long-context data synthesised so the answer needs scattered evidence (K3 permutes and concatenates multimodal documents) [P K3 §3.4].
- **MiniMax update [P configs/papers, S blog]:** M3 and M4 did *not* return to linear attention. They went pure sparse softmax (MSA, then MSA2), citing infrastructure and precision. Qwen, Moonshot, Zhipu and Ant all shipped linear hybrids in H2 2026.

**Recommendations:**
- **ADOPT (evaluation protocol):** every backbone tournament arm gets a short SFT pass, then post-SFT scoring of:
  - multi-key NIAH and variable tracking at 32–64K (pilot: 128K);
  - an endless-generation / termination rate;
  - BFCL and JSON validity.
- **ADOPT:** QK-Restore as a cheap post-SFT repair to try if long-context recall regresses.
- **ADOPT (data):** Stage C synthetic tasks that need scattered evidence (timeline edits referring to distant media).

### 1.7 Small, low-risk config changes

| Change | Evidence | M63 effect [D] | Rec. |
|---|---|---|---|
| **Untie embeddings** (`model.tie_embeddings: false`) | All 10+ peer configs ≥9B in §0 are untied [P] | +0.537B resident, 0 extra active FLOPs; +0.54 GB in FP8 | **ADOPT** (was "ablate") |
| **kv_heads 4 → 2** | Qwen3.5-122B/397B, Qwen4, Nemotron-3.5, MiniCPM-SALA all use 2; MiniMax M4 uses 1 shared KV head with 128 q heads [P] | 24 → 12 KiB/token BF16 (6 KiB FP8) | Keep 4 in `recommended.yaml`; **ABLATE 2 at the pilot**. The proxy cannot express 16:1 with 8 q heads. |
| **Keep partial RoPE** (`rotary_dims: 32`); NoPE is contested | NoPE: Kimi Linear/K3, GLM-5.3, MiniCPM-SALA; NoPE helps SWA hybrids [P 2606.15378]. RoPE: Qwen (endless generation with NoPE after post-training), Ling-3.2, MiniMax M4 [P] | — | Keep RoPE. **ABLATE** `rotary_dims: 0` **only with post-SFT termination rate as the gate.** IMPROVEMENTS' Kimi NoPE RULER evidence stands, but the case is weaker than reported. |
| Gated attention, kept | All peers gate attention output except MiniMax M3; K3 uses a full-rank channel-wise sigmoid gate [P] | — | Keep. GDN arm: SiLU → sigmoid gate. |
| Recurrent state dtype FP32 | Qwen3.5/4 `mamba_ssm_dtype: float32`; Nemotron `mamba_ssm_cache_dtype: float32` [P] | 18 → 36 MiB | Confirms IMPLEMENTATION.md's FP32 reference |
| First attention layer dense when sparse | MiniMax M3 keeps its first 3 layers dense [P] | — | Optional detail of 1.3 |
| GLM-5.4 "Loop Transformer" (2026-12-23) | `glm_loop`: 26 prelude + 28 looped × 2 cycles + 24 coda layers; `loop_swa_window: 128`; claimed "comparable to 2–3T models" [P config/README; semantics U] | First flagship precedent for M63's optional looped second pass | Keeps the `loop_second_pass` arm alive; study its SWA-in-loop trick [U] |

---

## 2. What new evidence updates or contradicts in IMPROVEMENTS.md

1. **GDN → KDA (Adopt): confirmed and strengthened.**
   - K3 (2.8T), Ling-3.2 (560B) and GLM-5.3 (320B) ship KDA.
   - FlashKDA is MIT. ETH found KDA+Muon best at 350M.
   - **Add** K3's lower-bounded decay (and its tile-kernel benefit) and, as an ablation, the full-rank gate.
2. **Keep 3:1: confirmed** by Qwen4, K3, GLM-5.3 and MiniCPM-SALA. Ling-3.2 runs 7:1 at 560B, so keep the `ratio_7to1` arm.
3. **GDN-2 "ablate": contradicted → DEFER.**
   - It fails numerically at 64K (Stable GDN-2).
   - It lost to KDA in the independent 350M study.
   - The original evidence was a 4K-trained SWA hybrid.
   - **License item resolved:** official code NVIDIA-NC; the FLA `ops/gdn2` port is MIT-headed [P].
4. **NoPE globals "ablate": weakened.** Qwen's post-training endless-generation finding is direct negative evidence. Ablate only with a post-SFT termination gate.
5. **AttnRes "ablate ★": upgrade to top priority**, widened to the residual-stream family (Block AttnRes, GR, mHC).
   - New numbers: GR +3.75 average at 25B-A3B / 560B; Full AttnRes ≈ GR in loss; MSAR 1.58× vs AttnRes 1.35× vs mHC 1.30×.
   - **Correction to the cost picture:** GR at rank d/8 costs about 32% extra active parameters at M63's d=4096.
6. **Value heads 32 "ablate ★": upgrade to top priority.** M63's recurrent width is 0.5× hidden vs 1.7–2.7× in every peer, and the proxies run at 1×, so tournament mixer results are mis-scaled.
7. **Untied embeddings "ablate": → ADOPT** (peer unanimity, trivial cost).
8. **kv_heads 4 + FP8 (Adopt; ablate 2): confirmed.** kv=2 is now the modal hybrid choice.
9. **Block-sparse attention at Stage C (ablate ★★): → planned conversion, with a parity gate.**
   - Qwen4/QSA proves the dense-pretrain → CPT-conversion recipe in production.
   - Quality at 128–256K is about neutral; the main win is decode KV bandwidth (about 40× fewer KV bytes per step at 128K [D]).
   - Prefer QSA-style key compression to plain DSA. Do not share indices across layers in a hybrid.
10. **MLA "only if needed": unchanged.** K3, Ling and GLM use MLA in their global layers, but kv=2 GQA plus sparse attention covers M63's need.
11. **"Test what MiniMax M2 failed on": update.** MiniMax went to pure sparse attention, not back to linear. **Add post-SFT recall testing**: Attention Amnesia shows CoT-SFT can destroy hybrid recall.
12. **Memory off: consistent.** No December 2026 peer ships Titans-style session memory [P configs].
13. **Cross-track notes (for Track B, not verified in depth here):**
    - K3 found cosine decay better than WSD under per-schedule hyperparameter search [P K3 §3.2]. This contradicts the WSD default.
    - Qwen found batch-size warmup gave no benefit and cost +18.8% steps, and that Muon plus GR raised the optimal LR and batch size [P].
    - All of Qwen3.8, K3, M4 and DeepSeek-V4 use Muon [P].
    - Muon is applied per head and with fused parameters split; the router, embeddings and GR low-rank projections stay on AdamW [P Qwen §3.1].

---

## 3. Open questions / not verified

- **Iso-parameter n-gram gains conflict:** Engram (+3 to +5 points) vs Qwen (no clear gain). The Qwen n-gram ablations do not state the backbone size or whether GR was present [U]. Gains may depend on a multi-branch residual.
- **Engine support** for host-offloaded n-gram tables in vLLM/SGLang (Qwen4 is supported by both, but the offload path was not inspected) [U].
- **QSA training kernel availability and license** (Qwen describes a fused kernel; not located) [U]. DSA kernels for GLM-5.3 exist in serving engines [S].
- **Value-head scaling:** no ablation isolates recurrent width at scale; the argument rests on peer consensus [U].
- **GR vs AttnRes:** the only head-to-head numbers come from Qwen, GR's authors. MSAR numbers are author-reported.
- **Attention Amnesia** was shown on distilled hybrids; transfer to natively pre-trained KDA hybrids is untested [U].
- **Complex KDA venue** (NeurIPS 2026?) unverified. FG²-GDN results were seen only in snippets [S].
- **Ling-3.2 head-to-mixer mapping** (64 heads used by KDA) inferred from config field names [U].
- **GLM-5.4 loop semantics** (`loop_swa_window`) not documented in what was read [U].
- **arXiv-only papers:** QSA kernel speedups at exactly 128K were read from a figure caption, not a table; the 128K numbers here are estimates [D].

---

## 4. Concrete recommendations

### 4a. `configs/recommended.yaml`: changes to make now (low risk)

```yaml
extends: full.yaml
model:
  hybrid_pattern: [kda, kda, kda, gated_gqa]   # unchanged: 3:1, last layer global
  tie_embeddings: false                         # NEW: every 2026 hybrid-MoE peer unties (+0.54B resident, 0 active)
gdn:
  kda_decay_lower_bound: -5.0                   # NEW KEY (needs code): K3/Ling-3.2/GLM-5.3 scaled-sigmoid decay
attention:
  kv_heads: 4                                   # unchanged; kv=2 goes to the pilot
  rotary_dims: 32                               # keep partial RoPE; NoPE is contested (Qwen endless-generation finding)
memory: {enabled: false}
# ... rest unchanged (MTP, AV settings)
```

Code changes implied:
- `model/kda.py`: `g = gmin * sigmoid(exp(A) * z)` when the bound is set.
- `model/gdn.py`: sigmoid output gate for the GDN control arm.

### 4b. Planned, conditional on tournament or pilot results

- `gdn.value_heads: 32` (new key; grouped value heads) — if the proxy width arms favour ≥1×.
- `residual: {kind: block_attnres, blocks: 8}` — or GR, by tournament result.
- `attention.sparse: {kind: qsa, budget_tokens: 2048, compress_ratio: 4, indexer_heads: 4, indexer_head_dim: 128}`, enabled in late Stage C/D with a parity gate.
- `ngram: {layer: 2, orders: [2, 3], heads_per_order: 8, rows_per_head: ~5e6, offload: host}` — if the extra-parameter arm wins downstream.

### 4c. New proxy-tournament variants

These assume `proxy_1b3` (hidden 1024, 16 layers). New keys need code.

| Variant file | Override | Question |
|---|---|---|
| `kda_width_half.yaml` | `gdn: {heads: 4, inner_width: 512}` | Reproduces the full model's 0.5× recurrent width. Is the current blueprint under-provisioned? |
| `kda_gva2x.yaml` | `gdn: {value_heads: 16}` (key heads 8) | Peer-style 2× value width |
| `kda_gva2x_isoactive.yaml` | as above + `moe: {expert_hidden: <trimmed>}` | The same at matched active params |
| `kda_k3_gates.yaml` | `gdn: {kda_decay_lower_bound: -5.0, kda_full_rank_gate: true}` | K3's KDA changes |
| `residual_block_attnres.yaml` | `residual: {kind: block_attnres, blocks: 8}` | Cheapest residual upgrade |
| `residual_gated_r128.yaml` | `residual: {kind: gated_residual, branches: 4, rank: 128}` | Qwen GR at affordable rank |
| `residual_mhc4.yaml` | `residual: {kind: mhc, branches: 4}` | DeepSeek/GLM choice |
| `gatednorm.yaml` | `model: {norm: rmsnorm_gated}` | Cheap stability and loss gain |
| `ngram_l2.yaml` | `ngram: {layer: 2, orders: [2, 3], heads_per_order: 8, rows_per_head: 2e6}` | Extra-parameter conditional memory (about 2B table params at proxy scale) |
| `ngram_l2_gr.yaml` | `ngram_l2` + the winning multi-branch residual | Does the n-gram gain need multiple branches? |
| `nope_globals.yaml` | `attention: {rotary_dims: 0}` | Only meaningful with the post-SFT termination metric |
| `untied.yaml` | `model: {tie_embeddings: false}` | Sanity check of the adopt |
| (existing) `ratio_7to1`, `kda` | — | Keep; Ling-3.2 makes 7:1 relevant |

**Pilot-only (cannot be tested at 4K text proxy scale):**
- QSA conversion (needs ≥64K).
- `kv_heads: 2` (needs ≥16 q heads).
- Stable GDN-2, if ever revived.

**Tournament protocol changes:**
1. A per-variant LR sweep, since the best LR varies by mixer (ETH study).
2. Run under the optimizer the main run will use; Muon changes the rankings.
3. A short SFT pass, then post-SFT evals: MK-NIAH and variable tracking at 32–64K, termination rate, BFCL/JSON validity.
4. Rank on downstream metrics, not loss. Qwen documents three cases where loss and benchmarks disagreed.

---

## 5. Sources

| # | Source | Date | Read as |
|---|---|---|---|
| 1 | Qwen4-35B-A3B model card and `config.json` — https://huggingface.co/Qwen/Qwen4-35B-A3B | 2026-12-08 | [P] |
| 2 | transformers `qwen4_moe` / `qwen4_exp` modular code — https://github.com/huggingface/transformers/tree/main/src/transformers/models/qwen4_exp | accessed 2026-12-25 | [P] |
| 3 | Qwen Team, "On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability", arXiv 2608.30320 — PDF https://raw.githubusercontent.com/QwenLM/Qwen3.8-Flash-Next/main/tech_report.pdf | 2026-08-31 | [P] |
| 4 | Qwen3.5-397B-A17B and Qwen3.5-122B-A10B configs — https://huggingface.co/Qwen | 2026-03 to 11 | [P] |
| 5 | Kimi Team, "Kimi K3: Open Frontier Intelligence", arXiv 2607.24653 — PDF https://raw.githubusercontent.com/MoonshotAI/Kimi-K3/main/k3_tech_report.pdf ; config https://huggingface.co/moonshotai/Kimi-K3 | 2026-07-27 | [P] |
| 6 | Kimi-Linear-48B-A3B config — https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct | 2025 | [P] |
| 7 | Kimi Team, "Attention Residuals", arXiv 2603.15031 | 2026-03-16 | [P abstract] |
| 8 | MiniMax-M3 config — https://huggingface.co/MiniMaxAI/MiniMax-M3 | 2026-11-19 | [P] |
| 9 | "MiniMax Sparse Attention", arXiv 2606.13392 | 2026-06-11 | [P intro] |
| 10 | "MiniMax Sparse Attention 2", arXiv 2612.07395 | 2026-12-04 | [P abstract] |
| 11 | "MiniMax-M4: Scaling Model Intelligence Under Compute Constraints", arXiv 2612.11484 | 2026-12-07 | [P §2.1] |
| 12 | MiniMax, "Why Did MiniMax M2 End Up as a Full Attention Model?" — https://huggingface.co/blog/MiniMax-AI/why-did-m2-end-up-as-a-full-attention-model | 2025-10-30 | [S] |
| 13 | DeepSeek-AI, "DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence", arXiv 2606.19348 | 2026-06-19 | [P abstract]; Engram-absence [S] |
| 14 | Cheng et al., "Conditional Memory via Scalable Lookup (Engram)", arXiv 2601.07372 | 2026-01-12 | [P] |
| 15 | "Memory Grafting", arXiv 2605.20948 | 2026-05-20 (v. 08-24) | [P abstract] |
| 16 | "Lngram: N-gram Conditional Memory in Latent Space", arXiv 2605.24869 | 2026-05-24 | [P abstract] |
| 17 | Hatamizadeh, Choi, Kautz, "Gated DeltaNet-2", arXiv 2605.22791 | 2026-05-21 | [P] |
| 18 | NVlabs/GatedDeltaNet-2 LICENSE and README — https://github.com/NVlabs/GatedDeltaNet-2 | 2026 | [P] |
| 19 | flash-linear-attention README, LICENSE, `fla/ops/gdn2/*` — https://github.com/fla-org/flash-linear-attention | accessed 2026-12-25 | [P] |
| 20 | "Stable Gated DeltaNet-2", arXiv 2611.34051 | 2026-11-25 | [P abstract/intro] |
| 21 | Cerruti et al. (ETH), "Linear Attention Architectures: Mechanisms, Trade-offs, and Cross-Layer Routing", arXiv 2607.07953 | 2026-07-08 | [P] |
| 22 | Grazzi et al., "Complex KDA", arXiv 2609.24797 | 2026-09-22 | [P abstract] |
| 23 | "FG²-GDN", arXiv 2604.19021 / EMNLP 2026 | 2026 | [S] |
| 24 | "Multi-Stream Attention Residuals", arXiv 2610.13630 | 2026-10-09 | [P abstract] |
| 25 | "Attention Sinks and Outliers in Attention Residuals (OASIS)", arXiv 2605.17887 | 2026-05-18 | [P abstract] |
| 26 | "Attention Amnesia in Hybrid LLMs", arXiv 2606.11052 | 2026-06-09 | [P abstract] |
| 27 | "Rethinking the Role of Efficient Attention in Hybrid Architectures", arXiv 2606.15378 | 2026-06-13 | [P abstract] |
| 28 | "Mechanics of Long-Context Hybrid Models Part 1.1", arXiv 2610.10114 | 2026-10-07 | [P abstract] |
| 29 | "A Provable Expressiveness Hierarchy in Hybrid Linear-Full Attention", arXiv 2602.01763 | 2026-02-02 | [P abstract] |
| 30 | "Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models", arXiv 2611.01909 | 2026-11-01 | [P abstract] |
| 31 | "How Much Dense Attention is Necessary? Oracle-Guided Sparse Prefill…", arXiv 2606.07703 | 2026-06-05 | [P abstract] |
| 32 | "Inference Time Context Sparsity: Illusion or Opportunity?", arXiv 2605.24168 | 2026-12-07 | [P abstract] |
| 33 | "A Systematic Analysis of Hybrid Linear Attention", arXiv 2507.06457 | 2025-07 | [S] |
| 34 | "MiniCPM-SALA", arXiv 2602.11761; config https://huggingface.co/openbmb/MiniCPM-SALA | 2026-02-12 | [P] |
| 35 | Ling-3.2-flash model card and config — https://huggingface.co/inclusionAI/Ling-3.2-flash | 2026-12-23 | [P] |
| 36 | GLM-5.3-Flash config and README — https://huggingface.co/zai-org/GLM-5.3-Flash | 2026-10-15 | [P] |
| 37 | GLM-5.4 config and README — https://huggingface.co/zai-org/GLM-5.4 | 2026-12-23 | [P] |
| 38 | NVIDIA-Nemotron-3.5-Lightning-30B-A3B config — https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 | 2026-08-24 | [P] |
| 39 | Nemotron 3 Super / Ultra technical reports (research.nvidia.com) | 2026 | [S] |
| 40 | Arcee Trinity-Large-Preview config — https://huggingface.co/arcee-ai/Trinity-Large-Preview | 2026-11-17 | [P] |
| 41 | QwenLM/FlashQLA README and LICENSE (MIT) — https://github.com/QwenLM/FlashQLA | 2026-07 | [P] |
| 42 | MoonshotAI/FlashKDA LICENSE (MIT) — https://github.com/MoonshotAI/FlashKDA | 2026 | [P] |
