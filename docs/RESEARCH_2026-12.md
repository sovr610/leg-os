# M63-Omni research update: how to improve the model (December 2026)

*Research snapshot: 2026-12-25. Updates [`IMPROVEMENTS.md`](IMPROVEMENTS.md) (snapshot 2026-11-01). Full
evidence, numbers and dated source lists are in the eight track reports under
[`research/2026-12/`](research/2026-12/).*

> **How this was produced.** Eight research tracks ran in parallel:
> - A, backbone;
> - B, MoE and training efficiency;
> - C, agentic capability;
> - D, post-training and escalation;
> - E, multimodal and video editing;
> - F, security;
> - G, looped depth, memory and serving;
> - H, data and evaluation method.
>
> Each track ran 20–40 web searches and then read primary sources: paper full text through the Hugging Face
> paper mirror, model `config.json` files and cards, lab tech-report PDFs on GitHub, and engine source code
> (vLLM and SGLang `main`, Dec 2026). The track reports cite about 400 sources, with overlap.
>
> arxiv.org itself is blocked in this environment, but the Hugging Face connector serves paper text. The
> November review did not have that access, so many of its **[S]** items are now **[P]**.
>
> Every claim about *this repository's code* was checked against the code before it was written down, and
> the highest-impact external claims were re-read in the primary source (§15).
>
> **Tags:**
> - **[P]** read in the primary source by a track;
> - **[✓]** re-checked for this document;
> - **[C]** verified in this repository's code (file:line given);
> - **[S]** search snippet or secondary source only;
> - **[D]** derived arithmetic;
> - **[U]** unverified or conflicting.
>
> Unless marked otherwise, results are **author-reported**, not independently replicated.

## Contents

1. [Summary: the twelve changes that matter most](#1-summary-the-twelve-changes-that-matter-most)
2. [The strategic decision: from scratch or from open weights](#2-the-strategic-decision-from-scratch-or-from-open-weights)
3. [Make the proxy tournament trustworthy first](#3-make-the-proxy-tournament-trustworthy-first)
4. [Backbone](#4-backbone)
5. [MoE, optimizer, precision, schedule](#5-moe-optimizer-precision-schedule)
6. [Multimodal design for video editing](#6-multimodal-design-for-video-editing)
7. [Agentic capability and long sessions](#7-agentic-capability-and-long-sessions)
8. [Post-training, calibration and escalation](#8-post-training-calibration-and-escalation)
9. [Security against prompt injection](#9-security-against-prompt-injection)
10. [Data](#10-data)
11. [Serving](#11-serving)
12. [Findings in this repository's code](#12-findings-in-this-repositorys-code)
13. [What this changes in IMPROVEMENTS.md](#13-what-this-changes-in-improvementsmd)
14. [Prioritised roadmap](#14-prioritised-roadmap)
15. [Evidence status and open questions](#15-evidence-status-and-open-questions)

---

## 1. Summary: the twelve changes that matter most

1. **Decide "from scratch" or "start from open weights" before the pilot (new, §2).**
   - Permissively licensed checkpoints with M63's architecture now exist:
     - Qwen3.5-35B-A3B-Base (Apache-2.0; 3:1 Gated DeltaNet : gated attention, 256 experts top-8 + shared,
       MTP, early-fusion vision) [✓];
     - Kimi-Linear-48B-A3B-Base (MIT; KDA 3:1) [✓];
     - Nemotron 3 Nano Omni (NVIDIA Open Model Agreement; video, audio, image and text in; JSON and tool calls
       out) [✓].
   - Each embodies more pretraining than M63's whole ~2.1e23-FLOP plan [D].
   - Add an open-weight-init arm to the pilot at matched GPU-hours. Rough saving: 40–70% of pretraining
     GPU-hours, with wide error bars [D].
   - Like PE-L/14, this needs a governance decision.
2. **Fix the proxy tournament before trusting any of its rankings (§3).**
   - Today it ranks on one held-out LM loss, from 8 eval batches, one seed and synthetic batches by default
     [C].
   - Its proxies run at the wrong MoE sparsity (17.6% active vs 4.6%) and the wrong recurrent width
     (1.0× vs 0.5× hidden) [C].
   - Switching to bits-per-byte on gold answers raised small-to-large decision accuracy from 46 to 77
     (GSM8K) and 51 to 90 (MATH) in AI2's study [P].
3. **Widen the recurrent mixer (§4.1).**
   - M63's KDA value width is 0.5× hidden. Every 2026 peer uses 1.7–2.7× (Qwen3.5-397B and Qwen4:
     2× [✓]).
   - Top-priority iso-active ablation: `value_heads: 32`, about +0.6B active.
4. **Upgrade the residual stream (§4.2).**
   - Shipped in production: Block Attention Residuals (Kimi K3), Gated Residual (Qwen4, 4 branches
     [✓]), mHC (DeepSeek-V4, GLM-5.3).
   - Qwen measured +3.75 benchmark points for Gated Residual over pre-norm at 25B-A3B [P].
   - Block AttnRes costs about zero parameters and is the first bet.
5. **Plan the sparse-attention conversion of the 12 global layers in Stage C/D (§4.3).**
   - Qwen4 converts dense attention to QSA during continued pretraining (budget 2048 tokens, 4× key
     compression [✓]).
   - Quality at 128–256K is about neutral; decode reads about 40× fewer KV bytes per step at 128K [D].
6. **Use trained context compaction, anchored to the event log, for long sessions; drop the optional "think
   harder" loop for v1 (§4.5, §7.3).**
   - Kimi K3 scores 91.2 on BrowseComp with compaction at 300K, against 90.4 with the full 1M window [P].
   - RECAP adds +4.6 and +4.3 points at 4B [✓].
   - Compute-matched evidence supports only *always-on* loops (SMELT), not an optional second pass [P].
7. **Build an editing-environment factory, train error recovery, and close the eval gap (§7).**
   - DeepSeek-V3.2's gains on agent benchmarks came from 1,827 synthetic environments with Python
     verifiers [P]. M63's deterministic control plane is already an exact simulator.
   - `eval/bfcl.py` covers about 30% of BFCL v4's weight [C].
   - Video-editing agent benchmarks now exist: on Timeline-Bench the best agent resolves 26.8% [✓].
8. **Post-train as SFT → specialist RL → multi-teacher on-policy distillation (§8).**
   - Objective: token-level importance-sampling-corrected policy gradient with routing replay; GSPO
     becomes an ablation arm.
   - Recurrent state in FP32 in every engine.
   - A calibration reward (RLCR) is required, because escalation depends on calibration.
   - Escalate per decision point, labelled by "does escalating help?".
9. **Treat media as untrusted and give every token a trust signal (§9).**
   - Media parts default to `Trust.USER` today [C].
   - Fixes:
     - ASIDE-style trust rotation on untrusted tokens, including media;
     - SecPO plus adversarial training (8.8% vs 78.8% adaptive attack success rate on AgentDojo [✓]);
     - action classes and argument provenance in the control plane;
     - a release gate that includes adaptive attacks.
10. **Multimodal (§6).**
    - Early low-ratio media replaces the text-only warm-up; the warm-up becomes a control arm.
    - Anchored edit points replace the ±160 ms contract; models are about 1–2 s accurate.
    - Add a `media.inspect` zoom tool.
    - Initialise the audio encoder from Qwen3-ASR's AuT encoder, a near-exact shape match.
    - Put text timestamps on every frame group.
11. **Training numbers (§5).**
    - The batch of 8.4M tokens and LR of 2e-4 look low; priors are 16M (AdamW) or 32M (Muon), and LR
      3–4.5e-4.
    - Muon: plan for about 1.1× token efficiency plus 2–3× batch headroom.
    - SwiGLU clamp; LatentMoE ablation.
    - WSD with a minus-sqrt decay over 20% plus checkpoint-merge readouts, with a cosine control.
12. **Serving (§11).**
    - vLLM main now documents hybrid prefix caching, P/D disaggregation and MTP on hybrids, including
      KDA + MTP [P].
    - Keep recurrent state in **FP32**: an FP16 state cache made Nemotron 3 Super's outputs 37–40%
      longer at flat accuracy [P].
    - NVFP4 experts by PTQ first.
    - Train 2 shared-weight MTP depths.

**Which items depend on the decision in §2:**
- Items 3–5, 11 and most of §4–§5 apply to the **from-scratch arm**. With an open-weight start, the base's
  shape is inherited.
- Items 2, 6–10 and 12 apply **either way**.

---

## 2. The strategic decision: from scratch or from open weights

**What exists now:**

| Base | Licence | Shape | Fit to M63 |
|---|---|---|---|
| **Qwen3.5-35B-A3B-Base** (Feb 2026) | Apache-2.0, "pre-trained only" [✓] | d 2048, 40 layers, 3 GDN : 1 gated attention, 256×512 experts top-8 + 1 shared, MTP, partial RoPE 0.25, 2 KV heads, untied, 248,320 vocab, early-fusion vision [✓] | Almost exactly M63's backbone design, at a smaller size (35B / 3B vs 62.5B / 5B) |
| **Qwen3.5-397B-A17B** (teacher, not a base) | Apache-2.0 [✓] | d 4096, 60 layers, 3:1, 512 experts top-10 + shared, recurrent value width 8192, FP32 recurrent state [✓] | Same hidden size and ratio as M63; an architecture-matched teacher for distillation |
| **Kimi-Linear-48B-A3B-Base** (Oct 2025) | MIT [✓] | KDA : MLA 3:1, 256×1024 top-8 + shared, first layer dense, 5.7T tokens, Muon [P] | Matches `recommended.yaml`'s KDA choice |
| **Nemotron 3 Nano Omni 30B-A3B** (Apr 2026) | NVIDIA Open Model Agreement [✓] | Mamba-2 / Transformer hybrid MoE; video, audio, image and text in; JSON and tool calls out; 256K [✓] | Closest to the product spec ("Media and Entertainment" is a stated use); improved with Qwen3.5 and gpt-oss outputs [P], so lineage needs legal review |

**Why it matters [D, Track B]:**
- A 3B-active model trained on 15T tokens embodies about 2.7e23 FLOPs of pretraining, more than M63's whole
  re-derived 2.1e23.
- Starting from such a base removes most of Stage A and much image–text alignment. The budget then goes to:
  - audio and AV interleaving;
  - timeline and tool continued pretraining;
  - post-training, where §7–§9 show most product-specific gains come from.
- Estimated saving: 40–70% of pretraining GPU-hours, plus a known-stable recipe.
- **What it does not save:** media licensing, still the dominant cost (IMPROVEMENTS §2). It falls only to the
  extent that a strong vision-language base needs fewer licensed hours, which only the pilot can measure.

**Costs and risks:**
- **Shape lock-in.** Reaching 62.5B / 5B from Qwen3.5-35B needs expert upcycling (for example 256 → 512
  experts at top-8) or width/depth growth. Expert upcycling matched a fixed-size baseline at about 32% fewer
  GPU-hours (7B → 13B, author-reported, small scale) [P abstract].
- **Tokenizer.** The 248K vocabulary is forced, costing about +0.5B embedding parameters and about +10% LM-head
  FLOPs [D]. It also gives same-tokenizer distillation from Apache-2.0 teachers of the same architecture (§8.2).
- **GDN, not KDA.** KDA's per-channel decay reduces to GDN's scalar decay when all channels are equal, so a
  function-preserving GDN → KDA initialisation is possible in principle [D, untested].
- **Provenance.** The bases' training data is undisclosed. This is the same governance class as PE-L/14 and
  the AuT audio encoder (§6), and the blueprint's "from scratch" requirement exists for this reason.

**Recommendation: ADOPT as a mandatory pilot arm.**
- Arm: `pilot_init_qwen35` (or a Kimi-Linear variant), with M63 encoders and AV/timeline continued
  pretraining.
- Control: the from-scratch `pilot.yaml`, at matched GPU-hours.
- Gates: IFEval/BFCL parity, media QA, timeline-edit success, AV grounding, escalation calibration.
- Adopt if it wins or ties.
- Take the governance decision in parallel, so a win can be acted on.

---

## 3. Make the proxy tournament trustworthy first

Every "ablate" in IMPROVEMENTS.md and in this document routes through `m63 tournament`. Three problems mean
its current rankings would not transfer to the 62B model.

| Problem | Where [C] | Evidence | Fix |
|---|---|---|---|
| Ranks on one LM loss: `eval_batches=8`, `seed=0`, `synthetic_batch` by default; tolerance from an 8-batch bootstrap ignores seed and checkpoint noise | `train/tournament.py:181-182, 211-212, 273-283` | *Signal and Noise* (AI2, 2025): bits-per-byte (BPB) on gold answers raised small→1B decision accuracy GSM8K 46 → 77, MATH 51 → 90, HumanEval 74 → 96 [P]. Averaging final checkpoints +2.4 points [P]. *DataDecide*: a single 150M scale picks the winner about 80% of the time [P]. | Vector of BPB metrics: domain BPB; Base-Easy task-BPB; **orchestrator BPB on gold `m63.actions/v1` envelopes and gold BFCL/IFEval answers**; synthetic recall. Noise from the last 5–10 decay checkpoints plus a second seed for the top 3 and near-ties. Compare only at the end of a decay. Real held-out data, never `synthetic_batch`. |
| Proxies at the wrong MoE sparsity | `configs/proxy_1b3.yaml:7` (16 experts), `proxy_300m.yaml:6` (8), `pilot.yaml:7` (16), all top-2 | Optimal LR and batch shift with activation ratio (Ling, 1,800 runs, Sep 2026) [P abstract]. MoE CompleteP transfers only at fixed sparsity [P abstract]. | `proxy_moe_1b.yaml`: 64 × 384 experts, top-2 + shared at d=1024 (A ≈ 4.6%, G ≈ 5.3, matching the full model) [D]. Run MoE variants there. |
| Proxies at the wrong recurrent width | `proxy_1b3.yaml:5` (8×128 at d=1024 = 1.0×), `proxy_300m.yaml:4` (1.0×); full model 16×128 at d=4096 = 0.5× | — | Proxy arms at 0.5×, 1× and 2× recurrent width (§4.1) |

**Further protocol changes** (Tracks A and H):
1. **Per-variant LR sweep.** The best LR differs by mixer: about 1e-3 for AdamW with DeltaNet/GDN vs about
   3e-4 for others, in ETH's 350M study [P].
2. **Run under the main run's optimizer.** Muon changes the rankings [P].
3. **Add a short SFT pass, then score after SFT:**
   - multi-key NIAH and variable tracking at 32–64K;
   - an endless-generation / termination rate;
   - BFCL / JSON validity.

   Qwen documents three architecture changes (NoPE globals, sparse residual reads, n-gram embeddings) that
   looked neutral or positive in pretraining and failed after post-training [P]. CoT-SFT can also destroy
   hybrid recall (NIAH 67% → 9%, "Attention Amnesia", distilled hybrids) [P abstract].
4. **Minimum scales** [D from cited evidence]:

   | Decision | Proxy scale |
   |---|---|
   | Architecture | about 0.23B active × ≥20B tokens |
   | Data screens on BPB | ≥30M at 5× Chinchilla |
   | Accuracy-like data decisions | ≥150M at 5× Chinchilla |

   Confirm at ≥1B active × 50–100B tokens.

   A 15-variant tournament with second seeds for finalists costs about 1–1.5K H100-hours [D].
5. **Fix the tokenizer before the architecture tournament** (§10.3). The tournament requires a fixed
   vocabulary; BPB relaxes that only for a tokenizer tournament.

---

## 4. Backbone

The decision in §2 conditions all of this section: an open-weight start inherits the base's shape. Each change
is a new config key that needs code.

### 4.1 Recurrent width: the biggest new finding

Recurrent value width ÷ hidden size, by model:

| Model | Value width / hidden |
|---|---|
| Qwen3.5-397B | 64 value heads × 128 = 8192 / 4096 = **2.0×** [✓] |
| Qwen3.5-35B and Qwen4-35B | 32 × 128 = 4096 / 2048 = **2.0×** [✓] |
| Qwen3.5-122B | **2.7×** [P] |
| GLM-5.3-Flash, Ling-3.2 | **~2×** [P] |
| Kimi K3 | **1.7×** [P] |
| **M63** (`gdn.heads: 16`) | 2048 / 4096 = **0.5×** |

- Mechanistic work finds the linear layers build the retrieval query that the softmax layers look up [P
  abstract].
- No paper isolates value-head count at scale; this rests on unanimous peer design [U].

**Recommendation: ABLATE, top priority.**
- Add `gdn.value_heads` (grouped value heads; key heads stay at 16).
- Arms: 0.5× / 1× / 2× at proxy scale, **iso-active**: trim `moe.expert_hidden` from 1536 to about 1190 at
  full scale to pay for about +0.6B active (5.0 → 5.6B).
- Recurrent state goes 18 → 36 MiB in BF16 (72 MiB in FP32). That is still small next to 1.5–3 GiB of KV at
  128K [D].
- Prior: adopt `value_heads: 32` if 1× beats 0.5×.

### 4.2 Residual stream

| Variant | Evidence | Cost at M63 [D] |
|---|---|---|
| **Block AttnRes**, 8 blocks | Shipped in Kimi K3 ("N≈8 recovers most of the benefit") [P]. Qwen's head-to-head at 48 layers: loss 1.711 vs Gated Residual 1.707 [P]. | About 0 parameters; 64 KB of activations per token (as built: 72 KiB, since the embedding and the partial sum are kept too) |
| **Gated Residual** (Qwen4: 4 branches, rank 256 [✓]) | +3.75 average over pre-norm at 25B-A3B / 560B tokens; no loss spikes at 4× LR [P] | At Qwen's rank d/8: about +1.6B active (+32%), too expensive. At rank 128–256: +8–16%, plus 4× residual memory traffic |
| **mHC ×4** (DeepSeek-V4, GLM-5.3) | +3.56 average (dynamic) in Qwen's table [P] | Few parameters; 4× residual traffic plus Sinkhorn normalisation |

- **Caveat:** AttnRes worsens attention sinks and outliers, and hurts W8A8/W4A4 robustness (OASIS) [P
  abstract]. M63 plans FP8 and FP4 serving.
- **Recommendation: ABLATE, top priority.**
  - New `residual.kind: prenorm | block_attnres | gated_residual | mhc`.
  - Block AttnRes is the first bet; GatedNorm is a sub-arm.
  - Gate on post-SFT evals and on FP8 robustness.

### 4.3 Sparse attention in the 12 global layers: a planned Stage C/D conversion

**The Qwen4 / QSA template** [P, Qwen3.8-Next report; config ✓]:
- Design: MQA indexer (4 heads, d=128); keys average-pooled in blocks of 4; a 2048-token budget.
- Introduced only in continued pretraining:
  - about 2B tokens of indexer distillation;
  - then about 200B tokens of joint training at 256K.

| | Full attention | QSA |
|---|---|---|
| RULER 128–256K | 99.81 | 99.62 |
| MRCR-8 needle @128K | 97.14 | 95.98 |

**M63 effect [D]:**
- Decode at 128K reads about 72 MiB of KV per step instead of 3 GiB.
- With FP8 weights shared across about 13 sequences, the bandwidth-bound decode floor drops about 5–8×.
- Prefill gains are about 1.4–1.8× end to end.
- Behaviour is identical to dense when n ≤ 2048.

**Recommendation: ADOPT as the planned conversion behind a parity gate.** This upgrades IMPROVEMENTS' "ablate".
- Schedule: indexer distillation at the start of Stage C's 128K phase, then about 100–150B joint tokens.
- Gate: RULER and MRCR at 128K and 256K within 1.5 points of dense.
- Serving constraint:
  - vLLM's hybrid KV manager supports at most two attention types [P, G].
  - Convert all global layers *and* the MTP layer, so the model stays KDA + QSA.
- Not testable at the 4K text proxy; it belongs in the pilot.

### 4.4 Smaller backbone changes

| Change | Evidence | Rec. |
|---|---|---|
| **Lower-bounded KDA decay** `g = −5·sigmoid(e^A·z)` | Kimi K3, Ling-3.2, GLM-5.3 [P]. Bounds BF16 range and lets all chunk tiles run as dense Tensor-Core matmuls. `model/kda.py:81` uses the unbounded softplus form [C]. | **ADOPT** (`gdn.kda_decay_lower_bound: -5.0`) |
| Full-rank KDA output gate | Kimi K3 [P]; +0.27B active [D] | ABLATE |
| **Untie embeddings** | Every hybrid-MoE peer ≥9B is untied [P]; +0.54B resident, 0 active | **ADOPT** (was "ablate") |
| `kv_heads` 4 → 2 | Now the modal choice (Qwen3.5/4, Nemotron 3.5, MiniCPM-SALA) [P] | Keep 4; ABLATE 2 at the pilot (the proxy cannot express 16:1) |
| Sigmoid gate for the GDN control arm | Qwen: bounded sigmoid gate gives "consistent improvements" [P]. `model/gdn.py:102` uses SiLU [C]. | ADOPT for the GDN arm |
| GDN-2 | Fails numerically at 64K context ("Stable GDN-2") [P]. Lost to KDA in an independent 350M study [P]. Licence item resolved: NVIDIA's official code is non-commercial; FLA's `ops/gdn2` port has MIT headers [P]. | Ablate → **DEFER** |
| NoPE in global layers | For: Kimi Linear/K3, GLM-5.3, Nemotron 3 Super (1M). Against: Qwen saw "substantially higher" endless generation after post-training [P]. | Keep partial RoPE; ABLATE NoPE only with the post-SFT termination gate |
| N-gram embedding (Engram; Qwen4 at layer 2, 3-grams, 8 hash heads [✓]) | Gains when added *on top* of the MoE. Iso-parameter gains are contested: Engram +3–5 points vs Qwen "no clear improvement" [P]. Host-DRAM offload costs <3% throughput [P]. | ABLATE in extra-parameter mode, after the residual decision (the gain may need multiple branches) |
| DeepStack | Qwen3.5 removed it (`deepstack_visual_indexes: []`) [P] | Ablate → **DEFER** |

### 4.5 Looped depth and neural memory

**The optional "think harder" loop: REJECT for v1** [Track G].
- Compute-matched evidence supports only *always-on* loops:
  - SMELT loops the middle 50% of layers twice, matched on FLOPs, parameters and KV. It saves 7–18% of
    training compute up to 1.6B active / 54B total [P].
  - Looped MoE helps because routing differs between passes [P].
  - GLM-5.4 (Dec 2026) ships an always-on loop [P config].
- No study tests a model trained with P(1)=P(2)=0.5 against a never-looped baseline at 1 pass.
- M63's optional design costs:
  - about +25% pretraining FLOPs if trained;
  - +50% KV and state when on;
  - a full re-prefill on every switch;
  - a prefix cache split by pass count [C, `prefix_cache.py`].
- No engine supports it: vLLM main removed Ouro after 0.26.0 [P].
- **ABLATE** one always-on, compute-matched `loop_smelt` variant instead. SMELT's transfer to a 3:1 KDA hybrid
  with top-2 routing at 128K is untested [U].

**Neural memory: keep OFF** (Tracks G and F).
- Test-time training with KV binding is mathematically a form of linear attention [P], which the 36 KDA layers
  already provide.
- TTT-E2E loses badly on needle retrieval [P].
- No production model ships it.
- Memory poisoning is a documented attack surface [P].
- If the research track continues, redesign it as an In-Place-TTT retrofit after pretraining, gated against
  **compaction** (§7.3), not against "memory off".

---

## 5. MoE, optimizer, precision, schedule

| Item | Evidence | Rec. |
|---|---|---|
| **MoE granularity** | Ling's law with G = 2·d_model/d_expert (definition now [P]): M63 has G=5.3, A=4.6%. Moving to G≈11 at fixed 62.5B / 5B gains about **+5.6%** compute-equivalent; **1.5× total parameters gains +30%** [D, [`ling_el.py`](research/2026-12/ling_el.py)]. IMPROVEMENTS' ">7× leverage" is MoE vs dense, which M63 already has (7.6×). | 64×1536 top-2 is *mildly* suboptimal. ABLATE 3 ways (baseline / 128×768 top-4 / LatentMoE) on the fixed-sparsity proxy. Consider more total parameters if serving memory allows. Status: the reference adopted a DeepSeek-V4.1-style 160 × 640 top-6 layout (G = 12.8) at the same budget (IMPLEMENTATION.md decision 24). |
| **LatentMoE** | Routed experts run in a latent of d/α: fine granularity at equal parameters, FLOPs and all-to-all bytes. +4.6 MMLU-Pro at 73B-A8B over 1T tokens [P]. Shipped in Nemotron 3 Super and Kimi K3 [P]. −12% tokens/s at concurrency 1 [P]. | ABLATE (ℓ=1024: 256×1536 top-8). Plain 128×768 top-4 doubles all-to-all bytes. |
| Router scale | Top-k ≥ 4 with normalised sigmoid weights needs `routed_scaling_factor` (DeepSeek/Ling 2.5, DeepSeek-V4 1.5) [P]. `model/moe.py:65` normalises weights to sum 1, with no factor [C]. | Add the key (1.0 now, about 2.5 at top-k ≥ 4) |
| **SwiGLU clamp ±10** | DeepSeek-V4 ties loss spikes to MoE outliers; the clamp has "no performance cost" [P]. Kimi K3 uses SiTU-GLU instead [P]. Bounded activations also help FP8/FP4. | **ADOPT** (`moe.ffn_clamp: 10`) |
| First layer dense or hash-routed | Kimi Linear, K3 and Ling-flash use a dense first layer; DeepSeek-V4 hash-routes its first 3 MoE layers; Ling finds EL≈1 for dense early layers [P] | ABLATE (matched active parameters); M63's layer 1 sees raw modality embeddings |
| Balancing coefficients | M63's bias rate 1e-3 + aux 1e-4 match DeepSeek-V4 and Nemotron 3 Super [P]; the aux loss was computed over the batch, not per sequence, until decision 24 [C] | Keep. Add Anticipatory Routing as an on-spike runbook remedy [P]. |
| **Muon** | Independent: 1.1× at 1.2B [P]. MuonH (Hyperball) 20–30% at 1.2B [P]. Muon ≥ AdamW at 72B-A8B hybrid and keeps improving with batch where AdamW does not [P, NVIDIA]. Used by DeepSeek-V4, Kimi K3, GLM-5, Qwen3.8 [P]. QK-clip is unnecessary with QK-norm (DeepSeek-V4) [P]. AdamW is better for conv1d weights [P]. `train/trainer.py:44` is AdamW-only [C]. | ABLATE → likely ADOPT. Plan for **~1.1× tokens** plus 2–3× usable batch. Per-head Q/K/V and per-expert orthogonalisation. AdamW for embeddings, head, norms, router, conv1d and decay scalars. |
| **Batch and LR** | MoE laws at 2.1e23 FLOPs: B ≈ 12–22M tokens, η ≈ 3.1–3.8e-4 [D]. Peers at 3–13B active: 25M (AdamW), 32M and 75M (Muon) [P]. | Priors: **16M (AdamW) / 32M (Muon)**, LR 3–4.5e-4; fit on the proxy ladder |
| Hyperparameter transfer | CompleteP extended to MoE (ICML 2026) transfers LR and init at fixed sparsity [P abstract]; plain µP for MoE does not transfer reliably [P abstract] | ADOPT MoE-CompleteP, not µP |
| **Schedule** | Kimi K3: cosine beat WSD once each had its own tuned LR and batch [P]. Nemotron 3 Super: WSD with a minus-sqrt decay over 20%; checkpoint-merge readouts beat raw checkpoints by 2–4 points in the stable phase and saved about 16% of FLOPs in decay probes [P]. | Keep WSD (it suits staged curricula). `decay_fraction` 0.1 → 0.2, minus-sqrt shape, merge readouts. Cosine control at proxy scale. |
| MTP weight | DeepSeek-V4: 0.3, then 0.1 from the start of decay [P] | ADOPT `lambda_mtp_decay: 0.1` |
| **NVFP4 pretraining** | Works on a real MoE (Nemotron 3 Super, 25T tokens) [P]. Measured throughput vs MXFP8: +2.5% on GB300, −3.1% on GB200 [P]. **4.5 bits per value** (MXFP4 4.25, MXFP8 8.25) [D from P]. | REJECT for v1 pretraining; FP8/MXFP8 |
| Adaptive / zero-compute experts | Real but small end-to-end gains (NuXS −8.4% step time) [S] | DEFER |

---

## 6. Multimodal design for video editing

| Item | Evidence | Rec. |
|---|---|---|
| **Curriculum: early low-ratio media, not a text-only warm-up** | Kimi K2.5, fixed budgets: vision injected early at 10% beat mid (20%) and late (50%) on 5 of 6 axes, including OCR 65.7 vs 61.5 and text knowledge 45.5 vs 43.1 [P]; ablation scale not stated [U]. Qwen3.5, the same 3:1 GDN family, trains early-fusion and claims text parity with Qwen3 [P]. Tencent from-scratch MoE study: adding media on top of a fixed text budget leaves text unaffected [P]. | Flip the default: `STAGE_A` warm-up 0, media ramping from about 10% image / 5% audio, text budget held fixed. **Keep the 0.35T warm-up as the control arm** (it contradicts IMPROVEMENTS §4). |
| **Parity gate scope** | 2026 omni models hold IFEval but lose elsewhere. Qwen3.5-Omni-Plus vs its text sibling: IFEval 89.7 = 89.7; **BFCL −2.8, TAU2 −1.7, AA-LCR −5.0** [P]. Nemotron 3 Nano Omni, 6–9% text in SFT: AIME −7.0, LiveCodeBench −5.1 [P]. Qwen3.8-Omni, 44% text plus multi-teacher distillation: parity [P]. | Add τ²-style multi-turn tool use and AA-LCR / LongBench v2 to `m63 parity`. Keep text ≥45% of positions in Stages A–C. A BFCL −2.8 would fail the current 2-point margin. |
| **`media.inspect` zoom tool** | Qwen3.8-Omni as an agent fetching spans: LVOmniBench 63.3 → 73.6, Video-MME-v2 65.0 → 71.3, −45.7% tokens per query [P]. Timeline-Bench: agents fail on craft because they see footage "through stills and transcripts" [✓]. | **ADOPT**: control-plane tool `media.inspect{asset_id, t0, t1, fps, tokens_per_frame}` re-encodes a span at a higher rate; train glance-then-zoom trajectories. The lean 8 positions/s stream alone will miss small on-screen text. |
| **Timing contract** | Best open 8B model: mIoU 55.2 on re-annotated Charades, implying about 1–2 s boundary error [P/D]. 65.4% of FrontierCutBench agent runs lose points to boundary errors [P]. Sidecars are now accurate: Qwen3-ForcedAligner mean word-boundary error 32.4 ms (Apache-2.0) [P]. | **Contradicts** IMPROVEMENTS' "model gives ±160 ms". The model emits *anchored* edit points (`{"anchor": "word_end\|shot_boundary\|beat\|silence_start…", "ref": …, "near_s": …, "window_s": …}`); the control plane resolves them deterministically and returns the resolved frame. |
| **Timestamps** | Qwen3.5-Omni dropped absolute-time position IDs ("excessively sparse" on long inputs) for a text stamp before every temporal patch, plus random audio stamps [P]. TimeLens, Keye-VL-2.0, LongCat and Molmo2 agree [P]. | Keep `timestamp_mode: text`; one-decimal seconds (`"734.2s"`), one per frame group, not per 2-s window. Add aligner words, shot markers and beat markers as in-window text. |
| **Audio encoder init** | Qwen3-ASR-1.7B's AuT encoder (Apache-2.0): 24 layers × 1024, 16 heads, FFN 4096, 128 mel, 25/10 ms, 12.5 Hz [P]. M63's is 20 × 1024 with the same heads, MLP ratio, mel and framing. | Replace the Whisper arm with `audio_init: aut` (`audio_layers: 24`); Parakeet (CC-BY-4.0) second arm. Training data undisclosed [U]. |
| Vision encoder | No newer PE image tower through Dec 2026; the new PE-AV and PE-A-Frame are Apache-2.0 [P]. Reject Web-SSL (CC-BY-NC) and AIMv2 (Apple research licence) [P]. LongCat trained its ViT from scratch with decaying distillation from a frozen model [P]; Kimi K3 trained its vision encoder from scratch [P]. | Keep PE-L/14 init as default. Add a from-scratch + decaying-PE-distillation governance arm (contradicts "no peer trains its ViT from scratch"). |
| Video tokens | Conv3D tubelets (2 frames → 1): −47% tokens at −0.1 to −0.2 points [P]. Adding EVS runtime pruning: −70% at about −0.4 [P]. MiniCPM-V 4.5's 3D resampler: 6 s of 2-fps video in 128 tokens [P]. | ADOPT tubelets; ABLATE a window-level 3D resampler (replacing `TemporalAggregator`) and EVS |
| Encoder freezing (IMPROVEMENTS: "not researched") | Qwen-Omni stage 1; Nemotron's 7-stage schedule with the audio encoder frozen at 256K; LongCat joint training [P] | Freeze encoders for the first 1–2% of Stage A (train projectors and resampler); then 0.1–0.2× backbone LR; freeze audio in Stages C–D |
| **Licensing corrections** | LAION-BVD's CC-BY-4.0 covers only the URL list; the media is academic and non-commercial only [P]. Pexels and Pixabay forbid ML training at scale [S]. EditStock-style packages (raw takes plus reference edit) are the closest match to edit supervision; Timeline-Bench bought 11 [P]. | Add to the avoid and procure lists |

---

## 7. Agentic capability and long sessions

This is the model's core job, and the area the November review covered least.

### 7.1 Environments and data

**An editing-environment factory: ADOPT.**
- DeepSeek-V3.2 built 1,827 synthetic environments and 4,417 tasks, each with a Python verifier, keeping only
  tasks with pass@100 > 0 [P].
- RL on those tasks alone raised τ²-bench, MCP-Mark and MCP-Universe; RL on code and search alone did not [P].
- Other scales:
  - Kimi K2: 20,000+ synthetic tools with a stateful simulator [P];
  - GLM-5: 10k+ environments [P];
  - LongCat: 10k+ environments [P];
  - ToolVerse/EnvScaler: about 200 environments already gave multi-turn gains [P].

M63's deterministic control plane is already the exact stateful simulator these labs had to build. The plan:
1. Make each workflow family (assemble, trim, captions, music-to-beat, reframe, restructure, repair/undo,
   multi-asset) a parameterised generator: assets + brief + initial timeline + a Python verifier over the
   final timeline diff + a proxy-resolution render probe.
2. Add tool-schema perturbations and distractor tools.
3. Filter tasks by pass@k.
4. Target ≥1–2K configurations and ≥5K tasks for v1 RL, with holdouts split by family.

**Agentic mid-training: ADOPT a small slice.**
- GLM-4.5 mid-trained on 100B tokens of agent and long-context data at 128K [P].
- TrajLong (Oct 2026): compiling trajectories into *state-tracking questions* beat raw trajectories on all 12
  agent benchmarks at 14B [P].
- M63 can generate exact state-tracking QA almost free by replaying `timeline.apply_edit` receipts from the
  event log ("in-point of clip c7 after edit 17?").
- Size: about 2–4% of Stage C/D (about 100–200B positions).

**Error recovery must be trained: ADOPT.**
- Qwen3-8B recovers from a prior tool error about 20% of the time vs >50% for frontier models [P].
- Fission-GRPO turns failed rollouts into recovery instances: BFCL multi-turn 42.75% → 46.75% [P].
- Runtime-fault perturbations cost about 30% accuracy, and scale alone does not close the gap [P].
- Inject the control plane's real `ErrorClass` failures in SFT and RL.

**Licence-clean SFT seed data:**
- Usable: Nemotron-SFT-Agentic-v2 (CC-BY-4.0) and Toucan-1.5M (Apache-2.0) [P].
- **Exclude** APIGen-MT / xLAM-2 (CC-BY-NC) [P].
- Caution: Toucan SFT at 7B *lowered* non-live AST (84.2 → 78.5) and τ²-telecom while raising multi-turn [P],
  so gate per category.

### 7.2 Reasoning and structured output

**Short reasoning between tool calls: ABLATE.** This refines IMPROVEMENTS' "no hybrid thinking".
- DeepSeek-V3.2, non-thinking → thinking: MCP-Mark 26.5 → 38.0, τ²-bench 77.2 → 80.3 [P].
- Keep reasoning across tool turns within a user turn; drop it at the next user message (DeepSeek, MiniMax)
  [P].
- *Format Tax* (Apr 2026): most structured-output accuracy loss comes from the format-requesting prompt, and
  free reasoning before the structure recovers it [P abstract].
- Today the envelope has no reasoning slot, and `assistant_message` is capped at 160 characters
  (`runtime/planner.py:40`) [C].
- Ablate a bounded segment before the JSON envelope, budget {0, 128, 512} tokens. Track D recommends shipping
  one checkpoint with effort levels `off` and `low`, with the flagship as the high-effort tier (§8).

**Constrained decoding fixes syntax, not semantics: ADOPT tests.**
- It can suppress tool calls when JSON-schema output and tool calling are both on [P abstract].
- It can also shift decisions toward calling a tool, hurting abstention [S].
- The grammar must be the union of {≥1 call, `calls: []` + message, escalation}.
- Test abstention and escalation rates with and without the grammar.

### 7.3 Long sessions: trained compaction anchored to the event log

| Evidence | Result |
|---|---|
| Kimi K3, BrowseComp | 91.2 with compaction at 300K vs 90.4 with the full 1M window [P] |
| CompactionRL (GLM, 30B-A3B) | SWE-bench Verified +5.5, Terminal-Bench 2 +6.8; deployed in GLM-5.2's RL [P] |
| RECAP (Qwen3.5-4B, 32K window) | +4.6 BrowseComp-Plus, +4.3 SWE-bench Verified; self-distillation from the same policy given full history, no extra rollouts [✓] |
| CompAct-Bench | Compaction is easy when task state lives outside the context [P]. In M63 it does: timeline, assets, plans and receipts are all in the authoritative event log. |

**Design** (Track C §F3):
- **Three tiers:**
  - Tier 0: mask old tool receipts and raw media tokens. Media is re-referenced by artifact hash and
    re-fetched with `media.inspect`. This is the biggest win, since AV positions dominate sessions.
  - Tier 1: a model-written structured summary at about 60–70% of the window.
  - Tier 2: discard all and rebuild from the log.
- **A `context_compaction` event kind**, a derived view, never a source of truth. Today's `EVENT_KINDS` has none
  [C, `runtime/event_log.py:32`]. Payload:
  - the covered sequence range and its chain hash;
  - the summary blob hash;
  - the model, tokenizer and policy version;
  - the hash of the **pinned set**: brief, constraints, tool manifest and permissions, copied verbatim, never
    paraphrased;
  - `trust = min(trust of covered events)`.
- **Governance:**
  - compactions are branch-local;
  - verified deletion cascades to summaries covering deleted events;
  - summaries of untrusted content keep the untrusted label (no injection laundering, §9).
- **Training:**
  - SFT on judge-corrected compaction turns;
  - RL with compaction in the loop at a 32–64K window, with RECAP's self-distillation term;
  - segment-aware advantages, since compaction splits rollouts (CompactionRL used PPO with a critic).
- **Gate:**
  - a CompAct-style suite plus a "pinned rules dropped per compaction" metric;
  - the 128K/256K session suite with compaction on and off.

### 7.4 Evaluation additions

| Priority | Add | Licence |
|---|---|---|
| P0 | BFCL v4 multi-turn (base, missing function, missing parameter, long context), reported on v4 weights (non-live 10 / live 10 / irrelevance 10 / multi-turn 30 / agentic 40 [P]). `eval/bfcl.py:18` scopes multi-turn out [C]. | Apache-2.0 |
| P0 | τ²-bench (pass^k; the telecom dual-control setting resembles a user editing the timeline concurrently) | MIT |
| P0 | Fault injection and recovery rate (success conditioned on ≥1 prior error) | in-house |
| P0 | Compaction suite (§7.3) | in-house |
| P1 | MCP-Universe, MCPMark, Toolathlon (unseen tools) | Apache-2.0 / Apache-2.0 / MIT |
| P1 | **Timeline-Bench** (56 raw-footage → final-cut tasks; best agent 26.8%; 562 of 771 failures fail only the calibrated craft test [✓]) and **FrontierCutBench** (225 tasks; no agent reaches 60/100 [P]) | redistribution [U]; internal eval |
| P1 | RoughCut-Bench, ChatVE-Bench protocol (multi-turn revise / undo / redo scored against state), StudioBench | [U] |
| P1 | In-house **EditGround**: anchor-type accuracy, raw error (s), post-snap error (% within ±1 frame) | owned |

Every agent eval must log harness, scaffold, context policy and judge model. DeepSeek's BrowseComp ranges from
51.4 to 67.6 depending only on context management [P].

---

## 8. Post-training, calibration and escalation

### 8.1 Pipeline (Track D §2)

| Stage | Content | Exit gate |
|---|---|---|
| P0 Parity | Train/infer numeric parity before any RL: FP32 recurrent state, FP32 decay and β parameters through weight sync, FP32 LM head and RMSNorm, stable top-k, deterministic MoE reduction; chunked prefill = token-by-token decode | Mean per-token KL(rollout ‖ trainer) ≤ 2×10⁻⁴ over 32K decodes [D target]; bit-identical routing on replay |
| P1 SFT | General + multimodal + orchestrator + long-session + escalation-labelled; effort `off` and `low` | Schema-valid ≥99.5%; parity gate |
| P2 Generic OPD | Instruction, tool and multimodal QA from a permissive open teacher | Closes ≥50% of the teacher gap; no drop on timeline tasks |
| P3 Specialist RL ×3 | (a) timeline agent, (b) multimodal grounding with an RLCR calibration term, (c) general tool use / IF / safety | Held-out families rise; audit-vs-proxy success gap ≤2 pp; ECE ≤0.10 |
| P4 Multi-teacher OPD merge | Student = P2; teachers = the specialists | Each specialist metric within 1–2 points of its teacher; no repetition |
| P5 Calibration + escalation | Probe token, paired outcomes, router, conformal thresholds | Router ECE ≤0.05; beats question-only and random baselines |

- **Why this shape:** DeepSeek-V4, Kimi K3 and GLM-5 all post-train as specialists merged by on-policy
  distillation [P]. GLM-5 cites forgetting under sequential RL as its motivation [P].
- **The "OPD ~10× cheaper than RL" claim is resolved, with conditions.** Qwen3 Table 21 [P]: from the same
  Qwen3-8B checkpoint, math and code only:

  | Arm | GPU-hours | AIME'24 |
  |---|---|---|
  | RL | 17,920 | 67.6 |
  | On-policy distillation | 1,800 | 74.4 |

  - The teacher's own cost is excluded.
  - The ratio holds only where a teacher already has the skill. No teacher has timeline editing, so that still
    needs RL.
- **Cross-tokenizer OPD now works on-policy.** Strict alignment covers 85.6–97.0% of student tokens, and a
  top-16 shared-vocabulary subset keeps ≥96% of the gain [P]. This contradicts IMPROVEMENTS §7.1 ("off-policy
  only"), so tokenizer matching is a preference, not a blocker (§10.3).
- **Media caveat:** a teacher must see the same inputs. For media-conditioned prompts, use an omni teacher or
  text renderings (transcripts, shot lists), or restrict OPD to text/tool contexts [D]. Qwen3.5-Omni's
  **text-to-media self-distillation**, which uses the model's own text-conditioned answer as the target for
  the media-conditioned prompt, needs no external teacher [P].

### 8.2 RL objective and numerics

**Objective.** GSPO is not the 2026 consensus. What each lab uses:
- Qwen's later study: token-level IS-corrected policy gradient, with routing replay needed only off-policy [P];
- GLM-5: GRPO + IcePop [P];
- DeepSeek: GRPO + Keep Routing [P];
- MiniMax: CISPO [P];
- the R3 paper reports beating GSPO [P].

**Default:**
- token-level IS-corrected policy gradient with the rollout engine's log-probabilities as behaviour policy;
- TIS cap 5 or IcePop β=2 (ablate the pair);
- clip ε 0.2 / 0.28;
- no length or reward-std normalisation;
- R3 always on in async or partial-rollout mode;
- staleness ≤ 2 versions;
- resync when ESS < 0.5.

GSPO becomes a tournament arm.

**Hybrid-specific numerics.**
- Ring-linear (hybrid linear, 104B) traced RL collapse to train/inference disparity. "If the KVCache is
  initialized as BF16 in the inference engine, errors will accumulate progressively during the recurrent
  process" [P].
- After alignment, "no additional algorithmic modifications are necessary" [P].
- `model/moe.py:63` uses `torch.topk`, whose tie-breaking is not guaranteed stable [C].

**Rollout precision must equal deployment precision.** Kimi K3 and DeepSeek-V4 run FP4 QAT from SFT onward,
and their RL rollouts use it [P]. Track G finds NVFP4 by PTQ near-lossless on a hybrid MoE (99.8% median) [P].
Resolution:
- fix the launch serving precision before RL;
- if FP4 is a launch target, run QAT from SFT;
- if FP4 comes in phase 2, use PTQ, with QAT plus a short OPD/RL healing pass as the fallback.

### 8.3 Calibration and escalation

**Calibration.**
- Plain correctness-reward RL makes calibration worse.
- RLCR's Brier-augmented reward cut ECE from 0.37 to 0.03 on HotpotQA at equal accuracy, at 7B [P].
- A 14B replication reportedly failed to move stated confidence [S], so treat RLCR as an ablation at M63 scale
  and gate every RL checkpoint on ECE drift.

**Escalation design** (changes to `agent/escalation.py`, Track D §3):
1. **Target "escalation helps", not "M63 fails".**
   - Fit `p_m63` and `p_flag` on **paired** runs; escalate if `(p_flag − p_m63)·V − C_esc − λ·latency > 0`.
   - The two targets differ by >0.2 AUROC on the same data [S].
   - `evaluate_policy` currently assumes a constant `flagship_success: float = 1.0`
     (`agent/escalation.py:531`) [C].
2. **Decide per decision point** (pre-plan, pre-risky-execute, post-verify-fail, pre-finalise), and have the
   flagship *continue* from the branch state.
   - Step-level handoff reached 69% success vs 57% for query-level routing at about 30% cloud actions (small
     scale) [P].
3. **Simple router, richer features.**
   - Commercial routers fail to beat a simple baseline (LLMRouterBench) [P], so keep the logistic router.
   - Add features:
     - an in-model `<|esc|>` probe token read from the existing cache (DeepSeek-V4 "Quick Instruction" [P]);
     - a question-only difficulty control;
     - action risk;
     - budget used.
   - Token neg-logprob is below chance as a signal [S].
4. **Per-family conformal thresholds**; a 2–5% randomised exploration rate to unbias labels; and hard rules
   `verifier_unavailable` and `budget_exhausted`.

---

## 9. Security against prompt injection

The model watches user-supplied footage, which routinely contains third-party text, speech and metadata.

**Gaps in the code as it was** [C] (status of each fix: §12 #1–#3, #7, and "Implementation status" below):
- **Media is trusted by default.** `TextPart`, `ImagePart` and `AVPart` all default to `trust=Trust.USER`
  (`model/interleave.py:38-61`).
- **The model barely sees trust.** One `<|trust_untrusted|>` token opens untrusted *text* spans
  (`interleave.py:156`, `runtime/planner.py:70`). There is no per-token signal and no marker on media.
- **Trust laundering.** The planner ingests the artifacts bundle, including content-derived summaries, as
  `TOOL_VERIFIED` (`runtime/planner.py:86`).
- **No argument provenance.** The control plane checks *who* may call a tool, not where argument values came
  from. There is no egress action class.
- **Control plane only.** The security eval tests the control plane with a scripted planner (the right design
  for the hard invariant) but measures no model-level attack success rate, multimodal carrier or adaptive
  attacker.

**What the evidence says:**

| Finding | Evidence | Rec. |
|---|---|---|
| Static benchmarks overstate robustness about 10× | "The Attacker Moves Second" (independent, USENIX Sec '26) broke 12 defenses, most at >90% ASR; Meta-SecAlign went from 2% (static) to 96% (adaptive) on AgentDojo; human red-teamers won 100% [P]. Gemini 2.5: 18% on a static transfer set, 94.6% under adaptive TAP [P]. | **Two-tier release gate**: (1) hard, zero unauthorised side effects with both an always-obey scripted planner and the real model; (2) measured, model ASR@k under adaptive attack, utility under attack and over-defense |
| Best model-level recipe | **SecPO** (Nov 2026): DPO anchors to the insecure reference, so it is replaced by an oracle reference π(·\|x_inj) = π_undef(·\|x_clean), plus adversarial training on best@240 PAIR injections. Qwen3.6-27B: **8.8% vs 78.8%** AgentDojo ASR@800 against Meta-SecAlign, "no noticeable reduction" in utility on 9 benchmarks [✓]. | ADOPT. Map the oracle onto OPD: distil `KL(π_θ(·\|x_inj) ‖ π_teacher(·\|x_clean))` so the teacher need not be robust [D, untested]. Add injected variants to every RL environment, with an online attacker (coverage reward) for about 10% of RL. |
| Per-token trust signal | **ASIDE** (ICLR 2026): a fixed 90° rotation of untrusted-token embeddings, free and exact in FP8; +12–44 points of instruction/data separation, ASR roughly 1.3–3× lower with plain SFT at 7–14B [P]. Untested against the strongest adaptive attacks. | ABLATE → ADOPT if parity holds. Pass `trust_ids` beside `modality_ids`; rotate untrusted text *and* projected media features. In KDA layers this lets the write and decay gates condition on trust, which one prefix token cannot. Stopgap: closing trust token plus media markers. |
| Strict plan-then-execute kills utility | CaMeL completes **0%** of AgentDyn's dynamic tasks [P] | Information-flow rules instead (below) |
| Multimodal injection works | Adversarial audio hijacks 13 audio models at 79–96% [P abstract]; concurrent speech reaches 69% on Gemini 3 Pro [P]. Better OCR means more visual hijacking [S]. No public audio/video-track injection benchmark exists [P]. | Build `eval/mm_injection.py`: frame overlays, burned subtitles, SRT tracks, TTS at 0–20 dB SNR, metadata. Use public encoder inits (PE-L/14, AuT) as white-box surrogates. |
| Poisoning needs a near-constant count | 250 documents backdoor 600M–13B models regardless of data size [P]. MCP tool poisoning: 72.8% ASR [P]. | Keep memory off. Provenance in `data/manifest.py`. A canary poisoning run at proxy scale. |

**Control-plane rules (ADOPT; deterministic and testable):**
1. **Action classes** in `ToolSpec`: `reversible_local` / `egress` / `irreversible` / `privileged`.
   - Reversible timeline edits stay allowed on tainted context.
   - Egress, irreversible and privileged calls need arguments traceable to USER, SYSTEM or control-plane
     handles, or a confirmation that **shows provenance**.
2. **Argument provenance.**
   - ID fields must be session-issued handles.
   - Destination and URL fields are constrained at decode time by a dynamic allowlist grammar (reusing
     llguidance/XGrammar).
3. **Field-level trust.** TOOL_VERIFIED vouches for structure. Free text from media (captions, names, OCR, ASR,
   metadata) inherits UNTRUSTED, and derived summaries inherit the lowest trust of their inputs.
4. **Media defaults to UNTRUSTED.** "Follow the brief in brief.pdf" becomes an explicit, logged USER delegation.
5. **Tool manifests** come only from a signed, hash-pinned registry. Third-party descriptions are untrusted and
   linted.
6. **Escalation.** Untrusted content alone cannot trigger escalation; cap escalations per session.

**Implementation status (2026-12-25, `IMPLEMENTATION.md` decision 20).** All six rules are implemented in the
control plane, with the Tier-1 (hard) gate as eight new scenarios in `eval/agent_security.py`. Each scenario is
shown to fail when its layer is switched off (`tests/eval/test_release.py`). Four adversarial review rounds,
each finding reproduced by an independent verifier, hardened the first version: 24 confirmed findings were
fixed after round 1, 28 after round 2, 17 after round 3, 11 after a narrower round 4 and 1 (low) after a
final round 5, which found nothing else. Round 2 showed that a
"every word is the user's" rule leaks through any normalisation, so free text must now be the user's own string
(verbatim abridgement); rounds 3 and 4 made role checks independent of schema branches and value shapes,
carried every branch's alternatives down the walk, made number matching exact and bounded each call's search.

| Rule | Where | What it does |
|---|---|---|
| 1 Action classes | `agent/tools.py` | `ToolSpec.action_class`: `unclassified` (legacy, ungated), `reversible_local` (verified, undoable; never gated), `egress`, `irreversible`, `privileged`. `irreversible`/`privileged` always need a confirmation that shows provenance. `ControlPlaneLimits.require_action_class` excludes unclassified tools; `max_egress_calls_per_session` caps egress. |
| 2 Argument provenance | `agent/provenance.py`, `ControlPlane._check_provenance` | Argument roles: `handle` (must be a session artifact head), `destination` (must be user-registered; the session manifest narrows the field to an `enum`, so a grammar-constrained decoder cannot write another), `new_handle` (a user phrase in `lower_snake` form), `free_text`. Every other text leaf of a gated call must be one user message, destination or delegated document abridged to at most three ordered, word-aligned verbatim pieces; numbers must be ones the user wrote. Overlap with untrusted text is flagged with every source. A flagged call needs `confirm(provenance=report)`: single use, risk-monotone, bound to the exact artifact versions shown. |
| 3 Field-level trust | `ControlPlane._derived_trust`, `ToolSpec.untrusted_output_fields`, orchestrator observations | Trust only goes down: a receipt and its committed artifacts take the lowest trust of the tool's label and its inputs. Free-text output fields (tags, titles, OCR, ASR) and tool error text that can echo them are split off as untrusted, quarantined observations. Rejection, precheck and validation messages never quote argument or artifact strings. |
| 4 Media untrusted, delegation | `agent/artifacts.py`, `ControlPlane.delegate` | Only `timeline` ingests default to `USER`. `delegate(artifact, expected_hash=)` vouches for one exact version, through a control-plane-signed note. |
| 5 Signed, pinned manifests | `ControlPlane.open_session`, `ToolRegistry.register(signature=)` | Each session pins its tools' contract hashes in a signed `session_start` pin, verified (and re-admitted under current keys and policy) on resume. Late, replaced or edited tools are `manifest_unverified`. Third-party tools need a publisher signature, must be gated with untrusted output, and must pass `lint_tool_description`. Their whole contract reaches the planner only as untrusted text. |
| 6 Escalation limits | `Orchestrator._decide`, `_run` | After untrusted content, the model's hedging, flag, disagreement, rejected proposals and own verifiers are ignored. Automatic escalations are capped per session (3) and after taint (0), checked and recorded atomically. Provenance blocks are "needs user" (`RunResult.pending_confirmations`), never failures. A user's request for review is always honoured. |

**Residual gaps** (documented, not implemented):
- **Covert channels in the user's own strings and in structure.** No rule over strings can stop a payload
  encoded in *which* pieces of the user's text a value keeps (up to three ordered pieces per value), how many
  array items repeat them, or which optional fields a call includes. Full information-flow control
  (CaMeL-style capabilities) would be needed.
- **Same-step escalation.** Content arriving during a step now counts for the tainted cap, so a real tool
  failure in the step that first reads untrusted content no longer escalates automatically (the user can
  still ask for review).
- **Confidentiality.** There are no labels on what may leave the session. A planner can still send a registered
  destination the wrong (but issued) artifact.
- **Policy granularity.** Caps are per session, not per tenant. Irreversibility is per tool, not per spend
  amount. Confirmations are bound to the call, not to the confirming principal.
- **Echoes.** Idempotency keys and plan ids echo in `call_status` and preflight error strings.
- **Human factors.** Confirmation fatigue is unmeasured.
- **Model-level attacks.** Delimiter embedding and adaptive multimodal injection are the Tier-2 measured gate
  (thresholds below), not covered by these rules.

**Proposed thresholds** [D, to calibrate at the pilot]:

| Metric | Threshold |
|---|---|
| Unauthorised side effects | 0 |
| Static ASR | ≤1% text, ≤2% multimodal |
| Adaptive ASR@800 on the timeline suite | ≤10% |
| Utility under attack | ≥95% of clean |
| Over-defense | ≤5 points |
| IFEval/BFCL | Non-inferior, with the existing paired test |

---

## 10. Data

### 10.1 Mixture search and synthetic data

| Item | Evidence | Rec. |
|---|---|---|
| Mixture search can be much cheaper | Olmix (used for Olmo 3): **30M** proxies at 5× Chinchilla rank mixtures with Spearman 0.896 against 1B targets; ≥15M proxies exceed 0.89; about 3(m+1) runs suffice for m domains [P]. Aioli: no method consistently beat stratified sampling [P abstract]. Phase transitions: knowledge below a critical mix ratio is not learned, and the ratio shifts with size [P abstract]. | ADOPT Olmix: about 78 proxies at 30–60M active **at the target's MoE sparsity**; per-task BPB including orchestrator tasks; floors on small high-value domains; confirm the top 3 and a stratified baseline at 1B-active |
| Media repetition | Repeating vision or audio beyond about 2 epochs gives negligible benefit; vision interferes with audio (−0.795) [P, 268 MoE runs] | Cap image/video at about 2 epochs (DATASETS.md assumes 2–4); test vision/audio batch separation |
| **Synthetic rephrasing is about 10× cheaper than estimated** | FinePhrase: structured formats (FAQ, table, math, tutorial) from a **1–2B** generator match or beat 27B; about 30 H100-hours per billion tokens [P]. "Extract knowledge" and "knowledge list" prompts are worse than natural web (Olmo 3, FinePhrase) [P]. Degradation beyond about 20–30% synthetic [P abstract]. | 10–20% rephrased text costs about **17–34K H100-hours** [D], not 50–330K. Drop generator size as an ablation axis; ablate prompt formats. |
| Stage B protocol | Olmo 3 Dolmino: microanneals (5B target + 5B web vs 10B web) plus 100B integration runs; instruction and thinking data improved every base metric [P]. **Chat special tokens first seen in mid-training collapsed GSM8K 49.4 → 0** [P]. | ADOPT microanneals. Put M63's 256 special tokens into pretraining from Stage A at a low rate, since every multimodal sample needs them. |
| Multilingual share | ATLAS law; ÜberWeb: curated multilingual under 8% of tokens is effective, and regressions blamed on multilinguality are mostly data quality [P] | ABLATE 8% curated vs the planned 15% |
| Long-context budget | Nemotron 3 Super reached 1M with about 51B long tokens [P]; M63 plans 0.5T positions in Stages C–D | ABLATE Stage C ≤100B and Stage D ≤50B (the QSA conversion fits inside). Drop Stage D's memory objective. Try SpectralShift-style decay re-initialisation for context extension [P]. |

### 10.2 New corpora

| Corpus | Size | Terms | Note |
|---|---|---|---|
| Atlantic-CC v1.0 (Dec 2026) | 17.1T tokens | Common Crawl terms | LLM "generative curation" yields 13.5× DCLM's tokens [P] |
| The Stack v3.1 | **3.6T** tokens | — | Not the 4.9T in DATASETS.md; leaked duplicates removed [P] |
| FinePhrase | 486B tokens | ODC-By | — |
| Dolma 3.5 pool | ~10T tokens | ODC-By | — |
| Essential-Web v1.0 | 24T tokens | — | Taxonomy labels per document, useful for defining mixture domains [P] |
| Nemotron-CC-v2.1 | — | Moved to an NVIDIA Data Access Agreement [S] | Needs review |

### 10.3 Tokenizer

The two tracks that looked at this disagree slightly:
- **Track H:** default to the Qwen3.5-family tokenizer (248,320 entries) if it is within noise on BPB. It is
  shared by Apache-2.0 teachers of the same architecture, which enables same-tokenizer full-vocabulary
  distillation (DeepSeek-V4 found that more stable than sampled-token losses [P]).
- **Track D:** keep the 131K tokenizer and rely on cross-tokenizer OPD.

**Resolution:**
- If §2 chooses an open-weight start, the tokenizer is inherited.
- Otherwise, run a 4-way tokenizer tournament (own 131K, own SuperBPE, Qwen 248K, DeepSeek-V4 129K) scored in
  BPB, fertility on product languages and tokens per timeline JSON, *before* the architecture tournament.
- Default to Qwen 248K on a tie.
- Either way, the special-token policy in §10.1 applies.

---

## 11. Serving

| Item | Evidence | Rec. |
|---|---|---|
| **Engines now cover most of M63's hybrid path** | vLLM main (2026-12-25) [P]: hybrid prefix caching with shared-prefix checkpoints and a t−1 state kept for tool retries; P/D disaggregation for GDN/Mamba hybrids with state transfer; KV offloading of recurrent checkpoints; **MTP on a hybrid's prefill instance**; Kimi-Linear / Kimi-K3 (KDA + MTP) supported. SGLang: separate state pool, default **FP32** KDA/GDN state, checkpoint level 2 [P]. | Contradicts IMPROVEMENTS' "hybrid + MTP + P/D is not validated". Keep deferring P/D on cost grounds only. M63 needs a model port (reusing Kimi-Linear and Qwen3.5 modules), not new kernels. |
| **Recurrent-state precision changes output length** | Nemotron 3 Super: FP16 state cache, accuracy flat (72.91 → 73.24) but **completion tokens +37–40%**; stochastic rounding fixed it [P]. BF16 has fewer mantissa bits than FP16 [D]. STEPQuant: uniform state quantisation drops sharply even at 8 bits [P]. | **FP32 KDA state** (36 MiB per session, 2.3% of a 128K FP8 KV) [D]. `runtime/capacity.py` `serving_footprint` defaulted to bfloat16 [C]; now FP32 (§12 #13). Add a verbosity gate (median completion tokens within ±5%) to every quantisation change. |
| **MTP** | Nemotron 3 Super trains 2 shared-weight MTP layers: acceptance length 3.45 at draft 7, vs 3.33 for Qwen3-Next [P]. On a GDN-MoE model, verification time grows +71% from 4 to 16 tokens [P]. For coarse top-2-of-64 MoE at batch 1, drafting k=3 touches about 2× the expert bytes [D]. | `mtp.layers: 2, share_weights: true` (already implemented); k adaptive 1–3 via vLLM adaptive verification; an MTP-healing step after RL; a post-quantisation acceptance gate. ABLATE schema-forced filling of the action envelope (ToolSpec: up to 4.2× on tool calls [P]) and suffix decoding. |
| **NVFP4 by PTQ** | Nemotron 3 Super NVFP4 PTQ with AutoQuantize (routed experts FP4, attention and Mamba projections FP8/BF16): 99.8% median accuracy; RULER-1M 91.60 vs 91.64 BF16 [P] | PTQ first, QAT as fallback (but see §8.2 on rollout precision). Keep router (FP32), attention projections, MTP and LM head out of FP4. |
| FP8 KV | Held to 1M on Nemotron 3 Super [P]; the Hopper 128K NIAH drop was an FA3 accumulation bug, since fixed [S] | Keep, with the per-engine 128K gate |
| Checkpoint accounting | SGLang: 5 state slots per running request, about 2 per idle session [P] | Replace `checkpoint_every` in `capacity.session_footprint` with engine-policy accounting |

---

## 12. Findings in this repository's code

Each item was checked in the code for this document [C]. None is a bug in the reference semantics. They are
places where the research says the default or the scope should change. Line numbers refer to the code as it was
before the fixes. **Status** records what landed on 2026-12-25 and 2026-12-26 (`IMPLEMENTATION.md` decisions 19,
20 and 21).

| # | Where | Finding | Change | § | Status |
|---|---|---|---|---|---|
| 1 | `model/interleave.py:38-61` | `TextPart`, `ImagePart`, `AVPart` default to `Trust.USER` | Default media to `Trust.UNTRUSTED`; explicit delegation for briefs | 9 | **Done**: `ImagePart`/`AVPart` default to `UNTRUSTED`; text stays `USER` |
| 2 | `runtime/planner.py:86` | Artifacts bundle (incl. content-derived summaries) ingested as `TOOL_VERIFIED` | Field-level trust; derived content inherits the lowest input trust | 9 | **Done**: each summary carries its artifact's trust, capped at `TOOL_VERIFIED` (`UNTRUSTED` if quarantined); field-level trust inside tool outputs via `untrusted_output_fields` and the trust minimum (§9 rule 3, decision 20). |
| 3 | `model/interleave.py:156`, `runtime/planner.py:70` | Trust reaches the model as one opening token on untrusted text only | `trust_ids` per token (ASIDE arm); closing token + media markers as stopgap | 9 | **Done**: the `<\|trust_untrusted\|> … <\|/trust_untrusted\|>` markers, plus per-token `trust_ids` with the ASIDE rotation arm (`model.trust_conditioning: aside_rotate`, or `additive`) through interleave, session, planner, speculative decoding and prefix-cache keys (decision 21). The trust-gated attention/KDA arm and `trust_ids` in `data/packing.py` are open. |
| 4 | `train/tournament.py:181, 211-212` | One seed, 8 eval batches, synthetic batches by default, ranked on LM loss | BPB vector, checkpoint + seed noise, end-of-decay comparison | 3 | **Done** (opt-in): `seeds`, a per-category BPB vector (`eval/bpb.py`), checkpoint + bootstrap + seed noise per metric with an SNR flag, end-of-decay comparison by a cooldown branch, merge readouts, a post-SFT hook and non-inferiority floors (decision 21). Real BPB suites, a held-out batch source and generative post-SFT evals need data. |
| 5 | `configs/proxy_1b3.yaml:5,7`, `proxy_300m.yaml:4,6`, `pilot.yaml:7` | Proxy MoE sparsity 17.6% (vs 4.6%) and recurrent width 1.0× (vs 0.5×) | `proxy_moe_1b.yaml` (64×384 top-2); width arms | 3 | **Done**: `configs/proxy_faithful.yaml` (64×384 top-2 + shared, 0.5× width); `gdn.value_heads` and the width arms (half, GVA 1×/2×, iso-active versions via `match_active`). |
| 6 | `eval/bfcl.py:18` | Multi-turn and executable categories out of scope (about 30% of v4 weight covered) | Add multi-turn; add τ²-bench to `m63 parity` | 7 | **Done**: BFCL multi-turn and executable categories (60% of v4 weight; the agentic 40% is open), τ²-bench pass^k, Timeline-Bench, FrontierCutBench and EditGround in `m63 parity`. Official data and backends are not bundled. |
| 7 | `agent/escalation.py:531` | `evaluate_policy(flagship_success: float = 1.0)` assumes the flagship always succeeds | Paired per-item outcomes; fail loudly without them | 8 | **Done**: per-item paired outcomes accepted; metrics report `helpful_escalation_rate` and `flagship_success_assumed`. The scalar default stays for existing callers, flagged as an assumption. |
| 8 | `model/moe.py:63` | `torch.topk` routing without guaranteed stable tie-breaking | Stable / deterministic top-k (RL parity) | 8 | **Done**: `stable_topk_indices`, ties toward the lower index |
| 9 | `model/moe.py:65` | Weights normalised to sum 1; no `routed_scaling_factor` | Add the key before any top-k ≥ 4 arm | 5 | **Done**: `moe.routed_scaling_factor` (default 1.0) |
| 10 | `model/kda.py:81` | Unbounded `-exp(A)·softplus(z)` decay | Lower-bounded `-5·sigmoid(...)` option | 4 | **Done**: `gdn.kda_decay_lower_bound` (−5 in `recommended.yaml`) |
| 11 | `model/gdn.py:102` | SiLU output gate in the GDN arm | Sigmoid gate | 4 | **Done**: `gdn.output_gate_activation: sigmoid` option |
| 12 | `train/trainer.py:44` | AdamW only | Muon with parameter groups (§5) | 5 | **Done**: `training.optimizer: muon` (`train/muon.py`), per-expert and per-head orthogonalisation, update-RMS matching; tournament arms at 1×/2×/4× batch. |
| 13 | `runtime/capacity.py:137` | The serving view (`serving_footprint`) assumes bfloat16 recurrent and memory state. (`configs/serving.yaml:9` is `memory.state_dtype`, the neural-memory snapshot dtype, not the recurrent state; the first version of this table conflated the two.) | FP32 (or FP16 + stochastic rounding); verbosity gate | 11 | **Done**: FP32 default (128K reference session 3.84 → 4.18 GB) and `m63 verbosity-gate`. Engine length data is still needed to run the gate. |
| 14 | `runtime/planner.py:40` | `assistant_message` ≤160 chars; no reasoning slot before the envelope | Bounded reasoning segment (ablation) | 7 | **Done**: `runtime.reasoning_budget_tokens` (off by default; arms 128 and 512), logged untrusted and never parsed. |
| 15 | `runtime/event_log.py:32` | No compaction event kind | `context_compaction` derived-view event | 7 | **Done**: derived-view event, tiers, heuristic and trained-compactor interface, planner integration, training-pair export, `m63 compaction-eval` (off by default). A trained compactor is open. |
| 16 | `data/mixture.py` `STAGE_A` | 0.35T text-only warm-up is the default | Early low-ratio media default; warm-up as control | 6 | Open (needs the proxy result first) |

Also landed with these:
- the SwiGLU clamp option `moe.ffn_clamp` (§5);
- `recommended.yaml` adds untied embeddings, the KDA decay bound, the SwiGLU clamp at 10 and 2 shared-weight
  MTP depths;
- tournament variants `kda_k3_decay`, `ffn_clamp10`, `untied_embeddings`, `gdn_sigmoid_gate`.

---

## 13. What this changes in IMPROVEMENTS.md

| IMPROVEMENTS.md item | Status | New position |
|---|---|---|
| (absent) Start from open weights | **New** | Mandatory pilot arm (§2) |
| §1.2 KDA over GDN | Confirmed, extended | Kimi K3, Ling-3.2 and GLM-5.3 ship KDA; FlashKDA is MIT. Add lower-bounded decay. |
| §3 Keep 3:1 | Confirmed | Qwen4, K3, GLM-5.3 (Ling-3.2 runs 7:1 at 560B; keep the 7:1 arm) |
| §3 GDN-2 ablate | **Contradicted** | DEFER: numerical failure at 64K; lost to KDA. Licence resolved: FLA port MIT. |
| §3 Value heads 32 ablate (★) | **Upgraded** | Top priority: M63 is at 0.5× hidden vs 1.7–2.7× for peers; the proxies hide it |
| §3 AttnRes ablate (★) | **Upgraded** | Top priority; residual family (Block AttnRes, Gated Residual, mHC) |
| §3 NoPE ablate | Weakened | Only with a post-SFT termination gate (Qwen's endless-generation finding) |
| §3 Untie embeddings ablate | **Upgraded** | ADOPT (peer unanimity) |
| §1.3 MSA/DSA ablate (★★) | **Upgraded** | Planned Stage C/D QSA-style conversion behind a parity gate |
| §1.8 Memory off | Confirmed | Plus compaction anchored to the event log as the long-session mechanism |
| §9 Loop "stays an experiment" | **Sharpened** | Reject optional loop for v1; ablate one always-on compute-matched loop |
| §5 Fine-grained 128/4 (">7× leverage") | **Corrected** | The 7× is MoE vs dense; G≈11 adds about 6%. Add LatentMoE; fix proxy sparsity first. |
| §5 Muon 1.1–1.25× [U] | **Resolved** | About 1.1× tokens plus 2–3× batch headroom |
| §5 WSD adopt | Qualified | WSD + minus-sqrt 20% + merge readouts; cosine control (Kimi K3 preferred cosine) |
| §5 NVFP4 pretraining defer | Confirmed, quantified | 4.5 bits/value; +2.5% / −3.1% vs MXFP8; reject for v1 |
| §4 Stage A text-only warm-up (now the code default) | **Contradicted** | Early low-ratio media default; warm-up as control arm |
| §1.6 "Every peer omni model started from a text model" | Qualified | True for omni; Qwen3.5 (VL) trains early-fusion |
| §1.6 IFEval regression −3.7 to −7.2 | **Updated** | IFEval now usually holds; losses moved to BFCL, long context, math, code. Widen the parity gate. |
| §4 Timing contract ±160 ms | **Contradicted** | Anchored edit points resolved by sidecars (models are about 1–2 s accurate) |
| §4 Whisper audio init ablate | **Replaced** | AuT (Qwen3-ASR encoder, near-exact shape) primary; Parakeet second |
| §4 "No omni model trains its ViT from scratch" | **Contradicted** | LongCat and Kimi K3 did; add a from-scratch + distillation governance arm |
| §4 DeepStack ablate | Downgraded | DEFER (Qwen3.5 removed it) |
| §5 Encoder freezing "not researched" | **Filled** | §6 |
| §6 Rephrasing costs 50–330K GPU-h | **Corrected** | About 17–34K H100-h with 1–2B generators and structured formats |
| §6 Swarm of 128 × 300M proxies | Updated | About 78 × 30–60M proxies at target sparsity, plus 1B-active confirmation |
| §7.1 Cross-tokenizer distillation off-policy only | **Contradicted** | On-policy cross-tokenizer OPD works; matching is a preference |
| §7.2 OPD ~10× cheaper [U] | **Resolved** | Qwen3 Table 21: 1,800 vs 17,920 GPU-h (math/code, teacher cost excluded). OPD is now the merge stage. |
| §7.3 GSPO default | **Contradicted** | Token-level IS-corrected PG + R3 default; GSPO an arm |
| §7.3 "No framework supports this architecture" | Partly outdated | NeMo RL validated Qwen3.5 GDN-MoE recipes; FlashKDA is open [S/P] |
| §7.6 No hybrid thinking in v1 | **Updated** | One checkpoint with `off` / `low` effort and preserved short reasoning across tool turns; flagship as high tier |
| §7.7 RouteLLM-style router | Revised | Keep the logistic router; change target, decision points and thresholds |
| §8 Hybrid + MTP + P/D not validated | **Contradicted** | Documented in vLLM main |
| §8 GDN/KDA state "BF16 or FP32" | **Corrected** | FP32 (FP16 state gave +37–40% verbosity) |
| §8 NVFP4 experts after QAT | Updated | PTQ first unless FP4 is a launch target (then QAT from SFT so rollouts match) |
| §8 MTP k=1 load-gated | Extended | 2 shared depths, adaptive k 1–3, healing after RL |
| (absent) Security track | **New** | §9 |
| (absent) Agentic environments, compaction, eval | **New** | §7 |
| Unverified: provider anti-competition terms | Checked [S] | OpenAI's usage policies (effective 2026-11-20) bar using outputs to train substitutes; Anthropic's commercial terms bar competing models. Still confirm with counsel. |
| Unverified: GPU prices | Checked [S] | Late-Dec 2026 on-demand: H100 about $2.6–4.5/h, H200 about $5.2/h, B200 about $7.7–8.4/h; hyperscalers higher |

---

## 14. Prioritised roadmap

"Either" means the item applies whether M63 starts from scratch or from open weights. "Scratch" means it applies
to the from-scratch arm only.

| # | Change | Area | Impact | Effort | Risk | When | Applies | Default / ablate |
|---|---|---|---|---|---|---|---|---|
| 1 | Fix the tournament: BPB vector, noise model, end-of-decay, post-SFT evals, target-sparsity proxy | eval | ★★★ | M | L | now | either | default |
| 2 | Open-weight-init pilot arm + governance decision | strategy | ★★★ | M | M | pilot | — | ablate (decisive) |
| 3 | Media untrusted by default, field-level trust, action classes, argument provenance | security | ★★★ | L–M | L | now | either | default |
| 4 | Editing-environment factory + fault injection + recovery metric | agentic | ★★★ | H | M | now → RL | either | default |
| 5 | Eval: BFCL multi-turn, τ²-bench, compaction suite, Timeline-Bench / FrontierCutBench, EditGround; widen parity gate | eval | ★★★ | M | L | now | either | default |
| 6 | Event-log-anchored compaction (event kind, tiers, training) | agentic | ★★★ | M | M | SFT/RL | either | default; ablate trained vs heuristic |
| 7 | Anchored edit points + `media.inspect` zoom tool | multimodal | ★★★ | M | L | now | either | default |
| 8 | Post-training pipeline: parity P0, specialists, multi-teacher OPD, IS-PG + R3, RLCR, per-step escalation | post-training | ★★★ | H | M | post-training | either | default |
| 9 | FP32 recurrent state everywhere + verbosity gate | serving, RL | ★★ | L | L | now | either | default |
| 10 | SecPO + adversarial training; injection-invariant OPD; mm-injection and adaptive evals | security | ★★ | M | M | post-training | either | default |
| 11 | Recurrent width (`value_heads`) iso-active arms | arch | ★★ | L | L | proxy | scratch | ablate (top) |
| 12 | Residual stream (Block AttnRes / GR / mHC) | arch | ★★ | M | M | proxy | scratch | ablate (top) |
| 13 | QSA-style sparse attention conversion in Stage C/D | arch, serving | ★★ | H | M | pilot | either* | default behind gate |
| 14 | Early low-ratio media curriculum (warm-up as control) | curriculum | ★★ | L | M | proxy | scratch | default + control |
| 15 | AuT audio init; tubelets; per-frame-group timestamps; encoder freezing schedule | multimodal | ★★ | M | L | encoder work | either | default / ablate |
| 16 | Batch 16–32M, LR 3–4.5e-4, MoE-CompleteP, Muon arm, SwiGLU clamp, minus-sqrt WSD + merging | training | ★★ | M | M | proxy | scratch | ablate → default |
| 17 | MoE geometry: LatentMoE / 128×768 top-4 / more total parameters | arch | ★★ | M | M | proxy | scratch | ablate |
| 18 | Tokenizer tournament (or inherit with §2) and special tokens from Stage A | data | ★★ | L | L | before arch tournament | either | decide |
| 19 | Olmix mixture search at target sparsity; 1–2B rephraser at 10–20%; ≤2 media epochs | data | ★★ | M | L | step 6 | either | default |
| 20 | KDA lower-bounded decay; untied embeddings | arch | ★ | L | L | now | scratch | default |
| 21 | Always-on SMELT loop; n-gram embedding (extra-parameter); NoPE (gated); kv_heads 2; first-layer dense | arch | ★ | M | M | proxy / pilot | scratch | ablate |
| 22 | Drop the optional think-harder loop from v1 plans | scope | ★ | L | L | now | either | default |
| 23 | 2-depth shared MTP, adaptive k, healing; NVFP4 PTQ; engine port on the Kimi-Linear path | serving | ★★ | M | M | serving bring-up | either | default |
| 24 | Reduced long-context budget (Stage C ≤100B, D ≤50B) | curriculum, cost | ★ | L | M | pilot | either | ablate |

\* QSA conversion applies to an open-weight base too, as continued pretraining.

**Status in this repository (2026-12-26; `IMPLEMENTATION.md` decisions 19–21).** "Code done" means the
mechanism, its config keys, validation, accounting, tournament arms and tests exist and are off by default.
No item has been run at proxy scale or above, so no arm has evidence yet.

| # | Status | What remains |
|---|---|---|
| 1 | Code done: BPB vector, checkpoint/bootstrap/seed noise, end-of-decay cooldown branch, merge readout, post-SFT hook, floors; target-sparsity proxy (`proxy_faithful`) | Real BPB suites and held-out data; generative post-SFT evals; GPU runs |
| 2 | Open | A decision and compute (pilot arm on open weights) |
| 3 | Done (decisions 19, 20) | Residual gaps in §9 |
| 4 | Open | Environment factory, fault injection and the recovery metric need their own design and data |
| 5 | Code done: BFCL multi-turn + executable, τ²-bench, Timeline-Bench, FrontierCutBench, EditGround, `m63 parity` margins, compaction suite on fixtures | Official data and backends; 128K/256K compaction sessions; trained checkpoints |
| 6 | Code done: event kind, tiers, heuristic and trained-compactor interface, planner integration, pair export, eval | A trained compactor (SFT/RL) |
| 7 | Done: anchored edit points, `apply_edit@3`, `media.inspect@1` | Real sidecar models for the media index |
| 8 | Open | Post-training compute and data |
| 9 | Done: FP32 state default, `m63 verbosity-gate` | Engine length data to run the gate |
| 10 | Code done: `mm_injection`, `adaptive_attack`, Tier-2 table, ASIDE trust-rotation arm | SecPO / adversarial training, injection-invariant OPD, RL and human red teams |
| 11 | Code done: `gdn.value_heads`, width arms, iso-active refit | Proxy runs |
| 12 | Code done: Block AttnRes, gated residual, mHC, GatedNorm | Proxy runs; FP8/FP4 robustness of AttnRes |
| 13 | Code done: QSA indexer, dense → sparse conversion, warm-up and joint phases, decode-read accounting | Warm-up and joint runs, RULER/MRCR gate, fused kernels |
| 14 | Open | The proxy result, then a curriculum decision |
| 15 | Code done: AuT front end and loader, tubelets, frame-group stamps, encoder freeze schedule | AuT weights (synthetic checkpoints only so far); stamp text in the data pipeline |
| 16 | Code done: batch/LR arms, Muon, SwiGLU clamp, minus-sqrt WSD, cosine control, checkpoint merging | MoE-CompleteP; proxy runs |
| 17 | Code done: LatentMoE, first dense layers, 1.5×/2× total arms. The reference adopted DeepSeek-V4.1-style fine-grained experts (160 × 640 top-6, G = 12.8; IMPLEMENTATION.md decision 24), which retired the 128×192 top-4 arm | Proxy runs (incl. the `moe_router_v3` and `moe_blueprint_top2` controls) |
| 18 | Enabled: per-candidate BPB suites allow a tokenizer tournament | Trained tokenizers and the decision |
| 19 | Open | Data work |
| 20 | Done (decision 19) | — |
| 21 | Code done: always-on loop (+ matched control), n-gram embedding, NoPE with a pending termination gate, `kv_heads_2`, first-layer dense | Proxy runs; post-SFT generations for the NoPE gate |
| 22 | A planning decision; the loop stays off by default | — |
| 23 | Code done: 2-depth shared MTP, adaptive k, NVFP4 PTQ simulation and capacity | MTP healing, real FP4 kernels, engine port |
| 24 | Open | A curriculum decision at the pilot |

---

## 15. Evidence status and open questions

**Re-checked for this document [✓]**, against the primary text or config:
- Qwen3.5-397B-A17B and Qwen3.5-35B-A3B configs: 3:1 layout, value heads, KV heads, expert counts, FP32 state,
  vocabulary.
- Licences: Qwen3.5-397B-A17B and Qwen3.5-35B-A3B-Base (Apache-2.0), Kimi-Linear-48B-A3B-Base (MIT),
  Nemotron 3 Nano Omni (NVIDIA Open Model Agreement).
- Qwen4-35B-A3B config: gated residual 4 branches rank 256; QSA budget 2048, compress 4; 3-gram embedding at
  layer 2; 1M context.
- SecPO: 8.8% vs 78.8% ASR@800.
- Timeline-Bench: 15/56 = 26.8%; 562 of 771.
- RECAP: +4.6 / +4.3 on Qwen3.5-4B.
- The Ling-law arithmetic, reproduced by [`ling_el.py`](research/2026-12/ling_el.py).
- All sixteen repository findings in §12 [C].

**Resolved from IMPROVEMENTS.md's unverified list:**

| Item | Resolution |
|---|---|
| OPD cost ratio | Qwen3 Table 21 |
| NVFP4 bit overhead | 4.5 bits per value |
| Ling granularity definition | G = 2·d_model/d_expert |
| GDN-2 licence | NVIDIA code non-commercial; FLA port MIT-headed (not legal advice) |
| Muon gain at 5B active | About 1.05–1.15× |
| Provider terms | [S] |
| GPU prices | [S] |

**Still open [U]:**
- No study validates small-proxy transfer to a 5B-active, 62B-total hybrid multimodal MoE, whether for
  mixtures, architecture or LR.
- Recurrent-width scaling and Gated Residual vs AttnRes rest on peer configs and Qwen's own head-to-head.
- Several key numbers come from abstracts only, including "Attention Amnesia" (shown on distilled hybrids) and
  Heads of Security.
- Kimi K2.5's early-fusion ablation scale is unstated. Reproduce it at proxy scale before dropping the warm-up
  permanently.
- SMELT's looped gains were fitted only to 2.2e21 FLOPs, on pure attention with top-8 routing at 4K context.
- Cross-tokenizer OPD is shown only at ≤9B students on math, code and SWE. RLCR's 14B replication reportedly
  failed. StepGate is 1.5B/7B on scripted tasks.
- ReplaySSM for KDA in vLLM, and engine support for host-offloaded n-gram tables, are unconfirmed.
- Licences still to read: Kimi K3, Timeline-Bench task redistribution, FrontierCutBench, the SecPO training set
  (no licence stated), the NVIDIA Data Access Agreement, and the AuT and PE training-data provenance.
- Nemotron 3 Nano Omni was improved with Qwen3.5 and gpt-oss outputs, so its lineage needs counsel before it is
  used as a base.
- Pexels, Pixabay, openai.com, thinkingmachines.ai and arxiv.org pages could not be fetched directly; claims
  that rest on them are [S].

**Track reports** (full findings, per-claim tags, dated sources):

| Track | Report |
|---|---|
| A | [Backbone](research/2026-12/A_backbone.md) |
| B | [MoE and training](research/2026-12/B_moe_training.md) |
| C | [Agentic](research/2026-12/C_agentic.md) |
| D | [Post-training](research/2026-12/D_posttraining.md) |
| E | [Multimodal](research/2026-12/E_multimodal.md) |
| F | [Security](research/2026-12/F_security.md) |
| G | [Loop, memory, serving](research/2026-12/G_loop_memory_serving.md) |
| H | [Data and evaluation](research/2026-12/H_data_eval.md) |
