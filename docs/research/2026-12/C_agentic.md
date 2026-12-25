# Track C: Agentic and orchestrator capability (tool calling, multi-turn agent training, long-session context)

Research date: 2026-12-25. Repository read-only; nothing in `/home/user/leg-os` was edited.

**Tags.** [P] = I read it in the primary source (paper full text via the HF connector, model/dataset card, or repo file).
[S] = search snippet or abstract-only secondary. [U] = unverified or conflicting. [D] = my own arithmetic from tagged inputs.
All vendor numbers are **author-reported** unless marked independent.
**Access limits.** arxiv.org, alphaxiv.org and github.io were unreachable from this session. For the Kimi K3 report, the NVIDIA context-API paper, ReSum, AgentFold, MEM1 and "Benchmarks are compaction-friendly", only the abstract or the README was readable.

**What M63 has today (from the repo):** `eval/bfcl.py` scores only BFCL single-turn categories: simple, multiple, parallel, parallel_multiple and irrelevance ("Multi-turn and executable categories are out of scope").
`agent/schemas.py` makes the model emit a JSON `m63.actions/v1` envelope from its first token. There is no free-text reasoning slot outside the JSON; `assistant_message` is limited to 160 characters by `PlannerConfig`.
`runtime/event_log.py` `EVENT_KINDS` has no compaction or context-view event. Neural memory is off (`configs/recommended.yaml`).
Blueprint §9 plans an Orchestrator SFT slice, a Long-session SFT slice and "Verifiable agentic RL 100K–1M trajectories", but gives no recipe.

---

## 1. Top findings, ranked by expected impact on M63

### F1. The main lever in 2025–26 open models is diverse, verifiable agent environments and synthetic tools, not model size. **ADOPT (build an "editing-environment factory").**

Concrete recipes:

| Model (date) | Tools / environments | Task synthesis and verification | Result tied to it |
|---|---|---|---|
| Kimi K2 (Jul 2025) | 3,000+ real MCP tools plus **20,000+ synthetic tools** evolved from a domain hierarchy; "thousands" of agents (system prompt + tool subset) | Rubric per task; LLM user personas; a **stateful tool simulator with controlled stochasticity** (successes, partial failures, edge cases); an LLM judge keeps only rubric-passing trajectories; real sandboxes for code; 10,000+ concurrent sandboxes [P] | Feeds the SFT tool-use stage [P] |
| DeepSeek-V3.2 (Dec 2025) | **1,827 synthesized environments, 4,417 tasks** (General Agent); tens of thousands of SWE environments | An agent builds a DB, then tools as functions, then task + solution + **Python verifier**, raising difficulty iteratively. Kept only if **pass@100 > 0** [P] | RL **only** on synthetic general-agent tasks (non-thinking) clearly improved τ²-bench, MCP-Mark and MCP-Universe; **RL on code + search alone did not** [P]. V3.2-Exp solved 12% of sampled synthetic tasks, frontier models at most 62% [P]. RL compute is now >10% of pre-training cost [P] |
| GLM-4.5 (Aug 2025) | Real APIs and MCP servers plus LLM-simulated tools | Four steps: framework/tool collection → task synthesis → trajectory generation with an LLM user simulator → **multiple judge agents**, keep successes only [P] | Function-calling RL: step-wise strict reward (1 only if format is correct **and** the call exactly matches) plus end-to-end multi-turn RL with a simulated user. **A format error halts the rollout with reward 0** [P] |
| GLM-5 (Feb 2026) | **10k+ verifiable SWE environments** across 9 languages; thousands of terminal environments (>90% Docker build success); slide-generation environment | Multi-task rollout orchestrator, >1k concurrent rollouts; samples that fail from environment collapse are dropped [P] | Slide environment uses a 3-level reward: static markup, runtime render geometry, visual [P] (a close analogue of timeline + render verification) |
| LongCat-Flash-Thinking-2601 (Jan 2026) | **10,000+ environments, 20+ domains**, up to **32,000 concurrent** | Automated environment construction; **curriculum of multi-type noise injection** [P] | τ²-Bench 88.2% (author-reported) [P] |
| MiniMax-M2 series (May 2026) | Real executable workspaces per domain (SWE Docker environments in 10+ languages, Terminal-Gym from Stack Overflow, office/finance/slides workspaces). The Forge RL gateway was validated on "hundreds of distinct agent scaffolds and thousands of tool invocation formats" | Trajectories distilled from rotating teachers under **perturbed scaffolds**; acceptance by artifact-aligned verifiers; **prompt distillation** (full expert guidance at sampling, partly dropped at training) [P] | M2→M2.7 gains track new task families: BrowseComp +33.8, Toolathlon +27.5, GDPval-AA +16.0 [P] |
| ToolVerse (Jul 2026) / EnvScaler (Jan 2026) | 422 MCP environments / 4,438 tools; 191 programmatic environments / ~7K scenarios | Tool-dependency-graph task sampling; rule-based trajectory validators [P] | Even ~200 environments gave significant multi-turn gains on Qwen3 [P] |

**For M63.** The deterministic control plane already is an exact, stateful simulator for timeline operations, which is exactly what Kimi K2 and DeepSeek had to build or synthesize. Do the following:

1. Make each editing workflow family (assemble from brief, trim/tighten, captions, music-to-beat, reframe, restructure, repair/undo, multi-asset) a parameterized environment generator: assets + brief + initial timeline + **Python verifier over the final timeline diff and a cheap proxy-resolution render probe**.
2. Add tool-schema variants (renamed or reordered parameters, versioned tools, distractor tools) and a subset of third-party MCP tools for out-of-domain generalization.
3. Filter tasks by pass@k (DeepSeek keeps non-zero pass@100; drop always-pass tasks).
4. Target **≥1,000–2,000 environment configurations and ≥5,000 tasks** for v1 RL (DeepSeek-scale), with holdouts split by family (IMPROVEMENTS §7.5).
5. Cost: environment generation is mostly CPU plus teacher tokens. Rendering at proxy resolution keeps verification cheap. Expensive perception tools (ASR, shot detection) should be cached per asset hash.
6. Risk: verifier hacking (reward for "valid but bland" edits). Mitigate with an AaaV-style (Agent-as-a-Verifier, MiniMax) layered reward: hard execution gates, then interaction checks, then a calibrated quality judge.

### F2. Agentic mid-training: put agent trajectories and *compiled state-tracking* data in Stage C/D at long context. **ADOPT a small slice; ABLATE compiled vs raw.**

- GLM-4.5 mid-training: repo-level code 500B @32K → synthetic reasoning 500B @32K → **long-context + agent data 100B @128K**, with best-fit packing so trajectories are not truncated [P].
- GLM-5: 32K (1T) → 128K (500B) → 200K (50B). Synthetic agent trajectories are upsampled in the later stages, plus MRCR-like multi-turn recall data at 200K [P].
- LongCat-2601: 500B at 32K/128K + 40B at 256K with "moderate-scale" synthesized agentic trajectories. The motivation: RL without agentic priming explores inefficiently. Better pass@k on τ²-bench after the enhanced mid-training [P].
- **TrajLong (Tencent Hunyuan, Oct 2026):** at matched budget, compiling trajectories into dense long-context tasks beats both raw and loss-masked trajectories.
  - Three compilers: Retrieval, MultidocQA, **State Tracking** (replay edits from a state anchor; ask snapshot and provenance questions).
  - Setup: 30B background + 10B compiled tokens at 256K. On Qwen3-14B, **each compiler beat SFT-only on all 12 agent benchmarks**; MRCR +4.99 and GSM-Infinite +4.78 points [P]. Scale: 14B dense and 30B-A3B.
- **Qwen-AgentWorld (Jun 2026):** training on next-state prediction (a "language world model") is an effective warm-up that improved 7 agentic benchmarks. As an environment simulator it beat training on real environments alone [P, abstract].
- **GEM (Meituan, Jan 2026):** mining multi-step procedures from ordinary text into tool trajectories gave **+16.5% on BFCL v3 multi-turn** (32B) [P, abstract].

**For M63 (Stage C/D, `data.mixture`):**
- (a) ~**2–4% of Stage C/D positions (≈100–200B)** of agentic trajectories at 32K–256K, with best-fit packing.
- (b) A **TrajLong-style "timeline state-tracking" compiler**, which is nearly free for M63. Replay `timeline.apply_edit` receipts from the event log and ask exact snapshot questions ("in-point of clip c7 after edit 17?", "which edit last moved the music bed?"). Answers are computed by the control plane, so they are exactly correct.
- (c) **ABLATE** a world-model auxiliary objective: given (timeline state, action), predict the receipt or next state. The control plane generates unlimited triples.
- (d) GEM-style mining of *licensed* editing tutorials and transcripts into trajectories that use M63's tool manifest.

Compute: ~6 × 5e9 × 2e11 ≈ 6e21 FLOPs ≈ 4–6K H100-hours plus the long-context attention overhead, i.e. tens of thousands of dollars [D]. The cost is the data, not the GPUs. Risk: agent-format overfitting before SFT. Keep the slice small and track the IFEval/BFCL parity gate.

### F3. Long sessions: a trained compaction policy anchored to the event log should replace neural memory as the default. **ADOPT the design; ABLATE trained vs heuristic compaction.**

Evidence that compaction works and can be trained, including at small scale:

| Work (date) | Setup | Result |
|---|---|---|
| Kimi K3 README (Jul 2026) | BrowseComp, compaction triggered at 300K | **91.2 with compaction vs 90.4 with the full 1M window and no context management** [P]. K3 is trained in "preserved thinking history" mode [P]. Training details of compaction: [U] (report PDF unreadable) |
| DeepSeek-V3.2 (Dec 2025) | Triggered at 80% of 128K | No context management 51.4; Summary 60.2 (avg 364 steps); **Discard-all 67.6**, comparable to parallel scaling with fewer steps [P] |
| GLM-5 (Feb 2026) | Keep-recent-k observation folding, k=5 | BrowseComp 55.3 → 62.0; plus discard-all at 32K → **75.9** [P] |
| MiniMax M2.7 eval (May 2026) | Drop all assistant replies and tool returns at 30% of max context (BrowseComp) [P] | Cheap heuristic in production evals |
| The Complexity Trap (JetBrains, Aug 2025) | SWE-agent on SWE-bench Verified | **Observation masking halves cost and matches LLM summarization**; hybrid saves 7–11% more [P, abstract] |
| **RECAP** (EPFL/ETH, Nov 2026) | **Qwen3.5-4B**, 32K working window, ≤3 compactions, keep last k=1 | BrowseComp-Plus **62.8 vs 58.2** (task-reward GRPO) vs 63.8 at 128K with no compaction. SWE-bench Verified **51.1 vs 46.8** vs 55.5 at 128K. Fewer tool calls. The advantage grows at 16K. Key signal: **self-distillation from the same policy given the full history** (post-compaction KL) plus a distortion reward for the summary; no extra rollouts [P] |
| **CompactionRL** (Z.ai, Jul 2026) | GLM-4.7-Flash 30B-A3B; GLM-4.5-Air | SWE-V **+5.5 (56.0)**, Terminal-Bench 2 **+6.8 (20.2)**; Air +7.0 / +3.1. Uses **PPO with critic + cross-segment GAE + token-level loss normalization** because a compaction splits each rollout into a variable number of segments. **Deployed in GLM-5.2 RL** [P] |
| AutoCompact (Oct 2026) | Learns *when* to compact (task progress, not length); judge-corrected SFT, then RL | SWE-V **+9.2**, SWE-PolyBench +5.0 [P] |
| Context-Folding (ByteDance, Oct 2025) | Branch into a sub-trajectory, then fold it into a summary; FoldGRPO | Matches ReAct with **10× smaller active context** [P, abstract] |
| CompAct-Bench (Nov 2026) | Compaction at 25/50/75% of successful trajectories, 10% retention, matched continuation budget | Post-compaction success **46.0–68.5%** across 12 frontier compactors. Common failures: **premature commitment** (56.7% of early failures) and **progress/state loss** (55.2%). **State persisted in the environment carries much of the load**: with no history, resuming from the reconstructed boundary state gains +18.2/+22.6/+56.3 pp over a cold restart [P] |
| Benchmarks are compaction-friendly (Oct 2026) | OpenCode; PaperBench/ProgramBench/PostTrainBench | Compaction is mostly harmless when progress is on disk, but **summaries drop "how-to" rules**: Codex dropped 2.73 of 3 rules per compaction vs 0.51 for Opus 4.6 [S] |
| NVIDIA model-driven context API (Nov 2026) | Model decides when and what to compact | GPT 6.1 at 32K budget on OfficeQA Pro v2: 21% → 56%; Kimi used up to 41% fewer input tokens. Reusing the KV of the unchanged suffix cut prefill by up to 15% [P, abstract]. Kimi K3 compacts early (RL length penalties) and loses ~8 pts at ≥128K budgets unless told when to compact [S] |

**Why this fits M63.** CompAct-Bench's key finding is that compaction is easy when task state lives outside the context. In M63 the timeline, assets, plans and receipts all live in the authoritative event log. The summary therefore only needs to carry what the log cannot: decisions and their reasons, rejected alternatives, unresolved items, and user preferences stated in chat.

Concrete design (`runtime/event_log.py`, `runtime/session.py`, `runtime/planner.py`):

1. **Three tiers.**
   - Tier 0: observation masking / keep-recent-k for tool receipts and **raw media tokens**. Media is re-referenced by artifact hash plus a text descriptor and re-ingested through a tool on demand; this is the biggest win, since AV positions dominate sessions.
   - Tier 1: a model-written structured compaction at a trigger (start at ~60–70% of 128K and let the trained policy fire earlier).
   - Tier 2: discard-all with the context rebuilt from the log.
2. **New event kind `context_compaction`.** It is a *derived view*, never a source of truth. Payload:
   - covered `(from_seq, to_seq)` and the `chain_hash` at `to_seq`;
   - `summary_blob_hash` (summary stored in the tenant `ArtifactStore`);
   - summarizer model, tokenizer and policy version;
   - `retained_tail_k`;
   - the hash of the **pinned set** (brief, explicit constraints, tool manifest, permissions);
   - `trust = min(trust of covered events)`.
3. **Context rebuild after compaction** = system + pinned set (copied verbatim from the original events, never paraphrased) + **the current timeline rendered fresh from the log** + summary + last k events. The summary cites event IDs, so the model can call a `history.read(event_id)` tool to re-fetch details. This is memory-as-a-tool over the log, Claude-memory-tool style.
4. **Governance.** These mirror today's memory rules:
   - Compactions are branch-local. A fork at event e uses the latest compaction on its lineage with `to_seq ≤ e`, otherwise it recomputes.
   - Verified deletion must cascade to every summary that covers a deleted event.
   - A model or tokenizer upgrade invalidates cached post-compaction recurrent/KV checkpoints. The summary text itself is portable but should be regenerated.
   - **Injection laundering:** a summary of untrusted tool output must not become trusted model text. Carry the minimum trust label forward, and reference quarantined spans by hash instead of paraphrasing them.
5. **Training.**
   - SFT: AutoCompact-style judge-corrected compaction trajectories.
   - RL: compaction inside the rollout loop, with RECAP's full-history self-distillation term. It is teacher-free and cheap, and is effectively on-policy distillation where the teacher is the same model with the uncompacted context.
   - Segment-aware advantages (see §2 on GSPO).
6. **Serving.** After compaction, KDA recurrent state has to be re-prefilled from the new context. Checkpoint the post-compaction state keyed to the compaction event ID. The engine KV-suffix reuse trick (NVIDIA) applies only to the attention layers.

Keep Titans memory as a research track. Promote it only if it beats tiered compaction at matched latency on the 128K/256K session suite **and** on a CompAct-style test.

### F4. Error recovery and robustness to tool faults must be trained explicitly, especially at ~5–10B active. **ADOPT.**

- On BFCL v4 multi-turn, Qwen3-8B recovers from a prior execution error only ~20% of the time vs >50% for Claude Sonnet 4. Smaller models fall into "hallucinated retry loops" [P].
- **Fission-GRPO** turns each failed rollout into a new instance: the trajectory plus diagnostic feedback from a fine-tuned error simulator, then resampled recovery rollouts on-policy. Error recovery +5.7 pts and **overall 42.75% → 46.75%** for Qwen3-8B over GRPO [P].
- **RobustBench-TC** (22 perturbations, 1.5B–32B models): observation noise costs <5%, but **reward-relevant metadata perturbations cost ~40% and transition (runtime) faults ~30%**, and scale alone does not close the gap.
  - ToolRL-DR (domain-randomized RL) on a 3B model keeps ~3/4 of clean accuracy and reaches open 14B function-calling baselines under perturbation [P].
- LongCat noise-injection curriculum [P]. Bench2Robust: +20.7 pp on held-out retail with runtime memory plus RL, +6.3 pp from RL alone [S]. PALADIN: 50K+ recovery-annotated trajectories from injected ToolBench failures [S].
- **For M63:**
  - Inject the control plane's real `ErrorClass` failures in SFT and RL: schema drift, stale `expected_input_hashes`, render timeout, permission denied, partial apply, asset missing.
  - Use Fission-style resampling of on-policy failures.
  - Add the "previous repair failures" escalation feature from the router to RL rewards (escalate after N failed repairs, instead of looping).
  - Add a recovery-rate metric (success conditioned on ≥1 prior error) to the editing-workflow eval.

### F5. The current eval covers ~30% of BFCL v4's weight and none of multi-turn, user-simulated or long-horizon agentic behaviour. **ADOPT the additions listed in §5.**

BFCL's overall score (current `main`) is weighted **non-live 10 / live 10 / irrelevance 10 / multi-turn 30 / agentic (memory + web search) 40** [P, code; the code carries a "TODO adjust the weights" comment]. `eval/bfcl.py` implements only the first three buckets.

New video-editing agent benchmarks now exist and are hard:
- **Timeline-Bench** (Sep 2026; 56 raw-footage → final-cut tasks): best agent **26.8%**, average 14.0%. Humans prefer the reference edit 83.5% of the time. **562 of 771 unresolved runs fail only the calibrated quality test**, because agents "perceive footage through stills and transcripts and check their renders for defects, not craft." Computer-use in DaVinci Resolve: 3.6% [P].
- **FrontierCutBench** (Dec 2026; 225 tasks in 3 determinacy tiers): no agent reaches 60/100 [P].

Both are strong arguments for M63's native AV perception plus a render-and-watch verification loop. VIVID's visual harness added +20.2 pp to Codex on a 100-task editing benchmark [P, abstract].

### F6. Reasoning between tool calls helps; keep it short and preserved within a user turn. **ABLATE (refines IMPROVEMENTS §7.6).**

- DeepSeek-V3.2, non-thinking vs thinking: τ²-bench 77.2 vs 80.3; MCP-Universe 38.6 vs 45.9; **MCP-Mark 26.5 vs 38.0**; Tool-Decathlon 25.6 vs 35.2; Terminal-Bench 2 37.1 vs 46.4 [P].
- DeepSeek's retention rule: keep reasoning across tool turns and **drop it only when a new user message arrives**. Tool calls and results are always kept [P].
- MiniMax M2: stripping prior thinking blocks hurts "consistently", most on deep search and SWE (no table given) [P]. Kimi K3 requires preserved reasoning history [P].
- **Format Tax** (Apr 2026): most of the structured-output accuracy loss in open models comes **from the format-requesting prompt, not the decoder**. Letting the model reason freely before emitting the structure recovers most of it [P, abstract].
- **For M63:** add an optional bounded plan/think segment *before* the JSON envelope, outside the grammar, retained across tool turns within one user turn and dropped at the next user message. Logged to the event log, redactable from exports.
  - Ablate a budget of {0, 128, 512} tokens on hard families. This is still a single model, not "hybrid thinking" toggling; the latency cost is bounded by the budget.

### F7. Constrained decoding guarantees syntax, not correct semantics, and can suppress tool calls or abstention. **ADOPT grammar-union design + tests.**

- Studies of schema constraints on BFCL find they fix format validity, not correctness: **0.0 pts change in AST accuracy** for checkpoints that already emitted valid calls [S, abstract-level].
- Constraints **shift the decision boundary toward calling a tool**, which hurts abstention ("Repair, Not Improvement", Aug 2026) [S].
- **Tool Suppression:** when JSON-schema output and tool calling are both enabled, grammar masks make tool-call tokens unreachable, so several open models stop calling tools while staying schema-compliant. Fix: two-pass execution [P, abstract].
- **For M63** (`runtime/structured.py` stays the correctness oracle; the engine grammar is llguidance or XGrammar):
  - The grammar must be the union of {calls ≥1, `calls: []` + message, escalation-required}.
  - Test abstention and escalation rates **with and without** the grammar on BFCL irrelevance and on M63 "no action needed" and "unsupported tool" items.
  - Keep reasoning outside JSON strings (F6).
- Note on the format itself: GLM-4.5 replaced JSON arguments with an XML-like `<arg_key>/<arg_value>` template to avoid heavy escaping when arguments contain code, with no loss in call accuracy [P]. M63 arguments with long captions or scripts face the same issue. ABLATE a special-token argument format that the runtime converts to `m63.actions/v1` JSON.

### F8. Function-calling SFT data for ~5–8B models: what moves BFCL and τ-bench. **ADOPT (with licence filter).**

- **Toucan-1.5M** (495 real MCP servers, 2,000+ tools; Apache-2.0) [P]:
  - Qwen2.5-7B: BFCL v3 55.10 → 58.26 (+3.16), 14B +7.40, 32B +8.72.
  - Gains concentrate in multi-turn (7B 12.88 → 22.62).
  - **But 7B non-live AST fell 84.19 → 78.52 and τ²-telecom fell 16.70 → 10.50.**
  - The ablation's largest single BFCL gain came from **irrelevance (no-call) data**: 60.16 → 64.74 [P].
  - Lesson: at small scale, synthetic tool SFT can regress categories. Gate per category, as the parity gate already does.
- **APIGen-MT** [P]: blueprint-then-simulate (API dependency graph, read/write API sampler, **policies compiled to unit tests**, committee review, best-of-4 stabilized user simulator). Agentic feedback raised task-config success from 28% to 70%. xLAM-2-8B BFCL v3 multi-turn 69.25%; τ-bench 46.7% [S].
  - **Data and models are CC-BY-NC: use the recipe, not the data.**
- **Nemotron-SFT-Agentic-v2** (Dec 2025, **CC-BY-4.0**, commercial use stated): 707,052 tool-calling + 278,880 customer-service conversations across 838 domains + 5,968 search trajectories. Simulated and judged with DeepSeek-V3.2 and GLM-4.6 (both MIT) [P].
- **RL on top:** ToolRL (fine-grained format + correctness reward, GRPO) reports +17% over base and +15% over SFT models [P]. Tool-N1 (binary reward, GRPO) found SFT-then-RL is not necessarily better than pure RL at 7B/14B [P].
- **For M63 SFT:** licence-clean public seed (Nemotron-SFT-Agentic-v2 + Toucan subset) for generality, plus in-house timeline trajectories, which should be the majority of the orchestrator slice. Required content:
  - irrelevance/no-call, missing-parameter → ask, missing-tool → escalate, error recovery, compaction turns;
  - tool-schema perturbations (Hammer-style name/param masking; MiniMax scaffold perturbation).

### F9. Hybrid or sparse attention can hurt long agentic tasks even when standard long-context tests look fine. **ADOPT as a tournament requirement.**

- MiniMax M2-scale ablation, after SFT, full attention vs hybrid SWA [P]:
  - SWE-verified 54.7 vs 50.2;
  - **τ²-telecom 32.5 vs 21.0** (retail went the other way, 62.3 vs 67.5);
  - BrowseComp-zh 32.8 vs 28.7.
- GLM-5: 1:1 GDN converted from GLM-9B by continual training: RULER@128K −11.28 [P].
- These are SWA hybrids or converted GDN, not KDA trained from scratch, so they do not refute IMPROVEMENTS' KDA choice. They do mean that the proxy tournament (`train/tournament.py`) must include τ²-style multi-turn and >32K agentic tasks, not only RULER.

---

## 2. Things in IMPROVEMENTS.md that new evidence updates or contradicts

| IMPROVEMENTS item | Update |
|---|---|
| §1.8 / §3 "Kimi K3 uses context compaction instead [GH]" | **Confirmed with numbers:** BrowseComp 91.2 with compaction at 300K vs 90.4 with full 1M [P]. Compaction is now trained in RL in production (CompactionRL in GLM-5.2's pipeline [P]). Extend from "memory off" to "compaction anchored to the event log is the long-session mechanism" (F3). |
| §7.3 GSPO default + DAPO dynamic sampling | Compacted rollouts split into variable numbers of segments. CompactionRL found group-relative normalization "ill-suited" and used PPO + critic + cross-segment GAE [P]. RECAP and ReSum kept GRPO by broadcasting the trajectory advantage to segments [P/S]. **ABLATE** GSPO-with-segment-broadcast vs PPO-critic for compaction RL only. |
| §7.2 On-policy distillation sized at ~10% of RL | RECAP's post-compaction self-distillation is a **teacher-free OPD variant** at no extra rollout cost [P]: adopt inside RL. GLM-4.5 "iterative distillation" (RL → refresh the SFT cold-start with RL outputs → RL again) is another cheap pattern [P]. |
| §7.5 NeMo Gym/OpenEnv environment scaling, holdout by family | Keep. Add scale targets (DeepSeek 1,827 environments / 4,417 tasks; LongCat 10k+; GLM-5 10k+ SWE), pass@k task filtering, noise-injection curriculum, and dropping samples whose environment collapsed [P]. Infra details worth copying: **token-in-token-out gateway** (GLM-5), **windowed-FIFO scheduling (W≈0.3N)** and **prefix-tree merging (up to 40× training speedup)** (MiniMax) [P]. |
| §7.6 "No hybrid thinking in v1; bounded plan field" | Refine: evidence favours **short reasoning preserved across tool turns** (F6). Not a hybrid toggle; ablate the budget. |
| §8 Engine grammar (llguidance/XGrammar) | Keep, but add: the grammar union must include no-call and escalation; test abstention under constraints; tool-suppression risk (F7). |
| §1.6 IFEval/BFCL parity gate | The BFCL scorer covers only single-turn (≈30% of v4 weight). Add executable multi-turn categories to the parity gate; Toucan shows category regressions at 7B (F8). |
| "Test what MiniMax M2 failed on" | The M2-series report now gives SFT-level agentic deltas for hybrid SWA (F9) [P]. |
| §7.8 Flagship-distillation legal caveat | Practical route: MIT-licensed open teachers (DeepSeek-V3.2, GLM-4.6/5) and CC-BY-4.0 data (Nemotron-SFT-Agentic-v2). **Exclude** APIGen-MT-5k / xLAM-2 (CC-BY-NC) [P]. Kimi K3 (KDA + gated MLA, natively multimodal, the closest architectural relative of M63) ships under a custom "Kimi K3 License" whose terms I did not read [U]. |
| Blueprint §9 "Verifiable agentic RL 100K–1M trajectories" | Consistent with DeepSeek, GLM and MiniMax practice. Specify environments and tasks, not just trajectory counts. |

---

## 3. Recommendations for M63

### 3a. Agentic data plan (mid-training → SFT → RL)

| Stage | Content | Size (planning) | Config / module | Decision |
|---|---|---|---|---|
| Stage C/D mid-train | Agentic trajectories (public licence-clean + in-house timeline), best-fit packed at 32K–256K; observations as context | 2–4% of Stage C/D (~100–200B pos.) | `data.mixture`, `data/packing.py` | ADOPT |
| Stage C/D mid-train | **Timeline state-tracking compiler** (snapshot/provenance QA replayed from event logs); retrieval over long asset descriptors | ~25–50% of the agentic slice (TrajLong used 10B of 40B) | new compiler in `data/pipeline.py` fed by `agent/timeline.py` replay | ADOPT |
| Stage C/D mid-train | World-model auxiliary: (state, action) → receipt / next state | 5–20B | same | ABLATE |
| Orchestrator SFT | Kimi-K2-style pipeline over M63 tools + variant tools + MCP subset; persona user simulator; control plane as exact simulator; rubric + verifier filter; includes no-call, ask, escalate, recovery, compaction, undo/branch turns; interleaved short reasoning | 0.3–1B positions (tracked slice) | blueprint §9 Orchestrator/Long-session SFT | ADOPT |
| RL | Editing environment factory (≥1–2K configs, ≥5K tasks, pass@k-filtered); reward = format gate (0 on malformed) + terminal timeline verifier + render probe + calibrated quality judge + small cost/latency term (MiniMax completion-time reward rewards **parallel** calls) + escalation economics | 100K–1M trajectories | verl/slime async; GSPO; Fission-style recovery; noise curriculum | ADOPT |
| RL | Compaction in the loop (RECAP self-distillation + task reward) at a 32K–64K working window to force compaction during training | part of the above | `runtime/session.py` + new event kind | ADOPT, ABLATE algorithm |

Rough cost [D]: mid-training GPU time is in the tens of thousands of dollars. Teacher generation of ~1–2M multi-turn trajectories on self-hosted open MIT teachers, mostly cached-prefix input tokens, is plausibly $50–300K. The real cost is engineering the environment factory and verifiers.

### 3b. Additions to `m63_omni/eval`

| Add | What | Licence | Priority |
|---|---|---|---|
| `bfcl.py` multi-turn | `multi_turn_base/miss_func/miss_param/long_context` (executable, state-checked); report v4-weighted overall; `format_sensitivity` (prompt-mode only [P]; ~26 system-prompt formats [S]) as a robustness metric; memory_*/web_search optional | Apache-2.0 [P] | P0 |
| τ²-bench (τ-bench 2.0) | `text-v1` (airline/retail/telecom, 50 frozen tasks per domain, 6 languages) + `banking_knowledge`; report pass^k; telecom dual-control mimics a user editing the timeline concurrently | MIT [P] | P0 |
| Recovery / robustness | Injected control-plane faults (adopt the RobustBench-TC 4-way POMDP taxonomy); recovery rate conditioned on ≥1 error | in-house; RobustBench-TC repo licence [U] | P0 |
| Compaction suite | CompAct-Bench protocol on in-house successful trajectories (boundaries at 25/50/75%, matched continuation budget); **pinned-constraint retention** ("rules dropped per compaction") | in-house | P0 |
| MCP generalization | MCP-Universe, MCPMark, Toolathlon (unseen tools; DeepSeek, Kimi and MiniMax all report them) | Apache-2.0 / Apache-2.0 / MIT [P] | P1 |
| Stateful user-sim | ToolSandbox; ACEBench | Apple permissive (no patent grant) / MIT [P] | P2 |
| Structured output | JSONSchemaBench compliance + quality; joint "tool-call + schema" suppression test; abstention with vs without grammar | JSONSchemaBench licence [U] | P1 |
| Video-editing agents | **Timeline-Bench** (56 tasks; delivery/content/brief/calibrated-quality tests) as a north-star external eval; **FrontierCutBench** (225 tasks, L1 deterministic tier is the most adaptable); VEDIT-Bench (programmatic). Copy Timeline-Bench's test taxonomy and judge calibration (z-scored multimodal judge panel, tie margin fitted to human win-or-tie) for the in-house editing-workflow suite | Timeline-Bench uses purchased EditStock packages: redistribution [U]; FrontierCutBench / VEDIT [U] | P1 |
| Multimodal tool use | M3-Bench (MCP, multimodal); Agentic-MME (CC BY-NC-SA → eval only [S]); VTC-Bench | [U]/[S] | P2 |
| Long-horizon terminal-style | Terminal-Bench 2 only as a harness sanity check (not the product domain) | Apache-2.0 [P] | P3 |

Every agent eval must log harness, scaffold, context-management policy and judge model. Scores move a lot with these: DeepSeek's BrowseComp ranges from 51.4 to 67.6 depending only on context management, and GLM-5 found BrowseComp judge choice biases results [P].

### 3c. Compaction vs memory: decision

- **Replace** neural memory with tiered, event-log-anchored compaction as the v1 long-session mechanism (F3 design).
- Long-session SFT data must include compaction turns, with summaries that cite event IDs.
- Gate it with the compaction suite, plus the existing 128K/256K session suite run with compaction on and off.
- **Keep** Titans memory as research. The blueprint's promotion rule (+3 points, ≤10% latency) should be measured **against compaction**, not against "memory off, no compaction".

---

## 4. Open questions and what could not be verified

1. **Kimi K3 internals** (how compaction is trained, agentic data scale): the arXiv PDF was unreachable and the HF fallback has only the abstract. Only README numbers are [P]. The "K3 compacts too early" claim is [S].
2. **NVIDIA model-driven context management, ReSum, AgentFold, MEM1, "Benchmarks are compaction-friendly":** abstract or snippet only.
3. **Transfer to M63's regime** (5B active, hybrid KDA, multimodal context, JSON envelope): the closest evidence is RECAP at a 4B dense model, CompactionRL at 30B-A3B, Fission-GRPO at 8B and Toucan at 7B. None is a hybrid-recurrent omni model. The recurrent-state re-prefill cost after compaction is unmeasured.
4. **BFCL v4 weights** are hard-coded with a TODO; they may change.
5. **Licences unknown:** Timeline-Bench task redistribution, FrontierCutBench, VEDIT-Bench, MCP-Bench, MCP-Atlas, RobustBench-TC, JSONSchemaBench. The Kimi K3 licence was not read.
6. **Abstract or snippet only:** "Repair, Not Improvement" (abstention) and "Inference for Reasoning Models" (0.0-pt AST change), [S]. Nemotron 3 Super's RL environment count (21) is [S].
7. **τ³/τ-banking leaderboard numbers** come from aggregator sites [U]. Use the official repo's frozen `text-v1`.
8. **No reported ablation** of whether a world-model objective on *timeline* transitions helps editing agents; Qwen-AgentWorld covers other domains.

---

## 5. Sources (date; primary unless noted)

- Kimi K2: Open Agentic Intelligence, arXiv 2507.20534 (Jul 2025), hf://papers/2507.20534 [P]
- Kimi K3 technical report, arXiv 2607.24653 (27 Jul 2026), abstract [P]; README https://raw.githubusercontent.com/MoonshotAI/Kimi-K3/main/README.md (accessed 2026-12-25) [P]
- DeepSeek-V3.2, arXiv 2512.02556 (Dec 2025) [P]
- GLM-4.5, arXiv 2508.06471 (Aug 2025) [P]
- GLM-5: from Vibe Coding to Agentic Engineering, arXiv 2602.15763 (Feb 2026) [P]
- The MiniMax-M2 Series, arXiv 2605.26494 (26 May 2026) [P]
- LongCat-Flash-Thinking-2601, arXiv 2601.16725 (Jan 2026) [P]
- Nemotron 3 Super, arXiv 2604.12374 (Apr 2026) [P, intro only]
- TrajLong, arXiv 2610.04973 (6 Oct 2026) [P]
- Qwen-AgentWorld: Language World Models for General Agents, arXiv 2606.24597 (23 Jun 2026) [P, abstract]
- GEM: Synthesizing Tool-Use Trajectories from Text, arXiv 2601.10355 (Jan 2026) [P, abstract]
- ToolVerse, arXiv 2607.15660 (Jul 2026); EnvScaler, arXiv 2601.05808 (Jan 2026) [P, abstracts]
- APIGen-MT, arXiv 2504.03601 (Apr 2025) [P]; APIGen-MT-5k card (CC-BY-NC-4.0) [P]
- TOUCAN, arXiv 2510.01179 (Oct 2025; EMNLP 2026) [P]; Toucan-1.5M card (Apache-2.0) [P]
- Nemotron-SFT-Agentic-v2 dataset card (created 2025-12-01; CC-BY-4.0) [P]
- ToolRL, arXiv 2504.13958 (Apr 2025) [P, abstract]; Nemotron-Research-Tool-N1, arXiv 2505.00024 [P, abstract]
- RECAP, arXiv 2611.31258 (25 Nov 2026) [P]
- CompactionRL, arXiv 2607.05378 (7 Jul 2026) [P]
- AutoCompact, arXiv 2610.02163 (2 Oct 2026) [P, abstract + intro]
- CompAct-Bench, arXiv 2611.25673 (19 Nov 2026) [P]
- Letting Models Manage Their Own Context: Where We Stand (NVIDIA), arXiv 2611.34147 (25 Nov 2026) [P, abstract]
- Benchmarks Are Surprisingly Compaction-Friendly, arXiv 2610.31778 (Oct 2026; EMNLP 2026) [S]
- Scaling Long-Horizon LLM Agent via Context-Folding, arXiv 2510.11967 (Oct 2025) [P, abstract]
- ReSum, arXiv 2509.13313 (Sep 2025) [S]; AgentFold, arXiv 2510.24699 [S]; MEM1 (ICLR 2026) [S]; Memory-R1, arXiv 2508.19828 [S]; MemAgent, arXiv 2507.02259 [S]
- The Complexity Trap (JetBrains), arXiv 2508.21433 (Aug 2025) [P, abstract]
- Anthropic context management / compaction docs (platform.claude.com, 2026) [S]
- The Format Tax, arXiv 2604.03616 (Apr 2026) [P, abstract + intro]
- Constraint Tax in Open-Weight LLMs (Tool Suppression), arXiv 2606.25605 (24 Jun 2026) [P, abstract + intro]
- Repair, Not Improvement, arXiv 2608.13959 (Aug 2026) [S]; Inference for Reasoning Models, arXiv 2611.10845 (Nov 2026) [S]; JSONSchemaBench, arXiv 2501.10868 [S]
- Fission-GRPO, arXiv 2601.15625 (Jan 2026) [P]
- When Simulation Lies / RobustBench-TC, arXiv 2605.11928 (May 2026, rev. Aug 2026) [P, abstract]
- Bench2Robust, arXiv 2608.11977 [S]; PALADIN, arXiv 2509.25238 [S]
- Timeline-Bench, arXiv 2609.35143 (29 Sep 2026) [P]
- FrontierCutBench, arXiv 2612.29424 (18 Dec 2026) [P, abstract + intro]
- VEDIT-Bench, arXiv 2611.38660 (1 Dec 2026) [P, abstract]; VIVID, arXiv 2611.20688 (16 Nov 2026) [P, abstract]; Cassette-Editor, arXiv 2610.37690 [S]
- M3-Bench, arXiv 2511.17729 [S]; Agentic-MME, arXiv 2604.03016 [S]; VTC-Bench, arXiv 2603.15030 [S]
- BFCL repo: TEST_CATEGORIES.md and `bfcl_eval/eval_checker/eval_runner_helper.py` (weights 10/10/10/30/40), github.com/ShishirPatil/gorilla (accessed 2026-12-25) [P]
- τ-bench 2.0 README + MIT LICENSE, github.com/sierra-research/tau2-bench (accessed 2026-12-25) [P]
- LICENSE files (accessed 2026-12-25): MCP-Universe (Apache-2.0), eval-sys/mcpmark (Apache-2.0), hkust-nlp/Toolathlon (MIT), laude-institute/terminal-bench (Apache-2.0), ACEBench (MIT), apple/ToolSandbox (Apple permissive) [P]
