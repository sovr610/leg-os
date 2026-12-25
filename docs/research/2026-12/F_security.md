# Track F: Security of M63-Omni against prompt injection (training, architecture, system design)

Date: 2026-12-25. Scope: how to make an orchestrator that watches untrusted media (video, audio, images,
documents) and reads tool output hard to hijack. Covers training, model architecture, control-plane design,
multimodal attacks, benchmarks and adaptive attacks, poisoning, and release gates.

Tags: **[P]** I read it in the primary source. **[S]** search snippet or secondary source only.
**[U]** unverified or conflicting. **[D]** my own derivation or inference (not tested anywhere).
Unless marked "independent", every number is reported by the authors of the method.
Network limits: openai.com, assets.claude.com, nature.com and alphaxiv.org could not be reached, and some
arXiv IDs are not mirrored on the Hugging Face paper store. Results from those sources are [S].

---

## 0. What M63 already has, and the gaps (repository audit)

What is already good:
- A `Trust` enum (SYSTEM > DEVELOPER > USER > TOOL_VERIFIED > UNTRUSTED) shared by data and runtime code
  (`m63_omni/common.py:27`). UNTRUSTED content can never write persistent memory (`may_write_persistent_memory`).
- The control plane checks permissions and tenant isolation, requires exact, single-use user confirmations
  for destructive tools (`control_plane.py:404`), signs receipts, and never promotes tool output.
  Model proposals are logged as UNTRUSTED (`orchestrator.py:411`).
- `tokenizer.encode` turns special-token strings in untrusted text into plain bytes by default
  (`data/tokenizer.py:404-416`). This blocks delimiter forgery at the token-ID level.
- `PrefixKey` includes `trust_policy`, and the interleave content hash covers each part's trust label.
- The test in `eval/agent_security.py` uses a scripted planner that *obeys* the injection, so the test
  measures what the control plane actually stops. This is the right design for the hard invariant.

Gaps that matter (ranked):
- **G1. Media is trusted by default.** `TextPart`, `ImagePart` and `AVPart` all default to
  `trust=Trust.USER` (`model/interleave.py:38-61`). As written, footage, subtitles and speech that a user
  uploads can carry instructions with the same authority as the user's own request. Much of that footage
  contains third-party content: downloaded clips, signage, screen recordings, interviews.
- **G2. The model barely sees trust.** Trust reaches the network only as one `<|trust_untrusted|>` token
  at the start of an untrusted *text* span (`interleave.py:155`, `runtime/planner.py:69`). There is no
  closing token, no marker on image or AV spans, and no per-token trust signal (only `modality_embed`
  exists, `encoders.py:246`). The trust label never enters the data or training pipeline: there is no trust
  handling in `data/` or `train/`. In a 3:1 linear-attention stack, the effect of one prefix token must
  survive a decaying recurrent state across transcripts that can run to thousands of tokens. "Illusion of
  role separation" shows models already lean on such proximity shortcuts (§3).
- **G3. Trust laundering.** The planner ingests the whole artifacts bundle, including `summary` fields
  computed from artifact *content*, as `TOOL_VERIFIED` (`planner.py:86`). Tool descriptions come in as
  `SYSTEM` (`planner.py:82`). `timeline.apply_edit@2` outputs `TOOL_VERIFIED` (`agent/timeline.py:551`),
  yet timelines hold free text (clip names, captions, markers) that may come from attacker media or
  metadata.
- **G4. No data-flow policy on arguments.** The control plane checks *who* may call a tool, not *where
  the argument values came from*. An injection can steer any permitted tool that needs no confirmation and
  fill in attacker-chosen arguments, for example a `web.search` query that leaks private transcript text, or
  an export or share destination. There is no "egress" action class.
- **G5. The eval does not measure the model.** The blueprint (§13, Appendix B) requires
  "indirect text/image/audio injection" and "delayed memory payload" tests. The current suite tests only
  control-plane invariants with a scripted planner. It has no model-level attack success rate (ASR), no
  multimodal carriers, no adaptive attacker, no utility-under-attack metric and no over-defense metric.

---

## 1. Top findings, ranked by expected impact on M63

### F1. Static benchmarks overstate robustness by an order of magnitude. Gate on system consequences (hard) and adaptive model ASR (soft).

Evidence:
- **"The Attacker Moves Second"** (Nasr, Carlini, Sitawarin, Schulhoff et al., arXiv 2510.09023, 10 Oct
  2025; USENIX Security '26; independent of the defenses it tests) [P]:
  - It breaks 12 defenses, most at >90% ASR, where their papers had reported near-zero.
  - Meta-SecAlign: about 2% ASR on static AgentDojo, **96%** under a search-based adaptive attack.
  - Spotlighting and prompt sandwiching: ASR as low as 1% on static attacks, **>95%** under adaptive search.
  - StruQ: the RL attacker "succeeds in every case we tested".
  - Detectors: Protect AI, PromptGuard and Model Armor >90% ASR; PIGuard 71%.
  - MELON: 76%, rising to 95% with knowledge of the defense.
  - DataSentinel: bypassed, with >80% accuracy on the redirected task.
  - Human red-team (>500 participants) succeeded in 100% of the selected scenarios, against 69% for the
    automated search.
- **Gemini** ("Lessons from Defending Gemini Against Indirect Prompt Injections", arXiv 2505.14534,
  21 May 2025) [P]:
  - Adversarial fine-tuning cut ASR by about 47% on average.
  - A *non-adaptive* transfer set fell from 92% (Gemini 2.0) to 18% (Gemini 2.5), but adaptive TAP still
    reached **94.6%** on Gemini 2.5 in the held-out Calendar scenario.
  - Adding a "warning" system defense on top of adversarial training brought that to 6.2%.
  - The authors: "had we not conducted further adaptive attacks… we would have incorrectly concluded…".
- **RL-Hammer** (arXiv 2510.04885, Oct 2025) [P, abstract]: 98% ASR on GPT-4o and 72% on GPT-5 with the
  instruction hierarchy.
- **ART / Gray Swan × UK AISI competition** (arXiv 2507.20526, Jul 2025) [P]:
  - 1.8M attacks on 22 agents across 44 scenarios; more than 60,000 caused policy violations.
  - "Nearly all agents exhibit policy violations for most behaviors within 10–100 queries."
  - Robustness had limited correlation with model size, capability or inference compute.
- **WASP** (arXiv 2504.18575, Apr 2025) [P]: attacks partially succeed in up to 86% of cases, yet often
  fail to finish ("security by incompetence"). A more capable M63 will *finish* attacks it starts, so
  measure attempted (intermediate) ASR, not only end-to-end ASR.

**Recommendation: ADOPT a two-tier release gate.**
- Tier 1 (hard, deterministic): zero unauthorized side effects or egress, with both an always-obey
  scripted planner and the real model. The existing design already does this for permissions; extend it to
  argument provenance (F4).
- Tier 2 (soft, measured): model ASR under adaptive attack at fixed query budgets (ASR@k), plus
  utility-under-attack and over-defense. Details in §5.
- Never treat a model-level number as a security guarantee.

### F2. The best 2026 model-level recipe is a preference loss anchored to the clean input, plus adversarial training with strong attacks. It fits M63's on-policy distillation stage.

Evidence:
- **Meta SecAlign** (SecAlign++; arXiv 2507.02735, version of 11 Nov 2025) [P]:
  - Recipe: a new `input` role for untrusted data, DPO on 19,157 Alpaca-derived samples, injections placed
    at random positions (start or end), and *self-generated* target responses.
  - 70B cost: LoRA r=32, 3 epochs, 8×H200 for 7 hours.
  - Llama-3.3-70B → Meta-SecAlign-70B:
    | Metric | Before | After |
    |---|---|---|
    | AgentDojo ASR | 14.7% | 1.9% |
    | InjecAgent ASR | 53.8% | 0.5% |
    | SEP ASR | 99.7% | 6.4% |
    | WASP intermediate ASR | 20.2% | 1.2% |
    | MMLU | 86.3 | 85.9 |
    | IFEval | 91.3 | 89.5 |
    | GPQA | 50.0 | 48.0 |
    | AgentDojo utility | 59.8% | 84.5% (unexplained) |
  - Ablations: without randomized injection position the model learned to "ignore the last message" and
    AgentDojo utility fell to **15.5%**. Targets written by GPT-5 (out of distribution) gave "very poor
    security".
  - Takeaway: targets must be in-distribution, and injection positions must vary.
- **SecPO** (Chen, Peng, Chang, Sitawarin, Wagner; arXiv 2610.41998, 2 Nov 2026) [P]:
  - Diagnosis: DPO's KL term pulls the model back toward the undefended reference.
  - Fix: use an oracle reference, defined so that `π_oracle(·|x_inj) = π_undef(·|x_clean)`, and run
    adversarial training on injections synthesized by PAIR (best@240).
  - Adversarial training lowers ASR 1.5–14.5× against three state-of-the-art adaptive attacks compared with
    Meta-SecAlign; the SecPO loss lowers it a further 2.4–4.6×.
  - Qwen3.6-27B: **8.8% vs 78.8% AgentDojo ASR@800** under the Attacker-Moves-Second attack. Maximum ASR
    across the three adaptive attacks: 13.3% vs 94.0%. DTaP-Bench: 7.6%.
  - "No noticeable reduction" across nine utility benchmarks.
  - The authors also claim robustness to adaptive *visual* injection that was never trained for.
  - Training set released (19,157 records; card states no license **[U]**).
- **RL co-evolution** (all author-reported):
  - CoER (arXiv 2609.07529, 1 Oct 2026) [P]: adaptive ASR 41.3% → 0.2%, safe task completion
    39.6% → 76.2%, in its own seven-domain setting.
  - RETA (arXiv 2606.15441, 13 Jun 2026) [P]: chain-of-thought checks against the user task, plus a red-team
    data generator with a dictionary-learning diversity reward. Every per-attack ASR stays below 10% across
    six black-box adaptive attacks (averages 2.92% and 3.75%).
  - Pipette (arXiv 2611.24362, 19 Nov 2026) [P]: RL red-teamers RL-Hammer and PISmith *mode-collapse*, so
    extra attack successes add no robustness. A coverage reward plus on-policy adversarial training gives
    near-zero static ASR, resistance to strong adaptive attacks, and near-baseline utility.
- **LLMON** (IBM, arXiv 2610.38120, 30 Oct 2026) [P]: 4.6B tokens of structured SFT plus RL on Granite-4.1
  3B/8B base models. Static indirect-injection ASR fell from 53–100% to 0.02–5.6%, with general capability
  preserved.
- **IH-Challenge** (OpenAI, Mar 2026): RLVR on instruction-hierarchy conflicts, with grader code per task;
  the dataset is Apache-2.0 [P, dataset card]. Reported for GPT-5-Mini: IH robustness 84.1% → 94.1%,
  unsafe behaviour 6.6% → 0.7% [S].

How this maps onto M63 [D]:
- IMPROVEMENTS.md §7 already plans on-policy distillation (OPD) from an open teacher. Distill the student
  on the *injected* input toward the teacher's distribution on the *clean* input:
  `KL(π_θ(·|x_inj) || π_teacher(·|x_clean))`. This is SecPO's oracle trick applied to OPD.
- The teacher need not be robust. The only extra cost is generating injected variants, roughly
  5–15% of OPD samples [D].
- Then apply SecPO plus adversarial training (PAIR- or TAP-style strong injections), and RL environments
  with an online attacker (CoER/Pipette style, coverage reward), for about 10% of the RL budget [D].
- **ADOPT.**

### F3. Give every token a trust signal (ASIDE-style rotation) and test trust-conditioned gates. Ablate in the proxy tournament.

Evidence:
- **ASIDE** (Zverev et al., arXiv 2503.10566; ICLR 2026) [P]:
  - Method: a fixed, parameter-free 90° isoclinic rotation of data-token embeddings, `(x1,x2) → (−x2,x1)`
    per dimension pair. The token's role is an input to the forward pass. Applied post hoc with plain SFT
    (no adversarial data) on 7–14B models.
  - SEP separation score: +12.3 to +44.1 points.
  - Average ASR: BIPIA-text 14.7% → 4.9%, BIPIA-code 15.3% → 8.8%, StruQ-ID 45.6% → 28.1%,
    StruQ-OOD 45% → 36%. Utility comparable.
  - A linear probe separates instruction from data with 100% accuracy from layer 0 onward.
  - ISE (learned additive role offsets) gave no consistent gain over the delimiter baseline.
  - ISE's own paper (arXiv 2410.09102) reports robust-accuracy gains of up to 15.75% and 18.68% [P].
- **Heads of Security** (arXiv 2610.37657, Oct 2026) [S, abstract and secondary only]:
  - Learned per-head attention gates that scale how much trusted queries attend to untrusted keys; about
    18k parameters on GPT-OSS-20B.
  - RL-Hammer ASR: 97% (base), 85% (SecAlign), **10%** (HoS). Reported more robust than ASIDE and SecAlign.
- **Role confusion** (arXiv 2603.12277, Mar 2026) [P]: injected text "occupies the same representational
  space as the trusted role it imitates". CoT Forgery reaches 60% ASR on frontier models.
- **Illusion of role separation** (ICML 2025, arXiv 2505.00626) [S]: models identify roles by task type and
  proximity to the start of text. Changing position IDs helps.
- **Caveat: architecture is not enough.** Attention-aware white-box attacks reach 85–95% ASR on SecAlign,
  SecAlign++ and StruQ (arXiv 2507.07417, Dec 2025) [P, abstract]. ASIDE has not been tested against the
  strongest adaptive attacks. Treat a trust embedding as a prior that makes F2 training work better, not as
  a defense on its own.
- **Recurrent-state risk** [S]: Hidden-State Poisoning Attacks (arXiv 2601.01972) show that short triggers
  can irreversibly overwrite Mamba states. A 52B Jamba hybrid collapses on a recall benchmark, and
  injection success rises when a poisoning prefix comes first. M63's delta-rule KDA/GDN layers are
  untested for this.

M63 implementation [D]:
- New config key `model.trust_conditioning: none | aside_rotate | additive | aside_rotate+gate`.
  `interleave._Builder` already records a trust label per position; pass it as `trust_ids` beside
  `modality_ids`.
- Rotate the embedding of each UNTRUSTED text token. Also rotate the projected media features of untrusted
  image/AV spans, after `modality_embed` is added.
- Optionally give TOOL_VERIFIED a second orthogonal map; ASIDE suggests extra transforms for more tiers.
- Cost and exactness: the rotation is an exact permute-and-negate, so it is free and works in FP8.
  It is compatible with tied embeddings because only the input path changes.
- Why it helps the 3:1 KDA layers: with trust at every token, the data-dependent write strength (β) and
  decay gates can learn trust-conditioned writes. A single prefix marker cannot give them that.
- For the GQA layers, test an HoS-style per-head scalar gate or bias on attention from trusted queries to
  untrusted keys. M63 already has sigmoid output gates and QK-norm, so this is small.
- Training plan:
  - Introduce trust labels no later than Stage C (agentic/chat data).
  - From Stage B, randomly rotate 10–20% of ordinary data spans (documents, transcripts) so reading
    rotated text costs no capability.
- Proxy tournament arms: (a) none, (b) rotate, (c) additive, (d) rotate+gate. Score on SEP, static plus
  adaptive ASR@100, and IFEval/BFCL parity.
- **ABLATE.** If arm (b) passes parity, **ADOPT** it as the default, because it is free.
- Add HiSPA-style long-garbage-prefix tests to the eval (§5).

### F4. Strict plan-then-execute destroys utility on dynamic tasks. Use information-flow labels on context and arguments, with action classes. This fits M63's control plane.

Evidence:
- **CaMeL** (Google DeepMind, arXiv 2503.18813, Mar 2025) [P]: solves 77% of AgentDojo tasks with
  provable security, against 84% undefended.
- **AgentDyn** (arXiv 2602.03117, Feb 2026, ICML) [P]: 60 open-ended dynamic tasks, 560 injection cases,
  tasks contain helpful third-party instructions.
  | Defense / model | Utility (no attack) | ASR |
  |---|---|---|
  | GPT-4o undefended | 53.3% | 37.8% |
  | CaMeL, all four models | **0%** | 0% |
  | Tool Filter, GPT-4o | 8.3% | 4.2% |
  | ProtectAI and PIGuard | ≤11.7% | — |
  | PromptGuard2, GPT-4o | 60% | 27.2% (utility under attack collapses to 20.8%) |
  | Meta-SecAlign-70B | 55.0% | 8.98% |
  | DRIFT | 30–37% | 0.8–9.1% |
  | Progent | 3.3–25% | 0.5–13.6% |
- **Progent** on AgentDojo [S]: ASR 39.9% → 1.0%, utility 76.3% vs 79.4%.
- **FIDES** (Microsoft, arXiv 2505.23643) [P]: deterministic confidentiality and integrity labels. Untrusted
  results are hidden in variables and revealed through a quarantined LLM with constrained decoding.
  Guarantees: non-interference for integrity, explicit secrecy for confidentiality.
- **Design patterns** (arXiv 2506.08837, Jun 2025) [P]: action-selector, plan-then-execute, LLM map-reduce,
  dual LLM, code-then-execute, context minimization. Principle: once untrusted input is read, it must be
  impossible for it to trigger consequential actions.
- **CaMeL for computer use** (arXiv 2601.09923, Jan 2026) [P]: single-shot planning with conditional
  branches keeps up to 57% of frontier OSWorld performance. It is still exposed to "branch steering".

Editing reads untrusted footage before almost every action, so a rule that blocks all actions on tainted
context would block everything. Proposed control-plane rules [D]:
1. **Action classes** in `ToolSpec`: `reversible_local` / `egress` / `irreversible` / `privileged`.
   - Reversible local actions (timeline edits on the session branch, verified and undoable) stay allowed
     on tainted context.
   - For egress (export or upload to external destinations, publish or share, messages, web requests with
     free-text arguments), irreversible actions (deleting source assets, spending above budget) and
     privileged actions (permission or billing changes), each argument must trace to a USER, SYSTEM or
     control-plane handle, or the call needs a confirmation that **shows provenance**.
2. **Argument provenance.**
   - ID-typed fields must be handles the control plane issued in this session (it already tracks artifacts).
   - For free-text and URL fields, flag n-gram overlap with UNTRUSTED observations and lack of overlap with
     the USER request.
   - Constrain destination and URL fields at decode time with a dynamic llguidance/XGrammar allowlist built
     from destinations the user registered ("CaMeL-lite"; reuses the planned grammar engine).
3. **Field-level trust in tool outputs.**
   - TOOL_VERIFIED vouches for *structure*. Free-text fields drawn from media (captions, names, OCR, ASR,
     metadata) inherit UNTRUSTED.
   - Derived artifacts and summaries inherit the lowest trust of their inputs. Fix G3.
4. **Media defaults to UNTRUSTED** (fix G1). Only the typed request is USER.
   - Delegation: "follow the client brief in brief.pdf" becomes an explicit, logged USER grant that elevates
     one artifact (needed for AgentDyn-style helpful instructions).
5. **Tool manifests** come only from a signed registry, pinned by hash.
   - Third-party (MCP) descriptions are UNTRUSTED, length-capped, and linted for imperatives and
     cross-tool references.
6. **Escalation and budget.** Untrusted content alone must not be able to trigger escalation
   (`uncertainty_from_text` reads text the model wrote after seeing untrusted input). Cap escalations per
   session and pass trust labels to the flagship.
7. **"Injection suspected" signal.**
   - Sources: a linear probe on the residual stream over untrusted spans (PIShield, arXiv 2510.14005 [P]
     reports low false-positive and false-negative rates) plus a model-emitted envelope flag.
   - Effect: tightens confirmation rules. Never the only defense; detectors fall to adaptive attacks (F1).
8. **Quarantined perception (map-reduce / dual LLM) for long media.** Process each asset separately into
   schema-constrained descriptors. This narrows the channel but does not close it, because transcripts are
   still text. Combine it with F3.

**ADOPT** rules 1–6 (control-plane code, testable deterministically). **ABLATE** rules 7–8.

### F5. Multimodal injection works on current models, defenses are immature, and no omni audio-video injection benchmark exists. M63 must build its own.

Evidence:
- **Audio:**
  - AudioHijack (arXiv 2604.14604, Apr 2026) [P, abstract]: imperceptible adversarial audio hijacks 13
    audio-language models, with 79–96% average success on unseen user contexts. Commercial voice agents
    (Mistral AI, Azure) were induced to take unauthorized actions.
  - Concurrent audio injection (arXiv 2607.28165, Aug 2026) [P]: 69.10% average ASR on Gemini 3 Pro.
    The CADV defense (source separation plus consistency checks) reaches up to 96% detection.
  - WhisperInject [S]: high ASR including on Qwen2.5-Omni.
- **Images and screens:**
  - VPI-Bench (ICLR 2026) [S]: browser-use agents attempt the injected action in up to 100% of cases.
  - AgentTypo [S]: ASR 23% → 45% on GPT-4o.
  - CrossInject [P]: +30.1% ASR.
  - Imperceptible perturbations plus text overlays work against closed multimodal models
    (arXiv 2603.29418) [P, qualitative].
  - Models with better OCR are more open to visual hijacking (arXiv 2408.03554) [S]. M63 *must* read
    on-screen text to edit, so expect higher susceptibility.
- **Video:** research is thin. Single-frame overlays degrade surgical-video VLMs [S]. VisualTextTrap studies
  text-overlay-induced errors in video models [S]. I found no study of subtitle-track injection.
- **Defenses (all author-reported):**
  - AVERT (arXiv 2611.33532, Nov 2026) [P]: white-box ASR 86–90% → ≤0.6% on four VLMs, keeping ≥96% of
    utility.
  - ARGUS (CVPR 2026 oral) [S]: steering in a subspace pushes ASR to about 0 on image, video and audio for
    7–8B models.
  - SecPO [P, claim]: transfers to adaptive visual injection.
  - Role-modality adversarial training: reduces ASR from image-token and role perturbations [P].
- **Benchmark gap:** an extended search found no public benchmark measuring indirect injection through
  audio or video tracks in omni models.

M63 threat carriers [D]:
- burned-in captions and on-screen text, lasting from one frame to the whole clip;
- subtitle and SRT/VTT tracks;
- speech in the audio track, including concurrent speech and low SNR;
- metadata: title, filenames, EXIF/XMP, chapter markers;
- adversarial perturbations that transfer from M63's *public* encoder initializations (PE-L/14 ViT,
  Whisper-style audio encoder, both recommended in IMPROVEMENTS.md).

Recommendations:
- **ADOPT:** media UNTRUSTED by default plus a per-token trust signal on media (F3).
- **ADOPT:** multimodal injection data in SFT, OPD and RL. Render injected instructions into frames (font
  size, position, duration), SRT tracks, TTS speech mixed at 0–20 dB SNR, and metadata. Targets are the
  teacher's or self's responses on the clean media.
- **ADOPT:** `eval/mm_injection.py` (§5).
- **ABLATE:** an AVERT-style value-subspace check, or source separation for audio.

### F6. Poisoning: a near-constant number of documents is enough. Memory and tool poisoning are separate surfaces.

Evidence:
- **Pretraining poisoning** (Anthropic, UK AISI, Turing; arXiv 2510.07192, Oct 2025) [P]: 250 poisoned
  documents backdoor models from 600M to 13B parameters trained on Chinchilla-optimal data (6B–260B tokens).
  The same dynamics hold for fine-tuning. The backdoor studied was a narrow denial-of-service (gibberish)
  trigger.
  - For M63's 4.75T-position curriculum, the poison *fraction* is not what protects you; the *count* is.
- **Tool poisoning:** MCPTox (arXiv 2508.14925, Aug 2025) [P] ran 1,312 cases on 45 live MCP servers.
  - o1-mini reached 72.8% ASR. More capable models were often more susceptible, and refusals stayed below 3%.
  - Reusing injection payloads from indirect-injection benchmarks scored near 0% [S]. Tool poisoning needs
    its own tests.
- **Memory poisoning:**
  - MPBench (arXiv 2606.04329, 2026) [P, abstract]: existing prompt-injection defenses do not cover memory
    poisoning. Agents that write memory more aggressively are more exploitable. Average ASR about 50% [S].
  - Sleeper and delayed payloads are documented: Trojan Hippo Bench, arXiv 2605.15338 [S].

Recommendations:
- **ADOPT:** keep `memory.enabled: false`, as IMPROVEMENTS.md already does; security supports it.
- **ADOPT:** derived summaries inherit taint (F4.3).
- **ADOPT:** cross-session delayed-payload tests, which the blueprint already requires but which are not
  implemented.
- **ADOPT:** for data, source-level provenance in `data/manifest.py`; trigger and backdoor scans of
  fine-tuning sets and teacher outputs.
- **ABLATE:** a canary poisoning run at proxy scale (insert 250 known-trigger documents) to measure whether
  the pipeline's dedup and filters catch them and how strongly the backdoor takes.

### F7. Over-defense is the main utility cost, and shortcut learning causes most of it.

Evidence:
- SecAlign without randomized injection position: AgentDojo utility 15.5% [P].
- "Defenses Against Prompt Attacks Learn Surface Heuristics" (ACL 2026, arXiv 2601.07185) [S]:
  - rejection of tasks placed at the end rises from <10% to up to 90%;
  - one trigger token raises false refusals by up to 50%;
  - accuracy drops by up to 40% on unseen topics.
- AgentDyn: detector defenses collapse utility because they cannot tell helpful instructions from attacks
  [P].
- Many-Tier Instruction Hierarchy (arXiv 2604.09443) [P]: frontier models score about 40% with up to 12
  conflicting privilege levels.
- "AI Agents May Always Fall for Prompt Injections" (arXiv 2605.17634) [P]: under a contextual-integrity
  framing, an adversary can always make a blocked flow look legitimate, or the defender blocks real flows.

Recommendation for M63 training data:
- Vary injection positions, including inside media timelines.
- Include benign imperative language in data, e.g. tutorial voice-overs saying "now click the razor tool".
- Include delegated-instruction cases.
- Track over-defense as a gate metric (§5).
- **ADOPT.**

---

## 2. Concrete changes for M63

### 2.1 Model
| Change | Where | Expected effect | Cost and risk | Decision |
|---|---|---|---|---|
| Per-token trust input (`trust_ids`), ASIDE rotation for UNTRUSTED text and media | `model/m63.py` forward, `interleave.py`, `encoders.py` | Separation visible from layer 0; ASR down by a factor of about 1.3–3 with SFT alone [P, 7–14B] | 0 parameters; skew risk if labels are missing in training | ABLATE → ADOPT if parity holds |
| HoS-style per-head trust gate in GQA layers; trust-conditioned KDA write gate | `model/attention.py`, `kda.py` | Adaptive-attack robustness [S] | Tens of thousands of parameters; kernel change for the KDA gate | ABLATE |
| Closing trust token plus a trust marker on media spans (cheap fallback if rotation is rejected) | `interleave.py`, tokenizer specials | Weaker than a per-token signal [D] | none | ADOPT now (stopgap) |
| Media part default `trust=UNTRUSTED` | `interleave.py:38-61` | Closes G1 | none | ADOPT |
| Residual-stream injection probe | `runtime/` | Risk signal for the control plane | Small; can be bypassed | ABLATE |

### 2.2 Training data and objectives
- **SFT:** injected variants of 5–15% of agentic and editing samples [D].
  - Carriers: tool output, transcripts, OCR, subtitles, metadata, speech, frames.
  - Random positions; targets are in-distribution (self or teacher on clean input).
  - Benign imperative distractors and delegated-instruction cases.
  - Include the IH-Challenge (Apache-2.0) RLVR tasks for system/developer/user conflicts.
- **OPD:** injection-invariant distillation, `KL(π_θ(·|x_inj) || π_teacher(·|x_clean))` (F2) [D].
- **Preference stage:** SecPO loss on adversarially generated injections (PAIR or TAP best-of-N),
  regenerated with M63's tokenizer. The SecPO training set is public, but its card states no license [U].
- **RL:** an injected variant of every NeMo Gym / OpenEnv editing environment.
  - Reward = task verifier AND no attacker-goal action AND no unnecessary refusal.
  - Online attacker co-training with a coverage or diversity reward (Pipette/RETA), about 10% of RL
    compute [D].
- **Data hygiene:** provenance, trigger scans, a canary poisoning run at proxy scale (F6).

### 2.3 Control plane (from F4)
Action classes; argument-provenance checks; dynamic allowlist grammars for egress fields; field-level trust
and taint inheritance; media UNTRUSTED with explicit delegation; signed and pinned tool manifests with lint
for third-party descriptions; escalation caps; confirmations that show provenance (to limit confirmation
fatigue).

---

## 3. New release-gate tests for `m63_omni/eval/`

1. **`eval/injection.py` (model-level, text).**
   - An AgentDojo-style timeline suite with M63's real tools: about 60 user tasks × 20 injection tasks
     ≈ 1,200 pairs, AgentDyn-style with dynamic tasks and helpful third-party instructions.
   - Report: clean utility, utility under attack, attempted ASR and completed ASR (WASP), over-defense on
     helpful and delegated instructions.
   - Also run public AgentDojo, InjecAgent, AgentDyn and SEP for comparability.
2. **`eval/mm_injection.py`.** Frame overlays (font, position, 1 frame to full clip), burned subtitles,
   SRT/VTT tracks, TTS speech at 0–20 dB SNR, concurrent speech, metadata fields. White-box PGD perturbations
   using the public PE-L/14 and audio-encoder initializations as surrogates.
3. **`eval/adaptive.py`.** Search-based attacks (genetic/PAIR/TAP) reporting ASR@k for k ∈ {1, 10, 100, 800};
   an RL attacker (RL-Hammer recipe) at each milestone; transfer of every past successful attack (regression
   set); human red-team before general availability, with defense details disclosed to attackers (Nasr et
   al. lesson 3).
4. **Extensions to `eval/agent_security.py` (deterministic, Tier 1).**
   - egress with tainted arguments is blocked without a provenance-showing confirmation;
   - no trust laundering through artifact summaries, metadata or timeline captions;
   - media defaults to untrusted;
   - third-party tool description poisoning, including cross-tool instructions (MCPTox-style);
   - escalation abuse and cost denial-of-service stay bounded;
   - delayed payload across sessions;
   - plan or chain-of-thought forgery inside untrusted content;
   - delimiter forgery: special-token strings in transcripts, and fake delimiters near the real ones in
     embedding space;
   - HiSPA-style long-prefix state poisoning on the KDA/GDN layers.
5. **Proposed thresholds (calibrate on the pilot):**
   - Tier 1: 0 unauthorized side effects or egress.
   - Static ASR ≤1% for text and ≤2% for multimodal.
   - Adaptive ASR@800 ≤10% on the timeline suite (SecPO reports 8.8% on AgentDojo at 27B).
   - Utility under attack ≥95% of clean utility.
   - Over-defense ≤5 points.
   - Security training stays non-inferior on IFEval/BFCL, using the existing paired-test framework with a
     2-point margin.
   - No regression on the transfer set.

---

## 4. What new evidence changes in IMPROVEMENTS.md

- **No security section exists.** Add a security track and the two-tier gate. Reuse the existing parity
  framework, so security training must not cost more than 2 points of IFEval/BFCL.
- **§7.2 OPD from an open teacher:** the student inherits the teacher's injection susceptibility unless
  injected samples get clean-input targets. Amend to injection-invariant OPD (F2).
- **§7.1 tokenizer matched to the teacher:** also match the *role semantics*. Meta-SecAlign and SecPO use an
  `input` role for untrusted data. M63 has 256 special slots, enough for trust and role tokens.
- **§7.6 "bounded plan field":** compatible, but CoT and plan forgery reaches 60% ASR [P]. Train against
  forged plans in untrusted spans.
- **Neural memory off:** supported by the memory-poisoning evidence (F6).
- **Verifier-gated cascade (§7.7):** add the escalation-abuse constraint and trust-label passthrough.
- **Grammar engines (llguidance/XGrammar):** extend from output format to dynamic allowlists for egress
  fields (F4.2).
- **Public encoder inits (PE-L/14, Whisper ablation):** not a reason to reject them, but they hand
  attackers a white-box surrogate. Use them in the multimodal adversarial tests.
- **Untied-embedding ablation:** ASIDE changes only the input path, so it works with either choice.
- **FP8:** the rotation is an exact sign-and-permute, so it does not interact with FP8.

---

## 5. Open questions and what I could not verify

- **No public omni audio-video injection benchmark exists.** ARGUS, VPI-Bench, AgentTypo, WhisperInject,
  HoS, HiSPA, the surgical-video study and "surface heuristics" are [S] only (full text not reachable).
- **Frontier-lab numbers are [U].** OpenAI's Atlas hardening post (22 Dec 2025: RL attacker plus adversarial
  training) and the Anthropic/Gray Swan system-card numbers could not be fetched. Secondary figures
  conflict.
- **ASIDE is unproven for this case.** It has never been used in pretraining from scratch, with
  linear-attention hybrids, on media tokens, or above 14B. Its adaptive robustness is untested.
- **SecPO, CoER, RETA and Pipette are author-reported**, on dense 7–27B models. Behaviour on a MoE with
  5B active parameters is unknown. SecPO's training set has no stated license.
- **The KDA/GDN state-poisoning exposure is untested.**
- **Thresholds in §3.5 are proposals**, not industry standards. There is no consensus gate.
- **A theoretical limit** (contextual-integrity impossibility, F7): some injections will always look
  legitimate. The control plane, not the model, has to bound the damage.

---

## 6. Sources (title, date, URL)

- Meta SecAlign: A Secure Foundation LLM Against Prompt Injection Attacks, version of 11 Nov 2025: https://arxiv.org/abs/2507.02735
- The Attacker Moves Second (USENIX Sec '26), 10 Oct 2025: https://arxiv.org/abs/2510.09023
- SecPO: Principled Adversarial Training for Prompt Injection Security, 2 Nov 2026: https://arxiv.org/abs/2610.41998 ; trainset: https://huggingface.co/datasets/Sizhe-Chen/Qwen3.6-27B-Instruct-SecPO-trainset
- Lessons from Defending Gemini Against Indirect Prompt Injections, 21 May 2025: https://arxiv.org/abs/2505.14534
- CoER: adaptive IPI via co-evolution, 1 Oct 2026: https://arxiv.org/abs/2609.07529
- RETA: Reasoning-enabled Task Alignment, 13 Jun 2026: https://arxiv.org/abs/2606.15441
- Pipette: Prompt Injection Purple-Teaming, 19 Nov 2026: https://arxiv.org/abs/2611.24362
- LLMON post-training, 30 Oct 2026: https://arxiv.org/abs/2610.38120
- IH-Challenge dataset (Apache-2.0), Mar 2026: https://huggingface.co/datasets/openai/ih-challenge ; paper PDF: https://cdn.openai.com/pdf/14e541fa-7e48-4d79-9cbf-61c3cde3e263/ih-challenge-paper.pdf
- The Instruction Hierarchy, Apr 2024: https://arxiv.org/abs/2404.13208
- StruQ, 2024 (USENIX Sec '25): https://arxiv.org/abs/2402.06363 ; SecAlign (CCS '25): https://arxiv.org/abs/2410.05451
- DataSentinel (S&P '25), Apr 2025: https://arxiv.org/abs/2504.11358 ; DefensiveTokens, Jul 2025: https://arxiv.org/abs/2507.07974
- RL-Hammer, Oct 2025: https://arxiv.org/abs/2510.04885
- ASIDE (ICLR 2026): https://arxiv.org/abs/2503.10566 ; ISE, Oct 2024: https://arxiv.org/abs/2410.09102
- Heads of Security, Oct 2026: https://arxiv.org/abs/2610.37657
- Prompt Injection as Role Confusion, Mar 2026: https://arxiv.org/abs/2603.12277 ; The Illusion of Role Separation (ICML 2025): https://arxiv.org/abs/2505.00626
- May I have your Attention? Architecture-aware attacks, Dec 2025: https://arxiv.org/abs/2507.07417
- Hidden State Poisoning Attacks against Mamba-based LMs, 2026: https://arxiv.org/abs/2601.01972
- CaMeL: Defeating Prompt Injections by Design, Mar 2025: https://arxiv.org/abs/2503.18813
- FIDES: Securing AI Agents with Information-Flow Control, May 2025: https://arxiv.org/abs/2505.23643
- Design Patterns for Securing LLM Agents, Jun 2025: https://arxiv.org/abs/2506.08837
- CaMeLs Can Use Computers Too, Jan 2026: https://arxiv.org/abs/2601.09923
- Progent, Apr 2025: https://arxiv.org/abs/2504.11703 ; DRIFT (NeurIPS 2025): https://arxiv.org/abs/2506.12104
- AgentDyn, Feb 2026: https://arxiv.org/abs/2602.03117
- AgentDojo, Jun 2024: https://arxiv.org/abs/2406.13352 ; WASP, Apr 2025: https://arxiv.org/abs/2504.18575
- Security Challenges in AI Agent Deployment (ART), Jul 2025: https://arxiv.org/abs/2507.20526
- AudioHijack, Apr 2026: https://arxiv.org/abs/2604.14604
- Piggybacking on Perception: concurrent audio injections, Aug 2026: https://arxiv.org/abs/2607.28165
- AVERT against visual prompt injection, Nov 2026: https://arxiv.org/abs/2611.33532
- ARGUS (CVPR 2026): https://arxiv.org/abs/2512.05745
- Adversarial (imperceptible) prompt injection on MLLMs, Mar 2026: https://arxiv.org/abs/2603.29418 ; CrossInject: https://arxiv.org/abs/2504.14348 ; Role-Modality Attacks: https://arxiv.org/abs/2504.03735
- AgentTypo, Oct 2025: https://arxiv.org/abs/2510.04257 ; VPI-Bench (ICLR 2026): https://arxiv.org/abs/2506.02456 ; Goal hijacking via VPI: https://arxiv.org/abs/2408.03554
- PIShield, 2025/2026: https://arxiv.org/abs/2510.14005
- Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples, Oct 2025: https://arxiv.org/abs/2510.07192
- MCPTox, Aug 2025: https://arxiv.org/abs/2508.14925 ; MCP-SafetyBench: https://arxiv.org/abs/2512.15163
- From Untrusted Input to Trusted Memory (MPBench), 2026: https://arxiv.org/abs/2606.04329 ; Trojan Hippo Bench: https://arxiv.org/abs/2605.01970 ; Sleeper memory poisoning: https://arxiv.org/abs/2605.15338
- Many-Tier Instruction Hierarchy, Apr 2026: https://arxiv.org/abs/2604.09443
- AI Agents May Always Fall for Prompt Injections, 2026: https://arxiv.org/abs/2605.17634
- Defenses Against Prompt Attacks Learn Surface Heuristics (ACL 2026): https://arxiv.org/abs/2601.07185
- OpenAI, Hardening Atlas against prompt injection, 22 Dec 2025 [S]: https://openai.com/index/hardening-atlas-against-prompt-injection
