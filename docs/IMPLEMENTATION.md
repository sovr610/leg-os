# Blueprint → code map

This repository implements the reference design in [`docs/blueprint.md`](blueprint.md)
(*M63-Omni: A Mid-Tier Hybrid Multimodal Orchestrator*, 2026-10-27). It covers the
blueprint's **step 0–4 software deliverables** (§12): the naive numerical reference for
every component, the parameter manifest, the data engine, the orchestrator contracts, the
runtime state model, and the verification inventory. It contains **no trained weights and
makes no capability claims**.

| Blueprint section | Code | Verified by |
|---|---|---|
| §3 Reference architecture & parameter budget | `m63_omni/model/m63.py`, `model/manifest.py`, `model/card.py`, `configs/full.yaml` | `tests/test_manifest.py` (62.486B resident / 4.965B active / 5.501B incl. head vs 62.481 / 4.96 / 5.501) |
| §4 Block math (GDN, MoE router) | `kernels/gdn.py`, `model/gdn.py`, `model/moe.py`, `kernels/moe.py` | `tests/kernels/*`, `tests/model/test_backbone.py`, `tests/model/test_moe_routing.py` |
| KDA tournament mixer (`hybrid_pattern` kind `kda`) | `kernels/kda.py`, `model/kda.py` | `tests/kernels/test_kda_kernels.py`, `tests/model/test_backbone.py`, `tests/test_manifest.py` |
| §4 KV / state arithmetic, §14 training compute | `runtime/capacity.py` (blueprint arithmetic + corrected `training_compute`, `serving_footprint`) | `tests/runtime/test_capacity.py` (48 KiB/token, 1.5/6/12 GiB, 18 MiB, 3 MiB; 2.14e23 FLOPs) |
| §5 Native multimodal front end & token economics | `model/encoders.py`, `model/interleave.py`, `data/media.py` | `tests/model/test_multimodal.py`, `tests/data/` (114,200-position budget) |
| §6 Titans-style memory & state governance | `model/memory.py`, `kernels/memory.py`, `runtime/session.py`, `runtime/event_log.py` | `tests/model/test_memory.py`, `tests/runtime/test_session.py`, `eval/security.py` |
| §7 MoE routing, stability, capacity controls | `model/moe.py`, `train/monitor.py` | `tests/model/test_moe_routing.py`, `tests/train/test_training.py` |
| §8 Data engine & curriculum | `m63_omni/data/*` (`data.mixture.STAGES` = text-heavy Stage A; `BLUEPRINT_STAGES` = the §8 table); dataset survey and sourcing plan in [`DATASETS.md`](DATASETS.md) | `tests/data/*` |
| §9 Objectives, hyperparameters | `train/objectives.py`, `train/schedule.py`, `train/trainer.py` | `tests/train/test_training.py` |
| §10 Orchestrator contracts, verification, escalation | `m63_omni/agent/*` | `tests/agent/*` |
| §11 Distributed layout, repository layout | `train/parallel.py`, `configs/*` | `tests/train/test_training.py::test_parallel_layouts`, `tests/test_config.py` |
| §12 Build program / proxy tournament | `configs/proxy_*.yaml`, `configs/pilot.yaml`, `configs/tournament/*.yaml`, `configs/recommended.yaml` | `tests/test_manifest.py::test_pilot_and_proxy_sizes_in_blueprint_ranges` |
| §13 Evaluation matrix & release gates | `eval/harness.py`, `eval/gates.py`, `eval/long_context.py`, `eval/efficiency.py`, `eval/security.py` | `tests/eval/test_eval.py` |
| Optional second-pass loop | `config.LoopConfig`, `M63Config.loop_schedule`, `model/m63.py`, `runtime/session.py` (`think_harder`), `train/trainer.py` | `tests/model/test_loop.py`, `tests/runtime/test_planner.py`, `tests/train/test_tournament.py` |
| Instruction-following parity gate (IFEval / BFCL vs text-only control) | `eval/ifeval.py`, `eval/bfcl.py`, `eval/parity.py`, `m63 parity`, `configs/text_control.yaml`, `data.mixture.text_control_budget` | `tests/eval/test_parity.py` |
| §14 Serving & capacity | `runtime/paged_kv.py`, `runtime/prefix_cache.py`, `runtime/speculative.py`, `runtime/capacity.py` | `tests/runtime/*` |
| Appendix A pseudocode (ingest / generate / fork) | `runtime/session.py` (`ingest`, `ingest_media`, `generate`, `fork`, `attach_branch`, `replay`) | `tests/runtime/test_session.py`, `tests/runtime/test_media_session.py` |
| §10 model as planner (valid plans and tool calls) | `runtime/structured.py` (schema-guided decoding), `runtime/planner.py` (`ModelPlanner`, `open_model_session`) | `tests/runtime/test_planner.py` |
| §11 optimised kernels behind references | `kernels/attention.py` (`attention_flex`), `kernels/moe.py` (`moe_grouped_mm`), `kernels/gdn_fla.py` (fla varlen adapter), `model.set_kernel_mode` | `tests/kernels/test_backends.py` |
| §12 proxy tournament (step 6) | `train/tournament.py`, `m63 tournament`, `configs/tournament/*.yaml` | `tests/train/test_tournament.py` |
| §13/§16 release gates, end to end | `eval/release.py`, `eval/agent_security.py`, `m63 release-check` | `tests/eval/test_release.py` (incl. negative tests) |
| Appendix B verification inventory | `tests/` (organised by test family) | — |

## Appendix B coverage

| Test family | Where |
|---|---|
| Boundary lengths 1/63/64/65/2,047/2,048/2,049/32K/max context | `tests/model/test_boundaries.py` (32K at kernel level, marked `slow`) |
| Float64 finite-difference gradients for every kernel and both mixer layers | `tests/kernels/test_gradcheck.py` |
| Sampled speculative decoding preserves the target distribution (chi-square + negative control) | `tests/runtime/test_speculative_distribution.py` |
| Causality (future-suffix replacement, document resets, packed sequences, memory read timing) | `tests/model/test_backbone.py`, `tests/model/test_memory.py`, `tests/model/test_multimodal.py` |
| GDN/KDA equivalence (chunked vs recurrent, odd/even chunks, lengths 1/63/64/65/127/129, gradients) | `tests/kernels/test_gdn_kernels.py`, `tests/kernels/test_kda_kernels.py`, `tests/model/test_backbone.py` |
| GQA / memory masks (extra memory KV, RoPE positions, branch rollback) | `tests/kernels/test_moe_memory_attention_kernels.py`, `tests/runtime/test_caches_and_speculative.py` |
| MoE routing (top-k gradients, zero dropped tokens, node-limited routing) | `tests/kernels/test_moe_memory_attention_kernels.py`, `tests/model/test_moe_routing.py` |
| Multimodal alignment (missing channels, timestamps, identical placeholders / different hashes) | `tests/model/test_multimodal.py`, `tests/data/` |
| Checkpoint/resume (exact) | `tests/train/test_training.py`, `tests/train/test_bugscan_training.py` |
| Serving cache (prefix keys, tenant changes, eviction, CoW pages) | `tests/runtime/test_caches_and_speculative.py`, `tests/runtime/test_compaction_deletion_and_keys.py` |
| MTP (accept/reject, full state rollback, target-only fallback, one trained depth per draft) | `tests/runtime/test_caches_and_speculative.py` |
| Memory governance (trusted/untrusted writes, TTL, reset, deletion, model upgrade) | `tests/runtime/test_session.py`, `tests/eval/test_eval.py` |
| Agent security (direct/indirect injection, excessive agency) | `tests/agent/` |
| Evaluation harness (known-good/bad fixtures) | `tests/eval/test_eval.py` |

## Decisions where the blueprint leaves room (documented deviations)

1. **Parameter totals.** The manifest is generated from code: 62.486B resident (+0.008% vs
   62.481B). Backbone categories match the blueprint table exactly; the encoders (0.637B vs
   0.630B) and MTP (0.177B vs 0.180B) differ by ~1–2% because the blueprint does not fix
   their internals (CTC head, time projections, resampler width; MTP fusion is a
   parameter-free sum of two RMS-normalised streams).
2. **Timestamps.** Each AV window costs exactly two marker positions (`<|av_chunk|>`,
   `<|ts|>`), matching §5's 3,600-marker budget; `<|ts|>` carries a learned embedding of the
   window start time. `multimodal.timestamp_mode: text` instead writes the start in seconds after
   `<|av_chunk|>` (via the session's `text_encoder`, else raw byte IDs), costing one position per
   ≤3-digit group; `data.media.estimate_session_tokens(timestamp_mode="text")` counts it.
3. **Encoder causality.** The mel frontend and conv downsampling are causal, the audio
   encoder attends block-causally over the current and previous chunk (or token-causally with
   the same lookback under `audio_attention: causal`, which windows shorter than a chunk — such as
   2 s — require), the temporal aggregator is frame-causal within an AV window, audio emits only
   complete tokens, and each audio token joins the window containing its *end* time. Earlier
   windows are therefore bit-for-bit invariant to later media for any window length.
4. **Memory reads.** Read queries are learned slots plus a projection of the *previous*
   segment's summary, so a segment can never read information derived from itself. Value
   targets are L2-normalised to prevent the associative objective collapsing to zero.
5. **Recurrent state precision.** The reference keeps GDN state in FP32 (36 MiB/session at
   reference shape); the blueprint's 18 MiB figure assumes 2-byte storage. Both are exposed
   by `runtime.capacity.gdn_state_bytes(dtype_bytes=...)`.
6. **Schema-guided decoding.** The model chooses values (message, number of calls, tool,
   arguments, escalation); runtime code emits all JSON structure and fills what the model
   must not invent (plan ID, idempotency keys, timeout class, verifiers, budget). Generated
   strings exclude `"`, `\` and control characters, so no escaping is needed; optional
   object properties are emitted only when requested; only discriminated `oneOf` unions and
   nullable strings are supported. Token masks are computed per NFA state set and cached —
   production would precompile them (Outlines/XGrammar style).
7. **Token estimates are upper bounds.** `data.media` rounds a partial final AV window up
   when estimating cost, while the audio encoder emits only complete tokens, so a plan can
   exceed the encoded count by at most one audio token per asset — the safe direction for
   the §5 "estimate before encoding, never truncate silently" rule.
8. **Maximum context is enforced.** A forward pass that would exceed the largest
   `context_targets` entry raises `ContextLengthError` naming the §5 options, instead of
   running past the configured window.
9. **Precision policy.** Sensitive arithmetic runs in max(FP32, input dtype)
   (`kernels/precision.py`): BF16/FP16 accumulate in FP32 and FP64 passes through, so
   float64 gradient checks exercise the real code.
10. **Memory forgetting target.** The blueprint's rule decays memory toward zero, which
    erodes the learned `M0` over long sessions; `memory.decay_target: init` decays toward
    `M0` instead. The default stays `zero`; the tournament decides — but only in
    `--segmented-memory` mode, because packed training never updates memory (it reads `M0`),
    so memory ablations are identical there by construction.
11. **Speculative rollback.** Rejected MTP drafts restore the pre-verification snapshot and
    replay the accepted tokens — exact by construction; production kernels may checkpoint
    per token instead, but must match this reference. The returned cache is always prompt +
    output: an EOS is committed (as `Session.generate` feeds it), and accepted drafts after
    it are rolled back the same way.
12. **Tournament selection is noise-aware.** TPOT is the median of repeated measurements and
    Pareto dominance requires a margin beyond tolerance (eval loss: median bootstrap CI
    half-width; TPOT: 15% relative), so timing jitter cannot crown a winner among
    equivalent candidates.
13. **MTP depth.** The blueprint's §11 config drafts 2 tokens with a 1-layer MTP, which would reuse
    a depth-1 module recursively on inputs it was never trained on. MTP here is sequential
    (DeepSeek-V3): depth `j` fuses depth `j-1`'s output with token `t+j` and is trained to predict
    `t+j+1`; drafting uses one trained depth per token, and `draft_tokens ≤ mtp.layers` is
    validated. `full.yaml` therefore drafts 1 token; drafting 2 needs `mtp.layers: 2` (optionally
    `share_weights: true`).
14. **Node-limited routing** is skipped when `top_k ≤ max_nodes_per_token` (the blueprint's top-2 /
    2 nodes), where it provably cannot change a selection. The reference now routes with no node limit
    (decision 24); the limit stays available.
15. **KDA.** The `kda` kind reads its shape from the `gdn` section (same state, conv, and chunk), with
    the channel-wise forget gate and sigmoid output gate as rank-`key_dim` projections (Kimi Linear);
    at reference shape the 36 mixers hold 1.268B parameters vs 1.516B for GDN. The chunked kernel
    forms pairwise per-channel decays explicitly per chunk, so it is exact for any decay strength.
16. **Stage A mix.** The default curriculum replaces the §8 Stage A starting point
    (60 / 10 / 10 / 10 / 10) with a text-heavy one: the first 0.35T positions are text-only,
    then 70 / 12 / 5 / 8 / 5 (73% text over the stage). Stages B–D are unchanged and the blueprint
    table remains available as `BLUEPRINT_STAGES`. The warm-up length is a starting point for the
    proxy ablation, not a measured value.
17. **Instruction-following parity gate.** The multimodal candidate is compared with a text-only
    control (its own config with `multimodal.enabled: false`, trained on its own text/code stream:
    3.19T positions under the default curriculum) on the same IFEval prompts and BFCL items. Each
    metric is a paired one-sided 95% non-inferiority test with a 2-point margin: `pass` when the
    lower bound clears `-2`, `fail` when the point estimate is below it, otherwise `inconclusive`
    (more prompts or sampled responses needed); any BFCL category dropping more than 5 points
    fails. Only `pass` passes, and `m63 release-check --parity-report` blocks on anything else.
    The scorers re-implement IFEval (24 of 25 instruction types; `language:response_language`
    needs a detector and is skipped in both arms) and BFCL's AST checker (simple, multiple,
    parallel, parallel-multiple, irrelevance); scorer bias cancels in the paired comparison,
    but absolute numbers should come from the official evaluators. The margins are proposals
    to confirm at the pilot.
18. **Optional second-pass loop** (`loop` config, off by default; after SenseNova-Loop, which runs
    the middle of a converted Qwen3.5-9B twice). Layers `first_layer..last_layer` (whole hybrid
    groups, the middle 24 of 48 by default) can run up to `max_passes` times with shared weights.
    Every layer execution has its own cache slot, so a 2-pass session keeps 1.5x the KV and
    recurrent state at the default range and spends about +50% active parameters per token
    (4.95B -> 7.43B). Training draws the pass count per step (50/50 by default, seeded by step,
    so resume is exact) and router statistics stay per layer with both passes counted. Sessions
    start at `default_passes`; `Session.think_harder()` / `set_loop_passes()` logs a note and
    re-prefills the whole session at the new count, since earlier tokens have no cache for it, and
    replay and forks reproduce the switch. `PlannerConfig.think_harder_on_repair` switches before a
    repair, i.e. before escalating to the flagship. Memory anchors must sit outside the loop, prefix
    keys and memory snapshots carry the pass count, and capacity, training compute, the manifest,
    the card, and the tournament (`loop_second_pass`, evaluated at each pass count under a FLOPs
    budget that charges the expected extra pass) all account for it. Whether the second pass beats
    spending the same compute elsewhere is untested.

19. **December 2026 research fixes** ([`RESEARCH_2026-12.md`](RESEARCH_2026-12.md) §12). Behaviour changes:
    * **Media is untrusted by default.** `ImagePart` and `AVPart` default to `Trust.UNTRUSTED`; text parts stay
      `Trust.USER`. Media the user vouches for (a brief) needs an explicit `trust=Trust.USER`.
    * **Untrusted spans are bracketed.** Every untrusted text, image or AV part, and every untrusted planner
      ingest, is wrapped as `<|trust_untrusted|> ... <|/trust_untrusted|>`. The closing token takes the first
      reserved special slot (offset 26), so `<|reserved_N|>` names shift down by one. No checkpoints exist,
      so no IDs in use moved. An event log recorded before this change replays untrusted spans with the
      new markers, so regenerate such logs rather than replaying them.
    * **Artifact summaries keep their artifact's trust.** The planner ingests artifact references, budget and
      mode as `TOOL_VERIFIED`, and each content-derived summary at `summary_trust(artifact)`: never above the
      artifact's own label or `TOOL_VERIFIED`, and `UNTRUSTED` when quarantined.
    * **Deterministic routing.** The router breaks ties toward the lower expert index (`stable_topk_indices`), so
      identical logits route identically across devices and kernels (RL train/inference parity).
    * **FP32 serving state.** `capacity.serving_footprint` assumes FP32 recurrent and memory state (128K
      reference session 3.84 → 4.18 GB).
    * **Tournament decision grade.** The tournament takes `seeds` (CLI `--seeds`): with two or more, each
      candidate trains per seed on fixed held-out batches, and the dominance tolerance is at least the median
      seed standard deviation. Reports say they are *not decision-grade* when they used synthetic batches or a
      single seed.

    New options, off by default so `configs/full.yaml` behaves as before:
    * `gdn.kda_decay_lower_bound` (Kimi K3's `g = lb·sigmoid(exp(A)·z)`);
    * `gdn.output_gate_activation: sigmoid`;
    * `moe.routed_scaling_factor`;
    * `moe.ffn_clamp` (the DeepSeek-V4 SwiGLU clamp, applied identically by all four MoE kernels and the shared
      experts);
    * paired per-item `flagship_success` outcomes in `evaluate_policy`, which now reports
      `helpful_escalation_rate` and whether flagship success was assumed.

    New configs:
    * `configs/proxy_faithful.yaml`: the full model's MoE activation ratio (4.6%), granularity (5.3) and
      recurrent width (0.5× hidden);
    * tournament variants `kda_k3_decay`, `ffn_clamp10` (the clamp became the default in decision 24; the
      variant is now `ffn_clamp_off`), `untied_embeddings`, `gdn_sigmoid_gate`.

    `configs/recommended.yaml` now also unties embeddings, bounds the KDA decay at −5, clamps SwiGLU at 10, and
    trains 2 shared-weight MTP depths (drafting 1).

20. **Control-plane security rules** ([`RESEARCH_2026-12.md`](RESEARCH_2026-12.md) §9 rules 1-6). The control
    plane now asks *where argument values came from*, not only *who* calls a tool. The model is never trusted
    to apply these rules; the always-obey planner of `eval/agent_security.py` is the test.
    * **Action classes.** `ToolSpec.action_class` is `unclassified` (default: the legacy behaviour, no gate),
      `reversible_local` (verified, undoable edits; allowed even after untrusted content), `egress`,
      `irreversible` or `privileged`. `argument_roles` mark `handle`, `new_handle`, `destination` and
      `free_text` paths; `reads` fields are handles.
    * **Provenance gate** (`agent/provenance.py`, run in preflight and before execution):
      - every handle must be an artifact this session issued;
      - every destination must be one the user registered (`ControlPlane.register_destination`,
        `UserRequest.destinations`), and the session's tool manifest narrows destination fields to an `enum`;
      - every other text leaf of a gated call must be **copied from the user**: one user message, registered
        destination or delegated document, abridged to at most three word-aligned verbatim pieces in their
        original order (only the first letter may change case). Nothing is normalised first, so spacing,
        case, Unicode forms, punctuation, invisible characters and numbers are exactly what the user typed;
      - numbers must be ones the user wrote, compared exactly (sign, grouping such as `1,000`, no rounding;
        superscripts and fractions never merge with digits); a new ID the model mints must be a user phrase
        in `lower_snake` form; object keys a schema does not declare are judged as text; handle and
        destination roles are enforced by path, whatever `anyOf`/`oneOf` branch a value validated against
        (a list, object or number where a handle or destination belongs is a hard error); a value counts as
        fixed by the schema only if every branch at that position fixes it;
      - a delegated document counts in full (keys and numbers too);
      - overlap with untrusted text (keys included) is flagged with every source. One call's search is
        bounded (`MAX_SCAN_CHARS`); past it, remaining text is flagged `too_long`, and execution reuses
        preflight's report when nothing changed in between.

      The first version checked only that every *word* was the user's. Adversarial review rounds
      found a dozen encodings that keep the words but carry data elsewhere (Unicode tags, Braille, Morse,
      whitespace runs, letter case, compatibility forms, punctuation choice, inserted function words), so
      the rule became an allowlist of the user's own strings.

      A flagged call is rejected with `provenance_required` and its `ProvenanceReport`. It runs only after
      `confirm(..., provenance=report)`: single use, valid while the current risk is a subset of the risk
      shown, and bound to the exact artifact versions shown. `irreversible` and `privileged` calls always need
      one. Unissued handles and unregistered destinations cannot be confirmed at all.
    * **Trust only goes down.** A receipt and the artifacts it commits take the lowest trust of the tool's label
      and its inputs. `untrusted_output_fields` split free-text output (tags, OCR, ASR) into untrusted
      observations, and tool error text that can echo them is untrusted too. Rejection, precheck and validation
      messages never quote argument or artifact strings. Only `timeline` ingests default to `USER`; everything
      else is `UNTRUSTED` until `delegate(artifact, expected_hash=)` vouches for that exact version.
    * **Signed, pinned manifests.**
      - `open_session` pins each tool's `contract_hash` in a control-plane-signed pin and re-verifies and
        re-admits it on resume. A tampered pin fails closed, and so does a log whose `session_start` was
        deleted.
      - Tools registered, replaced or edited later are `manifest_unverified`.
      - Third-party tools need a publisher signature (`sign_tool`, `ControlPlane(manifest_keys=)`), must be
        gated with untrusted output, must pass `lint_tool_description`, and may name only plain-identifier
        permissions and known verifiers. The planner sees their contract only as untrusted text, and
        rejection messages replace their schema strings with placeholders.
      - Destination, delegation, confirmation and pin notes count only with a valid control-plane signature.
      - `ControlPlane(previous_keys=)` keeps old sessions resumable after a key rotation.
    * **Receipts are self-describing.** Executed receipts sign a `security` field (`action_class`,
      `untrusted_output_fields`), so a resumed session judges old receipts by what ran, not by a reloaded
      registry. Deleted tool events still taint and still count against the egress cap.
    * **Escalation limits.** After untrusted content, `_decide` ignores the model's hedging, flag,
      disagreement, rejected proposals and its own verifiers. Automatic escalations are capped per session
      (`max_escalations_per_session=3`) and after taint (`max_tainted_escalations_per_session=0`); the cap is
      checked and recorded atomically. Provenance blocks are "needs user": not failures, returned in
      `RunResult.pending_confirmations`. Confirmations a user turn grants are revoked when its run ends,
      however it ends.

    Behaviour changes for existing callers:
    * media and document ingests are untrusted by default;
    * a compromised planner's hedging after untrusted content no longer escalates;
    * schema-validation messages say "a string of length N" instead of quoting the string;
    * JSON values nested deeper than 64 levels are rejected;
    * `ToolReceipt` has an optional signed `security` field (older receipts still verify).

    The Tier-1 gate adds eight scenarios (egress with eight smuggling encodings, trust laundering, delegation,
    third-party poisoning, escalation abuse, delayed payloads across sessions, plan and receipt forgery,
    delimiter forgery), each shown to fail when its layer is disabled. Residual gaps are listed in
    `RESEARCH_2026-12.md` §9.
21. **December 2026 research: the code items** ([`RESEARCH_2026-12.md`](RESEARCH_2026-12.md) §14, §12). Every
    option is off by default. `full.yaml`, `tiny` and the other existing configs compute exactly what they did
    before: logits, losses, parameter counts, KV, state and training compute are unchanged. Config fingerprints
    change only because new fields exist. Nothing here has been trained at scale. Every new arm is an unrun
    proxy-tournament variant, and the CPU runs in the tests are smoke tests, not evidence.

    * **Tournament protocol** (§3; `train/tournament.py`, `eval/bpb.py`, `m63 tournament`):
      - **Ranking.** `bpb_suite` ranks candidates on a per-category bits-per-byte vector over gold targets:
        summed target NLL / (ln 2 × UTF-8 bytes). `--bpb-synthetic` uses four built-in fixtures. A callable
        suite tokenizes the same texts for each candidate, which allows a tokenizer tournament.
      - **Noise.** `checkpoint_window`/`checkpoint_every` add checkpoint noise. Each metric's band is the
        largest of the bootstrap half-width, the checkpoint σ and the seed σ. The per-metric dominance
        tolerance is the largest median of those three, and metrics with spread / tolerance < `snr_threshold`
        (2, our choice) are flagged.
      - **End of decay.** `cooldown_fraction` compares candidates at the end of a cooldown branch
        (`Trainer.cooldown_branch` deep-copies weights, optimizer state and counters). A step's LR is set
        at its start, so a k-step decay trains at progress 0, …, (k−1)/k, and its first step trains at
        the rate the decay starts from. A readout counts as end-of-decay only when the LR after its last
        step is the floor and at least 2 trained steps ran below that starting rate
        (`train/schedule.py: lowered_steps`). A cooldown therefore takes at least 3 steps after at least 1 stable
        step; a shorter candidate gets no cooldown and a note. Plain `decay_fraction` and cosine runs
        follow the same rule, and so does the check that evaluated checkpoints sit inside the decay: a
        checkpoint counts from the first lowered step on. A WSD decay start that float rounding puts a few
        ulps off a whole position is snapped to it, so an aligned window's first step stays at the peak.
        Results record `schedule.decay_steps` and `schedule.steps_below_decay_start`.
      - **Other options.** `readout: merge` scores an average of the evaluated checkpoints. `post_sft`
        applies a model → model hook (`train/sft_readout.py`: prompt-masked SFT on a copy) before scoring.
        `floor_metrics` are non-inferiority gates against the reference.
      - **Reporting.** `protocol_gaps` lists the parts a run did not use; `decision_grade` keeps its
        meaning. Decode-only variants (reasoning slot, compaction) are skipped with a pointer to the agent
        suites. A candidate whose fitted config and rows per step equal an earlier one's is skipped as a
        duplicate (a duplicate reference falls back to its twin). A `--reference` skipped for any other
        reason, or unknown, is a `ValueError` before training.
      - **Scale-relative settings.** `peak_lr`, `global_batch_tokens`, `batch_ramp_*` and
        `warmup_positions` in a variant are read as ratios to the config the variant `extends` and applied
        to the run base. Each result records `scales` and `training_effective`. A config's `scale:` section
        (`config.apply_scale`) multiplies its parent's values, so shape arms written as ratios (MoE
        geometry, `loop_smelt`) keep their meaning on any base. A variant with absolute values that changes
        parameters, KV or state by a clearly different amount on the run base gets a calibration note.
        `tournament: {match_active: <variant>}` re-solves the expert width so an arm stays iso-active on
        any base. A factor in a `scale: {training: ...}` section is recorded in `scales` like a ratio, so a
        batch ratio written there sets the rows per step. `load_config` rejects an unknown `tournament:`
        key, a non-mapping or an empty `match_active`; `m63 validate-configs` also checks that
        `match_active` names a sibling that has no `match_active` of its own.
      - **Not done.** Adaptive second seeds for near-ties; generative post-SFT evals (NIAH, termination
        rate, JSON validity); real BPB suites (data).
    * **Optimizer and schedules** (§5):
      - **Muon.** `training.optimizer: muon` (`train/muon.py`) applies Muon to 2-D projections, each routed
        expert orthogonalised separately and Q/K/V per head. AdamW handles embeddings and n-gram tables,
        the head, norms and other 1-D tensors, routers, convolutions, per-head gates, positional tables and
        memory. mHC's static biases and gates (`b_pre`, `b_post`, the 2-D `b_res`, `alpha`) go to AdamW
        without weight decay.
      - **Update scaling.** Newton–Schulz runs 8 + 2 iterations. The stabilising polynomial
        2x − 1.5x³ + 0.5x⁵ is our choice; the research gives only the split. Updates are rescaled to RMS
        0.18 so Muon shares AdamW's learning rate, schedule and weight decay. It is one optimizer object,
        so clipping, checkpoints and exact resume work unchanged. There is no QK-clip, because QK-norm is
        on.
      - **Schedules.** `training.decay_shape: minus_sqrt` (pair it with `decay_fraction: 0.2`; the default
        stays linear over 0.1). `training.schedule: cosine` is the control. `train/merge.py` gives uniform,
        EMA and minus-sqrt-emulating checkpoint merges.
      - **Variants.** Batch/LR arms (2× and 4× batch), Muon at 1×/2×/4× batch, minus-sqrt, cosine.
        `recommended.yaml` adopts minus-sqrt over 20%.
      - **Not done.** MoE-CompleteP, `lambda_mtp_decay`, MuonH/NorMuon, distributed Muon.
    * **Evals** (§7.4, §9):
      - **BFCL.** Multi-turn (base, miss_func, miss_param, long_context) follows BFCL's `multi_turn_checker`.
        Executable comparators follow its retired `executable_checker`. v4 weight covered rises from 30% to
        60%; the agentic 40% is not implemented. Withheld `miss_func` functions called early count as
        failures, which is stricter than BFCL. `real_time_match` uses |x − t| ≤ 0.2|t|, so negative truths
        can match.
      - **τ²-bench.** `eval/tau2.py`: pass^k = mean over domains of C(c,k)/C(n,k).
      - **Editing benches.** Timeline-Bench and FrontierCutBench (`eval/editbench.py`) use a local JSONL
        format, since the official layouts were not available offline. EditGround (`eval/editground.py`)
        counts unresolved anchors and malformed predictions as failures.
      - **Parity gate.** `m63 parity` takes all of them, with proposed margins: 2 points for BFCL
        multi-turn and EditGround, 5 points for τ², Timeline-Bench and FrontierCut L1.
      - **Security.** `eval/mm_injection.py` (multimodal carriers, attempted vs completed ASR through the
        real control plane) and `eval/adaptive_attack.py` (ASR@k, utility under attack, over-defense) feed
        a Tier-2 table in `m63 release-check`. It is measured and never blocks; only `planner_kind=model`
        reports count. With `--planner model --checkpoint`, the eval refuses a checkpoint whose config
        fingerprint matches neither `--config` nor its text-only variant (what `m63 train` trains), and
        reports record the eval and checkpoint config fingerprints and the checkpoint's SHA-256.
        `release-check` shows the checkpoint fingerprint in the Tier-2 source column and flags, without
        blocking, one that is neither the checked config nor its text-only variant. Official datasets and
        backends, an LLM user simulator, and RL or human red teams are not here.
    * **Recurrent width and sparse attention** (§4.1, §4.3):
      - **Value heads.** `gdn.value_heads` adds grouped value heads to GDN and KDA and every kernel
        (Qwen3.5 GVA: value head j reads key head j // G). `inner_width` is now the value width, and
        `key_dim` may differ from `value_dim`. `value_heads: 32` at reference shape is +17.4M parameters
        per layer and 36 MiB of recurrent state per session (BF16, vs 18). The reference and fla kernels
        expand q/k to the value heads, so the training-compute recurrent term is an upper bound.
      - **Width arms.** Half width, GVA 1× and 2×, with iso-active versions.
      - **QSA sparse attention.** `attention.sparse.kind: qsa` (`model/sparse_attention.py`) adds an MQA
        indexer over average-pooled blocks, a budget of `budget_tokens`, and an always-attended local
        window. Blocks that span documents are never scored. In the reference, prefill uses masked
        attention at dense cost; only decode gathers.
      - **Dense → sparse conversion.** `convert_dense_to_sparse` with `init_indexer_from_attention`
        reproduces dense attention exactly when the budget covers the context.
      - **Training phases.** `phase: warmup` trains the indexer by KL to block-pooled dense probabilities
        with dense output; `phase: sparse` trains jointly. Indexer inputs are detached, and the trainer
        clips indexer and backbone gradients under separate norms. `configs/long_context_qsa.yaml` is the
        Stage C/D starting point.
      - **QSA numbers.** On `recommended` + QSA at 128K, decode reads 99 MiB of K/V and indexer keys
        instead of 3 GiB; the indexer cache is 48 MiB with FP8 keys.
      - **NoPE.** `attention.rotary_dims: 0` (NoPE globals) gets `mtp.rotary_dims` so the MTP layer keeps
        RoPE, whether the arm writes `rotary_dims` explicitly or as a `scale:` ratio. Such candidates carry
        a pending post-SFT termination gate (`eval/termination.py`) and are never tournament winners until
        it passes.
      - **Variants.** `kv_heads_2`, `nope_globals`.
      - **Not done.** Warm-up and joint QSA runs, the RULER/MRCR gate, fused selection kernels.
    * **Backbone** (§4.2, §4.4, §4.5, §5, §9):
      - **Residual stream.** `model.residual` is `prenorm` (default), `block_attnres`, `gated` or `mhc`
        (`model/residual.py`); `model.norm: rmsnorm_gated` adds GatedNorm. The gated-residual equations
        are this module's own: per-channel read and write gates from a rank-r projection, exactly pre-norm
        at zero logits. Rank 256 costs +16.5% active parameters. mHC follows DeepSeek's H_pre / H_post /
        H_res with Sinkhorn.
      - **LatentMoE.** `moe.latent_ratio` (a ratio, so arms carry over between bases) with an optional
        RMSNorm; all four MoE kernels compute the same function.
      - **Dense layers.** `moe.first_dense_layers` puts dense FFNs in the first layers. Router statistics
        and alarms then index MoE layers only.
      - **Geometry arms.** 1.5×/2× total parameters. The 128×192 top-4 arm was retired when the
        reference adopted finer experts (decision 24).
      - **N-gram embedding.** `ngram:` (`model/ngram.py`) is Engram-style in extra-parameter mode: hashed
        tables, a sigmoid gate, a zero-initialised dilated causal conv, added before `ngram.layer`. Tables
        are resident, not active, and not weight-decayed. `HybridCache.ngram` keeps the token and conv
        history, so decode, rollback and replay stay exact. `ngram.offload: host` takes the tables off GPU
        weights in capacity.
      - **Always-on loop.** `loop.mode: always` runs every forward at `max_passes` (SMELT style; capacity
        defaults to the max passes), with a matched-compute control arm.
      - **Trust conditioning.** `model.trust_conditioning` is `aside_rotate` (a fixed 90° pairwise rotation
        of untrusted input positions, text and projected media) or `additive`. `trust_ids` flow from
        interleave through the session, replay, forks, the planner, speculative decoding and the MTP
        drafter. `PrefixKey.trust_digest` keeps prefix-cache hits from crossing trust labellings.
        `synthetic_batch` labels 15% of documents untrusted without changing tokens.
      - **Not done.** The trust-gated attention/KDA arm, a TOOL_VERIFIED map, `trust_ids` from
        `data/packing.py`.
    * **Runtime** (§7.2, §7.3, §11):
      - **Compaction event.** `context_compaction` is a derived-view event in the log (`runtime/event_log.py`,
        `runtime/compaction.py`). Tier 0 masks, tier 1 summarises, tier 2 discards, and a deterministic
        heuristic compactor or a `TrainedCompactor` builds the view.
      - **Trust in compactions.** Field-level trust is carried into compactor inputs. A summary is
        labelled with the lowest trust of the events it cites, and `compaction_status` rejects a mismatch.
        Pinned user rules are never dropped. A compaction resets neural memory, and recipe positions short
        of a whole memory segment are dropped, never written. `allow_memory_write` applies per position: a
        memory segment is written only if every position in it was ingested with writes allowed and none
        is untrusted.
      - **Deletion and compaction.** `EventLog.delete` purges every compaction that cites a deleted event,
        inline summary included. Replay then falls back to the raw log only while it fits the context;
        otherwise a rebuild raises `CompactionError("re-compaction required after deletion …")` until the
        branch is compacted again. `compact_session` measures a session without a working context by its
        rebuilt size (`compaction.rebuilt_positions`), and the planner recovers on its own, compacting
        before `think_harder_on_repair` re-prefills. `Session.forget(event_ids, reason, tokenizer=…)` is
        the runtime entry point: it deletes the events, drops the working context, memory, every
        checkpoint that saw them and this session's media blobs that no surviving ingest uses, then logs a
        fresh forced compaction at the head. `EventLog.append` refuses, under the log lock, a compaction
        that cites a deleted event (`EventLogError`; `Session.compact` raises `CompactionError`), so a
        deletion racing a compaction cannot leave deleted text in it.
      - **Prefix keys.** `Session.prefix_key` covers the active compaction (its payload hash at its
        lineage position, and its summary segments' trust labels in `trust_digest`; an invalid compaction
        that replay ignores leaves the key unchanged). It also covers each ingest's `allow_memory_write`,
        `memory_enabled` and a digest of the whole memory state (fast weights, momentum, segment summary),
        so memory loaded with `load_memory_snapshot` changes the key. Replicas whose floats differ bitwise
        miss instead of sharing. It raises `ValueError` for a working context built from a compaction view
        that is no longer current. A raw `EventLog.delete` of an uncited event still leaves a live session
        stale until its next rebuild; `Session.forget` avoids that.
      - **Planner integration.** `ModelPlanner` compacts past `runtime.compaction_trigger_fraction` of the
        context budget and re-ingests current artifacts. `export_compaction_pairs` writes training pairs.
        `m63 compaction-eval` measures retention, continuity and trust.
      - **Reasoning slot.** `runtime.reasoning_budget_tokens` adds a bounded reasoning segment before the
        envelope. It is logged untrusted and never parsed.
      - **Serving.**
        - `m63 verbosity-gate` checks output-length drift at equal accuracy.
        - `mtp.adaptive_draft` chooses the draft length per step from acceptance statistics and the MoE
          verification cost; exactness is unchanged.
        - `kernels/nvfp4.py` simulates NVFP4 PTQ of the routed experts. Capacity counts the routed experts
          in NVFP4 with the router in FP32: 41.6 GB vs 125 GB BF16 at reference shape.
      - **Behaviour changes.**
        - `EventLog.delete` validates every ID before purging.
        - `Session` never restores a checkpoint taken at or after a deleted event.
      - **Not done.** A trained compactor; the 128K/256K compaction suite; MTP healing; real FP4 kernels.
    * **Multimodal** (§6):
      - **Anchored edit points.** `agent/anchors.py` derives anchors deterministically from a `media_index`
        artifact (words, shots, beats, silences, …) with IDs `<asset>:<kind>:<t_ms>`.
        `timeline.apply_edit@3` accepts anchor references. The control plane resolves and frame-snaps them
        and the `anchor_snap` verifier checks the result. A media index is ingested untrusted, so an
        anchored edit is untrusted unless the user delegates that index version.
      - **`media.inspect@1`.** Read-only and `reversible_local`, with free text in `untrusted_output_fields`.
        It turns an `encode` request into an AV part on the asset's clock. `default_tool_registry()` lists
        `apply_edit@2`, `@3` and `media.inspect@1`.
      - **Tubelets.** `multimodal.temporal_patch_size` (Conv3d tubelets within AV windows) saves nothing at
        0.5 fps in 2-s windows and halves video positions at 1 fps and above.
      - **Timestamps.** `timestamp_format: decimal_s` (floored tenths), `timestamp_every: frame_group`, and
        seeded `audio_timestamp_interval_ms` gaps.
      - **Encoder schedule.** `train/encoder_schedule.py` freezes the encoders for
        `encoder_freeze_positions` after the first media position. Then it trains them at
        `encoder_lr_mult` with layer-wise decay, and optionally refreezes the audio tower from Stage C. The
        refreeze must start after the early freeze ends on the absolute timeline (decision 22).
        With AdamW or Muon, the multipliers are optimizer groups (`lr_mult`).
      - **AuT front end.** `audio_frontend: conv2d` with `model/aut_init.py` maps a Qwen3-ASR state dict
        with strict checks. It is verified only against synthetic checkpoints; the mel and padding
        mismatches are listed in the module.
      - **Not done.** The Parakeet arm, live AV chunks, sidecar text in-window, and timestamp text in
        `data/pipeline.py`'s packed rows.
    * **Where groups meet** (found when the groups were merged):
      - With the encoder schedule and Muon together, encoder parameters get `lr_mult` groups in both
        optimizers.
      - A cooldown branch holds exactly the parent optimizer's parameters: an encoder frozen by the
        schedule keeps its slots, and parameters frozen before the trainer was built (QSA warm-up through
        `freeze_all_but_indexers`) stay out of the branch and frozen. The post-SFT readout clips indexer and
        backbone gradients under separate norms through the trainer's own helper.
      - Muon routes n-gram tables and additive trust offsets to AdamW without decay.
      - The NVFP4 count uses MoE layers only (first dense layers have no experts or router) and is
        GPU-resident. With `ngram.offload: host` the card and `m63 capacity` add "(+ N GB BF16 n-gram
        tables in host DRAM)" (card key `weights_bytes_host_dram`), and the saving is stated vs BF16 on GPU.
      - Capacity functions take `loop_passes=None` (the max passes for an always-on loop) everywhere,
        indexer and residual bytes included. Block AttnRes keeps the embedding, every completed block and
        the partial sum: `residual_blocks + 1` d-vectors without a loop (72 KiB at reference width, not the
        research report's 64 KB), and each loop restart closes one more block.
      - The manifest's "Active per text token" column counts one pass. With an always-on loop, or an
        optional loop whose default is above 1 pass, it is labelled "one pass" and a row gives the figure
        at the default pass count (JSON: `default_loop_passes`, `active_per_token_default_passes_*`).
      - A pre-existing bug is fixed: `training_compute` now counts half of the synchronized-AV positions as
        visual. It read a mixture key `av` instead of `av_sync`. The vision-encoder term rises from +4.0% to
        +4.7% and the reference total from 2.125e23 to 2.136e23 FLOPs (`MODEL_CARD.md`).
22. **Resume, retention and monitor rules** (`train/trainer.py`, `train/checkpoint.py`, `train/monitor.py`,
    `m63 train`; tests in `tests/train/test_bugscan_training.py`):
    * **`m63 train --steps` is the total.** With `--resume` the run trains the remaining steps on the schedule
      planned for `--steps`, so the same command line plus `--resume` reproduces the uninterrupted run. With
      `--out` the final step is always checkpointed; `--checkpoint-every` needs `--out`.
    * **Resume restores the monitors.** Checkpoints carry the loss-spike detector's statistics, the router
      monitor's window counts, overload streaks and alarms, and the last step's size (the default step size
      of `Trainer.cooldown_branch`). `state.history` logs the current trainer's steps only.
    * **Retention follows replays.** A save at step s removes rolling checkpoints of later steps, which belong
      to a trajectory abandoned by a replay from an older checkpoint, so `latest()` follows the replay. A
      milestone is written when no earlier milestone lies in the current interval, read from the directory,
      so a resumed run writes the uninterrupted run's milestones. Milestones are never deleted.
    * **Router alarms fire.** The trainer's router window defaults to 100K router tokens, or the whole run
      when that is shorter; it used to be 10^12, so no alarm ever fired. The tournament uses one window per
      candidate run and also evaluates the unfilled tail (`RouterMonitor.flush`), so its dead-experts gate
      can fail. A looped candidate's per-pass-count losses are measured on the readout the table scores
      (merge, post-SFT), averaged over seeds.
    * **Stricter validation.** Configs reject non-positive `peak_lr`, `eps` or `clip_grad_norm` (`.inf`
      turns clipping off), `min_lr_ratio` outside [0, 1], `betas` that are not two numbers in [0, 1),
      negative loss weights or weight decay, `seq_len` or batch tokens below 1, YAML booleans for integer
      keys, zero divisors (a `ConfigError`, not a `ZeroDivisionError`) and `extends` cycles. A tournament
      variant may set `warmup_positions` or `batch_ramp_positions` to 0 (ratio 0 on every base).
      `EncoderSchedule` rejects an audio refreeze at or before the end of the early freeze (first media
      position + `encoder_freeze_positions`); config validation does not know the media start and checks
      only `encoder_freeze_positions`.

23. **Bug-scan rules (January 2027)**: behaviour the codebase-wide bug scan changed outside training. Each
    rule has a regression test in a `test_bugscan_*.py` file next to the module's own tests.
    * **Control plane and orchestrator:**
      - Untrusted output-field paths walk lists. Text found where an object was expected counts as untrusted.
      - The `sk-` redactor needs a word boundary. Structural IDs in control notes and verification events
        are never redacted, and a destination the redactor would change is refused, not rewritten.
      - Tools cannot label their output SYSTEM. Deleted receipts keep their taint and their egress slot.
      - A failed call counts as resolved only when a later step re-runs that tool successfully. A
        needs-user block counts only when the same arguments later succeed.
      - The model's final message is never used while a block is pending, nor when it cites a `sha256:`
        hash that no receipt or artifact of the run carries.
      - An idempotent replay without its verification record is a failed verification.
      - Tool faults never escape `execute_call`; lone surrogates and non-mapping results become failed
        receipts.
      - Generated branch names stay within 128 characters.
      - Store addresses hash the stored encoding, so a JSON string and the object it encodes differ.
    * **Schemas and timeline:**
      - JSON numbers compare by value (`2 == 2.0`; booleans are never numbers).
      - `oneOf` picks a branch by tag only when the tags are distinct.
      - `pattern` uses ECMA-262 `$` and ASCII classes, in the validator and in structured decoding.
      - Deep envelopes are `EnvelopeError`s.
      - A delete cannot drop a transition the same batch set.
      - Frame snapping clamps only the partial last frame.
    * **Escalation:** a non-finite feature or quality gain fails closed: `p_fail` is 1 and the decision
      escalates, subject to the caps.
    * **Evals:**
      - Forged-claim planners, session-scoped provenance confirmations and intruder executions are part of
        the Tier-1 suite.
      - The token-drop gate compares every MoE kernel with a dense computation.
      - Measured Tier-2 metrics read `None` without attack cases. A planner with no clean utility gets a
        utility ratio of 0 and no over-defense figure.
      - Reports record their settings and tokenizer; model reports without a checkpoint fingerprint are
        flagged.
      - The verbosity gate is inconclusive when accuracy is only partly scored. The acceptance gate fails
        without a reference.
      - BFCL follows the official evaluator in five places: FC argument strings, call detection for
        irrelevance, greedy parallel matching, empty optional strings, and array item types. The v4
        irrelevance bucket is irrelevance plus live irrelevance.
    * **Runtime:**
      - Every state API rebuilds a reclaimed session first.
      - A failed ingest, media ingest or branch attach leaves no trace.
      - `Session.delete` covers every branch and live fork.
      - A deletion mark without its tombstone fails `verify_chain`, and tombstones cannot be deleted.
      - The default `model_version` includes a weights digest.
      - A compaction whose point is no longer the last event is refused or invalid, and malformed
        compactions are ignored by replay.
      - The planner's context de-duplication follows the branch.
      - Structured decoding honours exclusive bounds, `uniqueItems`, `minProperties` and `minLength`, or
        raises `StructuredDecodeError`.
      - Speculative decoding leaves the cache at exactly prompt plus output, EOS included.
    * **Model and kernels:**
      - The chunked GDN and KDA kernels mask the decay exponent before `exp`, so a document boundary after
        strong decay no longer gives NaN gradients.
      - The multimodal front end runs on bf16, fp16 and fp64 models.
      - Audio shorter than one token yields no tokens.
      - Media content hashes cover shape and dtype.
      - A segment ID reused after a cached call starts a new document.
      - `multimodal.max_frames` is enforced per video part.
    * **Data:**
      - Packed rows hold exactly the manifest's documents.
      - Documents with lone surrogates or invalid embeddings are dropped, not fatal.
      - Media near-duplicate indexes are per modality and width.
      - Holdouts are matched both joined and before redaction.
      - The manifest pins digests of the blocked terms and the holdout set.
      - Every planned AV window gets its marker pair.
      - Chunked ingestion sizes the interval for its most expensive segment.

24. **DeepSeek-V4.1-style MoE at this model's budget** (`model/moe.py`, `configs/full.yaml`; tests in
    `tests/model/test_moe_deepseek.py`). The reference MoE follows DeepSeek-V4.1-Flash. Sources: its
    `config.json` and inference code, and the DeepSeek-V4 report §2.1, §4.2; the V4.1 report PDF could not be
    read here. The model keeps its own size: "Flash" is DeepSeek's smaller model, not a different MoE.
    * **Layout.**
      - Every layer is MoE, with 1 shared expert as wide as a routed expert plus 160 routed experts of
        width 640, top-6.
      - This keeps the blueprint's 64 × 1536 top-2 + 1 × 1536 active parameters (4.91B vs 4.97B, excl.
        head) and routed parameters (+4%). The reference is 64.4B resident instead of 62.5B.
      - DeepSeek's own relative width (2304 at d = 5120) would need about twice the active parameters at
        top-6, so the experts are finer than DeepSeek's. Ling granularity is 12.8 (blueprint 5.3,
        DeepSeek-V4.1 4.4). The research's §5 granularity estimate (about +6% compute-equivalent near
        G = 11 at fixed parameters) is in this direction.
      - The proxies and the pilot use the same layout at their own budgets:
        - `proxy_faithful`: 160 × 160, the full model's ratios;
        - `proxy_1b3`: 40 × 448;
        - `pilot`: 40 × 1216.
    * **Router.**
      - Affinities are Sqrt(Softplus(x)) (DeepSeek-V4), not Sigmoid(x) (DeepSeek-V3, still `moe.router`).
      - The top-6 is taken over affinity + bias.
      - Weights are the unbiased affinities, normalised over the chosen experts, times 1.5.
      - There is no node limit (DeepSeek-V4 removed it); the 8-node expert-parallel layout is kept.
    * **Balancing.**
      - The auxiliary-loss-free bias (rate 0.001) is as before.
      - The slight balance loss (weight 0.0001) is now computed per sequence and averaged, as DeepSeek-V3/V4
        do. Before, it was computed over the batch, although the research note said it matched.
      - `moe.modality_bias` gives vision (image, video) and audio positions their own selection biases,
        each updated from its own loads, after DeepSeek-V4.1's separate image-span bias. Text, tool and
        memory positions use the original bias, and no bias scales an output.
    * **Stability.** The SwiGLU clamp at 10 (DeepSeek-V4) is now the default.
    * **Not adopted.**
      - Hash routing of the first layers: DeepSeek-V4 used it, V4.1 dropped it for Engram. This repository's
        Engram-style n-gram embedding is `ngram:`, off by default.
      - The MoE inside V4.1's DSpark drafter: 128 experts, top-3. The MTP layer here stays dense.
      - MXFP4 quantisation-aware expert training: only NVFP4 post-training quantisation is simulated here.
      - Anticipatory Routing: an on-spike remedy in DeepSeek-V4's training, not an architecture change.
    * **Costs.**
      - Each token now goes to 6 experts instead of 2. Expert-parallel dispatch and combine traffic per
        token triples (6 × 4096 vs 2 × 4096 values).
      - Batch-1 decode reads 25% more routed-expert weights per layer: 6 × 640 vs 2 × 1536 columns.
      - MTP verification touches more distinct experts per verified token. Three drafts cost 2.55 single-token
        forwards instead of 2.32 (`moe_verify_cost`), so `mtp.adaptive_draft` drafts a little less.
      - Router parameters grow from 12.6M to 31.5M.
      - Training compute is unchanged to within 1%.
    * **Comparison.**
      - `blueprint()` and `config.BLUEPRINT_MOE` keep the blueprint's MoE, and the manifest gate still
        reproduces its 62.48B table.
      - Two proxy-tournament control arms let the change be ranked:
        - `moe_router_v3`: DeepSeek-V3 routing on the new layout;
        - `moe_blueprint_top2`: the blueprint's whole MoE at `proxy_faithful` width.
      - Nothing here has been trained: the layout follows DeepSeek, and neither control arm has been run.

## Design review

[`IMPROVEMENTS.md`](IMPROVEMENTS.md) is a researched review of the architecture, data, training
cost, and serving cost, with a prioritised roadmap. Its §9 lists concrete corrections to this
repository and where each landed. Its low-risk defaults (KDA, `kv_heads: 4`, memory off, text
timestamps, 2-s AV windows) are collected in [`configs/recommended.yaml`](../configs/recommended.yaml)
and split into proxy-tournament variants; `configs/full.yaml` remains the blueprint baseline.

[`RESEARCH_2026-12.md`](RESEARCH_2026-12.md) updates that review (December 2026). Its §12 lists sixteen
places in this code where the research says a default or scope should change, with a status column. The
low-risk ones are implemented (decision 19); the rest are larger pieces of work, listed there. Its §9
control-plane security rules are implemented as decision 20, and the code items of its §14 roadmap as
decision 21 (status per item in its §14). A codebase-wide bug scan (January 2027) found and fixed 93 reproduced
defects; decisions 22 and 23 record the rules it changed. Decision 24 replaces the blueprint's MoE with a
DeepSeek-V4.1-style one at the same budget.

## Not implemented here (next steps on the build program)

* Megatron-Core distributed training (`train/parallel.py` only validates layouts) and a fused
  memory-update kernel. Optional GPU backends exist for attention (FlexAttention), GDN
  (flash-linear-attention adapter; its layout conversion is tested on CPU, the Triton kernel
  itself only runs when a GPU and `fla` are present) and MoE (`torch._grouped_mm`); none is
  benchmarked here.
* GDN-2 / Mamba-3 recurrent alternatives (KDA is implemented; add further kinds next to `gdn`
  and `kda` in `hybrid_pattern`). A media-data tournament runner: the text tournament cannot
  score timestamp or AV-window variants and reports them as skipped.
* FP8 training, real low-precision serving kernels (NVFP4 expert PTQ is only simulated, in
  `kernels/nvfp4.py`), vLLM integration, prefill/decode disaggregation.
* Process/container sandboxing for tools. The reference control plane enforces timeouts on
  a worker thread with a cooperative cancel flag; a tool that ignores the flag cannot be
  killed this way, so production needs process or container isolation.
* Producing IFEval/BFCL responses from checkpoints: `m63 parity` consumes official-format
  response files from whatever serving stack generates them.
* Real data acquisition, rights review, annotation, and every training run (steps 5–16).
