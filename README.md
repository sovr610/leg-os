# M63-Omni — reference implementation

A from-scratch PyTorch reference implementation of the **M63-Omni mid-tier hybrid
multimodal orchestrator** blueprint ([`docs/blueprint.md`](docs/blueprint.md)): a
native-multimodal, autoregressive orchestrator with ~64.4B resident and ~4.9B active
parameters per text token, built from a 3:1 Gated DeltaNet / gated-GQA hybrid backbone,
a DeepSeek-V4.1-style sparse MoE (160 experts, top-6, 1 shared), bounded session-scoped neural memory, and a deterministic
tool-orchestration control plane.

![architecture](docs/media/architecture.png)

> **Status.** This is the blueprint's *numerical reference and engineering scaffold*
> (build-program steps 0–4): every component exists as a readable, tested reference
> implementation that optimised kernels and the distributed stack must match. There are
> **no trained weights** and **no capability or benchmark claims**. See
> [`docs/IMPLEMENTATION.md`](docs/IMPLEMENTATION.md) for the section-by-section map, [`docs/DATASETS.md`](docs/DATASETS.md) for the training-data survey and plan, [`docs/IMPROVEMENTS.md`](docs/IMPROVEMENTS.md) for the researched design review and cost roadmap, [`docs/RESEARCH_2026-12.md`](docs/RESEARCH_2026-12.md) for the December 2026 research update (what to change, ranked, with evidence),
> documented design decisions, and what remains.

## What is here

| Package | Contents |
|---|---|
| `m63_omni/model` | GDN, KDA (tournament alternative), and gated-GQA mixers (optional grouped value heads, optional QSA sparse attention with dense → sparse conversion), dropless DeepSeek-V4.1-style MoE (Sqrt-Softplus router, bias balancing with separate vision and audio biases, a sequence-wise balance loss, deterministic tie-breaking; sigmoid and node-limited routing, LatentMoE and dense first layers optional), Titans-style memory anchors, sequential multi-depth MTP, an optional second pass over the middle layers ("think harder", off by default) or an always-on loop, residual-stream options (Block AttnRes, gated residual, mHC), a hashed n-gram embedding, per-token trust conditioning (ASIDE rotation), ViT/resampler/temporal/audio encoders (optional tubelets and an AuT-compatible audio front end with a checkpoint loader), time-aligned AV interleaving (embedding or text timestamps, any window length, optional per-frame-group stamps), the full `M63Omni` model, code-generated parameter manifest and model card |
| `m63_omni/kernels` | Naive references + optimised forms: chunkwise-parallel GDN and KDA (exact segment-aware resets, grouped value heads), attention, QSA block selection, sort-based and padded-bmm grouped MoE, closed-form memory gradients, NVFP4 PTQ simulation |
| `m63_omni/data` | Byte-level BPE + 256 reserved special IDs, exact/near dedup, decontamination with source-event holdouts, PII/quality filters, provenance ledger and immutable manifests, the ten-stage §8 pipeline, token budgeting and AV chunk planning, Stage A–D mixtures, sequence packing |
| `m63_omni/train` | Combined objective, WSD schedule (linear or minus-sqrt decay, cosine control) and batch ramp, AdamW or Muon, reference trainer with cooldown branches and an encoder freeze schedule, checkpoint merging, exact checkpoint/resume with rolling + milestone tiers, router/numerics/spike monitors, distributed-layout validation, the proxy tournament (BPB vector, checkpoint and seed noise, end-of-decay comparison, post-SFT readout) |
| `m63_omni/runtime` | Authoritative hash-chained event log with branches and verified deletion, sessions (governed memory writes, media ingest via the artifact store, frozen-memory generation, CoW forks, branch adoption, replay, TTL reclaim), event-log-anchored context compaction (optional), schema-guided decoding (class-trie token masks) and the `ModelPlanner` that drives the orchestrator (optional bounded reasoning slot), paged KV with copy-on-write, safety- and trust-keyed prefix cache, MTP speculative decoding with full state rollback and adaptive draft length, capacity and training-compute arithmetic |
| `m63_omni/agent` | `m63.actions/v1` envelopes, tool registry with action classes and signed third-party contracts, deterministic control plane (static validation, permissions, idempotency, sandboxed execution, signed receipts, signed per-session manifest pins, an argument-provenance gate for egress/irreversible/privileged tools, trust that only goes down, explicit delegation), anchored edit points (`timeline.apply_edit@3`) and the `media.inspect` zoom tool, verifiers, calibrated escalation with taint-aware caps, orchestration loop |
| `m63_omni/eval` | Bootstrap CIs and per-cohort reports, scorer self-tests, release gates, IFEval/BFCL (incl. multi-turn and executable), τ²-bench, Timeline-Bench, FrontierCutBench and EditGround scorers and the instruction-following parity gate against a text-only control, bits-per-byte suites, compaction, verbosity and termination gates, multimodal-injection and adaptive-attack evals, long-context probes, efficiency and runtime-security suites |
| `configs/` | `full.yaml` (the blueprint §11 config), `text_control.yaml` (the parity gate's text-only control), `recommended.yaml` (the researched low-risk defaults: KDA with a lower-bounded decay, 4 KV heads, untied embeddings, SwiGLU clamp, memory off, 2 shared-weight MTP depths, text timestamps, 2-s AV windows), `long_context`, `serving`, `pilot` (11.0B/2.3B active), `proxy_1b3`, `proxy_300m`, `proxy_faithful` (keeps the full model's MoE sparsity and recurrent width), `long_context_qsa` (Stage C/D sparse-attention warm-up), `recommended_value_heads32` (+ iso-active), `aut_audio`, and 61 proxy-tournament variants (hybrid ratios, KDA, attention and KV-head arms, memory, MoE geometry, LatentMoE and blueprint-MoE controls, residual streams, n-gram, loops, NoPE, trust conditioning, recurrent width, optimizer, batch/LR and schedule arms, multimodal encoder and timestamp arms, reasoning and compaction arms, all recommended defaults); see `IMPLEMENTATION.md` decision 21 |

## Quick start

```bash
pip install -e ".[dev]"
```

```bash
python -m pytest
```

```bash
m63 manifest --config configs/full.yaml
```

```bash
m63 capacity
```

```bash
m63 manifest --config configs/recommended.yaml
```

```bash
m63 train --steps 100
```

```bash
m63 release-check
```

```bash
m63 tournament --steps 20
```

```bash
m63 tournament --steps 20 --bpb-synthetic 8 --checkpoint-window 2 --cooldown-fraction 0.2
```

```bash
m63 compaction-eval
```

Further eval commands: `bfcl-score`, `tau2-score`, `editbench-score`, `mm-injection`, `adaptive-attack`,
`verbosity-gate` (each has `--help`).

```bash
m63 parity --ifeval-data input_data.jsonl --ifeval-candidate omni.jsonl --ifeval-control text.jsonl --bfcl-questions BFCL_v3_simple.json --bfcl-answers possible_answer/BFCL_v3_simple.json --bfcl-candidate omni_bfcl.jsonl --bfcl-control text_bfcl.jsonl
```

`m63 manifest` instantiates the full model on PyTorch's `meta` device and counts every
parameter from code:

| Component | Resident | Active per text token |
|---|---:|---:|
| routed experts (160 × 640, top-6) | 60.398B | 2.265B |
| shared experts (1 × 640) | 0.377B | 0.377B |
| GDN mixers | 1.516B | 1.516B |
| gated GQA mixers | 0.705B | 0.705B |
| embedding (tied) | 0.537B | 0.537B as head |
| multimodal encoders | 0.637B | input-dependent |
| MTP | 0.177B | 0 in ordinary decoding |
| routers + memory | 0.045B | 0.045B |
| **total** | **64.392B** | **4.908B (5.445B incl. head)** |

Blueprint reference: 62.481B / 4.96B / 5.501B. The blueprint's own MoE (64 × 1536 top-2 + 1 × 1536,
`config.blueprint()`) reproduces it to 0.01%; the reference replaced that MoE with a DeepSeek-V4.1-style one
at the same active budget (`docs/IMPLEMENTATION.md` decision 24).

## Using the model

```python
import torch
from m63_omni import tiny
from m63_omni.model.m63 import M63Omni
from m63_omni.runtime.session import Session
from m63_omni.common import Trust

model = M63Omni(tiny(multimodal={"enabled": False})).eval()
session = Session(model, tenant_id="acme", session_id="edit-42")
first = session.ingest([11, 12, 13, 14], trust=Trust.USER)          # authoritative ingest event
session.ingest([99, 98, 97], trust=Trust.UNTRUSTED)                  # informs context, never writes memory
reply = session.generate(8)                                          # neural memory frozen while decoding
undo = session.fork(first.event_id, reason="undo")                   # copy-on-write branch at a committed event
session.delete()                                                     # removes KV/recurrent, memory, and log payloads
assert session.verify_deleted()
```

## Driving the control plane with the model

```python
from m63_omni.agent import ControlPlane, Orchestrator, Principal, ToolRegistry, apply_edit_tool
from m63_omni.runtime.planner import ModelPlanner, open_model_session

registry = ToolRegistry()
registry.register(apply_edit_tool())
cp = ControlPlane(registry, secret=b"replace-with-a-real-secret-0123456789")
editor = Principal("editor", "acme", frozenset({"timeline:write"}))
control_session, model_session = open_model_session(cp, editor, "edit-42", model)  # one shared event log
result = Orchestrator(cp, ModelPlanner(model_session, tokenizer)).run(control_session, "Trim c_17 and add a dissolve")
```

Every envelope the model produces parses as `m63.actions/v1` and every argument object
validates against its tool's schema by construction; the control plane still validates,
authorises, executes, signs, and verifies each call.

## Verified invariants (selected)

* Chunked GDN and KDA prefill equal the recurrent decode path (outputs, states, gradients) across
  chunk boundaries 1/63/64/65/127/129 and in-chunk document resets; KDA with a uniform
  per-channel decay is exactly GDN.
* Future-suffix replacement never moves earlier outputs, including through memory reads,
  segmented memory updates, and later AV windows.
* Packed documents are bit-for-bit isolated; MoE dispatch is dropless and all three kernels agree.
* Greedy MTP speculative decoding equals target-only decoding, and rejected drafts restore
  every recurrent, attention, and memory state; each draft comes from the MTP depth trained for
  it, and drafting beyond the trained depth is rejected.
* Checkpoint resume reproduces the uninterrupted run exactly on CPU.
* Untrusted content and generation never write persistent memory; cross-tenant reads fail;
  deletion is verifiable (including media blobs, and selected events through `Session.forget`,
  which re-compacts so no compaction keeps deleted text); memory snapshots are invalidated by
  model/tokenizer upgrades.
* Optional backends (FlexAttention block masks, `torch._grouped_mm` MoE, the
  flash-linear-attention GDN adapter, MTP drafting with an incremental cache) match the
  references; the per-depth MTP cache computes each committed position once per depth (6–10x
  fewer MTP positions than full recompute for 20 tokens after a 300-token prompt, growing with
  generation length).
* Every kernel and both mixer layers pass float64 finite-difference gradient checks; the
  Appendix B boundary lengths (through 32K at kernel level) and the maximum context are
  tested; sampled speculative decoding passes chi-square distribution tests.
* `m63 release-check` produces evidence for all six non-negotiable gates; injected tool
  output that a planner *obeys* still executes nothing unauthorised.
* Control-plane security rules (Tier-1 scenarios in `eval/agent_security.py`, each shown to fail
  when its layer is disabled): tainted arguments on egress tools need a confirmation that shows
  their provenance, irreversible and privileged tools always need one, destinations must be
  registered by the user and handles issued in the session; untrusted inputs make derived
  artifacts untrusted; media is untrusted until the user delegates it; unsigned, poisoned,
  replaced or edited tools are refused; untrusted content cannot trigger escalation; payloads
  memorised in one session fail in the next; forged plans, receipts and delimiters change nothing.
* With the optional loop, prefill + decode equals the full forward at 1 and 2 passes, one pass
  equals the unlooped model bit for bit, and a session's switch to 2 passes is logged, replayed,
  and respected by forks; training resumes exactly with sampled pass counts.
* The instruction-following parity gate passes equivalent models at benchmark scale, fails a
  real regression or one collapsed BFCL category, reports small samples as inconclusive rather
  than passing them, and refuses to run with a broken scorer.
* Every December 2026 research option is off by default and leaves the default configs' outputs,
  parameter counts and footprints unchanged. With each option on, prefill + decode equals the full
  forward, and speculative decoding equals target-only decoding (QSA, value heads, residual streams,
  n-gram, trust rotation, always-on loop). QSA equals dense attention when the budget covers the context.
  Muon resumes exactly. Compaction never raises a summary's trust above its sources.
* CI (`.github/workflows/ci.yml`) runs lint, config validation, the test suite, the
  model-card freshness check, and the release check on Python 3.11–3.13; a nightly job runs
  the slow tests and a tournament smoke run.

## Repository layout

```
m63_omni/
  config.py   common.py   cli.py
  model/      kernels/    data/    train/    runtime/    agent/    eval/
configs/      # full, long_context, serving, pilot, proxies, tournament/
docs/         # blueprint.md (source design), IMPLEMENTATION.md (map + decisions), media/
tests/        # organised by Appendix B test family
```
