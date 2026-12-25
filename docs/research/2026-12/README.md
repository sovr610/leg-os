# December 2026 research tracks

These are the eight track reports behind [`../../RESEARCH_2026-12.md`](../../RESEARCH_2026-12.md). Each one was
produced by a separate research agent with a shared brief:
1. survey work published up to 2026-12-25;
2. read the primary source for every reported number;
3. tag every claim;
4. say what it means for M63.

The synthesis resolves the places where tracks disagree. Its §15 lists which claims were re-checked
independently, and §12 lists the code findings verified in this repository.

| Report | Scope |
|---|---|
| [A_backbone.md](A_backbone.md) | Hybrid linear and sparse attention, recurrent width, residual stream, n-gram memory, hybrid failure modes |
| [B_moe_training.md](B_moe_training.md) | Open-weight starting points, MoE geometry (Ling law, LatentMoE), Muon, batch and LR, precision, schedules |
| [C_agentic.md](C_agentic.md) | Agent environments and data, mid-training, error recovery, compaction, structured output, agent evals |
| [D_posttraining.md](D_posttraining.md) | On-policy distillation, RL objectives for MoE and hybrids, calibration, escalation design |
| [E_multimodal.md](E_multimodal.md) | Omni curricula, text regression, video tokens, temporal grounding, encoders, editing benchmarks, licensing |
| [F_security.md](F_security.md) | Prompt injection: training defences, trust signals, control-plane rules, multimodal attacks, release gates |
| [G_loop_memory_serving.md](G_loop_memory_serving.md) | Looped depth, test-time memory, speculative decoding, engine support, quantisation, long context |
| [H_data_eval.md](H_data_eval.md) | Tournament metrics and noise, mixture search, synthetic data, Stage B, multilingual share, tokenizer, new corpora |
| [ling_el.py](ling_el.py) | Reproduces Track B's MoE efficiency-leverage table: `python docs/research/2026-12/ling_el.py` |

**Tags used throughout:**
- **[P]** read in the primary source;
- **[S]** search snippet or secondary source;
- **[U]** unverified or conflicting;
- **[D]** derived arithmetic.

Results are author-reported unless a report says otherwise.

**Access.** arxiv.org was blocked in the research environment, so paper text was read through the Hugging Face
paper mirror. Some sites could not be fetched at all (openai.com, thinkingmachines.ai, Pexels, Pixabay); claims
that depend on them are tagged [S].

**Note.** Each report says it did not edit the repository. That was true when it was written; the reports were
copied here afterwards, unchanged except for one path in B.
