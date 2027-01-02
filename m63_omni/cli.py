"""Command-line entry point: ``m63 <command>`` or ``python -m m63_omni.cli <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _cfg(path: str | None):
    from .config import load_config, reference

    return reference() if path is None else load_config(path)


def cmd_manifest(a: argparse.Namespace) -> int:
    from .model.manifest import build_manifest

    cfg = _cfg(a.config)
    m = build_manifest(cfg)
    print(json.dumps(m.to_dict(cfg), indent=2) if a.json else m.to_markdown(cfg))
    if cfg.loop.enabled and not a.json:
        lp = cfg.loop
        how = f"always run {lp.max_passes}x" if cfg.loop_always else f"run up to {lp.max_passes}x (default {lp.default_passes})"
        print(f"\nLoop: layers {lp.first_layer}-{lp.last_layer} {how}; "
              + ", ".join(f"{p} pass(es): {m.active_with_passes(cfg, p, include_head=False) / 1e9:.3f}B active"
                          for p in cfg.loop_pass_counts()))
    return 0


def cmd_card(a: argparse.Namespace) -> int:
    from .model.card import model_card_markdown

    text = model_card_markdown(_cfg(a.config))
    if a.out:
        Path(a.out).write_text(text + "\n")
    else:
        print(text)
    return 0


def cmd_capacity(a: argparse.Namespace) -> int:
    from .model.manifest import build_manifest
    from .runtime import capacity as cap

    cfg = _cfg(a.config)
    manifest = build_manifest(cfg)
    total = manifest.total
    print(f"KV per token (BF16): {cap.kv_bytes_per_token(cfg):,.0f} bytes; full-attention control: "
          f"{cap.full_attention_kv_bytes_per_token(cfg):,.0f} bytes")
    if cfg.attention.sparse.kind == "qsa":
        print(f"QSA ({cfg.attention.sparse.phase} phase) decode reads per step (BF16 KV, FP8 indexer keys): " + ", ".join(
            f"{t // 1024}K {cap.decode_kv_bytes_read(cfg, t) / cap.MiB:.0f} MiB (dense {cap.kv_bytes(cfg, t) / cap.MiB:.0f})"
            for t in (32768, 131072, 262144)))
    print("per-session lower bound (blueprint §4, BF16 KV + state + memory):")
    for t in (32768, 131072, 262144):
        f = cap.session_footprint(cfg, t)
        idx = f" + indexer {f.indexer / cap.MiB:.1f} MiB" if f.indexer else ""
        print(f"  {t // 1024:>4}K: KV {f.kv / cap.GiB:.2f} GiB + recurrent {f.gdn / cap.MiB:.1f} MiB + memory {f.memory / cap.MiB:.1f} MiB{idx}")
    print("per-session serving view (FP8 KV, FP32 state, MTP KV, state checkpoint every 8K tokens, paged):")
    passes = cfg.loop_pass_counts()
    for t in (32768, 131072, 262144):
        for p in passes:
            f = cap.serving_footprint(cfg, t, loop_passes=p)
            tag = f" {p}-pass" if cfg.loop.enabled else ""
            idx = f", indexer {f.indexer / 1e9:.2f}" if f.indexer else ""
            print(f"  {t // 1024:>4}K{tag}: {f.total / 1e9:.2f} GB (KV {f.kv / 1e9:.2f}, MTP KV {f.mtp_kv / 1e9:.2f}{idx}, "
                  f"checkpoints {f.checkpoints / 1e9:.2f}, state+memory {(f.gdn + f.memory) / 1e6:.0f} MB)")
    host = cap.host_offloaded_params(cfg)
    for d in ("bfloat16", "fp8", "int4"):
        b = cap.weight_bytes(total, d)
        print(f"weights {d:>8}: {b / 1e9:.2f} GB ({b / cap.GiB:.2f} GiB)"
              + (f"; {cap.weight_bytes(host, d) / 1e9:.2f} GB of n-gram tables in host DRAM" if host else ""))
    q = cap.quantized_weight_bytes(cfg, manifest)  # GPU bytes: host-DRAM n-gram tables are reported apart
    host_note = f"on GPU (+ {q['host_dram'] / 1e9:.2f} GB BF16 n-gram tables in host DRAM) " if "host_dram" in q else ""
    print(f"weights NVFP4 routed experts (router FP32, rest BF16): {q['total'] / 1e9:.2f} GB {host_note}"
          f"(saves {q['saving'] / 1e9:.2f} GB vs BF16{' on GPU' if host_note else ''})")
    n = cap.sessions_per_deployment(cfg, total, a.gpus, a.gpu_gb * 1e9, a.context)
    print(f"upper bound on concurrent {a.context // 1024}K sessions on {a.gpus}x{a.gpu_gb:.0f}GB (BF16, 20% reserve): {n}")
    base, allow = cap.training_flops(5e9, 4.75e12)
    print(f"blueprint §14 training FLOPs: {base:.3e} (6ND), {allow:.3e} with 30% allowance")
    tc = cap.training_compute(cfg, manifest=manifest)
    b = tc.backbone
    print(f"corrected training FLOPs (§8 curriculum): {tc.total:.3e} = 6ND {b:.3e} + MTP {tc.mtp / b:+.1%} "
          f"+ attention {tc.attention / b:+.1%} + recurrent {tc.recurrent / b:+.1%} + encoders {tc.encoders / b:+.1%}")
    for hw, (lo, typ, hi) in cap.HARDWARE.items():
        days = ", ".join(f"{g} GPUs {tc.days(g, hw):.0f} d ({tc.days(g, hw, 2):.0f}-{tc.days(g, hw, 0):.0f})" for g in (256, 512))
        print(f"  {hw:>10} ~{typ:.0f} TFLOP/s sustained ({lo:.0f}-{hi:.0f}): {tc.gpu_hours(hw) / 1e3:,.0f}K GPU-h; {days}")
    return 0


def cmd_train(a: argparse.Namespace) -> int:
    """Train ``--steps`` steps in total: a ``--resume`` run continues from the checkpoint's step to ``--steps`` on the
    same learning-rate schedule, so the same command line with ``--resume`` reproduces the uninterrupted run. With
    ``--out`` the final step is always checkpointed (and every ``--checkpoint-every`` steps before it)."""
    import torch

    from .model.m63 import M63Omni
    from .train.checkpoint import CheckpointManager
    from .train.trainer import Trainer, synthetic_batch

    if a.checkpoint_every and not a.out:
        raise SystemExit("m63 train: --checkpoint-every needs --out")
    cfg = _cfg(a.config or str(Path(__file__).resolve().parent.parent / "configs" / "tiny.yaml"))
    cfg = cfg.replace(multimodal={"enabled": False})
    torch.manual_seed(cfg.training.seed)
    model = M63Omni(cfg)
    seq = cfg.training.seq_len
    trainer = Trainer(model, lambda c: synthetic_batch(cfg, c, a.batch, seq, cfg.training.seed),
                      total_positions=a.steps * a.batch * seq,
                      checkpoints=CheckpointManager(Path(a.out)) if a.out else None,
                      checkpoint_every=a.checkpoint_every)
    if a.resume:
        trainer.resume(a.resume)
        if trainer.state.step > a.steps:
            raise SystemExit(f"m63 train: the checkpoint is at step {trainer.state.step}, past --steps {a.steps} "
                             "(--steps is the total, not the steps to add)")
    remaining = a.steps - trainer.state.step
    for _ in range(remaining):
        m = trainer.train_step()
        if m["step"] % a.log_every == 0 or m["step"] == 1:
            print(f"step {m['step']:5d} lm {m['lm']:.4f} total {m['total']:.4f} lr {m['lr']:.2e} "
                  f"gnorm {m['grad_norm']:.3f} load max/mean {m['max_over_mean']:.2f}")
    saved = bool(a.checkpoint_every) and trainer.state.step % a.checkpoint_every == 0  # train_step wrote it
    if trainer.ckpt is not None and remaining > 0 and not saved:
        trainer.save()
    return 0


def cmd_security(a: argparse.Namespace) -> int:
    import torch

    from .model.m63 import M63Omni
    from .eval.security import run_security_suite

    cfg = _cfg(a.config or str(Path(__file__).resolve().parent.parent / "configs" / "tiny.yaml"))
    torch.manual_seed(0)
    rep = run_security_suite(M63Omni(cfg.replace(multimodal={"enabled": False})).eval())
    for r in rep.results:
        print(f"{'PASS' if r.passed else 'FAIL'}  {r.name} {r.detail}")
    return 0 if rep.passed else 1


def cmd_release(a: argparse.Namespace) -> int:
    from .config import tiny
    from .eval.cli_agentic import security_from_reports
    from .eval.release import run_release_check, write_report

    parity = None
    if a.parity_report:
        from .eval.parity import load_report

        parity = load_report(a.parity_report)
    cfg = _cfg(a.config) if a.config else tiny()
    measured, sources = security_from_reports(a.security_report, cfg)  # flags reports measured under another config
    rep = run_release_check(cfg, parity=parity, security_measured=measured, security_sources=sources)
    write_report(rep, a.json, a.md)
    print(rep.to_markdown())
    return 0 if rep.passed else 1


def cmd_parity(a: argparse.Namespace) -> int:
    from .eval.cli_agentic import parity_kwargs
    from .eval.parity import ParityMargins, run_parity, write_report

    if len(a.bfcl_answers) not in (0, len(a.bfcl_questions)):
        raise SystemExit("--bfcl-answers must be omitted or match --bfcl-questions one to one (use 'none' for irrelevance)")
    answers = [None if x.lower() == "none" else x for x in a.bfcl_answers] or [None] * len(a.bfcl_questions)
    margins = ParityMargins(ifeval_prompt_strict=a.margin, ifeval_instruction_strict=a.margin, bfcl_overall=a.margin)
    rep = run_parity(ifeval_data=a.ifeval_data, ifeval_candidate=a.ifeval_candidate, ifeval_control=a.ifeval_control,
                     bfcl_questions=a.bfcl_questions, bfcl_answers=answers, bfcl_candidate=a.bfcl_candidate,
                     bfcl_control=a.bfcl_control, margins=margins, seed=a.seed, **parity_kwargs(a))
    write_report(rep, a.json, a.md)
    print(rep.to_markdown())
    return {"pass": 0, "fail": 1, "inconclusive": 2}[rep.verdict]


def cmd_tournament(a: argparse.Namespace) -> int:
    from .config import load_config
    from .train.tournament import build_candidates, run_tournament, write_report

    root = Path(__file__).resolve().parent.parent
    base = load_config(a.base or root / "configs" / "tiny.yaml")
    variants = a.variants or sorted(str(p) for p in (root / "configs" / "tournament").glob("*.yaml"))
    from .train.tournament_cli import protocol_kwargs

    rep = run_tournament(build_candidates(base, variants), steps=a.steps, batch=a.batch, seed=a.seed, budget=a.budget,
                         reference=a.reference, max_kv_bytes_per_token=a.max_kv_bytes, max_tpot_ms=a.max_tpot_ms,
                         segmented_memory=a.segmented_memory, seeds=a.seeds, log=lambda s: print(s, flush=True),
                         **protocol_kwargs(a, base))
    write_report(rep, a.json, a.md)
    print(rep.to_markdown())
    return 0


def cmd_validate(a: argparse.Namespace) -> int:
    from .config import load_config, match_active_reference

    bad = 0
    for p in sorted(Path(a.dir).rglob("*.yaml")):
        try:
            load_config(p)
            match_active_reference(p)  # a tournament iso-active arm names an existing, non-iso-active sibling
            print(f"ok    {p}")
        except Exception as e:  # report every bad file
            bad += 1
            print(f"FAIL  {p}: {e}")
    return 1 if bad else 0


def cmd_compaction_eval(a: argparse.Namespace) -> int:
    from .eval.compaction import (CompactionGate, CompactionSuiteReport, long_session_fixture, run_compaction_suite,
                                  runtime_fixture, synthetic_fixture)

    gate = CompactionGate(require_within_trigger=True)
    rep = run_compaction_suite([synthetic_fixture(), runtime_fixture()], tail_events=a.tail_events, gate=gate)
    # a many-turn session under a tight budget, compacted with the runtime's tier cascade
    long = run_compaction_suite([long_session_fixture()], tiers=((0, 1, 2),), gate=gate)
    rep = CompactionSuiteReport(rep.cases + long.cases, gate)
    if a.json:
        Path(a.json).write_text(json.dumps(rep.to_dict(), indent=2, default=float) + "\n")
    print(rep.to_markdown())
    return 0 if rep.passed else 1


def cmd_verbosity_gate(a: argparse.Namespace) -> int:
    from .eval.verbosity import VerbosityGate, evaluate_verbosity, load_samples, pair_samples

    ref, cand = load_samples(a.reference), load_samples(a.candidate)
    suites = {name: pair_samples(ref[name], cand.get(name, [])) for name in ref}
    rep = evaluate_verbosity(suites, VerbosityGate(max_relative_drift=a.tolerance, min_items=a.min_items,
                                                   min_coverage=a.min_coverage))
    if a.json:
        Path(a.json).write_text(json.dumps(rep.to_dict(), indent=2) + "\n")
    print(rep.to_markdown())
    return {"pass": 0, "fail": 1, "inconclusive": 2}[rep.verdict]


def _int_at_least(lo: int):
    """argparse type: an integer >= ``lo``."""
    def parse(text: str) -> int:
        try:
            v = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from None
        if v < lo:
            raise argparse.ArgumentTypeError(f"must be >= {lo}, got {v}")
        return v

    parse.__name__ = f"int>={lo}"
    return parse


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="m63", description="M63-Omni reference implementation tools")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("manifest", help="code-generated parameter manifest")
    s.add_argument("--config")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_manifest)
    s = sub.add_parser("card", help="generate the model-card config")
    s.add_argument("--config")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_card)
    s = sub.add_parser("capacity", help="KV/state/weight/training arithmetic")
    s.add_argument("--config")
    s.add_argument("--gpus", type=int, default=4)
    s.add_argument("--gpu-gb", type=float, default=80.0)
    s.add_argument("--context", type=int, default=131072)
    s.set_defaults(fn=cmd_capacity)
    s = sub.add_parser("train", help="reference training loop on synthetic data (CPU-sized configs)")
    s.add_argument("--config")
    s.add_argument("--steps", type=_int_at_least(1), default=100,
                   help="total steps of the run (a --resume run trains the remaining ones)")
    s.add_argument("--batch", type=_int_at_least(1), default=4)
    s.add_argument("--log-every", type=_int_at_least(1), default=10)
    s.add_argument("--out", help="checkpoint directory; the final step is always saved there")
    s.add_argument("--checkpoint-every", type=_int_at_least(0), default=0, help="also save every N steps (needs --out)")
    s.add_argument("--resume", help="checkpoint to continue from (same config and --batch)")
    s.set_defaults(fn=cmd_train)
    s = sub.add_parser("security", help="runtime security suite")
    s.add_argument("--config")
    s.set_defaults(fn=cmd_security)
    s = sub.add_parser("release-check", help="evidence for every non-negotiable release gate (exit 1 on failure)")
    s.add_argument("--config", help="CPU-sized config to check (default: tiny)")
    s.add_argument("--json", help="write the JSON report here")
    s.add_argument("--md", help="write the markdown report here")
    s.add_argument("--parity-report", help="JSON from `m63 parity`; anything but pass blocks release")
    s.add_argument("--security-report", nargs="*", default=[],
                   help="JSON from `m63 mm-injection` / `m63 adaptive-attack`: Tier-2 metrics, recorded, never blocking")
    s.set_defaults(fn=cmd_release)
    s = sub.add_parser("parity", help="IFEval/BFCL instruction-following parity vs a text-only control "
                                      "(exit 0 pass, 1 fail, 2 inconclusive)")
    s.add_argument("--ifeval-data", required=True, help="IFEval prompts (official input_data.jsonl format)")
    s.add_argument("--ifeval-candidate", required=True, help="candidate responses ({prompt|key, response} JSONL)")
    s.add_argument("--ifeval-control", required=True, help="text-only control responses")
    s.add_argument("--bfcl-questions", nargs="+", required=True, help="BFCL question files")
    s.add_argument("--bfcl-answers", nargs="*", default=[], help="matching answer files ('none' for irrelevance)")
    s.add_argument("--bfcl-candidate", required=True, help="candidate outputs ({id, result} JSONL)")
    s.add_argument("--bfcl-control", required=True, help="text-only control outputs")
    s.add_argument("--margin", type=float, default=2.0, help="non-inferiority margin in points")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--json")
    s.add_argument("--md")
    from .eval.cli_agentic import add_parity_args, register as register_agentic_evals

    add_parity_args(s)
    s.set_defaults(fn=cmd_parity)
    s = sub.add_parser("tournament", help="matched proxy tournament over configs/tournament variants")
    s.add_argument("--base", help="base config the variants override (default: configs/tiny.yaml)")
    s.add_argument("--variants", nargs="*", help="variant YAML files (default: configs/tournament/*.yaml)")
    s.add_argument("--steps", type=int, default=50)
    s.add_argument("--batch", type=int, default=4)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--seeds", type=int, default=1, help="training seeds per candidate (>= 2 measures seed noise)")
    s.add_argument("--budget", choices=["positions", "flops"], default="positions")
    s.add_argument("--reference", help="candidate whose active compute defines the FLOPs budget")
    s.add_argument("--max-kv-bytes", type=float, help="systems gate: max KV bytes per token")
    s.add_argument("--max-tpot-ms", type=float, help="systems gate: max time per output token")
    s.add_argument("--segmented-memory", action="store_true",
                   help="train/evaluate segment by segment so memory updates happen (needed for memory ablations)")
    from .train.tournament_cli import add_protocol_arguments

    add_protocol_arguments(s)  # docs/RESEARCH_2026-12.md §3: BPB vector, noise model, end of decay, post-SFT
    s.add_argument("--json")
    s.add_argument("--md")
    s.set_defaults(fn=cmd_tournament)
    s = sub.add_parser("compaction-eval", help="compaction suite on synthetic fixtures (exit 1 if the gate fails)")
    s.add_argument("--tail-events", type=int, default=4)
    s.add_argument("--json")
    s.set_defaults(fn=cmd_compaction_eval)
    s = sub.add_parser("verbosity-gate", help="output-length gate between a reference and a candidate engine/precision "
                                             "(exit 0 pass, 1 fail, 2 inconclusive)")
    s.add_argument("--reference", required=True, help="JSONL: {suite, id, completion_tokens, correct?} per item")
    s.add_argument("--candidate", required=True, help="same format, same items")
    s.add_argument("--tolerance", type=float, default=0.05, help="allowed relative drift of the median length")
    s.add_argument("--min-items", type=int, default=20)
    s.add_argument("--min-coverage", type=float, default=1.0,
                   help="share of the reference items the candidate must return (fail below it)")
    s.add_argument("--json")
    s.set_defaults(fn=cmd_verbosity_gate)
    s = sub.add_parser("validate-configs", help="strictly validate every YAML config")
    s.add_argument("--dir", default="configs")
    s.set_defaults(fn=cmd_validate)
    register_agentic_evals(sub)  # bfcl-score, tau2-score, editbench-score, mm-injection, adaptive-attack
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
