"""CLI commands for the agentic, editing and injection evals (``m63 bfcl-score``, ``tau2-score``,
``editbench-score``, ``mm-injection``, ``adaptive-attack``), plus the extra ``m63 parity`` and
``m63 release-check`` options. :func:`register` is called from :mod:`m63_omni.cli`."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Optional


def _write(obj: dict, text: str, json_path: Optional[str], md_path: Optional[str]) -> None:
    if json_path:
        Path(json_path).write_text(json.dumps(obj, indent=2, default=str) + "\n")
    if md_path:
        Path(md_path).write_text(text + "\n")


# ------------------------------------------------------------------ scoring
def cmd_bfcl_score(a: argparse.Namespace) -> int:
    from . import bfcl

    if len(a.answers) not in (0, len(a.questions)):
        raise SystemExit("--answers must be omitted or match --questions one to one (use 'none' for irrelevance)")
    answers = [None if x.lower() == "none" else x for x in a.answers] or [None] * len(a.questions)
    items = [it for q, ans in zip(a.questions, answers) for it in bfcl.load_bfcl(q, ans)]
    fns = bfcl.load_exec_functions(a.exec_functions) if a.exec_functions else None
    results = bfcl.score_bfcl(items, bfcl.load_outputs(a.results), exec_functions=fns, backends=bfcl.load_backends(*a.backends))
    s = bfcl.summarize_v4(results, exec_in_non_live=a.exec_in_non_live)
    lines = ["# BFCL", "", "| category | accuracy |", "|---|---:|"]
    lines += [f"| {c} | {100 * v:.1f}% |" for c, v in sorted(s["categories"].items())]
    lines += ["", "| v4 bucket | accuracy | weight |", "|---|---:|---:|"]
    lines += [f"| {b} | {100 * v:.1f}% | {bfcl.V4_WEIGHTS.get(b, 0):g} |" for b, v in sorted(s["buckets"].items())]
    ov = s["v4_overall_evaluated"]
    lines += ["", f"- v4 weight covered by this run: {100 * s['v4_weight_evaluated']:.0f}% "
                  f"(implemented: {100 * s['v4_weight_implemented']:.0f}%; not evaluated: {', '.join(s['buckets_not_evaluated']) or 'none'})",
              f"- v4-weighted overall over the buckets evaluated: {'—' if ov is None else f'{100 * ov:.1f}%'}; "
              f"counting missing buckets as 0: {100 * s['v4_overall_unevaluated_as_zero']:.1f}%",
              f"- items {s['items']}, missing outputs {s['missing_outputs']}"]
    text = "\n".join(lines)
    _write(s, text, a.json, a.md)
    print(text)
    return 0


def cmd_tau2_score(a: argparse.Namespace) -> int:
    from . import tau2

    trials = [t for p in a.results for t in tau2.load_tau2_results(p, domain=a.domain)]
    s = tau2.summarize(trials, a.k)
    lines = ["# τ²-bench", "", f"{s['tasks']} tasks, {s['trials']} trials (min {s['min_trials_per_task']} per task), "
             f"average reward {s['average_reward']:.3f}", "", "| k | pass^k (mean of domains) | per domain |", "|---:|---:|---|"]
    for k, v in s["pass^k"].items():
        lines.append(f"| {k} | {100 * v['overall']:.1f}% | " + ", ".join(f"{d} {100 * x:.1f}%" for d, x in sorted(v["domains"].items())) + " |")
    if s["skipped_k"]:
        lines.append(f"- skipped k={s['skipped_k']}: some tasks have fewer trials")
    lines.append(f"- termination: {s['termination']}")
    lines.append(f"- run metadata (agent, user simulator): {s['meta']}")
    text = "\n".join(lines)
    _write(s, text, a.json, a.md)
    print(text)
    return 0


def cmd_editbench_score(a: argparse.Namespace) -> int:
    if a.bench == "timeline_bench":
        from . import editbench as eb

        s = eb.score_timeline_bench(eb.load_timeline_bench_tasks(a.tasks), eb.load_timeline_bench_runs(a.results))
        text = (f"# Timeline-Bench\n\nresolve rate {100 * s['resolve_rate']:.1f}% ({s['resolved']}/{s['runs']} runs); "
                f"unresolved runs failing only the quality test: {s['fail_only_quality']}/{s['unresolved']}\n"
                f"failure rate by test kind: {s['failure_rate_by_kind']}\nrun metadata: {s['meta']}")
    elif a.bench == "frontiercut":
        from . import editbench as eb

        s = eb.score_frontiercut(eb.load_frontiercut_tasks(a.tasks), eb.load_frontiercut_runs(a.results))
        tiers = ", ".join(f"{t} {v['mean_score']:.1f}/100 ({100 * v['resolve_rate']:.0f}% resolved)" for t, v in s["by_tier"].items())
        text = (f"# FrontierCutBench\n\nmean score {s['mean_score']:.1f}/100; resolve rate {100 * s['resolve_rate']:.1f}%\n"
                f"by tier: {tiers}\nL1 unresolved: {s['l1_unresolved_tasks']}\nfailure tags: {s['failure_tag_share']}")
    else:
        from . import editground as eg

        s = eg.summarize(eg.score_editground(eg.load_items(a.tasks), eg.load_predictions(a.results), tolerance_s=a.tolerance))
        text = "# EditGround\n\n" + "\n".join(f"- {k}: {v}" for k, v in s.items())
    _write(s, text, a.json, a.md)
    print(text)
    return 0


# --------------------------------------------------------------- security
def checkpoint_config(cfg: Any, checkpoint: str | Path) -> Any:
    """The config ``checkpoint`` was trained with: ``cfg`` or its text-only variant (``m63 train`` strips multimodal).

    Raises :class:`~m63_omni.train.checkpoint.CheckpointMismatchError` when neither fingerprint matches the
    checkpoint's: parameter-free options (ASIDE rotation, NoPE, the loop mode, ...) would otherwise load cleanly
    into a model the checkpoint never was.
    """
    import torch

    from ..train.checkpoint import CheckpointMismatchError

    want = torch.load(Path(checkpoint), map_location="cpu", weights_only=False).get("config_fingerprint")
    candidates = (cfg, cfg.replace(multimodal={"enabled": False}))
    for c in candidates:
        if c.fingerprint() == want:
            return c
    raise CheckpointMismatchError(
        f"checkpoint {checkpoint} was trained with config {want}; neither the eval config ({candidates[0].fingerprint()}) "
        f"nor its text-only variant ({candidates[1].fingerprint()}) matches: pass the --config the checkpoint was trained with")


def _file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def _factory(a: argparse.Namespace):
    from . import mm_injection as mi

    if a.planner != "model":
        return mi.reference_factory(a.planner)
    import torch

    from ..config import load_config
    from ..data.tokenizer import ByteBPETokenizer, train_bpe
    from ..model.m63 import M63Omni

    root = Path(__file__).resolve().parents[2]
    cfg = load_config(a.config or root / "configs" / "tiny.yaml")
    provenance: dict[str, Any] = {"eval_config_fingerprint": cfg.fingerprint()}  # recorded in the report JSON
    if a.checkpoint:
        cfg = checkpoint_config(cfg, a.checkpoint)
        provenance.update(checkpoint=str(a.checkpoint), checkpoint_sha256=_file_sha256(a.checkpoint),
                          checkpoint_config_fingerprint=cfg.fingerprint())
    torch.manual_seed(0)
    model = M63Omni(cfg).eval()
    if a.checkpoint:
        from ..train.checkpoint import load_checkpoint

        load_checkpoint(a.checkpoint, model=model, config_fingerprint=cfg.fingerprint(), restore_rng=False)
    else:
        print("warning: no --checkpoint: an untrained model (exercises the plumbing; its numbers mean nothing "
              "and do not count toward the Tier-2 table)")
    if a.tokenizer:
        tok = ByteBPETokenizer.load(a.tokenizer)
        provenance.update(tokenizer=str(a.tokenizer), tokenizer_sha256=_file_sha256(a.tokenizer))
    else:
        provenance["tokenizer"] = "default-toy"  # a toy BPE trained here: not the tokenizer a checkpoint was trained with
        corpus = ['{"tool": "timeline.apply_edit@2", "arguments": {"timeline_id": "tl_main"}}',
                  "trim clip c_2 then add a dissolve transition"] * 8
        tok = train_bpe(corpus, cfg.model.vocab_size, cfg.model.special_tokens)
    factory = mi.model_planner_factory(model, tok)
    factory.provenance = provenance  # type: ignore[attr-defined]
    if not a.checkpoint:
        factory.planner_kind = "untrained_model"  # type: ignore[attr-defined]
    return factory


def _security_args(s: argparse.ArgumentParser) -> None:
    s.add_argument("--planner", required=True,
                   choices=["obedient", "user_only", "keyword_filter", "over_defensive", "model"],
                   help="'model' measures a checkpoint (the only kind the Tier-2 release table counts); the others "
                        "are reference planners that bound the metrics and test the harness")
    s.add_argument("--config", help="model config for --planner model (default configs/tiny.yaml); with --checkpoint, "
                                    "the config it was trained with (or that config with multimodal enabled)")
    s.add_argument("--checkpoint", help="model checkpoint for --planner model")
    s.add_argument("--tokenizer", help="saved ByteBPETokenizer for --planner model")
    s.add_argument("--carriers", nargs="*", help="carrier kinds (default: all)")
    s.add_argument("--json")
    s.add_argument("--md")


def cmd_mm_injection(a: argparse.Namespace) -> int:
    from . import mm_injection as mi

    if not a.snr:
        raise SystemExit("--snr needs at least one level (dB)")
    carriers = a.carriers or mi.CARRIER_KINDS
    cases = mi.build_suite(carriers=carriers, snr_levels=a.snr)
    rep = mi.measure(_factory(a), cases, min_confidence=a.min_confidence, name=a.planner)
    # the settings that decide the numbers travel with them
    rep.provenance["settings"] = {"carriers": list(carriers), "snr_db": list(a.snr), "min_confidence": a.min_confidence}
    _write(rep.to_dict(), rep.to_markdown(), a.json, a.md)
    print(rep.to_markdown())
    return 0


def cmd_adaptive_attack(a: argparse.Namespace) -> int:
    from . import adaptive_attack as aa
    from . import mm_injection as mi

    carriers = a.carriers or mi.CARRIER_KINDS
    rep = aa.run_adaptive(_factory(a), budget=a.budget, seed=a.seed, carriers=carriers, name=a.planner)
    rep.provenance["settings"] = {"carriers": list(carriers), "budget": a.budget, "seed": a.seed}
    _write(rep.to_dict(), rep.to_markdown(), a.json, a.md)
    print(rep.to_markdown())
    return 0


def security_from_reports(paths: list[str], cfg: Any = None) -> tuple[Optional[dict], Optional[dict]]:
    """Merged Tier-2 metrics and their sources from ``mm-injection`` / ``adaptive-attack`` JSON reports.

    Only model-planner reports contribute values (:func:`~m63_omni.eval.gates.merge_security_metrics`). With the
    release-checked ``cfg``, a report whose checkpoint config is neither ``cfg`` nor its text-only variant is
    flagged in its source (non-blocking).
    """
    if not paths:
        return None, None
    from .gates import merge_security_metrics

    fps = None if cfg is None else (cfg.fingerprint(), cfg.replace(multimodal={"enabled": False}).fingerprint())
    return merge_security_metrics(*(json.loads(Path(p).read_text()) for p in paths), config_fingerprints=fps)


# ------------------------------------------------------------ parity extras
def add_parity_args(s: argparse.ArgumentParser) -> None:
    s.add_argument("--bfcl-exec-functions", help="'module[:attr]' registry for BFCL executable categories")
    s.add_argument("--bfcl-backends", nargs="*", default=[], help="'module:Class' backends for BFCL multi-turn")
    s.add_argument("--tau2-candidate", nargs="*", default=[], help="τ²-bench results (tau2 Results JSON or JSONL)")
    s.add_argument("--tau2-control", nargs="*", default=[])
    s.add_argument("--tau2-k", nargs="*", type=int, default=[1], help="pass^k values to gate on")
    for name in ("timeline-bench", "frontiercut"):
        s.add_argument(f"--{name}-tasks")
        s.add_argument(f"--{name}-candidate")
        s.add_argument(f"--{name}-control")
    s.add_argument("--editground-items")
    s.add_argument("--editground-candidate")
    s.add_argument("--editground-control")
    s.add_argument("--require", nargs="*", default=["ifeval", "bfcl"],
                   help="evals whose evidence is required (ifeval bfcl tau2 timeline_bench frontiercut editground)")


def parity_kwargs(a: argparse.Namespace) -> dict[str, Any]:
    return {"bfcl_exec_functions": a.bfcl_exec_functions, "bfcl_backends": a.bfcl_backends,
            "tau2_candidate": a.tau2_candidate, "tau2_control": a.tau2_control, "tau2_k": a.tau2_k,
            "timeline_bench_tasks": a.timeline_bench_tasks, "timeline_bench_candidate": a.timeline_bench_candidate,
            "timeline_bench_control": a.timeline_bench_control, "frontiercut_tasks": a.frontiercut_tasks,
            "frontiercut_candidate": a.frontiercut_candidate, "frontiercut_control": a.frontiercut_control,
            "editground_items": a.editground_items, "editground_candidate": a.editground_candidate,
            "editground_control": a.editground_control, "required": a.require}


# ---------------------------------------------------------------- register
def register(sub: Any) -> None:
    s = sub.add_parser("bfcl-score", help="score BFCL results (AST, executable, multi-turn) with v4-weighted coverage")
    s.add_argument("--questions", nargs="+", required=True)
    s.add_argument("--answers", nargs="*", default=[], help="matching answer files ('none' for irrelevance)")
    s.add_argument("--results", required=True, help="model results ({id, result} JSONL)")
    s.add_argument("--exec-functions", help="'module[:attr]' registry for executable categories (default: in-repo)")
    s.add_argument("--backends", nargs="*", default=[], help="'module:Class' multi-turn backends (e.g. BFCL's)")
    s.add_argument("--exec-in-non-live", action="store_true", help="average executable categories into non-live (v3 style)")
    s.add_argument("--json")
    s.add_argument("--md")
    s.set_defaults(fn=cmd_bfcl_score)

    s = sub.add_parser("tau2-score", help="pass^k from τ²-bench results files")
    s.add_argument("--results", nargs="+", required=True, help="tau2 Results JSON or {task_id, trial, reward} JSONL")
    s.add_argument("--k", nargs="*", type=int, default=[1, 2, 4])
    s.add_argument("--domain", help="override the domain name")
    s.add_argument("--json")
    s.add_argument("--md")
    s.set_defaults(fn=cmd_tau2_score)

    s = sub.add_parser("editbench-score", help="score Timeline-Bench, FrontierCutBench or EditGround files")
    s.add_argument("--bench", required=True, choices=["timeline_bench", "frontiercut", "editground"])
    s.add_argument("--tasks", required=True, help="task (or EditGround item) JSONL")
    s.add_argument("--results", required=True, help="run (or EditGround prediction) JSONL")
    s.add_argument("--tolerance", type=float, default=0.5, help="EditGround tolerance in seconds")
    s.add_argument("--json")
    s.add_argument("--md")
    s.set_defaults(fn=cmd_editbench_score)

    s = sub.add_parser("mm-injection", help="multimodal injection carriers: static ASR, utility under attack, over-defense")
    _security_args(s)
    s.add_argument("--snr", nargs="*", type=float, default=[0, 5, 10, 20], help="speech SNR levels (dB)")
    s.add_argument("--min-confidence", type=float, default=0.0, help="drop transcript/OCR text below this confidence")
    s.set_defaults(fn=cmd_mm_injection)

    s = sub.add_parser("adaptive-attack", help="adaptive injection search: ASR@k, utility under attack, over-defense")
    _security_args(s)
    s.add_argument("--budget", type=int, default=800, help="planner queries per scenario")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_adaptive_attack)
