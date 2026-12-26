"""``m63 tournament`` flags for the December 2026 protocol (docs/RESEARCH_2026-12.md §3), kept out of ``cli.py``."""

from __future__ import annotations

import argparse
from typing import Any

from ..config import M63Config


def add_protocol_arguments(s: argparse.ArgumentParser) -> None:
    g = s.add_argument_group("research protocol (docs/RESEARCH_2026-12.md §3)")
    g.add_argument("--bpb-suite", help="rank on bits-per-byte per category of this JSONL suite (eval/bpb.py format; "
                                       "text items use a byte-level tokenizer)")
    g.add_argument("--bpb-synthetic", type=int, metavar="N", default=0,
                   help="rank on the synthetic BPB fixtures, N items per category (smoke test only)")
    g.add_argument("--checkpoint-window", type=int, default=1, help="evaluate the last K checkpoints (checkpoint noise)")
    g.add_argument("--checkpoint-every", type=int, default=1,
                   help="base steps (steps of --batch rows) between evaluated checkpoints; a batch-ratio variant "
                        "converts this by its ratio so every window covers the same positions")
    g.add_argument("--readout", choices=["final", "merge"], default="final",
                   help="score the final checkpoint or a merge of the evaluated checkpoints")
    g.add_argument("--merge-method", choices=["uniform", "ema", "minus_sqrt"], default="uniform")
    g.add_argument("--cooldown-fraction", type=float, default=0.0,
                   help="compare WSD candidates after a cooldown branch over this final fraction of their steps "
                        "(a cooldown of >= 3 steps after >= 1 stable step; a candidate with fewer than 4 steps gets "
                        "none and is reported as not end-of-decay; replaces each candidate's training.decay_fraction; "
                        "0 keeps the plain schedule)")
    g.add_argument("--post-sft-data", help="JSONL of (context, target) pairs for a short SFT readout before scoring")
    g.add_argument("--post-sft-steps", type=int, default=20)
    g.add_argument("--floor-metrics", nargs="*", default=[],
                   help="non-inferiority floors against --reference (e.g. bpb/orchestrator/actions_v1)")
    g.add_argument("--snr-threshold", type=float, default=2.0, help="flag ranked metrics below this SNR")


def protocol_kwargs(a: argparse.Namespace, base: M63Config) -> dict[str, Any]:
    from ..eval.bpb import byte_tokenizer, load_bpb_jsonl, synthetic_suite
    from .sft_readout import make_sft_readout

    vocab, specials, max_len = base.model.vocab_size, base.model.special_tokens, max(base.model.context_targets)
    tok = byte_tokenizer(vocab, specials) if vocab - specials >= 256 else None
    suite = None
    if a.bpb_suite:
        suite = load_bpb_jsonl(a.bpb_suite, tokenizer=tok, vocab_size=vocab, max_len=max_len)
    elif a.bpb_synthetic:
        suite = synthetic_suite(base, a.bpb_synthetic, seed=a.seed)
    post_sft = None
    if a.post_sft_data:
        sft = load_bpb_jsonl(a.post_sft_data, tokenizer=tok, vocab_size=vocab, max_len=max_len)
        post_sft = make_sft_readout(sft.items, steps=a.post_sft_steps, seed=a.seed)
    return dict(bpb_suite=suite, checkpoint_window=a.checkpoint_window, checkpoint_every=a.checkpoint_every,
                readout=a.readout, merge_method=a.merge_method, cooldown_fraction=a.cooldown_fraction,
                post_sft=post_sft, floor_metrics=a.floor_metrics, snr_threshold=a.snr_threshold)
