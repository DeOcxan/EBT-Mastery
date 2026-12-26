"""M8: the span index of the memorization metric on 90 000 000 random characters of the
27-symbol alphabet, its build time, size and peak memory, and a lookup (Stage 1, M8; method.md
section 26.8).

The characters are drawn once from a declared seed (`SEED`); the index is
`metrics.memorization.build_index`, and the lookup is `SpanIndex.contains` on LOOKUPS random
windows. The peak memory is the process's peak resident set size before and after the build
(`runtime.memory.memory_snapshot` on the CPU): the subcommand runs in its own process, so the
difference is the build's. One setting, written to span_index.json when it is done.
"""

import argparse
import time

import numpy as np
import torch

from equipoise.metrics.memorization import SPAN, build_index
from equipoise.results import write_json
from equipoise.runtime.memory import memory_snapshot
from tools.v11_budget.common import conditions_of

RECORD = "span_index.json"
CHARACTERS = 90_000_000
SYMBOLS = 27
SEED = 20261128
LOOKUPS = 19_050
"""The windows of the lookup, as many as the measurement of method.md section 26.8."""


def run(args: argparse.Namespace) -> bool:
    out = args.output
    if (out / RECORD).exists():
        return True
    cpu = torch.device("cpu")
    generator = np.random.default_rng(SEED)
    text = generator.integers(0, SYMBOLS, args.characters, dtype=np.uint8)
    before = memory_snapshot(cpu).process_max_rss_bytes
    start = time.perf_counter()
    index = build_index(text)
    built = time.perf_counter() - start
    after = memory_snapshot(cpu).process_max_rss_bytes
    windows = generator.integers(0, SYMBOLS, (LOOKUPS, SPAN), dtype=np.uint8)
    start = time.perf_counter()
    found = int(index.contains(windows).sum())
    lookup = time.perf_counter() - start
    write_json(out / RECORD, {
        "characters": args.characters, "symbols": SYMBOLS, "seed": SEED, "span": SPAN,
        "build_seconds": built, "index_bytes": index.nbytes,
        "peak_rss_before_bytes": before, "peak_rss_after_bytes": after,
        "lookup_windows": LOOKUPS, "lookup_found": found, "lookup_seconds": lookup,
        "conditions": conditions_of(cpu, 1, SPAN),
    })  # fmt: skip
    return True


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--characters", type=int, default=CHARACTERS)
