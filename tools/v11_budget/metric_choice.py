"""M12: the evidence for the metric parameters of item 8 (Stage 1; design.md section 4.9, item 8;
owner, 2026-11-29). A computation, not a timing.

1. The n-gram order of the divergence. Over `REPEATS` repeats, each from its declared seeds, the
   Jensen–Shannon divergence in bits (`metrics.divergence.ngram_divergence`) of --sample-count
   rows of --sample-length characters to a reference of as many random non-overlapping windows
   of the test split (`experiments.sample_quality.reference_windows`), for each n of
   --ngram-orders, of:
   - "floor": a second set of test windows, disjoint from the reference (the floor's rule (b));
   - "held-out": random windows of the training split;
   - "markov-k": samples of the order-k Markov chain of the training split's (k + 1)-gram
     counts, for each k of --markov-orders (`markov_samples`).
   Per cell the mean and the standard deviation over the repeats, and per n the separation
   (held-out − markov-5) / the larger of their standard deviations.
2. The NCD with xz (LZMA2, level 9, dictionary 64 MiB, which exceeds len(xy) [Cebrian]): x the
   rows joined by "\\n", y the reference joined by "\\n" (`sample_quality.joined_pair`), for the
   same rows and repeats.
3. The judge's order: each order of --judge-orders built on the whole training split and scored
   by its BPC on the whole validation split (`metrics.ngram.score_order`), with its model's
   memory and its build time; the order chosen by `best_order`, as `choose_order` chooses.
4. The divergence floor's inputs (design.md section 4.5; owner, 2026-11-29), at the samples'
   size, over --floor-draws (at least 10) draws from declared seeds, at n = --floor-ngram-order
   and for the NCD: rule (a)'s `model_gap`, the gap measured from held-out text, the mean
   divergence of samples of the chosen judge model (`judge_samples`) to the reference windows
   minus the mean divergence of a disjoint set of test windows to them (both terms recorded);
   rule (b)'s `held_out_sd`, the standard deviation of that held-out divergence; with them
   `statistics.divergence_floor`, which refuses a negative gap (the floor is then recorded as
   null, with the refusal).

Each repeat, judge order and floor draw is a setting, written whole into metric_choice.json
(rewritten atomically after each); metric_choice.md is regenerated from it (`markdown`). The
record carries the code fingerprint of this module: a record of other code is refused, never
recomputed in place (owner, 2026-12-03); it is discarded first (`discard`), then made again.
"""

import argparse
import dataclasses
import math
import resource
from pathlib import Path

import numpy as np
import torch

from equipoise.experiments.sample_quality import joined_pair, reference_windows, texts
from equipoise.experiments.units import Deadline
from equipoise.metrics.compression import xz_compressor
from equipoise.metrics.divergence import ngram_divergence
from equipoise.metrics.ngram import OrderScore, best_order, build_ngram, codes, score_order
from equipoise.results import read_json, write_json
from equipoise.runtime.files import write_atomically
from equipoise.statistics.floors import divergence_floor
from equipoise.tasks.characters import Vocabulary
from equipoise.tasks.text8 import checked_splits
from tools.report_common import number
from tools.tool_fingerprint import tool_fingerprint
from tools.v11_budget.common import run_settings

RECORD, TABLE = "metric_choice.json", "metric_choice.md"
SEED = 20261129
"""The declared seed: repeat r draws its reference and floor windows from [SEED, r, 0], its
held-out windows from [SEED, r, 1] and the chain of order k from [SEED, r, 2, k]."""
REPEATS = 3
XZ_LEVEL, XZ_DICTIONARY = 9, 64 * 2**20
"""xz, LZMA2, level 9, a dictionary of 64 MiB."""
FLOOR, HELD_OUT = "floor", "held-out"
MINIMUM_FLOOR_DRAWS = 10
"""The fewest draws of the floor's rule (b) (owner, 2026-11-29)."""
FLOOR_METRICS = {"ngram_divergence": "js", "ncd": "ncd"}


def load_splits(directory: Path) -> tuple[Vocabulary, str, str, str, str]:
    """The checked text8 of `directory`: its vocabulary, its three splits and its SHA-256."""
    vocabulary, (train, validation, test), sha256 = checked_splits(directory, False)
    return vocabulary, train, validation, test, sha256


def encoded(text: str, vocabulary: Vocabulary) -> np.ndarray:
    """The indices of `text` (`Vocabulary.encode`) through a table of the 27 symbols, which is
    linear in memory where `encode` builds a list of every character."""
    table = np.full(256, -1, dtype=np.int64)
    for index, character in enumerate(vocabulary.characters):
        table[ord(character)] = index
    tokens = table[np.frombuffer(text.encode("ascii"), dtype=np.uint8)]
    if (tokens < 0).any():
        raise KeyError("a character outside the vocabulary")
    head = text[:1000]
    if not np.array_equal(tokens[: len(head)], vocabulary.encode(head).numpy()):
        raise AssertionError("the table disagrees with Vocabulary.encode")
    return tokens


@dataclasses.dataclass(frozen=True)
class Chain:
    """An order-k Markov chain: the training split's (k + 1)-gram codes, sorted, with the running
    sum of their counts, and the unigram counts for a context never followed."""

    order: int
    vocabulary: int
    keys: np.ndarray
    cumulative: np.ndarray
    unigram: np.ndarray


def fit_chain(tokens: np.ndarray, order: int, vocabulary: int) -> Chain:
    keys, counts = np.unique(codes(tokens, order + 1, vocabulary), return_counts=True)
    unigram = np.bincount(tokens, minlength=vocabulary)
    return Chain(order, vocabulary, keys, np.cumsum(counts), np.cumsum(unigram))


def markov_samples(
    chain: Chain, tokens: np.ndarray, count: int, length: int, generator: np.random.Generator
) -> np.ndarray:
    """`count` rows of `length` generated characters: each is drawn after a context of the
    first k characters of a random window of the training split, which is not part of the row
    (as a stage's prompt is not part of its sample); each next character from the chain's counts
    given the last k (maximum likelihood, no smoothing); a context the split never continues
    draws from the unigram counts."""
    k, v = chain.order, chain.vocabulary
    starts = generator.integers(0, len(tokens) - k + 1, count)
    rows = np.zeros((count, k + length), dtype=np.int64)
    rows[:, :k] = tokens[np.add.outer(starts, np.arange(k))]
    context = codes(rows[:, :k], k, v)[:, 0]
    before = np.concatenate(([0], chain.cumulative))
    for position in range(k, k + length):
        low = np.searchsorted(chain.keys, context * v, side="left")
        high = np.searchsorted(chain.keys, context * v + v, side="left")
        total = before[high] - before[low]
        draw = np.floor(generator.random(count) * np.maximum(total, 1)).astype(np.int64)
        index = np.searchsorted(chain.cumulative, before[low] + draw, side="right")
        followed = chain.keys[np.minimum(index, len(chain.keys) - 1)] % v
        unigram = np.searchsorted(
            chain.unigram, np.floor(generator.random(count) * chain.unigram[-1]), side="right"
        )
        rows[:, position] = np.where(total > 0, followed, unigram)
        context = (context * v + rows[:, position]) % v**k
    return rows[:, k:]


def judge_samples(
    model, tokens: np.ndarray, count: int, length: int, generator: np.random.Generator
) -> np.ndarray:
    """`count` rows of `length` generated characters from the n-gram model `model` (`NgramModel`)
    at temperature 1: each is drawn after a context of the first order − 1 characters of a random
    window of the training split, which is not part of the row (as a stage's prompt is not part
    of its sample); each next character from `model.probabilities` given the last order − 1, by
    the inverse of its cumulative distribution at one uniform draw."""
    k, v = model.order - 1, model.vocabulary
    starts = generator.integers(0, len(tokens) - k + 1, count)
    rows = np.zeros((count, k + length), dtype=np.int64)
    rows[:, :k] = tokens[np.add.outer(starts, np.arange(k))]
    symbols = np.tile(np.arange(v), count)
    for position in range(k, k + length):
        histories = np.repeat(rows[:, position - k : position], v, axis=0)
        cumulative = np.cumsum(model.probabilities(histories, symbols).reshape(count, v), axis=1)
        draw = generator.random(count) * cumulative[:, -1]
        rows[:, position] = np.minimum((cumulative < draw[:, None]).sum(axis=1), v - 1)
    return rows[:, k:]


def floor_draw(args, vocabulary: Vocabulary, tokens: dict, model, index: int) -> dict:
    """One draw of the floor's inputs: the divergence of two disjoint sets of test windows, and
    of samples of the judge model, to the reference windows of the draw."""
    count, length = args.sample_count, args.sample_length
    test = torch.from_numpy(tokens["test"])
    reference, floor = reference_windows(test, count, length, seed=[SEED, 3, index, 0], sets=2)
    generator = np.random.default_rng([SEED, 3, index, 1])
    samples = torch.from_numpy(judge_samples(model, tokens["train"], count, length, generator))
    compressor = xz_compressor(XZ_LEVEL, XZ_DICTIONARY)
    reference_texts = texts(reference, vocabulary)
    return {
        name: {
            "js": ngram_divergence(rows, reference, args.floor_ngram_order, len(vocabulary)).value,
            "ncd": joined_pair(texts(rows, vocabulary), reference_texts, compressor),
        }
        for name, rows in ((FLOOR, floor), ("model", samples))
    }


def floor_inputs(record: dict) -> dict | None:
    """Per sample metric, the two terms of rule (a)'s gap (the means over the draws of the
    model's and of the held-out windows' divergence to the reference) and the gap, their
    difference; rule (b)'s `held_out_sd` (the standard deviation over the draws of the held-out
    divergence); and the floor they give, null with the refusal where the gap is negative. None
    until every draw is recorded."""
    draws = [record["floor_values"][str(d)] for d in range(record["floor_draws"])
             if str(d) in record["floor_values"]]  # fmt: skip
    if len(draws) < record["floor_draws"]:
        return None
    found = {}
    for metric, key in FLOOR_METRICS.items():
        model = mean_sd([d["model"][key] for d in draws])[0]
        held_out, held_out_sd = mean_sd([d[FLOOR][key] for d in draws])
        entry = {
            "model_divergence": model,
            "held_out_divergence": held_out,
            "model_gap": model - held_out,
            "held_out_sd": held_out_sd,
            "refused": None,
        }
        try:
            entry["floor"] = divergence_floor(entry["model_gap"], held_out_sd)
        except ValueError as error:
            entry["floor"], entry["refused"] = None, str(error)
        found[metric] = entry
    return found


def repeat(args, vocabulary: Vocabulary, tokens: dict, chains, index: int) -> dict:
    """One repeat: the divergences and the NCD of every row set against its reference."""
    count, length = args.sample_count, args.sample_length
    test = torch.from_numpy(tokens["test"])
    reference, floor = reference_windows(test, count, length, seed=[SEED, index, 0], sets=2)
    (held_out,) = reference_windows(torch.from_numpy(tokens["train"]), count, length,
                                    seed=[SEED, index, 1])  # fmt: skip
    rows = {FLOOR: floor, HELD_OUT: held_out}
    for k in args.markov_orders:
        generator = np.random.default_rng([SEED, index, 2, k])
        rows[f"markov-{k}"] = torch.from_numpy(
            markov_samples(chains(k), tokens["train"], count, length, generator)
        )
    compressor = xz_compressor(XZ_LEVEL, XZ_DICTIONARY)
    size = len(vocabulary)
    reference_texts = texts(reference, vocabulary)
    return {
        "divergence": {
            name: {str(n): ngram_divergence(found, reference, n, size).value
                   for n in args.ngram_orders}
            for name, found in rows.items()
        },
        "ncd": {
            name: joined_pair(texts(found, vocabulary), reference_texts, compressor)
            for name, found in rows.items()
        },
    }  # fmt: skip


def run(args: argparse.Namespace) -> bool:
    out = args.output
    path = out / RECORD
    if args.floor_draws < MINIMUM_FLOOR_DRAWS:
        raise SystemExit(f"error: the floor's rule (b) takes at least {MINIMUM_FLOOR_DRAWS} draws")
    vocabulary, train, validation, test, sha256 = load_splits(args.data)
    fingerprint = tool_fingerprint(__name__)
    fields = {
        "command": list(args.argv), "code_fingerprint": fingerprint,
        "floor_draws": args.floor_draws, "floor_ngram_order": args.floor_ngram_order,
        "sample_length": args.sample_length, "sample_count": args.sample_count,
        "repeats": REPEATS, "seed": SEED, "ngram_orders": list(args.ngram_orders),
        "markov_orders": list(args.markov_orders), "judge_orders": list(args.judge_orders),
        "compressor": ["xz", XZ_LEVEL, XZ_DICTIONARY], "data_sha256": sha256,
        "characters": {"train": len(train), "validation": len(validation), "test": len(test)},
    }  # fmt: skip
    fresh = {**fields, "repeat_values": {}, "judge": {}, "judge_choice": None,
             "floor_values": {}, "floor_inputs": None}  # fmt: skip
    recorded = read_json(path) if path.exists() else fresh
    if recorded.get("code_fingerprint") != fingerprint:
        # Never recomputed in place (owner, 2026-12-03): a directory holds the records of one
        # code; the record of other code is discarded first (`discard`), then made again.
        raise SystemExit(f"error: {path} was written by other code; discard it first")
    changed = [k for k in fields if k != "command" and recorded[k] != fields[k]]
    if changed:
        raise SystemExit(f"error: {path} was written with other settings: {changed}")
    tokens = {"train": encoded(train, vocabulary), "test": encoded(test, vocabulary)}
    fitted: dict = {}

    def chains(k: int) -> Chain:
        if k not in fitted:
            fitted[k] = fit_chain(tokens["train"], k, len(vocabulary))
        return fitted[k]

    def write() -> None:
        scores = [OrderScore(**recorded["judge"][str(o)]["score"])
                  for o in args.judge_orders if str(o) in recorded["judge"]]  # fmt: skip
        recorded["judge_choice"] = (
            best_order(scores) if len(scores) == len(args.judge_orders) else None
        )
        recorded["floor_inputs"] = floor_inputs(recorded)
        write_json(path, recorded)
        text = markdown(recorded)
        write_atomically(out / TABLE, lambda file: file.write(text.encode()))

    def repeat_setting(index: int):
        def run_one() -> None:
            recorded["repeat_values"][str(index)] = repeat(args, vocabulary, tokens, chains, index)
            write()

        return f"repeat {index}", run_one

    def order_setting(order: int):
        def run_one() -> None:
            validation_tokens = encoded(validation, vocabulary)
            score = score_order(tokens["train"], validation_tokens, order, len(vocabulary))
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            recorded["judge"][str(order)] = {"score": dataclasses.asdict(score),
                                             "peak_rss_bytes": int(peak)}  # fmt: skip
            write()

        return f"order {order}", run_one

    built: dict = {}

    def judge_model():
        order = recorded["judge_choice"]
        if order not in built:
            built.clear()
            built[order] = build_ngram(tokens["train"], order, len(vocabulary))
        return built[order]

    def floor_setting(index: int):
        def run_one() -> None:
            if recorded["judge_choice"] is None:
                raise RuntimeError("the floor's draws need the judge's order, chosen first")
            values = floor_draw(args, vocabulary, tokens, judge_model(), index)
            recorded["floor_values"][str(index)] = values
            write()

        return f"floor {index}", run_one

    done = (
        {f"repeat {k}" for k in recorded["repeat_values"]}
        | {f"order {k}" for k in recorded["judge"]}
        | {f"floor {k}" for k in recorded["floor_values"]}
    )
    settings = [repeat_setting(i) for i in range(REPEATS)]
    settings += [order_setting(order) for order in args.judge_orders]
    settings += [floor_setting(i) for i in range(args.floor_draws)]
    complete = run_settings(settings, done, Deadline(args.max_hours))
    write()
    return complete


def mean_sd(values: list[float]) -> tuple[float, float | None]:
    mean = math.fsum(values) / len(values)
    if len(values) < 2:
        return mean, None
    return mean, math.sqrt(math.fsum((x - mean) ** 2 for x in values) / (len(values) - 1))


def cell(values: list[float]) -> str:
    mean, sd = mean_sd(values)
    return number(mean, "metric") + ("" if sd is None else f" ± {number(sd, 'metric')}")


def markdown(record: dict) -> str:
    """metric_choice.md from metric_choice.json."""
    repeats = [record["repeat_values"][k] for k in sorted(record["repeat_values"], key=int)]
    names = [FLOOR, HELD_OUT, *(f"markov-{k}" for k in record["markov_orders"])]
    orders = [str(n) for n in record["ngram_orders"]]
    lines = [
        "# M12: the metric parameters of item 8 (design.md section 4.9)",
        "",
        f"Written by `python -m tools.v11_budget {' '.join(record['command'])}`: "
        f"{record['sample_count']} rows of {record['sample_length']} characters, "
        f"{len(repeats)} of {record['repeats']} repeats (seed {record['seed']}), the reference "
        "random non-overlapping windows of the test split; mean ± standard deviation over the "
        "repeats.",
        "",
        "## Jensen–Shannon divergence (bits) to the reference, by n",
        "",
        "| rows | " + " | ".join(f"n = {n}" for n in orders) + " |",
        "|---|" + "---|" * len(orders),
    ]
    for name in names:
        lines.append(f"| {name} | " + " | ".join(
            cell([r["divergence"][name][n] for r in repeats]) if repeats else "—" for n in orders
        ) + " |")  # fmt: skip
    if repeats and "markov-5" in names:
        separation = []
        for n in orders:
            held = mean_sd([r["divergence"][HELD_OUT][n] for r in repeats])
            chain = mean_sd([r["divergence"]["markov-5"][n] for r in repeats])
            spread = (
                max(s for s in (held[1], chain[1]) if s is not None) if len(repeats) > 1 else None
            )
            separation.append(
                number(None if not spread else (held[0] - chain[0]) / spread, "metric")
            )
        lines.append("| separation (held-out − markov-5) / larger SD | " + " | ".join(separation)
                     + " |")  # fmt: skip
    lines += ["", "## NCD (xz, LZMA2, level 9, dictionary 64 MiB) to the reference", "",
              "| rows | NCD |", "|---|---|"]  # fmt: skip
    for name in names:
        lines.append(f"| {name} | {cell([r['ncd'][name] for r in repeats]) if repeats else '—'} |")
    lines += ["", "## The judge's order: BPC on the whole validation split", "",
              "| order | validation BPC | gain over the order below | model memory (MiB) | "
              "build (s) | BPC (s) |", "|---|---|---|---|---|---|"]  # fmt: skip
    previous = None
    for order in record["judge_orders"]:
        found = record["judge"].get(str(order))
        if found is None:
            lines.append(f"| {order} | — | — | — | — | — |")
            continue
        score = found["score"]
        gain = None if previous is None else previous - score["validation_bpc"]
        lines.append(
            f"| {order} | {number(score['validation_bpc'], 'metric')} | {number(gain, 'metric')} | "
            f"{score['nbytes'] / 2**20:.1f} | {score['build_seconds']:.1f} | "
            f"{score['bpc_seconds']:.1f} |"
        )
        previous = score["validation_bpc"]
    lines += ["", f"Chosen order (`best_order`): {record['judge_choice']}.", ""]
    lines += [
        "## The divergence floor's inputs (design.md section 4.5)",
        "",
        f"Over {len(record['floor_values'])} of {record['floor_draws']} disjoint draws of "
        f"{record['sample_count']} × {record['sample_length']}, the n-gram divergence at n = "
        f"{record['floor_ngram_order']} and the NCD. Rule (a): `model_gap`, the mean divergence of "
        f"samples of the judge model (order {record['judge_choice']}) to the reference minus that "
        "of a disjoint set of test windows; rule (b): `held_out_sd`, the standard deviation of the "
        "latter; the floor, the larger of 10% of (a) and twice (b).",
        "",
        "| metric | held-out divergence (mean ± SD) | model divergence (mean ± SD) | model_gap | "
        "held_out_sd | floor |",
        "|---|---|---|---|---|---|",
    ]
    draws = [record["floor_values"][k] for k in sorted(record["floor_values"], key=int)]
    inputs = record["floor_inputs"] or {}
    for metric, key in FLOOR_METRICS.items():
        given = inputs.get(metric)
        lines.append(
            f"| {metric} | {cell([d[FLOOR][key] for d in draws]) if draws else '—'} | "
            f"{cell([d['model'][key] for d in draws]) if draws else '—'} | "
            f"{number(given and given['model_gap'], 'metric')} | "
            f"{number(given and given['held_out_sd'], 'metric')} | "
            f"{number(given and given['floor'], 'metric')}"
            + (f" (refused: {given['refused']})" if given and given["refused"] else "")
            + " |"
        )
    lines.append("")
    return "\n".join(lines)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sample-length", type=int, default=256)
    parser.add_argument("--sample-count", type=int, default=5000)
    parser.add_argument("--ngram-orders", type=int, nargs="+", default=list(range(3, 10)))
    parser.add_argument("--markov-orders", type=int, nargs="+", default=[2, 3, 4, 5])
    parser.add_argument("--judge-orders", type=int, nargs="+", default=list(range(2, 12)))
    parser.add_argument("--floor-draws", type=int, default=MINIMUM_FLOOR_DRAWS)
    parser.add_argument("--floor-ngram-order", type=int, default=8, help="item 8's n")
    parser.add_argument("--data", type=Path, default=Path("data/text8"))
