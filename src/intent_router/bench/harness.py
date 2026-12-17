"""The timing procedure every backend goes through (docs/BENCHMARKING.md, D-17).

For each batch size, and each of `repeats` repeats:
  1. warm-up calls, thrown away;
  2. timed calls, until at least `min_iterations` calls AND `min_seconds` have passed;
  3. once for `run()` only ("model only", the main number) and once for `predict()`
     (tokenize + model, "end to end").
Reported p50/p95/p99 and throughput are the median over the repeats. The "raw" part keeps,
for every repeat, the latency at each whole percentile p0..p100 (D-18): the full shape of
the distribution, at a fraction of the size of every single call time.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from intent_router.backends.base import Backend
from intent_router.stats import median, percentile

Clock = Callable[[], int]  # returns nanoseconds


@dataclass(frozen=True)
class BenchSettings:
    batch_sizes: tuple[int, ...]
    warmup: int
    min_iterations: int
    min_seconds: float
    repeats: int
    shuffle_seed: int
    threads: int

    @classmethod
    def from_config(cls, cfg: dict[str, Any], **overrides: Any) -> BenchSettings:
        """Build from benchmarks/bench.toml values; `overrides` replace single fields."""
        values = {**cfg, **overrides}
        values["batch_sizes"] = tuple(values["batch_sizes"])
        return cls(**{name: values[name] for name in cls.__dataclass_fields__})

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["batch_sizes"] = list(self.batch_sizes)
        return out


# --------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------


def make_batches(texts: Sequence[str], batch_size: int, seed: int) -> list[list[str]]:
    """Split the messages into full batches, in one fixed, seeded shuffled order.

    The order depends only on the seed and the message list, so every backend gets exactly
    the same batches. The last partial batch is dropped, so every call has `batch_size`
    messages and throughput is comparable.
    """
    order = list(range(len(texts)))
    random.Random(seed).shuffle(order)
    n_full = len(order) // batch_size
    if n_full == 0:
        raise ValueError(f"need at least {batch_size} messages for batch size {batch_size}")
    return [[texts[i] for i in order[b * batch_size : (b + 1) * batch_size]] for b in range(n_full)]


# --------------------------------------------------------------------------------------
# Timing
# --------------------------------------------------------------------------------------


def time_calls(
    fn: Callable[[Any], Any],
    items: Sequence[Any],
    warmup: int,
    min_iterations: int,
    min_seconds: float,
    clock: Clock = time.perf_counter_ns,
) -> list[int]:
    """Call `fn` on the items in order (wrapping around), and return each call's time in ns.

    Warm-up calls run first and are not returned. Timed calls then start again from the
    first item, so every backend's timed calls see the same inputs in the same order.
    """
    n = len(items)
    for i in range(warmup):
        fn(items[i % n])

    times: list[int] = []
    min_ns = min_seconds * 1e9
    start = clock()
    i = 0
    while len(times) < min_iterations or clock() - start < min_ns:
        item = items[i % n]
        t0 = clock()
        fn(item)
        times.append(clock() - t0)
        i += 1
    return times


def summarize(times_ns: Sequence[int], batch_size: int) -> dict[str, float]:
    """Latency percentiles (ms) and throughput (messages per second) for one timed run."""
    ms = [t / 1e6 for t in times_ns]
    total_s = sum(times_ns) / 1e9
    return {
        "calls": len(ms),
        "p50": percentile(ms, 50),
        "p95": percentile(ms, 95),
        "p99": percentile(ms, 99),
        "mean": sum(ms) / len(ms),
        "throughput_msgs_per_s": batch_size * len(ms) / total_s,
    }


def percentile_grid(times_ns: Sequence[int]) -> list[float]:
    """Latency (ms) at p0, p1, ..., p100: p0 is the fastest call, p100 the slowest (D-18)."""
    ms = [t / 1e6 for t in times_ns]
    return [round(percentile(ms, p), 4) for p in range(101)]


def combine_repeats(repeats: list[dict[str, float]]) -> dict[str, float]:
    """The reported numbers: the median, over repeats, of each repeat's p50/p95/p99/throughput."""
    return {key: median([r[key] for r in repeats]) for key in ("p50", "p95", "p99")} | {
        "throughput_msgs_per_s": median([r["throughput_msgs_per_s"] for r in repeats])
    }


def run_benchmark(
    backend: Backend,
    texts: Sequence[str],
    settings: BenchSettings,
    clock: Clock = time.perf_counter_ns,
    log: Callable[[str], None] = print,
    probe: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Load the backend, then time it at every batch size. Returns the results-file fields.

    `probe`, if given, is called after each batch size (for example to read GPU temperature
    and clock), and its answers are returned under "probes".
    """
    t0 = clock()
    backend.load()
    load_seconds = (clock() - t0) / 1e9
    log(f"loaded {backend.name} {backend.precision} in {load_seconds:.2f} s")

    modes = ("model_only", "end_to_end")
    raw: dict[str, dict[str, list]] = {mode: {} for mode in modes}
    reported: dict[str, dict[str, dict]] = {mode: {} for mode in modes}
    probes: dict[str, Any] = {}
    tokens: dict[str, Any] = {}

    for batch_size in settings.batch_sizes:
        batches = make_batches(texts, batch_size, settings.shuffle_seed)
        # Tokenize once up front, so the model-only timing contains no tokenization at all.
        prepared = [backend.prepare(batch) for batch in batches]
        tokens[str(batch_size)] = token_counts(prepared)
        runs = {mode: [] for mode in modes}
        for repeat in range(1, settings.repeats + 1):
            for mode, fn, items in (
                ("model_only", backend.run, prepared),
                ("end_to_end", backend.predict, batches),
            ):
                times = time_calls(
                    fn, items, settings.warmup, settings.min_iterations, settings.min_seconds,
                    clock,
                )  # fmt: skip
                stats = summarize(times, batch_size)
                runs[mode].append({**stats, "percentiles_ms": percentile_grid(times)})
                log(
                    f"  batch {batch_size:>2}  repeat {repeat}  {mode:<10}  "
                    f"p50 {stats['p50']:8.3f} ms  p95 {stats['p95']:8.3f} ms  "
                    f"{stats['throughput_msgs_per_s']:9.1f} msgs/s  ({stats['calls']} calls)"
                )
        for mode in modes:
            raw[mode][str(batch_size)] = runs[mode]
            reported[mode][str(batch_size)] = combine_repeats(runs[mode])
        if probe is not None:
            probes[str(batch_size)] = probe()

    def tables(mode: str) -> dict[str, dict]:
        rows = reported[mode]
        return {
            "latency_ms": {bs: {k: r[k] for k in ("p50", "p95", "p99")} for bs, r in rows.items()},
            "throughput_msgs_per_s": {bs: r["throughput_msgs_per_s"] for bs, r in rows.items()},
        }

    return {
        "load_seconds": load_seconds,
        **tables("model_only"),  # the main numbers, as in docs/BENCHMARKING.md
        "end_to_end": tables("end_to_end"),
        # Real vs padded tokens per batch size: the work the model actually did.
        "tokens": tokens,
        "raw": raw,
        "probes": probes,
    }


def token_counts(prepared: Sequence[Any]) -> dict[str, float] | None:
    """Real vs padded tokens per batch, averaged over the batches of one batch size.

    Each batch is padded to its longest message, so bigger batches compute more padding.
    Read from the attention mask the model actually receives (1 = real token, 0 = padding).
    Returns None for inputs without an attention mask (for example the test fake backend).
    """
    if not prepared or not isinstance(prepared[0], dict) or "attention_mask" not in prepared[0]:
        return None
    real = [int(item["attention_mask"].sum()) for item in prepared]
    shapes = [tuple(item["attention_mask"].shape) for item in prepared]
    padded = [rows * length for rows, length in shapes]
    real_mean = sum(real) / len(real)
    padded_mean = sum(padded) / len(padded)
    return {
        "real_per_batch": round(real_mean, 1),
        "padded_per_batch": round(padded_mean, 1),
        "mean_padded_length": round(sum(length for _, length in shapes) / len(shapes), 1),
        "padded_over_real": round(padded_mean / real_mean, 3),
    }


# --------------------------------------------------------------------------------------
# Accuracy
# --------------------------------------------------------------------------------------


def accuracy_pass(
    backend: Backend, texts: Sequence[str], labels: Sequence[int], batch_size: int = 32
) -> tuple[dict[str, float], np.ndarray]:
    """Predict every message once (in order, not timed). Returns metrics and all logits.

    The logits are returned so parity checks (M4) can compare backends message by message.
    """
    logits = np.concatenate(
        [backend.predict(list(texts[i : i + batch_size])) for i in range(0, len(texts), batch_size)]
    )
    preds = logits.argmax(axis=1)
    metrics = {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
        "num_messages": len(labels),
    }
    return metrics, logits
