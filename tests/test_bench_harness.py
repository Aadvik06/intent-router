"""M3 harness tests: batching, warm-up, iteration rules, statistics and result layout.

A fake clock and a fake backend make every timing exact: each backend call moves the clock
forward by a known number of nanoseconds. No model, GPU or sleeping is needed, so these
tests run anywhere (including CI) in well under a second.
"""

from __future__ import annotations

import numpy as np
import pytest

from intent_router.backends.base import Backend
from intent_router.bench.harness import (
    BenchSettings,
    accuracy_pass,
    combine_repeats,
    make_batches,
    percentile_grid,
    run_benchmark,
    summarize,
    time_calls,
    token_counts,
)
from intent_router.config import load_bench_config
from intent_router.stats import median

MS = 1_000_000  # nanoseconds in a millisecond


class FakeClock:
    def __init__(self) -> None:
        self.now = 0

    def __call__(self) -> int:
        return self.now

    def advance(self, ns: int) -> None:
        self.now += ns


class FakeBackend(Backend):
    """run() 'takes' run_ns, prepare() 'takes' prepare_ns. Text 'label-k' gets logits argmax k."""

    name = "fake"
    precision = "fp32"

    def __init__(self, clock: FakeClock, run_ns: int = 2 * MS, prepare_ns: int = MS) -> None:
        self.clock, self.run_ns, self.prepare_ns = clock, run_ns, prepare_ns
        self.loaded = False
        self.run_calls = self.prepare_calls = 0

    def load(self) -> None:
        self.loaded = True
        self.clock.advance(500 * MS)

    def prepare(self, texts):
        self.prepare_calls += 1
        self.clock.advance(self.prepare_ns)
        return list(texts)

    def run(self, inputs):
        self.run_calls += 1
        self.clock.advance(self.run_ns)
        logits = np.zeros((len(inputs), 3))
        for row, text in enumerate(inputs):
            logits[row, int(text.split("-")[1])] = 1.0
        return logits


TEXTS = [f"label-{i % 3}" for i in range(100)]
SMALL = BenchSettings(
    batch_sizes=(1, 4), warmup=3, min_iterations=10, min_seconds=0.0, repeats=3,
    shuffle_seed=0, threads=1,
)  # fmt: skip


# --- inputs ---------------------------------------------------------------------------


def test_batches_are_fixed_by_the_seed():
    assert make_batches(TEXTS, 8, seed=42) == make_batches(TEXTS, 8, seed=42)
    assert make_batches(TEXTS, 8, seed=42) != make_batches(TEXTS, 8, seed=7)


def test_batches_are_full_and_never_repeat_a_message():
    texts = [f"m{i}" for i in range(100)]
    batches = make_batches(texts, 32, seed=0)
    assert len(batches) == 3  # 100 // 32; the partial batch of 4 is dropped
    assert all(len(b) == 32 for b in batches)
    flat = [t for b in batches for t in b]
    assert len(set(flat)) == len(flat) == 96


def test_too_few_messages_for_a_batch():
    with pytest.raises(ValueError):
        make_batches(["only one"], 8, seed=0)


# --- timing ---------------------------------------------------------------------------


def test_warmup_calls_are_not_timed():
    clock = FakeClock()
    calls = []
    times = time_calls(lambda x: (calls.append(x), clock.advance(MS)), list(range(5)),
                       warmup=4, min_iterations=6, min_seconds=0.0, clock=clock)  # fmt: skip
    assert len(times) == 6
    assert len(calls) == 4 + 6
    # Timed calls restart from the first item, so every backend times the same inputs.
    assert calls[4:] == [0, 1, 2, 3, 4, 0]


def test_min_iterations_and_min_seconds_both_apply():
    clock = FakeClock()
    step = lambda _: clock.advance(MS)  # noqa: E731  (each call takes exactly 1 ms)
    # Fast calls: the 50 ms minimum is what stops the loop (50 calls, not 10).
    assert len(time_calls(step, [0], 0, 10, 0.05, clock)) == 50
    # Plenty of time already: the 200-call minimum is what stops it.
    assert len(time_calls(step, [0], 0, 200, 0.05, clock)) == 200


def test_each_call_time_is_measured_exactly():
    clock = FakeClock()
    times = time_calls(lambda _: clock.advance(3 * MS), [0], 0, 5, 0.0, clock)
    assert times == [3 * MS] * 5


# --- statistics -----------------------------------------------------------------------


def test_summarize_latency_and_throughput():
    stats = summarize([2 * MS] * 10, batch_size=8)
    assert stats["p50"] == stats["p95"] == stats["p99"] == 2.0
    assert stats["calls"] == 10
    # 8 messages every 2 ms = 4,000 messages per second.
    assert stats["throughput_msgs_per_s"] == pytest.approx(4000.0)


def test_reported_numbers_are_the_median_over_repeats():
    repeats = [
        {"p50": 1.0, "p95": 5.0, "p99": 9.0, "throughput_msgs_per_s": 100.0},
        {"p50": 3.0, "p95": 4.0, "p99": 8.0, "throughput_msgs_per_s": 300.0},
        {"p50": 2.0, "p95": 6.0, "p99": 7.0, "throughput_msgs_per_s": 200.0},
    ]
    assert combine_repeats(repeats) == {
        "p50": 2.0, "p95": 5.0, "p99": 8.0, "throughput_msgs_per_s": 200.0,
    }  # fmt: skip


def test_median():
    assert median([3, 1, 2]) == 2
    assert median([4, 1, 3, 2]) == 2.5


# --- whole run ------------------------------------------------------------------------


def test_run_benchmark_separates_model_only_from_end_to_end():
    clock = FakeClock()
    backend = FakeBackend(clock, run_ns=2 * MS, prepare_ns=1 * MS)
    result = run_benchmark(backend, TEXTS, SMALL, clock=clock, log=lambda _: None)

    assert backend.loaded
    assert result["load_seconds"] == pytest.approx(0.5)
    assert set(result["latency_ms"]) == {"1", "4"}
    # Model only = run() alone; end to end = prepare() + run().
    assert result["latency_ms"]["4"]["p50"] == pytest.approx(2.0)
    assert result["end_to_end"]["latency_ms"]["4"]["p50"] == pytest.approx(3.0)
    assert result["throughput_msgs_per_s"]["4"] == pytest.approx(4 / 0.002)
    # Every repeat's raw per-call times are kept.
    assert len(result["raw"]["model_only"]["1"]) == SMALL.repeats
    grid = result["raw"]["model_only"]["1"][0]["percentiles_ms"]
    assert len(grid) == 101 and set(grid) == {2.0}


def test_percentile_grid_spans_fastest_to_slowest():
    times = [i * MS for i in range(1, 201)]  # 1 ms .. 200 ms
    grid = percentile_grid(times)
    assert len(grid) == 101
    assert grid[0] == 1.0 and grid[100] == 200.0  # p0 = fastest, p100 = slowest
    assert grid[50] == 100.0 and grid[95] == 190.0
    assert grid == sorted(grid)


def test_probe_is_called_after_each_batch_size():
    clock = FakeClock()
    readings = iter(["after 1", "after 4"])
    result = run_benchmark(
        FakeBackend(clock), TEXTS, SMALL, clock=clock, log=lambda _: None,
        probe=lambda: next(readings),
    )  # fmt: skip
    assert result["probes"] == {"1": "after 1", "4": "after 4"}


def test_settings_from_bench_toml():
    cfg = load_bench_config()
    settings = BenchSettings.from_config(cfg)
    assert settings.batch_sizes == (1, 8, 32)
    assert settings.warmup >= 20 and settings.min_iterations >= 200 and settings.repeats >= 3
    assert BenchSettings.from_config(cfg, repeats=1).repeats == 1


# --- accuracy -------------------------------------------------------------------------


def test_accuracy_pass_keeps_message_order():
    backend = FakeBackend(FakeClock())
    labels = [i % 3 for i in range(len(TEXTS))]
    metrics, logits = accuracy_pass(backend, TEXTS, labels, batch_size=32)
    assert metrics["accuracy"] == 1.0
    assert metrics["num_messages"] == len(TEXTS)
    assert logits.shape == (len(TEXTS), 3)
    assert list(logits.argmax(axis=1)) == labels


def test_token_counts_read_the_attention_mask():
    prepared = [
        {"attention_mask": np.array([[1, 1, 1, 0], [1, 1, 1, 1]])},  # 7 real of 8
        {"attention_mask": np.array([[1, 1], [1, 0]])},  # 3 real of 4
    ]
    counts = token_counts(prepared)
    assert counts == {
        "real_per_batch": 5.0,
        "padded_per_batch": 6.0,
        "mean_padded_length": 3.0,
        "padded_over_real": 1.2,
    }
    assert token_counts([["text-0"]]) is None  # the fake backend has no attention mask
