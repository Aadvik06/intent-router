# Benchmarking rules

Every speed or accuracy number in this repo must follow these rules. If a run breaks a rule, either fix the run or say so next to the number.

## What we measure

- **Latency**, per call to `predict()`: p50, p95, p99 in milliseconds, for batch sizes **1, 8 and 32**.
- **Throughput**: messages per second at each batch size.
- **Accuracy and macro-F1** on the official test set (3,080 messages).
- **Model file size** on disk (MB).
- **Server metrics** (M7): requests/second and p50/p95/p99 end-to-end latency at several concurrency levels.

Be explicit about what is timed: **tokenization included or not**. Report "model only" as the main number and "end-to-end (tokenize + model)" as a second number.

## Inputs

- Use **real test-set messages**, not random tokens.
- Batches are built from a fixed, seeded shuffle of the test set, so every backend sees the same inputs in the same order.
- Default padding: dynamic (to the longest message in the batch). The fixed-length-128 comparison is a separate, labelled experiment.

## Procedure

1. Load the model once (load time is reported separately, not in latency).
2. **Warm-up**: at least 20 calls, discarded.
3. **Timed runs**: at least 200 calls per batch size (or at least 10 seconds, whichever is longer). Use `time.perf_counter_ns()` in Python and `std::chrono::steady_clock` in C++.
4. For GPU runs, synchronize before stopping the timer (`torch.cuda.synchronize()`; ONNX Runtime returns after the outputs are ready).
5. **Repeat the whole run 3 times** and report the median of the three p50s (and p95s). Keep all raw numbers in the JSON.

## Environment control

- **Threads:** fix the thread count and record it (for example 4 threads on the M1; set `intra_op_num_threads` for ONNX Runtime, `torch.set_num_threads` for PyTorch, and the matching setting for OpenVINO). Compare backends at the same thread count.
- **M1:** plugged in to power, other heavy apps closed, Low Power Mode off.
- **RTX 4050 laptop:** plugged in, best-performance power mode, note the GPU clock/temperature if possible (laptop GPUs slow down when hot). Let the GPU cool between long runs.
- Never publish timings from CI runners or Colab CPU.

## Parity tolerances

A backend counts as correct only if, on the full test set:

- **FP32 backends** (ONNX Runtime, OpenVINO, C++): predicted labels match PyTorch on **100%** of messages, and the max absolute logit difference is small (target below 1e-3; record the actual value).
- **FP16 / INT8 backends:** label agreement with PyTorch FP32 of at least **99%** (record the actual value), and the accuracy change vs FP32 is reported.
- **C++ tokenizer:** token IDs match the Python tokenizer **exactly** on every test message.

## Result file format

Every run writes one JSON file to `benchmarks/results/`, named `<date>_<machine>_<backend>_<precision>.json`, containing at least:

```json
{
  "date": "YYYY-MM-DD",
  "git_commit": "abc1234",
  "machine": "Apple M1 MacBook Air | RTX 4050 Laptop (WSL2)",
  "os": "...",
  "backend": "onnxruntime",
  "precision": "int8",
  "versions": {"python": "...", "onnxruntime": "...", "torch": "..."},
  "settings": {"threads": 4, "batch_sizes": [1, 8, 32], "warmup": 20, "iterations": 200, "padding": "dynamic", "includes_tokenization": false},
  "model_size_mb": 0.0,
  "accuracy": 0.0,
  "macro_f1": 0.0,
  "latency_ms": {"1": {"p50": 0.0, "p95": 0.0, "p99": 0.0}},
  "throughput_msgs_per_s": {"1": 0.0},
  "raw": {}
}
```

The README table is generated from these files by a script, never typed by hand.

## Reporting

- Always name the hardware next to a number.
- Report speedups relative to PyTorch FP32 on the **same machine**.
- If a result is surprising (for example INT8 slower than FP32 on the M1), keep it and add a one-line explanation.
