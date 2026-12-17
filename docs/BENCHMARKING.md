# Benchmarking rules

Every speed or accuracy number in this repo must follow these rules. If a run breaks a rule, either fix the run or say so next to the number.

## What we measure

- **Latency**, per call to `predict()`: p50, p95, p99 in milliseconds, for batch sizes **1, 8 and 32**.
- **Throughput**: messages per second at each batch size.
- **Accuracy and macro-F1** on the official test set (3,080 messages).
- **Model size** in MiB (1 MiB = 1,048,576 bytes): the size of the weights as run (`model_size_mib`). For PyTorch FP16 that is half the FP32 checkpoint file, because the weights are converted when loaded; for ONNX files it is the file size; for TensorRT it is the size of the built engine.
- **Server metrics** (M7): requests/second and p50/p95/p99 end-to-end latency at several concurrency levels. Record whether the server ran natively or in Docker (`"run_mode"`); Docker on macOS runs inside a Linux VM, so the two are not comparable.

Be explicit about what is timed: **tokenization included or not**. Report "model only" as the main number and "end-to-end (tokenize + model)" as a second number.

## Inputs

- Use **real test-set messages**, not random tokens.
- Batches are built from a fixed, seeded shuffle of the test set, so every backend sees the same inputs in the same order.
- Default padding: dynamic (to the longest message in the batch). The fixed-length-128 comparison is a separate, labelled experiment.
- Every benchmark file records the real and padded tokens per batch for each batch size (`tokens`), read from the attention mask the model receives. Bigger batches carry more padding, so throughput across batch sizes is read together with these counts.

## Procedure

1. Load the model once (load time is reported separately, not in latency).
2. **Warm-up**: at least 20 calls, discarded.
3. **Timed runs**: at least 200 calls per batch size (or at least 10 seconds, whichever is longer). Use `time.perf_counter_ns()` in Python and `std::chrono::steady_clock` in C++.
4. For GPU runs, synchronize before stopping the timer (`torch.cuda.synchronize()`; ONNX Runtime returns after the outputs are ready).
5. **Repeat the whole run 3 times** and report the median of the three p50s (and p95s). Keep the raw distribution of every repeat in the JSON: the latency at each whole percentile p0, p1, ..., p100, plus call count and mean (D-18). Every reported number can be recomputed from it.
6. For GPU runs, record the GPU temperature, clock and power before timing and after each batch size (`gpu_state`), so slowdowns from heat are visible.

## Environment control

- **Threads:** fix the thread count and record it (for example 4 threads on the M1; set `intra_op_num_threads` for ONNX Runtime, `torch.set_num_threads` for PyTorch, and the matching setting for OpenVINO). Compare backends at the same thread count.
- **Matrix-maths library:** PyTorch results record the BLAS library PyTorch was built with (`settings.blas`: `accelerate` on macOS, `mkl` on x86 Linux). It largely decides CPU speed at large batch sizes.
- **M1:** plugged in to power, other heavy apps closed, Low Power Mode off. The MacBook Air has no fan and slows down when hot: let it cool for a few minutes between runs, and check that the three repeats' p50s do not climb steadily (`raw`).
- **RTX 4050 laptop:** plugged in, best-performance power mode, note the GPU clock/temperature if possible (laptop GPUs slow down when hot). Let the GPU cool between long runs.
- Never publish timings from CI runners or Colab CPU.

## Precision settings

- **PyTorch FP16:** record the method in `settings.fp16_method`: `"half"` (`model.half()`, everything FP16) or `"autocast"` (`torch.autocast`, some ops kept in FP32).
- **OpenVINO FP32:** set the inference precision hint to FP32 explicitly and record it in `settings.inference_precision`. The ARM CPU plugin may default to FP16, which would make an "FP32" run not actually FP32. Check the default for the installed version.
- **ONNX Runtime FP16:** record how the `.onnx` file was converted to FP16 (tool and options): `settings.fp16_conversion`, copied from `fp16_info.json`.
- **TensorRT:** the engine is built at load time, outside the timed calls, for a fixed shape profile, so it is never rebuilt during timing; record the TensorRT version, all provider options and whether a cached engine was used (`settings.tensorrt_options`, `engine_cache_existed`). If TensorRT cannot load, ONNX Runtime silently falls back to CUDA or the CPU: the backend refuses to run unless TensorRT is the first provider in use.
- **No TF32 in FP32 GPU runs:** PyTorch and the ONNX Runtime CUDA provider must run FP32 matrix maths in true FP32. The CUDA provider enables TF32 by default (`use_tf32`); the backend turns it off and records `settings.tf32`. With TF32 on, FP32 logits differed from PyTorch by up to 8.15e-3 on the RTX 4050 (parity limit 1e-3).

## Parity tolerances

A backend counts as correct only if, on the full test set:

- **FP32 backends** (ONNX Runtime, OpenVINO, C++): predicted labels match PyTorch on **100%** of messages, and the max absolute logit difference is small (target below 1e-3; record the actual value).
- **FP16 / INT8 backends:** label agreement with PyTorch FP32 of at least **99%** (record the actual value), and the accuracy change vs FP32 is reported.
- **C++ tokenizer:** token IDs match the Python tokenizer **exactly** on every test message.

A backend that fails parity may still be timed, but its README row is marked **FAIL** in the Parity column and it is never described as working (for example dynamic INT8, D-7).

Every benchmark results file records this check in a `parity` section (D-19): label agreement, number of disagreements, max and mean absolute logit difference, the rule applied, and whether it passed. The reference is PyTorch FP32 on the CPU over the full test set, made once by `python -m intent_router.reference` and stored in `models/reference/` (git-ignored); its SHA-256 is recorded in each results file.

In CI, the PyTorch reference is the committed reference logits in `tests/fixtures/` (fixed seeded test subset), not a live PyTorch run (D-13). The rules above still apply, on that subset.

## Result file format

Every run writes one JSON file to `benchmarks/results/`, named `<date>_<time>_<machine>_<experiment>_<backend>_<precision>.json` (D-12), for example `2026-12-15_1432_m1_benchmark_onnxruntime_int8.json`.

- `machine`: a short tag, `m1` or `rtx4050`.
- `experiment`: `data` (M1 data report), `training` (M2 metrics), `benchmark` (harness runs), `sweep` (M5 length/padding experiments), `loadtest` (M7).
- Runs with no model (such as the data report) put the tool used in the backend slot and `na` as precision, for example `_data_tokenizer_na.json`.

Each file contains at least the fields below. Training and load-test files keep the shared fields (date, commit, machine, versions, settings) and add their own results in place of the latency fields.

```json
{
  "date": "YYYY-MM-DD",
  "time": "HH:MM",
  "experiment": "benchmark",
  "git_commit": "abc1234",
  "machine": "Apple M1 MacBook Air | RTX 4050 Laptop (WSL2)",
  "os": "...",
  "run_mode": "native",
  "backend": "onnxruntime",
  "precision": "int8",
  "versions": {"python": "...", "onnxruntime": "...", "torch": "..."},
  "settings": {"threads": 4, "batch_sizes": [1, 8, 32], "warmup": 20, "iterations": 200, "padding": "dynamic", "includes_tokenization": false},
  "model_size_mib": 0.0,
  "accuracy": 0.0,
  "macro_f1": 0.0,
  "load_seconds": 0.0,
  "latency_ms": {"1": {"p50": 0.0, "p95": 0.0, "p99": 0.0}},
  "throughput_msgs_per_s": {"1": 0.0},
  "end_to_end": {"latency_ms": {}, "throughput_msgs_per_s": {}},
  "gpu_state": {"before": {}, "after_batch_size": {"1": {}}},
  "tokens": {"32": {"real_per_batch": 0.0, "padded_per_batch": 0.0, "mean_padded_length": 0.0, "padded_over_real": 0.0}},
  "raw": {"model_only": {"1": [{"calls": 0, "mean": 0.0, "percentiles_ms": ["p0", "...", "p100"]}]}, "end_to_end": {}}
}
```

The README table is generated from these files by `python -m intent_router.bench.table`, never typed by hand. It uses the newest file for each machine, backend and precision.

## Reporting

- Always name the hardware next to a number.
- Report speedups relative to PyTorch FP32 on the **same machine**.
- If a result is surprising (for example INT8 slower than FP32 on the M1), keep it and add a one-line explanation.
