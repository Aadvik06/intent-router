# Plan

Work one milestone at a time, in order. Each milestone ends with a **definition of done (DoD)**. Tick the box only when the DoD is met and the owner agrees.

Rough timeline: about 3 weeks part-time. Week 1 = M0 to M4, week 2 = M5 to M6, week 3 = M7 to M9.

---

## [x] M0. Repo setup (docs only)

Write the docs, folder layout, `.gitignore`, license. No code.

**DoD:** `README.md`, `CLAUDE.md`, everything in `docs/`, folder READMEs, `.gitignore`, `LICENSE` exist; the owner has read them and committed.

## [x] M1. Environment and data

- `pyproject.toml` with the first dependencies (torch, transformers, datasets, scikit-learn, ruff, pytest). Pin versions after installing.
- A data module in `src/intent_router/` that loads Banking77 from the Hugging Face Hub, makes a **fixed, seeded 90/10 train/validation split** of the official train set, and leaves the official test set untouched.
- Save the label list (77 names, in a fixed order) to `src/intent_router/labels.json`. It is committed (not in the git-ignored `data/`), because every later component reads it: Python, the C++ client, the server and CI (D-11).
- A short data report: counts per split, messages per intent (min/max), message length in tokens (p50/p95/max). This decides the max sequence length.

**DoD:** `pytest` passes a test that checks split sizes, no overlap between splits, and 77 labels. Data report numbers written into `docs/DATA.md`.

## [x] M2. Fine-tune the model

- `training/train.py`: fine-tune `distilbert-base-uncased` for 77-way classification with a plain PyTorch training loop (D-15). FP16 on the RTX 4050. Fixed seed. Pick epochs and learning rate on **validation macro-F1** only (D-16).
- Save: checkpoint to `models/` (git-ignored), and a metrics JSON (validation and test accuracy, macro-F1, training time, GPU, versions) to `benchmarks/results/`, with `"experiment": "training"` (naming in `docs/BENCHMARKING.md`).
- **Evaluate in FP32.** Training uses FP16 mixed precision; all reported accuracy comes from an FP32 evaluation pass, so the reload check in the DoD compares like with like.
- **Per-class report:** precision, recall, F1 and support for each of the 77 intents (scikit-learn `classification_report`), saved in the same metrics JSON.
- **Error analysis:** a confusion matrix on the test set, saved as raw counts in the results JSON plus a chart in `docs/`, and a short list of the most-confused intent pairs. Check whether errors fall mostly between similar intents, as `docs/DATA.md` expects.
- Error analysis is done **after** hyperparameters are frozen. It is for reporting only and must not feed back into tuning (test-set rule).
- ~~A Colab notebook version as backup.~~ Skipped (owner decision, Dec 10 2026): training on the RTX 4050 worked and is reproducible, so no backup was needed. `train.py` still runs anywhere PyTorch does.

**DoD:** a checkpoint that loads in a fresh Python session and reproduces the saved test accuracy exactly. The number is recorded, whatever it is. The metrics JSON includes the per-class report and confusion matrix; the chart and most-confused pairs are in `docs/`.

**Outcome (Dec 10 2026):** test accuracy 0.9240, macro-F1 0.9241 (RTX 4050 Laptop GPU, FP32 evaluation; `benchmarks/results/2026-12-10_1654_rtx4050_training_pytorch_fp16.json`). `tests/test_reload.py` reproduces the accuracy exactly from the saved checkpoint, on GPU and on CPU. A rerun produced bit-identical weights (same SHA-256). Error analysis: `docs/ERROR_ANALYSIS.md`.

## [x] M3. Benchmark harness and PyTorch baseline

- One harness in `src/intent_router/bench/` that every backend plugs into through the same small interface: `load()`, `prepare(texts) -> inputs` (tokenize), `run(inputs) -> logits` (model only, the timed part); `predict(texts)` is `run(prepare(texts))` (D-17).
- Follows every rule in `docs/BENCHMARKING.md` (warm-up, repeats, fixed threads, batch sizes, real messages, JSON output).
- Measure PyTorch FP32 on the M1 CPU. Measure PyTorch CUDA FP32 and FP16 on the RTX 4050. Record how FP16 is done (`model.half()` or `torch.autocast`) in the results JSON.

**DoD:** results JSON for each run; a small script that turns all result files into the README table.

**Outcome (Dec 12 2026):** harness in `src/intent_router/bench/`, PyTorch backend in `src/intent_router/backends/pytorch.py`, README table built by `python -m intent_router.bench.table`. Measured (model only, median of 3 repeats): PyTorch FP32 on the Apple M1 CPU (4 threads), PyTorch CUDA FP32 and FP16 on the RTX 4050 Laptop GPU; all three reproduce the M2 test accuracy (0.9240). On the RTX 4050, FP16 gives 3.00× the FP32 batch-32 throughput. On both machines in FP32, batch 32 has lower throughput than batch 8 because of padding (a batch of 32 is padded to a longer message); see M5. Results files: `benchmarks/results/2026-12-12_0937_m1_benchmark_pytorch_fp32.json`, `2026-12-11_2247_rtx4050_benchmark_pytorch-cuda_fp32.json`, `2026-12-11_2303_rtx4050_benchmark_pytorch-cuda_fp16.json`. Carried to M4: record FP16 label agreement with FP32 in a results file (today it is only checked in `tests/test_backend_pytorch.py`).

## [ ] M4. ONNX export and CPU backends

- Export the checkpoint to ONNX with dynamic batch and sequence axes (`optimum-onnx` or `torch.onnx.export`; record which in `docs/DECISIONS.md`).
- **Parity test** vs PyTorch on the full test set (see tolerances in `docs/BENCHMARKING.md`).
- Backends on the M1: ONNX Runtime FP32 (graph optimizations on), ONNX Runtime **dynamic INT8** (fails the 99% parity rule; timed and shown marked FAIL, D-7), OpenVINO FP32 from the same `.onnx` file. Optional: OpenVINO INT8 via NNCF.
- OpenVINO: set the inference precision to FP32 explicitly (`INFERENCE_PRECISION_HINT`). Its ARM CPU plugin may default to FP16; check the default for the installed version and record it.
- GPU backends on the RTX 4050: ONNX Runtime CUDA EP (FP32 and FP16) and TensorRT EP (FP16).
- Record model file sizes.
- **Reference logits for CI:** run PyTorch FP32 once on a fixed, seeded subset of the test set (for example 200 messages) and commit the logits, labels and message IDs under `tests/fixtures/` (D-13).
- **Pre-release:** once parity passes, publish the ONNX FP32 and INT8 files as a GitHub pre-release (for example `model-v0.1`) and commit their SHA-256 checksums, so CI (M8) has a fixed model to download (D-13). CI uses the FP32 file; INT8 is published so its failing row can be reproduced.

**DoD:** parity tests pass; results JSON for each backend; README table updated with real numbers; reference logits committed; pre-release published with checksums in the repo.

**Outcome (Jan 1 2027, waiting for the owner's sign-off):** export in `src/intent_router/export.py` (`torch.onnx.export`, dynamo, opset 18, D-4), FP16 in `fp16.py`, INT8 in `quantize.py`, backends in `src/intent_router/backends/onnxruntime.py` and `openvino.py`. Parity on the full test set: ONNX Runtime CPU/CUDA and OpenVINO FP32 pass (100% labels); ONNX Runtime CUDA FP16 (99.97%) and TensorRT FP16 (99.94%) pass; dynamic INT8 fails (98.38% on the Apple M1 CPU; no validation setting reached 99%, D-7). Headline results (README table): on the RTX 4050 Laptop GPU, TensorRT FP16 reaches 4.42× PyTorch CUDA FP32's batch-32 throughput (6420 vs 1451 msgs/s); on the Apple M1 CPU, ONNX Runtime FP32 is 3.7× faster than PyTorch at batch 1 (5.81 vs 21.72 ms) but slower at batch 32 (70 vs 177 msgs/s). CI subset `tests/fixtures/reference_subset.npz` committed; pre-release `model-v0.1` published and checked by download (D-13). Optional OpenVINO INT8 via NNCF was not done. Carried to M5: padding and the ONNX Runtime CUDA batch-32 gap. Carried to M6: the checkpoint has no `vocab.txt`.

## [ ] M5. Profiling

- ONNX Runtime built-in profiler on the M1: which operators take the most time (MatMul, attention, LayerNorm, etc.). A chart in `docs/` from the profile JSON.
- Latency vs input length sweep (for example 8, 16, 32, 64, 128 tokens).
- Dynamic padding (pad to the longest in the batch) vs fixed padding to 128.
- On the RTX 4050: one PyTorch profiler or Nsight Systems trace of a batch.

**DoD:** `docs/PROFILING.md` with charts and a few plain-language findings, each backed by a results file.

## [ ] M6. C++ client

- `cpp/` with CMake, linking the prebuilt ONNX Runtime release. Build on macOS arm64 first, but CMake picks the right ONNX Runtime download per platform (macOS arm64, Linux x86_64) from the start, because CI builds on Linux.
- A minimal **WordPiece tokenizer** in C++ (lowercase, basic punctuation split, greedy longest-match WordPiece using `vocab.txt`), built as its own small library that does not depend on ONNX Runtime, so its parity test can run on its own (including in CI).
- **Tokenizer parity test**: C++ token IDs must exactly match the Python tokenizer on every test message (mismatches listed and explained if any are accepted).
- A CLI: reads a message, prints the intent and confidence; a `--bench` mode that reports p50/p95 like the Python harness.

**DoD:** builds from a clean clone with documented commands; tokenizer parity 100% (or documented exceptions); predictions match Python ONNX Runtime; C++ latency in the README table.

## [ ] M7. Serving

- `serving/`: FastAPI app with `POST /classify` (one or many messages), `GET /health`. Pydantic request/response models.
- A **micro-batcher**: requests wait in a queue up to `max_batch_size` (for example 16) or `max_wait_ms` (for example 5 ms), whichever comes first, then run as one batch. Both settings in config.
- Confidence threshold: below it, `route` = `"review"`, else `"auto"`. Threshold chosen on the validation set.
- `Dockerfile` (CPU image; a CUDA image for the 4050 via WSL2 is a stretch).
- **Load test** with Locust: throughput and p50/p95/p99 latency at several concurrency levels, batching off vs on, CPU (M1) and GPU (4050). GPU load tests run natively in WSL2 (the CUDA Docker image is a stretch). Every load-test result records whether the server ran natively or in Docker, because Docker on macOS runs inside a Linux VM and adds overhead.

**DoD:** `docker run` serves the model; load-test results JSON and a chart; a short write-up of the latency vs throughput trade-off.

## [ ] M8. CI

GitHub Actions on every push and pull request:
- `ruff` lint and format check.
- `pytest` unit tests.
- Tokenizer parity (Python vs C++).
- **Accuracy gate** (D-13): download the ONNX FP32 model from the M4 pre-release by its fixed version link, verify its SHA-256 checksum, run the fixed test subset, and fail if accuracy drops below the threshold or if it breaks the FP32 parity rule against the committed PyTorch reference logits (INT8 fails parity, D-7). CI does not install PyTorch.
- Export parity (re-exporting from PyTorch) is **not** checked in CI; it stays a local test, run whenever the model is re-exported.
- Docker image build. C++ build.

**DoD:** green CI badge in the README; a deliberately broken change makes the gate fail (show it once, then revert).

## [ ] M9. Publish

- Publish the final release: checkpoint and ONNX files (GitHub Release or Hugging Face Hub), replacing the M4 pre-release. If the model files change, update the reference logits, checksums and CI link in the same change.
- README: final results table, charts, how to reproduce, limitations, what was learned.
- Short "results summary" for the owner's notes.

**DoD:** a fresh clone can download the model and reproduce at least one row of the table by following the README.

---

## Stretch ideas (only after M9)

- A smaller model (MiniLM) for a size vs accuracy comparison.
- OpenVINO as a server backend option.
- TensorRT INT8 on the 4050 with calibration.
- Prometheus `/metrics` endpoint.
- CUDA Docker image and C++ build on Windows.
