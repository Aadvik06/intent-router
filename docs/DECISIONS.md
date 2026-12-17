# Design decisions

A short log of what was decided and why. Add a new entry (or mark an old one "Replaced by D-x") whenever a decision changes. Newest decisions go at the bottom.

---

### D-1. Problem: customer-support intent classification (Dec 7 2026)

**Decision:** classify bank support messages into intents.
**Why:** it is a real, common production task (routing, prioritizing, deflecting cheap cases away from an LLM), so speed and cost per request matter, which is exactly what this repo is about. Short text inputs keep the model small enough for a laptop.
**Considered:** an on-device wake-word model (Speech Commands), a litter detector (TACO), a taxi ETA model (NYC TLC). Wake word fit low-power C++ well but made the serving and batching part feel forced; the litter detector needed more GPU than a free tier for good results; the ETA model had little deep-learning inference work.

### D-2. Dataset: Banking77 (Dec 7 2026)

**Decision:** PolyAI Banking77, CC BY 4.0, 13,083 messages, 77 intents.
**Why:** realistic support messages, fine-grained classes (some intents are close, which makes accuracy meaningful), an open license that allows public use with attribution, and it is small enough to train in minutes.

### D-3. Model: `distilbert-base-uncased` (Dec 7 2026)

**Decision:** fine-tune DistilBERT (about 66M parameters, Apache 2.0).
**Why:** a real transformer (so attention, MatMul and LayerNorm costs show up in profiling), small enough for an M1 CPU and a 6 GB GPU, widely supported by ONNX export, ONNX Runtime, OpenVINO and TensorRT, and uses a simple WordPiece tokenizer that is practical to rewrite in C++.
**Update (Dec 10 2026):** the base-model version is pinned (`model.revision` in `src/intent_router/config.toml`), like the dataset revision.
**Considered:** BERT-base (twice as big, slower on CPU for little gain here), MiniLM (smaller; kept as a stretch comparison).

### D-4. ONNX as the common format (Dec 7 2026)

**Decision:** export once to ONNX; every non-PyTorch backend loads the same `.onnx` file.
**Why:** one artifact, many engines (ONNX Runtime CPU/CUDA/TensorRT, OpenVINO, C++). It makes the comparison fair and is the industry-standard hand-off format between training and deployment.
**Export tool (Dec 12 2026):** `torch.onnx.export`, built into PyTorch: every step is visible and it needs no wrapper library that must match transformers 5.27. Fallback if export fails: `optimum-onnx`.
**Export settings (Dec 12 2026):** `python -m intent_router.export`, dynamo exporter (the torch 2.15 default), opset 18 (the lowest that exporter supports, read by ONNX Runtime, OpenVINO and TensorRT), dynamic `batch` and `sequence` axes, one self-contained file, a wrapper so the only output is `logits`. Per-node debug notes (which Python module each node came from) are stripped after export: they changed with how the export was started and made the same model hash differently. With them stripped, exporting twice gives a byte-identical file, so the checksum identifies the model.

### D-5. Hardware (Dec 7 2026)

**Decision:** train on the owner's RTX 4050 Laptop GPU; benchmark on the M1 CPU and the RTX 4050; Colab only as a training backup; CI never produces published speed numbers.
**Why:** two very different targets (ARM CPU vs NVIDIA GPU) make the results more interesting and closer to real deployment choices. Shared CI runners are too noisy for timing.

### D-6. No employer resources (Dec 7 2026)

**Decision:** only public data and the owner's personal machines. No employer GPUs, data, or code.
**Why:** keeps ownership of a public repo clear and avoids breaking any workplace usage rules.

### D-7. Quantization approach (Dec 7 2026, may change)

**Decision:** CPU: ONNX Runtime dynamic INT8 first (no calibration data needed). GPU: FP16. TensorRT INT8 is a stretch.
**Why:** dynamic INT8 is the simplest quantization that works well for transformers on CPU. Results on ARM may be modest; they will be reported as measured.
**GPU FP16 methods (Dec 17 2026):** ONNX Runtime CUDA runs `model.fp16.onnx`, made by `python -m intent_router.fp16` with ONNX Runtime's `convert_float_to_float16` (`keep_io_types=True`, other options default). The TensorRT provider is given the FP32 `model.onnx` with `trt_fp16_enable`, so TensorRT chooses where FP16 is safe; its engine is built for a fixed shape profile (batch 1–32, 1–128 tokens, tuned for 32×64) and cached in `models/trt_cache/`. Both must pass the FP16 parity rule before timing.
**Defaults failed parity (Dec 12 2026):** ONNX Runtime 1.32 `quantize_dynamic` with its defaults (QInt8 weights, per-tensor scales, default operator types including the word-embedding `Gather`; pre-processing with `skip_symbolic_shape=True` because symbolic shape inference fails on the dynamo-exported graph) gave 98.51% test-set label agreement with PyTorch FP32 (46 of 3,080 messages differ; accuracy 0.9224 vs 0.9240), below the 99% INT8 rule. The rule is kept as written.
**Fix chosen on validation, rule written before running (Dec 12 2026):** candidates, each a documented `quantize_dynamic` option: **A** `per_channel=True`; **B** `op_types_to_quantize=["MatMul"]` (word embeddings stay FP32); **C** both. Each is scored on the **validation** split only, as label agreement with PyTorch FP32 on the CPU. Selection: the candidate with the fewest changes from the defaults (A and B count as one, C as two) that reaches at least 99%; between A and B if both pass, the higher validation agreement, and A if tied (smaller file). The chosen setting then gets one test-set parity run, reported pass or fail. If none reaches 99% on validation, INT8 is reported as failing parity. Scores in `benchmarks/results/` (`sweep` experiment).
**Outcome (Dec 12 2026):** no candidate reached 99% on validation (1,001 messages, ONNX Runtime CPU on the RTX 4050 laptop): defaults 97.90% (21 differ, 64.2 MiB), A 98.20% (18, 64.4 MiB), B 97.50% (25, 132.4 MiB), C 98.50% (15, 132.6 MiB). Nothing was selected, so no test-set run was made for any candidate. Dynamic INT8 is reported as **failing parity**; the `[quantize]` config stays at the defaults. The INT8 file is still benchmarked and shown in the README table, marked FAIL in its Parity column (owner approved), and `tests/test_backend_onnxruntime.py` marks the INT8 parity test as an expected failure (`xfail`, strict). Source: `benchmarks/results/2026-12-12_1057_rtx4050_sweep_onnxruntime_int8.json`.

### D-8. Own C++ tokenizer (Dec 7 2026)

**Decision:** write a minimal WordPiece tokenizer in C++ instead of pulling in a tokenizer library.
**Why:** it keeps the C++ client dependency-light, is a good learning exercise, and the parity test against the Python tokenizer is a clear correctness story.
**Risk:** edge cases (accents, Chinese characters, unusual punctuation). Banking77 is English, so a reduced version is acceptable if the parity test passes on the whole test set.

### D-9. Micro-batching in the server (Dec 7 2026)

**Decision:** an asyncio queue that flushes at `max_batch_size` or `max_wait_ms`.
**Why:** shows the classic serving trade-off (throughput vs added latency) with real load-test numbers, and is how production inference servers work.

### D-10. CI accuracy gate (Dec 7 2026) — Replaced by D-13

**Decision:** CI runs the published INT8 ONNX model on a fixed test subset and fails below a threshold; plus ONNX vs PyTorch parity.
**Why:** protects against silent accuracy regressions from export, quantization, tokenizer or preprocessing changes.

### D-11. Label file location (Dec 10 2026)

**Decision:** the 77 labels, in fixed order, live in `src/intent_router/labels.json`, committed to git.
**Why:** Python, the C++ client, the server and CI all read it, so it cannot live in the git-ignored `data/` folder. It is tiny and is not model weights or data, so committing it does not break the no-large-files rule.

### D-12. Result file naming (Dec 10 2026)

**Decision:** result files are named `<date>_<time>_<machine>_<experiment>_<backend>_<precision>.json`, and every file has an `"experiment"` field (`data`, `training`, `benchmark`, `sweep`, `loadtest`).
**Update (Dec 10 2026):** added `data` for the M1 data report. Runs with no model fill the last two fields with the tool used and `na` (for example `_data_tokenizer_na.json`).
**Why:** the earlier `<date>_<machine>_<backend>_<precision>` pattern collided when the same backend ran twice in a day, and had no place for training metrics, sweeps or load tests.

### D-13. CI accuracy gate with a pre-release model and reference logits (Dec 10 2026)

**Decision:** after M4, publish the ONNX files as a GitHub pre-release. CI downloads the INT8 model by its fixed version link, checks its SHA-256 checksum, runs a fixed seeded test subset, and compares against PyTorch FP32 reference logits generated once locally and committed under `tests/fixtures/`. CI does not install PyTorch. The accuracy threshold is the measured accuracy of that model on that subset minus a small fixed margin; it is set from the frozen model, not tuned.
**Why:** D-10 depended on a model that was only published in M9, after CI (M8), and would have needed PyTorch plus the full checkpoint in every CI run. The reference outputs only change when the model changes, so computing them once is just as strict and much faster.
**Limits:** the gate catches tokenizer, preprocessing, label-order, runtime-version and serving regressions. It does not re-export, so export or quantization bugs are caught by the local M4 parity test instead. Retraining or re-exporting means publishing a new model version and updating the reference logits and checksums in the same change.
**Confirmed (Dec 12 2026):** the GitHub repo is public, so the pre-release is public too. The owner accepts that; it is labelled as a pre-release until M9.
**Change (Dec 12 2026, owner approved):** the gate uses the **ONNX FP32** model, not INT8, because dynamic INT8 fails the parity rule (D-7). A model that fails parity locally cannot be the model CI vouches for. The cost is a larger download per CI run (255.7 MiB instead of 64.2 MiB). The FP32 parity rule (100% labels, max |logit diff| < 1e-3) applies on the subset. The INT8 file is still published, so its failing benchmark row can be reproduced.
**Published (Dec 17 2026):** pre-release `model-v0.1` holds the ONNX FP32, FP16 and INT8 files, the tokenizer, the info files and `SHA256SUMS`. The tag, repo and SHA-256 of each file CI may download are in `src/intent_router/config.toml` (`[release]`). The CI subset is `tests/fixtures/reference_subset.npz`: 200 test messages picked with seed 42, saved as logits, labels and row IDs only (no message text), made by `python -m intent_router.subset`. Checked after publishing: every downloaded file matched its checksum, and the downloaded `model.onnx` passed the FP32 parity rule on the subset (ONNX Runtime CPU).

### D-14. Max sequence length 128 (Dec 10 2026)

**Decision:** the model accepts up to 128 tokens (including `[CLS]` and `[SEP]`); longer input is truncated. Set as `model.max_seq_length` in `src/intent_router/config.toml`.
**Why:** the M1 data report (train + validation only) found p50 13, p95 37, p99 53 and max 98 tokens, so 128 truncates nothing used for training or tuning. With dynamic padding the limit adds no cost to normal batches.
**Considered:** 64, which would truncate up to about 1% of messages for no real speed gain under dynamic padding.

### D-15. Plain PyTorch training loop (Dec 10 2026)

**Decision:** `training/train.py` uses a hand-written PyTorch loop (batches, forward pass, loss, backward pass, optimizer step, FP16 autocast), not the Hugging Face `Trainer`.
**Why:** every step is visible and explainable, and it avoids a new dependency (`accelerate`). The model is small and the loop is short, so the extra code is modest.
**Considered:** Hugging Face `Trainer` (less code, but hides the loop and needs `accelerate`).

### D-16. Hyperparameters chosen on validation macro-F1 (Dec 10 2026)

**Decision:** learning rate and number of epochs are picked by **validation macro-F1**. Accuracy is still reported alongside.
**Why:** the training data is about 5x imbalanced across intents while the test set is balanced; macro-F1 weights all 77 intents equally, so it matches the test set better than accuracy does. The test set is not used for this choice (hard rule 3).
**How (Dec 10 2026):** `train.py sweep` trains one model per (learning rate, epochs) pair from the grid in `config.toml`, each from the same seed, and scores it on validation. The final model is trained on the train split only (not train + validation), so its validation numbers stay meaningful.
**Sweep 1 (Dec 10 2026):** grid learning rate 2e-5, 3e-5, 5e-5 × epochs 3, 5, 8. Best: 5e-5 with 8 epochs, validation macro-F1 0.9249 (`benchmarks/results/2026-12-10_1419_rtx4050_training_pytorch_fp16.json`, RTX 4050 Laptop GPU). That is the highest learning rate and the most epochs in the grid, and every learning rate was still improving with more epochs, so the best setting may lie outside the grid.
**Sweep 2 (Dec 10 2026):** grid extended to learning rate 3e-5, 5e-5, 8e-5 × epochs 8, 10, 12, keeping sweep 1's winner inside it. Still chosen on validation macro-F1 only. Result (`benchmarks/results/2026-12-10_1514_rtx4050_training_pytorch_fp16.json`, RTX 4050 Laptop GPU): highest was 8e-5 with 12 epochs, validation macro-F1 0.9278; 5e-5 with 8 epochs scored 0.9249 (the same as in sweep 1, which confirms the runs are reproducible). Scores had levelled off: most settings fall between 0.919 and 0.925, and 8e-5 went up and down with more epochs (0.9229, 0.9208, 0.9278).
**Tie rule and final choice (Dec 10 2026):** settings within 0.005 validation macro-F1 of the best (about 5 of 1,001 messages) count as tied; among tied settings, take the fewest epochs, then the lowest learning rate. Chosen: **learning rate 5e-5, 8 epochs** (0.003 below the top score, about 3 messages, and about 30% less training time). The tie rule was proposed before sweep 2 ran but written down here after it, alongside the plain argmax result above, so both are visible. The test set was not used.

### D-17. Benchmark interface, PyTorch FP16 method, backend names (Dec 11 2026)

**Decision:**
1. Every backend implements `load()`, `prepare(texts) -> inputs` (tokenization, dynamic padding) and `run(inputs) -> logits`. `run()` returns the logits as a NumPy array in CPU memory, so the timer stops only after the result is really available, on CPU and GPU alike.
2. PyTorch FP16 inference uses `model.half()` (every weight and activation in FP16), recorded as `settings.fp16_method = "half"`. Training used `autocast`; inference does not need its FP32 safety net, and `half()` is the usual inference choice.
3. Backend names in result files: `pytorch` (CPU), `pytorch-cuda` (NVIDIA GPU). Later backends follow the same pattern (for example `onnxruntime`, `onnxruntime-cuda`, `onnxruntime-tensorrt`, `openvino`).
4. Benchmark settings (batch sizes, warm-up, iterations, repeats, threads) live in `benchmarks/bench.toml`. The README results table sits between marker comments and is rewritten only by the table script.

**Why:** `docs/BENCHMARKING.md` makes model-only time the main number and tokenize + model the second; a single `predict()` could not time them separately. Returning host memory makes "model only" mean the same thing for every engine (ONNX Runtime also returns host arrays by default). The names match the README table rows.
**Considered:** `predict(texts)` only (simpler, but mixes tokenization into the main number); `autocast` for FP16 (keeps some ops in FP32, usually slower for inference).

### D-18. Raw timings stored as a percentile grid; sizes in MiB (Dec 11 2026)

**Decision:** for every repeat at every batch size, a benchmark results file keeps the call count, the mean, and the latency at each whole percentile p0, p1, ..., p100 (p0 = fastest call, p100 = slowest), instead of every single call time. Model sizes are reported in MiB, as the size of the weights as run (`model_size_mib`).
**Why:** a full-length test run on the RTX 4050 Laptop GPU (not published) made about 30,000 timed calls and a 674 KB results file, which would add several MB to git across all backends. The percentile grid keeps the full shape of each distribution, and every reported number can be recomputed from it, at about 100 numbers per repeat. Only the order of individual calls is lost, which no planned analysis uses. MiB is what most tools report; naming the unit in the field avoids MB/MiB confusion.
**Replaces:** the "keep all raw numbers" rule in `docs/BENCHMARKING.md` (step 5 of the procedure).
**Considered:** every call time on one line per list (about 250 to 300 KB per file, still large).

### D-19. M4 dependencies as extras; parity recorded in benchmark results (Dec 12 2026)

**Decision:**
1. New dependencies are optional extras in `pyproject.toml`, so each machine installs only what it runs: `onnx` (`onnx`, `onnxscript`: export and checks, both machines), `cpu` (`onnxruntime`: the M1), `openvino` (`openvino`: benchmarked on the M1, also installed in WSL for parity; own extra so it can sit next to `onnxruntime-gpu`; split out Dec 12 2026, owner approved), `gpu` (`onnxruntime-gpu`, `tensorrt-cu13`: WSL on the RTX 4050; TensorRT 10.16.1.11 because ONNX Runtime 1.32's TensorRT provider links `libnvinfer.so.10`, so TensorRT 11 does not load, and 10.16 is the newest 10.x for CUDA 13; added Dec 17 2026, owner approved). Versions are pinned once installed.
2. Parity is part of every benchmark run: the benchmark compares the run's test-set logits with a saved PyTorch FP32 reference and writes a `parity` section (label agreement, max |logit difference|, pass/fail by the rule in `docs/BENCHMARKING.md`) into the same results file. No separate `parity` experiment type is added to D-12.
3. The reference is PyTorch FP32 on the CPU over the full test set, made once by `python -m intent_router.reference` and saved in `models/reference/` (git-ignored). The CI subset in `tests/fixtures/` (D-13) is cut from it.

**Why:** `onnxruntime` and `onnxruntime-gpu` cannot be installed in the same environment, and the Mac does not need CUDA packages. Putting parity in the benchmark file means each README row's file proves its own correctness, with no extra files to keep in step.
