# src/intent_router

The Python package. Install it in editable mode from the repo root: `pip install -e ".[dev]"`.

Modules so far:

- `config.toml` / `config.py` (M1): shared settings (dataset, pinned revision, split seed, base model) and repo paths; `[release]` (M4) holds the pre-release tag and the SHA-256 of every file in it.
- `data` (M1): load Banking77, seeded stratified train/validation split, label list. `python -m intent_router.data` writes `labels.json` and prints split sizes.
- `labels.json` (M1): the 77 labels in fixed order. Committed; read by Python, C++, the server and CI.
- `data_report` (M1): split sizes, messages per intent, token lengths. `python -m intent_router.data_report --machine <m1|rtx4050>` writes a results JSON.
- `results` (M1): writes result JSON files with the shared fields from `docs/BENCHMARKING.md`. Every later script uses it.
- `export` (M4): `python -m intent_router.export` writes `models/onnx/model.onnx` (dynamic batch and sequence, opset 18) and `export_info.json` (exporter, versions, checksums).
- `quantize` (M4): `python -m intent_router.quantize` writes `models/onnx/model.int8.onnx` (dynamic INT8, settings from `[quantize]` in `config.toml`) and `quantize_info.json`. `--select --machine <m>` scores the D-7 candidates on the validation split only and writes a `sweep` results file. Dynamic INT8 fails the 99% parity rule (D-7).
- `fp16` (M4): `python -m intent_router.fp16` writes `models/onnx/model.fp16.onnx` (ONNX Runtime's float16 converter, inputs and output kept in their original types) and `fp16_info.json`, for ONNX Runtime CUDA.
- `parity` (M4): compares a backend's test-set logits with the PyTorch FP32 reference and applies the rules in `docs/BENCHMARKING.md` (D-19).
- `reference` (M4): `python -m intent_router.reference` makes that reference once per checkpoint (`models/reference/`, git-ignored).
- `subset` (M4): `python -m intent_router.subset` cuts the CI subset from that reference: 200 test messages picked with a fixed seed (`[parity]` in `config.toml`), saved as logits, labels and row IDs only (no message text) to `tests/fixtures/reference_subset.npz`, which is committed (D-13).
- `stats` (M1/M3): nearest-rank percentile and median, shared by the data report and the harness.
- `backends/` (M3): `base.py` holds the interface every backend implements (D-17): `load()`, `prepare(texts)` (tokenize), `run(inputs) -> logits` (model only, timed), and `predict(texts)`. One class per engine is added next to it. `onnxruntime.py` (M4): runs the `.onnx` file on the CPU, CUDA or TensorRT execution provider (all graph optimizations on, fixed threads, TF32 off on CUDA; TensorRT builds an FP16 engine for a fixed shape profile from `[tensorrt]` in `config.toml`, cached in `models/trt_cache/`). `openvino.py` (M4): runs the same `.onnx` file with OpenVINO on the CPU, inference precision forced to FP32 and recorded with the plug-in's default. `pytorch.py` (M3): the PyTorch reference, CPU or CUDA, FP32 or FP16 (`model.half()`, CUDA only); TF32 off; thread count fixed and recorded.
- `bench/` (M3): `harness.py` is the timing procedure from `docs/BENCHMARKING.md`: fixed seeded batches, warm-up, minimum calls and seconds, repeats, model-only vs end-to-end, real vs padded token counts, plus an accuracy pass. Settings come from `benchmarks/bench.toml`. `python -m intent_router.bench` runs one backend and writes a results file; `python -m intent_router.bench.table` rebuilds the README results table from all results files.

Planned (create them as milestones need them):
- `tokenization` (M1/M6): thin wrapper around the Hugging Face tokenizer; the reference the C++ tokenizer is checked against.

