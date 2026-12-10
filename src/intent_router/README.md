# src/intent_router

The Python package. Install it in editable mode from the repo root: `pip install -e ".[dev]"`.

Modules so far:

- `config.toml` / `config.py` (M1): shared settings (dataset, pinned revision, split seed, base model) and repo paths.
- `data` (M1): load Banking77, seeded stratified train/validation split, label list. `python -m intent_router.data` writes `labels.json` and prints split sizes.
- `labels.json` (M1): the 77 labels in fixed order. Committed; read by Python, C++, the server and CI.
- `data_report` (M1): split sizes, messages per intent, token lengths. `python -m intent_router.data_report --machine <m1|rtx4050>` writes a results JSON.
- `results` (M1): writes result JSON files with the shared fields from `docs/BENCHMARKING.md`. Every later script uses it.

Planned (create them as milestones need them):
- `tokenization` (M1/M6): thin wrapper around the Hugging Face tokenizer; the reference the C++ tokenizer is checked against.
- `backends/` (M3/M4): one small class per backend (PyTorch, ONNX Runtime CPU/CUDA/TensorRT, OpenVINO) with the same interface: `load()` and `predict(texts) -> logits`.
- `bench/` (M3): the benchmark harness that follows `docs/BENCHMARKING.md` and writes JSON to `benchmarks/results/`.
- `export` (M4): ONNX export and quantization.

No code yet.
