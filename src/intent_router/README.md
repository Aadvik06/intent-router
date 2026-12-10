# src/intent_router

The Python package. Planned modules (create them as milestones need them):

- `data` (M1): load Banking77, seeded train/validation split, label list.
- `labels.json` (M1): the 77 labels in fixed order. Committed; read by Python, C++, the server and CI.
- `tokenization` (M1/M6): thin wrapper around the Hugging Face tokenizer; the reference the C++ tokenizer is checked against.
- `backends/` (M3/M4): one small class per backend (PyTorch, ONNX Runtime CPU/CUDA/TensorRT, OpenVINO) with the same interface: `load()` and `predict(texts) -> logits`.
- `bench/` (M3): the benchmark harness that follows `docs/BENCHMARKING.md` and writes JSON to `benchmarks/results/`.
- `export` (M4): ONNX export and quantization.

No code yet.
