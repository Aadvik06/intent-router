# tests

pytest tests, grouped by purpose:

- Unit tests (data split, labels, batching logic, API schemas).
- Parity tests: ONNX / INT8 / OpenVINO / C++ vs the PyTorch reference, with tolerances from `docs/BENCHMARKING.md`.
- Tokenizer parity: C++ vs Python token IDs.
- Accuracy gate (CI): published INT8 model on a fixed test subset must stay above a threshold.

No tests yet.
