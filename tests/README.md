# tests

pytest tests, grouped by purpose:

- Unit tests (data split, labels, batching logic, API schemas).
- Parity tests: ONNX / INT8 / OpenVINO / C++ vs the PyTorch reference, with tolerances from `docs/BENCHMARKING.md`.
- Tokenizer parity: C++ vs Python token IDs.
- Accuracy gate (CI): the INT8 model from the M4 pre-release (checksum verified) on a fixed test subset must stay above a threshold and agree with the reference logits.
- `fixtures/`: PyTorch FP32 reference logits, labels and message IDs for that subset, generated once locally (M4) and committed. Regenerate them whenever the model is retrained or re-exported.

So far: `test_data.py` (M1 data split and labels) and `test_reload.py` (M2: the saved checkpoint reloads and reproduces its recorded test accuracy exactly; skipped when `models/` has no checkpoint, as in CI).
