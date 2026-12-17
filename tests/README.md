# tests

pytest tests, grouped by purpose:

- Unit tests (data split, labels, batching logic, API schemas).
- Parity tests: ONNX / INT8 / OpenVINO / C++ vs the PyTorch reference, with tolerances from `docs/BENCHMARKING.md`.
- Tokenizer parity: C++ vs Python token IDs.
- Accuracy gate (CI): the ONNX FP32 model from the M4 pre-release (checksum verified; FP32 because INT8 fails parity, D-7 and D-13) on a fixed test subset must stay above a threshold and agree with the reference logits.
- `fixtures/`: PyTorch FP32 reference logits, labels and message IDs for that subset, generated once locally (M4) and committed. Regenerate them whenever the model is retrained or re-exported.

So far: `test_data.py` (M1 data split and labels) and `test_reload.py` (M2: the saved checkpoint reloads and reproduces its recorded test accuracy exactly; skipped when `models/` has no checkpoint, as in CI) and `test_bench_harness.py` (M3: harness timing rules and statistics, with a fake clock and fake backend, so no model or GPU is needed) and `test_backend_pytorch.py` (M3: the PyTorch backend reproduces the M2 test accuracy through the benchmark path; on CUDA, FP16 agrees with FP32 on at least 99% of labels; model tests skip without a checkpoint) and `test_bench_table.py` (M3: README table generation from fake results files) and `test_parity.py` (M4: parity numbers and pass/fail rules; checks the real reference when it exists) and `test_backend_onnxruntime.py` (M4: full-test-set FP32 parity of ONNX Runtime CPU and CUDA against the PyTorch reference; FP16 on CUDA and the TensorRT FP16 engine at least 99% label agreement; INT8 expected to fail, D-7) and `test_backend_openvino.py` (M4: full-test-set FP32 parity of OpenVINO on the CPU, and that it really runs in FP32) and `test_export.py` (M4: the ONNX file is valid, has dynamic sizes, and matches PyTorch on a few messages through ONNX's reference evaluator) and `test_results.py` (a run counts as dirty only for uncommitted changes outside `benchmarks/results/`, checked in a throwaway git repo).
