# CLAUDE.md

Guidance for Claude Code (and any other AI assistant) working in this repository.

## What this project is

`intent-router` is a small service that reads a bank customer-support message and returns its **intent** (one of 77, for example `card_arrival`, `lost_or_stolen_card`, `declined_card_payment`) plus a confidence score. Messages below a confidence threshold are flagged so they can be sent to a person or an LLM instead.

The classifier itself is the vehicle, not the point. **The point of the repo is the work that happens after training**: taking a fine-tuned transformer and making it

- **fast** (ONNX export, ONNX Runtime, OpenVINO, TensorRT, FP16 and INT8),
- **measured** (a single honest benchmark harness, profiling, load tests),
- **deployable without Python** (a C++ ONNX Runtime client with its own tokenizer),
- **servable** (FastAPI with request micro-batching, in Docker),
- **safe to change** (GitHub Actions CI with an accuracy gate and numeric parity checks).

The final deliverable is a README results table that compares every backend and precision on two very different machines, plus code that anyone can clone and reproduce.

## Read these first

| File | What it holds |
|---|---|
| `docs/PLAN.md` | Milestones in order, each with a definition of done. Work one milestone at a time. |
| `docs/DECISIONS.md` | Why each choice was made (dataset, model, tools, layout). Add an entry when a decision changes. |
| `docs/BENCHMARKING.md` | The rules every speed number must follow. Read before writing any benchmark code. |
| `docs/GLOSSARY.md` | Plain-language explanations of ONNX, quantization, batching, etc. |
| `docs/DATA.md` | Dataset, license, splits, attribution. |
| `docs/SETUP.md` | Machine setup for the M1 Mac and the Windows + RTX 4050 laptop. |
| `CLAUDE.local.md` | Private, git-ignored. Personal context for the owner. Read it if it exists. |

## How to work with the owner

- **The owner writes the commits.** Never run `git commit`, `git push`, or create branches/tags unless explicitly asked in that message. Staging suggestions are fine; committing is not.
- **This is a learning project.** The owner is new to ONNX, ONNX Runtime, TensorRT, C++ inference and load testing. When you introduce a new concept, API or tool, explain in two or three plain sentences what it is and why it is used here, and link the official docs. Prefer small steps the owner can read and understand over large drops of code.
- **One milestone at a time.** Check `docs/PLAN.md`, finish the current milestone's definition of done, then stop and summarize what changed and what was measured. Tick the milestone box in `docs/PLAN.md` only when the owner agrees it is done.
- **Ask before** adding a new dependency, changing the repo layout, or changing a decision in `docs/DECISIONS.md`.
- **Keep the docs true.** If code changes something a doc describes, update the doc in the same change.

## Hard rules

1. **Never invent or round up numbers.** Every number in the README or docs must come from a results file in `benchmarks/results/` produced by the harness. If a result is disappointing (for example INT8 is slower than FP32 on the M1), report it as measured and explain why.
2. **Always name the hardware** next to any speed number (Apple M1 CPU, RTX 4050 Laptop GPU, etc.).
3. **The test set is for final numbers only.** Tune on the validation split. Never pick hyperparameters, thresholds, or quantization settings by looking at test accuracy.
4. **Parity before speed.** A new backend (ONNX, INT8, C++, TensorRT) is not "working" until its predictions match the PyTorch reference within the tolerance in `docs/BENCHMARKING.md`.
5. **No model weights, datasets, or large binaries in git.** They go to `models/` and `data/` (git-ignored) and are published as a GitHub Release or on the Hugging Face Hub.
6. **No secrets in the repo.** Tokens (for example a Hugging Face token) live in environment variables or a git-ignored `.env`.
7. **Independence.** This is a personal project. It uses only public data and the owner's own machines. Do not reference, copy, or reuse any employer data, code, infrastructure or compute.
8. **Attribution.** Banking77 is CC BY 4.0: keep the citation in `README.md` and `docs/DATA.md`.

## Machines

| Machine | Role |
|---|---|
| Apple MacBook Air, M1 (ARM CPU, macOS) | Daily development; CPU benchmarks (PyTorch, ONNX Runtime FP32/INT8, OpenVINO); C++ client built here first. |
| Windows laptop, NVIDIA RTX 4050 Laptop GPU (6 GB), via WSL2 Ubuntu | Training (FP16); GPU benchmarks (PyTorch CUDA, ONNX Runtime CUDA EP, TensorRT EP); Docker with GPU. |
| Google Colab | Backup for training only (not used: M2 trained on the RTX 4050). |
| GitHub Actions (ubuntu-latest, CPU) | CI: lint, tests, parity, accuracy gate, Docker build, C++ build. Never used for published speed numbers. |

Code must run on both macOS arm64 and Linux x86_64. Avoid hard-coded paths; use `pathlib` and config.

## Planned layout

```
intent-router/
├── CLAUDE.md               this file
├── README.md               public overview + results table
├── docs/                   plan, decisions, glossary, benchmarking rules, data, setup
├── src/intent_router/      Python package: data loading, tokenization, backends, benchmark harness;
│                           labels.json (77 labels, fixed order, committed)
├── training/               fine-tuning script + error analysis (RTX 4050)
├── cpp/                    C++ ONNX Runtime client + WordPiece tokenizer (CMake)
├── serving/                FastAPI app, micro-batcher, Dockerfile, Locust load test
├── benchmarks/             benchmark configs; results/ holds JSON results (committed, small)
├── tests/                  pytest tests (unit, parity, accuracy gate); fixtures/ holds reference logits
├── models/                 git-ignored: checkpoints, .onnx files
└── data/                   git-ignored: dataset cache
```

Each folder has a short README saying what belongs there. Folders can be added once a milestone needs them.

## Conventions (agreed with the owner, Dec 10 2026)

- Python 3.11, virtual environment per machine, dependencies in `pyproject.toml` with pinned versions once installed.
- Formatting and linting: `ruff`. Tests: `pytest`. Type hints on public functions.
- C++17, CMake, prebuilt ONNX Runtime release for the platform.
- Configuration in small YAML/TOML files, not scattered constants.
- Every script that produces a number writes a JSON file to `benchmarks/results/` that includes: git commit, machine, OS, library versions, settings, and raw timings (for benchmarks, each repeat's latency at every percentile p0–p100, D-18).
- Commit messages: short imperative summary line (the owner writes these).

## Status

Milestones 0 (repo setup) and 1 (environment and data) are done. Milestone 2 (fine-tune the model) is done: `distilbert-base-uncased` fine-tuned with lr 5e-5 for 8 epochs (D-16), test accuracy 0.9240 and macro-F1 0.9241 (RTX 4050 Laptop GPU, FP32 evaluation; `benchmarks/results/2026-12-10_1654_rtx4050_training_pytorch_fp16.json`). The checkpoint is in `models/distilbert-banking77/` (git-ignored) and `tests/test_reload.py` checks it; error analysis in `docs/ERROR_ANALYSIS.md`. Milestone 3 (benchmark harness and PyTorch baseline) is done: harness in `src/intent_router/bench/`, backends behind the interface in `src/intent_router/backends/base.py` (D-17), raw timings as percentile grids (D-18), README table generated by `python -m intent_router.bench.table`; PyTorch rows measured on the Apple M1 CPU (FP32) and the RTX 4050 Laptop GPU (CUDA FP32, FP16). The checkpoint reaches the Mac through a private Hugging Face repo (`docs/SETUP.md`). Dependencies are pinned in `pyproject.toml`. Milestone 4 (ONNX export and backends) is measured and waiting for the owner's sign-off: `model.onnx` (FP32, opset 18), `model.fp16.onnx` and `model.int8.onnx` in `models/onnx/`; backends ONNX Runtime (CPU, CUDA, TensorRT) and OpenVINO; parity recorded in every results file. Dynamic INT8 fails the 99% parity rule and is shown as FAIL (D-7). Apple M1 CPU rows rerun on Dec 17 with token counts and `blas: accelerate`; RTX 4050 Laptop GPU rows on Dec 17. The ONNX files are in the public GitHub pre-release `model-v0.1` (checksums in `config.toml` `[release]`); the 200-message CI subset is `tests/fixtures/reference_subset.npz` (D-13). The README explains the results under the table. Carried to M5: padding (2.79× padded vs real tokens at batch 32), and the unverified guess that ONNX Runtime CUDA trails PyTorch at batch 32 because attention is not fused. Next after sign-off: milestone 5 (profiling). Note for M6: the saved checkpoint has `tokenizer.json` but no `vocab.txt`; the C++ tokenizer will need one. Work happens in the WSL2 clone (`~/code/intent-router`). See `docs/PLAN.md`.
