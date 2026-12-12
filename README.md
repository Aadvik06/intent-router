# intent-router

**Fast, measured, deployable intent classification for customer-support messages.**

`intent-router` reads a bank customer-support message and returns what the customer wants, as one of 77 intents, with a confidence score:

```
POST /classify   {"text": "I ordered a new card two weeks ago and it still hasn't arrived"}
→                {"intent": "card_arrival", "confidence": 0.97, "route": "auto"}
```

*(Example of the planned API shape. Not real output yet.)*

Support teams use this kind of tagging to send each message to the right queue, put urgent ones first (a stolen card before an exchange-rate question), and only send the hard cases to a person or an expensive LLM.

## Why this repo exists

Training a classifier is the easy part. This project is about **everything after training**: taking a fine-tuned transformer and making it fast, measured, and ready to deploy, then proving it with reproducible numbers.

| Step | What it shows |
|---|---|
| PyTorch baseline | A reference for accuracy and speed |
| Export to **ONNX** | One model file that many engines can run |
| **ONNX Runtime**, **OpenVINO** (CPU), **ONNX Runtime CUDA** and **TensorRT** (GPU) | The same model on different engines and hardware |
| **FP16 / INT8** quantization | Smaller, often faster models, with the accuracy cost measured |
| **Profiling** | Where the time actually goes, and how input length changes it |
| **C++ client** | Running the model with no Python at all, including a hand-written tokenizer |
| **FastAPI + micro-batching + Docker** | Serving it, and handling more traffic by grouping requests |
| **Load testing** | Throughput and p50/p95 latency under real concurrency |
| **GitHub Actions CI** | Every change is checked for accuracy and numeric parity |

## Status

🚧 **M0 (docs), M1 (environment and data) and M2 (fine-tuning) done; M3 (benchmark harness) next.** The fine-tuned DistilBERT reaches **92.4% test accuracy** (macro-F1 0.924) on Banking77, trained on an RTX 4050 Laptop GPU ([results file](benchmarks/results/2026-12-10_1654_rtx4050_training_pytorch_fp16.json), [error analysis](docs/ERROR_ANALYSIS.md)). See [`docs/PLAN.md`](docs/PLAN.md) for milestones.

## Results

*Filled in only from measured runs. Every number will link to a results file in [`benchmarks/results/`](benchmarks/results/).*

| Hardware | Backend | Precision | Model size (MiB) | p50 latency, batch 1 (ms) | p95 latency, batch 1 (ms) | Throughput, batch 32 (msgs/s) | Test accuracy |
|---|---|---|---|---|---|---|---|
| Apple M1 CPU | PyTorch | FP32 | | | | | |
| Apple M1 CPU | ONNX Runtime | FP32 | | | | | |
| Apple M1 CPU | ONNX Runtime | INT8 | | | | | |
| Apple M1 CPU | OpenVINO | FP32 | | | | | |
| Apple M1 CPU | C++ ONNX Runtime | FP32 | | | | | |
| RTX 4050 Laptop | PyTorch CUDA | FP32 | | | | | |
| RTX 4050 Laptop | PyTorch CUDA | FP16 | | | | | |
| RTX 4050 Laptop | ONNX Runtime CUDA | FP32 | | | | | |
| RTX 4050 Laptop | ONNX Runtime CUDA | FP16 | | | | | |
| RTX 4050 Laptop | ONNX Runtime TensorRT | FP16 | | | | | |

Latency and throughput are **model only** (tokenization not included). End-to-end numbers (tokenize + model) are in each results file. Speedups are always against PyTorch FP32 on the same machine.

How these are measured: [`docs/BENCHMARKING.md`](docs/BENCHMARKING.md).

## Planned architecture

```
                     training/ (RTX 4050, PyTorch, FP16)
                               │
                     fine-tuned DistilBERT checkpoint
                               │
                      export → model.onnx ──► INT8 / FP16 variants
                               │
        ┌──────────────────────┼──────────────────────────┐
        ▼                      ▼                          ▼
  benchmark harness      C++ client (cpp/)        FastAPI server (serving/)
  (src/intent_router)    ONNX Runtime C++ API     micro-batching queue
  PyTorch / ORT /        + WordPiece tokenizer    ONNX Runtime session
  OpenVINO / TensorRT                             Docker, Locust load test
        │                      │                          │
        └──────────► benchmarks/results/*.json ◄──────────┘
                               │
                       README results table
                               │
              CI: lint, tests, parity, accuracy gate
```

## Repository layout

```
docs/                 plan, design decisions, benchmarking rules, glossary, data card, setup
src/intent_router/    Python package: data, tokenization, backends, benchmark harness
training/             fine-tuning script and notebook
cpp/                  C++ ONNX Runtime client and tokenizer
serving/              FastAPI app, batcher, Dockerfile, load test
benchmarks/           configs and results (JSON)
tests/                unit, parity and accuracy-gate tests
```

## Data and attribution

This project uses the **Banking77** dataset by PolyAI, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):

> Iñigo Casanueva, Tadas Temčinas, Daniela Gerz, Matthew Henderson, Ivan Vulić. *Efficient Intent Detection with Dual Sentence Encoders.* Proceedings of the 2nd Workshop on NLP for ConvAI, ACL 2020. [arXiv:2003.04807](https://arxiv.org/abs/2003.04807)

Dataset: [huggingface.co/datasets/PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77). Details in [`docs/DATA.md`](docs/DATA.md).

Base model: [`distilbert-base-uncased`](https://huggingface.co/distilbert/distilbert-base-uncased) (Apache 2.0).

## License

Code: MIT (see [`LICENSE`](LICENSE)). Dataset and base model keep their own licenses above.
