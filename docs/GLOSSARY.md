# Glossary (plain language)

**Intent.** What the customer actually wants, however they phrase it. "My card still hasn't come" and "where's my new card?" are both `card_arrival`.

**Banking77.** A public dataset of about 13,000 bank support messages, each labelled with one of 77 intents.

**Fine-tuning.** Taking a model already trained on lots of general text (DistilBERT) and training it a little more on our labelled messages so it learns our 77 intents.

**DistilBERT.** A smaller, faster version of the BERT language model (about 66 million numbers, or "parameters"). Good accuracy for short text, small enough for a laptop.

**Tokenizer / WordPiece.** Models read numbers, not text. The tokenizer splits text into pieces from a fixed vocabulary ("unrecognized" → `un`, `##re`, `##co`, `##gni`, `##zed` with the `distilbert-base-uncased` tokenizer; `##` means "continues the previous piece") and maps each piece to an ID. WordPiece is the splitting method BERT-style models use.

**Logits.** The raw scores the model outputs, one per intent. The highest one is the prediction. Softmax turns them into probabilities that add up to 1 (our "confidence").

**PyTorch (eager mode).** The library the model is trained in. "Eager" means it runs operations one by one from Python, which is flexible but adds overhead.

**ONNX.** A standard file format for trained models, a bit like PDF for documents. Export once, then many different engines can run the same file.

**ONNX Runtime (ORT).** Microsoft's engine for running ONNX models. It only does inference, so it can optimize the graph (merge steps, drop unused parts) and run faster than PyTorch eager mode.

**Execution provider (EP).** The part of ONNX Runtime that runs on specific hardware: CPU EP, CUDA EP (NVIDIA GPU), TensorRT EP (NVIDIA's optimizer), and others. Same model, different EP.

**OpenVINO.** Intel's inference engine. It can load the same ONNX file and runs on many CPUs, including ARM.

**TensorRT.** NVIDIA's inference optimizer. It rebuilds the model into a plan tuned for a specific GPU, often the fastest option on NVIDIA hardware.

**CUDA.** NVIDIA's platform for running computations on its GPUs.

**FP32 / FP16 / INT8.** How each number in the model is stored. FP32 = 32-bit decimal (default). FP16 = 16-bit decimal (half the memory, fast on modern GPUs). INT8 = 8-bit whole number (a quarter of the memory; can be faster on CPUs that have fast INT8 instructions).

**Quantization.** Converting a model from FP32 to a smaller type like INT8. It shrinks the model and can speed it up, at a small accuracy cost that we measure.
- *Dynamic quantization:* weights are converted ahead of time; activations are converted on the fly. No calibration data needed.
- *Static quantization:* activations are converted using ranges learned from a small "calibration" set. More work, sometimes faster.

**Parity.** Checking that a new version of the model (ONNX, INT8, C++) gives the same answers as the original PyTorch model, within a small tolerance.

**Latency.** How long one request takes. **p50** = the median; **p95** = 95% of requests are faster than this (shows the slow tail); **p99** likewise.

**Throughput.** How many messages per second the system handles.

**Batching.** Running several messages through the model at once. Hardware does more work per step, so throughput goes up. **Micro-batching** in a server means briefly holding incoming requests (a few milliseconds) to group them, which raises throughput but adds a little latency.

**Padding / dynamic padding.** Messages in a batch must be the same length, so short ones are padded with filler tokens. Dynamic padding pads only up to the longest message in that batch, instead of a fixed length like 128, which saves work.

**Profiling.** Measuring where the time goes, for example which model operations (matrix multiplies, attention, normalization) take the most time.

**Warm-up.** The first few runs are slower (memory allocation, caches, GPU setup). Benchmarks run and discard warm-up iterations before timing.

**FastAPI.** A Python library for building web APIs. Turns the model into a URL that apps can send messages to.

**Docker.** Packages the app with everything it needs so it runs the same anywhere.

**WSL2.** Windows Subsystem for Linux. Runs a real Linux (Ubuntu) inside Windows; used on the RTX 4050 laptop for CUDA and Docker.

**Load test / Locust.** Simulating many users sending requests at once to see throughput and latency under pressure. Locust is a Python load-testing tool.

**CI (Continuous Integration) / GitHub Actions.** Automatic checks that run on every push. Here: lint, tests, parity and an accuracy gate.

**Accuracy gate.** A CI check that fails the build if model accuracy drops below a set threshold.

**Macro-F1.** An accuracy-style score averaged equally over all 77 intents, so rare intents count as much as common ones.
