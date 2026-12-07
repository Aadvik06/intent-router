# cpp

C++ inference client (milestone M6).

- CMake project linking the prebuilt ONNX Runtime release (macOS arm64 first).
- A minimal WordPiece tokenizer, checked token-for-token against the Python tokenizer on the whole test set.
- A CLI that prints intent + confidence for a message, and a `--bench` mode that reports p50/p95 like the Python harness.

Build output and the ONNX Runtime download stay out of git. No code yet.
