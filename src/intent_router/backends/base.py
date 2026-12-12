"""The interface every inference backend implements (D-17).

The harness only ever talks to a backend through these methods, so PyTorch, ONNX Runtime,
OpenVINO and TensorRT are all timed by exactly the same code.

    backend.load()                    # once; timed separately as load time
    inputs = backend.prepare(texts)   # tokenize (not part of the "model only" number)
    logits = backend.run(inputs)      # the model only: this is what latency measures
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class Backend(ABC):
    """One way of running the model: an engine on a device at a precision."""

    #: Short name used in results file names, for example "pytorch" or "pytorch-cuda".
    name: str = ""
    #: "fp32", "fp16" or "int8".
    precision: str = ""

    @abstractmethod
    def load(self) -> None:
        """Load the model and get it ready to run. Called once, before any timing."""

    @abstractmethod
    def prepare(self, texts: list[str]) -> Any:
        """Turn raw messages into model inputs (tokenize, pad to the longest in the batch)."""

    @abstractmethod
    def run(self, inputs: Any) -> np.ndarray:
        """Run the model and return logits, shape (batch, 77), as a NumPy array in CPU memory.

        Returning CPU memory means the result is really finished when run() returns, even on
        a GPU (whose work is otherwise asynchronous), so the timer measures the full call.
        """

    def predict(self, texts: list[str]) -> np.ndarray:
        """Tokenize and run: the end-to-end path a real request takes."""
        return self.run(self.prepare(texts))

    def settings(self) -> dict[str, Any]:
        """Backend-specific settings to record in the results file (threads, FP16 method...)."""
        return {}
