"""ONNX Runtime backend (M4, D-17): runs the exported .onnx file.

ONNX Runtime is an inference-only engine for ONNX files. When it loads a file it rewrites
the graph (constant folding, merging several small operations into one "fused" operation)
and then runs it without Python in the loop, which is where its speed over PyTorch eager
mode comes from. Docs: https://onnxruntime.ai/docs/

The hardware is chosen by the "execution provider", a plug-in for one kind of device:
- "cpu"  -> CPUExecutionProvider   (results name `onnxruntime`)
- "cuda" -> CUDAExecutionProvider  (results name `onnxruntime-cuda`)
TensorRT is added in step 7.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from intent_router.backends.base import Backend
from intent_router.config import REPO_ROOT

PROVIDERS = {
    "cpu": ["CPUExecutionProvider"],
    # use_tf32 "0": true FP32 matrix maths. The CUDA provider turns TF32 (a lower-precision
    # format on Ampere/Ada GPUs) on by default; with it on, logits differed from PyTorch FP32
    # by up to 8.15e-3 on the RTX 4050, failing the 1e-3 FP32 parity rule (1.29e-5 with it off).
    "cuda": [("CUDAExecutionProvider", {"use_tf32": "0"}), "CPUExecutionProvider"],
}
NAMES = {"cpu": "onnxruntime", "cuda": "onnxruntime-cuda"}


class OnnxRuntimeBackend(Backend):
    def __init__(
        self,
        model_path: Path,
        device: str = "cpu",
        precision: str = "fp32",
        threads: int | None = None,
        max_length: int = 128,
    ) -> None:
        if device not in PROVIDERS:
            raise ValueError(f"device must be one of {sorted(PROVIDERS)}, got {device!r}")
        self.model_path = Path(model_path)
        self.device = device
        self.precision = precision  # set by which .onnx file is loaded, recorded here
        self.name = NAMES[device]
        self.threads = threads
        self.max_length = max_length
        self.session: ort.InferenceSession | None = None
        self.tokenizer: Any = None

    def load(self) -> None:
        options = ort.SessionOptions()
        # All graph rewrites on: constant folding, operator fusion (for example LayerNorm,
        # GELU and attention patterns merged into single fast kernels).
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if self.threads is not None:
            # Threads inside one operation (like torch.set_num_threads); recorded.
            options.intra_op_num_threads = self.threads
        # Run operations one after another (no parallel branches): steady, comparable timing.
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.inter_op_num_threads = 1

        if self.device == "cuda" and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()  # use the CUDA/cuDNN libraries installed with torch
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=options, providers=PROVIDERS[self.device]
        )
        wanted = PROVIDERS[self.device][0]
        wanted = wanted[0] if isinstance(wanted, tuple) else wanted
        if self.session.get_providers()[0] != wanted:
            raise RuntimeError(f"wanted {wanted}, got {self.session.get_providers()}")
        # The tokenizer files are saved next to the .onnx file by the export.
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path.parent)

    def prepare(self, texts: list[str]) -> dict[str, np.ndarray]:
        enc = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="np"
        )
        return {k: enc[k].astype(np.int64) for k in ("input_ids", "attention_mask")}

    def run(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        """Inputs and logits are NumPy arrays in CPU memory; with CUDA, ONNX Runtime copies
        them to and from the GPU inside this call, the same work PyTorch's run() does."""
        (logits,) = self.session.run(["logits"], inputs)
        return logits

    def settings(self) -> dict[str, Any]:
        try:
            model = self.model_path.resolve().relative_to(REPO_ROOT).as_posix()
        except ValueError:
            model = self.model_path.name  # outside the repo: no local paths in results
        out: dict[str, Any] = {
            "device": self.device,
            "model_file": model,
            "model_file_mib": round(self.model_path.stat().st_size / 2**20, 1),
            "model_size_mib": round(self.model_path.stat().st_size / 2**20, 1),
            "threads": self.threads,
            "inter_op_threads": 1,
            "graph_optimization_level": "ORT_ENABLE_ALL",
            "execution_mode": "ORT_SEQUENTIAL",
            "max_seq_length": self.max_length,
        }
        if self.session is not None:
            out["providers_in_use"] = self.session.get_providers()
            if self.device == "cuda":
                cuda_options = self.session.get_provider_options()["CUDAExecutionProvider"]
                out["tf32"] = cuda_options["use_tf32"] == "1"
        return out
