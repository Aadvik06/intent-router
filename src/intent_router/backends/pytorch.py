"""PyTorch backend: the reference every other backend is compared with (M3, D-17).

One class, two settings:
- device: "cpu" (results name `pytorch`) or "cuda" (NVIDIA GPU, results name `pytorch-cuda`);
- precision: "fp32", or "fp16" on CUDA only, done with `model.half()` (D-17).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from intent_router.backends.base import Backend
from intent_router.config import REPO_ROOT


def blas_library() -> str:
    """BLAS_INFO from PyTorch's build settings, for example "accelerate" or "mkl"."""
    match = re.search(r"BLAS_INFO=([^,\s]+)", torch.__config__.show())
    return match.group(1) if match else "unknown"


class PyTorchBackend(Backend):
    def __init__(
        self,
        checkpoint: Path,
        device: str = "cpu",
        precision: str = "fp32",
        threads: int | None = None,
        max_length: int = 128,
    ) -> None:
        if device not in ("cpu", "cuda"):
            raise ValueError(f"device must be 'cpu' or 'cuda', got {device!r}")
        if precision not in ("fp32", "fp16"):
            raise ValueError(f"precision must be 'fp32' or 'fp16', got {precision!r}")
        if precision == "fp16" and device == "cpu":
            # CPUs are generally not faster in FP16, so this is not a row we measure.
            raise ValueError("fp16 is only supported on cuda")
        self.checkpoint = Path(checkpoint)
        self.device = torch.device(device)
        self.precision = precision
        self.name = "pytorch-cuda" if device == "cuda" else "pytorch"
        self.threads = threads
        self.max_length = max_length
        self.model: Any = None
        self.tokenizer: Any = None

    def load(self) -> None:
        if self.threads is not None:
            # CPU threads PyTorch uses inside one operation (for example one matrix multiply).
            # Fixed and recorded, because the thread count changes CPU speed a lot.
            torch.set_num_threads(self.threads)
        # True FP32 on NVIDIA GPUs: no TF32 shortcut for matrix multiplies or cuDNN.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
        model = AutoModelForSequenceClassification.from_pretrained(self.checkpoint)
        model.eval()  # dropout off: the same input always gives the same output
        model.to(self.device)
        if self.precision == "fp16":
            model.half()  # every weight and activation in FP16
        self.model = model

    def prepare(self, texts: list[str]) -> dict[str, torch.Tensor]:
        """Tokenize with dynamic padding. The tensors stay in CPU memory, like any request."""
        enc = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
        )
        return dict(enc)

    @torch.inference_mode()  # no gradient bookkeeping: inference only
    def run(self, inputs: dict[str, torch.Tensor]) -> np.ndarray:
        """Copy inputs to the device, run the model, copy logits back as FP32 NumPy.

        Both copies are part of the timed call, as they are for ONNX Runtime with CPU inputs,
        and `.cpu()` waits for the GPU to finish, so the timer covers all the work.
        """
        on_device = {k: v.to(self.device) for k, v in inputs.items()}
        logits = self.model(**on_device).logits
        return logits.float().cpu().numpy()

    def settings(self) -> dict[str, Any]:
        weights = self.checkpoint / "model.safetensors"
        try:
            checkpoint_path = self.checkpoint.resolve().relative_to(REPO_ROOT).as_posix()
        except ValueError:
            checkpoint_path = self.checkpoint.name  # outside the repo: no local paths in results
        out: dict[str, Any] = {
            "device": self.device.type,
            "checkpoint": checkpoint_path,
            "threads": torch.get_num_threads(),
            "fp16_method": "half" if self.precision == "fp16" else None,
            "tf32": False,
            # The matrix-maths library PyTorch was built with (Accelerate on macOS, MKL on
            # x86 Linux). It decides CPU speed at large batch sizes.
            "blas": blas_library(),
            "max_seq_length": self.max_length,
            "checkpoint_file_mib": round(weights.stat().st_size / 2**20, 1),
        }
        if self.model is not None:
            n_bytes = sum(p.numel() * p.element_size() for p in self.model.parameters())
            out["weights_in_memory_mib"] = round(n_bytes / 2**20, 1)
            # The weights as run: FP16 halves them even though the file on disk is FP32.
            out["model_size_mib"] = out["weights_in_memory_mib"]
        if self.device.type == "cuda":
            out["gpu"] = torch.cuda.get_device_name(self.device)
            out["cuda_runtime"] = torch.version.cuda
        return out
