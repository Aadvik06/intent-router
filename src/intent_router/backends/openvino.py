"""OpenVINO backend (M4, D-17): runs the same exported .onnx file on the CPU.

OpenVINO is Intel's inference engine. It reads the ONNX file into its own graph format,
then "compiles" it for one device: it fuses operations and picks CPU kernels for that exact
processor (on the M1 through its ARM plug-in). Like ONNX Runtime, no Python runs inside the
model. Docs: https://docs.openvino.ai/

Precision: OpenVINO's CPU plug-in may run a model in a lower precision than the file holds
(FP16 on some ARM CPUs, BF16 on some Intel ones) unless told otherwise. This backend always
sets the inference precision hint to FP32 and records the precision actually in use, plus
what the plug-in would have chosen by default (docs/BENCHMARKING.md).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import openvino as ov
import openvino.properties as props
import openvino.properties.hint as hints
from transformers import AutoTokenizer

from intent_router.backends.base import Backend
from intent_router.config import REPO_ROOT


class OpenVinoBackend(Backend):
    name = "openvino"

    def __init__(
        self,
        model_path: Path,
        precision: str = "fp32",
        threads: int | None = None,
        max_length: int = 128,
    ) -> None:
        if precision != "fp32":
            raise ValueError(f"the OpenVINO backend runs FP32 only, got {precision!r}")
        self.model_path = Path(model_path)
        self.device = "cpu"
        self.precision = precision
        self.threads = threads
        self.max_length = max_length
        self.core = ov.Core()
        self.compiled: Any = None
        self.request: Any = None
        self.tokenizer: Any = None
        self.default_precision: str | None = None

    def load(self) -> None:
        model = self.core.read_model(str(self.model_path))
        # What the CPU plug-in picks with no hint: recorded, never used for timing.
        self.default_precision = self.core.get_property(
            "CPU", hints.inference_precision
        ).get_type_name()
        config: dict[Any, Any] = {
            hints.inference_precision: ov.Type.f32,  # true FP32 maths, whatever the default
            # LATENCY with one stream: one request at a time uses all its threads, the same
            # shape of work as the other backends (no requests running side by side).
            hints.performance_mode: hints.PerformanceMode.LATENCY,
            props.num_streams: 1,
        }
        if self.threads is not None:
            config[props.inference_num_threads] = self.threads
        self.compiled = self.core.compile_model(model, "CPU", config)
        in_use = self.compiled.get_property(hints.inference_precision)
        if in_use != ov.Type.f32:
            raise RuntimeError(f"asked for FP32 inference, OpenVINO is using {in_use}")
        self.request = self.compiled.create_infer_request()
        # The tokenizer files are saved next to the .onnx file by the export.
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path.parent)

    def prepare(self, texts: list[str]) -> dict[str, np.ndarray]:
        enc = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="np"
        )
        return {k: enc[k].astype(np.int64) for k in ("input_ids", "attention_mask")}

    def run(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        """Logits as a NumPy array in CPU memory. The request reuses its output buffer on the
        next call, so the logits are copied out (at most 32 x 77 floats: negligible)."""
        result = self.request.infer(inputs)
        return np.array(result[self.compiled.output("logits")], copy=True)

    def settings(self) -> dict[str, Any]:
        try:
            model = self.model_path.resolve().relative_to(REPO_ROOT).as_posix()
        except ValueError:
            model = self.model_path.name  # outside the repo: no local paths in results
        size = round(self.model_path.stat().st_size / 2**20, 1)
        out: dict[str, Any] = {
            "device": self.device,
            "openvino_device": "CPU",
            "cpu_name": self.core.get_property("CPU", props.device.full_name),
            "model_file": model,
            "model_file_mib": size,
            "model_size_mib": size,
            "threads": self.threads,
            "max_seq_length": self.max_length,
        }
        if self.compiled is not None:
            out.update(
                {
                    "inference_precision": self.compiled.get_property(
                        hints.inference_precision
                    ).get_type_name(),
                    "default_inference_precision": self.default_precision,
                    "performance_mode": str(self.compiled.get_property(hints.performance_mode)),
                    "num_streams": int(self.compiled.get_property(props.num_streams)),
                    "threads_in_use": self.compiled.get_property(props.inference_num_threads),
                }
            )
        return out
