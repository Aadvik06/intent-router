"""ONNX Runtime backend (M4, D-17): runs the exported .onnx file.

ONNX Runtime is an inference-only engine for ONNX files. When it loads a file it rewrites
the graph (constant folding, merging several small operations into one "fused" operation)
and then runs it without Python in the loop, which is where its speed over PyTorch eager
mode comes from. Docs: https://onnxruntime.ai/docs/

The hardware is chosen by the "execution provider", a plug-in for one kind of device:
- "cpu"      -> CPUExecutionProvider       (results name `onnxruntime`)
- "cuda"     -> CUDAExecutionProvider      (results name `onnxruntime-cuda`)
- "tensorrt" -> TensorrtExecutionProvider  (results name `onnxruntime-tensorrt`)

TensorRT is NVIDIA's compiler for its GPUs: it turns the graph into an "engine" built for
this exact GPU, picking the fastest kernels and merging layers. It is given the FP32 file
with FP16 enabled, and only for the input shapes in a fixed profile (config [tensorrt]),
so the engine is built once, at load time, and never rebuilt during timing. With this
model the whole graph runs inside TensorRT (checked in ONNX Runtime's verbose log,
"All nodes placed on [TensorrtExecutionProvider]"). Docs:
https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from intent_router.backends.base import Backend
from intent_router.config import REPO_ROOT

CUDA_OPTIONS = {"use_tf32": "0"}
PROVIDERS: dict[str, list[Any]] = {
    "cpu": ["CPUExecutionProvider"],
    # use_tf32 "0": true FP32 matrix maths. The CUDA provider turns TF32 (a lower-precision
    # format on Ampere/Ada GPUs) on by default; with it on, logits differed from PyTorch FP32
    # by up to 8.15e-3 on the RTX 4050, failing the 1e-3 FP32 parity rule (1.29e-5 with it off).
    "cuda": [("CUDAExecutionProvider", CUDA_OPTIONS), "CPUExecutionProvider"],
    # TensorRT options are filled in per backend (precision, cache folder, shape profile).
    "tensorrt": [
        ("TensorrtExecutionProvider", {}),
        ("CUDAExecutionProvider", CUDA_OPTIONS),
        "CPUExecutionProvider",
    ],
}
NAMES = {"cpu": "onnxruntime", "cuda": "onnxruntime-cuda", "tensorrt": "onnxruntime-tensorrt"}


def tensorrt_options(precision: str, cfg: dict[str, Any], max_tokens: int) -> dict[str, Any]:
    """TensorRT provider options: FP16, engine and timing caches, explicit shape profile."""
    if precision != "fp16":
        raise ValueError(f"the TensorRT backend runs FP16 only, got {precision!r}")
    cache = str(REPO_ROOT / cfg["cache_dir"])

    def shapes(batch: int, tokens: int) -> str:
        # Format from the docs: "input_1:dim1xdim2,input_2:dim1xdim2".
        return f"input_ids:{batch}x{tokens},attention_mask:{batch}x{tokens}"

    return {
        "trt_fp16_enable": True,
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": cache,
        "trt_timing_cache_enable": True,
        "trt_timing_cache_path": cache,
        "trt_profile_min_shapes": shapes(cfg["min_batch"], cfg["min_tokens"]),
        "trt_profile_opt_shapes": shapes(cfg["opt_batch"], cfg["opt_tokens"]),
        "trt_profile_max_shapes": shapes(cfg["max_batch"], max_tokens),
    }


def cfg_path(path: str) -> str:
    try:
        return Path(path).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return Path(path).name


class OnnxRuntimeBackend(Backend):
    def __init__(
        self,
        model_path: Path,
        device: str = "cpu",
        precision: str = "fp32",
        threads: int | None = None,
        max_length: int = 128,
        tensorrt: dict[str, Any] | None = None,
    ) -> None:
        if device not in PROVIDERS:
            raise ValueError(f"device must be one of {sorted(PROVIDERS)}, got {device!r}")
        self.model_path = Path(model_path)
        self.device = device
        self.precision = precision  # set by which .onnx file is loaded, recorded here
        self.name = NAMES[device]
        self.threads = threads
        self.max_length = max_length
        self.providers = list(PROVIDERS[device])
        self.trt_options: dict[str, Any] | None = None
        if device == "tensorrt":
            if tensorrt is None:
                raise ValueError("the tensorrt device needs the [tensorrt] config section")
            self.trt_options = tensorrt_options(precision, tensorrt, max_length)
            self.providers[0] = ("TensorrtExecutionProvider", self.trt_options)
        self.engine_cache_existed: bool | None = None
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

        if self.device == "tensorrt":
            # Loads libnvinfer.so.10 from the tensorrt-cu13 package. Without it ONNX Runtime
            # cannot find TensorRT and silently falls back to CUDA (caught below).
            import tensorrt_libs  # noqa: F401

            cache = Path(self.trt_options["trt_engine_cache_path"])
            self.engine_cache_existed = any(cache.glob("*.engine"))
            cache.mkdir(parents=True, exist_ok=True)
        if self.device in ("cuda", "tensorrt") and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()  # use the CUDA/cuDNN libraries installed with torch
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=options, providers=self.providers
        )
        wanted = self.providers[0]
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
            if self.device in ("cuda", "tensorrt"):
                cuda_options = self.session.get_provider_options()["CUDAExecutionProvider"]
                out["tf32"] = cuda_options["use_tf32"] == "1"
        fp16_info = self.model_path.parent / "fp16_info.json"
        if self.precision == "fp16" and self.device == "cuda" and fp16_info.exists():
            # How the FP16 file was made (docs/BENCHMARKING.md), from python -m intent_router.fp16.
            info = json.loads(fp16_info.read_text("utf-8"))
            out["fp16_conversion"] = {
                k: info[k] for k in ("settings", "input_sha256", "fp16_sha256")
            }
        if self.device == "tensorrt":
            from importlib.metadata import version

            out["tensorrt"] = version("tensorrt-cu13")
            # Local paths stay out of results files: the cache folder is shown repo-relative.
            out["tensorrt_options"] = {
                k: (cfg_path(v) if k.endswith("_path") else v) for k, v in self.trt_options.items()
            }
            # Load time includes the engine build unless a cached engine existed.
            out["engine_cache_existed"] = self.engine_cache_existed
            # The weights as run are the TensorRT engine, not the FP32 file it was built from.
            engines = sorted(
                Path(self.trt_options["trt_engine_cache_path"]).glob("*.engine"),
                key=lambda e: e.stat().st_mtime,
            )
            if engines:
                out["engine_file_mib"] = round(engines[-1].stat().st_size / 2**20, 1)
                out["model_size_mib"] = out["engine_file_mib"]
        return out
