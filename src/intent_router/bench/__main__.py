"""Benchmark one backend and write a results file (M3; rules in docs/BENCHMARKING.md).

Usage:
    python -m intent_router.bench --backend pytorch --device cuda --precision fp16 --machine rtx4050
    python -m intent_router.bench --backend pytorch --device cpu --precision fp32 --machine m1

Add --dry-run to check everything works in about a minute: a few calls, one repeat, and no
results file. Settings come from benchmarks/bench.toml.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from typing import Any

import torch

from intent_router.backends.base import Backend
from intent_router.backends.pytorch import PyTorchBackend
from intent_router.bench.harness import BenchSettings, accuracy_pass, run_benchmark
from intent_router.config import REPO_ROOT, load_bench_config, load_config
from intent_router.data import load_splits
from intent_router.parity import check, compare, file_sha256, load_reference, reference_path
from intent_router.results import MACHINES, write_result

PACKAGES = ["torch", "transformers", "tokenizers", "numpy", "scikit-learn"]
# Engine versions recorded per backend. Both ONNX Runtime packages are listed: the CPU one
# (M1) and the GPU one (WSL) install under different names, and the other shows "not installed".
ENGINE_PACKAGES = {
    "pytorch": [],
    "onnxruntime": ["onnxruntime", "onnxruntime-gpu", "tensorrt-cu13"],
    "openvino": ["openvino"],
}
GPU_DEVICES = ("cuda", "tensorrt")
DRY_RUN = {"warmup": 2, "min_iterations": 5, "min_seconds": 0.0, "repeats": 1}


def make_backend(args: argparse.Namespace, threads: int) -> Backend:
    cfg = load_config()
    checkpoint = REPO_ROOT / cfg["training"]["output_dir"]
    if args.backend == "pytorch":
        if args.device == "tensorrt":
            raise SystemExit("--device tensorrt is for --backend onnxruntime")
        return PyTorchBackend(
            checkpoint, device=args.device, precision=args.precision, threads=threads,
            max_length=cfg["model"]["max_seq_length"],
        )  # fmt: skip
    if args.backend == "onnxruntime":
        # Imported here so machines without ONNX Runtime can still run the PyTorch benchmark.
        from intent_router.backends.onnxruntime import OnnxRuntimeBackend

        onnx_files = {p: cfg["export"][p] for p in ("fp32", "fp16", "int8")}
        if args.device == "tensorrt":
            if args.precision != "fp16":
                raise SystemExit("the TensorRT backend runs FP16 only (--precision fp16)")
            # TensorRT gets the FP32 file and makes its own FP16 engine.
            onnx_files["fp16"] = cfg["export"]["fp32"]
        elif args.precision == "fp16" and args.device != "cuda":
            raise SystemExit("FP16 ONNX runs on the GPU only (--device cuda)")
        if args.precision not in onnx_files:
            raise SystemExit(f"no ONNX file for precision {args.precision!r} yet")
        return OnnxRuntimeBackend(
            REPO_ROOT / cfg["export"]["dir"] / onnx_files[args.precision], device=args.device,
            precision=args.precision, threads=threads, max_length=cfg["model"]["max_seq_length"],
            tensorrt=cfg.get("tensorrt"),
        )  # fmt: skip
    if args.backend == "openvino":
        from intent_router.backends.openvino import OpenVinoBackend

        if args.device != "cpu" or args.precision != "fp32":
            raise SystemExit("the OpenVINO backend runs on the CPU in FP32 only")
        return OpenVinoBackend(
            REPO_ROOT / cfg["export"]["dir"] / cfg["export"]["fp32"], threads=threads,
            max_length=cfg["model"]["max_seq_length"],
        )  # fmt: skip
    raise SystemExit(f"unknown backend {args.backend!r}")


def gpu_state() -> dict[str, str] | None:
    """Temperature, clocks and power from nvidia-smi. Laptop GPUs slow down when hot, so
    this is recorded before and after timing. Returns None when there is no NVIDIA GPU."""
    fields = ["temperature.gpu", "clocks.sm", "clocks.max.sm", "power.draw", "pstate"]
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return None
    values = [v.strip() for v in out.splitlines()[0].split(",")]
    return dict(zip(fields, values, strict=True))


def parity_against_reference(logits, test, precision: str) -> dict[str, Any] | None:
    """Compare this run's test-set logits with the PyTorch FP32 reference (D-19)."""
    path = reference_path()
    if not path.exists():
        print(f"WARNING: no parity reference at {path.relative_to(REPO_ROOT)}; "
              "run python -m intent_router.reference first. Parity not recorded.")  # fmt: skip
        return None
    ref = load_reference(path)
    # Same messages in the same order, or the comparison means nothing.
    if list(ref["row_ids"]) != list(test["row_id"]) or list(ref["labels"]) != list(test["label"]):
        raise SystemExit("parity reference does not match the test set (row ids or labels differ)")
    comparison = compare(logits, ref["logits"])
    return {
        **comparison,
        **check(comparison, precision),
        "reference": {
            "path": path.relative_to(REPO_ROOT).as_posix(),
            "sha256": file_sha256(path),
            # Fingerprint of the answers themselves: unchanged if the file is regenerated.
            "logits_sha256": hashlib.sha256(ref["logits"].tobytes()).hexdigest(),
            "made_with": {k: ref["meta"][k] for k in ("backend", "device", "precision", "torch")},
            "checkpoint_sha256": ref["meta"]["checkpoint_sha256"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend", required=True, choices=sorted(ENGINE_PACKAGES))
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "tensorrt"])
    parser.add_argument("--precision", default="fp32", choices=["fp32", "fp16", "int8"])
    parser.add_argument("--machine", required=True, choices=sorted(MACHINES))
    parser.add_argument("--threads", type=int, help="CPU threads (default: bench.toml)")
    parser.add_argument("--dry-run", action="store_true", help="quick check, writes no file")
    args = parser.parse_args()

    if args.device in GPU_DEVICES and not torch.cuda.is_available():
        raise SystemExit("--device cuda asked for, but no CUDA GPU is available")

    bench_cfg = load_bench_config()
    overrides: dict[str, Any] = dict(DRY_RUN) if args.dry_run else {}
    if args.threads is not None:
        overrides["threads"] = args.threads
    settings = BenchSettings.from_config(bench_cfg, **overrides)
    backend = make_backend(args, settings.threads)

    test = load_splits()["test"]
    texts, labels = list(test["text"]), list(test["label"])

    print(f"Benchmarking {backend.name} {backend.precision} on {MACHINES[args.machine]}")
    gpu_before = gpu_state() if args.device in GPU_DEVICES else None
    timing = run_benchmark(
        backend, texts, settings, probe=gpu_state if args.device in GPU_DEVICES else None
    )
    probes = timing.pop("probes")

    print("Accuracy pass over the test set...")
    metrics, logits = accuracy_pass(backend, texts, labels)
    parity = parity_against_reference(logits, test, backend.precision)
    backend_settings = backend.settings()

    print(f"\n{backend.name} {backend.precision}: accuracy {metrics['accuracy']:.4f}, "
          f"macro-F1 {metrics['macro_f1']:.4f}")  # fmt: skip
    print("batch  model-only p50 / p95 (ms)   end-to-end p50 (ms)   model-only msgs/s"
          "   padded / real tokens")  # fmt: skip
    for bs, lat in timing["latency_ms"].items():
        e2e = timing["end_to_end"]["latency_ms"][bs]
        tput = timing["throughput_msgs_per_s"][bs]
        tok = timing["tokens"][bs]
        pad = f"{tok['padded_per_batch']:.0f} / {tok['real_per_batch']:.0f}" if tok else "-"
        print(f"{bs:>5}  {lat['p50']:10.3f} / {lat['p95']:<10.3f}  {e2e['p50']:16.3f}"
              f"  {tput:18.1f}   {pad:>20}")  # fmt: skip

    if parity is not None:
        verdict = "PASS" if parity["passed"] else "FAIL"
        print(
            f"Parity vs PyTorch FP32: {verdict}, "
            f"label agreement {parity['label_agreement']:.4%}, "
            f"max |logit diff| {parity['max_abs_logit_diff']:.2e}"
        )

    if args.dry_run:
        print("\nDry run: no results file written.")
        return

    body = {
        "run_mode": "native",
        "settings": {
            **settings.as_dict(),
            **backend_settings,
            "padding": "dynamic",
            # The main latency/throughput numbers are model only; "end_to_end" includes it.
            "includes_tokenization": False,
            "test_messages": len(texts),
            "dataset_revision": load_config()["data"]["revision"],
        },
        # Size of the weights as run (docs/BENCHMARKING.md): each backend reports its own.
        "model_size_mib": backend_settings.get("model_size_mib"),
        **metrics,
        "parity": parity,
        # nvidia-smi readings: before timing (GPU usually idle) and after each batch size.
        "gpu_state": {"before": gpu_before, "after_batch_size": probes} if gpu_before else None,
        **timing,
    }
    path = write_result("benchmark", args.machine, backend.name, backend.precision, body,
                        PACKAGES + ENGINE_PACKAGES[args.backend])  # fmt: skip
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
