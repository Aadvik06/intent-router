"""Dynamic INT8 quantization of the exported ONNX model (M4, D-7).

Dynamic quantization stores each weight matrix as 8-bit integers plus FP32 scales and zero
points that map them back to real values. While the model runs, each layer's input is
converted to 8 bits on the fly, using the range of that very input ("dynamic"), so no
calibration data is needed. Matrix multiplies then run in integer arithmetic.
Docs: https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html

The settings used come from [quantize] in config.toml. ONNX Runtime's defaults failed the
99% parity rule (D-7), so `--select` scores the candidates written down in D-7 on the
VALIDATION split only and applies the selection rule from D-7 (hard rule 3).

Usage:
    python -m intent_router.quantize --select --machine rtx4050   # validation only
    python -m intent_router.quantize --overwrite                  # write model.int8.onnx
"""

from __future__ import annotations

import argparse
import collections
import json
import tempfile
from pathlib import Path
from typing import Any

import onnx
import onnxruntime
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process

from intent_router.config import REPO_ROOT, load_bench_config, load_config
from intent_router.parity import file_sha256
from intent_router.results import MACHINES, git_commit, write_result

# D-7 candidates. "changes" = how many settings differ from ONNX Runtime's defaults.
CANDIDATES: dict[str, dict[str, Any]] = {
    "defaults": {"per_channel": False, "op_types": [], "changes": 0},
    "A_per_channel": {"per_channel": True, "op_types": [], "changes": 1},
    "B_matmul_only": {"per_channel": False, "op_types": ["MatMul"], "changes": 1},
    "C_both": {"per_channel": True, "op_types": ["MatMul"], "changes": 2},
}
MIN_AGREEMENT = 0.99  # the INT8 parity rule in docs/BENCHMARKING.md


def quantize(fp32_path: Path, int8_path: Path, per_channel: bool, op_types: list[str]) -> None:
    """QInt8 weights, full 8-bit range; per_channel and op_types as given ([] = default)."""
    with tempfile.TemporaryDirectory() as tmp:
        prepared = Path(tmp) / "prepared.onnx"
        # Fills in tensor shapes and simplifies the graph, as the ONNX Runtime docs recommend
        # before quantizing. Its symbolic shape inference fails on this dynamo-exported graph
        # ("Incomplete symbolic shape inference"), so that one pass is skipped; ONNX's own
        # shape inference and the graph simplification still run. (auto_merge=True also
        # works but guesses that unproven sizes are equal.) Weight shapes, which is all
        # dynamic quantization needs, are fixed and known either way.
        quant_pre_process(str(fp32_path), str(prepared), skip_symbolic_shape=True)
        quantize_dynamic(
            str(prepared),
            str(int8_path),
            weight_type=QuantType.QInt8,
            per_channel=per_channel,
            reduce_range=False,
            op_types_to_quantize=op_types or None,  # None = ONNX Runtime's default list
        )


def describe_settings(per_channel: bool, op_types: list[str]) -> dict[str, Any]:
    return {
        "method": "onnxruntime.quantization.quantize_dynamic",
        "pre_process": "quant_pre_process(skip_symbolic_shape=True, other options default)",
        "weight_type": "QInt8",
        "per_channel": per_channel,
        "reduce_range": False,
        "op_types_to_quantize": op_types or "default",
    }


def op_counts(path: Path) -> dict[str, int]:
    model = onnx.load(str(path))
    return dict(collections.Counter(n.op_type for n in model.graph.node).most_common())


def select(machine: str) -> None:
    """Score every D-7 candidate on the validation split and apply the D-7 selection rule."""
    from intent_router.backends.onnxruntime import OnnxRuntimeBackend
    from intent_router.backends.pytorch import PyTorchBackend
    from intent_router.bench.harness import accuracy_pass
    from intent_router.data import load_splits
    from intent_router.parity import compare

    cfg = load_config()
    threads = load_bench_config()["threads"]
    max_len = cfg["model"]["max_seq_length"]
    validation = load_splits()["validation"]  # the test split is never loaded here
    texts, labels = list(validation["text"]), list(validation["label"])

    print(f"PyTorch FP32 on the CPU, {len(texts)} validation messages (the comparison point)")
    pytorch = PyTorchBackend(
        REPO_ROOT / cfg["training"]["output_dir"], device="cpu", threads=threads, max_length=max_len
    )
    pytorch.load()
    fp32_metrics, fp32_logits = accuracy_pass(pytorch, texts, labels)

    fp32_path = REPO_ROOT / cfg["export"]["dir"] / cfg["export"]["fp32"]
    rows = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, cand in CANDIDATES.items():
            out = Path(tmp) / f"{name}.onnx"
            quantize(fp32_path, out, cand["per_channel"], cand["op_types"])
            # Same tokenizer files as the FP32 model, next to the candidate file.
            for f in (REPO_ROOT / cfg["export"]["dir"]).glob("tokenizer*.json"):
                (Path(tmp) / f.name).write_bytes(f.read_bytes())
            backend = OnnxRuntimeBackend(out, device="cpu", precision="int8", threads=threads,
                                         max_length=max_len)  # fmt: skip
            backend.load()
            metrics, logits = accuracy_pass(backend, texts, labels)
            comparison = compare(logits, fp32_logits)
            rows[name] = {
                "settings": describe_settings(cand["per_channel"], cand["op_types"]),
                "changes_from_defaults": cand["changes"],
                "size_mib": round(out.stat().st_size / 2**20, 1),
                "validation": {**comparison, "accuracy": metrics["accuracy"]},
            }
            print(
                f"  {name:<14} agreement {comparison['label_agreement']:.4%} "
                f"({comparison['disagreements']} differ)  size {rows[name]['size_mib']} MiB"
            )

    # D-7 rule: fewest changes that reach 99%; then higher agreement; A wins an exact tie.
    passing = [n for n in CANDIDATES if n != "defaults"
               and rows[n]["validation"]["label_agreement"] >= MIN_AGREEMENT]  # fmt: skip
    order = list(CANDIDATES)
    chosen = min(
        passing,
        key=lambda n: (rows[n]["changes_from_defaults"],
                       -rows[n]["validation"]["label_agreement"], order.index(n)),
    ) if passing else None  # fmt: skip
    print(f"\nChosen by the D-7 rule: {chosen or 'none (no candidate reaches 99% on validation)'}")

    body = {
        "settings": {
            "split": "validation",
            "messages": len(texts),
            "comparison": "label agreement with PyTorch FP32 on the CPU",
            "min_label_agreement": MIN_AGREEMENT,
            "selection_rule": "D-7: fewest changes from defaults reaching the minimum; then "
            "higher agreement; A on an exact tie",
            "threads": threads,
        },
        "fp32_validation_accuracy": fp32_metrics["accuracy"],
        "candidates": rows,
        "chosen": chosen,
    }
    path = write_result("sweep", machine, "onnxruntime", "int8", body,
                        ["onnxruntime", "onnx", "torch", "transformers"])  # fmt: skip
    print(f"Wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--select", action="store_true", help="score D-7 candidates on validation")
    parser.add_argument("--machine", choices=sorted(MACHINES), help="needed with --select")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing file")
    args = parser.parse_args()

    cfg = load_config()
    if args.select:
        if not args.machine:
            parser.error("--select needs --machine")
        select(args.machine)
        return

    out_dir = REPO_ROOT / cfg["export"]["dir"]
    fp32_path, int8_path = out_dir / cfg["export"]["fp32"], out_dir / cfg["export"]["int8"]
    if not fp32_path.exists():
        raise SystemExit(f"{fp32_path} not found: run python -m intent_router.export first")
    if int8_path.exists() and not args.overwrite:
        raise SystemExit(f"{int8_path} already exists. Pass --overwrite to replace it.")

    q = cfg["quantize"]
    print(f"Quantizing {fp32_path.name} -> {int8_path.name} (dynamic INT8, {q})")
    quantize(fp32_path, int8_path, q["per_channel"], q["op_types"])
    onnx.checker.check_model(str(int8_path))

    ops = op_counts(int8_path)
    info = {
        "git_commit": git_commit(),
        "onnxruntime": onnxruntime.__version__,
        "settings": describe_settings(q["per_channel"], q["op_types"]),
        "input_sha256": file_sha256(fp32_path),
        "int8_sha256": file_sha256(int8_path),
        "size_mib": round(int8_path.stat().st_size / 2**20, 1),
        "fp32_size_mib": round(fp32_path.stat().st_size / 2**20, 1),
        # Integer and (de)quantize operators show what was actually quantized.
        "integer_ops": {k: v for k, v in ops.items() if "Integer" in k or "Quant" in k},
        "nodes": sum(ops.values()),
    }
    (out_dir / "quantize_info.json").write_text(json.dumps(info, indent=2) + "\n", "utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
