"""FP16 copy of the exported ONNX model, for the GPU (M4 step 7).

FP16 ("half precision") stores each number in 16 bits instead of 32. The file is half the
size, and NVIDIA GPUs run FP16 matrix maths on their Tensor Cores, much faster than FP32.
The cost is precision: about 3 significant digits instead of 7, so results must pass the
FP16 parity rule (at least 99% label agreement with PyTorch FP32, docs/BENCHMARKING.md).

The conversion uses ONNX Runtime's own float16 tool, which rewrites every FP32 weight and
operation as FP16. `keep_io_types=True` keeps the inputs and the logits output in their
original types (Cast nodes are added at the edges), so callers see the same interface as
the FP32 file. Docs: https://onnxruntime.ai/docs/performance/model-optimizations/float16.html

Usage:
    python -m intent_router.fp16 [--overwrite]   # writes models/onnx/model.fp16.onnx
"""

from __future__ import annotations

import argparse
import collections
import json

import onnx
import onnxruntime
from onnxruntime.transformers.float16 import convert_float_to_float16

from intent_router.config import REPO_ROOT, load_config
from intent_router.parity import file_sha256
from intent_router.results import git_commit

SETTINGS = {
    "method": "onnxruntime.transformers.float16.convert_float_to_float16",
    "keep_io_types": True,
    "other_options": "default",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--overwrite", action="store_true", help="replace an existing file")
    args = parser.parse_args()

    cfg = load_config()
    out_dir = REPO_ROOT / cfg["export"]["dir"]
    fp32_path, fp16_path = out_dir / cfg["export"]["fp32"], out_dir / cfg["export"]["fp16"]
    if not fp32_path.exists():
        raise SystemExit(f"{fp32_path} not found: run python -m intent_router.export first")
    if fp16_path.exists() and not args.overwrite:
        raise SystemExit(f"{fp16_path} already exists. Pass --overwrite to replace it.")

    print(f"Converting {fp32_path.name} -> {fp16_path.name} (FP16, keep_io_types)")
    model = convert_float_to_float16(onnx.load(str(fp32_path)), keep_io_types=True)
    onnx.save(model, str(fp16_path))
    onnx.checker.check_model(str(fp16_path))

    ops = collections.Counter(node.op_type for node in model.graph.node)
    info = {
        "git_commit": git_commit(),
        "onnxruntime": onnxruntime.__version__,
        "onnx": onnx.__version__,
        "settings": SETTINGS,
        "input_sha256": file_sha256(fp32_path),
        "fp16_sha256": file_sha256(fp16_path),
        "size_mib": round(fp16_path.stat().st_size / 2**20, 1),
        "fp32_size_mib": round(fp32_path.stat().st_size / 2**20, 1),
        # Cast nodes convert between FP32 and FP16; with keep_io_types they sit at the edges.
        "cast_nodes": ops["Cast"],
        "nodes": sum(ops.values()),
    }
    (out_dir / "fp16_info.json").write_text(json.dumps(info, indent=2) + "\n", "utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
