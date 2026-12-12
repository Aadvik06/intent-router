"""Export the fine-tuned checkpoint to ONNX (M4, D-4).

ONNX is a standard file format for models: a graph of operations (MatMul, Softmax, ...) plus
the weights. Export once here, and every other engine (ONNX Runtime, OpenVINO, TensorRT, the
C++ client) loads the same file.

The export traces the model with example inputs, so two settings matter:
- dynamic axes: batch size and sequence length are left open ("batch", "sequence"), so one
  file accepts any batch size and any message length up to max_seq_length;
- a wrapper returns only the logits, so the graph has one plain output named "logits".

Usage:
    python -m intent_router.export              # refuses to overwrite an existing file
    python -m intent_router.export --overwrite
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import onnx
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from intent_router.config import REPO_ROOT, load_config
from intent_router.parity import file_sha256
from intent_router.results import git_commit

INPUT_NAMES = ["input_ids", "attention_mask"]
OUTPUT_NAMES = ["logits"]


class LogitsOnly(torch.nn.Module):
    """The classifier with a plain interface: two integer tensors in, logits out."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def onnx_paths() -> tuple[Path, Path]:
    cfg = load_config()["export"]
    out_dir = REPO_ROOT / cfg["dir"]
    return out_dir, out_dir / cfg["fp32"]


def export(checkpoint: Path, out_path: Path, opset: int, max_length: int) -> None:
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint).eval()

    # Example input: two messages of different lengths, so the padding path is traced too.
    example = tokenizer(
        ["my card has not arrived yet", "how long does a transfer from another country take?"],
        padding=True, truncation=True, max_length=max_length, return_tensors="pt",
    )  # fmt: skip
    args = (example["input_ids"], example["attention_mask"])

    # Both inputs share the same two dynamic sizes.
    batch = torch.export.Dim("batch", min=1, max=1024)
    sequence = torch.export.Dim("sequence", min=1, max=max_length)
    shapes = {name: {0: batch, 1: sequence} for name in INPUT_NAMES}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            LogitsOnly(model).eval(),  # wrapper starts in training mode; eval to match the model
            args,
            str(out_path),
            input_names=INPUT_NAMES,
            output_names=OUTPUT_NAMES,
            opset_version=opset,
            dynamo=True,
            dynamic_shapes=shapes,
            external_data=False,  # one self-contained file (the model is far below 2 GB)
        )
    strip_debug_metadata(out_path)
    # The tokenizer goes next to the model, so this folder alone is enough to run it
    # (the Mac, the published release and CI do not need the PyTorch checkpoint).
    tokenizer.save_pretrained(out_path.parent)


def strip_debug_metadata(path: Path) -> None:
    """Remove per-operation debug notes (which Python module each node came from).

    They change with how the export is started (`__main__` vs `intent_router.export`), so
    the same model would get a different file checksum. No engine reads them.
    """
    model = onnx.load(str(path))
    for node in model.graph.node:
        del node.metadata_props[:]
    onnx.save(model, str(path))


def describe(path: Path) -> dict:
    """Inputs, outputs and opset as written in the file, after ONNX's own validity check."""
    onnx.checker.check_model(str(path), full_check=True)  # raises if the file is invalid
    model = onnx.load(str(path), load_external_data=False)

    def io(values) -> dict:
        return {
            v.name: [d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim]
            for v in values
        }

    return {
        "inputs": io(model.graph.input),
        "outputs": io(model.graph.output),
        "opset": max(o.version for o in model.opset_import if o.domain in ("", "ai.onnx")),
        "nodes": len(model.graph.node),
        "size_mib": round(path.stat().st_size / 2**20, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--overwrite", action="store_true", help="replace an existing file")
    args = parser.parse_args()

    cfg = load_config()
    checkpoint = REPO_ROOT / cfg["training"]["output_dir"]
    out_dir, out_path = onnx_paths()
    if out_path.exists() and not args.overwrite:
        raise SystemExit(f"{out_path} already exists. Pass --overwrite to replace it.")

    print(f"Exporting {checkpoint.relative_to(REPO_ROOT)} to {out_path.relative_to(REPO_ROOT)}")
    export(checkpoint, out_path, cfg["export"]["opset"], cfg["model"]["max_seq_length"])
    info = describe(out_path)

    export_info = {
        "git_commit": git_commit(),
        "exporter": "torch.onnx.export (dynamo=True)",
        "torch": torch.__version__,
        "onnx": onnx.__version__,
        "checkpoint_sha256": file_sha256(checkpoint / "model.safetensors"),
        "onnx_sha256": file_sha256(out_path),
        **info,
    }
    (out_dir / "export_info.json").write_text(json.dumps(export_info, indent=2) + "\n", "utf-8")
    print(json.dumps(export_info, indent=2))


if __name__ == "__main__":
    main()
