"""Make the parity reference: PyTorch FP32 logits on the full test set, on the CPU (D-19).

Run once per checkpoint. Every benchmark then compares its own logits with this file. The
run is not timed (speed does not matter here, only the answers), so any machine works.

Usage:
    python -m intent_router.reference            # refuses to overwrite an existing file
    python -m intent_router.reference --overwrite
"""

from __future__ import annotations

import argparse
from datetime import datetime

import torch

from intent_router.backends.pytorch import PyTorchBackend
from intent_router.bench.harness import accuracy_pass
from intent_router.config import REPO_ROOT, load_bench_config, load_config
from intent_router.data import load_splits
from intent_router.parity import file_sha256, reference_path, save_reference
from intent_router.results import git_commit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--overwrite", action="store_true", help="replace an existing file")
    args = parser.parse_args()

    out = reference_path()
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} already exists. Pass --overwrite to replace it.")

    cfg = load_config()
    checkpoint = REPO_ROOT / cfg["training"]["output_dir"]
    backend = PyTorchBackend(
        checkpoint, device="cpu", precision="fp32",
        threads=load_bench_config()["threads"], max_length=cfg["model"]["max_seq_length"],
    )  # fmt: skip
    backend.load()

    test = load_splits()["test"]
    print(f"Predicting {len(test)} test messages with PyTorch FP32 on the CPU...")
    metrics, logits = accuracy_pass(backend, list(test["text"]), list(test["label"]))

    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "backend": "pytorch",
        "device": "cpu",
        "precision": "fp32",
        "torch": torch.__version__,
        "checkpoint": cfg["training"]["output_dir"],
        "checkpoint_sha256": file_sha256(checkpoint / "model.safetensors"),
        "dataset_revision": cfg["data"]["revision"],
        **metrics,
    }
    save_reference(out, logits, test["label"], test["row_id"], meta)
    print(f"Accuracy {metrics['accuracy']:.6f} (M2: 0.924026), logits {logits.shape}")
    print(f"Wrote {out.relative_to(REPO_ROOT)} (sha256 {file_sha256(out)[:16]}...)")


if __name__ == "__main__":
    main()
