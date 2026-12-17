"""Cut the CI reference subset from the full parity reference (D-13).

Picks `subset_size` test messages with a fixed seed and saves their PyTorch FP32 logits,
labels and row IDs to `tests/fixtures/` (committed). No message text is saved: CI reads the
text from Banking77 at the pinned revision by row ID, so no dataset goes into git.

Nothing is re-run here; the numbers are copied from the full reference, so the subset
can never disagree with it. Regenerate both whenever the model changes.

Usage:
    python -m intent_router.subset            # refuses to overwrite an existing file
    python -m intent_router.subset --overwrite
"""

from __future__ import annotations

import argparse
from datetime import datetime

import numpy as np

from intent_router.config import REPO_ROOT, load_config
from intent_router.parity import file_sha256, load_reference, reference_path, save_reference
from intent_router.results import git_commit


def pick(n_total: int, size: int, seed: int) -> np.ndarray:
    """Positions of the subset within the test set, sorted, chosen by a seeded generator."""
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_total, size=size, replace=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--overwrite", action="store_true", help="replace an existing file")
    args = parser.parse_args()

    cfg = load_config()["parity"]
    out = REPO_ROOT / cfg["subset"]
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out.relative_to(REPO_ROOT)} already exists. Pass --overwrite.")

    full_path = reference_path()
    full = load_reference(full_path)
    idx = pick(len(full["labels"]), cfg["subset_size"], cfg["subset_seed"])
    logits, labels = full["logits"][idx], full["labels"][idx]
    accuracy = float((logits.argmax(axis=1) == labels).mean())

    src = full["meta"]
    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "source": cfg["reference"],
        "source_sha256": file_sha256(full_path),
        "subset_size": int(cfg["subset_size"]),
        "subset_seed": int(cfg["subset_seed"]),
        "sampler": "numpy.random.default_rng(seed).choice(n, size, replace=False), sorted",
        "accuracy": accuracy,
        # Copied from the full reference, so the subset says which model made it.
        **{k: src[k] for k in ("backend", "device", "precision", "torch",
                               "checkpoint_sha256", "dataset_revision")},
    }  # fmt: skip
    save_reference(out, logits, labels, full["row_ids"][idx], meta)
    print(f"{len(idx)} messages, {len(set(labels.tolist()))} of 77 intents, PyTorch accuracy "
          f"{accuracy:.4f} on the subset")  # fmt: skip
    print(f"Wrote {out.relative_to(REPO_ROOT)} ({out.stat().st_size / 1024:.0f} KiB, "
          f"sha256 {file_sha256(out)[:16]}...)")  # fmt: skip


if __name__ == "__main__":
    main()
