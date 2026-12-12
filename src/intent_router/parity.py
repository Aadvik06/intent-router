"""Parity: does a backend give the same answers as the PyTorch FP32 reference? (D-19)

Rules from docs/BENCHMARKING.md, on the full test set:
- FP32 backends: predicted labels match on 100% of messages, and the largest absolute logit
  difference is below 1e-3.
- FP16 / INT8 backends: predicted labels match on at least 99% of messages.

Hard rule 4: a backend is not "working" until it passes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from intent_router.config import REPO_ROOT, load_config


@dataclass(frozen=True)
class Rule:
    min_label_agreement: float
    max_abs_logit_diff: float | None  # None: not part of the rule (low-precision backends)


RULES = {
    "fp32": Rule(min_label_agreement=1.0, max_abs_logit_diff=1e-3),
    "fp16": Rule(min_label_agreement=0.99, max_abs_logit_diff=None),
    "int8": Rule(min_label_agreement=0.99, max_abs_logit_diff=None),
}


def reference_path() -> Path:
    return REPO_ROOT / load_config()["parity"]["reference"]


def compare(logits: np.ndarray, reference: np.ndarray) -> dict[str, Any]:
    """How closely `logits` follow the reference, message by message (same order, same shape)."""
    if logits.shape != reference.shape:
        raise ValueError(f"shape {logits.shape} does not match the reference {reference.shape}")
    agree = logits.argmax(axis=1) == reference.argmax(axis=1)
    diff = np.abs(logits.astype(np.float64) - reference.astype(np.float64))
    return {
        "label_agreement": float(agree.mean()),
        "disagreements": int((~agree).sum()),
        "max_abs_logit_diff": float(diff.max()),
        "mean_abs_logit_diff": float(diff.mean()),
    }


def check(comparison: dict[str, Any], precision: str) -> dict[str, Any]:
    """Apply the rule for this precision. Returns the rule used and whether it passed."""
    rule = RULES[precision]
    passed = comparison["label_agreement"] >= rule.min_label_agreement
    if rule.max_abs_logit_diff is not None:
        passed = passed and comparison["max_abs_logit_diff"] < rule.max_abs_logit_diff
    return {
        "rule": {
            "min_label_agreement": rule.min_label_agreement,
            "max_abs_logit_diff": rule.max_abs_logit_diff,
        },
        "passed": bool(passed),
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_reference(path: Path, logits: np.ndarray, labels, row_ids, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        logits=logits.astype(np.float32),
        labels=np.asarray(labels, dtype=np.int64),
        row_ids=np.asarray(row_ids, dtype=np.int64),
        meta=np.array(json.dumps(meta)),
    )


def load_reference(path: Path) -> dict[str, Any]:
    with np.load(path) as data:
        return {
            "logits": data["logits"],
            "labels": data["labels"],
            "row_ids": data["row_ids"],
            "meta": json.loads(str(data["meta"])),
        }
