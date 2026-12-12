"""Paths and settings, loaded from config.toml next to this file."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parent
# src/intent_router/ -> src/ -> repo root. Assumes an editable install (pip install -e .).
REPO_ROOT = PACKAGE_DIR.parents[1]

DATA_DIR = REPO_ROOT / "data"  # git-ignored dataset cache
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
BENCH_CONFIG_PATH = REPO_ROOT / "benchmarks" / "bench.toml"
LABELS_PATH = PACKAGE_DIR / "labels.json"  # committed (D-11)


def load_config() -> dict[str, Any]:
    """Read config.toml and return it as a nested dict."""
    with open(PACKAGE_DIR / "config.toml", "rb") as f:
        return tomllib.load(f)


def load_bench_config() -> dict[str, Any]:
    """Read benchmarks/bench.toml (benchmark harness settings, M3)."""
    with open(BENCH_CONFIG_PATH, "rb") as f:
        return tomllib.load(f)
