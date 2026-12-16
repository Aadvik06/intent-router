"""Write result JSON files to benchmarks/results/ (format and naming: docs/BENCHMARKING.md, D-12).

Every number that appears in the README or docs must come from a file written here.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from intent_router.config import PACKAGE_DIR, REPO_ROOT, RESULTS_DIR

MACHINES = {
    "m1": "Apple M1 MacBook Air",
    "rtx4050": "RTX 4050 Laptop",
}


def git_commit() -> str:
    """Short commit hash, plus '-dirty' if there are uncommitted changes.

    Changes inside benchmarks/results/ do not count. Result files are outputs, not code: when
    several benchmarks run back to back, the first run's new file would otherwise mark every
    later run as dirty, even though the code that produced them is unchanged.
    """

    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        commit = run("rev-parse", "--short", "HEAD")
        results = RESULTS_DIR.relative_to(REPO_ROOT).as_posix()
        # ":(exclude)" is a git pathspec: every path in the repo except the results folder.
        dirty = bool(run("status", "--porcelain", "--", ".", f":(exclude){results}"))
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{commit}-dirty" if dirty else commit


def command_line() -> str:
    """The command that produced the result, without local paths (results files are public)."""
    script = Path(sys.argv[0]).resolve()
    if script.is_relative_to(PACKAGE_DIR):
        # A module run with `python -m`: intent_router/bench/__main__.py -> intent_router.bench
        parts = ["intent_router", *script.relative_to(PACKAGE_DIR).with_suffix("").parts]
        if parts[-1] == "__main__":
            parts.pop()
        program = f"python -m {'.'.join(parts)}"
    else:
        program = script.name
    return " ".join([program, *sys.argv[1:]])


def package_versions(packages: list[str]) -> dict[str, str]:
    out = {"python": platform.python_version()}
    for name in packages:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "not installed"
    return out


def write_result(
    experiment: str,
    machine: str,
    backend: str,
    precision: str,
    body: dict[str, Any],
    packages: list[str],
) -> Path:
    """Add the shared fields (date, commit, machine, OS, versions) to `body` and save it."""
    if machine not in MACHINES:
        raise ValueError(f"machine must be one of {sorted(MACHINES)}, got {machine!r}")

    now = datetime.now()
    record = {
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M"),
        "experiment": experiment,
        "git_commit": git_commit(),
        "machine": MACHINES[machine],
        # Includes the build number (Windows 11 reports itself as "Windows-10-10.0.22xxx").
        "os": platform.platform(),
        "backend": backend,
        "precision": precision,
        "versions": package_versions(packages),
        "command": command_line(),
        **body,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    name = f"{now:%Y-%m-%d_%H%M}_{machine}_{experiment}_{backend}_{precision}.json"
    path = RESULTS_DIR / name
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path
