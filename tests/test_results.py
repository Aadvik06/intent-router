"""Results-file tests: when a run counts as "dirty" (uncommitted changes at run time).

Uses a throwaway git repo in a temporary folder, so the real repo's state does not matter.
"""

from __future__ import annotations

import subprocess

import pytest

from intent_router import results


def git(repo, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", *args],
        cwd=repo, check=True, capture_output=True,
    )  # fmt: skip


@pytest.fixture
def repo(tmp_path, monkeypatch):
    (tmp_path / "benchmarks" / "results").mkdir(parents=True)
    (tmp_path / "code.py").write_text("x = 1\n")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "first")
    monkeypatch.setattr(results, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(results, "RESULTS_DIR", tmp_path / "benchmarks" / "results")
    return tmp_path


def test_clean_repo_is_not_dirty(repo):
    assert not results.git_commit().endswith("-dirty")


def test_new_result_file_does_not_make_the_run_dirty(repo):
    # A results file from an earlier run in the same session (the case this rule is for).
    (repo / "benchmarks" / "results" / "2026-12-15_2245_m1_benchmark_x_fp32.json").write_text("{}")
    assert not results.git_commit().endswith("-dirty")


def test_changed_code_still_makes_the_run_dirty(repo):
    (repo / "code.py").write_text("x = 2\n")
    assert results.git_commit().endswith("-dirty")


def test_new_file_outside_results_still_makes_the_run_dirty(repo):
    (repo / "new_module.py").write_text("y = 1\n")
    assert results.git_commit().endswith("-dirty")
