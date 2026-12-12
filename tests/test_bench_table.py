"""M3 README table tests: newest file wins, speedups, empty planned rows, marker handling.

Uses small fake results files in a temporary folder, so no real runs are needed.
"""

from __future__ import annotations

import json

import pytest

from intent_router.bench.table import END, START, newest_results, render_table, replace_table


def write(folder, name, p50=2.0, p95=4.0, tput32=1000.0, accuracy=0.924, size=255.6):
    record = {
        "git_commit": "abc1234",
        "model_size_mib": size,
        "accuracy": accuracy,
        "latency_ms": {"1": {"p50": p50, "p95": p95, "p99": p95}},
        "throughput_msgs_per_s": {"32": tput32},
    }
    (folder / name).write_text(json.dumps(record), encoding="utf-8")


def test_newest_file_wins_and_other_experiments_are_ignored(tmp_path):
    write(tmp_path, "2026-12-11_1000_rtx4050_benchmark_pytorch-cuda_fp32.json", p50=9.0)
    write(tmp_path, "2026-12-11_2247_rtx4050_benchmark_pytorch-cuda_fp32.json", p50=2.0)
    (tmp_path / "2026-12-10_1654_rtx4050_training_pytorch_fp16.json").write_text("{}")
    results = newest_results(tmp_path)
    assert list(results) == [("rtx4050", "pytorch-cuda", "fp32")]
    path, record = results[("rtx4050", "pytorch-cuda", "fp32")]
    assert path.name.startswith("2026-12-11_2247") and record["latency_ms"]["1"]["p50"] == 2.0


def test_rows_speedup_and_links(tmp_path):
    write(tmp_path, "2026-12-11_2247_rtx4050_benchmark_pytorch-cuda_fp32.json", tput32=1445.4)
    write(tmp_path, "2026-12-11_2254_rtx4050_benchmark_pytorch-cuda_fp16.json",
          p50=2.254, p95=4.556, tput32=4352.4, size=127.8)  # fmt: skip
    table = render_table(newest_results(tmp_path), base=tmp_path)
    lines = table.splitlines()
    fp16 = next(line for line in lines if "PyTorch CUDA | FP16" in line)
    assert fp16.startswith("| RTX 4050 Laptop GPU | PyTorch CUDA | FP16 | 127.8 | 2.25 | 4.56 |")
    assert "| 4352 | 3.01× | 0.9240 |" in fp16
    assert "[json](2026-12-11_2254_rtx4050_benchmark_pytorch-cuda_fp16.json)" in fp16
    fp32 = next(line for line in lines if "PyTorch CUDA | FP32" in line)
    assert "| 1.00× |" in fp32


def test_planned_rows_stay_empty_until_measured(tmp_path):
    table = render_table({}, base=tmp_path)
    m1 = next(line for line in table.splitlines() if line.startswith("| Apple M1 CPU | PyTorch |"))
    assert m1.count("|  |") >= 1 and "json" not in m1
    assert len(table.splitlines()) == 2 + 10  # header + separator + 10 planned rows


def test_speedup_is_blank_without_a_baseline(tmp_path):
    write(tmp_path, "2026-12-11_2254_rtx4050_benchmark_pytorch-cuda_fp16.json")
    fp16 = next(
        line for line in render_table(newest_results(tmp_path), base=tmp_path).splitlines()
        if "FP16 | 255.6" in line
    )  # fmt: skip
    assert "| 1000 |  | 0.9240 |" in fp16


def test_replace_table_only_touches_the_marked_part():
    readme = f"# Title\n\nBefore.\n\n{START}\nold table\n{END}\n\nAfter.\n"
    out = replace_table(readme, "| new |")
    assert out == f"# Title\n\nBefore.\n\n{START}\n| new |\n{END}\n\nAfter.\n"
    with pytest.raises(ValueError):
        replace_table("no markers here", "| new |")


def test_parity_column_marks_failures(tmp_path):
    write(tmp_path, "2026-12-11_2247_rtx4050_benchmark_pytorch-cuda_fp32.json")
    path = tmp_path / "2026-12-15_1432_m1_benchmark_onnxruntime_int8.json"
    write(tmp_path, path.name)
    record = json.loads(path.read_text("utf-8"))
    record["parity"] = {"passed": False, "label_agreement": 0.9851}
    path.write_text(json.dumps(record), encoding="utf-8")
    lines = render_table(newest_results(tmp_path), base=tmp_path).splitlines()
    int8 = next(line for line in lines if "ONNX Runtime | INT8" in line)
    assert "| **FAIL** (98.51% labels) |" in int8
    fp32 = next(line for line in lines if "PyTorch CUDA | FP32" in line)
    assert "| not recorded |" in fp32
