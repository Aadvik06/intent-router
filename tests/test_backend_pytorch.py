"""M3 PyTorch backend tests.

The checks that need the model are skipped when the checkpoint is not present (as in CI):
- FP32 through the benchmark's accuracy pass reproduces the M2 test accuracy exactly;
- on a CUDA GPU, FP16 agrees with FP32 on at least 99% of labels (docs/BENCHMARKING.md).
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from intent_router.backends.pytorch import PyTorchBackend
from intent_router.bench.harness import accuracy_pass
from intent_router.config import REPO_ROOT, load_config
from intent_router.data import load_splits

CHECKPOINT = REPO_ROOT / load_config()["training"]["output_dir"]
needs_checkpoint = pytest.mark.skipif(
    not (CHECKPOINT / "model.safetensors").exists(), reason=f"no checkpoint at {CHECKPOINT}"
)
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def test_rejects_unsupported_settings():
    with pytest.raises(ValueError):
        PyTorchBackend(CHECKPOINT, device="cpu", precision="fp16")
    with pytest.raises(ValueError):
        PyTorchBackend(CHECKPOINT, device="tpu")
    with pytest.raises(ValueError):
        PyTorchBackend(CHECKPOINT, precision="int8")


def test_names_follow_d17():
    assert PyTorchBackend(CHECKPOINT, device="cpu").name == "pytorch"
    assert PyTorchBackend(CHECKPOINT, device="cuda").name == "pytorch-cuda"


@pytest.fixture(scope="module")
def test_split():
    test = load_splits()["test"]
    return list(test["text"]), list(test["label"])


@pytest.fixture(scope="module")
def fp32_logits(test_split):
    backend = PyTorchBackend(CHECKPOINT, device=DEVICE, precision="fp32")
    backend.load()
    metrics, logits = accuracy_pass(backend, *test_split)
    return backend, metrics, logits


@needs_checkpoint
def test_fp32_reproduces_m2_test_accuracy(fp32_logits):
    backend, metrics, logits = fp32_logits
    info = json.loads((CHECKPOINT / "training_info.json").read_text(encoding="utf-8"))
    assert logits.shape == (3080, 77)
    assert logits.dtype == np.float32
    assert metrics["accuracy"] == info["test_accuracy_fp32"]
    assert backend.settings()["fp16_method"] is None


@needs_checkpoint
@needs_cuda
def test_fp16_label_agreement_with_fp32(test_split, fp32_logits):
    _, _, ref = fp32_logits
    backend = PyTorchBackend(CHECKPOINT, device="cuda", precision="fp16")
    backend.load()
    _, logits = accuracy_pass(backend, *test_split)
    agreement = float((logits.argmax(1) == ref.argmax(1)).mean())
    max_diff = float(np.abs(logits - ref).max())
    print(f"FP16 vs FP32: label agreement {agreement:.4%}, max |logit diff| {max_diff:.4f}")
    assert agreement >= 0.99
    settings = backend.settings()
    assert settings["fp16_method"] == "half"
    assert settings["weights_in_memory_mib"] < settings["checkpoint_file_mib"]
