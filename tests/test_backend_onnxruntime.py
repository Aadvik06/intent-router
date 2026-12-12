"""M4 ONNX Runtime parity: the exported FP32 file through ONNX Runtime must match the PyTorch
FP32 reference on the full test set (100% labels, max |logit diff| < 1e-3; hard rule 4).

Runs on the CPU provider, and on the CUDA provider when a GPU is available. Skipped when
ONNX Runtime, the ONNX file or the parity reference is missing (as in CI).
"""

from __future__ import annotations

import pytest

ort = pytest.importorskip("onnxruntime")

from intent_router.backends.onnxruntime import OnnxRuntimeBackend  # noqa: E402
from intent_router.bench.harness import accuracy_pass  # noqa: E402
from intent_router.config import REPO_ROOT, load_config  # noqa: E402
from intent_router.data import load_splits  # noqa: E402
from intent_router.parity import check, compare, load_reference, reference_path  # noqa: E402

CFG = load_config()
ONNX_FILE = REPO_ROOT / CFG["export"]["dir"] / CFG["export"]["fp32"]
pytestmark = pytest.mark.skipif(
    not ONNX_FILE.exists() or not reference_path().exists(),
    reason="needs models/onnx/model.onnx and the parity reference",
)
DEVICES = ["cpu"] + (["cuda"] if "CUDAExecutionProvider" in ort.get_available_providers() else [])


def test_rejects_unknown_device():
    with pytest.raises(ValueError):
        OnnxRuntimeBackend(ONNX_FILE, device="tpu")


@pytest.mark.parametrize("device", DEVICES)
def test_fp32_parity_with_pytorch_on_full_test_set(device):
    backend = OnnxRuntimeBackend(ONNX_FILE, device=device, threads=4)
    backend.load()
    test = load_splits()["test"]
    metrics, logits = accuracy_pass(backend, list(test["text"]), list(test["label"]))

    ref = load_reference(reference_path())
    comparison = compare(logits, ref["logits"])
    verdict = check(comparison, "fp32")
    print(f"ONNX Runtime {device}: {comparison}")
    assert verdict["passed"], comparison
    assert metrics["accuracy"] == ref["meta"]["accuracy"]
    assert backend.settings()["providers_in_use"][0] == (
        "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
    )
