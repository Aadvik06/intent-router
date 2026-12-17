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
INT8_FILE = REPO_ROOT / CFG["export"]["dir"] / CFG["export"]["int8"]
FP16_FILE = REPO_ROOT / CFG["export"]["dir"] / CFG["export"]["fp16"]
pytestmark = pytest.mark.skipif(
    not ONNX_FILE.exists() or not reference_path().exists(),
    reason="needs models/onnx/model.onnx and the parity reference",
)
DEVICES = ["cpu"] + (["cuda"] if "CUDAExecutionProvider" in ort.get_available_providers() else [])
try:
    import tensorrt_libs  # noqa: F401

    HAS_TENSORRT = "cuda" in DEVICES
except ImportError:
    HAS_TENSORRT = False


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


@pytest.mark.skipif(
    not INT8_FILE.exists(), reason="no INT8 file (python -m intent_router.quantize)"
)
@pytest.mark.xfail(
    strict=True,
    reason="dynamic INT8 fails the 99% parity rule (98.51% on test, D-7); "
    "strict, so the suite fails loudly if a future INT8 file starts passing",
)
def test_int8_parity_with_pytorch_on_full_test_set():
    """INT8 rule: at least 99% label agreement with PyTorch FP32 (docs/BENCHMARKING.md).
    The CPU provider only: INT8 dynamic quantization is a CPU technique here.

    Expected to fail (D-7): no dynamic INT8 setting reached 99% on validation. If this
    starts passing, xfail(strict=True) turns it into a failure so the docs get updated."""
    backend = OnnxRuntimeBackend(INT8_FILE, device="cpu", precision="int8", threads=4)
    backend.load()
    test = load_splits()["test"]
    metrics, logits = accuracy_pass(backend, list(test["text"]), list(test["label"]))
    comparison = compare(logits, load_reference(reference_path())["logits"])
    print(f"ONNX Runtime INT8 cpu: {comparison}, accuracy {metrics['accuracy']:.6f}")
    assert check(comparison, "int8")["passed"], comparison


@pytest.mark.skipif(
    "cuda" not in DEVICES or not FP16_FILE.exists(),
    reason="needs a GPU and models/onnx/model.fp16.onnx (python -m intent_router.fp16)",
)
def test_fp16_parity_with_pytorch_on_full_test_set():
    """FP16 rule: at least 99% label agreement with PyTorch FP32 (docs/BENCHMARKING.md).
    CUDA only: FP16 is the GPU precision here."""
    backend = OnnxRuntimeBackend(FP16_FILE, device="cuda", precision="fp16", threads=4)
    backend.load()
    test = load_splits()["test"]
    metrics, logits = accuracy_pass(backend, list(test["text"]), list(test["label"]))
    comparison = compare(logits, load_reference(reference_path())["logits"])
    print(f"ONNX Runtime FP16 cuda: {comparison}, accuracy {metrics['accuracy']:.6f}")
    assert check(comparison, "fp16")["passed"], comparison


@pytest.mark.skipif(not HAS_TENSORRT, reason="needs a GPU and TensorRT (the gpu extra)")
def test_tensorrt_fp16_parity_with_pytorch_on_full_test_set():
    """TensorRT EP, FP16 engine built from the FP32 file: the FP16 rule (at least 99% labels).
    The first run builds the engine (minutes); later runs load it from the cache."""
    backend = OnnxRuntimeBackend(
        ONNX_FILE, device="tensorrt", precision="fp16", threads=4, tensorrt=CFG["tensorrt"]
    )
    backend.load()
    assert backend.settings()["providers_in_use"][0] == "TensorrtExecutionProvider"
    test = load_splits()["test"]
    metrics, logits = accuracy_pass(backend, list(test["text"]), list(test["label"]))
    comparison = compare(logits, load_reference(reference_path())["logits"])
    print(f"ONNX Runtime TensorRT fp16: {comparison}, accuracy {metrics['accuracy']:.6f}")
    assert check(comparison, "fp16")["passed"], comparison
