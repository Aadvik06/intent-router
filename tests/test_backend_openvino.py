"""M4 OpenVINO parity: the exported FP32 file through OpenVINO on the CPU must match the
PyTorch FP32 reference on the full test set (100% labels, max |logit diff| < 1e-3; hard rule 4),
and must really run in FP32 (its ARM CPU plug-in may default to FP16).

Skipped when OpenVINO, the ONNX file or the parity reference is missing (as in CI).
"""

from __future__ import annotations

import pytest

pytest.importorskip("openvino")

from intent_router.backends.openvino import OpenVinoBackend  # noqa: E402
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


def test_rejects_other_precisions():
    with pytest.raises(ValueError):
        OpenVinoBackend(ONNX_FILE, precision="fp16")


def test_fp32_parity_with_pytorch_on_full_test_set():
    backend = OpenVinoBackend(ONNX_FILE, threads=4)
    backend.load()
    settings = backend.settings()
    assert settings["inference_precision"] == "f32"
    test = load_splits()["test"]
    metrics, logits = accuracy_pass(backend, list(test["text"]), list(test["label"]))

    ref = load_reference(reference_path())
    comparison = compare(logits, ref["logits"])
    print(f"OpenVINO cpu ({settings['cpu_name']}, default precision "
          f"{settings['default_inference_precision']}): {comparison}")  # fmt: skip
    assert check(comparison, "fp32")["passed"], comparison
    assert metrics["accuracy"] == ref["meta"]["accuracy"]
