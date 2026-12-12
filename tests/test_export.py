"""M4 export tests: the ONNX file is valid, has dynamic sizes, and matches PyTorch.

Full-test-set parity runs through ONNX Runtime (step 2). Here, ONNX's own reference evaluator
(a slow, plain NumPy implementation of every operator) checks a few messages, at two batch
sizes and lengths, so the file is checked without any inference engine installed.

Skipped when the ONNX file or the checkpoint is missing (as in CI).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")

from intent_router.config import REPO_ROOT, load_config  # noqa: E402
from intent_router.export import describe, onnx_paths  # noqa: E402
from intent_router.parity import file_sha256  # noqa: E402

OUT_DIR, ONNX_PATH = onnx_paths()
CHECKPOINT = REPO_ROOT / load_config()["training"]["output_dir"]
pytestmark = pytest.mark.skipif(
    not ONNX_PATH.exists() or not (CHECKPOINT / "model.safetensors").exists(),
    reason="no ONNX file or checkpoint (run python -m intent_router.export)",
)


def test_file_is_valid_with_dynamic_batch_and_length():
    info = describe(ONNX_PATH)  # runs onnx.checker
    assert info["inputs"] == {
        "input_ids": ["batch", "sequence"],
        "attention_mask": ["batch", "sequence"],
    }
    assert info["outputs"] == {"logits": ["batch", 77]}
    assert info["opset"] == load_config()["export"]["opset"]


def test_export_info_matches_files():
    info = json.loads((OUT_DIR / "export_info.json").read_text("utf-8"))
    assert info["onnx_sha256"] == file_sha256(ONNX_PATH)
    assert info["checkpoint_sha256"] == file_sha256(CHECKPOINT / "model.safetensors")


def test_matches_pytorch_on_a_few_messages():
    import torch
    from onnx.reference import ReferenceEvaluator
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
    model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT).eval()
    session = ReferenceEvaluator(onnx.load(str(ONNX_PATH)))

    for texts in (["I lost my card"], ["why was I charged twice?", "top up failed", "rate?"]):
        enc = tokenizer(texts, padding=True, return_tensors="np")
        feeds = {k: enc[k].astype(np.int64) for k in ("input_ids", "attention_mask")}
        (onnx_logits,) = session.run(None, feeds)
        with torch.inference_mode():
            ref = model(**{k: torch.from_numpy(v) for k, v in feeds.items()}).logits.numpy()
        assert (onnx_logits.argmax(1) == ref.argmax(1)).all()
        assert np.abs(onnx_logits - ref).max() < 1e-3  # the FP32 parity tolerance
