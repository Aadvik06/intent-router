"""M2 reload check: the saved checkpoint, loaded fresh, reproduces its recorded test accuracy.

This proves the checkpoint folder is complete and self-describing: weights, label names and
tokenizer all come from `models/distilbert-banking77/`, not from the training script's memory.
A pytest process is a fresh Python session, so nothing from training is reused.

Skipped when the checkpoint is not present (for example in CI, which has no `models/`).
"""

from __future__ import annotations

import json

import pytest
import torch

from intent_router.config import REPO_ROOT, load_config
from intent_router.data import load_labels, load_splits

CHECKPOINT = REPO_ROOT / load_config()["training"]["output_dir"]

pytestmark = pytest.mark.skipif(
    not (CHECKPOINT / "model.safetensors").exists(),
    reason=f"no checkpoint at {CHECKPOINT} (run training/train.py final first)",
)


@pytest.fixture(scope="module")
def checkpoint():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
    model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT)
    info = json.loads((CHECKPOINT / "training_info.json").read_text(encoding="utf-8"))
    return tokenizer, model, info


def test_checkpoint_label_order_matches_labels_json(checkpoint):
    # Label id i in the checkpoint must mean the same intent as labels.json[i] (D-11).
    _, model, _ = checkpoint
    saved = [model.config.id2label[i] for i in range(model.config.num_labels)]
    assert saved == load_labels()


@torch.inference_mode()
def test_reloaded_checkpoint_reproduces_test_accuracy(checkpoint):
    tokenizer, model, info = checkpoint
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()  # FP32, dropout off: the same as the training script's eval

    test = load_splits()["test"]
    texts, labels = list(test["text"]), list(test["label"])
    batch_size = cfg["training"]["eval_batch_size"]

    correct = 0
    for start in range(0, len(texts), batch_size):
        enc = tokenizer(
            texts[start : start + batch_size],
            padding=True,  # dynamic padding, as in training/train.py
            truncation=True,
            max_length=cfg["model"]["max_seq_length"],
            return_tensors="pt",
        ).to(device)
        preds = model(**enc).logits.argmax(dim=-1).cpu().tolist()
        correct += sum(
            p == y for p, y in zip(preds, labels[start : start + batch_size], strict=True)
        )

    accuracy = correct / len(texts)
    # Exact match: same data, same weights, same FP32 evaluation, so the same predictions.
    assert accuracy == info["test_accuracy_fp32"], (
        f"reloaded accuracy {accuracy} ({correct}/{len(texts)}) on {device} != "
        f"recorded {info['test_accuracy_fp32']}"
    )
