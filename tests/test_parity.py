"""M4 parity tests: comparison numbers, the pass/fail rules, and the saved reference file.

The rule tests use small made-up arrays, so they run anywhere. The last test checks the real
reference (skipped when `models/reference/` has no file, as in CI).
"""

from __future__ import annotations

import numpy as np
import pytest

from intent_router.data import load_splits
from intent_router.parity import check, compare, load_reference, reference_path, save_reference

REF = np.array([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0], [0.0, 1.0, 4.0], [5.0, 0.0, 0.0]], np.float32)


def test_identical_logits():
    result = compare(REF.copy(), REF)
    assert result == {
        "label_agreement": 1.0, "disagreements": 0,
        "max_abs_logit_diff": 0.0, "mean_abs_logit_diff": 0.0,
    }  # fmt: skip


def test_one_flipped_prediction_is_counted():
    other = REF.copy()
    other[0] = [0.0, 2.5, 0.0]  # message 0 now predicts label 1 instead of 0
    result = compare(other, REF)
    assert result["label_agreement"] == 0.75 and result["disagreements"] == 1
    assert result["max_abs_logit_diff"] == pytest.approx(2.0)


def test_shapes_must_match():
    with pytest.raises(ValueError):
        compare(REF[:2], REF)


def test_fp32_rule_needs_all_labels_and_tiny_logit_differences():
    assert check(compare(REF + 1e-5, REF), "fp32")["passed"]
    # Same labels, but logits differ by 2e-3: too far for an FP32 backend.
    assert not check(compare(REF + 2e-3, REF), "fp32")["passed"]


def test_low_precision_rule_is_99_percent_label_agreement():
    many = np.tile(np.eye(3, dtype=np.float32), (100, 1))  # 300 messages
    one_wrong = many.copy()
    one_wrong[0] = [0.0, 1.0, 0.0]  # 299 / 300 = 99.67% agree
    four_wrong = many.copy()
    four_wrong[:12:3] = [0.0, 1.0, 0.0]  # 296 / 300 = 98.67% agree
    assert check(compare(one_wrong, many), "int8")["passed"]
    assert not check(compare(four_wrong, many), "fp16")["passed"]
    # Logit size is not part of the low-precision rule.
    assert check(compare(many + 0.5, many), "fp16")["passed"]


def test_save_and_load_reference(tmp_path):
    path = tmp_path / "ref.npz"
    save_reference(path, REF, [0, 1, 2, 0], [10, 11, 12, 13], {"backend": "pytorch"})
    loaded = load_reference(path)
    assert np.array_equal(loaded["logits"], REF)
    assert list(loaded["labels"]) == [0, 1, 2, 0] and list(loaded["row_ids"]) == [10, 11, 12, 13]
    assert loaded["meta"] == {"backend": "pytorch"}


@pytest.mark.skipif(not reference_path().exists(), reason="no parity reference yet")
def test_real_reference_matches_test_set_and_m2_accuracy():
    ref = load_reference(reference_path())
    test = load_splits()["test"]
    assert ref["logits"].shape == (3080, 77) and ref["logits"].dtype == np.float32
    assert list(ref["row_ids"]) == list(test["row_id"])
    assert list(ref["labels"]) == list(test["label"])
    accuracy = float((ref["logits"].argmax(1) == ref["labels"]).mean())
    assert accuracy == ref["meta"]["accuracy"] == pytest.approx(0.924025974, abs=1e-9)
