"""M4 CI subset and release checksums (D-13): the committed reference subset is well formed,
can be rebuilt exactly from the full reference, the ONNX FP32 model passes the FP32 parity
rule on it, and local model files match the checksums in config.toml [release].

The first two tests need only the committed fixture (and Banking77 for the label check), so
they run in CI. The rest skip when the full reference or a model file is missing.
"""

from __future__ import annotations

import numpy as np
import pytest

from intent_router.config import REPO_ROOT, load_config
from intent_router.data import load_splits
from intent_router.parity import check, compare, file_sha256, load_reference, reference_path
from intent_router.subset import pick

CFG = load_config()
SUBSET = REPO_ROOT / CFG["parity"]["subset"]
ONNX_FILE = REPO_ROOT / CFG["export"]["dir"] / CFG["export"]["fp32"]


@pytest.fixture(scope="module")
def subset():
    return load_reference(SUBSET)


def test_subset_is_well_formed(subset):
    size = CFG["parity"]["subset_size"]
    assert subset["logits"].shape == (size, 77) and subset["logits"].dtype == np.float32
    assert np.all(np.diff(subset["row_ids"]) > 0)  # sorted, no repeats
    assert subset["meta"]["subset_size"] == size
    assert subset["meta"]["subset_seed"] == CFG["parity"]["subset_seed"]
    assert subset["meta"]["precision"] == "fp32" and subset["meta"]["backend"] == "pytorch"
    accuracy = float((subset["logits"].argmax(1) == subset["labels"]).mean())
    assert accuracy == subset["meta"]["accuracy"]


def test_subset_labels_match_banking77(subset):
    test = load_splits()["test"]
    assert subset["meta"]["dataset_revision"] == CFG["data"]["revision"]
    labels = np.asarray(test["label"])[subset["row_ids"]]
    assert np.array_equal(labels, subset["labels"])


@pytest.mark.skipif(not reference_path().exists(), reason="needs the full parity reference")
def test_subset_rebuilds_exactly_from_full_reference(subset):
    full = load_reference(reference_path())
    idx = pick(len(full["labels"]), CFG["parity"]["subset_size"], CFG["parity"]["subset_seed"])
    assert np.array_equal(full["row_ids"][idx], subset["row_ids"])
    assert np.array_equal(full["logits"][idx], subset["logits"])
    assert subset["meta"]["checkpoint_sha256"] == full["meta"]["checkpoint_sha256"]


@pytest.mark.skipif(not ONNX_FILE.exists(), reason="needs models/onnx/model.onnx")
def test_onnx_fp32_passes_parity_on_subset(subset):
    """What the M8 CI gate will run: ONNX Runtime on the CPU, no PyTorch."""
    pytest.importorskip("onnxruntime")
    from intent_router.backends.onnxruntime import OnnxRuntimeBackend
    from intent_router.bench.harness import accuracy_pass

    test = load_splits()["test"]
    texts = [test[int(i)]["text"] for i in subset["row_ids"]]
    backend = OnnxRuntimeBackend(ONNX_FILE, device="cpu", threads=4)
    backend.load()
    metrics, logits = accuracy_pass(backend, texts, list(subset["labels"]))
    assert check(compare(logits, subset["logits"]), "fp32")["passed"]
    assert metrics["accuracy"] == subset["meta"]["accuracy"]


@pytest.mark.parametrize("name", sorted(CFG["release"]["sha256"]))
def test_local_release_files_match_committed_checksums(name):
    """A model file that changes locally without a new tag and checksum is caught here."""
    path = REPO_ROOT / CFG["export"]["dir"] / name
    if not path.exists():
        pytest.skip(f"{path.name} not downloaded")
    assert file_sha256(path) == CFG["release"]["sha256"][name]
