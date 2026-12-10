"""M1 data tests: split sizes, no overlap between splits, and the 77-label list.

The first run downloads Banking77 into data/ (git-ignored); later runs use the cache.
"""

from __future__ import annotations

import math

import pytest

from intent_router.config import load_config
from intent_router.data import (
    label_names_from_dataset,
    load_labels,
    load_raw,
    make_splits,
)
from intent_router.data_report import percentile

OFFICIAL_TRAIN = 10_003
OFFICIAL_TEST = 3_080
NUM_INTENTS = 77


@pytest.fixture(scope="module")
def raw():
    return load_raw()


@pytest.fixture(scope="module")
def splits(raw):
    cfg = load_config()["data"]
    return make_splits(raw, cfg["val_fraction"], cfg["seed"])


def test_official_split_sizes(raw):
    assert len(raw["train"]) == OFFICIAL_TRAIN
    assert len(raw["test"]) == OFFICIAL_TEST


def test_split_sizes(splits):
    val_fraction = load_config()["data"]["val_fraction"]
    # scikit-learn rounds the validation size up.
    assert len(splits["validation"]) == math.ceil(val_fraction * OFFICIAL_TRAIN)
    assert len(splits["train"]) + len(splits["validation"]) == OFFICIAL_TRAIN
    assert len(splits["test"]) == OFFICIAL_TEST


def test_train_and_validation_do_not_overlap(splits):
    train_ids = set(splits["train"]["row_id"])
    val_ids = set(splits["validation"]["row_id"])
    assert train_ids.isdisjoint(val_ids)
    # Together they are exactly the official train set: nothing lost, nothing repeated.
    assert train_ids | val_ids == set(range(OFFICIAL_TRAIN))


def test_split_is_reproducible(raw, splits):
    cfg = load_config()["data"]
    again = make_splits(raw, cfg["val_fraction"], cfg["seed"])
    assert list(again["validation"]["row_id"]) == list(splits["validation"]["row_id"])


def test_every_intent_in_every_split(splits):
    for name, split in splits.items():
        assert len(set(split["label"])) == NUM_INTENTS, f"{name} is missing an intent"


def test_label_file_has_77_unique_labels():
    names = load_labels()
    assert len(names) == NUM_INTENTS
    assert len(set(names)) == NUM_INTENTS


def test_label_file_matches_dataset_order(raw):
    # Label id i must mean the same intent in the dataset and in labels.json.
    assert load_labels() == label_names_from_dataset(raw)


def test_percentile_nearest_rank():
    values = list(range(1, 101))  # 1..100
    assert percentile(values, 50) == 50
    assert percentile(values, 95) == 95
    assert percentile(values, 100) == 100
    assert percentile([7], 50) == 7
