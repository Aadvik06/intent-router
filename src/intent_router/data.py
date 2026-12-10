"""Load Banking77, make the fixed train/validation split, and manage the label list.

Splits:
- train / validation: a seeded, stratified 90/10 split of the official train set.
- test: the official test set, untouched. Used for final numbers only.

Every row keeps a `row_id` (its index in the official split it came from), so any
message can be traced back to the original dataset and the splits can be checked
for overlap.

Run `python -m intent_router.data` to download the data, write labels.json and
print the split sizes.
"""

from __future__ import annotations

import json
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset
from sklearn.model_selection import train_test_split

from intent_router.config import DATA_DIR, LABELS_PATH, load_config


def load_raw(cache_dir: Path = DATA_DIR) -> DatasetDict:
    """Download (or read from cache) the official Banking77 train and test splits."""
    cfg = load_config()["data"]
    raw = load_dataset(cfg["dataset"], revision=cfg["revision"], cache_dir=str(cache_dir))
    # Tag each row with its position in its official split.
    return DatasetDict(
        {name: split.add_column("row_id", list(range(len(split)))) for name, split in raw.items()}
    )


def make_splits(raw: DatasetDict, val_fraction: float, seed: int) -> DatasetDict:
    """Split the official train set into train/validation; keep the official test set as is.

    Stratified means every intent keeps the same share in both parts, so no intent
    is missing from validation by bad luck.
    """
    official_train: Dataset = raw["train"]
    train_idx, val_idx = train_test_split(
        list(range(len(official_train))),
        test_size=val_fraction,
        random_state=seed,
        stratify=list(official_train["label"]),
    )
    return DatasetDict(
        train=official_train.select(sorted(train_idx)),
        validation=official_train.select(sorted(val_idx)),
        test=raw["test"],
    )


def load_splits(cache_dir: Path = DATA_DIR) -> DatasetDict:
    """The three splits every other component uses, built from config.toml settings."""
    cfg = load_config()["data"]
    return make_splits(load_raw(cache_dir), cfg["val_fraction"], cfg["seed"])


def label_names_from_dataset(raw: DatasetDict) -> list[str]:
    """The 77 intent names in the dataset's own order (label id = list position)."""
    return list(raw["train"].features["label"].names)


def save_labels(names: list[str], path: Path = LABELS_PATH) -> None:
    path.write_text(json.dumps(names, indent=2) + "\n", encoding="utf-8")


def load_labels(path: Path = LABELS_PATH) -> list[str]:
    """Read the committed label list. Label id i is names[i]."""
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    raw = load_raw()
    names = label_names_from_dataset(raw)
    save_labels(names)
    print(f"Wrote {len(names)} labels to {LABELS_PATH}")

    splits = load_splits()
    for name, split in splits.items():
        print(f"{name:>10}: {len(split):>6} messages")


if __name__ == "__main__":
    main()
