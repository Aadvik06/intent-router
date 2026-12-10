"""Data report for M1: split sizes, messages per intent, and message length in tokens.

The token-length numbers decide the model's max sequence length. They are computed on
train + validation only: the test set is for final numbers, not for design choices.

Usage:
    python -m intent_router.data_report --machine m1
"""

from __future__ import annotations

import argparse
import math
from collections import Counter

from transformers import AutoTokenizer

from intent_router.config import DATA_DIR, load_config
from intent_router.data import load_labels, load_splits
from intent_router.results import MACHINES, write_result


def percentile(values: list[int], p: float) -> int:
    """Nearest-rank percentile: the smallest value with at least p% of values at or below it."""
    ordered = sorted(values)
    rank = max(1, math.ceil(p / 100 * len(ordered)))
    return ordered[rank - 1]


def per_intent_counts(labels: list[int], names: list[str]) -> dict[str, object]:
    counts = Counter(labels)
    fewest = min(counts, key=lambda k: counts[k])
    most = max(counts, key=lambda k: counts[k])
    return {
        "num_intents_present": len(counts),
        "min": {"intent": names[fewest], "count": counts[fewest]},
        "max": {"intent": names[most], "count": counts[most]},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--machine", required=True, choices=sorted(MACHINES))
    args = parser.parse_args()

    cfg = load_config()
    names = load_labels()
    splits = load_splits()

    sizes = {name: len(split) for name, split in splits.items()}
    intents = {
        name: per_intent_counts(list(split["label"]), names) for name, split in splits.items()
    }

    # Length in tokens as the model sees it, including the [CLS] and [SEP] special tokens.
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["base"], cache_dir=str(DATA_DIR))
    design_texts = list(splits["train"]["text"]) + list(splits["validation"]["text"])
    test_texts = list(splits["test"]["text"])
    lengths = [len(ids) for ids in tokenizer(design_texts)["input_ids"]]
    token_lengths = {
        "computed_on": "train+validation",
        "includes_special_tokens": True,
        "p50": percentile(lengths, 50),
        "p95": percentile(lengths, 95),
        "p99": percentile(lengths, 99),
        "max": max(lengths),
    }

    # Exact duplicate texts: worth knowing, since a message seen in training and
    # again in test makes test accuracy slightly optimistic.
    train_texts = set(design_texts)
    duplicates = {
        "within_official_train": len(design_texts) - len(train_texts),
        "test_texts_also_in_official_train": sum(t in train_texts for t in test_texts),
    }

    body = {
        "settings": {
            "dataset": cfg["data"]["dataset"],
            "revision": cfg["data"]["revision"],
            "val_fraction": cfg["data"]["val_fraction"],
            "seed": cfg["data"]["seed"],
            "tokenizer": cfg["model"]["base"],
        },
        "split_sizes": sizes,
        "messages_per_intent": intents,
        "token_lengths": token_lengths,
        "duplicate_texts": duplicates,
    }
    path = write_result(
        experiment="data",
        machine=args.machine,
        backend="tokenizer",
        precision="na",
        body=body,
        packages=["datasets", "transformers", "tokenizers", "scikit-learn"],
    )

    print("Split sizes:", sizes)
    for name, info in intents.items():
        print(f"{name:>10}: per intent min {info['min']}, max {info['max']}")
    print("Token lengths (train+validation):", token_lengths)
    print("Duplicate texts:", duplicates)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
