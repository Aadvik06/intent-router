"""M2 error analysis: which intents the final model confuses, from its training results file.

Reads the test-set confusion matrix and per-class report that `train.py final` saved, so the
model is not re-run and every number traces back to one committed results file. Done after
hyperparameters were frozen (D-16); it is for reporting only and must not feed back into tuning.

Usage:
    python training/error_analysis.py \
        benchmarks/results/2026-12-10_1654_rtx4050_training_pytorch_fp16.json

Writes two charts to docs/ and prints the tables used in docs/ERROR_ANALYSIS.md.
"""

from __future__ import annotations

import argparse
import json
from itertools import permutations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only; no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from intent_router.config import REPO_ROOT  # noqa: E402
from intent_router.data import load_labels  # noqa: E402

DOCS = REPO_ROOT / "docs"
# Tables and the bar chart list every pair at or above these counts, so no tied pair is cut.
MIN_DIRECTED = 3  # one direction: true intent -> predicted intent
MIN_BOTH_WAYS = 5  # both directions added together
RECALL_BELOW = 0.85  # list every intent whose test recall is below this

# One-hue sequential ramp (light = few errors, dark = many) and recessive inks.
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
BAR_BLUE = "#2370cd"
INK = "#1f1f1f"
INK_MUTED = "#6b6b6b"

# Words that do not say what an intent is about. Removed before comparing intent names.
STOPWORDS = {"my", "or", "not", "by", "after", "to", "about", "via", "why", "and", "get",
             "getting", "up", "of", "into", "on"}  # fmt: skip


def name_words(intent: str) -> set[str]:
    """Content words of an intent name: 'top_up_by_card_charge' -> {'top', 'card', 'charge'}.

    Two Banking77 names carry stray characters ('Refund_not_showing_up',
    'reverted_card_payment?'); lowercasing and stripping '?' handles them.
    """
    words = intent.lower().rstrip("?").split("_")
    words = ["top" if w == "topping" else w for w in words]
    return {w for w in words if w not in STOPWORDS}


def similar(a: str, b: str) -> bool:
    """A simple, rule-based definition of 'similar intents': the names share a content word."""
    return bool(name_words(a) & name_words(b))


def analyse(cm: np.ndarray, names: list[str], per_class: dict) -> dict:
    n = len(names)
    errors = cm.copy()
    np.fill_diagonal(errors, 0)
    total_errors = int(errors.sum())

    directed = sorted(
        ((int(errors[i, j]), names[i], names[j]) for i, j in permutations(range(n), 2)
         if errors[i, j] > 0),
        reverse=True,
    )  # fmt: skip
    both_ways = sorted(
        ((int(errors[i, j] + errors[j, i]), names[i], names[j], int(errors[i, j]),
          int(errors[j, i])) for i in range(n) for j in range(i + 1, n)
         if errors[i, j] + errors[j, i] > 0),
        reverse=True,
    )  # fmt: skip

    # Are errors concentrated on similar-named pairs, more than chance would put them there?
    similar_errors = sum(c for c, a, b in directed if similar(a, b))
    pairs = permutations(range(n), 2)
    similar_pair_share = np.mean([similar(names[i], names[j]) for i, j in pairs])

    recall = sorted((per_class[name]["recall"], name) for name in names)
    return {
        "total_errors": total_errors,
        "test_messages": int(cm.sum()),
        "directed_pairs_with_errors": len(directed),
        "possible_directed_pairs": n * (n - 1),
        "top_directed": [d for d in directed if d[0] >= MIN_DIRECTED],
        "top_both_ways": [b for b in both_ways if b[0] >= MIN_BOTH_WAYS],
        "share_in_top_both_ways": sum(b[0] for b in both_ways if b[0] >= MIN_BOTH_WAYS)
        / total_errors,
        "similar_error_share": similar_errors / total_errors,
        "similar_pair_share_baseline": float(similar_pair_share),
        "lowest_recall": [(r, name) for r, name in recall if r < RECALL_BELOW],
        "perfect_recall": sum(r == 1.0 for r, _ in recall),
    }


def plot_heatmap(cm: np.ndarray, names: list[str], source: str, path: Path) -> None:
    errors = cm.astype(float)
    np.fill_diagonal(errors, np.nan)  # correct predictions are hidden: errors only
    errors[errors == 0] = np.nan  # zero cells stay blank (the page colour)

    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    cmap.set_bad("white")
    fig, ax = plt.subplots(figsize=(14, 13.2), dpi=150)
    im = ax.imshow(errors, cmap=cmap, vmin=1, vmax=np.nanmax(errors), interpolation="nearest")
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=6, color=INK)
    ax.set_yticks(range(len(names)), names, fontsize=6, color=INK)
    ax.set_xlabel("Predicted intent", color=INK)
    ax.set_ylabel("True intent", color=INK)
    ax.plot([-0.5, len(names) - 0.5], [-0.5, len(names) - 0.5], color="#d9d9d9", lw=0.6)
    for spine in ax.spines.values():
        spine.set_color("#d9d9d9")
    ax.tick_params(length=0)
    bar = fig.colorbar(im, ax=ax, shrink=0.4, pad=0.01)
    bar.set_label("Misclassified test messages", color=INK)
    bar.outline.set_visible(False)
    ax.set_title(
        "Test-set confusions between the 77 intents (errors only; correct predictions hidden)",
        color=INK, loc="left", fontsize=12,
    )  # fmt: skip
    fig.text(
        0.01, 0.005,
        f"DistilBERT fine-tuned on Banking77, FP32 evaluation, 3,080 test messages. "
        f"Order = labels.json. Source: {source}",
        fontsize=7, color=INK_MUTED,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def plot_top_pairs(top: list[tuple[int, str, str]], source: str, path: Path) -> None:
    counts = [c for c, _, _ in top][::-1]  # largest at the top
    labels = [f"{t}  →  {p}" for _, t, p in top][::-1]
    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    bars = ax.barh(range(len(top)), counts, height=0.6, color=BAR_BLUE)
    ax.set_yticks(range(len(top)), labels, fontsize=8, color=INK)
    ax.bar_label(bars, padding=3, fontsize=8, color=INK)
    ax.set_xlabel("Misclassified test messages (true → predicted)", color=INK)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.grid(axis="x", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#d9d9d9")
    ax.tick_params(length=0, colors=INK_MUTED)
    fig.suptitle(
        f"Test-set confusions with {MIN_DIRECTED} or more messages ({len(top)} pairs)",
        x=0.01,
        ha="left",
        color=INK,
    )
    fig.text(0.01, 0.01, f"40 test messages per intent. Source: {source}", fontsize=7,
             color=INK_MUTED)  # fmt: skip
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path, help="final training results JSON")
    args = parser.parse_args()

    record = json.loads(args.results.read_text(encoding="utf-8"))
    if record.get("stage") != "final":
        raise SystemExit("expected a results file written by `train.py final`")
    names = load_labels()
    cm = np.array(record["test_confusion_matrix"]["counts"])
    source = args.results.resolve().relative_to(REPO_ROOT).as_posix()

    a = analyse(cm, names, record["test_per_class"])
    plot_heatmap(cm, names, source, DOCS / "m2_confusion_matrix.png")
    plot_top_pairs(a["top_directed"], source, DOCS / "m2_top_confusions.png")

    print(f"Source: {source} (git commit {record['git_commit']})")
    print(f"Errors: {a['total_errors']} of {a['test_messages']} test messages")
    print(f"Directed intent pairs with at least one error: {a['directed_pairs_with_errors']} "
          f"of {a['possible_directed_pairs']}")  # fmt: skip
    print(f"Share of errors in the {len(a['top_both_ways'])} pairs with {MIN_BOTH_WAYS}+ errors "
          f"(both directions): {a['share_in_top_both_ways']:.1%}")  # fmt: skip
    print(f"Share of errors between intents whose names share a word: "
          f"{a['similar_error_share']:.1%} (chance level: {a['similar_pair_share_baseline']:.1%} "
          f"of all intent pairs share a word)")  # fmt: skip
    print(f"Intents with recall 1.0: {a['perfect_recall']}")

    print("\n| True intent | Predicted as | Count | Names share a word |\n|---|---|---|---|")
    for c, t, p in a["top_directed"]:
        print(f"| `{t}` | `{p}` | {c} | {'yes' if similar(t, p) else 'no'} |")

    print("\n| Intent A | Intent B | Total | A→B | B→A |\n|---|---|---|---|---|")
    for total, x, y, xy, yx in a["top_both_ways"]:
        print(f"| `{x}` | `{y}` | {total} | {xy} | {yx} |")

    print(f"\nIntents with test recall below {RECALL_BELOW}:\n| Intent | Test recall |\n|---|---|")
    for r, name in a["lowest_recall"]:
        print(f"| `{name}` | {r:.3f} |")


if __name__ == "__main__":
    main()
