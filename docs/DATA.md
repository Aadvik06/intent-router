# Data card

## Source

- **Dataset:** Banking77, by PolyAI.
- **Where:** [huggingface.co/datasets/PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77)
- **License:** Creative Commons Attribution 4.0 (CC BY 4.0). Public use, modification and sharing of results are allowed with attribution.
- **Citation:**

```bibtex
@inproceedings{Casanueva2020,
  author    = {I{\~{n}}igo Casanueva and Tadas Tem{\v{c}}inas and Daniela Gerz and Matthew Henderson and Ivan Vuli{\'{c}}},
  title     = {Efficient Intent Detection with Dual Sentence Encoders},
  booktitle = {Proceedings of the 2nd Workshop on NLP for ConvAI - ACL 2020},
  year      = {2020},
  note      = {arXiv:2003.04807}
}
```

## What it contains

- Short English customer-support messages for a banking app.
- 77 intent labels (for example `card_arrival`, `lost_or_stolen_card`, `exchange_rate`, `top_up_failed`, `refund_not_showing_up`).
- Official splits: **10,003 train** and **3,080 test**.

## How this repo uses it

- **Train / validation:** a fixed, seeded 90/10 split of the official train set (about 9,000 / 1,000). Stratified by intent.
- **Test:** the official 3,080-message test set, used **only** for final reported numbers. No tuning on it.
- Label order is saved once to `src/intent_router/labels.json` (committed) and reused everywhere (Python, C++, server, CI) so label IDs never drift.
- The dataset is downloaded at run time and cached in `data/` (git-ignored). It is not re-hosted in this repo.

## Data report

From `benchmarks/results/2026-12-10_1300_rtx4050_data_tokenizer_na.json`, produced by `python -m intent_router.data_report`. Dataset revision `1846984189f2bc0ac51c6fc3a600fa9e1714e0c6` (pinned in `src/intent_router/config.toml`), split seed 42.

| Item | Value |
|---|---|
| Train / validation / test sizes | 9,002 / 1,001 / 3,080 |
| Messages per intent, train (min / max) | 32 (`contactless_not_working`) / 168 (`card_payment_fee_charged`) |
| Messages per intent, validation (min / max) | 3 (`contactless_not_working`) / 19 (`card_payment_fee_charged`) |
| Messages per intent, test | 40 for every intent (the official test set is balanced) |
| Tokens per message, train + validation (p50 / p95 / p99 / max) | 13 / 37 / 53 / 98 (includes `[CLS]` and `[SEP]`) |
| Exact duplicate texts (within official train / test also in train) | 0 / 0 |
| Chosen max sequence length | 128 tokens (D-14) |

Token lengths are measured on train + validation only, because the max sequence length is a design choice and the test set is not used for design choices.

Why 128: it is above the longest train/validation message (98 tokens), so nothing used for training or tuning is cut off. With dynamic padding (the default, see `docs/BENCHMARKING.md`), batches are only as long as their longest message, so the limit costs nothing for normal traffic; it only sets the size of the fixed-length experiment and the cap for unusually long input.

Notes:
- The training data is imbalanced (about 5x between the rarest and most common intent), while the test set is balanced. This is one reason macro-F1 is reported next to accuracy.
- Some intents have only 3 validation messages, so per-intent validation numbers are noisy; overall validation macro-F1 is the tuning signal (D-16).

## Known limitations

- Single domain (banking), English only, one intent per message.
- Messages are short and fairly clean; real support traffic is messier (typos, multiple questions, other languages).
- Some intents are very close (for example different card-payment problems), so most errors are expected between neighbouring intents. Confirmed in M2: 67.9% of test errors are between intents whose names share a word, against 16.4% by chance (`docs/ERROR_ANALYSIS.md`).
