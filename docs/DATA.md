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

## Data report (fill in at M1 from code output)

| Item | Value |
|---|---|
| Train / validation / test sizes | |
| Messages per intent (min / max) | |
| Tokens per message (p50 / p95 / max) | |
| Chosen max sequence length | |

## Known limitations

- Single domain (banking), English only, one intent per message.
- Messages are short and fairly clean; real support traffic is messier (typos, multiple questions, other languages).
- Some intents are very close (for example different card-payment problems), so most errors are expected between neighbouring intents.
