# Error analysis (M2)

Which intents the fine-tuned model confuses on the test set, and whether its mistakes fall between similar intents, as `docs/DATA.md` expects.

- **Model:** `distilbert-base-uncased` fine-tuned on Banking77, learning rate 5e-5, 8 epochs (D-16). Trained on the RTX 4050 Laptop GPU (FP16 mixed precision), evaluated in FP32.
- **Source of every number below:** `benchmarks/results/2026-12-10_1654_rtx4050_training_pytorch_fp16.json` (git commit `b2a7cbc`): the test-set confusion matrix and per-class report saved by `train.py final`.
- **Regenerate:** `python training/error_analysis.py benchmarks/results/2026-12-10_1654_rtx4050_training_pytorch_fp16.json` (re-draws the charts and prints the tables; the model is not re-run).
- **Test-set rule:** this analysis was done after the hyperparameters were frozen. It is for reporting only and was not used to change any setting.

## Summary

| Item | Value |
|---|---|
| Test accuracy / macro-F1 | 0.9240 / 0.9241 |
| Misclassified test messages | 234 of 3,080 |
| Intents with test recall 1.0 | 12 of 77 |
| Directed intent pairs (true → predicted) with at least one error | 157 of 5,852 possible |
| Share of errors in the 9 pairs with 5 or more errors (both directions added) | 23.9% |
| Share of errors between intents whose names share a word | **67.9%** |
| Share of all intent pairs whose names share a word (chance level) | 16.4% |

**Errors fall mostly between similar intents.** Two thirds of all mistakes (67.9%) are between intents whose names share a content word, such as `pending_transfer` and `balance_not_updated_after_bank_transfer`, which share "transfer". If mistakes were spread at random, only about 16% would. So errors land on related intents about 4x more often than chance.

This "similar" rule is deliberately simple and mechanical: two intents count as similar if their names share a word, ignoring filler words such as `my`, `or`, `not`, `by`, `after` (the full list is in `training/error_analysis.py`). It misses related pairs with different words (for example `fiat_currency_support` and `exchange_via_app`, both about currencies), so 67.9% is a lower bound on how often errors are between related intents.

## Charts

![The 17 most frequent test-set confusions](m2_top_confusions.png)

![77 x 77 confusion matrix, errors only](m2_confusion_matrix.png)

In the matrix, rows are the true intent and columns the predicted intent, in `labels.json` order. Correct predictions (the diagonal) are hidden, so every coloured cell is a mistake; darker means more messages.

## Most-confused pairs

One direction (true intent → predicted intent), every pair with 3 or more errors. Each intent has 40 test messages.

| True intent | Predicted as | Count | Names share a word |
|---|---|---|---|
| `why_verify_identity` | `verify_my_identity` | 6 | yes |
| `pending_transfer` | `balance_not_updated_after_bank_transfer` | 6 | yes |
| `top_up_reverted` | `top_up_failed` | 4 | yes |
| `pin_blocked` | `change_pin` | 4 | yes |
| `fiat_currency_support` | `exchange_via_app` | 4 | no |
| `declined_transfer` | `declined_card_payment` | 4 | yes |
| `balance_not_updated_after_bank_transfer` | `transfer_timing` | 4 | yes |
| `verify_my_identity` | `unable_to_verify_identity` | 3 | yes |
| `transfer_not_received_by_recipient` | `balance_not_updated_after_bank_transfer` | 3 | yes |
| `receiving_money` | `exchange_via_app` | 3 | no |
| `pending_transfer` | `transfer_not_received_by_recipient` | 3 | yes |
| `get_disposable_virtual_card` | `getting_virtual_card` | 3 | yes |
| `declined_transfer` | `failed_transfer` | 3 | yes |
| `card_payment_not_recognised` | `compromised_card` | 3 | yes |
| `card_delivery_estimate` | `card_arrival` | 3 | yes |
| `card_arrival` | `card_delivery_estimate` | 3 | yes |
| `balance_not_updated_after_bank_transfer` | `transfer_not_received_by_recipient` | 3 | yes |

Both directions added together, every pair with 5 or more errors:

| Intent A | Intent B | Total | A→B | B→A |
|---|---|---|---|---|
| `verify_my_identity` | `why_verify_identity` | 8 | 2 | 6 |
| `balance_not_updated_after_bank_transfer` | `pending_transfer` | 8 | 2 | 6 |
| `top_up_failed` | `top_up_reverted` | 6 | 2 | 4 |
| `exchange_via_app` | `fiat_currency_support` | 6 | 2 | 4 |
| `card_arrival` | `card_delivery_estimate` | 6 | 3 | 3 |
| `balance_not_updated_after_bank_transfer` | `transfer_timing` | 6 | 4 | 2 |
| `balance_not_updated_after_bank_transfer` | `transfer_not_received_by_recipient` | 6 | 3 | 3 |
| `unable_to_verify_identity` | `verify_my_identity` | 5 | 2 | 3 |
| `declined_transfer` | `failed_transfer` | 5 | 3 | 2 |

Intents with test recall below 0.85 (recall = share of that intent's 40 test messages predicted correctly):

| Intent | Test recall |
|---|---|
| `declined_transfer` | 0.725 |
| `pending_transfer` | 0.725 |
| `balance_not_updated_after_bank_transfer` | 0.775 |
| `fiat_currency_support` | 0.825 |
| `top_up_reverted` | 0.825 |
| `topping_up_by_card` | 0.825 |
| `transfer_into_account` | 0.825 |
| `why_verify_identity` | 0.825 |

## Findings

1. **A "my transfer hasn't arrived" cluster is the largest source of confusion.** `pending_transfer`, `balance_not_updated_after_bank_transfer`, `transfer_not_received_by_recipient` and `transfer_timing` are confused with each other in every direction (three of the nine pairs with 5+ errors). Judging by the intent names, all four can describe the same situation (money sent, not visible yet) from slightly different angles, so the label itself can be ambiguous for a short message. Two of these intents are among the three with the lowest recall.
2. **Identity verification is the second cluster.** `why_verify_identity`, `verify_my_identity` and `unable_to_verify_identity` are confused in both directions; the two pairs in the table above alone account for 13 errors (8 + 5).
3. **The other frequent pairs are near-synonyms or two stages of one event:** failed vs reverted top-up, declined vs failed transfer, card arrival vs delivery estimate, blocked PIN vs changing the PIN.
4. **The errors have a long tail.** 108 of the 157 directed pairs with any error have exactly one mistake. Beyond the clusters above, errors are thin and scattered, not a systematic problem with any one intent.
5. **Counts are small.** With 40 test messages per intent, one message is 2.5 percentage points of an intent's recall. The ranking of pairs with 3 or 4 errors could easily change with a different seed; the two clusters above are the robust finding.

These findings come from the confusion counts and the intent names only; individual misclassified messages were not inspected here.

## What this means for later milestones

- **Routing (M7):** the server sends low-confidence messages to `"review"`. The clusters above are where that threshold should matter most. The threshold is chosen on the validation set, not on these test results.
- **Parity (M4):** FP16 and INT8 backends are allowed up to 1% label disagreement with PyTorch FP32. Disagreements are most likely in these same clusters, where the top two logits are close, so they are the first place to look if parity is borderline.
