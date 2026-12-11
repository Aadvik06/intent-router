# training

Fine-tuning DistilBERT on Banking77 (milestone M2).

- `train.py`: the main script, a plain PyTorch training loop (D-15). Runs on the RTX 4050 (FP16) in WSL2. Fixed seed; learning rate and epochs chosen on validation macro-F1 only (D-16).
- Outputs: checkpoint in `models/` (git-ignored) and a metrics JSON in `benchmarks/results/` with `"experiment": "training"` (overall accuracy and macro-F1, per-class report, confusion matrix).
- Training uses FP16 mixed precision; evaluation for every reported number runs in FP32.
- `error_analysis.py`: reads the final results JSON (no model re-run), draws the confusion-matrix and top-pairs charts into `docs/`, and prints the tables in `docs/ERROR_ANALYSIS.md`. Made after hyperparameters were frozen; reporting only.

Usage (in WSL2, from the repo root, with `.venv` active):

```bash
python training/train.py sweep --machine rtx4050 --dry-run   # 1-minute code check, writes nothing
python training/train.py sweep --machine rtx4050             # grid on validation only
python training/train.py final --machine rtx4050 --lr <best> --epochs <best>
```

- `sweep` trains one model per (learning rate, epochs) pair in `[training]` of `src/intent_router/config.toml`, scores each on validation macro-F1, and never loads the test set. It writes one results file with every run.
- `final` trains once with the chosen pair, saves the checkpoint to `models/distilbert-banking77/` (weights, config with label names, tokenizer), and evaluates validation and test in FP32. It writes the metrics JSON with the per-class report and confusion matrix.
- Seeded and run with `torch.use_deterministic_algorithms(True)`, so the same command on the same machine gives the same model.
- Commit `train.py` before the real runs, so the results files record a clean git commit instead of `-dirty`.
