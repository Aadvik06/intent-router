# training

Fine-tuning DistilBERT on Banking77 (milestone M2).

- `train.py`: the main script, a plain PyTorch training loop (D-15). Runs on the RTX 4050 (FP16) in WSL2. Fixed seed; learning rate and epochs chosen on validation macro-F1 only (D-16).
- A Colab notebook version as a backup.
- Outputs: checkpoint in `models/` (git-ignored) and a metrics JSON in `benchmarks/results/` with `"experiment": "training"` (overall accuracy and macro-F1, per-class report, confusion matrix).
- Training uses FP16 mixed precision; evaluation for every reported number runs in FP32.
- Error analysis (confusion-matrix chart, most-confused intent pairs) goes in `docs/`, made after hyperparameters are frozen.

No code yet.
