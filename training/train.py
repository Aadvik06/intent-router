"""Fine-tune DistilBERT on Banking77 with a plain PyTorch loop (milestone M2, D-15, D-16).

Two modes keep the test set out of every decision (hard rule 3):

    # 1. Try every (learning rate, epochs) pair from config.toml; score each on VALIDATION only.
    python training/train.py sweep --machine rtx4050

    # 2. Train once with the winning pair, save the checkpoint, evaluate on validation AND test.
    python training/train.py final --machine rtx4050 --lr 5e-5 --epochs 5

Training uses FP16 mixed precision (autocast + gradient scaling) on CUDA. Every reported
metric comes from a separate FP32 evaluation pass.

Add --dry-run to either mode to check the code end to end in under a minute: it uses a few
hundred messages and one epoch, and writes no results file and no checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from intent_router.config import DATA_DIR, REPO_ROOT, load_config
from intent_router.data import load_labels, load_splits
from intent_router.results import MACHINES, git_commit, write_result

PACKAGES = ["torch", "transformers", "tokenizers", "datasets", "scikit-learn", "numpy"]


# --------------------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    """Seed every random number generator the run touches.

    The seed fixes the new classifier head's starting weights, the dropout masks and the
    order of training batches.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device


def make_deterministic() -> None:
    """Ask PyTorch for deterministic GPU kernels, so the same seed gives the same model.

    Some fast CUDA kernels add numbers in a different order on each run, so results can
    drift slightly. This setting picks deterministic versions instead, and raises an error
    if an operation has none. cuBLAS needs the workspace variable set before its first use.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    # Keep FP32 math true FP32 (no TF32 shortcut on Ampere/Ada GPUs), so the "FP32
    # evaluation" really is FP32. This is PyTorch's default; we set it to be explicit.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------


def make_loader(
    texts: list[str],
    labels: list[int],
    tokenizer: Any,
    batch_size: int,
    max_length: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    """Batches of tokenized messages with dynamic padding.

    Tokenizing happens per batch (in `collate`), padding only to the longest message in
    that batch, which is the same padding rule the benchmarks use (docs/BENCHMARKING.md).
    A seeded generator makes the shuffled order the same on every run.
    """
    pairs = list(zip(texts, labels, strict=True))

    def collate(batch: list[tuple[str, int]]) -> dict[str, torch.Tensor]:
        batch_texts, batch_labels = zip(*batch, strict=True)
        enc = tokenizer(
            list(batch_texts),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor(batch_labels, dtype=torch.long)
        return dict(enc)

    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        pairs, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, generator=generator
    )


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------


def linear_warmup_then_decay(optimizer: torch.optim.Optimizer, warmup_steps: int, total: int):
    """Learning-rate schedule: rise linearly from 0 to the peak, then fall linearly to 0.

    Warm-up avoids large, noisy updates while the new classifier head is still random;
    the decay lets the model settle at the end. Returns a multiplier on the peak rate.
    """

    def factor(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return max(0.0, (total - step) / max(1, total - warmup_steps))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    lr: float,
    epochs: int,
    tcfg: dict[str, Any],
    use_fp16: bool,
    epoch_callback=None,
) -> list[dict[str, float]]:
    """The training loop: forward pass, loss, backward pass, optimizer step.

    FP16 mixed precision: `autocast` runs the big matrix multiplies in FP16 (fast on the
    GPU's tensor cores) and keeps numerically sensitive ops (softmax, LayerNorm, the loss)
    in FP32. The weights themselves stay FP32. `GradScaler` multiplies the loss by a large
    factor before the backward pass so small FP16 gradients do not round to zero, then
    divides it back out before the optimizer step.
    """
    # AdamW: Adam with weight decay applied directly to the weights. Biases and LayerNorm
    # weights are usually not decayed; that is the common recipe for BERT-style models.
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    params = [
        {
            "params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)],
            "weight_decay": tcfg["weight_decay"],
        },
        {
            "params": [p for n, p in model.named_parameters() if n.endswith(no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(params, lr=lr)
    total_steps = epochs * len(loader)
    scheduler = linear_warmup_then_decay(
        optimizer, int(tcfg["warmup_fraction"] * total_steps), total_steps
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_fp16)

    history = []
    for epoch in range(1, epochs + 1):
        model.train()  # turns dropout on
        start = time.perf_counter()
        loss_sum, n_batches = 0.0, 0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device.type, dtype=torch.float16, enabled=use_fp16):
                # Passing `labels` makes the model compute cross-entropy loss itself.
                loss = model(**batch).loss

            scaler.scale(loss).backward()
            # Clip gradients to a max norm to stop a single bad batch from causing a huge
            # update. Unscale first, so the clip threshold applies to the real gradients.
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["max_grad_norm"])
            scaler.step(optimizer)  # skips the step if the scaled gradients overflowed
            scaler.update()
            scheduler.step()

            loss_sum += loss.item()
            n_batches += 1

        record = {
            "epoch": epoch,
            "train_loss": loss_sum / n_batches,
            "seconds": time.perf_counter() - start,
        }
        if epoch_callback is not None:
            record.update(epoch_callback(epoch))
        history.append(record)
        print(
            "  "
            + "  ".join(
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in record.items()
            )
        )
    return history


# --------------------------------------------------------------------------------------
# Evaluation (always FP32)
# --------------------------------------------------------------------------------------


@torch.inference_mode()
def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple:
    """Run the model in FP32 (no autocast) with dropout off; return (labels, predictions)."""
    model.eval()
    y_true, y_pred = [], []
    for batch in loader:
        labels = batch.pop("labels")
        logits = model(**{k: v.to(device) for k, v in batch.items()}).logits
        y_true.extend(labels.tolist())
        y_pred.extend(logits.argmax(dim=-1).cpu().tolist())
    return y_true, y_pred


def overall_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    """Accuracy, and macro-F1 = the F1 score of each intent, averaged with equal weight."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "num_messages": len(y_true),
    }


# --------------------------------------------------------------------------------------
# Setup shared by both modes
# --------------------------------------------------------------------------------------


def load_base_model(cfg: dict[str, Any], names: list[str], device: torch.device):
    """DistilBERT with a fresh 77-way classification head on top."""
    mcfg = cfg["model"]
    tokenizer = AutoTokenizer.from_pretrained(
        mcfg["base"], revision=mcfg["revision"], cache_dir=str(DATA_DIR)
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        mcfg["base"],
        revision=mcfg["revision"],
        cache_dir=str(DATA_DIR),
        num_labels=len(names),
        # Store label names in the checkpoint's config.json, so it is self-describing.
        id2label=dict(enumerate(names)),
        label2id={name: i for i, name in enumerate(names)},
    )
    return tokenizer, model.to(device)


def get_splits(dry_run: bool) -> dict[str, tuple[list[str], list[int]]]:
    splits = load_splits()
    out = {name: (list(s["text"]), list(s["label"])) for name, s in splits.items()}
    if dry_run:  # a few hundred messages: enough to exercise every line of code
        out = {name: (t[:320], y[:320]) for name, (t, y) in out.items()}
    return out


def gpu_info(device: torch.device) -> dict[str, Any]:
    if device.type != "cuda":
        return {"device": device.type}
    return {
        "device": "cuda",
        "gpu": torch.cuda.get_device_name(device),
        "cuda_runtime": torch.version.cuda,
        "peak_memory_mb": round(torch.cuda.max_memory_allocated(device) / 2**20, 1),
    }


def base_settings(cfg: dict[str, Any], use_fp16: bool, dry_run: bool) -> dict[str, Any]:
    tcfg = cfg["training"]
    return {
        "model": cfg["model"]["base"],
        "model_revision": cfg["model"]["revision"],
        "dataset": cfg["data"]["dataset"],
        "dataset_revision": cfg["data"]["revision"],
        "split_seed": cfg["data"]["seed"],
        "max_seq_length": cfg["model"]["max_seq_length"],
        "padding": "dynamic",
        "seed": tcfg["seed"],
        "batch_size": tcfg["batch_size"],
        "optimizer": "AdamW",
        "weight_decay": tcfg["weight_decay"],
        "lr_schedule": "linear warmup then linear decay",
        "warmup_fraction": tcfg["warmup_fraction"],
        "max_grad_norm": tcfg["max_grad_norm"],
        "train_precision": "fp16 mixed (autocast + GradScaler)" if use_fp16 else "fp32",
        "fp16_method": "autocast" if use_fp16 else None,
        "eval_precision": "fp32 (TF32 off)",
        "deterministic_algorithms": True,
        "selection_metric": "validation macro_f1",
        "dry_run": dry_run,
    }


# --------------------------------------------------------------------------------------
# Mode 1: sweep (validation only)
# --------------------------------------------------------------------------------------


def run_sweep(args: argparse.Namespace, cfg: dict[str, Any], device: torch.device) -> None:
    tcfg = cfg["training"]
    names = load_labels()
    data = get_splits(args.dry_run)
    del data["test"]  # the sweep must never see the test set (hard rule 3)
    max_len = cfg["model"]["max_seq_length"]

    grid = [(lr, ep) for lr in tcfg["learning_rates"] for ep in tcfg["epochs"]]
    if args.dry_run:
        grid = grid[:1]
    runs = []
    for lr, epochs in grid:
        if args.dry_run:
            epochs = 1
        print(f"\n=== lr={lr:g} epochs={epochs} ===")
        set_seed(tcfg["seed"])  # every grid point starts from the same seed
        tokenizer, model = load_base_model(cfg, names, device)
        train_loader = make_loader(
            *data["train"], tokenizer, tcfg["batch_size"], max_len, shuffle=True, seed=tcfg["seed"]
        )
        val_loader = make_loader(
            *data["validation"],
            tokenizer,
            tcfg["eval_batch_size"],
            max_len,
            shuffle=False,
            seed=tcfg["seed"],
        )

        start = time.perf_counter()
        history = train_model(model, train_loader, device, lr, epochs, tcfg, args.fp16)
        train_seconds = time.perf_counter() - start
        val = overall_metrics(*predict(model, val_loader, device))
        print(f"  validation: accuracy={val['accuracy']:.4f} macro_f1={val['macro_f1']:.4f}")
        runs.append(
            {
                "lr": lr,
                "epochs": epochs,
                "validation": val,
                "train_seconds": train_seconds,
                "history": history,
            }
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    best = max(runs, key=lambda r: r["validation"]["macro_f1"])
    print("\nSweep results (validation):")
    for r in sorted(runs, key=lambda r: -r["validation"]["macro_f1"]):
        v = r["validation"]
        print(
            f"  lr={r['lr']:<7g} epochs={r['epochs']:<3} "
            f"macro_f1={v['macro_f1']:.4f} accuracy={v['accuracy']:.4f}"
        )
    print(f"\nBest on validation macro-F1: lr={best['lr']:g}, epochs={best['epochs']}")
    print(
        f"Next: python training/train.py final --machine {args.machine} "
        f"--lr {best['lr']:g} --epochs {best['epochs']}"
    )

    if args.dry_run:
        print("Dry run: no results file written.")
        return
    body = {
        "stage": "sweep",
        "settings": {
            **base_settings(cfg, args.fp16, args.dry_run),
            "grid": {"learning_rates": tcfg["learning_rates"], "epochs": tcfg["epochs"]},
        },
        "hardware": gpu_info(device),
        "best": {"lr": best["lr"], "epochs": best["epochs"], "validation": best["validation"]},
        "runs": runs,
    }
    path = write_result(
        "training", args.machine, "pytorch", "fp16" if args.fp16 else "fp32", body, PACKAGES
    )
    print(f"Wrote {path}")


# --------------------------------------------------------------------------------------
# Mode 2: final (train once, save, evaluate on validation and test)
# --------------------------------------------------------------------------------------


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_final(args: argparse.Namespace, cfg: dict[str, Any], device: torch.device) -> None:
    tcfg = cfg["training"]
    names = load_labels()
    data = get_splits(args.dry_run)
    max_len = cfg["model"]["max_seq_length"]
    epochs = 1 if args.dry_run else args.epochs

    out_dir = REPO_ROOT / tcfg["output_dir"]
    if not args.dry_run and out_dir.exists() and not args.overwrite:
        raise SystemExit(f"{out_dir} already exists. Pass --overwrite to replace it.")

    set_seed(tcfg["seed"])
    tokenizer, model = load_base_model(cfg, names, device)
    loaders = {
        split: make_loader(
            *data[split],
            tokenizer,
            tcfg["batch_size"] if split == "train" else tcfg["eval_batch_size"],
            max_len,
            shuffle=(split == "train"),
            seed=tcfg["seed"],
        )
        for split in ("train", "validation", "test")
    }

    print(f"\n=== final: lr={args.lr:g} epochs={epochs} ===")
    start = time.perf_counter()
    history = train_model(model, loaders["train"], device, args.lr, epochs, tcfg, args.fp16)
    train_seconds = time.perf_counter() - start

    # The model is final from here on. Test is evaluated exactly once, for reporting.
    val = overall_metrics(*predict(model, loaders["validation"], device))
    y_true, y_pred = predict(model, loaders["test"], device)
    test = overall_metrics(y_true, y_pred)
    label_ids = list(range(len(names)))
    per_class = classification_report(
        y_true, y_pred, labels=label_ids, target_names=names, output_dict=True, zero_division=0
    )
    # Rows = true intent, columns = predicted intent, both in labels.json order.
    confusion = confusion_matrix(y_true, y_pred, labels=label_ids).tolist()

    print(f"  validation: accuracy={val['accuracy']:.4f} macro_f1={val['macro_f1']:.4f}")
    print(f"  test:       accuracy={test['accuracy']:.4f} macro_f1={test['macro_f1']:.4f}")

    if args.dry_run:
        print("Dry run: no checkpoint and no results file written.")
        return

    # save_pretrained writes config.json (with the label names) and model.safetensors.
    # The tokenizer files go alongside, so the folder alone is enough to run the model.
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    commit = git_commit()
    (out_dir / "training_info.json").write_text(
        json.dumps(
            {
                "lr": args.lr,
                "epochs": epochs,
                "seed": tcfg["seed"],
                "git_commit": commit,
                "test_accuracy_fp32": test["accuracy"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    body = {
        "stage": "final",
        "settings": {
            **base_settings(cfg, args.fp16, args.dry_run),
            "lr": args.lr,
            "epochs": epochs,
        },
        "hardware": gpu_info(device),
        "train_seconds": round(train_seconds, 1),
        "history": history,
        "checkpoint": {
            "path": tcfg["output_dir"],
            "model_safetensors_sha256": sha256(out_dir / "model.safetensors"),
            "num_parameters": sum(p.numel() for p in model.parameters()),
        },
        "validation": val,
        "test": test,
        "accuracy": test["accuracy"],
        "macro_f1": test["macro_f1"],
        "test_per_class": per_class,
        "test_confusion_matrix": {
            "rows": "true",
            "columns": "predicted",
            "label_order": "src/intent_router/labels.json",
            "counts": confusion,
        },
    }
    path = write_result(
        "training", args.machine, "pytorch", "fp16" if args.fp16 else "fp32", body, PACKAGES
    )
    print(f"Saved checkpoint to {out_dir}")
    print(f"Wrote {path}")


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["sweep", "final"])
    parser.add_argument("--machine", required=True, choices=sorted(MACHINES))
    parser.add_argument("--lr", type=float, help="final mode: learning rate chosen by the sweep")
    parser.add_argument("--epochs", type=int, help="final mode: epochs chosen by the sweep")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing checkpoint")
    parser.add_argument("--dry-run", action="store_true", help="tiny run, writes nothing")
    parser.add_argument(
        "--no-fp16",
        dest="fp16",
        action="store_false",
        help="train in plain FP32 (default: FP16 mixed precision on CUDA)",
    )
    args = parser.parse_args()
    if args.mode == "final" and (args.lr is None or args.epochs is None):
        parser.error("final mode needs --lr and --epochs (take them from the sweep)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        args.fp16 = False  # FP16 autocast is a GPU feature here
        print("No CUDA GPU found: training in FP32 on CPU (slow).")
    make_deterministic()
    cfg = load_config()

    if args.mode == "sweep":
        run_sweep(args, cfg, device)
    else:
        run_final(args, cfg, device)


if __name__ == "__main__":
    main()
