"""
train.py — Training script for the Skin Disease Classifier.

Usage
-----
    python train.py --data_dir data --epochs 30 --batch_size 32 --lr 1e-4

Features:
    • ConvNeXt-Tiny (ImageNet pretrained) — full fine-tuning
    • AdamW optimiser + CosineAnnealingLR scheduler
    • Early stopping on validation loss
    • Saves best model checkpoint
    • Plots training / validation loss & accuracy curves
    • Optional TorchScript + ONNX export
"""

import argparse
import json
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from utils import (
    DEFAULT_MODEL_PATH,
    PROJECT_ROOT,
    build_model,
    export_onnx,
    export_torchscript,
    get_device,
    load_datasets,
    set_seed,
)


# ──────────────────────────────────────────────
# Early stopping
# ──────────────────────────────────────────────
class EarlyStopping:
    """Stop training when validation loss stops improving."""

    def __init__(self, patience: int = 7, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.should_stop = False

    def __call__(self, val_loss: float) -> None:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                print(f"[INFO] Early stopping triggered (patience={self.patience}).")


# ──────────────────────────────────────────────
# Training loop
# ──────────────────────────────────────────────
def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple:
    """Run one training epoch. Returns (avg_loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple:
    """Run validation. Returns (avg_loss, accuracy)."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


# ──────────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────────
def plot_curves(history: dict, save_dir: str) -> None:
    """Save training/validation loss and accuracy curves."""
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss
    axes[0].plot(history["train_loss"], label="Train Loss")
    axes[0].plot(history["val_loss"], label="Val Loss")
    axes[0].set_title("Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)

    # Accuracy
    axes[1].plot(history["train_acc"], label="Train Acc")
    axes[1].plot(history["val_acc"], label="Val Acc")
    axes[1].set_title("Accuracy Curves")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[INFO] Curves saved → {path}")


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main(args):
    set_seed(args.seed)
    device = get_device()
    checkpoint_path = Path(args.checkpoint_path)

    # Data
    train_loader, val_loader, class_names = load_datasets(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    num_classes = len(class_names)

    # Model
    model = build_model(num_classes=num_classes, pretrained=True).to(device)

    # Loss / optimiser / scheduler
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    early_stop = EarlyStopping(patience=args.patience)

    # History
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    best_val_acc = 0.0
    start_epoch = 1
    model_dir = os.path.dirname(str(DEFAULT_MODEL_PATH))
    os.makedirs(model_dir, exist_ok=True)

    # Resume from a full training checkpoint when available.
    if args.resume and checkpoint_path.exists():
        checkpoint = torch.load(str(checkpoint_path), map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        history = checkpoint.get("history", history)
        best_val_acc = float(checkpoint.get("best_val_acc", 0.0))
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        early_stop.counter = int(checkpoint.get("early_stop_counter", 0))
        early_stop.best_loss = float(checkpoint.get("early_stop_best_loss", float("inf")))
        print(f"[INFO] Resumed from checkpoint → {checkpoint_path} (next epoch: {start_epoch})")
    elif args.resume and Path(DEFAULT_MODEL_PATH).exists():
        # Fallback when only best weights exist from older runs.
        state = torch.load(str(DEFAULT_MODEL_PATH), map_location=device, weights_only=True)
        model.load_state_dict(state)
        print(
            "[INFO] Loaded existing best weights, but full checkpoint was not found. "
            "Optimizer/scheduler state will start fresh."
        )

    print(f"\n{'='*60}")
    print(f" Training ConvNeXt-Tiny  |  {num_classes} classes  |  {args.epochs} epochs")
    print(f"{'='*60}\n")

    if start_epoch > args.epochs:
        print(
            f"[INFO] Checkpoint is already at epoch {start_epoch - 1}, "
            f"which is >= requested epochs ({args.epochs}). Nothing to do."
        )
        return

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch:>3}/{args.epochs}  |  "
            f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f}  |  "
            f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.4f}  |  "
            f"LR: {scheduler.get_last_lr()[0]:.2e}  |  {elapsed:.1f}s"
        )

        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), str(DEFAULT_MODEL_PATH))
            print(f"  ✓ Best model saved (val_acc={val_acc:.4f})")

        # Save full training state every epoch to support true resume.
        torch.save(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "best_val_acc": best_val_acc,
                "history": history,
                "early_stop_counter": early_stop.counter,
                "early_stop_best_loss": early_stop.best_loss,
                "class_names": class_names,
                "args": vars(args),
            },
            str(checkpoint_path),
        )

        # Early stopping
        early_stop(val_loss)
        if early_stop.should_stop:
            break

    print(f"\n[INFO] Training complete. Best val accuracy: {best_val_acc:.4f}")

    # Save class names alongside the model
    meta_path = Path(model_dir) / "class_names.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(class_names, f)
    print(f"[INFO] Class names saved → {meta_path}")

    # Plot curves
    plot_curves(history, save_dir=str(PROJECT_ROOT / "outputs"))

    # Export
    if args.export_torchscript:
        ts_path = str(Path(model_dir) / "model_scripted.pt")
        export_torchscript(model, ts_path, device)
    if args.export_onnx:
        onnx_path = str(Path(model_dir) / "model.onnx")
        export_onnx(model, onnx_path, device)


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Skin Disease Classifier")
    parser.add_argument("--data_dir", type=str, default="data", help="Root data directory")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-2, help="Weight decay")
    parser.add_argument("--patience", type=int, default=7, help="Early stopping patience")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=str(Path(DEFAULT_MODEL_PATH).with_name("last_checkpoint.pth")),
        help="Path to full training checkpoint used for resume.",
    )
    parser.add_argument(
        "--resume",
        dest="resume",
        action="store_true",
        help="Resume from checkpoint if available (default).",
    )
    parser.add_argument(
        "--no_resume",
        dest="resume",
        action="store_false",
        help="Start a fresh run and ignore existing checkpoints.",
    )
    parser.set_defaults(resume=True)
    parser.add_argument("--export_torchscript", action="store_true", help="Export TorchScript model")
    parser.add_argument("--export_onnx", action="store_true", help="Export ONNX model")
    args = parser.parse_args()
    main(args)
