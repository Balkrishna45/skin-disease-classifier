"""
evaluate.py — Evaluate a trained Skin Disease Classifier.

Usage
-----
    python evaluate.py --data_dir data --model_path models/best_model.pth

Outputs:
    • Per-class precision, recall, F1-score
    • Overall accuracy
    • Confusion matrix (saved as image)
"""

import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from utils import (
    DEFAULT_MODEL_PATH,
    PROJECT_ROOT,
    get_device,
    get_val_transforms,
    load_trained_model,
    set_seed,
)
from torchvision import datasets


def evaluate(args):
    set_seed(42)
    device = get_device()

    # ── Load class names ──
    meta_path = Path(args.model_path).parent / "class_names.json"
    if meta_path.exists():
        with open(meta_path) as f:
            class_names = json.load(f)
    else:
        # Fall back: read from dataset folder names
        val_dir = os.path.join(args.data_dir, "val")
        class_names = sorted(
            d for d in os.listdir(val_dir)
            if os.path.isdir(os.path.join(val_dir, d))
        )

    num_classes = len(class_names)
    print(f"[INFO] Evaluating {num_classes} classes: {class_names}")

    # ── Dataset ──
    val_ds = datasets.ImageFolder(
        os.path.join(args.data_dir, "val"),
        transform=get_val_transforms(),
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # ── Model ──
    model = load_trained_model(args.model_path, num_classes, device)

    # ── Inference ──
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            _, preds = outputs.max(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # ── Metrics ──
    acc = accuracy_score(all_labels, all_preds)
    report = classification_report(
        all_labels, all_preds, target_names=class_names, digits=4
    )
    print(f"\n{'='*60}")
    print(f"  Overall Accuracy: {acc:.4f}")
    print(f"{'='*60}")
    print(report)

    # ── Confusion Matrix ──
    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(max(8, num_classes), max(6, num_classes * 0.8)))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, values_format="d")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()

    out_dir = str(PROJECT_ROOT / "outputs")
    os.makedirs(out_dir, exist_ok=True)
    cm_path = os.path.join(out_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"[INFO] Confusion matrix saved → {cm_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Skin Disease Classifier")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument(
        "--model_path", type=str, default=str(DEFAULT_MODEL_PATH),
        help="Path to the saved .pth checkpoint",
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()
    evaluate(args)
