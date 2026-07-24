"""
utils.py — Shared utilities for the Skin Disease Classifier.

Provides:
    • Reproducible seeding
    • Device selection (CUDA → CPU fallback)
    • ImageNet transforms (train / val)
    • Dataset loading via ImageFolder
    • Model factory (ConvNeXt-Tiny with custom head)
    • TorchScript / ONNX export helpers
    • Prediction smoothing (moving-average)
    • Confidence-bar colour helper
"""

import json
import os
import random
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_SIZE = 224
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pth"
DISEASE_INFO_PATH = PROJECT_ROOT / "disease_info.json"


# ──────────────────────────────────────────────
# Reproducibility
# ──────────────────────────────────────────────
def set_seed(seed: int = 42) -> None:
    """Set random seeds for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ──────────────────────────────────────────────
# Device
# ──────────────────────────────────────────────
def get_device() -> torch.device:
    """Auto-detect best available device (CUDA → CPU)."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[INFO] Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("[INFO] CUDA not available — using CPU.")
    return device


# ──────────────────────────────────────────────
# Transforms
# ──────────────────────────────────────────────
def get_train_transforms() -> transforms.Compose:
    """Strong augmentation pipeline for training."""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2,
                               saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_val_transforms() -> transforms.Compose:
    """Minimal pipeline for validation / inference."""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# ──────────────────────────────────────────────
# Datasets
# ──────────────────────────────────────────────
def load_datasets(
    data_dir: str = "data",
    batch_size: int = 32,
    num_workers: int = 4,
) -> Tuple[
    torch.utils.data.DataLoader,
    torch.utils.data.DataLoader,
    List[str],
]:
    """
    Load train/val ImageFolder datasets.

    Returns
    -------
    train_loader, val_loader, class_names
    """
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")

    train_ds = datasets.ImageFolder(train_dir, transform=get_train_transforms())
    val_ds = datasets.ImageFolder(val_dir, transform=get_val_transforms())

    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    class_names = train_ds.classes
    print(f"[INFO] Classes ({len(class_names)}): {class_names}")
    print(f"[INFO] Train samples: {len(train_ds)}  |  Val samples: {len(val_ds)}")
    return train_loader, val_loader, class_names


def resolve_class_names(
    model_path: str = str(DEFAULT_MODEL_PATH),
    data_dir: str = "data",
) -> List[str]:
    """
    Resolve class names from model metadata, or recover from dataset folders.

    If class names are recovered from dataset folders, this function writes
    `class_names.json` next to the checkpoint so future runs are fast.
    """
    meta_path = Path(model_path).parent / "class_names.json"

    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            class_names = json.load(f)
        if isinstance(class_names, list) and class_names:
            return class_names
        raise ValueError(f"Invalid class_names.json format at {meta_path}")

    for split in ("train", "val"):
        split_dir = Path(data_dir) / split
        if split_dir.exists():
            ds = datasets.ImageFolder(str(split_dir))
            if ds.classes:
                class_names = ds.classes
                meta_path.parent.mkdir(parents=True, exist_ok=True)
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(class_names, f)
                print(f"[INFO] Recovered class names from {split_dir} and saved → {meta_path}")
                return class_names

    raise FileNotFoundError(
        "Could not resolve class names. Expected models/class_names.json or a "
        "dataset folder at data/train or data/val."
    )


# ──────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────
def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    """
    Load ConvNeXt-Tiny (ImageNet weights) and replace the classifier head.

    Parameters
    ----------
    num_classes : int
        Number of target disease classes.
    pretrained : bool
        Whether to load ImageNet-pretrained weights.

    Returns
    -------
    nn.Module
    """
    weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.convnext_tiny(weights=weights)

    # ConvNeXt classifier: Sequential(LayerNorm, Flatten, Linear)
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(in_features, num_classes)
    return model


def load_trained_model(
    model_path: str,
    num_classes: int,
    device: torch.device,
) -> nn.Module:
    """Load a saved checkpoint for inference."""
    model = build_model(num_classes=num_classes, pretrained=False)
    state = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


# ──────────────────────────────────────────────
# Export helpers
# ──────────────────────────────────────────────
def export_torchscript(model: nn.Module, save_path: str, device: torch.device) -> None:
    """Export model to TorchScript (.pt)."""
    model.eval()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=device)
    scripted = torch.jit.trace(model, dummy)
    scripted.save(save_path)
    print(f"[INFO] TorchScript model saved → {save_path}")


def export_onnx(model: nn.Module, save_path: str, device: torch.device) -> None:
    """Export model to ONNX."""
    model.eval()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=device)
    torch.onnx.export(
        model,
        dummy,
        save_path,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        opset_version=17,
    )
    print(f"[INFO] ONNX model saved → {save_path}")


# ──────────────────────────────────────────────
# Disease info loader
# ──────────────────────────────────────────────
def load_disease_info(path: str = str(DISEASE_INFO_PATH)) -> Dict:
    """Load disease information from a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ──────────────────────────────────────────────
# Prediction smoother (moving average)
# ──────────────────────────────────────────────
class PredictionSmoother:
    """Smooth real-time predictions over the last *N* frames."""

    def __init__(self, num_classes: int, window: int = 5):
        self.window = window
        self.num_classes = num_classes
        self.buffer: deque = deque(maxlen=window)

    def update(self, probs: np.ndarray) -> Tuple[int, float]:
        """
        Add a new probability vector and return smoothed prediction.

        Returns
        -------
        (class_idx, confidence)
        """
        self.buffer.append(probs)
        avg = np.mean(list(self.buffer), axis=0)
        idx = int(np.argmax(avg))
        return idx, float(avg[idx])


# ──────────────────────────────────────────────
# Confidence colour
# ──────────────────────────────────────────────
def confidence_color(conf: float) -> Tuple[int, int, int]:
    """Return BGR colour for a confidence value (OpenCV convention)."""
    if conf >= 0.80:
        return (0, 200, 0)      # green
    elif conf >= 0.50:
        return (0, 200, 255)    # yellow
    else:
        return (0, 0, 255)      # red


def confidence_color_hex(conf: float) -> str:
    """Return hex colour string for Streamlit."""
    if conf >= 0.80:
        return "#00C853"   # green
    elif conf >= 0.50:
        return "#FFD600"   # yellow
    else:
        return "#FF1744"   # red
