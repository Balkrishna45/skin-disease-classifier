"""
inference.py — Single-image inference for the Skin Disease Classifier.

Usage
-----
    python inference.py --image path/to/image.jpg
    python inference.py --image path/to/image.jpg --gradcam

Outputs predicted class, confidence score, and optional Grad-CAM overlay.
"""

import argparse

import cv2
import numpy as np
import torch
from PIL import Image

from utils import (
    DEFAULT_MODEL_PATH,
    PROJECT_ROOT,
    get_device,
    get_val_transforms,
    load_disease_info,
    resolve_class_names,
    load_trained_model,
    set_seed,
)


def predict_image(
    image_path: str,
    model: torch.nn.Module,
    class_names: list,
    device: torch.device,
) -> tuple:
    """
    Run inference on a single image.

    Returns
    -------
    (predicted_class_name, confidence, probabilities)
    """
    transform = get_val_transforms()
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

    idx = int(np.argmax(probs))
    return class_names[idx], float(probs[idx]), probs


def display_disease_info(class_name: str) -> None:
    """Print disease information panel."""
    try:
        info = load_disease_info()
    except FileNotFoundError:
        print("[WARN] disease_info.json not found. Skipping info panel.")
        return

    entry = info.get(class_name, info.get("Unknown", {}))
    print(f"\n{'─'*50}")
    print(f"  Disease: {class_name}")
    print(f"{'─'*50}")
    print(f"  Description : {entry.get('description', 'N/A')}")
    print(f"  Symptoms    : {', '.join(entry.get('symptoms', []))}")
    print(f"  Causes      : {', '.join(entry.get('causes', []))}")
    print(f"  Treatment   : {', '.join(entry.get('treatment', []))}")
    print(f"{'─'*50}\n")


def main(args):
    set_seed(42)
    device = get_device()

    # Load class names
    class_names = resolve_class_names(args.model_path, data_dir=args.data_dir)

    num_classes = len(class_names)
    model = load_trained_model(args.model_path, num_classes, device)

    # Predict
    name, conf, probs = predict_image(args.image, model, class_names, device)

    # Check confidence threshold
    CONFIDENCE_MIN = 0.85
    if conf < CONFIDENCE_MIN:
        print(f"\n  ⚠️  Low Confidence")
        print(f"  Score: {conf:.2%} (minimum required: {CONFIDENCE_MIN:.0%})")
        print(f"  ⟹ Cannot classify with confidence. Please provide a clearer image.")
        return
    
    print(f"\n  Prediction : {name}")
    print(f"  Confidence : {conf:.2%}")

    # Disease info
    display_disease_info(name)

    # Optional Grad-CAM
    if args.gradcam:
        from gradcam import generate_gradcam

        out_path = str(PROJECT_ROOT / "outputs" / "gradcam_overlay.png")
        generate_gradcam(model, args.image, class_names, device, save_path=out_path)
        print(f"[INFO] Grad-CAM saved → {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Skin Disease Inference")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument(
        "--model_path", type=str, default=str(DEFAULT_MODEL_PATH),
        help="Path to trained model checkpoint",
    )
    parser.add_argument(
        "--data_dir", type=str, default="data",
        help="Dataset root used as fallback source for class names",
    )
    parser.add_argument("--gradcam", action="store_true", help="Generate Grad-CAM overlay")
    args = parser.parse_args()
    main(args)
