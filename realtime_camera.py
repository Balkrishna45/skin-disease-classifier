"""
realtime_camera.py — Live webcam skin-disease classification with OpenCV.

Usage
-----
    python realtime_camera.py
    python realtime_camera.py --camera 1 --model_path models/best_model.pth

Features:
    • Real-time inference with ConvNeXt-Tiny
    • Centre-region bounding box
    • Disease name + confidence overlay
    • Animated confidence bar (colour-coded)
    • Prediction smoothing via moving average
    • Press 'q' to quit
"""

import argparse

import cv2
import numpy as np
import torch
from PIL import Image

from utils import (
    DEFAULT_MODEL_PATH,
    IMG_SIZE,
    PredictionSmoother,
    confidence_color,
    get_device,
    get_val_transforms,
    resolve_class_names,
    load_trained_model,
    set_seed,
)


def draw_confidence_bar(
    frame: np.ndarray,
    confidence: float,
    x: int = 20,
    y: int = 70,
    width: int = 250,
    height: int = 25,
) -> None:
    """Draw an animated colour-coded confidence bar on the frame."""
    colour = confidence_color(confidence)
    filled = int(width * confidence)

    # Background
    cv2.rectangle(frame, (x, y), (x + width, y + height), (50, 50, 50), -1)
    # Filled portion
    cv2.rectangle(frame, (x, y), (x + filled, y + height), colour, -1)
    # Border
    cv2.rectangle(frame, (x, y), (x + width, y + height), (200, 200, 200), 1)
    # Percentage text
    cv2.putText(
        frame,
        f"{confidence:.1%}",
        (x + width + 10, y + height - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
    )


def draw_center_roi(frame: np.ndarray) -> tuple:
    """Draw a bounding box around the centre region of the frame."""
    h, w = frame.shape[:2]
    size = min(h, w) // 2
    x1 = (w - size) // 2
    y1 = (h - size) // 2
    x2 = x1 + size
    y2 = y1 + size
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
    return x1, y1, x2, y2


def preprocess_frame(frame: np.ndarray, transform) -> torch.Tensor:
    """Convert an OpenCV BGR frame to a preprocessed tensor."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    tensor = transform(pil).unsqueeze(0)
    return tensor


def run_camera(args):
    set_seed(42)
    device = get_device()

    # Class names
    class_names = resolve_class_names(args.model_path, data_dir=args.data_dir)

    num_classes = len(class_names)
    model = load_trained_model(args.model_path, num_classes, device)
    transform = get_val_transforms()
    smoother = PredictionSmoother(num_classes, window=args.smooth_window)

    # Open camera
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {args.camera}")

    print("[INFO] Camera started. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Failed to grab frame. Exiting.")
            break

        # Draw centre ROI
        x1, y1, x2, y2 = draw_center_roi(frame)

        # Crop centre region for inference
        roi = frame[y1:y2, x1:x2]
        tensor = preprocess_frame(roi, transform).to(device)

        # Inference
        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

        # Smoothed prediction
        pred_idx, confidence = smoother.update(probs)
        pred_name = class_names[pred_idx]

        # ── Overlay ──
        colour = confidence_color(confidence)

        # Disease name
        cv2.putText(
            frame,
            f"{pred_name}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            colour,
            2,
            cv2.LINE_AA,
        )

        # Confidence bar
        draw_confidence_bar(frame, confidence, x=20, y=55, width=250, height=22)

        # Top-3 predictions (small text)
        top3 = np.argsort(probs)[::-1][:3]
        for i, idx in enumerate(top3):
            text = f"{class_names[idx]}: {probs[idx]:.1%}"
            cv2.putText(
                frame,
                text,
                (20, 110 + i * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

        cv2.imshow("Skin Disease Classifier — Live", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Camera stopped.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-time Camera Classification")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument(
        "--model_path", type=str, default=str(DEFAULT_MODEL_PATH),
    )
    parser.add_argument(
        "--data_dir", type=str, default="data",
        help="Dataset root used as fallback source for class names",
    )
    parser.add_argument(
        "--smooth_window", type=int, default=5,
        help="Moving-average window for prediction smoothing",
    )
    args = parser.parse_args()
    run_camera(args)
