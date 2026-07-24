"""
gradcam.py — Grad-CAM visualisation for ConvNeXt-Tiny.

Usage
-----
    python gradcam.py --image path/to/image.jpg

Generates a heatmap overlay showing which regions drove the prediction.
"""

import argparse
import os
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from utils import (
    DEFAULT_MODEL_PATH,
    IMG_SIZE,
    PROJECT_ROOT,
    get_device,
    get_val_transforms,
    resolve_class_names,
    load_trained_model,
    set_seed,
)


# ──────────────────────────────────────────────
# Grad-CAM implementation
# ──────────────────────────────────────────────
class GradCAM:
    """
    Gradient-weighted Class Activation Mapping.

    Works by hooking into the last convolutional feature map
    of the model and computing the gradient-weighted sum.
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer

        self.gradients: Optional[torch.Tensor] = None
        self.activations: Optional[torch.Tensor] = None

        # Register hooks
        self._fwd_hook = target_layer.register_forward_hook(self._save_activation)
        self._bwd_hook = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(
        self, input_tensor: torch.Tensor, target_class: Optional[int] = None
    ) -> np.ndarray:
        """
        Compute Grad-CAM heatmap.

        Parameters
        ----------
        input_tensor : (1, 3, H, W) tensor
        target_class : class index; if None, use predicted class.

        Returns
        -------
        cam : (H, W) numpy array normalised to [0, 1].
        """
        self.model.eval()
        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1.0
        output.backward(gradient=one_hot, retain_graph=True)

        # Global-average-pool the gradients → channel weights
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)
        cam = cam.squeeze().cpu().numpy()

        # Normalise to [0, 1]
        if cam.max() - cam.min() > 1e-8:
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)

        return cam

    def remove_hooks(self):
        self._fwd_hook.remove()
        self._bwd_hook.remove()


# ──────────────────────────────────────────────
# Overlay helper
# ──────────────────────────────────────────────
def overlay_heatmap(
    image: np.ndarray, cam: np.ndarray, alpha: float = 0.5
) -> np.ndarray:
    """
    Overlay Grad-CAM heatmap on the original image.

    Parameters
    ----------
    image : (H, W, 3) BGR uint8
    cam   : (h, w) float32 normalised heatmap
    alpha : blending weight

    Returns
    -------
    blended : (H, W, 3) BGR uint8
    """
    h, w = image.shape[:2]
    cam_resized = cv2.resize(cam, (w, h))

    # Denoise small speckles and improve visual focus.
    cam_resized = cv2.GaussianBlur(cam_resized, (0, 0), sigmaX=2.0, sigmaY=2.0)

    # Robust normalization to avoid one bright outlier dominating the map.
    lo = np.percentile(cam_resized, 5)
    hi = np.percentile(cam_resized, 99)
    if hi - lo > 1e-8:
        cam_resized = np.clip((cam_resized - lo) / (hi - lo), 0.0, 1.0)
    else:
        cam_resized = np.zeros_like(cam_resized)

    heatmap = cv2.applyColorMap(
        (cam_resized * 255).astype(np.uint8), cv2.COLORMAP_JET
    )
    blended = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)
    return blended


def resolve_gradcam_target_layer(model: torch.nn.Module) -> torch.nn.Module:
    """
    Choose a ConvNeXt layer with better spatial detail for Grad-CAM.

    Using the last block of stage-3 (14x14) tends to localize lesions better
    than using the final stage output (7x7), which is often too coarse.
    """
    # Preferred: stage-3 last block depthwise conv (good spatial focus).
    try:
        return model.features[5][-1].block[0]
    except Exception:
        pass

    # Fallback: last block of final stage.
    try:
        return model.features[-1][-1]
    except Exception:
        pass

    # Final fallback keeps backward compatibility.
    return model.features[-1]


# ──────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────
def generate_gradcam(
    model: torch.nn.Module,
    image_path: str,
    class_names: list,
    device: torch.device,
    save_path: str = "outputs/gradcam_overlay.png",
) -> np.ndarray:
    """
    Generate and save a Grad-CAM overlay for the given image.

    Uses the last stage of ConvNeXt features (model.features[-1]).
    """
    # Target layer tuned for better spatial localization.
    target_layer = resolve_gradcam_target_layer(model)

    grad_cam = GradCAM(model, target_layer)

    # Prepare input
    transform = get_val_transforms()
    pil_img = Image.open(image_path).convert("RGB")
    input_tensor = transform(pil_img).unsqueeze(0).to(device)

    # Forward + backward
    cam = grad_cam(input_tensor)
    pred_idx = model(input_tensor).argmax(dim=1).item()
    pred_name = class_names[pred_idx]

    grad_cam.remove_hooks()

    # Overlay on original image
    orig_bgr = cv2.imread(image_path)
    if orig_bgr is None:
        orig_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    blended = overlay_heatmap(orig_bgr, cam, alpha=0.5)

    # Add label
    cv2.putText(
        blended,
        f"Pred: {pred_name}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
    )

    # Save
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    cv2.imwrite(save_path, blended)
    print(f"[INFO] Grad-CAM overlay saved → {save_path}")

    return blended


# ──────────────────────────────────────────────
# CLI entry-point
# ──────────────────────────────────────────────
def main(args):
    set_seed(42)
    device = get_device()

    class_names = resolve_class_names(args.model_path, data_dir=args.data_dir)

    model = load_trained_model(args.model_path, len(class_names), device)
    generate_gradcam(model, args.image, class_names, device, save_path=args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Grad-CAM Visualisation")
    parser.add_argument("--image", type=str, required=True, help="Input image path")
    parser.add_argument(
        "--model_path", type=str, default=str(DEFAULT_MODEL_PATH),
    )
    parser.add_argument(
        "--data_dir", type=str, default="data",
        help="Dataset root used as fallback source for class names",
    )
    parser.add_argument(
        "--output", type=str, default=str(PROJECT_ROOT / "outputs" / "gradcam_overlay.png"),
    )
    args = parser.parse_args()
    main(args)
