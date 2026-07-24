"""
app.py — Streamlit web application for the Skin Disease Classifier.

Run
---
    streamlit run app.py

Features:
    • Upload an image for classification
    • Live webcam capture via Streamlit camera input
    • Animated confidence meter (colour-coded progress bar)
    • Disease information panel (from disease_info.json)
    • Grad-CAM heatmap overlay
    • Top-k prediction chart
    • Fully offline — no external API calls
"""

import os
import tempfile

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image
import matplotlib.pyplot as plt

from utils import (
    DEFAULT_MODEL_PATH,
    IMG_SIZE,
    PROJECT_ROOT,
    confidence_color_hex,
    get_device,
    get_val_transforms,
    resolve_class_names,
    load_disease_info,
    load_trained_model,
    set_seed,
)
from gemini_treatment import display_gemini_treatment

# ──────────────────────────────────────────────
# Configure matplotlib for Streamlit
# ──────────────────────────────────────────────
plt.style.use('default')
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'

# ──────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Skin Disease Classifier",
    page_icon="🩺",
    layout="wide",
)


# ──────────────────────────────────────────────
# Cached model loading
# ──────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model…")
def load_model():
    """Load model, class names, and disease info once."""
    set_seed(42)
    device = get_device()

    try:
        class_names = resolve_class_names(str(DEFAULT_MODEL_PATH), data_dir="data")
    except (FileNotFoundError, ValueError) as e:
        st.error(f"⚠️ {e}")
        st.stop()

    model = load_trained_model(str(DEFAULT_MODEL_PATH), len(class_names), device)
    disease_info = load_disease_info()
    return model, class_names, disease_info, device


# ──────────────────────────────────────────────
# Prediction helper
# ──────────────────────────────────────────────
def classify(image: Image.Image, model, class_names, device):
    """Return (predicted_name, confidence, all_probs)."""
    transform = get_val_transforms()
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

    idx = int(np.argmax(probs))
    return class_names[idx], float(probs[idx]), probs


def decide_display_prediction(
    pred_name: str,
    confidence: float,
    probs: np.ndarray,
    confidence_threshold: float,
    margin_threshold: float,
) -> tuple[str, bool, float]:
    """
    Decide whether to show a disease prediction or abstain.

    Returns
    -------
    display_name, is_abstained, margin
    """
    if len(probs) > 1:
        top2 = np.sort(probs)[-2:]
        margin = float(top2[-1] - top2[-2])
    else:
        margin = confidence

    is_abstained = (confidence < confidence_threshold) or (margin < margin_threshold)
    if is_abstained:
        return "No apparent disease detected", True, margin
    return pred_name, False, margin


# ──────────────────────────────────────────────
# Grad-CAM helper
# ──────────────────────────────────────────────
def compute_gradcam(image: Image.Image, model, class_names, device) -> np.ndarray:
    """Generate a Grad-CAM overlay (RGB uint8) for display."""
    from gradcam import GradCAM, overlay_heatmap, resolve_gradcam_target_layer

    transform = get_val_transforms()
    tensor = transform(image).unsqueeze(0).to(device)

    target_layer = resolve_gradcam_target_layer(model)
    gc = GradCAM(model, target_layer)
    cam = gc(tensor)
    gc.remove_hooks()

    orig = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    blended = overlay_heatmap(orig, cam, alpha=0.5)
    return cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)


# ──────────────────────────────────────────────
# UI components
# ──────────────────────────────────────────────
def render_confidence_meter(confidence: float) -> None:
    """Display a colour-coded confidence bar."""
    colour = confidence_color_hex(confidence)
    st.markdown(
        f"""
        <div style="margin: 0.5rem 0;">
            <div style="
                background: #333;
                border-radius: 8px;
                overflow: hidden;
                height: 28px;
                width: 100%;
            ">
                <div style="
                    width: {confidence * 100:.1f}%;
                    background: {colour};
                    height: 100%;
                    border-radius: 8px;
                    transition: width 0.5s ease;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    color: #fff;
                    font-weight: bold;
                    font-size: 0.85rem;
                ">{confidence:.1%}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disease_panel(class_name: str, info: dict) -> None:
    """Render the disease information panel."""
    entry = info.get(class_name, info.get("Unknown", {}))

    st.markdown(f"### 📋 {class_name}")
    st.markdown(f"**Description:** {entry.get('description', 'N/A')}")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**🔍 Symptoms**")
        for s in entry.get("symptoms", []):
            st.markdown(f"- {s}")
        st.markdown("**⚠️ Causes**")
        for c in entry.get("causes", []):
            st.markdown(f"- {c}")
    with col2:
        st.markdown("**💊 Treatment**")
        for t in entry.get("treatment", []):
            st.markdown(f"- {t}")


def render_top_predictions(probs: np.ndarray, class_names: list, k: int = 5) -> None:
    """Show a bar chart of the top-k predictions using Streamlit."""
    try:
        # Get top k predictions
        top_idx = np.argsort(probs)[::-1][:k]
        top_names = [class_names[i] for i in top_idx]
        top_scores = probs[top_idx]
        
        # Create DataFrame for Streamlit bar chart
        import pandas as pd
        df = pd.DataFrame({
            'Disease': top_names,
            'Confidence': top_scores
        })
        
        # Use Streamlit's native bar chart
        st.bar_chart(df.set_index('Disease'), height=400, use_container_width=True)
        
        # Also show as metric values
        col1, col2, col3 = st.columns(3)
        for i, (name, score) in enumerate(zip(top_names[:3], top_scores[:3])):
            with [col1, col2, col3][i]:
                st.metric(f"#{i+1} {name}", f"{score*100:.1f}%")
        
    except Exception as e:
        st.warning(f"Could not display chart: {str(e)}")


# ──────────────────────────────────────────────
# Main app
# ──────────────────────────────────────────────
def main():
    st.title("🩺 Skin Disease Classifier")
    st.caption(
        "ConvNeXt-Tiny  •  Offline  •  Grad-CAM  •  "
        "Upload an image or use your camera"
    )

    model, class_names, disease_info, device = load_model()

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        show_gradcam = st.checkbox("Show Grad-CAM overlay", value=True)
        confidence_threshold = st.slider(
            "Confidence threshold", 0.0, 1.0, 0.0, 0.01,
            help="Minimum confidence required. Below this, shows 'No apparent disease detected'.",
        )
        margin_threshold = st.slider(
            "Class-separation margin", 0.0, 0.5, 0.0, 0.01,
            help="If top-1 and top-2 probabilities are too close, prediction is treated as uncertain.",
        )
        st.markdown("---")
        st.markdown(
            "**Device:** " + ("🟢 GPU" if device.type == "cuda" else "🔵 CPU")
        )
        st.markdown(f"**Classes:** {len(class_names)}")
        st.markdown(f"**Model:** ConvNeXt-Tiny")

    # Input source (mobile-first)
    input_mode = st.radio(
        "Image Source",
        ["Quick Capture (Mobile Friendly)", "Live Camera", "Upload from Gallery"],
        horizontal=True,
    )

    pil_image = None

    if input_mode == "Quick Capture (Mobile Friendly)":
        st.caption(
            "On phones, this is the easiest option. Tap below and choose Camera or Gallery."
        )
        quick_file = st.file_uploader(
            "Capture or choose a skin image",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            key="quick_capture_uploader",
        )
        if quick_file is not None:
            pil_image = Image.open(quick_file).convert("RGB")

    elif input_mode == "Live Camera":
        st.info(
            "If camera access fails on mobile, switch to Quick Capture. "
            "Some mobile browsers block live camera on non-HTTPS pages."
        )
        cam_input = st.camera_input("Take a photo")
        if cam_input is not None:
            pil_image = Image.open(cam_input).convert("RGB")

    else:
        uploaded = st.file_uploader(
            "Choose a skin image…",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            key="gallery_uploader",
        )
        if uploaded is not None:
            pil_image = Image.open(uploaded).convert("RGB")

    if pil_image is None:
        st.info("Upload an image or capture one with your camera to get started.")
        return

    # ── Run classification ──
    with st.spinner("Classifying…"):
        pred_name, confidence, probs = classify(pil_image, model, class_names, device)
        display_name, is_abstained, margin = decide_display_prediction(
            pred_name,
            confidence,
            probs,
            confidence_threshold=confidence_threshold,
            margin_threshold=margin_threshold,
        )

    # ── Layout: image + results ──
    col_img, col_info = st.columns([1, 1])

    with col_img:
        st.image(pil_image, caption="Input Image", use_container_width=True)

        if show_gradcam:
            with st.spinner("Generating Grad-CAM…"):
                overlay = compute_gradcam(pil_image, model, class_names, device)
            st.image(overlay, caption="Grad-CAM Overlay", use_container_width=True)

    with col_info:
        st.subheader(f"Prediction: **{display_name}**")
        render_confidence_meter(confidence)
        st.caption(f"Top-1 confidence: {confidence:.1%}  |  Top-1 vs Top-2 margin: {margin:.1%}")
        st.markdown("---")

        if is_abstained:
            st.info(
                "The model is not confident enough to assign a disease label. "
                "This image may be normal skin or an out-of-scope case."
            )
            st.caption(
                f"Closest disease candidate (for reference): {pred_name} ({confidence:.1%})"
            )
        else:
            # ── Display AI-powered Gemini treatment suggestions ──
            display_gemini_treatment(
                disease_name=pred_name,
                confidence=confidence,
                disease_description=disease_info.get(pred_name, {}).get("description", "")
            )

    # ── Full-width predictions chart ──
    st.markdown("---")
    st.subheader("📊 Predictions Analysis")
    render_top_predictions(probs, class_names, k=min(7, len(class_names)))

if __name__ == "__main__":
    main()
