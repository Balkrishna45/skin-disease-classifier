<<<<<<< HEAD
# skin-disease-classifier
=======
# 🩺 Skin Disease Classifier

A production-ready, real-time skin disease classification system built with **ConvNeXt-Tiny** (ImageNet-pretrained) in PyTorch.

---

## Features

| Feature | Details |
|---|---|
| **Model** | ConvNeXt-Tiny, full fine-tuning, AdamW + Cosine LR + Early Stopping |
| **Metrics** | Accuracy, Precision, Recall, F1, Confusion Matrix, Training Curves |
| **Grad-CAM** | Heatmap overlays showing which regions drive the prediction |
| **Live Camera** | Real-time OpenCV webcam inference with prediction smoothing |
| **Confidence Meter** | Colour-coded (green / yellow / red) animated bar |
| **Disease Info Panel** | Description, symptoms, causes, treatment from JSON |
| **Streamlit App** | Upload / camera input, Grad-CAM, disease info, top-k chart |
| **Offline Mode** | No internet required — all models and data stored locally |
| **Export** | TorchScript and ONNX export for optimised inference |
| **Docker** | Production-ready container exposing the Streamlit app |

---

## Project Structure

```
project/
├── train.py               # Training script
├── evaluate.py            # Evaluation & metrics
├── inference.py           # Single-image inference (CLI)
├── gradcam.py             # Grad-CAM visualisation
├── realtime_camera.py     # Live webcam classification
├── app.py                 # Streamlit web application
├── utils.py               # Shared utilities
├── disease_info.json      # Disease information database
├── requirements.txt       # Python dependencies
├── Dockerfile             # Production container
├── README.md              # This file
├── data/
│   ├── train/             # Training images (ImageFolder format)
│   └── val/               # Validation images (ImageFolder format)
├── models/                # Saved checkpoints
└── outputs/               # Curves, confusion matrix, Grad-CAM
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Dataset

Organise your images in **ImageFolder** format:

```
data/
├── train/
│   ├── Acne/
│   ├── Eczema/
│   ├── Melanoma/
│   └── ...
└── val/
    ├── Acne/
    ├── Eczema/
    ├── Melanoma/
    └── ...
```

Each subfolder name becomes a class label.

### 3. Train

```bash
python train.py --data_dir data --epochs 30 --batch_size 32 --lr 1e-4
```

Optional exports:

```bash
python train.py --data_dir data --epochs 30 --export_torchscript --export_onnx
```

### 4. Evaluate

```bash
python evaluate.py --data_dir data --model_path models/best_model.pth
```

Generates a classification report and confusion matrix in `outputs/`.

### 5. Single-Image Inference

```bash
python inference.py --image path/to/image.jpg
python inference.py --image path/to/image.jpg --gradcam
```

### 6. Live Camera

```bash
python realtime_camera.py
python realtime_camera.py --camera 0 --smooth_window 7
```

Press **q** to quit.

### 7. Streamlit App

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Docker

```bash
# Build
docker build -t skin-classifier .

# Run
docker run -p 8501:8501 skin-classifier
```

Access at [http://localhost:8501](http://localhost:8501).

---

## Training Details

| Component | Value |
|---|---|
| Backbone | ConvNeXt-Tiny (ImageNet-1K V1) |
| Input Size | 224 × 224 |
| Optimiser | AdamW (lr=1e-4, weight_decay=1e-2) |
| Scheduler | CosineAnnealingLR (eta_min=1e-6) |
| Loss | CrossEntropyLoss (label_smoothing=0.1) |
| Early Stopping | Patience = 7 |
| Augmentation | RandomHorizontalFlip, RandomRotation(15°), ColorJitter |

---

## Offline Mode

The system is fully self-contained:

- **No API calls** — everything runs locally.
- **Automatic device detection** — uses CUDA if available, otherwise CPU.
- **Disease info** — loaded from `disease_info.json`.
- **Model weights** — stored in `models/`.

---

## ⚕️ Disclaimer

This tool is for **educational and research purposes only**. It is **not** a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified dermatologist for any skin concerns.
>>>>>>> a805989 (Initial commit)
