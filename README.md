# Melanoma Detection with Attention-Guided MobileNetV3

Master's Thesis: **"Lightweight and Interpretable: An Attention-Guided Deep Learning Framework for Melanoma Detection"**

**Guided by: Dr. Mahesh T, Head of Department CSE**

## 🎯 Key Results

| Model | Parameters | CPU (ms) | GPU (ms) | Accuracy |
|-------|------------|----------|----------|----------|
| **MobileNetV3 + CBAM** (Ours) | **1.15M** | **8.65** | 4.96 | **82.24%** |
| ViT-B/16 (Benchmark) | 85.80M | 113.72 | 4.39 | - |

> **Efficiency:** Our model is **74.6x smaller** and **13.2x faster on CPU** than ViT, making it ideal for real-time deployment on edge devices and clinical workstations.

---

## 🏗️ Project Structure

```
Final-year-research/
├── data/ham10000/                 # Dataset (HAM10000)
│   ├── HAM10000_metadata.csv
│   ├── HAM10000_images_part_1/
│   └── HAM10000_images_part_2/
├── src/                           # Source code
│   ├── model.py                   # CBAM + AttentionMobileNet
│   ├── dataset.py                 # HAM10000 Dataset & DataLoaders
│   ├── utils.py                   # Grad-CAM & utilities
│   ├── loss.py                    # Focal Loss implementation
│   └── vit_model.py               # ViT benchmark model
├── models/                        # Saved checkpoints
│   ├── MobileNetV3_CBAM_FocalLoss_TTA_82pct.pth  # Best model ⭐
│   └── MobileNetV3_CBAM_CrossEntropy_70pct.pth
├── outputs/                       # Training outputs
│   ├── MobileNetV3_CBAM_FocalLoss_TTA_82pct.png  # Training curves
│   └── gradcam_*/                 # Grad-CAM visualizations
├── train.py                       # Basic training loop
├── train_advanced.py              # Focal Loss + TTA training ⭐
├── compare_models.py              # Model efficiency comparison
├── generate_gradcam.py            # Grad-CAM visualization script
├── main.py                        # Entry point
├── environment.yml                # Conda environment
└── README.md
```

---

## 🚀 Quick Start

### 1. Create Conda Environment

```bash
conda env create -f environment.yml
conda activate melanoma-detection-1
```

### 2. Prepare Data

Download HAM10000 from [Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) and extract to `./data/ham10000/`.

### 3. Train the Model

**Basic Training:**
```bash
python train.py
```

**Advanced Training (Focal Loss + TTA):** ⭐ Recommended
```bash
python train_advanced.py --epochs 50 --gamma 2.5 --lr 3e-4
```

### 4. Generate Grad-CAM Visualizations

```bash
python generate_gradcam.py --model models/MobileNetV3_CBAM_FocalLoss_TTA_82pct.pth --samples 10
```

### 5. Compare Model Efficiency

```bash
python compare_models.py
```

---

## 🧠 Model Architecture

**AttentionMobileNet** = MobileNetV3-Small + CBAM

```
Input (224×224×3)
    ↓
MobileNetV3-Small (backbone)
    ↓
CBAM (Channel + Spatial Attention)
    ↓
Global Average Pooling
    ↓
Classifier: FC(576→256) → FC(256→128) → FC(128→7)
    ↓
Output (7 classes)
```

### CBAM (Convolutional Block Attention Module)
- **Channel Attention**: "What" features to focus on
- **Spatial Attention**: "Where" in the image to focus

---

## 📈 Training Configurations

### Phase 1: Basic Training
| Parameter | Value |
|-----------|-------|
| Loss | CrossEntropyLoss |
| Optimizer | Adam |
| Learning Rate | 0.0001 |
| Accuracy | ~70% |

### Phase 2: Advanced Training ⭐
| Parameter | Value |
|-----------|-------|
| Loss | **Focal Loss (γ=2.0)** |
| Optimizer | AdamW |
| Learning Rate | 0.001 |
| TTA | ✅ Enabled |
| Accuracy | **82.24%** |

---

## 🔬 Key Techniques

### 1. Focal Loss
Addresses class imbalance by focusing on hard-to-classify samples:
```
FL(p) = -α × (1 - p)^γ × log(p)
```

### 2. Test-Time Augmentation (TTA)
Averages predictions from multiple views:
- Original image
- Horizontal flip
- Vertical flip

### 3. Weighted Random Sampler
Balances class representation during training.

---

## 📊 HAM10000 Classes

| ID | Code | Description | Count |
|----|------|-------------|-------|
| 0 | akiec | Actinic Keratoses | 327 |
| 1 | bcc | Basal Cell Carcinoma | 514 |
| 2 | bkl | Benign Keratosis | 1,099 |
| 3 | df | Dermatofibroma | 115 |
| 4 | **mel** | **Melanoma** | 1,113 |
| 5 | nv | Melanocytic Nevi | 6,705 |
| 6 | vasc | Vascular Lesions | 142 |

---

## 🔍 Explainability (Grad-CAM)

Generate visual explanations showing which regions influenced predictions:

```bash
python generate_gradcam.py --model models/MobileNetV3_CBAM_FocalLoss_TTA_82pct.pth
```

Output: `outputs/gradcam_<model_name>/`

---

## 📁 Scripts Overview

| Script | Description |
|--------|-------------|
| `train.py` | Basic training with CrossEntropyLoss |
| `train_advanced.py` | Focal Loss + TTA training |
| `compare_models.py` | MobileNet vs ViT efficiency comparison |
| `generate_gradcam.py` | Grad-CAM visualization for any model |
| `main.py` | Full pipeline entry point |

---

## 📚 References

- **CBAM**: Woo et al., "CBAM: Convolutional Block Attention Module", ECCV 2018
- **MobileNetV3**: Howard et al., "Searching for MobileNetV3", ICCV 2019
- **Focal Loss**: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017
- **Grad-CAM**: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks", ICCV 2017
- **ViT**: Dosovitskiy et al., "An Image is Worth 16x16 Words", ICLR 2021

---

## 📄 License

This project is for academic research purposes (Master's Thesis).
