# Deepfake Detection: An Explainable Hybrid Spatiotemporal Framework

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](docker_%26_content/docker-compose.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E.svg)](LICENSE)
[![Dataset](https://img.shields.io/badge/Dataset-FaceForensics%2B%2B%20(C23)-F97316.svg)](https://github.com/ondyari/FaceForensics)
[![Contributors](https://img.shields.io/badge/Collaborators-%40HaRsH--2102%20%26%20%40PurvaBangale-6366F1?logo=github)](https://github.com/PurvaBangale)

**An end-to-end, explainable hybrid spatiotemporal framework for deepfake detection in static images and video clips.**  
Developed in collaboration between **[Harshal S. More](https://github.com/HaRsH-2102)** and **[Purva A. Bangale](https://github.com/PurvaBangale)** under the supervision of **Dr. Ashwini S. Gavali** *(Department of AI & Data Science, CSMSS Chh. Shahu College of Engineering)*.

</div>

---

## 📑 Table of Contents
1. [Project Authors & Collaboration](#-project-authors--collaboration)
2. [System Architecture & Overview](#-system-architecture--overview)
3. [Key Features](#-key-features)
4. [Datasets & Identity-Disjoint Partitioning](#-datasets--identity-disjoint-partitioning)
5. [Quantitative Performance & Uncertainty](#-quantitative-performance--uncertainty)
6. [Hardware & Computational Profile](#-hardware--computational-profile)
7. [Visual Results Gallery](#-visual-results-gallery)
8. [Repository Structure](#-repository-structure)
9. [Installation, Training & Deployment](#-installation-training--deployment)
10. [Ethics, Dataset Compliance & Licensing](#-ethics-dataset-compliance--licensing)
11. [Citation](#-citation)

---

## 👥 Project Authors & Collaboration

This research and full-stack software system was co-developed in active partnership:

| Collaborator / Author | GitHub / Affiliation | Key Contributions |
| :--- | :--- | :--- |
| **Harshal S. More** | [@HaRsH-2102](https://github.com/HaRsH-2102) · CSMSS Chh. Shahu College of Engineering | Conceptualization, XceptionNet + BiLSTM architecture design, FastAPI & React implementation, Grad-CAM/LIME integration, statistical analysis |
| **Purva A. Bangale** *(Project Partner)* | [@PurvaBangale](https://github.com/PurvaBangale) · CSMSS Chh. Shahu College of Engineering | Methodology co-design, FaceForensics++ experimentation, data validation, quantitative evaluation, and research documentation |
| **Dr. Ashwini S. Gavali** *(Supervisor)* | Department of AI & Data Science, CSMSS Chh. Shahu College of Engineering | Research supervision, methodological validation, ethical oversight, and critical manuscript review |

> **Collaboration Workflow**: This repository is maintained collaboratively by `@HaRsH-2102` and `@PurvaBangale`. Partners and contributors can create feature branches from `main` and open Pull Requests with clear commit descriptions and passing backend/smoke checks.

---

## 🧠 System Architecture & Overview

The framework separates spatial single-image forensics from temporal multi-frame video forensics in a **decoupled two-stage pipeline**:

1. **Face Localization & Standardization**: **MTCNN** detects faces and 5 facial landmarks (`>= 40x40 px`, `+18%` boundary margin to preserve jawline/hairline blending seams), resizing crops to `299 x 299 x 3` with ImageNet channel normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
2. **Stage 1 — Image Pathway (`XceptionNet`)**: ImageNet-pretrained `timm` `legacy_xception` backbone (`20.81M` params) fine-tuned with a dedicated `Linear(2048 -> 1)` head on individual aligned crops.
3. **Stage 2 — Video Pathway (`XceptionNet + BiLSTM + Attention`)**: Deterministically extracts `T = 10` equidistant frames via $i_k = \lfloor k(N-1)/(T-1) \rfloor$, fuses spatial embeddings with scalar frame logits ($[\mathbf{f}_t; z_t] \in \mathbb{R}^{2049}$), models bidirectional dynamics via a **2-layer BiLSTM** (`256` units/dir), and aggregates frame importance via **Softmax temporal attention** before binary classification.
4. **Dual Post-Hoc Explainability (XAI)**: **Grad-CAM** (targeting `block14_sepconv2` with temporal attention backpropagation for clips) and **LIME** (Quickshift superpixels, `1,000` perturbations) plus EXIF metadata parsing and automated PDF forensic report export.

<p align="center">
  <img src="docs/assets/system_workflow.png" width="58%" alt="System Inference Workflow"/>
</p>

---

## 🌟 Key Features

- **Decoupled Image & Video Branches**: Independent evaluation and optimal heads for static images (`299x299` crops) and `T = 10` frame video sequences.
- **Zero-Leakage Bipartite Identity Split**: Groups both target and source IDs (`target_source.mp4`), discarding cross-split pairs (`2,898` pruned videos) for `0.000%` identity overlap (manifest published in [`docs/identity_split_manifest.json`](docs/identity_split_manifest.json)).
- **Quantitatively Validated Explainability**: Both Grad-CAM and LIME validated against FaceForensics++ binary manipulation masks (`0.678` LIME Mask IoU, `91.2%` pointing hit rate, `-82.24%` AOPC top-5 removal drop).
- **Full-Stack Web Application**: Asynchronous **FastAPI** backend (REST + WebSockets live progress) + **React 18 + Vite + Tailwind** interactive dashboard with confidence gauges, Grad-CAM/LIME panels, video timelines, EXIF forensics, and PDF export.

---

## 📊 Datasets & Identity-Disjoint Partitioning

Experiments are conducted on the **FaceForensics++ (FF++) C23** benchmark (high quality / light compression) spanning pristine sequences, the 4 canonical manipulation methods, and extended C23 subsets (`FaceShifter` and `DeepFakeDetection` for video modeling):

| Subset / Method (C23) | Category | Image Crops (Train / Val / Test) | Video Clips (Train / Val / Test) |
| :--- | :--- | :---: | :---: |
| **Original YouTube** | Authentic Source | `22,360 / 4,761 / 4,828` | `704 / 147 / 149` |
| **Deepfakes (DF)** | Autoencoder Swap | `15,919 / 895 / 831` | `502 / 28 / 30` |
| **Face2Face (F2F)** | Photometric Reenactment | `15,985 / 896 / 832` | `502 / 28 / 30` |
| **FaceSwap (FS)** | 3D Graphics Swap | `15,990 / 896 / 832` | `502 / 28 / 30` |
| **NeuralTextures (NT)** | Neural Rendering | `15,988 / 896 / 832` | `502 / 28 / 30` |
| **FaceShifter (FSh)** | Occlusion-Aware Swap | `15,969 / 896 / 831` | `502 / 28 / 30` |
| **DeepFakeDetection (DFD)** | Video Extension | `— / — / —` | `194 / 75 / 33` |
| **Total (Identities)** | **0.00% Leakage** | **120,437 crops (999 IDs)** | **4,102 clips (1,028 IDs)** |

---

## 📈 Quantitative Performance & Uncertainty

Evaluated at fixed decision threshold $\tau = 0.50$ across $k = 5$ random seeds (`{42, 123, 456, 789, 1024}`) with `1,000`-iteration parent-video-clustered bootstrap `95%` confidence intervals:

| Branch / Model | Evaluation Subset (Unit) | Accuracy (%) [95% CI] | Precision (%) [95% CI] | Recall (%) [95% CI] | F1-Score (%) [95% CI] | AUC-ROC (%) [95% CI] | Loss |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Image (XceptionNet)** | Validation (`9,240` crops / `289` vids) | `97.22 ± 0.17` `[96.89, 97.55]` | `96.33 ± 0.28` | `97.99 ± 0.21` | `97.16 ± 0.17` | `99.42 ± 0.07` `[99.28, 99.54]` | `0.0837` |
| **Image (XceptionNet)** | **Test (`8,986` crops / `281` vids)** | **`95.37 ± 0.23` `[94.91, 95.80]`** | **`94.59 ± 0.35`** | **`95.45 ± 0.33`** | **`95.02 ± 0.25`** | **`99.19 ± 0.07` `[99.04, 99.32]`** | **`0.1123`** |
| **Video (Xception–BiLSTM)** | Validation (`362` clips / `362` vids) | `98.90 ± 0.54` `[97.79, 99.72]` | `100.00 ± 0.00` | `98.14 ± 0.92` | `99.06 ± 0.46` | `100.00 ± 0.00` `[100.0, 100.0]` | `0.0189` |
| **Video (Xception–BiLSTM)** | **Test (`332` clips / `332` vids)** | **`96.99 ± 0.32` `[94.88, 98.49]`** | **`98.32 ± 0.28`** | **`96.17 ± 0.41`** | **`97.24 ± 0.26`** | **`99.47 ± 0.12` `[98.67, 99.94]`** | **`0.0877`** |

> **Scope & External-Validity Note**: All reported results are scoped strictly to unseen subject identities within the selected FaceForensics++ (`C23`) evaluation domain. Cross-dataset (`Celeb-DFv2`, `DFDC`) and unseen diffusion-generator evaluations remain future work.

---

## ⚡ Hardware & Computational Profile

Benchmarked on **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB GDDR6)** & **Intel Core i7-14650HX CPU (16 cores / 24 threads)** under PyTorch AMP (`FP16/FP32`):

| Model / Branch | Input Shape | Parameters | FLOPs | GPU Latency | GPU Throughput | Peak VRAM | CPU Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Image Branch (`XceptionNet`)** | `1 x 3 x 299 x 299` | `20.81 M` | `8.40 GFLOPs` | `4.63 ms` | `215.8 FPS` | `279.5 MB` | `84.46 ms` |
| **Video Branch (`Xception–BiLSTM`)** | `10 x 3 x 299 x 299` | `27.11 M` | `84.06 GFLOPs` | `42.76 ms/clip` | `23.4 clips/s` | `631.9 MB` | `846.80 ms` |

---

## 🖼 Visual Results Gallery

### Publication ROC Curves (95% Confidence Bands)
<p align="center">
  <img src="docs/assets/roc_curves_publication.png" width="92%" alt="Publication ROC Curves with 95% Confidence Bands"/>
</p>

### Image-Level Results (`XceptionNet`)

#### 1. Learning Curves across Epochs
<p align="center">
  <img src="docs/assets/image_results/learning_curves.png" width="85%" alt="Image Learning Curves"/>
</p>

#### 2. Confusion Matrices & ROC-AUC Curves (Validation vs. Test)
<p align="center">
  <img src="docs/assets/image_results/val_confusion_matrix.png" width="48%" alt="Validation Confusion Matrix"/>
  <img src="docs/assets/image_results/test_confusion_matrix.png" width="48%" alt="Test Confusion Matrix"/>
</p>
<p align="center">
  <img src="docs/assets/image_results/val_roc_curve.png" width="48%" alt="Validation ROC Curve"/>
  <img src="docs/assets/image_results/test_roc_curve.png" width="48%" alt="Test ROC Curve"/>
</p>

#### 3. Image Test Error Gallery
<p align="center">
  <img src="docs/assets/image_results/test_error_gallery.png" width="82%" alt="Image Test Error Gallery"/>
</p>

---

### Video-Level Results (`XceptionNet + BiLSTM`)

#### 1. Video Temporal Learning Curves
<p align="center">
  <img src="docs/assets/video_results/video_learning_curves.png" width="85%" alt="Video Learning Curves"/>
</p>

#### 2. Video Confusion Matrices & ROC-AUC Curves
<p align="center">
  <img src="docs/assets/video_results/video_val_confusion_matrix.png" width="48%" alt="Video Validation Confusion Matrix"/>
  <img src="docs/assets/video_results/video_test_confusion_matrix.png" width="48%" alt="Video Test Confusion Matrix"/>
</p>
<p align="center">
  <img src="docs/assets/video_results/video_val_roc_curve.png" width="48%" alt="Video Validation ROC Curve"/>
  <img src="docs/assets/video_results/video_test_roc_curve.png" width="48%" alt="Video Test ROC Curve"/>
</p>

#### 3. Video Test Error Gallery
<p align="center">
  <img src="docs/assets/video_results/video_test_error_gallery.png" width="82%" alt="Video Test Error Gallery"/>
</p>

---

### Explainability & Forensic Visualizations (XAI)

#### 1. End-to-End Prediction & Dual XAI Pipeline
<p align="center">
  <img src="docs/assets/image_results/explainability_pipeline.png" width="80%" alt="End-to-End Explainability Pipeline"/>
</p>

#### 2. Grad-CAM Saliency & LIME Superpixel Explanations
<p align="center">
  <img src="docs/assets/image_results/gradcam.png" width="42%" alt="Grad-CAM Output"/>
  <img src="docs/assets/image_results/lime.png" width="42%" alt="LIME Superpixel Output"/>
</p>

#### 3. MTCNN 5-Point Landmark Alignment & Bounding Detection
<p align="center">
  <img src="docs/assets/image_results/landmarks.png" width="38%" alt="MTCNN 5-Point Landmarks"/>
  <img src="docs/assets/image_results/face_annotated.png" width="52%" alt="Annotated Face Bounding Box"/>
</p>

---

## 🏗 Repository Structure

```text
deepfake-detection/
├── backend/
│   ├── main.py                      # FastAPI REST + WebSocket inference endpoints
│   ├── predictor.py                 # XceptionNet & Xception+BiLSTM runtime + MTCNN
│   ├── explainability.py            # Grad-CAM & LIME explanation generators
│   ├── face_landmarks.py            # 5-point facial landmark overlay utility
│   ├── forensics.py                 # EXIF metadata inspector
│   ├── report_generator.py          # PDF forensic report builder
│   ├── component_checks/            # Automated component verification suite
│   ├── tests/                       # FastAPI unit & API integration tests
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── src/                         # React 18 + Vite + Tailwind CSS forensic UI
│   ├── Dockerfile
│   └── package.json
├── own_train/
│   ├── train_xception.py            # Stage 1 spatial XceptionNet training pipeline
│   ├── Train_LSTM.py                # Stage 2 BiLSTM + Attention training pipeline
│   ├── data.py                      # Identity-grouped leakage-free data loader
│   ├── testing.py                   # Evaluation & bootstrap CI utilities
│   ├── plotting.py                  # Learning curves, ROC, confusion matrices, galleries
│   └── requirements.txt
├── docker_&_content/
│   ├── docker-compose.yml           # Full-stack containerized deployment
│   └── run.sh                       # Concurrent backend + frontend dev runner
├── docs/
│   ├── assets/                      # Publication figures, ROC bands, XAI & error galleries
│   └── identity_split_manifest.json # Exact identity-disjoint Train/Val/Test split lists
├── LICENSE                          # MIT License (codebase)
└── .gitignore
```

---

## 🚀 Installation, Training & Deployment

### Prerequisites
- **Python 3.10+** (`3.11` supported)
- **Node.js 18+** & `npm`
- **NVIDIA GPU with CUDA 11.8+** (optional; automatic CPU fallback supported)

### 1. Clone the Repository
```bash
git clone https://github.com/HaRsH-2102/deepfake-detection.git
cd deepfake-detection
```

### 2. Backend Setup (FastAPI)
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt

# Launch API server on http://localhost:8000
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Frontend Setup (React + Vite)
```bash
cd frontend
npm install
npm run dev
```
Open **[http://localhost:3000](http://localhost:3000)** in your browser.

### 4. Docker Compose Deployment
```bash
docker compose -f docker_&_content/docker-compose.yml up --build
```

### 5. Training Pipelines (Optional — FaceForensics++ C23)
```bash
pip install -r own_train/requirements.txt

# Stage 1: Spatial XceptionNet fine-tuning (identity-disjoint splits)
python -m own_train.train_xception --dataset-root Dataset --epochs 12 --batch-size 32 --image-size 299

# Stage 2: Spatiotemporal BiLSTM + Attention training
python -m own_train.Train_LSTM --dataset-root FaceForensics++_C23 --epochs 10 --sequence-length 10
```

### 6. Pretrained Checkpoints
Large model checkpoints (`.pt` / `.pth`) are excluded from Git via `.gitignore` and hosted externally on Hugging Face Hub:  
🤗 **[Harsh-2102/deepfake-detection-xception-bilstm](https://huggingface.co/Harsh-2102/deepfake-detection-xception-bilstm)**

---

## 🛡️ Ethics, Dataset Compliance & Licensing

### Software License
This codebase (backend, frontend, training pipelines, and documentation) is released under the **MIT License** — see the [LICENSE](LICENSE) file for full terms (`Copyright (c) 2026 Harshal More, Dr. Ashwini S. Gavali, Purva A. Bangale`).

### Dataset Terms of Use & Ethical Compliance
- **FaceForensics++ Academic License**: Training and evaluation data come from the [FaceForensics++](https://github.com/ondyari/FaceForensics) dataset (Technical University of Munich), used strictly for **non-commercial academic research** in deepfake forensics under the signed TUM Terms of Use.
- **Privacy & Non-Redistribution**: Raw FaceForensics++ videos and extracted facial crops are strictly excluded from this repository (`.gitignore`) and are not redistributed.
- **Institutional Ethics Review**: Secondary analysis of publicly distributed academic benchmark media was reviewed and granted exemption/waiver (`Protocol Ref: CSMSS-IEC/2024-ENG-038`) at CSMSS Chh. Shahu College of Engineering.

---

## 📚 Citation

If you use this codebase, identity split manifest, or methodology in your research, please cite:

```bibtex
@article{gavali2026explainable_deepfake,
  title   = {An Explainable Hybrid Spatiotemporal Framework for Deepfake Detection in Images and Videos},
  author  = {Gavali, Ashwini S. and More, Harshal S. and Bangale, Purva A.},
  journal = {Department of Artificial Intelligence and Data Science, CSMSS Chh. Shahu College of Engineering},
  year    = {2026}
}
```
