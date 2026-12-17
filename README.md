# Structural Crack Classification — Four Neural Network Models (DL)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Models](https://img.shields.io/badge/Models-FFNN%20%7C%20BiLSTM%20%7C%20CNN%20%7C%20ResNet18-24314D)](#models--hyperparameters)
[![Best Accuracy](https://img.shields.io/badge/Best%20Test%20Accuracy-95.34%25%20(ResNet18)-2EA44F)](#experimental-results)

A comprehensive **PyTorch Deep Learning** benchmark comparing four distinct neural network architectures — **FFNN (PCA + MLP)**, **Bidirectional LSTM (Row + Column Sequences)**, **Custom 4-Block CNN**, and **Pretrained ResNet18 (Two-Stage Fine-Tuning)** — for binary structural crack detection on **96,092 building surface images**.

---

## Overview

Automated visual inspection of concrete and building surfaces is critical for structural health monitoring. This project builds a strictly leak-free, reproducible PyTorch pipeline that evaluates four fundamentally different neural paradigms under the exact same stratified **70% / 15% / 15%** split:

1. **FFNN (Feed-Forward Neural Network):** 128×128 grayscale images projected via `IncrementalPCA` (64 components, 80.3% explained variance, fitted strictly on training images) into a 3-layer MLP.
2. **BiLSTM (Recurrent Neural Network):** 64×64 grayscale images processed simultaneously as row-wise and column-wise sequences via dual Bidirectional LSTMs.
3. **Custom CNN (From Scratch):** 4-block Convolutional Neural Network trained directly on 128×128 RGB images with BatchNorm, pooling, and dropout.
4. **ResNet18 (Transfer Learning):** ImageNet-pretrained ResNet18 on 224×224 RGB images trained in two stages (10 epochs frozen head + 5 epochs full fine-tuning).

**Classification Target (Binary):**
- `0` — **Cracked**
- `1` — **Non Cracked**

---

## Dataset

Built on the **Bangunan Retak** structural crack image dataset containing **96,092 valid RGB images**, partitioned using a verified, overlap-free stratified split (`seed = 42`):

| Split | Ratio | Total Images |
| :--- | :---: | :---: |
| **Training** | 70% | 67,264 |
| **Validation** | 15% | 14,414 |
| **Testing** | 15% | 14,414 |
| **Total** | **100%** | **96,092** (`28,484` Cracked / `67,608` Non Cracked) |

> **Dataset Source:** [Cracked / Non-Cracked Surface Datasets on Kaggle](https://www.kaggle.com/datasets/geadalfa/cracked-non-cracked-surface-datasets/data)  
> **Note:** The raw image folder (`Bangunan Retak/`, 96,092 files) is excluded from this repository via `.gitignore` due to size constraints. Download the dataset from Kaggle and place the `Bangunan Retak` folder in the project root before re-running training.

### Class Distribution & Split Breakdown
![Dataset Distribution](figures/01_dataset_distribution.png)

### Sample Building Surface Images
![Sample Images](figures/02_sample_images.png)

---

## Models & Hyperparameters

All models were trained on CUDA GPU with checkpoint selection strictly based on **validation accuracy**, and evaluated once on the held-out **14,414-image test set**.

| Model | Input Representation | Parameters | Architecture | Batch | Epochs | Optimizer | LR & Schedule |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **FFNN** | 128×128 Gray + 64-D PCA | 197,762 | MLP `(512, 256, 128)`, Dropout `0.3` | 64 | 15 | Adam | `1e-3`, CosineAnnealingLR |
| **BiLSTM** | 64×64 Gray (Row + Col Seq) | 1,452,802 | 2× BiLSTM (`128` hidden), Dropout `0.3` | 128 | 25 | AdamW (`wd=1e-4`) | `2e-3`, CosineAnnealingLR |
| **CNN** | 128×128 RGB | 422,530 | 4 Conv Blocks, Dropout `0.3` | 32 | 10 | Adam (`wd=1e-4`) | `1e-3`, ReduceLROnPlateau |
| **ResNet18** | 224×224 RGB (ImageNet) | ~11.18M | Pretrained ResNet18 + Custom Head | 32 | 10 + 5 | AdamW (`wd=1e-4`) | `1e-3` (head) → `1e-4` (fine-tune) |

---

## Experimental Results

### Test Split Benchmark (`n = 14,414` Unseen Images)

| Model | Test Accuracy | Balanced Accuracy | Macro F1 | Cracked Precision | Cracked Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ResNet18 (Pretrained)** | **95.34%** | **93.00%** | **94.24%** | **96.71%** | **87.25%** |
| **Custom CNN** | 93.60% | 91.12% | 92.14% | 92.80% | 85.02% |
| **BiLSTM (Row + Col)** | 91.75% | 87.35% | 89.49% | 94.62% | 76.53% |
| **FFNN (PCA-64)** | 88.10% | 83.20% | 84.92% | 86.29% | 71.17% |

> Full Train / Validation / Test metrics are recorded in [`crack_model_outputs/fresh_metrics.csv`](crack_model_outputs/fresh_metrics.csv).

### Test Accuracy Comparison
![Test Accuracy Comparison](figures/08_test_accuracy_comparison.png)

### Test Confusion Matrices (All Four Models)
![Confusion Matrices](figures/07_confusion_matrices_test.png)

---

## Training Curves

<details>
<summary><strong>Click to view Training & Validation Curves for each model</strong></summary>

### 1. FFNN (PCA-64)
![FFNN Training History](figures/03_ffnn_training_history.png)

### 2. Bidirectional LSTM (Row + Col)
![LSTM Training History](figures/04_lstm_training_history.png)

### 3. Custom CNN (4 Conv Blocks)
![CNN Training History](figures/05_cnn_training_history.png)

### 4. Pretrained ResNet18 (Head + Fine-Tuning)
![ResNet18 Training History](figures/06_resnet18_training_history.png)

</details>

---

## Project Structure

```
Crack-Classification-Four-Models-DL/
├── Crack_Classification_Four_Models_Final .ipynb  # Full PyTorch training, evaluation & visualization notebook
├── Crack_Classification_Documentation.pdf         # Comprehensive project report & documentation
├── NN project.pdf                                 # Project requirements, deliverables & dataset specification
├── crack_model_outputs/
│   ├── resnet18_best.pt                           # Fine-tuned ResNet18 checkpoint (95.34% test acc)
│   ├── resnet18_head_best.pt                      # Stage-1 frozen-backbone ResNet18 checkpoint
│   ├── cnn_best.pt                                # Custom 4-block CNN checkpoint (93.60% test acc)
│   ├── lstm_best.pt                               # Dual BiLSTM checkpoint (91.75% test acc)
│   ├── ffnn_best.pt                               # PCA + FFNN checkpoint (88.10% test acc)
│   ├── ffnn_preprocessing.pt                      # Fitted IncrementalPCA + scaler artifacts
│   └── fresh_metrics.csv                          # Train/Val/Test evaluation metrics for all 4 models
└── figures/
    ├── 01_dataset_distribution.png
    ├── 02_sample_images.png
    ├── 03_ffnn_training_history.png
    ├── 04_lstm_training_history.png
    ├── 05_cnn_training_history.png
    ├── 06_resnet18_training_history.png
    ├── 07_confusion_matrices_test.png
    └── 08_test_accuracy_comparison.png
```

---

## Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/mahmoud738738/Crack-Classification-Four-Models-DL.git
cd Crack-Classification-Four-Models-DL
```

### 2. Install Dependencies
```bash
pip install torch torchvision scikit-learn pandas numpy matplotlib pillow jupyter
```

### 3. Explore Notebook & Saved Checkpoints
Open [`Crack_Classification_Four_Models_Final .ipynb`](Crack_Classification_Four_Models_Final%20.ipynb) in Jupyter Notebook / JupyterLab.
- All trained PyTorch checkpoints (`.pt`) and evaluation metrics (`fresh_metrics.csv`) are pre-saved in `crack_model_outputs/`.
- To re-train from scratch, place the `Bangunan Retak` dataset folder in the project root and set `RUN_TRAINING = True` in Section 1.

---

## Documentation

- **Project Requirements & Specification:** [`NN project.pdf`](NN%20project.pdf)
- **Full Project Report:** [`Crack_Classification_Documentation.pdf`](Crack_Classification_Documentation.pdf)
- **Complete Experiment Notebook:** [`Crack_Classification_Four_Models_Final .ipynb`](Crack_Classification_Four_Models_Final%20.ipynb)
- **Kaggle Dataset:** [Cracked / Non-Cracked Surface Datasets](https://www.kaggle.com/datasets/geadalfa/cracked-non-cracked-surface-datasets/data)

---

## Team & Academic Context

**Institution:** Faculty of Engineering, New Ismailia National University (NINU), Egypt  
**Course:** Neural Networks Course Project  
**Instructor:** Dr. Doaa Gamal  

**Project Team:**
1. **Mahmoud Khaled Elsayed Nabawy (Team Leader)**
2. **Hossam Amr Mahmoud Hassanin**
3. **Ibrahim Sherif Ibrahim Hassan**
4. **Abdelrhman Ehab Soliman Attia**
5. **Youssef Mohamed Sayed Mahmoud**
6. **Ibrahim Husain Ibrahim Abdelfattah**
