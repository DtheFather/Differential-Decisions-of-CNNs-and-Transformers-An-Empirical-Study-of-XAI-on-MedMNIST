# Differential Decisions of CNNs and Transformers: An Empirical Study of XAI on MedMNIST

[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MedMNIST+](https://img.shields.io/badge/Dataset-MedMNIST%2B%20(224x224)-blue)](https://medmnist.com/)
[![Checkpoints](https://img.shields.io/badge/Checkpoints-30%20.pth%20Models-green)](#repository-structure)
[![Reproducible](https://img.shields.io/badge/Seed-42-lightgrey)](#reproducibility--quickstart)

Official repository containing the **30 trained model checkpoints**, **unified cross-architectural XAI benchmarking notebooks**, and **final empirical results** accompanying the paper:

> **Differential Decisions of CNNs and Transformers: An Empirical Study of XAI on MedMNIST**  
> Atharva Yeola, Paras Upadhyay, Laxmi Daddagol, Chetan Rana, and Rahul Saha  
> School of Computer Science and Engineering (SCSE), Lovely Professional University (LPU), India

---

## Overview

Post-hoc Explainable AI (XAI) methods behave very differently across Convolutional Neural Networks (CNNs) and Vision Transformers (ViTs), yet most medical imaging benchmarks evaluate explainers via visual inspection alone or ignore GPU execution costs.

This repository provides a controlled, unified benchmark across **6 architectures × 5 MedMNIST+ ($224 \times 224$) modalities (30 saved checkpoints; 10,500 paired explanation & telemetry records)** that simultaneously measures:
- **Objective Explanation Faithfulness:** 20-step 2D Insertion AUC ($\uparrow$), Deletion AUC ($\downarrow$), and Net Faithfulness ($\text{Ins} - \text{Del}$, $\uparrow$).
- **Synchronized GPU Telemetry:** CUDA-synchronized inference latency (ms) and incremental peak GPU $\Delta\text{VRAM}$ (MB) on an NVIDIA Tesla T4 (16 GB).
- **Non-Parametric Statistical Rigor:** Friedman omnibus tests, pairwise Wilcoxon signed-rank tests with Holm–Bonferroni correction ($\alpha = 0.01$), and two-sided Mann–Whitney $U$ tests.

---

## Key Findings

1. **Edge Explainability Deficit & Accuracy Decoupling:** Lightweight edge backbones match or surpass heavier models in classification—MobileViT-v2 averages **91.8% Top-1 Accuracy** and MobileNetV3-Small reaches **0.945 Mean AUROC**—yet suffer the lowest peak Net Faithfulness in their respective paradigms (**0.165** and **0.201**).
2. **Parameter-vs.-VRAM Paradox:** Low parameter counts do not guarantee low XAI memory footprints. Under 50-step Integrated Gradients, compact **MobileViT-v2 (4.39M params)** triggers the largest VRAM spike of all six models (**3,140.6 MB**), exceeding **ViT-Small (21.67M params, 1,709.6 MB)** and **ResNet-18 (11.18M params, 596.6 MB)**.
3. **Grad-CAM Is Optimal for CNNs:** Across all three CNNs, Grad-CAM statistically outperforms both IG and LIME ($p \le 9.7 \times 10^{-8}$) with real-time latency (**12.2–37.2 ms**) and minimal VRAM overhead (**18.7–89.6 MB**).
4. **ViTs Require Topology-Matched XAI:**
    - **Global `[CLS]` ViT (ViT-Small):** Gradient-weighted Chefer-Adapted attribution significantly outperforms Attention Rollout (**0.295 vs. 0.187**, $p = 2.4 \times 10^{-38}$).
    - **Shifted-Window (Swin-Tiny) & Linear Hybrid (MobileViT-v2):** Without a `[CLS]` token, lightweight forward-only Attention Rollout (**16.8–17.2 MB**) avoids an $8\times\text{--}10.6\times$ VRAM jump that offers no faithfulness gain ($p = 0.479$ on MobileViT-v2) or actively degrades faithfulness ($p = 6.3 \times 10^{-6}$ on Swin-Tiny).
5. **Model-Agnostic Bridge Methods Fail Real-Time Deployment:** Integrated Gradients combines heavy VRAM spikes (up to **3,140.6 MB**) with low Net Faithfulness, while LIME (250 samples) requires **1.59–2.68 s/image** despite achieving peak faithfulness on Swin-Tiny (**0.350**).

---

## Repository Structure

```text
Differential-Decisions-of-CNNs-and-Transformers-An-Empirical-Study-of-XAI-on-MedMNIST/
├── Final Results/              # Benchmark CSVs, statistical test outputs, and paper figures
├── Models/
│   ├── MobileNetV3-Small/      # 5 trained .pth checkpoints (1 per MedMNIST+ dataset)
│   ├── EfficientNet-B0/        # 5 trained .pth checkpoints
│   ├── ResNet-18/              # 5 trained .pth checkpoints
│   ├── MobileViT-v2/           # 5 trained .pth checkpoints
│   ├── Swin-Tiny/              # 5 trained .pth checkpoints
│   └── ViT-Small/              # 5 trained .pth checkpoints
├── NoteBooks/                  # Training and unified XAI evaluation Colab notebooks
└── README.md
```

---

## Evaluated Datasets (MedMNIST+ $224 \times 224$)

| Dataset | Modality | Task (Activation) | Classes | Test Images |
| :--- | :--- | :--- | :---: | :---: |
| **PneumoniaMNIST** | Chest X-Ray | Binary (Softmax) | 2 | 624 |
| **DermaMNIST** | Skin Lesions | Multi-Class (Softmax) | 7 | 2,005 |
| **BloodMNIST** | Blood Cells | Multi-Class (Softmax) | 8 | 3,421 |
| **ChestMNIST** | Chest X-Ray | Multi-Label (Sigmoid) | 14 | 22,433 |
| **PathMNIST** | Tissue Histology | Multi-Class (Softmax) | 9 | 7,180 |

All images are converted to 3-channel RGB, scaled to $[0, 1]$, and normalized with ImageNet statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).

---

## Benchmark Summary (Pooled Across All 5 Datasets, $N = 500$ / Pair)

| Model | Paradigm & Tier | Params | GFLOPs | Acc<sup>4</sup> (%) / AUC<sup>5</sup> | Best XAI (Net-F) | Latency (ms) | Peak $\Delta$VRAM (MB) |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: |
| **MobileNetV3-S** | CNN (Edge) | 1.53M | 0.123 | 88.6 / 0.945 | Grad-CAM<sup>*</sup> (0.201) | 23.0 | 18.7 |
| **EfficientNet-B0** | CNN (Scaled) | 4.02M | 0.828 | 91.5 / 0.948 | Grad-CAM<sup>*</sup> (0.242) | 37.2 | 89.6 |
| **ResNet-18** | CNN (Legacy) | 11.18M | 3.647 | 89.5 / 0.933 | Grad-CAM<sup>*</sup> (0.228) | 12.2 | 64.1 |
| **MobileViT-v2** | ViT (Hybrid) | 4.39M | 2.823 | 91.8 / 0.939 | Chefer / Rollout (0.165 / 0.161) | 38.6 [15.9] | 133.4 [16.8] |
| **Swin-Tiny** | ViT (Windowed) | 27.53M | 5.955 | 93.6 / 0.952 | LIME<sup>*</sup> [Rollout] (0.350 [0.266]) | 2685 [24.4] | 720.7 [17.2] |
| **ViT-Small** | ViT (Global) | 21.67M | 8.482 | 90.8 / 0.937 | Chefer-Adapted<sup>*</sup> (0.295) | 38.0 | 126.7 |

<sub><sup>4</sup>Mean Top-1 Accuracy across the 4 single-label datasets (excludes multi-label ChestMNIST). <sup>5</sup>Mean Macro-AUROC across all 5 datasets. <sup>*</sup>Statistically beats all other XAI methods on that architecture (Holm–Bonferroni Wilcoxon $p < 0.01$). Bracketed values denote fast native Attention Rollout.</sub>

---

## Reproducibility & Quickstart

### 1. Clone the Repository

```bash
git clone [https://github.com/DtheFather/Differential-Decisions-of-CNNs-and-Transformers-An-Empirical-Study-of-XAI-on-MedMNIST.git](https://github.com/DtheFather/Differential-Decisions-of-CNNs-and-Transformers-An-Empirical-Study-of-XAI-on-MedMNIST.git)
cd Differential-Decisions-of-CNNs-and-Transformers-An-Empirical-Study-of-XAI-on-MedMNIST
```

### 2. Install Dependencies

```bash
pip install torch torchvision timm captum lime thop scipy scikit-learn pandas numpy matplotlib pillow
```

### 3. Prepare MedMNIST+ ($224 \times 224$) Data

Download the five $224 \times 224$ `.npz` archives (`pneumoniamnist_224.npz`, `dermamnist_224.npz`, `bloodmnist_224.npz`, `chestmnist_224.npz`, `pathmnist_224.npz`) from [MedMNIST](https://medmnist.com/) into your data directory and update `DATA_DIR` and `MODELS_ROOT` in the evaluation notebook inside `NoteBooks/`.

### 4. Run the Unified Evaluation Pipeline

Open the unified evaluation notebook inside `NoteBooks/` (tested on Google Colab with an NVIDIA Tesla T4 16 GB GPU) and execute Cells 1–5 in order:
1. **Cell 1–2:** Profiles model parameters/GFLOPs and verifies baseline test-set Accuracy & Macro-AUROC across all 30 checkpoints ($\text{Macro-AUROC} > 0.55$).
2. **Cell 3–4:** Runs the deterministic XAI telemetry engine (`seed = 42`) across all 5 XAI techniques (Grad-CAM, Attention Rollout, Chefer-Adapted Attribution, 50-step Integrated Gradients, and continuous-weight 250-sample LIME) on 100 test images per checkpoint.
3. **Cell 5:** Runs Friedman, Holm–Bonferroni Wilcoxon, and Mann–Whitney $U$ tests and exports summary tables and 300-DPI paper figures.

---

## Citation

If you use these checkpoints or the unified evaluation framework in your research, please cite our paper:

```bibtex
@inproceedings{yeola2026differential,
  author    = {Yeola, Atharva and Upadhyay, Paras and Daddagol, Laxmi and Rana, Chetan and Saha, Rahul},
  title     = {Differential Decisions of CNNs and Transformers: An Empirical Study of XAI on MedMNIST},
  year      = {2026}
}
```
