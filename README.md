# Pneumonia Detection from Chest X-rays: CBAM and Multi-Scale Feature Fusion

**Course project:** Mathematics Behind AI  
**Dataset:** Kermany et al. Chest X-ray dataset ([Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia))

## 1. Project Overview

This project investigates pneumonia classification from chest X-ray images using **EfficientNet-B0**, with optional Convolutional Block Attention Module (CBAM) and multi-scale feature fusion.

The implementation is inspired by the paper *Efficient and Accurate Pneumonia Detection Using a Novel Multi-Scale Transformer Approach* (Sensors, 2025, 25, 7233). It is a paper-inspired adaptation, not an exact reproduction of the published method.

The project includes:
- Five model variants and an ablation study.
- Five random seeds per variant (25 training runs).
- Statistical analysis of model performance.
- External evaluation on the Cohen chest X-ray dataset.
- Grad-CAM visualizations.

## 2. Repository Structure

```text
pneumonia-xray-project/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── Colab_Training.ipynb
├── scripts/
│   ├── prepare_data.py
│   ├── prepare_external.py
│   └── run_ablation.py
├── src/
│   ├── config.py
│   ├── dataset.py
│   ├── model.py
│   ├── losses.py
│   ├── train.py
│   ├── evaluate.py
│   ├── stats.py
│   ├── cross_dataset.py
│   ├── gradcam.py
│   └── utils.py
├── tests/
│   ├── make_fake_kaggle.py
│   └── make_fake_results.py
├── paper/
│   └── main.tex
├── data/
│   └── (datasets and processed images; not included)
└── results/
    └── (experiment outputs; large files excluded by .gitignore)
```

## 3. Experimental Setup

- **Backbone:** EfficientNet-B0
- **Input size:** 224 × 224
- **Batch size:** 32
- **Maximum epochs:** 30
- **Early stopping:** Validation AUC, with validation log-loss as a tie-breaker
- **Optimizer:** AdamW
- **Learning-rate scheduler:** Cosine annealing
- **Hardware used for experiments:** Google Colab NVIDIA T4 GPU
- **Random seeds:** 0, 1, 2, 3, 4

### Ablation variants

| Variant | CBAM | Multi-scale fusion | Loss | Augmentation |
|---|---|---|---|---|
| A_baseline | No | No | Weighted CE | Basic |
| B_cbam | Yes | No | Weighted CE | Basic |
| C_cbam_fusion | Yes | Yes | Weighted CE | Basic |
| D_plus_focal | Yes | Yes | Focal | Basic |
| E_full | Yes | Yes | Focal | Strong |

Each variant was trained using five seeds, giving **25 runs in total**.

## 4. Dataset and Splitting

The processed in-domain dataset contains **5,856 images**:

| Split | NORMAL | PNEUMONIA | Total |
|---|---:|---:|---:|
| Training | 1,084 | 3,098 | 4,182 |
| Validation | 265 | 785 | 1,050 |
| Test | 234 | 390 | 624 |
| **Total** | **1,583** | **4,273** | **5,856** |

The official test set was retained. Training and validation data were prepared using stratified group-based splitting. Patient grouping is approximate because patient identifiers are not consistently available in the filenames.

**Important evaluation limitation:** Test results were inspected during project development. Therefore, the test set should not be described as an untouched holdout set or as having been evaluated only once.

## 5. Running the Project

### A. Google Colab — Recommended

The full experiments were conducted using Google Colab with an NVIDIA T4 GPU.

1. Open `notebooks/Colab_Training.ipynb` in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU**, if available.
3. Mount Google Drive and set the project directory in the notebook.
4. Follow the notebook cells in order.

The notebook covers the smoke test, all 25 training runs, statistical analysis, Cohen external dataset preparation and evaluation, and Grad-CAM visualization.

Install the dependencies listed in `requirements.txt` if they are not already available in the Colab environment. PyTorch and torchvision are installed separately to match the available CUDA environment.

### B. Local Setup — Windows / VS Code

A local NVIDIA MX450 with 2 GB VRAM was used for development. It is not recommended for reproducing all 25 full training runs.

Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

Install a compatible PyTorch and torchvision build for your system using the official [PyTorch installation selector](https://pytorch.org/get-started/locally/).

Then install the remaining dependencies:

```powershell
pip install -r requirements.txt
```

Check whether CUDA is available:

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

Prepare the in-domain dataset after placing the downloaded Kaggle dataset under `data/raw/`:

```powershell
python scripts/prepare_data.py --raw data/raw --out data/processed
```

Run a small smoke test:

```powershell
python scripts/run_ablation.py --smoke --variants E_full --seeds 0 --out results/smoke
```

The smoke test is intended to check the pipeline, not to reproduce the reported experimental results.

## 6. Analysis and External Evaluation

Use the Colab notebook for the complete analysis workflow.

The project includes:

- **Statistical analysis:** Mean and standard deviation across seeds, bootstrap 95% confidence intervals, exact McNemar tests with Holm correction, and paired statistical comparisons.
- **External evaluation:** Evaluation of `A_baseline` and `E_full` on the Cohen chest X-ray dataset without fine-tuning.
- **Grad-CAM:** Qualitative heatmaps for selected correct and incorrect test predictions.

The external Cohen dataset contains **524 images**, including 509 PNEUMONIA and 15 NORMAL images. Its class imbalance means that specificity estimates are particularly sensitive to individual normal-image predictions.

The external evaluation examines performance under dataset shift. It does not establish clinical generalization.

## 7. Main Findings

Across the five seeds, the `E_full` variant achieved the strongest in-domain average performance.

| Variant | Accuracy (%) | F1-score (%) | AUC (%) |
|---|---:|---:|---:|
| A_baseline | 89.55 ± 3.57 | 92.28 ± 2.42 | 96.91 ± 1.08 |
| B_cbam | 91.25 ± 0.82 | 93.41 ± 0.59 | 97.53 ± 0.32 |
| C_cbam_fusion | 89.23 ± 2.80 | 92.05 ± 1.87 | 97.37 ± 0.64 |
| D_plus_focal | 89.97 ± 2.76 | 92.53 ± 1.86 | 97.13 ± 0.92 |
| E_full | **93.59 ± 0.79** | **95.05 ± 0.56** | **98.53 ± 0.27** |

Although `E_full` performed best on the in-domain test set, it did not outperform the baseline on every metric in the external Cohen evaluation. This highlights the impact of dataset shift and the importance of external evaluation.

## 8. Tests

The `tests/` folder contains scripts that generate synthetic data:

- `make_fake_kaggle.py` creates a small fake Kaggle-style folder structure to test data preparation.
- `make_fake_results.py` creates synthetic predictions and metrics files to test statistical analysis.

These files generate artificial data and are not used to calculate the reported experimental results.

## 9. Limitations

- This is a paper-inspired implementation, not an exact reproduction of the published architecture.
- Patient grouping is approximate due to limitations in the available filenames.
- Test-set results were inspected during development.
- The external Cohen dataset is highly imbalanced.
- Results may vary with hardware, software versions and non-deterministic GPU operations.
- Grad-CAM visualizations are qualitative and do not establish clinical reasoning.

**This project is an educational research implementation, not a clinically validated diagnostic system.**