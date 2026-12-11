<p align="center">
  <img src="static/img/logo.png" alt="AURA-PNEUMO CAD Logo" width="128" />
</p>

# Automated Pneumonia Detection from Chest Radiographs Using Deep CNNs with Batch-Normalized Spatial Regularization

> **Medical & Research Disclaimer:** This software is a **research prototype and educational CAD workstation**, NOT an FDA/CE-cleared or independently validated clinical diagnostic device. Predictions, saliency heatmaps, and triage labels must never be used to guide patient diagnosis or treatment without review by a qualified radiologist or physician.

---

## 1. Overview

This repository provides a reproducible end-to-end research implementation and FastAPI workstation for **"Automated Pneumonia Detection from Chest Radiographs Using Deep Convolutional Neural Networks with Batch-Normalized Spatial Regularization"**.

Key implemented capabilities:
- **Exact 4-Tier Regularized CNN (`model_torch.py`, `model_keras.py`):** `150×150×1` ITU-R BT.601 grayscale input normalized to `[0, 1]`, four `Conv2D(32, 64, 128, 256, 3×3, padding=1) + BatchNorm + ReLU + MaxPool(2×2) + SpatialDropout(0.20, 0.20, 0.25, 0.30)` blocks, `Flatten(20,736)`, `Dense(128) + BatchNorm + ReLU + Dropout(0.40)`, and `Sigmoid` output (**`3,043,521` trainable parameters** + `1,216` BatchNorm running buffers).
- **Reproducible Patient-Grouped Training (`train.py`):** Exact SHA-256 deduplication of Kermany train (`5,216 -> 5,190` before grouping -> `4,325` train / `865` `StratifiedGroupKFold` val), inverse-frequency class-weighted `BCELoss`, `RMSprop(lr=1e-3, alpha=0.90, eps=1e-7)`, `ReduceLROnPlateau(factor=0.5, patience=2)`, composite training-only affine augmentation (`±20°` rotation, `0.8–1.2` zoom, `±10%` shift, `50%` horizontal flip), checkpoint resumption, and **zero test-set leakage**.
- **Genuine Multi-Dataset Acquisition & Manifests (`dataset_manager.py`, `download_kaggle_full.py`):** Automated acquisition and integrity auditing across 5 public CXR cohorts (Kermany Pediatric, NIH ChestX-ray14, IEEE8023 COVID-19, RSNA Stage 2 DICOMs, CheXpert Validation) plus acquisition documentation for credential-gated MIMIC-CXR v2.0.
- **Comprehensive Evaluation & Ablation Suite (`evaluate.py`, `optional_multidataset.py`):** Untouched Kermany test (`n=624`), four zero-retraining external evaluations, five full 12-epoch ablation configurations evaluated apples-to-apples on the untouched Kermany test set, plus a strictly separated multi-dataset training experiment.
- **Conv Block 4 & ResNet18 Stage 4 Grad-CAM & Light-Mode FastAPI Application (`explainability.py`, `app.py`, `report_generator.py`):** Clinical Light Mode workstation supporting **both** the `150×150` paper baseline (`proposed`), Cycle 1 ablations (`no_bn`, `no_dropout`, `low_dropout`, `res_224`), and the best-performing Cycle 2 model (`resnet18_domgen`, `224×224`, `layer4[-1]` Grad-CAM), with `/api/models` checkpoint verification (no silent model substitution), authentic gradient-based localization, side-by-side 3-panel PNG export, adjustable thresholds (`0.50` / `0.35` / continuous), real metric charts, prominent **Research Prototype Notice** banner, and printable HTML/PDF reports.
- **Research Publication Manuscript (`research_paper.md`, `research_paper.docx`, `research_paper.pdf`):** Complete 22-section manuscript (`27` PDF pages, `12` verified tables, `12` embedded figures), backed by `REFERENCES.md`, `FIGURE_INDEX.md`, automated audit (`audit_manuscript.py`: `293/293` verified checks), and curated submission folder `FINAL_DELIVERY/`.

---

## 2. Dataset Sources, Acquisition & Integrity Audit

Raw images are excluded from Git via `.gitignore`; run `python dataset_manager.py` to download public datasets and regenerate `results/manifests/`:

| Dataset | Source / Mirror | License | Role & Partitioning | Acquired Frontal Images |
| :--- | :--- | :--- | :--- | :---: |
| **Kermany Pediatric CXR** | `hf-vision/chest-xray-pneumonia` (Kermany et al., Cell 2018; Kaggle `paultimothymooney/chest-xray-pneumonia`) | CC-BY-4.0 | Primary Train (`5,216`), Official Val (`16`), Untouched Test (`624`) | **5,856** (`4,097` patient series) |
| **NIH ChestX-ray14 (Subset)** | `Sohaibsoussi/NIH-Chest-X-ray-dataset-small` (Wang et al., CVPR 2017) | CC0 / Public Domain | External Adult Evaluation (`39` Pneumonia, `1,536` No Finding, `1,434` Other Pathologies) | **3,009** (`2,260` patients) |
| **IEEE8023 COVID-19 CXR** | `github.com/ieee8023/covid-chestxray-dataset` (Cohen et al.) | Open per-record (CC-BY / MIT / Apache) | External Multi-Pathogen (`478` COVID-19, `190` Non-COVID Pneumonia, `18` No Finding, `11` TB; `253` lateral/CT/unknown excluded) | **697** (`423` patients) |
| **RSNA Stage 2 Sample** | `Baldezo313/rsna-pneumonia-dataset` (Kaggle `rsna-pneumonia-detection-challenge` mirror) | RSNA Research Terms | External Lung-Opacity Opacity/Normal Evaluation (`200` Lung Opacity, `200` Normal, `200` Not Normal) | **600** (`600` DICOM patients) |
| **CheXpert Official Val** | `danjacobellis/chexpert` (Stanford AIMI Val split) | Stanford Research Agreement | External Validation (`8` Pneumonia, `194` Absent incl. `26` No Finding; `32` lateral excluded) | **202** (`200` patients) |
| **MIMIC-CXR v2.0** | `physionet.org/content/mimic-cxr/2.0.0/` | PhysioNet Credentialed Health Data License 1.5.0 | **Blocked / Restricted** (requires CITI training, PhysioNet credentialing & signed DUA) | **0** (instructions documented) |

**Cross-Dataset & Split Leakage Audit (`results/manifests/dataset_summary.json`):**
- `kermany_cross_split_exact_image_leaks = 0`
- `cross_dataset_exact_overlaps = 0`
- `kermany_train_test_patient_id_overlap_count = 0`
- `kermany_train_val_patient_id_overlap_count = 0`
- `intra_dataset_exact_duplicates = 30` (within Kermany `train`; deduplicated in `train.py` before patient-grouped splitting)

Optional full Kaggle download (requires user's own `~/.kaggle/kaggle.json` API token):
```bash
python download_kaggle_full.py --show-restricted-guides
```

---

## 3. Experimental Results (Actual Measured Outcomes)

### Experiment A: Primary Kermany Proposed CNN (`seed=42`, `3,043,521` params)
- **Patient-Grouped Validation (`n=865`, Best Epoch 7/12):** `ValLoss = 0.1342`, `ValAcc = 95.03%`, `ValAUC = 0.9891`.
- **Untouched Official Kermany Test (`n=624`: `234` Normal, `390` Pneumonia):**
  - **`tau = 0.50`:** Accuracy **`83.97%`**, Precision `81.12%`, Sensitivity **`96.92%`**, Specificity **`62.39%`**, F1 **`88.32%`**, `ROC-AUC = 0.9332`, `PR-AUC = 0.9526` (`TP=378, FP=88, TN=146, FN=12`).
  - **`tau = 0.35` (Paper Triage):** Accuracy **`81.57%`**, Sensitivity **`97.69%`**, Specificity **`54.70%`**, F1 **`86.89%`** (`TP=381, FP=106, TN=128, FN=9`).
  - **Test Subtypes (`@0.50`):** Bacterial `98.35%` (`n=242`), Viral `94.59%` (`n=148`), Normal `62.39%` (`n=234`).
  - **CPU Inference Latency:** `32.747 ms/image` (`latency_benchmark.json`, `n=100` runs).

### Ablation Comparison on Identical Untouched Kermany Test Set (`n=624`)
Full table in `results/ablation_comparison_table.csv` and `results/ablation_comparison_table.md`:

| Experiment | Params | Train (s) | Val Loss | Val AUC | Test Acc @0.50 | Sens @0.50 | Spec @0.50 | F1 @0.50 | Test AUC | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `proposed` | 3,043,521 | 32,520.5* | 0.1342 | 0.9891 | 83.97% | 96.92% | 62.39% | 88.32% | 0.9332 | 31.094 |
| `no_bn` | 3,042,305 | 2,689.5 | 0.2093 | 0.9787 | 87.82% | 90.51% | 83.33% | 90.28% | 0.9306 | 28.998 |
| `no_dropout` | 3,043,521 | 1,543.6 | 0.1263 | 0.9917 | 76.76% | 99.49% | 38.89% | 84.26% | 0.9458 | 30.666 |
| `low_dropout` | 3,043,521 | 1,455.9 | **0.1202** | **0.9932** | 87.34% | 97.44% | 70.51% | 90.58% | 0.9497 | 31.017 |
| `res_224` | 6,811,841 | 6,773.3 | 0.1719 | 0.9845 | **90.38%** | 94.62% | **83.33%** | **92.48%** | **0.9504** | 71.484 |

*\*`proposed` elapsed wall-clock included host sleep intervals in Epochs 2–3; active CPU epochs averaged ~155–245s.*

### External Validation Summary (Zero Retraining, `tau=0.50`)
Full breakdown in `results/external_validation_table.csv` and `results/external_validation.json`:
- **Exp B — NIH ChestX-ray14:** Clean (`n=1,575`, Pneu vs No Finding): `Acc=46.10%, Sens=79.49%, Spec=45.25%, AUC=0.6491`. All-Cohort (`n=3,009`): `Acc=39.95%, Spec=39.43%, AUC=0.6059` (`66.81%` FP on other non-pneumonia thoracic pathologies).
- **Exp C — IEEE8023 COVID-19 (Evaluated Separately):** Non-COVID Pneumonia vs No Finding (`n=208`): `Acc=47.12%, Sens=46.84%, Spec=50.00%, AUC=0.4667`; COVID-19 vs No Finding (`n=496`): `Acc=54.64%, Sens=54.81%, Spec=50.00%, AUC=0.4834`.
- **Exp D — RSNA Stage 2:** Lung Opacity vs Normal (`n=400`): `Acc=78.50%, Sens=87.50%, Spec=69.50%, F1=80.28%, AUC=0.8454`. Opacity vs All `Target=0` (`n=600`): `Acc=64.33%, Spec=52.75%, AUC=0.7716`.
- **Exp E — CheXpert Frontal Val:** Pneumonia vs Absent (`n=202`, `8` pos): `Acc=47.52%, Sens=75.00%, Spec=46.39%, AUC=0.6469`. Pneumonia vs No Finding (`n=34`): `Acc=70.59%, Sens=75.00%, Spec=69.23%, AUC=0.7837`.
- **Separate Optional Multi-Dataset Run (`results/optional_multidataset_experiment.json`, 8 epochs):** Training on `Kermany Train + NIH Val (5,336)` yielded `86.22%` Acc (`AUC=0.9318`) on Kermany Test and `87.23%` Acc (`Spec=90.39%`, `Sens=13.04%` on `23` positives) on untouched NIH Test Clean.

### Validation-to-Test Gap Investigation
1. Zero data leakage and identical ITU-R BT.601 bicubic preprocessing were confirmed.
2. Within Kermany `Normal`, `test` contains **`70.5%` `NORMAL2-*` (`165/234`)** versus `55.5%` in `train`. Mean predicted probability on `NORMAL2-*` test scans rises to `0.4392` (`56.36%` specificity @ `0.50`) versus `0.2952` (`76.81%` specificity) on `IM-*`.
3. Per strict anti-leakage rules, decision thresholds (`0.50` and `0.35`) were **never** tuned on the test set (`tau=0.85` on post-hoc sweep reaches `87.66%` test accuracy).

See detailed companion reports:
- [FINAL_RESEARCH_RESULTS.md](FINAL_RESEARCH_RESULTS.md) — Executive Cycle 2 research summary, best model selection & statistical tests
- [ADVANCED_EXPERIMENTS.md](ADVANCED_EXPERIMENTS.md) — Targeted generalization & transfer learning experiment rationale and outcomes
- [MODEL_ARCHITECTURE_COMPARISON.md](MODEL_ARCHITECTURE_COMPARISON.md) — 8-model scratch vs pretrained architecture comparison (`proposed`, `res_224`, `ResNet18`, `EfficientNet-B0`, `DenseNet121`)
- [CALIBRATION_REPORT.md](CALIBRATION_REPORT.md) — ECE, Brier score, NLL, reliability diagrams & validation temperature scaling
- [GENERALIZATION_ANALYSIS.md](GENERALIZATION_ANALYSIS.md) — Multi-cohort domain shifts, 95% bootstrap CIs, outer-border masking & shortcut caveats
- [ROBUSTNESS_RESULTS.md](ROBUSTNESS_RESULTS.md) — Sensitivity across brightness, contrast, resolution, noise, JPEG & cropping perturbations
- [FINAL_RESULTS.md](FINAL_RESULTS.md) — Cycle 1 Kermany experimental summary & `NORMAL2-*` vs `IM-*` diagnostic gap analysis
- [MODEL_COMPARISON.md](MODEL_COMPARISON.md) — Cycle 1 6-model baseline/ablation/multidataset table
- [ABLATION_RESULTS.md](ABLATION_RESULTS.md) — Cycle 1 5-model ablation study on `n=624` untouched Kermany Test
- [CROSS_DATASET_RESULTS.md](CROSS_DATASET_RESULTS.md) — Cycle 1 external validation across NIH, IEEE8023 COVID-19, RSNA, CheXpert & `multidataset`
- [DISCREPANCY_REGISTER.md](DISCREPANCY_REGISTER.md) — Research paper claims vs. empirical reality & repository audit log
- [TECHNICAL_IMPLEMENTATION_REPORT.md](TECHNICAL_IMPLEMENTATION_REPORT.md) — Technical architecture, audit & verification summary

### Reproducing Cycle 2 Advanced Analysis & Plots
```bash
python advanced_diagnostics.py       # Domain shift, baseline calibration & shortcut audit -> results/advanced/
python advanced_experiments.py --eval-only   # Re-evaluate all saved checkpoints without retraining
python generate_stats_and_plots.py   # Paired McNemar, Delta-AUC bootstrap tests & 6 plots
python advanced_robustness.py        # Compact stratified robustness suite -> results/advanced/robustness_results.csv
```

---

## 4. Prerequisites, Installation & Application Startup

### Prerequisites
- **Operating System:** Windows 10/11, Linux, or macOS
- **Python:** Python `3.11+` (`3.11.2` verified)
- **Hardware:** Multi-core x86_64 CPU (`8` logical cores, ~`8 GB` RAM minimum); optional CUDA GPU for faster training
- **Storage:** ~`150 MB` for core repository + tracked checkpoints (`proposed` + `resnet18_domgen`); ~`5–10 GB` additional disk space if downloading all raw public datasets locally via `dataset_manager.py`

### Installation
```bash
git clone https://github.com/sajeevnetworksolutions-lgtm/Pneumonia-Detection-Deep-CNN.git
cd Pneumonia-Detection-Deep-CNN
pip install -r requirements.txt
```

### Model / Checkpoint Availability (`saved_models/`)
Two flagship checkpoints are **tracked directly in Git** and ready out of the box on fresh clone:
1. **`saved_models/pneumonia_cnn_best.pth` (`11.63 MB`)** — Cycle 1 paper baseline `proposed` (`3,043,521` params, `150×150`).
2. **`saved_models/advanced/resnet18_domgen/best_model.pth` (`42.71 MB`)** — Best-performing Cycle 2 model `resnet18_domgen` (`11,177,025` params, `224×224`).

Secondary ablation/transfer checkpoints and optimizer resume states (`saved_models/*/`) are excluded via `.gitignore` to keep the Git repository lightweight. The application enforces **no silent substitution**: selecting an unpresent ablation returns an explicit `HTTP 404` / disabled selector notice instead of falling back to `proposed`. To regenerate secondary checkpoints locally (after running `python dataset_manager.py`):
```bash
# Cycle 1 ablations (saved_models/<variant>/best_model.pth)
python train.py --exp no_bn --epochs 12 --seed 42
python train.py --exp no_dropout --epochs 12 --seed 42
python train.py --exp low_dropout --epochs 12 --seed 42
python train.py --exp res_224 --epochs 12 --seed 42

# Cycle 2 experiments (saved_models/advanced/<exp>/best_model.pth)
python advanced_experiments.py --exp resnet18_domgen   # or scratch_domgen, densenet121_tl, efficientnet_b0_tl, etc.
```
See `FINAL_DELIVERY/MODEL_CHECKPOINT_INVENTORY.md` for full SHA/size inventory and setup instructions.

### Launch FastAPI CAD Workstation (Light Mode UI)
```bash
python -u run.py
```
Open **http://127.0.0.1:8000** in your browser.

**Application Features Verified:**
- Permanent **Research Prototype Notice** banner (`templates/index.html`)
- Radiograph upload (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`) and verified public benchmark sample gallery
- Model selector switching between `proposed` (`150×150`), `resnet18_domgen` (`224×224`, Cycle 2 Best), and Cycle 1 ablations
- Interactive probability gauge, preset thresholds (`τ = 0.50` / `0.35`) + continuous slider (`0.10–0.90`)
- Live Grad-CAM Overlay (`Conv Block 4` for CNN variants, `layer4[-1]` for `resnet18_domgen`), Heatmap Only, and 3-panel Side-by-Side PNG export
- Evaluation ROC/PR curves, dynamic 2×2 confusion matrix, 12-epoch convergence charts, dataset manifest browser, and printable HTML/PDF prediction reports

### Acquisition, Training, Audit & Automated Tests
1. **Acquire public datasets & generate manifests:**
   ```bash
   python dataset_manager.py
   ```
2. **Train primary model or ablation variant:**
   ```bash
   python train.py --exp proposed --epochs 12 --seed 42
   ```
3. **Run full evaluation, external validation, ablations, Grad-CAM & plots:**
   ```bash
   python evaluate.py
   ```
4. **Run automated test suite (`13` unit, split, API, `resnet18_domgen` regression & artifact checks):**
   ```bash
   python -u test_suite.py
   ```
5. **Verify research manuscript consistency (`293` automated CSV/JSON/DOCX/PDF checks):**
   ```bash
   python audit_manuscript.py
   ```

---

## 5. REST API Endpoints (`app.py`)

- `GET /` — Light-Mode interactive CAD workstation UI (`templates/index.html`)
- `GET /api/health` — Baseline model status, parameter count, evaluation readiness
- `GET /api/models` — Availability, architecture, resolution, and Grad-CAM target layer for all registered models (`proposed`, `resnet18_domgen`, ablations)
- `GET /api/architecture` — Exact layer-by-layer shapes and parameter counts
- `GET /api/datasets` & `GET /api/datasets/{dataset_key}/cases` — Real manifest stats & image browser
- `GET /api/samples` — Verified untouched public test radiographs
- `GET /api/metrics?threshold=0.50`, `GET /api/roc`, `GET /api/convergence` — Real Kermany test metrics, ROC/PR curves, training curves
- `GET /api/experiments` — Real 5-model ablation table & CPU latency stats
- `GET /api/cross-dataset-benchmark` — External cohort evaluations (`Experiments B–E`)
- `GET /api/gradcam-examples` — Generated Conv Block 4 TP/TN/FP/FN Grad-CAM panels
- `POST /api/diagnose` — Image upload/sample inference + live Grad-CAM (`original`, `heatmap`, `blended`, `side_by_side`) for the selected `model_variant`
- `POST /api/report/html` — Printable clinical-style research triage report with model attribution and disclaimer

---

## 6. Known Limitations & Troubleshooting

### Limitations
- **Not Clinically Validated:** Research prototype only; never validated in prospective reader studies or regulatory trials.
- **Hardware & Runtime Scope:** CPU-only environment (`cuda=False`); `TensorFlow` is not installed, so `model_keras.py` is structural/syntax-verified rather than executed end-to-end. Compact stress robustness ran on a stratified `n=100` (`320px`) Kermany subset.
- **External Sample Sizes & Access:** CheXpert validation contains only `8` frontal Pneumonia positives; IEEE8023 contains only `18` `No Finding` negatives; NIH small subset has `39` Pneumonia positives; MIMIC-CXR v2.0 requires PhysioNet credentialing + CITI + DUA (`0` downloaded).

### Troubleshooting
- **Missing Optional Ablation Checkpoint (`HTTP 404` / `[Checkpoint Missing Locally]`):** Secondary ablation folders are gitignored by design. Use `proposed` or `resnet18_domgen` (both included in Git), or regenerate optional checkpoints via `python train.py --exp <variant>`.
- **Browser Still Shows Cached Old Assets:** Static assets include cache-busting versioning (`?v=v31`); perform a hard reload (`Ctrl+F5`) if viewing an older session tab.
- **Printable Report Export (`PDF`):** Click **Printable Prediction Report (HTML/PDF)** and select **Print / Save as PDF** in the browser dialog (`@page` A4 layout is preconfigured).
- **Port `8000` Already in Use:** Stop any existing Uvicorn/Python instance before running `python -u run.py`, or run `uvicorn app:app --host 127.0.0.1 --port 8001`.
