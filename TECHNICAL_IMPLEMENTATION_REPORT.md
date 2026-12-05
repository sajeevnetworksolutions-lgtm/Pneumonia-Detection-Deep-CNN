# Technical Implementation & Experimental Verification Report

**Project:** Automated Pneumonia Detection from Chest Radiographs Using Deep CNNs with Batch-Normalized Spatial Regularization  
**Environment:** Python 3.11.2, PyTorch `2.12.0+cpu` (`cuda: False`, 8 logical CPUs), Windows (`seed = 42`)  
**Scope Notice:** *Research prototype only. Not an independently validated medical diagnostic device.*

---

## 1. Repository Audit & Remediation Summary

1. **Broken Dataset Stubs Fixed:** Prior `data/` folders contained 131-byte Git-LFS pointer files rather than images. Replaced with `dataset_manager.py`, which fetches verified public datasets, filters lateral/CT/unknown entries, extracts DICOM pixel arrays via `pydicom`, computes SHA-256 + dHash signatures, and audits cross-split and patient-ID leakage.
2. **Fabricated Metrics & Hardcoded Overrides Removed:** Prior `metrics_engine.py`, `parameter_experimenter.py`, `cross_dataset_evaluator.py`, `sample_generator.py`, `train_calibrator.py`, and `app.py` contained synthetic probability distributions (`rng.beta(...)`), hardcoded benchmark tables (`94.8%`, `93.98%`), and artificial probability overrides (`heatmap * 0.25`). All legacy synthetic scripts/files were deleted and replaced with real model checkpoints, genuine `GradCAM`, and artifact-backed JSON/CSV metrics.
3. **Architecture & Training Alignment:** Audited `MTech_Synopsis_01_Pneumonia_Detection.pdf` line by line (`DISCREPANCY_REGISTER.md`), implemented faithful PyTorch 2.x (`model_torch.py`) and Keras (`model_keras.py`) models, and added exact-hash deduplication + `StratifiedGroupKFold` patient-grouped validation while preserving Kermany's official `624`-image test set untouched.

---

## 2. Dataset Manifests & Integrity Audit (`results/manifests/dataset_summary.json`)

| Cohort | Source | Acquired Frontal Images | Unique Patients | Partitions & Excluded Items |
| :--- | :--- | :---: | :---: | :--- |
| **Kermany Pediatric CXR** | `hf-vision/chest-xray-pneumonia` (CC-BY-4.0) | **5,856** | **4,097** | `train=5,216` (`1,341 Normal, 3,875 Pneumonia`), `val=16` (`8/8`), `test=624` (`234 Normal, 390 Pneumonia`) |
| **NIH ChestX-ray14 (Subset)** | `Sohaibsoussi/NIH-Chest-X-ray-dataset-small` (CC0) | **3,009** | **2,260** | `Pneumonia=39`, `No Finding=1,536`, `Other_Pathology_NonPneumonia=1,434` (`val=1,730`, `test=1,279`) |
| **IEEE8023 COVID-19 CXR** | `github.com/ieee8023/covid-chestxray-dataset` | **697** | **423** | `COVID-19=478`, `Non-COVID Pneumonia=190`, `No Finding=18`, `TB=11`; **253 excluded** (lateral/CT/`todo`) |
| **RSNA Stage 2 Sample** | `Baldezo313/rsna-pneumonia-dataset` (DICOM) | **600** | **600** | Stratified sample: `200 Normal`, `200 No Lung Opacity / Not Normal`, `200 Lung Opacity` |
| **CheXpert Official Val** | `danjacobellis/chexpert` (Stanford Research) | **202** | **200** | `Pneumonia=8`, `Pneumonia-Absent=194` (`No Finding=26`); **32 lateral excluded** |
| **MIMIC-CXR v2.0** | PhysioNet (`physionet.org/content/mimic-cxr/2.0.0/`) | **0 (Blocked)** | **0** | Credentialed access + CITI + DUA required; acquisition steps documented in `download_kaggle_full.py` |

- **Leakage Check:** `0` exact cross-split leaks in Kermany, `0` cross-dataset exact duplicates, `0` patient-series ID overlaps across Kermany train/val/test, and `30` intra-train exact duplicate groups deduplicated in `train.py` (`4,325` train + `865` val).

---

## 3. Architecture & Parameter Count Verification (`model_torch.py`)

For `150×150×1` ITU-R BT.601 grayscale input normalized via `np.clip(cv2.resize(..., INTER_CUBIC), 0, 255) / 255.0`:

- `Input`: `(B, 1, 150, 150)`
- `Block 1` (`Conv2d(1, 32, 3, padding=1) + BN + ReLU + MaxPool2d(2) + Dropout2d(0.20)`): `(B, 32, 75, 75)`
- `Block 2` (`Conv2d(32, 64, 3, padding=1) + BN + ReLU + MaxPool2d(2) + Dropout2d(0.20)`): `(B, 64, 37, 37)`
- `Block 3` (`Conv2d(64, 128, 3, padding=1) + BN + ReLU + MaxPool2d(2) + Dropout2d(0.25)`): `(B, 128, 18, 18)`
- `Block 4` (`Conv2d(128, 256, 3, padding=1) + BN + ReLU + MaxPool2d(2) + Dropout2d(0.30)`): `(B, 256, 9, 9)` *(Grad-CAM target: `block4.relu`)*
- `Flatten`: `(B, 20736)`
- `Dense Head` (`Linear(20736, 128) + BatchNorm1d + ReLU + Dropout(0.40) + Linear(128, 1) + Sigmoid`): `(B, 1)`
- **Verified Exact Parameter Count:** **`3,043,521` trainable parameters** + `1,216` BatchNorm running buffers (`3,044,737` total in Keras).
- **Variant Parameter Counts:** `no_bn` = `3,042,305`; `no_dropout` = `3,043,521`; `low_dropout` = `3,043,521`; `res_224` (`256×14×14 = 50,176` flatten) = `6,811,841`.

---

## 4. Primary Experiment A, Validation-to-Test Gap & Ablation Results

### Experiment A (`proposed`, `12` epochs, `RMSprop(lr=1e-3, alpha=0.9, eps=1e-7)`, `ReduceLROnPlateau(factor=0.5, patience=2)`)
- **Patient-Grouped Validation (`n=865`, Best Epoch 7):** `ValLoss = 0.1342`, `ValAcc = 95.03%`, `ValROC-AUC = 0.9891`.
- **Untouched Kermany Test (`n=624`: `234` Normal, `390` Pneumonia):**
  - `@0.50`: `Acc = 83.97%`, `Precision = 81.12%`, `Sensitivity = 96.92%` (`378/390`), `Specificity = 62.39%` (`146/234`), `F1 = 88.32%`, `FPR = 37.61%`, `FNR = 3.08%`, `ROC-AUC = 0.9332`, `PR-AUC = 0.9526`.
  - `@0.35` (triage): `Acc = 81.57%`, `Precision = 78.23%`, `Sensitivity = 97.69%` (`381/390`), `Specificity = 54.70%` (`128/234`), `F1 = 86.89%`.
  - **Subtypes (`@0.50`):** Bacterial `98.35%` (`n=242`, mean prob `0.9549`), Viral `94.59%` (`n=148`, mean prob `0.9250`), Normal `62.39%` (`n=234`, mean prob `0.3968`).

### Validation-to-Test Gap Diagnosis (Why Val `95.03%` vs Test `83.97% @0.50`)
1. **No Leakage Verified:** `0` exact cross-split duplicates and `0` patient-series overlaps across train/val/test.
2. **Preprocessing Consistency Verified:** Identical ITU-R BT.601 grayscale conversion, bicubic 150×150 resizing, and `[0, 1]` normalization on both val and test (`624` test & `16` val all single-channel `L`).
3. **Class & Normal Sub-Cohort Shift (`NORMAL2-*` vs `IM-*`):** Train/Val is `25.8% Normal / 74.2% Pneumonia`, whereas Test (`n=624`) is `37.5% Normal / 62.5% Pneumonia`. Within Normal images, Kermany Test contains **`70.5%` `NORMAL2-*` (`165/234`)** compared to `55.5%` (`744/1341`) in Train. On `NORMAL2-*` test scans, mean predicted probability rises to **`0.4392`** (`Specificity @0.50 = 56.36%`), compared to **`0.2952`** (`Specificity @0.50 = 76.81%`) on `IM-*` test scans.
4. **No Test Tuning:** Decision thresholds `0.50` and `0.35` were kept fixed. (A post-hoc diagnostic sweep in `evaluation_kermany.json` shows `tau=0.85` reaches `87.66%` test accuracy, confirming rank separation `AUC=0.9332` is intact while calibration shifts positive on `NORMAL2-*`).

### Five-Model Ablation Comparison (Untouched Kermany Test `n=624`)
Measured via `evaluate.py` (`results/ablation_studies.json`, `results/ablation_comparison_table.csv`):

| Experiment | Params | Train (s) | Val Loss | Val AUC | Test Acc @0.50 | Sens @0.50 | Spec @0.50 | F1 @0.50 | Test AUC | Test Acc @0.35 | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `proposed` | 3,043,521 | 32,520.53* | 0.1342 | 0.9891 | 83.97% | 96.92% | 62.39% | 88.32% | 0.9332 | 81.57% | 31.094 |
| `no_bn` | 3,042,305 | 2,689.45 | 0.2093 | 0.9787 | 87.82% | 90.51% | 83.33% | 90.28% | 0.9306 | 88.30% | 28.998 |
| `no_dropout` | 3,043,521 | 1,543.62 | 0.1263 | 0.9917 | 76.76% | 99.49% | 38.89% | 84.26% | 0.9458 | 74.36% | 30.666 |
| `low_dropout` | 3,043,521 | 1,455.87 | 0.1202 | 0.9932 | 87.34% | 97.44% | 70.51% | 90.58% | 0.9497 | 85.74% | 31.017 |
| `res_224` | 6,811,841 | 6,773.28 | 0.1719 | 0.9845 | 90.38% | 94.62% | 83.33% | 92.48% | 0.9504 | 88.62% | 71.484 |

*\*`proposed` elapsed wall-clock included host sleep intervals in Epochs 2–3; active epochs ran ~155–245s/epoch.*

**Key Empirical Insights:**
- Removing BatchNorm (`no_bn`) slows validation convergence (`ValLoss=0.2093`, `ValAUC=0.9787` vs `0.1342` / `0.9891`), while avoiding BatchNorm shift on Test Normals.
- Removing Dropout (`no_dropout`) destabilizes training (validation spikes up to `ValLoss=3.6992`) and collapses Test Specificity to `38.89%` (`76.76%` Acc).
- Moderate Spatial Dropout (`low_dropout`: `0.10–0.20`) minimizes Val Loss (`0.1202`), maximizes Val AUC (`0.9932`), and boosts Test Acc to `87.34%` (`Test AUC = 0.9497`).
- Higher resolution (`res_224`, `6.81M` params) achieves top Kermany Test performance (`90.38%` Acc, `92.48%` F1, `0.9504` ROC-AUC) at `2.3x` higher CPU latency (`71.484 ms` vs `31.094 ms`).

---

## 5. External Validations & Optional Multi-Dataset Run

- **NIH ChestX-ray14 (`n=3,009`):** Clean (`n=1,575`) `Acc=46.10%, Sens=79.49%, Spec=45.25%, AUC=0.6491`; All-Cohort (`n=3,009`) `Acc=39.95%, Spec=39.43%, AUC=0.6059` (`66.81%` FP rate on other non-pneumonia thoracic findings).
- **IEEE8023 (`n=697` frontal):** Non-COVID Pneumonia vs No Finding (`n=208`) `Acc=47.12%, Sens=46.84%, Spec=50.0%, AUC=0.4667`; COVID-19 vs No Finding (`n=496`) `Acc=54.64%, Sens=54.81%, AUC=0.4834`. COVID-19 (`478`) evaluated strictly apart from pre-COVID pneumonia (`190`).
- **RSNA Stage 2 (`n=600`):** Lung Opacity vs Normal (`n=400`) `Acc=78.50%, Sens=87.50%, Spec=69.50%, F1=80.28%, AUC=0.8454`; Lung Opacity vs All `Target=0` (`n=600`) `Acc=64.33%, Spec=52.75%, AUC=0.7716` (`64.0%` FP on `No Lung Opacity / Not Normal`).
- **CheXpert Val (`n=202` frontal, `8` Pneumonia pos):** Pneumonia vs Absent (`n=202`) `Acc=47.52%, Sens=75.0%, Spec=46.39%, AUC=0.6469`; Pneumonia vs No Finding (`n=34`) `Acc=70.59%, Sens=75.0%, Spec=69.23%, AUC=0.7837`.
- **Optional Multi-Dataset Training (`optional_multidataset.py`, 8 epochs, separated from Exp A):** `Kermany Train (4,325) + NIH Val (1,011)` improved Kermany Test Acc (`@0.50`) to `86.22%` (`Sens=98.21%, Spec=66.24%, F1=89.91%, AUC=0.9318`) and NIH Clean Test Specificity to `90.39%` (`Acc=87.23%`), while revealing `13.04%` (`3/23`) sensitivity on sparse adult NIH Pneumonia cases.

---

## 6. Grad-CAM, Application & Test Suite Verification

- **Genuine Grad-CAM (`explainability.py`):** Hooks `model.block4.relu` and backpropagates raw pre-sigmoid logits. Verified on real Kermany Test cases (`gradcam_manifest.json`: `TP p=1.0`, `TN p=0.0001`, `FP p=0.9994`, `FN p=0.0649`) and dynamically inside `POST /api/diagnose`.
- **Live Server & Frontend/Backend Workflow:** Verified via headless `TestClient` in `test_suite.py` (`11/11` passing) and live `uvicorn` HTTP checks (`11/11` GET routes HTTP 200, `POST /api/diagnose` on `proposed` and `res_224`, and `POST /api/report/html` HTTP 200 with research disclaimer).
