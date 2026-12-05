# Consolidated Research Results Index

> **Disclaimer:** Research prototype only. Not an independently validated medical diagnostic device. All outputs below were measured from genuine trained PyTorch models (`seed=42`, CPU execution) evaluated on authentic public radiograph datasets without any post-hoc test-set tuning or fabricated values.

## 1. Experiment A: Primary Kermany Model on Untouched Official Test Set (`n=624`)

- **Model:** Proposed 4-Tier CNN (`150×150×1`, BatchNorm, Spatial Dropout `0.20 / 0.20 / 0.25 / 0.30`, Dense Dropout `0.40`), **`3,043,521` trainable parameters** (`1,216` BatchNorm running buffers).
- **Training Cohort:** `4,325` train (`1,117` Normal / `3,208` Pneumonia) + `865` patient-grouped validation (`StratifiedGroupKFold`, zero cross-split leakage, 26 intra-train exact duplicates removed).
- **Best Patient-Grouped Validation (Epoch 7 / 12):** `ValLoss = 0.1342`, `ValAcc = 95.03%`, `ValROC-AUC = 0.9891`.
- **Untouched Official Test (`n=624`: `234` Normal, `390` Pneumonia = `242` Bacterial + `148` Viral):**
  - **`tau = 0.50`:** Accuracy `83.97%`, Precision `81.12%`, Sensitivity `96.92%` (`378/390`), Specificity `62.39%` (`146/234`), F1 `88.32%`, FPR `37.61%`, FNR `3.08%`, `ROC-AUC = 0.9332`, `PR-AUC = 0.9526`.
  - **`tau = 0.35` (Paper Triage):** Accuracy `81.57%`, Precision `78.23%`, Sensitivity `97.69%` (`381/390`), Specificity `54.70%` (`128/234`), F1 `86.89%`, FPR `45.30%`, FNR `2.31%`.
  - **Subtype Breakdown (`tau=0.50`):** Bacterial `98.35%` (`n=242`, mean prob `0.9549`), Viral `94.59%` (`n=148`, mean prob `0.9250`), Normal `62.39%` (`n=234`, mean prob `0.3968`; splits into `IM-*` `76.81%` vs `NORMAL2-*` `56.36%`).
- **CPU Inference Latency:** `32.747 ms/image` (`median = 31.86 ms`, `p95 = 38.181 ms`, `n=100` runs in `latency_benchmark.json`).

## 2. Ablation Studies (`n=624` Untouched Kermany Test)

See [ablation_comparison_table.csv](ablation_comparison_table.csv) and [ablation_comparison_table.md](ablation_comparison_table.md):

| Experiment | Params | Train (s) | Val Loss | Val AUC | Test Acc @0.50 | Sens @0.50 | Spec @0.50 | F1 @0.50 | Test AUC | Test Acc @0.35 | Sens @0.35 | Spec @0.35 | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `proposed` | 3,043,521 | 32520.53* | 0.1342 | 0.9891 | 83.97% | 96.92% | 62.39% | 88.32% | 0.9332 | 81.57% | 97.69% | 54.70% | 31.094 |
| `no_bn` | 3,042,305 | 2689.45 | 0.2093 | 0.9787 | 87.82% | 90.51% | 83.33% | 90.28% | 0.9306 | 88.30% | 94.36% | 78.21% | 28.998 |
| `no_dropout` | 3,043,521 | 1543.62 | 0.1263 | 0.9917 | 76.76% | 99.49% | 38.89% | 84.26% | 0.9458 | 74.36% | 99.49% | 32.48% | 30.666 |
| `low_dropout` | 3,043,521 | 1455.87 | 0.1202 | 0.9932 | 87.34% | 97.44% | 70.51% | 90.58% | 0.9497 | 85.74% | 97.69% | 65.81% | 31.017 |
| `res_224` | 6,811,841 | 6773.28 | 0.1719 | 0.9845 | 90.38% | 94.62% | 83.33% | 92.48% | 0.9504 | 88.62% | 97.44% | 73.93% | 71.484 |

*\*Note: `proposed` total wall-clock seconds included host sleep intervals during Epochs 2–3 (`epoch_duration_sec` in `training_history.json`); active CPU epoch time was ~155–245s/epoch.*

## 3. External Validation Experiments (Zero External Retraining)

See [external_validation_table.csv](external_validation_table.csv) and [external_validation.json](external_validation.json):

- **Exp B — NIH ChestX-ray14 (`n=3,009` total: `39` Pneumonia, `1,536` No Finding, `1,434` Other Non-Pneumonia Pathologies):**
  - Clean (`n=1,575`, excluding other pathologies): `@0.50 Acc=46.10%, Sens=79.49%, Spec=45.25%, ROC-AUC=0.6491`. `@0.35 Sens=82.05%`.
  - All-Cohort (`n=3,009`): `@0.50 Acc=39.95%, Sens=79.49%, Spec=39.43%, ROC-AUC=0.6059`. Non-pneumonia other thoracic pathologies triggered `66.81%` false-positive rate at `@0.50`.
- **Exp C — IEEE8023 COVID-19 (`n=697` frontal CXRs; excluded `253` non-frontal/CT/`todo`):**
  - Subgroups evaluated **separately** (`@0.50` flagged-pneumonia rate): Non-COVID Pneumonia (`n=190`) `46.84%`, COVID-19 (`n=478`) `54.81%`, No Finding (`n=18`) `50.0%`, Tuberculosis (`n=11`) `54.55%`.
  - Non-COVID Pneumonia vs No Finding (`n=208`): `@0.50 Acc=47.12%, Sens=46.84%, Spec=50.0%, ROC-AUC=0.4667`.
  - COVID-19 vs No Finding (`n=496`): `@0.50 Acc=54.64%, Sens=54.81%, Spec=50.0%, ROC-AUC=0.4834`.
- **Exp D — RSNA Stage 2 (`n=600`: `200` Lung Opacity, `200` Normal, `200` No Lung Opacity / Not Normal):**
  - Lung Opacity vs Normal (`n=400`): `@0.50 Acc=78.50%, Sens=87.50%, Spec=69.50%, F1=80.28%, ROC-AUC=0.8454`. `@0.35 Sens=89.50%`.
  - Lung Opacity vs All `Target=0` (`n=600`): `@0.50 Acc=64.33%, Sens=87.50%, Spec=52.75%, ROC-AUC=0.7716` (`No Lung Opacity / Not Normal` false-positive rate `64.0%`).
- **Exp E — CheXpert Frontal Val (`n=202` frontal CXRs; excluded `32` lateral; only `8` Pneumonia positives):**
  - Pneumonia vs Pneumonia-Absent (`n=202`): `@0.50 Acc=47.52%, Sens=75.0%, Spec=46.39%, F1=10.17%, ROC-AUC=0.6469`.
  - Pneumonia vs No Finding (`n=34`): `@0.50 Acc=70.59%, Sens=75.0%, Spec=69.23%, F1=54.55%, ROC-AUC=0.7837`.

## 4. Separate Optional Multi-Dataset Training Experiment

See [optional_multidataset_experiment.json](optional_multidataset_experiment.json):
- Trained 8 epochs (`seed=42`, `1,310.5s`) on **Kermany Train (`4,325`) + NIH Validation (`1,011`: `995` No Finding + `16` Pneumonia)** = `5,336` training samples; patient-grouped Kermany Val (`865`) reached `Best ValLoss=0.1290`, `ValAcc=95.26%`, `ValAUC=0.9876`.
- **Untouched Kermany Test (`n=624`, `@0.50`):** `Acc=86.22%`, `Sens=98.21%`, `Spec=66.24%`, `F1=89.91%`, `ROC-AUC=0.9318`.
- **Untouched NIH Test Clean (`n=564`, `@0.50`):** `Acc=87.23%`, `Sens=13.04%` (`3/23`), `Spec=90.39%` (`489/541`), `F1=7.69%`, `ROC-AUC=0.6302` (demonstrating adult positive scarcity collapse without adult positive oversampling).

## 5. Generated Artifacts Inventory (`results/`)

- **JSON Reports:** `evaluation_kermany.json`, `external_validation.json`, `ablation_studies.json`, `optional_multidataset_experiment.json`, `latency_benchmark.json`, `reproducibility_config.json`, `training_history.json`, `training_history_{no_bn,no_dropout,low_dropout,res_224,multidataset}.json`.
- **Tables:** `ablation_comparison_table.csv`, `ablation_comparison_table.md`, `external_validation_table.csv`.
- **Charts & Curves:** `roc_curves.png`, `pr_curves.png`, `confusion_matrices.png`, `cross_dataset_comparison.png`, `ablation_comparison.png`, `loss_curve.png`, `accuracy_curve.png`, and per-experiment training curves.
- **Explainability Panels:** `gradcam_examples/gradcam_manifest.json` + side-by-side PNG panels (`kermany_TP`, `kermany_TN`, `kermany_FP`, `kermany_FN`).
- **Dataset Manifests & Integrity Audit:** `manifests/dataset_summary.json`, `manifests/*_manifest.csv`.
