# Cross-Dataset Generalization & External Validation Results

Every external evaluation below was executed **strictly without retraining or fine-tuning** using the primary Kermany-trained `proposed` CNN ([saved_models/pneumonia_cnn_best.pth](saved_models/pneumonia_cnn_best.pth), `3,043,521` params, `150×150`), and compared separately against the isolated 8-epoch `multidataset` run ([results/optional_multidataset_experiment.json](results/optional_multidataset_experiment.json)).

Source artifacts: [results/external_validation.json](results/external_validation.json), [results/external_validation_table.csv](results/external_validation_table.csv), [results/manifests/dataset_summary.json](results/manifests/dataset_summary.json), [results/cross_dataset_comparison.png](results/cross_dataset_comparison.png).

---

## 1. Acquired Dataset Composition & Exclusion Accounting

| Dataset | Domain & Official Source | Total Acquired Frontal | Unique Patients | Class / Subgroup Breakdown | Excluded / Unacquired & Rationale |
|---|---|---:|---:|---|---|
| **Exp A: Kermany Pediatric** | Pediatric AP (`hf-vision/chest-xray-pneumonia`, CC-BY-4.0) | **5,856** | 4,097 | `train=5,216` (`1,341 Normal, 3,875 Pneu`); `val=16` (`8/8`); `test=624` (`234 Normal, 390 Pneu`) | `26` intra-train SHA-256 duplicates removed before grouping (`0` cross-split leaks). |
| **Exp B: NIH ChestX-ray14** | Adult PA/AP (`Sohaibsoussi/NIH-Chest-X-ray-dataset-small`, CC0) | **3,009** | 2,260 | `Pneumonia=39` (`test=23, val=16`), `No Finding=1,536`, `Other_Pathology_NonPneumonia=1,434` | Clean evaluation excludes `1,434` other multi-label non-pneumonia pathologies; All-Cohort retains all `3,009`. |
| **Exp C: IEEE8023 COVID-19** | Multi-center Adult/Mixed (`github.com/ieee8023/covid-chestxray-dataset`) | **697** | 423 | `COVID-19=478`, `Non-COVID Pneumonia=190`, `No Finding=18`, `Other (TB)=11` | **253 excluded** (lateral views, CT volumes, `'todo'`/`Unknown` findings). `COVID-19` kept strictly separate from pre-SARS-CoV-2 Pneumonia. |
| **Exp D: RSNA Stage 2** | Adult DICOMs derived from NIH (`Baldezo313/rsna-pneumonia-dataset`) | **600** | 600 | `Normal=200`, `No Lung Opacity / Not Normal=200`, `Lung Opacity (Target=1)=200` | Stratified sample across Stage 2 target subsets (`stage_2_train_images_{0,1,2}`). `Target=1` represents radiological lung opacity bounding boxes, not confirmed microbiology. |
| **Exp E: CheXpert Val** | Adult Stanford AIMI Val (`danjacobellis/chexpert`) | **202** | 200 | `Pneumonia-present=8`, `Pneumonia-absent=194` (incl. `No Finding=26`) | **32 lateral views excluded** from 234 total val scans. Only `8` frontal Pneumonia positives limits statistical power. |
| **MIMIC-CXR v2.0** | ICU CXRs (`physionet.org/content/mimic-cxr/2.0.0/`) | **0** | 0 | *Not acquired* | **Blocked / Restricted:** requires PhysioNet credentialing, CITI training, and signed DUA. |

---

## 2. External Generalization Metrics (Primary Kermany-Trained CNN, Zero Retraining)

| Cohort & Label Mapping | `n` (`Pos / Neg`) | Acc `@0.50` | Sens `@0.50` | Spec `@0.50` | F1 `@0.50` | ROC-AUC | PR-AUC | Acc `@0.35` | Sens `@0.35` | Spec `@0.35` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Exp A: Kermany Official Test** (`Normal vs Bact/Viral Pneu`) | 624 (`390 / 234`) | **83.97%** | 96.92% | 62.39% | 88.32% | **0.9332** | 0.9526 | 81.57% | 97.69% | 54.70% |
| **Exp B1: NIH CXR-14 Strict Clean** (`Pneumonia vs No Finding`) | 1,575 (`39 / 1,536`) | 46.10% | 79.49% | 45.25% | 6.81% | **0.6491** | 0.0434 | 40.95% | 82.05% | 39.91% |
| **Exp B2: NIH CXR-14 All-Cohort** (`Pneumonia vs All Non-Pneu`) | 3,009 (`39 / 2,970`) | 39.95% | 79.49% | 39.43% | 3.32% | 0.6059 | 0.0209 | 35.23% | 82.05% | 34.61% |
| **Exp C1: IEEE8023 Non-COVID Pneu vs No Finding** | 208 (`190 / 18`) | 47.12% | 46.84% | 50.00% | 61.81% | 0.4667 | 0.9102 | 51.44% | 52.11% | 44.44% |
| **Exp C2: IEEE8023 COVID-19 vs No Finding** *(unseen pathogen)* | 496 (`478 / 18`) | 54.64% | 54.81% | 50.00% | 69.96% | 0.4834 | 0.9613 | — | — | — |
| **Exp D1: RSNA Lung Opacity vs Normal** | 400 (`200 / 200`) | **78.50%** | 87.50% | 69.50% | 80.28% | **0.8454** | 0.8586 | 76.50% | 89.50% | 63.50% |
| **Exp D2: RSNA Lung Opacity vs All Target=0** | 600 (`200 / 400`) | 64.33% | 87.50% | 52.75% | 62.06% | **0.7716** | 0.6442 | 61.17% | 89.50% | 47.00% |
| **Exp E1: CheXpert Frontal (`Pneumonia vs Absent`)** | 202 (`8 / 194`) | 47.52% | 75.00% | 46.39% | 10.17% | 0.6469 | 0.1455 | 44.06% | 75.00% | 42.78% |
| **Exp E2: CheXpert Clean (`Pneumonia vs No Finding`)** | 34 (`8 / 26`) | 70.59% | 75.00% | 69.23% | 54.55% | **0.7837** | 0.5900 | — | — | — |

### Cohort-Specific Domain Shift Observations
1. **RSNA Opacity vs Normal (`AUC = 0.8454`) & CheXpert Clean (`AUC = 0.7837`):** When non-pneumonia thoracic abnormalities are separated out, the Kermany-trained model retains meaningful rank transfer to adult radiographic opacities (`87.5%` sensitivity on RSNA Lung Opacity).
2. **Confounding by Non-Pneumonia Thoracic Pathologies:** Including non-pneumonia pathologies drops specificity sharply: NIH `Other_Pathology_NonPneumonia` (`1,434` scans with Effusion, Infiltration, Consolidation, etc.) triggers a **`66.81%` false-positive rate** at `tau=0.50`; RSNA `No Lung Opacity / Not Normal` triggers a **`64.00%` false-positive rate**.
3. **IEEE8023 Subgroup Probabilities (`@0.50` / `@0.35` flagged rate):** `COVID-19` (`n=478`, mean prob `0.5313`, `54.81% / 59.83%`), `Non-COVID Pneumonia` (`n=190`, mean prob `0.4706`, `46.84% / 52.11%`), `No Finding` (`n=18`, mean prob `0.5067`, `50.0% / 55.56%`), `Tuberculosis` (`n=11`, mean prob `0.5629`, `54.55% / 63.64%`). Heavy multi-institution scanner/ICU projection variance (including AP supine portable films vs pediatric Kermany frames) leaves `AUC ≈ 0.47–0.48` without domain adaptation.

---

## 3. Separate Optional Multi-Dataset Training Experiment (`multidataset`)

Kept strictly separate from Experiment A ([optional_multidataset.py](optional_multidataset.py), [results/optional_multidataset_experiment.json](results/optional_multidataset_experiment.json)):
- **Training Data:** `4,325` Kermany Train + `1,011` NIH Validation (`995 No Finding`, `16 Pneumonia`) = `5,336` total (`2,112 Normal`, `3,224 Pneumonia`), `8` epochs (`1,310.51s`, `ValAcc = 95.26%`, `ValAUC = 0.9876` on Kermany patient-grouped val).
- **Untouched Kermany Test (`n=624`):**
  - `@0.50`: `Acc = 86.22%`, `Sens = 98.21%`, `Spec = 66.24%`, `F1 = 89.91%`, `ROC-AUC = 0.9318`.
  - `@0.35`: `Acc = 84.13%`, `Sens = 99.23%`, `Spec = 58.97%`, `F1 = 88.66%`.
- **Untouched NIH Test Clean (`n=564`: `23 Pneumonia`, `541 No Finding`):**
  - `@0.50`: `Acc = 87.23%`, `Spec = 90.39%` (`489/541`), **`Sens = 13.04%` (`3/23` TP, `20` FN)**, `F1 = 7.69%`, `ROC-AUC = 0.6302`.
  - *Takeaway:* Adding 995 adult NIH `No Finding` scans sharply reduces adult false positives (`Spec 45.25% → 90.39%`) and slightly helps Kermany Test accuracy (`83.97% → 86.22%`), but because only `16` adult NIH Pneumonia positives were available in the training subset, adult Pneumonia recall collapsed to `13.04%` without adult-class balanced sampling.
