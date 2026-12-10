# Automated Pneumonia Detection from Chest Radiographs Using Deep CNNs with Batch-Normalized Spatial Regularization: A Reproducible Multi-Cohort, Calibration, and Domain-Generalization Study

**Repository:** [Pneumonia-Detection-Deep-CNN](https://github.com/sajeevnetworksolutions-lgtm/Pneumonia-Detection-Deep-CNN)  
**Artifact Scope:** Research Publication Manuscript (Experimental Cycles 1 & 2)  
**Verification Notice:** Every metric, parameter count, confidence interval, hypothesis test, and figure in this manuscript is derived directly from saved PyTorch checkpoints and empirical CSV/JSON evaluation artifacts in [`results/`](results/) and [`results/advanced/`](results/advanced/). This work is an academic research implementation and is **not** clinically validated or cleared as a diagnostic medical device.

---

## 1. Title

**Automated Pneumonia Detection from Chest Radiographs Using Deep CNNs with Batch-Normalized Spatial Regularization: A Reproducible Multi-Cohort, Calibration, and Domain-Generalization Study**

---

## 2. Abstract

Deep convolutional neural networks (CNNs) frequently report high in-distribution accuracy on curated pediatric chest X-ray (CXR) benchmarks while failing unexpectedly under cross-institutional domain shift, probability miscalibration, and radiographic shortcut exploitation. This study presents an end-to-end, reproducible experimental investigation grounded in a 4-tier batch-normalized spatial-regularized CNN architecture (`3,043,521` trainable parameters, `150×150` grayscale input) trained on pediatric radiographs from the Kermany dataset (`5,856` verified images after SHA-256 audit, correcting an internal arithmetic discrepancy of `5,863` in the original proposal) and evaluated across Cycle 1 architectural ablations and Cycle 2 transfer-learning and domain-generalization baselines (eight primary models total, plus an isolated multi-dataset control). Under strict SHA-256 deduplication (`30` intra-train duplicate groups removed) and zero-leakage patient-grouped validation (`n = 865`, `642` Pneumonia / `223` Normal), the faithful baseline `proposed` CNN achieved `95.03%` validation accuracy (`ROC-AUC = 0.9891`) and `83.97%` (`95% CI [81.09, 86.86]`) accuracy (`ROC-AUC = 0.9332 [0.9124, 0.9524]`, `F1 = 88.32%`) on the untouched Kermany Official Test set (`n = 624`), demonstrating high sensitivity (`96.92%` at threshold `0.50`; `97.69%` at triage threshold `0.35`) offset by low specificity (`62.39%` at `0.50`, disproportionately affecting `NORMAL2-*` scans at `56.36%` versus `IM-*` at `76.81%`). Zero-retraining external evaluation across four adult/mixed cohorts—NIH ChestX-ray14 (`n = 3,009`; `39` positives), RSNA Stage 2 (`n = 600`), IEEE8023 COVID-19 (`n = 697`), and CheXpert Official Validation (`n = 202`; `8` positives)—revealed substantial domain degradation for `proposed` (`NIH Clean AUC = 0.6491`, `IEEE8023 Non-COVID AUC = 0.4667`). Domain-shift profiling, outer-border zero-masking (`-0.1668` AUC drop for `proposed` vs. `-0.0029` for `resnet18_domgen`), and Grad-CAM attribution exposed outer-border and radiographic marker shortcuts (`R` laterality tag, collimation edges). Across eight unified models (`seed = 42`), an ImageNet-pretrained `resnet18_domgen` trained with domain-generalization CXR augmentations, label smoothing (`0.05`), and cosine annealing achieved the highest Kermany Test accuracy (`94.23% [92.31, 95.99]`; McNemar `χ² = 53.64`, `p = 2.41e-13` vs. `proposed`), lowest Test Expected Calibration Error (`0.0406` vs. `0.1135`), highest RSNA Clean discrimination (`AUC = 0.9323 [0.9059, 0.9552]`; `ΔAUC = +0.0868`, `p < 0.001`), and strongest compact perturbation robustness (`92.75%` mean accuracy across `12` conditions on `n = 100`), whereas `densenet121_tl` achieved the highest Kermany Test ROC-AUC (`0.9745 [0.9620, 0.9847]`) and `proposed` retained the fastest CPU latency (`31.094 ms` vs. `117.179 ms`). Across all models, NIH Clean `ΔAUC` improvements remained statistically non-significant (`p = 0.248` for `resnet18_domgen`), external low-prevalence calibration remained severely degraded, and peripheral lung contours preserved above-chance signal under central masking (`0.8386–0.9379` AUC). Consequently, all models remain non-validated research prototypes requiring multi-center adult prospective data and anatomical lung segmentation prior to any clinical translation.

---

## 3. Keywords

Chest Radiography; Pneumonia Detection; Convolutional Neural Networks; Batch Normalization; Spatial Dropout; Transfer Learning; Domain Generalization; Probability Calibration; Grad-CAM; Shortcut Learning; External Validation.

---

## 4. Introduction

Community-acquired and hospital-acquired pneumonia remain leading causes of pediatric and adult morbidity worldwide, with thoracic radiography serving as the standard first-line imaging modality alongside clinical assessment. Automated Computer-Aided Diagnosis (CAD) systems powered by deep convolutional neural networks (CNNs) have demonstrated strong performance on single-institution benchmark datasets `[1]`–`[5]`. However, translating a promising benchmark classifier from controlled retrospective splits to heterogeneous clinical imaging environments exposes four foundational failure modes that are frequently obscured in aggregate accuracy reports:

1. **Dataset Hygiene, Leakage, and Validation Granularity:** Public compilations such as the Kermany Pediatric Chest X-ray dataset `[1]` contain exact duplicate scans within the training directory, multi-scan patient series prefixes (`person*`, `IM-*`, `NORMAL2-IM-*`), severe class imbalance (`74.29%` pneumonia-positive in training vs. `62.50%` in testing), and an official validation folder comprising only `16` images (`8` Normal, `8` Pneumonia). Tuning learning-rate schedulers or checkpoint selection on `16` samples introduces quantized `6.25%` accuracy steps and unstable early stopping.
2. **Domain Shift Across Pediatric and Adult Cohorts:** Models trained exclusively on pediatric anteroposterior (AP) scans (`ages 1–5`) encounter markedly different patient habitus, aspect ratios, dynamic ranges, edge collimation, and disease comorbidities when applied to adult posteroanterior (PA), AP supine, or intensive-care radiographs such as NIH ChestX-ray14 `[3]`, RSNA Stage 2 `[6]`, CheXpert `[7]`, and IEEE8023 `[8]`. Furthermore, disease definitions diverge across sources: RSNA annotations denote bounding boxes of undifferentiated *lung opacity* rather than microbiologically confirmed pneumonia `[6]`, while COVID-19 pneumonia emerged after the 2018 Kermany cohort and requires segregated reporting `[8]`.
3. **Shortcut Learning and Anatomical Faithfulness:** As demonstrated by DeGrave et al. `[22]`, radiographic classifiers frequently exploit non-pulmonary spurious cues—including bright collimation margins, aspect ratios, radiographic laterality markers (`R` / `L`), and soft-tissue contrast—allowing high in-distribution ROC-AUC even when central lung parenchyma is occluded.
4. **Probability Miscalibration and Operating Thresholds:** Uncalibrated sigmoid outputs concentrate near `0.0` or `1.0`, inflating Expected Calibration Error (ECE) `[21]`, distorting sensitivity–specificity triage trade-offs (`0.50` vs. `0.35`), and failing catastrophically under external base-rate shifts (`2.48%` positive prevalence in NIH Clean vs. `62.50%` in Kermany Test).

In this study, we transition our full experimental repository into a strictly verified, two-cycle empirical benchmark. Cycle 1 establishes a faithful PyTorch 2.x reproduction of the baseline 4-tier batch-normalized spatial-regularized CNN (`proposed`), audits dataset integrity via SHA-256 hashing and patient grouping, performs five ablation and optional multi-dataset checks, and conducts zero-retraining external evaluation across four independent cohorts. Cycle 2 introduces diagnostic root-cause profiling (intensity, geometry, sub-cohort breakdown, and Grad-CAM border interventions) and benchmarks eight controlled scratch and ImageNet-pretrained architectures (`ResNet18`, `EfficientNet-B0`, `DenseNet121`) under domain-generalization augmentations, focal/label-smoothed losses, temperature-scaled calibration `[21]`, paired statistical significance testing, compact perturbation stress testing, and Grad-CAM saliency comparison `[20]`.

---

## 5. Related Work

**Chest Radiograph Datasets and Benchmarks.** Kermany et al. `[1]` released `5,856` pediatric chest radiographs from Guangzhou Women and Children's Medical Center, catalyzing lightweight binary classification research `[4]`, `[5]`. Wang et al. `[3]` introduced ChestX-ray8/ChestX-ray14 comprising hospital-scale adult frontal radiographs with 14 pathology labels extracted via natural language processing (NLP). Shih et al. `[6]` augmented a subset of NIH radiographs with thoracic radiologist bounding-box annotations of possible pneumonia for the RSNA Pneumonia Detection Challenge. Irvin et al. `[7]` released CheXpert with explicit uncertainty encoding (`-1`), while Johnson et al. `[9]` published MIMIC-CXR with paired free-text clinical reports under credentialed PhysioNet governance. During the 2020 pandemic, Cohen et al. `[8]` curated the open multi-institutional `ieee8023/covid-chestxray-dataset` spanning COVID-19, non-COVID viral/bacterial pneumonias, and control radiographs.

**CNN Regularization and Transfer Learning in CXR Analysis.** Batch Normalization (`BatchNorm`, Ioffe & Szegedy `[10]`) stabilizes internal feature distributions across convolutional layers, while feature-map channel dropping (`SpatialDropout2D`, Tompson et al. `[12]`; extending standard Dropout `[11]`) suppresses spatially correlated co-adaptation in early convolutional blocks. Lightweight bespoke architectures `[4]` achieve competitive benchmark accuracy on Kermany at low parameter counts (`~3.0M`), whereas deeper residual (`ResNet` `[13]`), densely connected (`DenseNet` `[14]`, notably CheXNet `[2]`), and compound-scaled (`EfficientNet` `[15]`) backbones leverage ImageNet feature reuse for broader structural representation. Loss engineering via Focal Loss `[16]` and Label Smoothing `[17]`, paired with adaptive optimization (`RMSprop` `[18]`, `AdamW` `[19]`) and cosine annealing `[19]`, addresses class imbalance and overconfidence.

**Explainability, Calibration, and Radiographic Shortcuts.** Selvaraju et al. `[20]` introduced Grad-CAM to project class-specific logit gradients onto final spatial feature maps. Guo et al. `[21]` demonstrated that modern neural classifiers exhibit severe overconfidence reversible via post-hoc single-parameter Temperature Scaling on held-out validation logits. Crucially, DeGrave et al. `[22]` showed that chest X-ray classifiers can achieve high apparent AUC on source datasets by exploiting hospital-specific borders, markers, and acquisition signatures—motivating direct border-masking and cross-institutional generalization tests in our experimental protocol.

---

## 6. Research Objectives and Contributions

### Objectives
1. **Faithful Implementation and Audit:** Faithfully implement the proposed `150×150×1` 4-tier batch-normalized spatial-regularized CNN in PyTorch 2.x (with a TensorFlow/Keras parity module), verify exact parameter counts and tensor shapes, and eliminate synthetic or hardcoded placeholder outputs present prior to Cycle 1.
2. **Leakage-Free Data Governance:** Audit Kermany, NIH ChestX-ray14, RSNA Stage 2, IEEE8023, and CheXpert datasets with SHA-256 deduplication, patient-series grouping, and strict untouched test and external validation separation.
3. **Diagnostic Root-Cause and Ablation Analysis:** Quantify validation-to-test gaps, `NORMAL2-*` versus `IM-*` sub-cohort divergence, and five Cycle 1 ablations (`no_bn`, `no_dropout`, `low_dropout`, `res_224`, and isolated `multidataset`).
4. **Domain Generalization and Multi-Architecture Evaluation:** Evaluate whether CXR-targeted domain-generalization augmentations, focal/label-smoothed losses, and ImageNet-pretrained backbones (`ResNet18`, `EfficientNet-B0`, `DenseNet121`) improve generalization, calibration, statistical significance, Grad-CAM localization, and perturbation robustness over the `proposed` baseline.

### Original Contributions vs. Pre-Existing Methods
To distinguish our contributions clearly from prior literature:
- **Pre-Existing Components Used:** Standard CNN/transfer-learning backbones (`ResNet18` `[13]`, `DenseNet121` `[14]`, `EfficientNet-B0` `[15]`), regularization/optimization primitives (`BatchNorm` `[10]`, `Dropout2d` `[12]`, `Focal Loss` `[16]`, `Label Smoothing` `[17]`, `RMSprop` `[18]`, `AdamW`/`CosineAnnealingLR` `[19]`), `Grad-CAM` `[20]`, `Temperature Scaling` `[21]`, and the five public datasets (`[1]`, `[3]`, `[6]`, `[7]`, `[8]`).
- **Original Engineering and Empirical Contributions of This Work:**
  1. **Reproducible End-to-End Pipeline and Audit Remediation (`train.py`, `evaluate.py`, `dataset_manager.py`, `app.py`):** Removal of legacy fabricated metrics, documentation of the synopsis `5,863` vs. `5,856` discrepancy and `padding='same'` tensor shape constraints, and enforcement of patient-grouped validation (`n = 865`) with untouched Kermany Official Test (`n = 624`).
  2. **Empirical Dissection of Kermany `NORMAL2-*` vs. `IM-*` Specificity Shift (`advanced_diagnostics.py`, `results/normal2_vs_im_diagnostics.csv`):** Quantifying a `20.45` percentage-point specificity gap in `proposed` (`76.81%` on `IM-*` vs. `56.36%` on `NORMAL2-*`) linked to lower mean luminance (`NORMAL2-*` vs. `IM-*`) and outer-border contrast shortcuts (`-0.1668` AUC under outer-15% zero-masking).
  3. **Targeted `DomGen` Radiographic Augmentation Pipeline (`advanced_experiments.py`):** Combining anisotropic scaling `[0.80, 1.20]` (bridging `1.40–1.45` Kermany vs. `1.00` NIH/RSNA aspect ratios), photometric brightness/contrast jitter, sensor blur/noise, and random edge/patch cutout—reducing outer-border masking AUC drop from `-0.1668` (`proposed`) to `-0.0870` (`scratch_domgen`) and `-0.0029` (`resnet18_domgen`).
  4. **Full 8-Model Statistical, Calibration, Shortcut, and Compact Perturbation Benchmark + CAD Research Prototype:** Unified evaluation with `1,000`-resample bootstrap 95% confidence intervals, McNemar paired tests, paired bootstrap `ΔAUC`, Temperature Scaling ECE analysis, and FastAPI/Grad-CAM web verification.

---

## 7. Dataset Description

### 7.1 Multi-Dataset Inventory and Governance

Five public chest radiograph cohorts were acquired, organized into CSV manifests ([`results/manifests/`](results/manifests/)), hashed by SHA-256 for duplicate/leakage detection ([`results/manifests/dataset_summary.json`](results/manifests/dataset_summary.json)), and assigned explicit binary evaluation mappings. A sixth dataset, **MIMIC-CXR v2.0** `[9]` (`377,110` ICU radiographs), was audited and excluded from automated download because it requires PhysioNet credentialing, CITI training certification, and a signed Data Use Agreement (DUA).

**Table 1: Multi-Dataset Inventory, Sources, Access Status, and Clinical Label Mapping Policy.**

| Dataset | Institution / Domain | License & Access | Total Acquired | Unique Patients | Role & Label Mapping Policy |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Kermany Pediatric CXR** `[1]` | Guangzhou Women & Children's Med. Ctr. (Pediatric AP, ages 1–5) | CC-BY-4.0 (Public, HF `hf-vision/chest-xray-pneumonia` / Kaggle) | `5,856` | `4,097` | **Primary Train/Val/Test.** `NORMAL (0)` vs. `PNEUMONIA (1)` (bacterial + viral). Train=`5,216` (`1,341`/`3,875`), Official Val=`16` (`8`/`8`), Test=`624` (`234`/`390`). |
| **NIH ChestX-ray14 Subset** `[3]` | NIH Clinical Center (Adult PA/AP) | CC0 / Public Domain (HF `Sohaibsoussi/NIH-Chest-X-ray-dataset-small`) | `3,009` | `2,260` | **Zero-Retraining Adult Validation.** Evaluated twice: **Clean** (`Pneumonia=39` vs. `No Finding=1,536`; `n=1,575`) and **All-Cohort** (`Pneumonia=39` vs. `All Non-Pneumonia=2,970`; `n=3,009`). |
| **RSNA Stage 2 (Sample)** `[6]` | RSNA / NIH Subset (Adult Frontal DICOM) | RSNA Research Terms (HF `Baldezo313/rsna-pneumonia-dataset`) | `600` | `600` | **Zero-Retraining Bounding-Box Opacity Validation.** `Target=1` (`Lung Opacity=200`) vs. `Normal=200` (**Clean**, `n=400`) and vs. `All Target=0` (`Normal=200` + `Not Normal/No Opacity=200`, `n=600`). |
| **IEEE8023 COVID-19** `[8]` | Multi-Institutional Open Collection (Adult/Mixed Frontal) | Per-record CC-BY / CC-BY-NC / MIT / Apache 2.0 (GitHub `ieee8023/covid-chestxray-dataset`) | `697` | `423` | **Zero-Retraining Pathogen-Segregated Validation.** Lateral, CT, and `todo`/unknown excluded. Segregated into **Non-COVID Pneumonia vs. No Finding** (`190` vs. `18`, `n=208`) and **COVID-19 vs. No Finding** (`478` vs. `18`, `n=496`); `11` Tuberculosis scans excluded from binary comparison. |
| **CheXpert Official Val** `[7]` | Stanford AIMI Center (Adult Frontal Clinical) | Stanford Research Use Agreement (HF `danjacobellis/chexpert`) | `202` | `200` | **Zero-Retraining Adult Validation.** `32` lateral scans excluded (`234 → 202`). Evaluated on **Absent** (`Pneumonia=8` vs. `Pneumonia-Absent=194`, `n=202`) and **Clean** (`Pneumonia=8` vs. `No Finding=26`, `n=34`). |
| **MIMIC-CXR v2.0** `[9]` | MIT LCP / BIDMC (ICU CXR) | PhysioNet Credentialed Health Data License 1.5.0 | `0` *(of `377,110`)* | `0` | **Blocked — Documented Only.** Not downloaded due to credentialed DUA requirement. |

### 7.2 Integrity Audit, Discrepancy Remediation, and Domain-Shift Profiles

Audit of the raw Kermany repository uncovered two structural issues omitted in the project synopsis:
- **Count Discrepancy:** Although the original synopsis text cites `5,863` images (`1,590` Normal in summary captions), the actual file tree sums to exactly **`5,856`** images (`5,216 + 16 + 624 = 5,856`; `1,583 Normal + 4,273 Pneumonia = 5,856`).
- **Duplicates, Leakage Protection, and `16`-Image Official Val:** SHA-256 hashing across all acquired files detected **`30` exact duplicate image groups exclusively within Kermany `train`**, with **`0` cross-split exact image leaks**, **`0` cross-dataset exact overlaps**, and **`0` patient-series ID overlaps** across `train`/`val`/`test` (preserving series prefixes `person*_bacteria_*`, `person*_virus_*`, `IM-*`, and `NORMAL2-IM-*`). Deduplicating `train` reduced training candidates from `5,216` to `5,190`, from which patient-grouped stratified splitting (`StratifiedGroupKFold`, `seed=42`) formed `train_dedup` (`n = 4,325`: `1,117 Normal`, `3,208 Pneumonia`) and `patient_grouped_val` (`n = 865`: `223 Normal`, `642 Pneumonia`), replacing the noisy `16`-image official `val` directory (`8/8`) for checkpoint selection while keeping the `624`-image Official Test set (`234 Normal`, `390 Pneumonia`) strictly untouched.

**Table 2: Radiographic Domain-Shift Profiles Measured Across Cohorts (`results/advanced/domain_shift_profiles.csv`).**

| Cohort (`Profiled_N`) | Total Images | Positives (%) | Median W×H (px) | Median Aspect (W/H) | Mean Intensity (±Std) | Outer-Border Mean | Center-Lung Mean | Center–Border Delta | Laplacian Variance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Kermany_Train` (`600`) | `5,216` | `74.29%` | `1304.0 × 896.0` | `1.405` | `0.4791 (±0.2213)` | `0.3671` | `0.5563` | `0.1892` | `1049.2` |
| `Kermany_Test` (`624`) | `624` | `62.50%` | `1265.0 × 870.5` | `1.452` | `0.4747 (±0.2255)` | `0.3638` | `0.5509` | `0.1871` | `1027.4` |
| `NIH_CXR14` (`600`) | `3,009` | `1.30%` | `1024.0 × 1024.0` | `1.000` | `0.4894 (±0.2292)` | `0.4288` | `0.5169` | `0.0881` | `842.1` |
| `IEEE8023_COVID19` (`697`) | `697` | `95.84%` | `1024.0 × 953.0` | `1.067` | `0.5357 (±0.2013)` | `0.5072` | `0.5402` | `0.0330` | `1085.0` |
| `RSNA_Stage2` (`600`) | `600` | `33.33%` | `1024.0 × 1024.0` | `1.000` | `0.5049 (±0.2344)` | `0.4397` | `0.5358` | `0.0962` | `823.1` |
| `CheXpert_Val` (`202`) | `202` | `3.96%` | `390.0 × 320.0` | `1.219` | `0.5062 (±0.2889)` | `0.4448` | `0.5271` | `0.0822` | `2237.9` |

Table 2 quantifies why naive models struggle across cohorts (`results/advanced/domain_shift_profiles.csv`): Kermany images are strongly landscape-elongated (`aspect = 1.405–1.452`) with a dark outer perimeter relative to the thoracic center (`Center–Border Delta = 0.1871–0.1892`), whereas NIH and RSNA are square (`1.000`) with half the border contrast (`0.0881–0.0962`), IEEE8023 exhibits flat contrast (`Delta = 0.0330`) and `P05 = 0.1671`, and CheXpert exhibits lower resolution (`390 × 320 px`) with high dynamic variance (`P95 = 0.9525`, Laplacian variance `2237.9`). Additionally, external pneumonia prevalence drops from `74.29%` in Kermany Train to `1.30%` in NIH (`2.48%` Clean) and `3.96%` in CheXpert Val, creating severe prior probability shift. Note also that the `697` IEEE8023 scans include `478` COVID-19 (`68.58%`) and `190` Non-COVID pneumonia (`27.26%`) (`95.84%` combined infectious opacity), which are segregated cleanly in Section 14 rather than conflated.

---

## 8. Proposed Methodology

Our experimental methodology proceeds in two disciplined cycles using a fixed random seed (`seed = 42`):

### 8.1 Preprocessing and Geometric Standardization (`data_pipeline.py`)
Every raw image (JPEG, PNG, or DICOM via `pydicom 3.0.2`) is converted to float32 grayscale via **ITU-R BT.601 luminance weighting**:
$$I_{\text{gray}}(x, y) = 0.299\,R(x, y) + 0.587\,G(x, y) + 0.114\,B(x, y)$$
Images are rescaled using bicubic interpolation (`cv2.INTER_CUBIC`) to `150 × 150 × 1` for the paper baseline (or `224 × 224` for high-resolution / transfer-learning models), explicitly clipped to `[0.0, 255.0]` prior to division by `255.0` to prevent bicubic ringing overshoot, yielding strict normalized inputs $\hat{X} \in [0.0, 1.0]$. Validation, test, and external sets receive zero geometric or photometric augmentation.

### 8.2 Standard vs. Domain-Generalization (`DomGen`) Augmentation
- **Cycle 1 & Standard CXR Augmentation (`apply_affine_augmentation`):** Applied online exclusively to training batches: random horizontal flip (`p = 0.50`), rotation (`[-20°, +20°]`), isotropic scaling (`[0.80, 1.20]`), and horizontal/vertical translation (`[-10%, +10%]` of image extent).
- **Cycle 2 Domain-Generalization CXR Augmentation (`apply_domgen_augmentation`):** Designed directly from Table 2 diagnostics: random horizontal flip (`p = 0.50`), rotation (`[-20°, +20°]`), **anisotropic** aspect-ratio scaling (`sx, sy ~ U(0.80, 1.20)`), translation (`[-10%, +10%]`), reflection-padded affine warping (`BORDER_REFLECT_101`), photometric contrast scaling (`U(0.75, 1.25)`) and brightness shifting (`U(-0.14, +0.14)`), probabilistic `3×3` Gaussian blur (`σ ~ U(0.3, 0.9)`, `25%`) or additive Gaussian sensor noise (`σ ~ U(0.01, 0.03)`, `25%`), and **random border/patch cutout** (`p = 0.55`: either masking `6%–16%` of one perimeter border edge or erasing a `10%–24%` interior patch) to penalize reliance on collimation edges and peripheral tags.

### 8.3 Loss Formulations and Class-Imbalance Weighting
To counter the `2.87:1` positive-to-negative imbalance in Kermany `train_dedup` (`3,208` Pneumonia vs. `1,117` Normal), inverse-frequency class weights are applied (`w_0 = 4325 / (2 × 1117) = 1.9360`, `w_1 = 4325 / (2 × 3208) = 0.6741`). Cycle 2 evaluates three objectives from pre-sigmoid logits `z` (`focal_label_smoothed_loss`):
- **Weighted BCE (`proposed`, `res_224`, `resnet18_tl`):** Standard weighted binary cross-entropy.
- **Class-Weighted Focal + Label Smoothing (`scratch_focal_ls`, `scratch_domgen`):** Binary label smoothing `ε = 0.05` (`y_s = y(1 - ε) + 0.5ε`) combined with focal modulation `(1 - p_t)^γ` (`γ = 1.5`) `[16]`, `[17]`.
- **Class-Weighted Label-Smoothed BCE (`resnet18_domgen`, `efficientnet_b0_tl`, `densenet121_tl`):** `γ = 0.0`, `ε = 0.05` to mitigate extreme probability saturation (`P > 0.99` / `P < 0.01`).

### 8.4 End-to-End CAD Application Integration (`app.py`, `report_generator.py`)
A complete research workstation built on FastAPI (`uvicorn`) integrates validated radiographic upload (`.jpg`, `.jpeg`, `.png`, `.dcm`), ITU-R BT.601 preprocessing, real PyTorch inference against `saved_models/pneumonia_cnn_best.pth`, interactive classification threshold adjustment (`0.50` default vs. `0.35` screening triage), genuine Conv Block 4 Grad-CAM rendering, PNG/JSON diagnostic report export, and real-time visualization of empirical metrics (`results/`). No hardcoded predictions or synthetic charts exist anywhere in the runtime application.

---

## 9. CNN Architecture

The baseline classifier (`PneumoniaCNN` in [`model_torch.py`](model_torch.py), with TensorFlow/Keras structural parity in [`model_keras.py`](model_keras.py)) implements a hierarchical 4-tier convolutional feature extractor followed by a regularized binary dense classifier (`Fig. 1`). Each convolutional tier applies a `3 × 3` convolution (`stride = 1`, `padding = 1` / `'same'`), Batch Normalization, ReLU activation, `2 × 2` Max Pooling (`stride = 2`), and 2D Spatial Dropout (`nn.Dropout2d` dropping entire channels `[12]`).

![Figure 1: Proposed 4-Tier Batch-Normalized Spatial-Regularized CNN Architecture](Architecture_Diagram.png)

*Fig. 1: End-to-end architecture diagram (`Architecture_Diagram.png`). Discrepancy note: Legacy Box 1 inside the original diagram image displays `5,863 Images` (`Normal: 1,590`), whereas direct disk and SHA-256 verification establishes `5,856` Kermany images (`Normal: 1,583`).*

### Layer-by-Layer Tensor Dimensions and Exact Parameter Audit (`150 × 150 × 1`)
Empirical tracing (`PneumoniaCNN.trace_tensor_dimensions()` and `get_parameter_summary()`) resolves an omission in the original synopsis table: `padding = 'same'` (`padding = 1`) is **mandatory** for `2×2` max pooling to produce the specified spatial progression `150 → 75 → 37 → 18 → 9` (`floor` division); unpadded `3×3` convolutions would instead collapse to `7 × 7` (`12,544` flattened features) and alter parameter count. In addition, canonical Ioffe & Szegedy `[10]` ordering (`Conv → BN → ReLU`) is used by default (`bn_before_relu=True`). Exact layer parameters are itemized in Table 3.

**Table 3: Layer-by-Layer Tensor Shapes and Exact Parameter Breakdown for the Proposed CNN (`150×150×1`).**

| Stage | Operation / Hyperparameters | Output Tensor Shape | Trainable Parameters | Non-Trainable BN Buffers |
| :--- | :--- | :---: | :---: | :---: |
| **Input** | Grayscale ITU-R BT.601 `[0, 1]` | `(B, 1, 150, 150)` | `0` | `0` |
| **Conv Block 1** | `Conv2d(1→32, 3×3, p=1) + BN + ReLU + MaxPool(2) + Dropout2d(0.20)` | `(B, 32, 75, 75)` | `384` | `64` |
| **Conv Block 2** | `Conv2d(32→64, 3×3, p=1) + BN + ReLU + MaxPool(2) + Dropout2d(0.20)` | `(B, 64, 37, 37)` | `18,624` | `128` |
| **Conv Block 3** | `Conv2d(64→128, 3×3, p=1) + BN + ReLU + MaxPool(2) + Dropout2d(0.25)` | `(B, 128, 18, 18)` | `74,112` | `256` |
| **Conv Block 4** | `Conv2d(128→256, 3×3, p=1) + BN + ReLU + MaxPool(2) + Dropout2d(0.30)` | `(B, 256, 9, 9)` | `295,680` | `512` |
| **Flatten** | `9 × 9 × 256` | `(B, 20,736)` | `0` | `0` |
| **Dense Head** | `Linear(20736→128) + BatchNorm1d(128) + ReLU + Dropout(0.40)` | `(B, 128)` | `2,654,592` | `256` |
| **Output** | `Linear(128→1) + Sigmoid` | `(B, 1)` | `129` | `0` |
| **Total (`150×150`)** | **Exact Measured Count** | — | **`3,043,521`** | **`1,216`** (`3,044,737` total) |

Table 3 accounts for `87.2%` of trainable parameters (`2,654,336` weights+biases in `fc1`) residing in the dense projection from the `9×9×256` flattened map (`20,736` features) to `128` hidden units—matching the synopsis estimate of `~3.04M` without artificial parameter editing. Scaling input resolution to `224×224` (`res_224` ablation) expands Conv Block 4 to `14×14×256 = 50,176` flattened features, increasing total trainable parameters to **`6,811,841`**.

---

## 10. Transfer Learning and Domain Generalization

Cycle 2 investigates whether transferring ImageNet visual priors (`TransferCXRNet` in [`advanced_experiments.py`](advanced_experiments.py)) and decoupling `DomGen` invariance augmentations overcomes the domain brittleness observed in scratch training. All transfer-learning backbones receive `224 × 224` bicubic grayscale tensors replicated across `3` channels and standardized by ImageNet channel statistics (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`), terminating in `Dropout(p = 0.35) → Linear(C, 1)` so `forward_logits()` supports identical Temperature Scaling and Grad-CAM hooks across architectures:

1. **ResNet18 (`resnet18_tl` & `resnet18_domgen`) `[13]`:** Residual `11,177,025`-parameter backbone (`C = 512`). Both variants unfreeze all backbone layers after a 1-epoch classifier warmup (`Epoch 1` trains `fc` at `5×` base LR; Epochs `2–5` fine-tune all `11.18M` weights). `resnet18_tl` uses standard affine CXR augmentations, Weighted BCE, and `ReduceLROnPlateau`; `resnet18_domgen` uses `DomGen` augmentations, `ε = 0.05` label smoothing, and `CosineAnnealingLR`.
2. **EfficientNet-B0 (`efficientnet_b0_tl`) `[15]`:** Compound-scaled `4,008,829`-parameter backbone (`C = 1,280`) trained with `DomGen`, `ε = 0.05` label smoothing, and `CosineAnnealingLR`. After Epoch 1 head warmup, `features.4–8` and `classifier` (`3,943,099` trainable parameters, `98.36%`) are unfrozen for Epochs `2–5`.
3. **DenseNet121 (`densenet121_tl`) `[14]`:** Densely connected `6,954,881`-parameter architecture inspired by CheXNet `[2]` (`C = 1,024`) trained with `DomGen`, `ε = 0.05` label smoothing, and `CosineAnnealingLR`. For CPU runtime tractability, Epoch 1 warms up `classifier` and Epochs `2–5` fine-tune upper semantic layers (`denseblock4`, `norm5`, `classifier`: `2,161,153` trainable parameters, `31.07%`).
4. **Controlled Scratch Baselines (`scratch_focal_ls`, `scratch_domgen`):** Retrain the exact `3,043,521`-parameter `150×150` CNN for 12 epochs (`RMSprop`, `CosineAnnealingLR`) with Focal+LS alone vs. Focal+LS+`DomGen`, isolating the causal benefit of loss smoothing and `DomGen` invariance independently of ImageNet pretraining.

---

## 11. Experimental Setup

All experiments were executed reproducibly with global seed `42` (`torch`, `numpy`, `random`) on a CPU host environment: **Python `3.11.2`**, **Windows 10 (`10.0.26300`)**, **8 logical CPUs** (`torch.set_num_threads(4)` in Cycle 2), **PyTorch `2.12.0+cpu`** (`cuda_available = False`), **NumPy `1.26.4`**, **OpenCV `4.9.0`**, **scikit-learn `1.9.1`**, and **pydicom `3.0.2`**. TensorFlow was absent from the environment; therefore `model_keras.py` is maintained and syntax-verified (`compile()` checked structurally) while all training and evaluation ran identically in PyTorch 2.x.

**Table 4: Training Regimes and Hyperparameter Configurations Across All Eleven Runs.**

| Experiment Key | Family & Pretrained | Input Size | Params (Total / Fine-Tuned) | Augment Mode | Loss Function | Optimizer & Base LR | Scheduler | Epochs (`Best Ep`) | Wall-Clock Train Time (s) |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- | :--- | :---: | :---: |
| `proposed` | Scratch 4-Tier CNN | `150` | `3,043,521 / 3,043,521` | `standard` | Weighted BCE | `RMSprop` (`1e-3`, `ρ=0.9`, `ε=1e-7`) | `ReduceLROnPlateau` (`0.5, p=2`) | `12` (`7`) | `32,520.53`* |
| `no_bn` | Ablation: No BatchNorm | `150` | `3,042,305 / 3,042,305` | `standard` | Weighted BCE | `RMSprop` (`1e-3`) | `ReduceLROnPlateau` (`0.5, p=2`) | `12` (`8`) | `2,689.45` |
| `no_dropout` | Ablation: Dropout `0.0` | `150` | `3,043,521 / 3,043,521` | `standard` | Weighted BCE | `RMSprop` (`1e-3`) | `ReduceLROnPlateau` (`0.5, p=2`) | `12` (`6`) | `1,543.62` |
| `low_dropout` | Ablation: `0.10–0.20` | `150` | `3,043,521 / 3,043,521` | `standard` | Weighted BCE | `RMSprop` (`1e-3`) | `ReduceLROnPlateau` (`0.5, p=2`) | `12` (`11`) | `1,455.87` |
| `res_224` | Ablation: `224×224` CNN | `224` | `6,811,841 / 6,811,841` | `standard` | Weighted BCE | `RMSprop` (`1e-3`) | `ReduceLROnPlateau` (`0.5, p=2`) | `12` (`7`) | `6,773.28` |
| `scratch_focal_ls` | Scratch 4-Tier CNN | `150` | `3,043,521 / 3,043,521` | `standard` | Focal (`γ=1.5`) + LS (`0.05`) | `RMSprop` (`1e-3`) | `CosineAnnealingLR` (`η_min=1e-5`) | `12` (`12`) | `9,776.79`* |
| `scratch_domgen` | Scratch 4-Tier CNN | `150` | `3,043,521 / 3,043,521` | `domgen` | Focal (`γ=1.5`) + LS (`0.05`) | `RMSprop` (`1e-3`) | `CosineAnnealingLR` (`η_min=1e-5`) | `12` (`10`) | `5,838.42` |
| `resnet18_tl` | Pretrained ResNet18 | `224` | `11,177,025 / 11,177,025` | `standard` | Weighted BCE | `AdamW` (`2e-4`, `wd=1e-4`) | `ReduceLROnPlateau` (`0.5, p=2`) | `5` (`3`) | `6,668.99` |
| `resnet18_domgen` | Pretrained ResNet18 | `224` | `11,177,025 / 11,177,025` | `domgen` | LS BCE (`ε=0.05`) | `AdamW` (`2e-4`, `wd=1e-4`) | `CosineAnnealingLR` (`η_min=1e-5`) | `5` (`5`) | `21,615.84`* |
| `efficientnet_b0_tl` | Pretrained EfficientNet-B0 | `224` | `4,008,829 / 3,943,099` | `domgen` | LS BCE (`ε=0.05`) | `AdamW` (`3e-4`, `wd=1e-4`) | `CosineAnnealingLR` (`η_min=1e-5`) | `5` (`3`) | `3,032.72` |
| `densenet121_tl` | Pretrained DenseNet121 | `224` | `6,954,881 / 2,161,153` | `domgen` | LS BCE (`ε=0.05`) | `AdamW` (`3e-4`, `wd=1e-4`) | `CosineAnnealingLR` (`η_min=1e-5`) | `5` (`3`) | `91,200.62`* |

*\*Wall-clock training times reflect shared Windows CPU execution including host sleep pauses on specific epochs (e.g., `proposed` Epochs 2–3, `densenet121_tl` Epoch 1). Controlled single-image inference latency is measured separately in steady state.*

An additional exploratory run, **`multidataset`** (`optional_multidataset.py`), augmented Kermany `train_dedup` with `1,011` NIH validation scans (`5,336` training scans total: `2,112` Normal, `3,224` Pneumonia) using the baseline `150×150` architecture (`8` epochs completed cleanly before budget stop, `best_epoch = 7`, `1,310.51 s`) while keeping all primary Cycle 1/Cycle 2 results strictly isolated.

---

## 12. Evaluation Metrics

All models are checkpointed strictly by **minimum patient-grouped Kermany validation loss** (`n = 865`), never tuned against Kermany Test (`n = 624`) or any external dataset. Evaluation reports:
- **Discrimination & Threshold Metrics (`0.50` standard and `0.35` triage threshold):** Accuracy, Precision, Sensitivity (Recall), Specificity (including Kermany `IM-*` vs. `NORMAL2-*` sub-cohort specificities), F1-score, Confusion Matrix counts (`TP`, `FP`, `TN`, `FN`), Area Under the ROC Curve (`ROC-AUC`), and Area Under the Precision-Recall Curve (`PR-AUC`).
- **Calibration Metrics:** `10`-bin Expected Calibration Error (`ECE`, L1 weighted bin absolute gap between confidence and empirical positive fraction), Brier Score, Negative Log-Likelihood (`NLL`), and single-parameter post-hoc **Temperature Scaling** (`T > 0` optimized exclusively on held-out Kermany validation logits via L-BFGS minimizing NLL) `[21]`.
- **Uncertainty & Hypothesis Testing:** Non-parametric **stratified bootstrap (`1,000` resamples, `seed = 42`)** for 95% confidence intervals on Accuracy and ROC-AUC, exact **McNemar continuity-corrected `χ²` test** (`n10` improved vs. `n01` regressed vs. `proposed` at `0.50`), and **paired bootstrap `ΔAUC`** vs. `proposed`.
- **Efficiency:** Mean CPU forward-pass latency (`ms/image`, `batch_size = 1`, `results/advanced/full_architecture_comparison.csv`, plus 100-run steady-state profiling `32.747 ms` mean / `31.860 ms` median / `38.181 ms` p95 for `proposed` in `results/latency_benchmark.json`).

---

## 13. Results and Comparative Analysis

### 13.1 Cycle 1 Baseline Convergence and Ablation Findings

During baseline training of `proposed`, weighted training BCE loss decreased monotonically from `0.3905` (Epoch 1) to `0.1631` (Epoch 12), while patient-grouped validation loss reached its minimum at **Epoch 7 (`0.1342`)** with validation accuracy `95.03%` and validation ROC-AUC `0.9891` (`max = 0.9918` at Epoch 12), triggering one `ReduceLROnPlateau` decay (`0.001 → 0.0005` at Epoch 11) (`Fig. 2`). Across the 12 epochs, the tiny `16`-image official validation folder oscillated sharply from `50.00%` to `93.75%`, confirming why larger patient-grouped validation (`n = 865`) was essential.

![Figure 2: Baseline Proposed CNN Training vs. Patient-Grouped Validation Loss](results/loss_curve.png)

*Fig. 2: Weighted BCE loss curve for `proposed` over 12 epochs (`best_epoch = 7`, `val_loss = 0.1342`). Source: [`results/loss_curve.png`](results/loss_curve.png).*

Evaluating `proposed` on the untouched Kermany Official Test set (`n = 624`) exposed a clear validation-to-test drop: `83.97%` accuracy, `96.92%` sensitivity (`378/390`), `62.39%` specificity (`146/234`; `88` false positives), `88.32%` F1-score, and `0.9332` ROC-AUC at `@0.50`. Subtype breakdown (`results/evaluation_kermany.json`) revealed strong recall on bacterial pneumonia (`98.35%`, `mean prob = 0.9549`, `n = 242`) and viral pneumonia (`94.59%`, `mean prob = 0.9250`, `n = 148`), while test Normal specificity bifurcated sharply between **`IM-*` (`76.81%`, `n = 69`)** and **`NORMAL2-*` (`56.36%`, `n = 165`)**, compounded by cohort enrichment of `NORMAL2-*` (`70.5%` of Test Normal vs. `55.5%` of Train Normal). Switching to the paper triage threshold `@0.35` raised overall sensitivity to `97.69%` (`381/390`, `9` FNs: viral recall `96.62%`) at the cost of lowering specificity to `54.70%` (`106` FPs; `81.57%` Acc). These empirically measured outcomes differ honestly from the legacy pre-audit proposal stubs (`94.8%` Acc, `96.0%` F1, `0.9642` AUC, `99.7%` sensitivity `@0.35`), which our code audit traced to non-experimental synthetic stubs removed prior to Cycle 1.

**Table 5: Cycle 1 Ablation Results on Kermany Official Test (`n = 624`) and Patient-Grouped Validation (`n = 865`).**

| Model Configuration | Input Size | Params | Best Ep | Val Acc / Val AUC | Test Acc `@0.50` | Sens / Spec `@0.50` | F1 `@0.50` | ROC-AUC / PR-AUC | Test `@0.35` (Acc / Sens / Spec) | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `proposed` *(Baseline)* | `150` | `3,043,521` | `7` | `95.03% / 0.9891` | `83.97%` | `96.92% / 62.39%` | `88.32%` | `0.9332 / 0.9526` | `81.57% / 97.69% / 54.70%` | `31.094` |
| `no_bn` | `150` | `3,042,305` | `8` | `89.60% / 0.9787` | `87.82%` | `90.51% / 83.33%` | `90.28%` | `0.9306 / 0.9491` | `88.30% / 94.36% / 78.21%` | **`28.998`** |
| `no_dropout` | `150` | `3,043,521` | `6` | **`96.65%`** `/ 0.9917` | `76.76%` | **`99.49%`** `/ 38.89%` | `84.26%` | `0.9458 / 0.9611` | `74.36% / 99.49% / 32.48%` | `30.666` |
| `low_dropout` | `150` | `3,043,521` | `11` | `93.87% /` **`0.9932`** | `87.34%` | `97.44% / 70.51%` | `90.58%` | `0.9497 / 0.9642` | `85.74% / 97.69% / 65.81%` | `31.017` |
| `res_224` | `224` | `6,811,841` | `7` | `90.87% / 0.9845` | **`90.38%`** | `94.62% /` **`83.33%`** | **`92.48%`** | **`0.9504 / 0.9647`** | **`88.62%`** `/ 97.44% /` **`73.93%`** | `71.484` |

![Figure 3: Cycle 1 Ablation Study Comparison on Kermany Test](results/ablation_comparison.png)

*Fig. 3: Cycle 1 ablation performance (`Accuracy`, `F1-Score`, `ROC-AUC × 100`) on Kermany Official Test (`n = 624`, `@0.50`). Source: [`results/ablation_comparison.png`](results/ablation_comparison.png).*

Cycle 1 ablations (`Table 5`, `Fig. 3`) reveal critical architectural trade-offs:
- Removing BatchNorm (`no_bn`) degrades validation accuracy (`95.03% → 89.60%`) and Test ROC-AUC (`0.9332 → 0.9306`) with weaker pneumonia sensitivity (`90.51%`), though threshold-`0.50` specificity increases (`83.33%`).
- Removing all dropout (`no_dropout`) produces severe validation memorization (`96.65%` Val Acc) and collapses Test specificity to **`38.89%`** (`76.76%` Acc), confirming that Spatial Dropout prevents extreme positive bias at test time.
- Halving dropout (`low_dropout`: `0.10–0.20`) and increasing input resolution to `224×224` (`res_224`) both raise Test discrimination (`0.9497` and `0.9504` ROC-AUC), with `res_224` boosting `@0.50` accuracy by `+6.41` percentage points (`83.97% → 90.38%`, F1 `92.48%`) at `2.24×` more parameters and `2.30×` CPU latency.
- Separately, the exploratory **`multidataset`** run (Kermany `train_dedup` + `1,011` NIH validation scans; `5,336` train scans) achieved `86.22%` Kermany Test Acc (`98.21%` Sens, `66.24%` Spec, `0.9318` AUC) and `87.23%` overall accuracy on untouched NIH test Clean (`n = 564`, `23` pos / `541` neg), yet collapsed on NIH sensitivity (`13.04%`, `3/23` TP; `0.6302` AUC) because NIH `No Finding` scans dominated the added negative pool (`~98.7%` negative).

### 13.2 Cycle 2 Eight-Architecture Unified Comparison

Table 6 and `Fig. 4`–`5` consolidate all eight architectures evaluated under the unified Cycle 2 protocol (`full_architecture_comparison.csv`).

**Table 6: Unified Eight-Architecture Performance Summary on Untouched Kermany Official Test (`n = 624`).**

| Model Key | Pretrained / Size | Params (M) | Kermany Acc `@0.50` `[95% CI]` | Sens / Spec `@0.50` (`IM` / `N2`) | F1 `@0.50` | Kermany ROC-AUC `[95% CI]` / PR-AUC | Kermany `@0.35` (Acc / Sens / Spec) | CPU Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `proposed` *(Baseline)* | Scratch `150` | `3.04` | `83.97%` `[81.09, 86.86]` | `96.92% / 62.39%` (`76.81 / 56.36`) | `88.32%` | `0.9332` `[0.9124, 0.9524]` `/ 0.9526` | `81.57% / 97.69% / 54.70%` | **`31.094`** |
| `res_224` *(Baseline)* | Scratch `224` | `6.81` | `90.38%` `[88.14, 92.63]` | `94.62% / 83.33%` (`89.86 / 80.61`) | `92.48%` | `0.9504` `[0.9320, 0.9676]` `/ 0.9647` | `88.62% / 97.44% / 73.93%` | `71.484` |
| `scratch_focal_ls` | Scratch `150` | `3.04` | `88.30%` `[85.74, 90.87]` | `96.41% / 74.79%` (`88.41 / 69.09`) | `91.15%` | `0.9490` `[0.9302, 0.9658]` `/ 0.9648` | `84.29% / 97.69% / 61.97%` | `31.598` |
| `scratch_domgen` | Scratch `150` | `3.04` | `91.19%` `[89.10, 93.43]` | `95.90% / 83.33%` (`95.65 / 78.18`) | `93.15%` | `0.9524` `[0.9343, 0.9685]` `/ 0.9656` | `86.54% / 98.46% / 66.67%` | `48.263` |
| `resnet18_tl` | Pretrained `224` | `11.18` | `90.71%` `[88.30, 92.95]` | `98.46% / 77.78%` (`88.41 / 73.33`) | `92.98%` | `0.9724` `[0.9596, 0.9825]` `/ 0.9830` | `89.90% / 98.46% / 75.64%` | `99.142` |
| **`resnet18_domgen`** | Pretrained `224` | `11.18` | **`94.23%`** `[92.31, 95.99]` | `98.46% /` **`87.18%`** (`97.10 / 83.03`) | **`95.52%`** | `0.9678` `[0.9499, 0.9817]` `/ 0.9745` | **`93.27%`** `/ 98.97% /` **`83.76%`** | `117.179` |
| `efficientnet_b0_tl` | Pretrained `224` | `4.01` | `89.10%` `[86.54, 91.67]` | **`98.72%`** `/ 73.08%` (`86.96 / 67.27`) | `91.89%` | `0.9608` `[0.9399, 0.9781]` `/ 0.9615` | `87.34% /` **`99.49%`** `/ 67.09%` | `78.410` |
| `densenet121_tl` | Pretrained `224` | `6.95` | `89.90%` `[87.50, 92.15]` | `98.46% / 75.64%` (`95.65 / 67.27`) | `92.42%` | **`0.9745`** `[0.9620, 0.9847]` `/`**`0.9838`** | `87.66% / 98.72% / 69.23%` | `169.983` |

![Figure 4: Eight-Architecture Unified Benchmark Comparison](results/advanced/architecture_comparison.png)

*Fig. 4: Unified 8-architecture comparison across Kermany Test Accuracy, Kermany Test ROC-AUC, RSNA Clean ROC-AUC, and NIH Clean ROC-AUC. Source: [`results/advanced/architecture_comparison.png`](results/advanced/architecture_comparison.png).*

![Figure 5: Kermany Official Test Confusion Matrices Across Seven Core Models](results/advanced/advanced_confusion_matrices.png)

*Fig. 5: Confusion matrices on the untouched Kermany Official Test set (`n = 624`, `@0.50`), showing `resnet18_domgen` reducing Normal false positives from `88` (`proposed`) to `30` (`204/234` Normal correct) while simultaneously cutting Pneumonia false negatives in half (`12 → 6`, `384/390` TP). Source: [`results/advanced/advanced_confusion_matrices.png`](results/advanced/advanced_confusion_matrices.png).*

Key Cycle 2 comparative findings on Kermany Official Test (`n = 624`):
- **Controlled `150×150` Gain (`scratch_domgen`):** Without changing architecture or adding pretraining, Focal+LS alone improves `proposed` from `83.97% → 88.30%` (`AUC 0.9332 → 0.9490`), and adding `DomGen` raises it further to **`91.19%` accuracy**, `83.33%` specificity (`95.65%` on `IM-*`, `78.18%` on `NORMAL2-*`), and `0.9524` AUC—outperforming the `2.24×`-larger `res_224` (`90.38%` Acc, `0.9504` AUC) at `150×150`.
- **Leading Decision Boundary vs. Ranking AUC:** **`resnet18_domgen`** achieves the highest overall accuracy (`94.23%` `@0.50`, `93.27%` `@0.35`), highest F1 (`95.52%`), highest overall and `NORMAL2-*` specificity (`87.18%`, `83.03%`), and only `6` false negatives (`98.46%` sensitivity `@0.50`; `98.97%` `@0.35`). Notably, **`densenet121_tl`** attains the highest threshold-independent ranking **`ROC-AUC = 0.9745`** (`PR-AUC = 0.9838`), and `resnet18_tl` attains `0.9724` ROC-AUC (`0.9830` PR-AUC), while **`efficientnet_b0_tl`** reaches maximum sensitivity (`98.72%` `@0.50`, `99.49%` `@0.35`, only `2` FNs) with lower specificity (`73.08%`). Thus, `resnet18_domgen` leads in operating-point accuracy, specificity–sensitivity balance, and calibration, though `densenet121_tl` slightly edges it on raw Kermany ROC-AUC (`0.9745` vs. `0.9678`) and `proposed` remains `3.77×` faster on CPU (`31.094 ms` vs. `117.179 ms`).

---

## 14. Cross-Dataset Generalization

All models trained strictly on Kermany were evaluated with **zero external retraining** across NIH ChestX-ray14 (`Clean n=1,575`, `All n=3,009`), RSNA Stage 2 (`Clean n=400`, `All n=600`), IEEE8023 (`Non-COVID n=208`, `COVID n=496`), and CheXpert Official Validation (`Absent n=202`, `Clean n=34`), summarized in `Table 7`.

**Table 7: Zero-Retraining External Generalization Across NIH, RSNA Stage 2, IEEE8023, and CheXpert (`95%` Bootstrap CIs).**

| Model Key | NIH Clean (`n=1,575`, `39` pos) Acc / Sens / Spec / AUC `[95% CI]` | NIH All (`n=3,009`) Acc / AUC | RSNA Clean (`n=400`, `200` pos) Acc / Sens / Spec / AUC `[95% CI]` | RSNA All (`n=600`) AUC | IEEE Non-COVID (`n=208`, `190` pos / `18` neg) Acc / AUC `[95% CI]` | IEEE COVID (`n=496`, `18` neg) AUC | CheXpert Absent (`n=202`, `8` pos) Acc / AUC `[95% CI]` | CheXpert Clean (`n=34`, `8` pos) Acc / AUC `[95% CI]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `proposed` | `46.10 / 79.49 / 45.25` / **`0.6491`** `[0.5707, 0.7232]` | `39.95 / 0.6059` | `78.50 / 87.50 / 69.50` / `0.8454` `[0.8020, 0.8817]` | `0.7716` | `47.12` / `0.4667` `[0.3163, 0.6319]` | `0.4834` | `47.52` / `0.6469` `[0.4540, 0.8455]` | `70.59` / `0.7837` `[0.5961, 0.9250]` |
| `res_224` | `53.40 / 71.79 / 52.93` / `0.6633` `[0.5975, 0.7284]` | **`47.36`** `/ 0.6213` | `78.75 / 83.00 / 74.50` / `0.8514` `[0.8114, 0.8886]` | `0.7904` | `39.90` / `0.4678` `[0.3210, 0.6157]` | `0.4966` | **`69.80`** `/ 0.6959` `[0.4915, 0.8920]` | `82.35` / `0.8365` `[0.6507, 0.9789]` |
| `scratch_focal_ls` | `51.30 / 74.36 / 50.72` / `0.6455` `[0.5785, 0.7146]` | `45.53 / 0.6049` | `80.00 / 85.00 / 75.00` / `0.8524` `[0.8135, 0.8887]` | `0.7837` | `43.27` / `0.4713` `[0.3245, 0.6279]` | `0.5031` | `62.38` / `0.6804` `[0.4706, 0.8876]` | `82.35` / `0.8125` `[0.6125, 0.9643]` |
| `scratch_domgen` | `47.24 / 76.92 / 46.48` / `0.6561` `[0.5815, 0.7264]` | `39.95 / 0.6069` | `81.25 / 91.00 / 71.50` / `0.8869` `[0.8511, 0.9187]` | `0.8106` | `52.88` / `0.4994` `[0.3554, 0.6432]` | `0.5593` | `49.01` / `0.7004` `[0.5255, 0.8756]` | `79.41` / `0.8798` `[0.7580, 0.9760]` |
| `resnet18_tl` | `40.25 /` **`94.87`** `/ 38.87` / `0.6574` `[0.5827, 0.7285]` | `33.37 / 0.6015` | `73.25 / 93.00 / 53.50` / `0.9106` `[0.8804, 0.9386]` | `0.8475` | `71.15` / `0.5383` `[0.3934, 0.6803]` | `0.5330` | `57.92` / `0.7577` `[0.5837, 0.9090]` | **`91.18`** `/ 0.9327` `[0.8095, 1.0000]` |
| **`resnet18_domgen`** | **`55.68`** `/ 79.49 /` **`55.08`** `/` **`0.6934`** `[0.6286, 0.7512]` | `45.46 /` **`0.6176`** | **`83.75`** `/ 92.50 /` **`75.00`** `/` **`0.9323`** `[0.9059, 0.9552]` | **`0.8580`** | `68.27` / `0.6371` `[0.4772, 0.7835]` | `0.7065` | `36.63` / `0.6927` `[0.5563, 0.8183]` | **`91.18`** `/` **`0.9808`** `[0.9249, 1.0000]` |
| `efficientnet_b0_tl` | `41.84 / 76.92 / 40.95` / `0.6428` `[0.5610, 0.7215]` | `33.20 / 0.5798` | `78.00 /` **`93.50`** `/ 62.50` / `0.9170` `[0.8896, 0.9438]` | `0.8412` | **`78.37`** `/` **`0.6696`** `[0.5322, 0.8008]` | `0.7096` | `27.23` / **`0.7803`** `[0.6125, 0.9149]` | `82.35` / **`0.9808`** `[0.9286, 1.0000]` |
| `densenet121_tl` | `46.29 / 76.92 / 45.51` / `0.6307` `[0.5512, 0.7006]` | `36.46 / 0.5578` | `81.75 /` **`93.50`** `/ 70.00` / `0.9282` `[0.9020, 0.9520]` | `0.8396` | `71.63` / `0.6535` `[0.5121, 0.7808]` | **`0.7379`** | `28.22` / `0.7397` `[0.5860, 0.8796]` | `85.29` / `0.9471` `[0.8620, 1.0000]` |

![Figure 6: Cross-Cohort ROC Curves Across Kermany, RSNA Clean, and NIH Clean](results/advanced/advanced_roc_curves.png)

*Fig. 6: Multi-architecture ROC curves on Kermany Official Test (`n = 624`), RSNA Clean (`n = 400`), and NIH Clean (`n = 1,575`). Source: [`results/advanced/advanced_roc_curves.png`](results/advanced/advanced_roc_curves.png).*

![Figure 7: Multi-Architecture Precision-Recall Curves on Kermany and RSNA Clean](results/advanced/advanced_pr_curves.png)

*Fig. 7: Precision-Recall curves and Average Precision (`AP`) scores on Kermany Official Test (`n = 624`) and RSNA Clean (`n = 400`). Source: [`results/advanced/advanced_pr_curves.png`](results/advanced/advanced_pr_curves.png).*

![Figure 8: Cycle 1 Cross-Dataset Generalization of the Baseline Proposed CNN](results/cross_dataset_comparison.png)

*Fig. 8: Baseline `proposed` CNN zero-retraining generalization across Kermany, NIH Clean, RSNA (`Opacity vs Normal`), and CheXpert (`Pneu vs Absent`). Source: [`results/cross_dataset_comparison.png`](results/cross_dataset_comparison.png).*

Four empirically grounded cross-cohort conclusions emerge from Table 7 and `Fig. 6`–`8`:
1. **RSNA Stage 2 (`Opacity vs. Normal`, `n = 400`):** `resnet18_domgen` improves zero-retraining discrimination substantially from `0.8454` (`proposed`) to **`0.9323 [0.9059, 0.9552]`** (`83.75%` Acc, `92.50%` Sens, `75.00%` Spec, `AP = 0.941`), followed closely by `densenet121_tl` (`0.9282`) and `efficientnet_b0_tl` (`0.9170`). When `200` `No Lung Opacity / Not Normal` abnormal controls are included (`RSNA All`, `n = 600`), AUC declines by `~0.06–0.09` across all models (`0.8580` for `resnet18_domgen`, `0.7716` for `proposed`), confirming that non-opacity adult abnormalities trigger elevated false positives relative to true normals.
2. **NIH ChestX-ray14 (`39` positives across `3,009` images):** Every tested model struggles on NIH (`Clean AUC = 0.6307–0.6934`, `All-Cohort AUC = 0.5578–0.6213`). While `resnet18_domgen` yields the highest Clean AUC (`0.6934 [0.6286, 0.7512]`) and Clean Acc (`55.68%`), `NIH Clean` positive sample scarcity (`n = 39`) yields wide overlapping confidence intervals and reflects both adult PA label noise (`Infiltration`/`Consolidation` comorbidities `[3]`) and pediatric-to-adult morphology mismatch.
3. **IEEE8023 Multi-Pathogen Cohort (`n = 208` Non-COVID; `n = 496` COVID):** Scratch models perform at near-chance (`AUC = 0.4667–0.4994` Non-COVID; `0.4834–0.5593` COVID), attributable to near-zero center-to-border intensity contrast (`Delta = 0.0330`) and AP-supine heterogeneity. Pretrained `DomGen` backbones recover substantial signal (`efficientnet_b0_tl` `0.6696` Non-COVID / `0.7096` COVID; `densenet121_tl` `0.6535` / `0.7379`; `resnet18_domgen` `0.6371` / `0.7065`), though small control count (`n = 18` `No Finding`) limits precision (`CI width ~ 0.27–0.31`).
4. **CheXpert Official Validation (`n = 8` positives):** Both `resnet18_domgen` and `efficientnet_b0_tl` reach `0.9808` Clean AUC (`n = 34`, `[0.9249, 1.0000]`), and `efficientnet_b0_tl` reaches `0.7803` Absent AUC (`n = 202`). However, because CheXpert Val contains **only `8` pneumonia positives**, single misclassifications shift sensitivity by `12.5%`, and `CheXpert Absent` accuracy drops to `27.23%–36.63%` for `DomGen` models at `0.50` due to frequent false alarms on non-pneumonia thoracic abnormalities (`Cardiomegaly`, `Edema`, `Pleural Effusion`). These small-N AUCs must **not** be over-interpreted as adult clinical generalization.

---

## 15. Calibration Analysis

### 15.1 In-Distribution Kermany Test Calibration and Temperature Scaling

**Table 8: Probability Calibration (`ECE`, `Brier`, `NLL`) Pre- and Post-Validation Temperature Scaling on Kermany Test (`n = 624`).**

| Model Key | Val ECE / Brier (Raw) | Fitted Val `T` | Test ECE (Raw → TS) | Test Brier (Raw → TS) | Test NLL (Raw → TS) | Test Sens / Spec `@0.35` (Raw → TS) | `% P ≥ 0.90` | `% P ≤ 0.10` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `proposed` | `0.0460 / 0.0396` | `0.8631` | `0.1135 → 0.1156` | `0.1184 → 0.1210` | `0.4173 → 0.4516` | `97.69 / 54.70 → 97.69 / 54.70` | `60.26%` | `11.86%` |
| `res_224` | `0.0887 / 0.0623` | `0.9290` | `0.0512 → 0.0489` | `0.0784 → 0.0779` | `0.2807 → 0.2827` | `97.44 / 73.93 → 97.44 / 75.64` | `48.56%` | `14.42%` |
| `scratch_focal_ls` | `0.1154 / 0.0558` | `0.5151` | `0.0835 → 0.0687` | `0.0899 → 0.0857` | `0.3067 → 0.3071` | `97.69 / 61.97 → 97.69 / 70.51` | `36.22%` | `3.85%` |
| `scratch_domgen` | `0.0995 / 0.0570` | `0.5534` | `0.0850 → 0.0642` | `0.0852 → 0.0760` | `0.2979 → 0.2924` | `98.46 / 66.67 → 97.69 / 74.36` | `41.03%` | `2.24%` |
| `resnet18_tl` | `0.0490 / 0.0397` | `1.7709` | `0.0759 → 0.0532` | `0.0763 → 0.0698` | `0.3076 → 0.2331` | `98.46 / 75.64 → 98.46 / 73.08` | `63.30%` | `25.64%` |
| **`resnet18_domgen`** | `0.0527 / 0.0307` | `0.8715` | **`0.0406`** `→` **`0.0428`** | **`0.0509`** `→` **`0.0508`** | **`0.1991`** `→` **`0.2054`** | `98.97 /` **`83.76`** `→ 98.72 /` **`84.62`** | `59.94%` | `23.88%` |
| `efficientnet_b0_tl` | `0.0322 / 0.0254` | `0.8511` | `0.1011 → 0.1012` | `0.0842 → 0.0859` | `0.3084 → 0.3337` | **`99.49`** `/ 67.09 →` **`99.23`** `/ 67.52` | `64.42%` | `16.03%` |
| `densenet121_tl` | `0.0383 / 0.0331` | `0.9346` | `0.0789 → 0.0793` | `0.0740 → 0.0746` | `0.2507 → 0.2560` | `98.72 / 69.23 → 98.72 / 69.66` | `60.26%` | `18.59%` |

*(Cycle 1 Phase 1 diagnostics in `phase1_diagnostics.json` also recorded `no_dropout` Test `ECE = 0.2198`, `Brier = 0.1890`, `NLL = 0.7510`, confirming that omitting dropout caused extreme miscalibration with `73.88%` of predictions $\ge 0.90$.)*

![Figure 9: Pre- and Post-Temperature-Scaling Reliability Diagrams on Kermany Test](results/advanced/advanced_reliability_diagrams.png)

*Fig. 9: 10-bin reliability diagrams on Kermany Official Test (`n = 624`) comparing raw sigmoid probabilities against validation-only Temperature Scaling (`T`). `resnet18_domgen` closely tracks the ideal diagonal (`ECE = 0.0406`, `NLL = 0.1991`), whereas `proposed` shows a systematic under-diagonal overconfidence plateau between confidence `0.30–0.60`. Source: [`results/advanced/advanced_reliability_diagrams.png`](results/advanced/advanced_reliability_diagrams.png).*

### 15.2 External Miscalibration Under Prior Shift

**Table 9: Baseline `proposed` CNN External Calibration Under Prevalence Shift (`results/advanced/external_calibration.csv`).**

| Cohort (`proposed` Evaluation) | `n` | Observed Positive % | Mean Predicted Prob | ECE (Raw → TS) | Brier (Raw → TS) | `% P ≥ 0.90` | `% P ≤ 0.10` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NIH_Clean` | `1,575` | `2.48%` | `0.5504` | `0.5256 → 0.5258` | `0.4556 → 0.4657` | `36.25%` | `26.41%` |
| `RSNA_Opacity_vs_Norm` | `400` | `50.00%` | `0.5914` | `0.1478 → 0.1543` | `0.1796 → 0.1826` | `46.00%` | `27.25%` |
| `CheXpert_Val` | `202` | `3.96%` | `0.5326` | `0.4930 → 0.4932` | `0.4519 → 0.4606` | `39.60%` | `31.68%` |
| `IEEE8023_NonCOVID` | `208` | `91.35%` | `0.4896` | `0.4829 → 0.5020` | `0.4350 → 0.4481` | `31.25%` | `31.73%` |

Table 8 and Table 9 demonstrate two essential calibration behaviors:
1. **`DomGen` + Label Smoothing Calibrates ResNet18 Without Hurting Separation:** `resnet18_domgen` achieves the lowest raw Test ECE (`0.0406`), Brier (`0.0509`), and NLL (`0.1991`), whereas `resnet18_tl` without label smoothing is overconfident on validation (`T = 1.7709`, reducing Test ECE `0.0759 → 0.0532` and NLL `0.3076 → 0.2331`). Meanwhile, `scratch_focal_ls` and `scratch_domgen` are slightly *under-confident* (`T = 0.5151`, `0.5534`) because focal loss + label smoothing dampens logits; applying validation `T` sharpens their Test ECE (`0.0850 → 0.0642`) and raises `@0.35` specificity (`66.67% → 74.36%`).
2. **External Prevalence Shift Invalidates Raw Probabilities:** Because `proposed` (and other Kermany models) inherit a high positive training prior (`74.29%` without effective prior re-weighting) and suffer domain shift, mean predicted probability on `NIH_Clean` is `0.5504` while true prevalence is `2.48%`, resulting in `ECE = 0.5256` (`36.25%` of predominantly normal adult NIH images receive `P ≥ 0.90`). Validation-only Temperature Scaling computed on Kermany cannot correct target-site base-rate shift (`0.5256 → 0.5258`). Therefore, predicted probabilities **cannot** be interpreted as calibrated clinical risk outside Kermany without site-specific prior/Platt recalibration.

---

## 16. Statistical Significance Analysis

Paired hypothesis testing against the Cycle 1 `proposed` baseline (`results/advanced/statistical_significance_tests.csv`, `1,000` bootstrap resamples, exact McNemar `χ²`) separates genuine statistical improvements from random sampling variance across external cohorts (`Table 10`).

**Table 10: Paired Statistical Significance Testing (`McNemar` & Bootstrap `ΔAUC`, `1,000` Resamples) Relative to `proposed`.**

| Model vs. `proposed` | Kermany McNemar `n10` / `n01` (`χ²`, `p`) | Kermany `ΔAUC` `[95% CI]` (`p`) | RSNA Clean `ΔAUC` `[95% CI]` (`p`) | NIH Clean `ΔAUC` `[95% CI]` (`p`) | IEEE Non-COVID `ΔAUC` (`p`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `res_224` | `54 / 14` (`22.37`, `2.25e-06`) | `+0.0172` `[+0.0043, +0.0322]` (`0.012`) | `+0.0060` `[-0.0116, +0.0249]` (`0.498`) | `+0.0142` `[-0.0326, +0.0676]` (`0.582`) | `+0.0012` (`0.972`) |
| `scratch_focal_ls` | `36 / 9` (`15.02`, `1.06e-04`) | `+0.0159` `[+0.0047, +0.0294]` (`0.010`) | `+0.0070` `[-0.0120, +0.0280]` (`0.438`) | `-0.0036` `[-0.0452, +0.0378]` (`0.882`) | `+0.0047` (`0.818`) |
| `scratch_domgen` | `55 / 10` (`29.78`, `4.83e-08`) | `+0.0192` `[+0.0056, +0.0345]` (`0.010`) | `+0.0415` `[+0.0248, +0.0606]` (`<0.001`) | `+0.0070` `[-0.0467, +0.0527]` (`0.730`) | `+0.0327` (`0.338`) |
| `resnet18_tl` | `60 / 18` (`21.55`, `3.44e-06`) | `+0.0392` `[+0.0231, +0.0567]` (`<0.001`) | `+0.0651` `[+0.0275, +0.1050]` (`<0.001`) | `+0.0083` `[-0.0765, +0.0880]` (`0.806`) | `+0.0716` (`0.278`) |
| **`resnet18_domgen`** | **`69 / 5`** (**`53.64`**, **`2.41e-13`**) | `+0.0346` `[+0.0189, +0.0517]` (`<0.001`) | **`+0.0868`** `[+0.0532, +0.1249]` (`<0.001`) | **`+0.0443`** `[-0.0355, +0.1128]` (**`0.248` NS**) | `+0.1705` (`0.014`) |
| `efficientnet_b0_tl` | `48 / 16` (`15.02`, `1.07e-04`) | `+0.0276` `[+0.0069, +0.0477]` (`0.014`) | `+0.0716` `[+0.0353, +0.1116]` (`<0.001`) | `-0.0063` `[-0.0870, +0.0756]` (`0.884`) | **`+0.2029`** (`<0.001`) |
| `densenet121_tl` | `58 / 21` (`16.41`, `5.11e-05`) | **`+0.0414`** `[+0.0267, +0.0572]` (`<0.001`) | `+0.0828` `[+0.0468, +0.1226]` (`<0.001`) | `-0.0184` `[-0.1062, +0.0638]` (`0.672`) | `+0.1868` (`<0.001`) |

Table 10 proves three statistical facts:
1. **Highly Significant Kermany Improvements:** Every variant significantly improves Kermany Test classification accuracy over `proposed` (`McNemar p ≤ 1.07e-04`), with **`resnet18_domgen` showing the largest discordant improvement (`69` cases corrected vs. only `5` regressed, `χ² = 53.64`, `p = 2.41e-13`)**, alongside significant ROC-AUC gains for all 7 competitors (`p ≤ 0.014`). Notice that for `scratch_domgen` vs. `scratch_focal_ls`, adding `DomGen` unlocks statistically significant RSNA Clean transfer (`+0.0415`, `p < 0.001`), whereas Focal+LS alone does not (`+0.0070`, `p = 0.438`).
2. **Significant Adult Opacity and Non-COVID Improvements:** All three pretrained `DomGen` models significantly outperform `proposed` on `RSNA Clean` (`p < 0.001`) and `IEEE8023 Non-COVID` (`resnet18_domgen p = 0.014`; `efficientnet_b0_tl` & `densenet121_tl p < 0.001`).
3. **Non-Significant NIH Clean Differences (`NS`):** On `NIH Clean` (`n = 1,575`, only `39` positives), **zero models achieve statistically significant `ΔAUC` over `proposed`** (`p = 0.248` to `0.884`). Even the largest nominal point gain (`+0.0443` for `resnet18_domgen`) spans `[-0.0355, +0.1128]`, requiring us to state explicitly that NIH performance differences are statistically inconclusive under current sample size.

---

## 17. Robustness Evaluation

To quantify operational stability within CPU runtime budgets, six core models were evaluated (`advanced_robustness.py`) across **`12` total conditions** (`1` Clean Baseline + `11` simulated perturbations covering illumination, contrast, `64px` resolution loss, Gaussian noise `σ=0.05`, JPEG compression `Q=20`, `85%` center crop, `10%` off-center edge shift, gamma `1.35` + offset, and CLAHE standardization). As transparently disclosed, this stress test operated on a **compact `n = 100` stratified Kermany Official Test subset (`50` Normal, `50` Pneumonia, pre-scaled to `320px`)** rather than all `624` full-resolution scans. Exact aggregates (`Fig. 10`, `Table 11`) are computed directly from [`results/advanced/robustness_results.csv`](results/advanced/robustness_results.csv).

**Table 11: Perturbation Robustness Aggregate Comparison (`n = 100` Stratified Kermany Test, 12 Conditions).**

| Model Key (`n=100` Subset) | Clean Acc / AUC | Mean Acc (All 12) | Mean Acc (11 Perturb.) | Worst-Case Perturbed Acc (Condition) | Worst Acc Delta | Mean AUC (11 Perturb.) | Min Perturbed AUC (Condition) | Worst AUC Delta |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :--- | :---: |
| `proposed` | `87.00% / 0.9452` | `82.00%` | `81.55%` | `71.00%` (`Off-Center Edge Crop 10%`) | `-16.00%` | `0.9341` | `0.8936` (`Center Crop 85% FOV`) | `-0.0516` |
| `res_224` | `93.00% / 0.9600` | `85.58%` | `84.91%` | `66.00%` (`Low Resolution 64px`) | `-27.00%` | `0.9505` | `0.9240` (`Gaussian Noise 0.05`) | `-0.0360` |
| `scratch_domgen` | `91.00% / 0.9596` | `88.83%` | `88.64%` | `80.00%` (`Center Crop 85% FOV`) | `-11.00%` | `0.9570` | `0.9428` (`Center Crop 85% FOV`) | `-0.0168` |
| **`resnet18_domgen`** | **`94.00%`** `/ 0.9560` | **`92.75%`** | **`92.64%`** | **`86.00%`** (`Center Crop 85% FOV`) | **`-8.00%`** | **`0.9599`** | **`0.9464`** (`Acquisition CLAHE`) | **`-0.0096`** |
| `efficientnet_b0_tl` | `83.00% / 0.9520` | `81.92%` | `81.82%` | `68.00%` (`Center Crop 85% FOV`) | `-15.00%` | `0.9372` | `0.8784` (`Center Crop 85% FOV`) | `-0.0736` |
| `densenet121_tl` | `86.00% / 0.9532` | `85.08%` | `85.00%` | `74.00%` (`Center Crop 85% FOV`) | `-12.00%` | `0.9520` | `0.9220` (`Low Resolution 64px`) | `-0.0312` |

![Figure 10: Perturbation Robustness Heatmap on 100-Image Kermany Test Subset](results/advanced/robustness_heatmap.png)

*Fig. 10: Perturbation robustness matrix (`Accuracy @0.50` and `ROC-AUC`) across clean baseline and `11` imaging corruptions (`n = 100` stratified Kermany Test). Source: [`results/advanced/robustness_heatmap.png`](results/advanced/robustness_heatmap.png).*

`resnet18_domgen` exhibits superior invariance across perturbations (`92.75%` 12-condition mean accuracy, `92.64%` perturbed mean accuracy, minimum perturbed accuracy `86.00%`, and worst AUC drop `-0.0096`). Notably, `res_224` trained without blur/noise augmentations collapses by `-27.00%` accuracy under `64px` low-resolution degradation (`93.00% → 66.00%`, specificity dropping from `88.0%` to `32.0%`), whereas `scratch_domgen` (`-1.00%`, `91.0% → 90.0%`) and `resnet18_domgen` (`-5.00%`, `94.0% → 89.0%`) preserve stability. Across all six architectures, **`Center Crop (85% FOV)`** causes the sharpest degradation (`-8.0%` to `-15.0%` accuracy), corroborating that removing peripheral framing alters thoracic decision boundaries.

---

## 18. Grad-CAM Explainability

### 18.1 Shortcut Masking Probe (`n = 624` Full Kermany Test)

Genuine Conv Block 4 Grad-CAM (`explainability.py`, `18×18` pre-pool activation map `model.block4.relu` against raw pre-sigmoid logits) and deep target-layer hooks (`layer4[-1]`, `features[-1]`, `denseblock4` producing `7×7` maps in `224×224` transfer models) were paired with whole-test masking interventions (`shortcut_masking_all_models.csv`, `lung_mask_interventions.csv`, `Table 12`, `Fig. 11`).

**Table 12: Outer-Border vs. Central-Lung Masking Sensitivity and Grad-CAM Central Mass (`n = 624`).**

| Model Key | Full AUC | Outer-15% Border Masked (Center 70% Kept) Acc / Spec / AUC | AUC Drop (`Full − NoBorder`) | Central-60% Lung Box Masked (Only Border Kept) Acc / AUC | Grad-CAM Grid (`Uniform Base`) | TP Central Mass Frac |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `proposed` | `0.9332` | `67.79% / 22.22% / 0.7664` | **`0.1668`** | `48.40% / 0.8386` | `18×18` (`0.5216`) | `0.4455` |
| `res_224` | `0.9504` | `75.48% / 77.78% / 0.8460` | `0.1044` | `79.17% / 0.8961` | `28×28` (`0.4605`) | `0.4326` |
| `scratch_focal_ls` | `0.9490` | `60.58% / 85.04% / 0.7373` | **`0.2117`** | `58.65% / 0.8921` | `18×18` (`0.5216`) | `0.4982` |
| `scratch_domgen` | `0.9524` | `69.55% / 21.37% / 0.8654` | `0.0870` | `43.91% / 0.8858` | `18×18` (`0.5216`) | `0.5090` |
| `resnet18_tl` | `0.9724` | `73.24% / 28.63% / 0.9604` | `0.0120` | `67.47% / 0.9347` | `7×7` (`0.3265`) | **`0.3631`** |
| **`resnet18_domgen`** | `0.9678` | `89.42% / 73.08% / 0.9649` | **`0.0029`** | `79.97% / 0.8961` | `7×7` (`0.3265`) | **`0.3589`** |
| `efficientnet_b0_tl` | `0.9608` | **`89.74%`** `/ 73.93% /` **`0.9680`** | **`-0.0072`** | `81.89% / 0.9311` | `7×7` (`0.3265`) | `0.3336` |
| `densenet121_tl` | `0.9745` | `79.49% / 47.01% / 0.9354` | `0.0391` | `84.13% / 0.9379` | `7×7` (`0.3265`) | `0.4352` |

![Figure 11: Shortcut & Border-Masking Sensitivity Across Eight Architectures](results/advanced/shortcut_masking_comparison.png)

*Fig. 11: Full-image ROC-AUC compared against Outer-15% Border Zero-Masking and Central-60% Lung Box Zero-Masking (`n = 624`). Source: [`results/advanced/shortcut_masking_comparison.png`](results/advanced/shortcut_masking_comparison.png).*

Masking interventions expose a nuanced picture that prevents naive causal claims:
- **Outer-Border Reliance Dropped Sharply Under `DomGen` + Pretraining:** Zeroing the outer `15%` perimeter drops `proposed` AUC by `-0.1668` (`0.9332 → 0.7664`, specificity collapsing from `62.39%` to `22.22%`, raising mean predicted probability from `0.7373 → 0.8427`) and `scratch_focal_ls` by `-0.2117`. `DomGen` halves the scratch drop (`-0.0870` for `scratch_domgen`), while `resnet18_domgen` (`-0.0029`, `89.42%` Acc) and `efficientnet_b0_tl` (`-0.0072`, slight gain `0.9608 → 0.9680`) retain virtually identical ranking AUC when outer image borders are blackened.
- **Persistent Central-Mask Signal (Why Masking Alone Is Not Clinical Validation):** Conversely, when the central `60%` rectangle is zero-masked (`Only Border Kept`), all models retain surprisingly high ranking AUC (`0.8386–0.9379`), including `0.8961` for `resnet18_domgen` and `0.9379` for `densenet121_tl`. Visual anatomy inspection confirms why: pediatric AP thoracic ribcages, costophrenic angles, and lateral lower-lobe consolidations extend beyond the central `60%` crop into the unmasked outer `20%` ring, alongside residual collimation geometry. Therefore, border-mask resilience proves reduced sensitivity to extreme edge cutouts—not total elimination of non-parenchymal cues.

### 18.2 Case-Level FP/FN Audit and Comparative Grad-CAM Visuals (`Fig. 12`)

Auditing the top 15 false positives and all 12 false negatives of `proposed` (`results/advanced/top_fp_fn_audit.csv`, `phase1_diagnostics.json`) revealed that across `88` FPs, `mean prob_only_border` was `0.0544` vs. `0.2150` across `378` TPs, while individual edge-case FPs reached extreme border-only probabilities:
- **`IM-0022-0001.jpeg` (`Normal`, `1300×617`, `aspect=2.11`):** `proposed` assigns `P = 0.9994`, retaining **`P = 0.9950` even when the entire central 60% lungs are masked out** (`prob_only_border = 0.9950`), with Grad-CAM peak localized directly on the bright left **`R` radiographic laterality marker** and top/bottom collimation bands (`Fig. 12`, bottom row). Notably, `resnet18_domgen` also misclassifies this severely cropped normal image (`P = 0.9663`), proving shared vulnerability on atypical collimation extremes.
- **`NORMAL2-IM-0285-0001.jpeg` (`Normal`, `1456×839`):** `proposed` assigns `P = 0.9992` (`prob_only_border = 0.8272`), whereas **`resnet18_domgen` recovers the True Negative (`P = 0.0750`)** (`Fig. 12`, middle row).
- **`person139_bacteria_664.jpeg` (`Bacterial Pneumonia`, `976×664`):** `proposed` (`P = 1.0000`) activates heavily along bilateral outer axilla/soft-tissue boundaries, whereas `resnet18_domgen` (`P = 0.9791`) concentrates saliency over the lower-left pulmonary region (`Fig. 12`, top row).

![Figure 12: Comparative Grad-CAM Saliency on TP, Divergent FP->TN Recovery, and Shared Shortcut FP](results/advanced/gradcam_proposed_vs_resnet18_domgen.png)

*Fig. 12: Comparative Grad-CAM (`turbo` colormap, `α = 0.48`) between `proposed` (`18×18` Conv Block 4) and `resnet18_domgen` (`7×7` `layer4[-1]`) across (Top) Bacterial TP `person139_bacteria_664.jpeg`, (Middle) `NORMAL2-IM-0285-0001.jpeg` where `resnet18_domgen` suppresses a border-driven false positive (`0.9992 → 0.0750`), and (Bottom) shared shortcut failure `IM-0022-0001.jpeg` (`0.9994` vs. `0.9663`) dominated by the bright `R` tag and tight `2.11:1` cropping.*

---

## 19. Discussion

Bringing Cycle 1 and Cycle 2 together answers the central scientific question of this repository: **Why does a faithful `150×150` scratch CNN that reaches `95.03%` patient-grouped validation accuracy (`0.9891` AUC) drop to `83.97%` on Kermany Official Test and near-chance (`0.4667–0.6491` AUC) on external adult cohorts—and how much does domain-generalized transfer learning genuinely fix?**

First, **the validation-to-test gap in `proposed` stems from cohort distribution shift combined with border/luminance sensitivity, not data leakage.** Exact SHA-256 deduplication and patient-series grouping established `0` leaks. Instead, `NORMAL2-*` test scans—which are darker on average and comprise `70.5%` of Test Normal compared to `55.5%` in Train Normal—exhibited `56.36%` specificity vs. `76.81%` on `IM-*`. Applying CLAHE contrast standardization at inference alone raised `proposed` Kermany Test specificity from `62.39% → 76.92%` (`+14.53` percentage points, sensitivity `87.69%`, accuracy `83.65%`, `lung_mask_interventions.csv`), confirming sensitivity to acquisition brightness/contrast.

Second, **`DomGen` augmentations and ImageNet pretraining act synergistically.** Adding `Focal + LS + DomGen` to the exact `3.04M`-parameter `150×150` architecture (`scratch_domgen`) raises Kermany Test accuracy by `+7.22` points (`83.97% → 91.19%`), lifts RSNA Clean AUC (`0.8454 → 0.8869`, `p < 0.001`), halves outer-border AUC drop (`-0.1668 → -0.0870`), and lifts 12-condition perturbation accuracy (`82.00% → 88.83%`). Pairing `DomGen` + `ε = 0.05` label smoothing with full-backbone ResNet18 fine-tuning (`resnet18_domgen`) delivers the most balanced research model overall: highest Kermany Test accuracy (`94.23%`), highest F1 (`95.52%`), highest specificity (`87.18%`; `NORMAL2-* 83.03%`, `IM-* 97.10%`), best raw probability calibration (`ECE = 0.0406`), strongest `RSNA Clean` (`0.9323`), lowest outer-border sensitivity (`-0.0029` AUC drop), and highest compact perturbation stability (`92.75%` Acc). Crucially, **`resnet18_domgen` is not universally dominant on every single axis**: `densenet121_tl` attains higher raw Kermany ROC-AUC (`0.9745` vs. `0.9678`), `efficientnet_b0_tl` reaches higher `@0.35` sensitivity (`99.49%` vs. `98.97%`) and IEEE8023 Non-COVID accuracy (`78.37%` vs. `68.27%`), and `proposed` (`31.094 ms`) and `scratch_domgen` (`48.263 ms`) run `2.4–3.8×` faster on CPU than `resnet18_domgen` (`117.179 ms`).

Third, **pediatric-to-adult pathology generalization remains fundamentally bounded by single-center training data.** Even the strongest transfer model cannot reliably separate adult NIH pneumonia (`AUC = 0.6934`, statistically indistinguishable from `proposed` at `p = 0.248`) or avoid flagging non-pneumonia adult thoracic findings in RSNA (`RSNA All` `0.8580`) and CheXpert (`Absent` Acc `36.63%`) as pneumonia-like opacities. Naively mixing `1,011` NIH scans into scratch training (`multidataset`) worsened NIH sensitivity (`13.04%`) due to `~98.7%` negative dominance, demonstrating that true multi-center generalization requires **class-balanced multi-institutional adult+pediatric cohorts**, **explicit uncertainty/comorbidity labels**, and **site-aware calibration**.

---

## 20. Limitations

1. **No Clinical Validation or Regulatory Readiness:** Neither `proposed` nor `resnet18_domgen` has undergone prospective reader studies, radiologist concordance testing, or regulatory evaluation; all predictions, thresholds (`0.50` / `0.35`), and Grad-CAM maps are strictly non-clinical research outputs.
2. **Small Positive / Control Counts in External Adult Cohorts:** NIH ChestX-ray14 subset contains only `39` pneumonia positives (`1.30%` prevalence), CheXpert Official Validation contains only `8` frontal pneumonia positives (`3.96%`), and IEEE8023 contains only `18` `No Finding` controls (`2.58%` of frontal scans). Corresponding external CIs are wide (`CheXpert Clean AUC [0.9249, 1.0000]`; `IEEE8023 Non-COVID [0.4772, 0.7835]`) and NIH `ΔAUC` comparisons are statistically underpowered (`p ≥ 0.248`).
3. **Credential-Restricted Benchmark Inaccessibility:** MIMIC-CXR v2.0 (`377,110` scans) remains inaccessible without PhysioNet credentialing and signed DUA governance.
4. **Compact Perturbation Subset (`n = 100`):** To respect CPU runtime limits, `advanced_robustness.py` evaluated `6` of the `8` models (`excluding no-domgen resnet18_tl and scratch_focal_ls`) on a pre-scaled `320px`, `100`-image stratified Kermany Test subset rather than full-resolution `n = 624`.
5. **CPU Hardware Constraints and Partial Layer Fine-Tuning:** All training ran on CPU (`PyTorch 2.12.0+cpu`, no CUDA GPU, no TensorFlow runtime). Pretrained models trained for `5` epochs (`1` head warmup + `4` fine-tune), with `efficientnet_b0_tl` freezing `features.0–3` (`98.4%` trainable) and `densenet121_tl` freezing `denseblock1–3` (`31.1%` trainable), meaning fully unfrozen `DenseNet121` performance remains untested.
6. **Rectangular Masking vs. Anatomical Lung Segmentation:** Zero-masking central `60%` and outer `15%` bounding boxes approximates torso/border separation (`Only-Border AUC 0.8386–0.9379`), but true anatomical causality verification requires validated U-Net lung-field segmentation masks.

---

## 21. Conclusion and Future Work

This work delivered a completely verified, zero-fabrication reproduction and two-cycle empirical expansion of batch-normalized spatial-regularized CNN pneumonia detection. By auditing dataset integrity (reconciling the `5,863` vs. `5,856` Kermany count and isolating `30` intra-train SHA-256 duplicates), profiling radiographic domain shifts, and systematically comparing `proposed` (`150×150` scratch baseline, `3.04M` params, `31.094 ms` CPU) against seven scratch ablations, loss modifications, and ImageNet-pretrained architectures across five public datasets, we demonstrated empirically that:
1. Within the exact `150×150` scratch CNN budget, pairing focal label smoothing (`γ=1.5, ε=0.05`) with CXR domain-generalization augmentations (`scratch_domgen`) lifts Kermany Official Test accuracy from `83.97%` to `91.19%` (`+7.22%`, `p = 4.83e-08`), boosts RSNA Clean transfer (`AUC 0.8454 → 0.8869`, `p < 0.001`), and cuts outer-border shortcut sensitivity nearly in half (`-0.1668 → -0.0870`).
2. Among all eight evaluated models, **`resnet18_domgen`** provides the strongest overall balance of Kermany Test accuracy (`94.23% [92.31, 95.99]`, `F1 = 95.52%`, `Spec = 87.18%`), probability calibration (`ECE = 0.0406`, `NLL = 0.1991`), RSNA Clean transfer (`AUC = 0.9323`, `p < 0.001`), outer-border resilience (`-0.0029` AUC drop), and perturbation stability (`92.75%` 12-condition accuracy)—while `densenet121_tl` leads marginally in Kermany ranking AUC (`0.9745`) and `proposed` preserves `3.77×` CPU speed advantage.

**Recommended Future Work:** (a) Train on balanced, multi-center adult+pediatric cohorts (including PhysioNet-credentialed MIMIC-CXR and full CheXpert training sets) with comorbidity-aware multi-label heads rather than single-site pediatric binary labels; (b) Integrate automated anatomical U-Net lung segmentation masks prior to classification and Grad-CAM attribution; (c) Evaluate full-backbone `DenseNet121` and `EfficientNet` fine-tuning for `15–20` epochs on GPU alongside full `n = 624` stress testing and site-specific prevalence recalibration.

---

## 22. References

Complete bibliographic records are maintained in [`REFERENCES.md`](REFERENCES.md):

- `[1]` Kermany, D. S., et al. (2018). Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. *Cell*, 172(5), 1122–1131.
- `[2]` Rajpurkar, P., et al. (2017). CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning. `arXiv:1711.05225`.
- `[3]` Wang, X., et al. (2017). ChestX-ray8: Hospital-Scale Chest X-Ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases. *IEEE CVPR*, 2097–2106.
- `[4]` Stephen, O., Sain, M., Maduh, U. J., & Jeong, D.-U. (2019). An Efficient Deep Learning Approach to Pneumonia Classification in Healthcare. *J. Healthcare Eng.*, Art. 4180949.
- `[5]` Rahman, T., et al. (2020). Transfer Learning with Deep CNN for Pneumonia Detection using Chest X-ray. *Applied Sciences*, 10(9), 3233.
- `[6]` Shih, G., Wu, C. C., Halabi, S. S., et al. (2019). Augmenting the NIH Chest Radiograph Dataset with Expert Annotations of Possible Pneumonia. *Radiology: Artificial Intelligence*, 1(1), e180041.
- `[7]` Irvin, J., Rajpurkar, P., et al. (2019). CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison. *AAAI 2019*.
- `[8]` Cohen, J. P., Morrison, P., & Dao, L. (2020). COVID-19 Image Data Collection. `arXiv:2003.11597`; expanded follow-up `arXiv:2006.11988` (`ieee8023/covid-chestxray-dataset`).
- `[9]` Johnson, A. E. W., Pollard, T. J., et al. (2019). MIMIC-CXR, a de-identified publicly available database of chest radiographs with free-text reports. *Scientific Data*, 2019.
- `[10]` Ioffe, S., & Szegedy, C. (2015). Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift. *ICML*, 448–456.
- `[11]` Srivastava, N., et al. (2014). Dropout: A Simple Way to Prevent Neural Networks from Overfitting. *JMLR*, 15, 1929–1958.
- `[12]` Tompson, J., et al. (2015). Efficient Object Localization Using Convolutional Networks. *IEEE CVPR* (SpatialDropout).
- `[13]` He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *IEEE CVPR*.
- `[14]` Huang, G., Liu, Z., van der Maaten, L., & Weinberger, K. Q. (2017). Densely Connected Convolutional Networks. *IEEE CVPR*.
- `[15]` Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. *ICML*.
- `[16]` Lin, T.-Y., et al. (2017). Focal Loss for Dense Object Detection. *IEEE ICCV*.
- `[17]` Szegedy, C., et al. (2016). Rethinking the Inception Architecture for Computer Vision. *IEEE CVPR* (Label Smoothing).
- `[18]` Tieleman, T., & Hinton, G. (2012). Lecture 6.5—RMSProp. *COURSERA: Neural Networks for Machine Learning*.
- `[19]` Loshchilov, I., & Hutter, F. (2017, 2019). SGDR: Stochastic Gradient Descent with Warm Restarts (*ICLR 2017*); Decoupled Weight Decay Regularization (*ICLR 2019*).
- `[20]` Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. *IEEE ICCV*.
- `[21]` Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *ICML*.
- `[22]` DeGrave, A. J., Janizek, J. D., & Lee, S.-I. (2021). AI for radiographic COVID-19 detection selects shortcuts over signal. *Nature Machine Intelligence*.
