# Discrepancy Register: Research Paper vs. Empirical Reality

This register documents contradictions, arithmetic errors, ambiguities, and hardware/framework gaps discovered during the audit of:
- **Document:** `MTech_Synopsis_01_Pneumonia_Detection.pdf` (*"Automated Pneumonia Detection from Chest Radiographs Using Deep Convolutional Neural Networks with Batch-Normalized Spatial Regularization"*)
- **Prior Repository State:** Pre-audit codebase (`v2.4`)

Per research integrity standards, the paper's claims are **preserved as written** and compared transparently against verified empirical evidence rather than silently altered.

---

## 1. Dataset Count & Partition Discrepancies

| Item | Paper Claim (`MTech_Synopsis_01_Pneumonia_Detection.pdf`) | Verified Empirical Finding | Resolution in This Implementation |
| :--- | :--- | :--- | :--- |
| **Kermany Total Image Count** | Claims **5,863 images** in Abstract, Objectives, and Section 5 Total Cohort row. | Section 5 table rows sum to **5,856**: `5,216 (train) + 16 (val) + 624 (test) = 5,856`, and `1,583 (Normal) + 4,273 (Pneumonia) = 5,856`. Official HuggingFace (`hf-vision/chest-xray-pneumonia`) and Kaggle (`paultimothymooney/chest-xray-pneumonia`) archives contain exactly **5,856** images. | Kept exact official **5,856** files; documented the `+7` arithmetic discrepancy in the paper. |
| **Intra-Train Duplicates** | Paper assumes 5,216 distinct training radiographs. | SHA-256 hashing of all 5,216 training files revealed **30 exact duplicate image groups** within Kermany `train` (0 exact duplicates across `train`/`val`/`test`). | `train.py` deduplicates `train` by SHA-256 before splitting (`5,186` unique training images), leaving `test=624` completely untouched. |
| **Validation Split Size** | Section 5 assigns only **16 images** (`8 Normal, 8 Pneumonia`, `0.3%`) to Validation for *"Hyperparameter tuning & early stopping check"* and `ReduceLROnPlateau`. | A 16-image validation set has quantized accuracy steps of `6.25%` per sample, causing erratic `ReduceLROnPlateau` triggers and unreliable best-checkpoint selection. | `train.py` preserves `test=624` untouched and carves a **patient-grouped stratified validation split** (`StratifiedGroupKFold`, `n_splits=6`, ~16.7% of unique training patients) while also logging performance on the official 16-image `val` set separately. |
| **Kermany Patient ID Series** | Paper does not explicitly address multi-image-per-patient grouping. | Filenames follow `person{N}_bacteria_{id}`, `person{N}_virus_{id}`, `IM-{N}`, and `NORMAL2-IM-{N}`. Note that `bacteria` and `virus` patient numbers reuse `person1..person170`, and `IM-` vs `NORMAL2-IM-` reuse `0117..` independently. | `_extract_kermany_patient_id()` preserves series prefixes so independent series are not conflated, while multiple scans of the same patient stay in the same split (`0` patient-series leakage across train/val/test). |

---

## 2. Architecture & Parameter Discrepancies

| Item | Paper Claim | Verified Empirical Reality | Resolution |
| :--- | :--- | :--- | :--- |
| **Reported Parameter Count** | Prompt / prior code references `~3.04 million` parameters. | Exact calculation for `150x150x1` with `padding='same'` (`padding=1`), 4 Conv+BN blocks (`32, 64, 128, 256`), `MaxPool(2,2)` flooring (`150->75->37->18->9`, flatten `20,736`), `Dense(128)+BN`, `Dense(1)`: **3,043,521 trainable parameters** + `1,216` BatchNorm running mean/var buffers (`3,044,737` total in Keras). | Verified exact `3,043,521` trainable params in `model_torch.py` without artificial modification. |
| **Padding & Spatial Dimensions** | Section 8 lists `Conv2D(3x3)` without stating padding, yet requires outputs `(75,75,32) -> (37,37,64) -> (18,18,128) -> (9,9,256)`. | Valid (unpadded) `3x3` convolutions would shrink dimensions (`148->74->72->36->34->17->15->7`, flatten `12,544`), breaking the `20,736` flatten dimension. Achieving `75->37->18->9` strictly requires **same padding** (`padding=1` in PyTorch, `padding='same'` in Keras). | Implemented `padding=1` (`padding='same'`) and verified shapes at every layer via `trace_tensor_dimensions()`. |
| **BatchNorm vs ReLU Ordering** | Figure 1 and Section 8 text list `Conv2D(..., ReLU) -> Batch Normalization`. | Original Ioffe & Szegedy (2015, Ref [6] in paper) places BatchNorm **before** ReLU (`Conv -> BN -> ReLU`). | Default PyTorch/Keras models use canonical `Conv -> BN -> ReLU -> MaxPool -> Dropout`, with a configurable `bn_before_relu` flag documented for exact comparison. |
| **Spatial Dropout vs Standard Dropout** | Abstract specifies *"Spatial Dropout"*, while Section 8 table writes `Dropout(0.20)`, `Dropout(0.25)`, `Dropout(0.30)`, `Dropout(0.40)`. | PyTorch `nn.Dropout2d` drops entire 2D feature map channels (spatial dropout); Keras `layers.Dropout` drops independent pixels unless `layers.SpatialDropout2D` is used. | Implemented `nn.Dropout2d` in convolutional blocks and `nn.Dropout` in the 1D dense head (`model_keras.py` uses `SpatialDropout2D` + `Dropout`). |

---

## 3. Preprocessing & Augmentation Ambiguities

| Item | Paper Claim | Verified Reality | Resolution |
| :--- | :--- | :--- | :--- |
| **Bicubic Overshoot** | Section 7.A specifies bicubic resizing followed by `I / 255.0 in [0.0, 1.0]`. | Bicubic interpolation (`cv2.INTER_CUBIC`) can produce slight ringing overshoot outside `[0, 255]`. | Explicit `np.clip(resized, 0.0, 255.0)` prior to division by `255.0` guarantees strict `[0.0, 1.0]` bounds. |
| **Zoom vs Shear Terminology** | Objective 2 states `zoom ±20%`; Section 7.B table states `Random Zoom & Shear: sx, sy in [0.8, 1.2]`. | Standard affine zoom uses isotropic/anisotropic scaling in `[0.8, 1.2]`. | Implemented composite affine warp (`cv2.getRotationMatrix2D` + translation) with rotation `[-20°, +20°]`, scaling `[0.8, 1.2]`, translation `[-10%, +10%]`, and horizontal flip `p=0.50` applied strictly to training batches. |
| **Keras / TensorFlow Availability** | Section 11 specifies `TensorFlow 2.x & Keras`. | Target Windows environment runs Python 3.11.2 with PyTorch `2.12.0+cpu` installed and no TensorFlow package. | Implemented primary model and training pipeline in PyTorch 2.x (`model_torch.py`, `train.py`) and maintained a clean Keras reproduction module (`model_keras.py`). |

---

## 4. Prior Codebase Fabrications & Label Nuances

1. **Prior Hardcoded Metrics Removed:** The synopsis PDF itself is a proposal and does not contain experimental results. Previous repository files (`metrics_engine.py`, `parameter_experimenter.py`, `cross_dataset_evaluator.py`, and `app.py` overrides) contained **fabricated** metrics (`94.8%`, `96.0%`, `0.9642`, `99.7%` at `0.35`, `93.98%` mean multi-cohort accuracy) generated from `rng.beta(...)` and hardcoded dictionaries. All synthetic overrides and fake tables have been **completely removed** and replaced with real experimental measurements in `results/`.
2. **External Dataset Label Incompatibilities Documented:**
   - **NIH ChestX-ray14:** Multi-label 15-class adult cohort; many non-Pneumonia images contain `Infiltration`, `Consolidation`, or `Effusion` that visually resemble pneumonia opacities. Reported under both `Pneumonia vs No Finding` and `Pneumonia vs All Non-Pneumonia`.
   - **IEEE8023 COVID-19:** Contains `COVID-19` alongside non-COVID viral/bacterial pneumonia and `No Finding`; `COVID-19` is evaluated separately since Kermany (2018) predates SARS-CoV-2. Lateral views, CT scans, and `todo` labels are excluded.
   - **RSNA Stage 2:** `Target=1` (`Lung Opacity`) represents bounding boxes for pneumonia-like opacities rather than microbiologically confirmed pneumonia; `Target=0` mixes `Normal` and `No Lung Opacity / Not Normal`. Reported separately on both.
   - **CheXpert Official Validation:** Contains 234 total scans (32 lateral excluded -> 202 frontal), with only **8 Pneumonia-positive** frontal cases. Small positive sample size limits statistical precision of recall/AUC estimates.
   - **MIMIC-CXR:** Restricted behind PhysioNet credentialing, CITI training, and a signed Data Use Agreement (DUA); acquisition instructions are documented without fabricating access.

---

## 5. Paper Targets vs. Observed Empirical Outcomes & Gap Diagnosis

| Metric / Aspect | Paper Stated Target | Observed Measurement (Seed=42, Untouched Test) | Verified Explanation |
| :--- | :---: | :---: | :--- |
| **Kermany Test Acc (@0.50)** | 94.8% | **83.97%** (`proposed`), **90.38%** (`res_224`) | Strict deduplication + patient-grouped val (`0` cross-split leaks) + class shift & `NORMAL2-*` test sub-cohort shift (`70.5%` of Test Normal vs `55.5%` in Train Normal). |
| **Kermany Test F1 (@0.50)** | 96.0% | **88.32%** (`proposed`), **92.48%** (`res_224`) | Bacterial sensitivity `98.35%` & Viral `94.59%`, offset by lower specificity (`62.39%` at `0.50`, specifically `56.36%` on `NORMAL2-*` vs `76.81%` on `IM-*`). |
| **Kermany Test ROC-AUC** | 0.9642 | **0.9332** (`proposed`), **0.9504** (`res_224`), **0.9497** (`low_dropout`) | Strong ranking discrimination preserved across all variants without test leakage; patient-grouped validation reached `0.9891` (`proposed`) and `0.9932` (`low_dropout`). |
| **Kermany Sensitivity (@0.35)** | 99.7% | **97.69%** (`proposed`, `381/390`), **99.49%** (`no_dropout`) | Triage threshold `0.35` reduces false negatives to 9/390 (`FNR=2.31%`), at `54.70%` specificity. |
| **External Domain Shift** | Claimed 93.98% mean (legacy stub) | **NIH Clean AUC 0.6491; RSNA Opacity vs Normal Acc 78.50% (AUC 0.8454); CheXpert Clean Acc 70.59% (AUC 0.7837); IEEE8023 Non-COVID Acc 47.12% (AUC 0.4667)** | Pediatric AP train distribution (`ages 1-5`) does not transfer uniformly to adult PA/AP/ICU scans, non-pneumonia thoracic abnormalities (`66.81%` FP on NIH other pathologies; `64.0%` FP on RSNA non-opacity abnormal), or post-2019 COVID-19 opacities. |
| **Framework & Hardware** | TensorFlow 2.x (GPU assumed) | PyTorch `2.12.0+cpu` (`cuda: False`, TensorFlow not installed) | Complete PyTorch 2.x training/eval executed on CPU; `model_keras.py` updated for parity & syntax-checked, blocked from runtime execution because `tensorflow` is not installed. |
