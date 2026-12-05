# Final Experimental Results & Diagnostic Gap Analysis

> **Research Disclaimer:** Research prototype only. Not an independently validated medical diagnostic device. All values below come directly from verified checkpoints, dataset manifests, and evaluation JSON/CSV artifacts (`seed=42`, CPU execution) without post-hoc test tuning or synthetic overrides.

---

## 1. Primary Model Summary (`proposed` — Kermany Pediatric Cohort)

- **Architecture:** `150×150×1` ITU-R BT.601 grayscale, bicubic resize, `[0, 1]` scaling; 4 convolutional blocks (`32 → 64 → 128 → 256`, `3×3`, `padding=1`, `BatchNorm2d`, `ReLU`, `MaxPool2d(2)`, `Dropout2d(0.20, 0.20, 0.25, 0.30)`); `Flatten(20736)`; `Linear(128) + BatchNorm1d + ReLU + Dropout(0.40)`; `Linear(1) + Sigmoid`.
- **Exact Trainable Parameters:** `3,043,521` (+ `1,216` BatchNorm running buffers).
- **Kermany Partitions:** `5,856` official images (`4,097` patient series):
  - **Training:** `4,325` (`1,117 Normal`, `3,208 Pneumonia`) after deduplicating `26` exact intra-train duplicates and separating a `StratifiedGroupKFold` patient-grouped validation split.
  - **Patient-Grouped Validation:** `865` images (`0` patient-series overlap with train/test). **Best Epoch 7/12:** `ValLoss = 0.1342`, `ValAcc = 95.03%`, `ValROC-AUC = 0.9891`.
  - **Official Val (reference only):** `16` images (`8 Normal, 8 Pneumonia`; Epoch 12 `93.75%`).
  - **Untouched Official Test (`n=624`):** `234 Normal`, `390 Pneumonia` (`242 Bacterial`, `148 Viral`).

### Primary Test Set Performance ([evaluation_kermany.json](results/evaluation_kermany.json))

| Decision Threshold | Accuracy | Precision | Sensitivity | Specificity | F1-Score | FPR | FNR | ROC-AUC | PR-AUC | Confusion (`TP / FP / TN / FN`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`tau = 0.50` (Default)** | **83.97%** | 81.12% | **96.92%** | **62.39%** | **88.32%** | 37.61% | 3.08% | **0.9332** | **0.9526** | `378 / 88 / 146 / 12` |
| **`tau = 0.35` (Paper Triage)** | **81.57%** | 78.23% | **97.69%** | **54.70%** | **86.89%** | 45.30% | 2.31% | **0.9332** | **0.9526** | `381 / 106 / 128 / 9` |

- **Kermany Test Subtypes (`tau = 0.50`):**
  - `bacteria` (`n=242`): **98.35%** accuracy (`mean_prob = 0.9549`).
  - `virus` (`n=148`): **94.59%** accuracy (`mean_prob = 0.9250`; rises to **96.62%** at `tau=0.35`).
  - `normal` (`n=234`): **62.39%** specificity (`mean_prob = 0.3968`; `54.70%` at `tau=0.35`).
- **CPU Inference Latency ([latency_benchmark.json](results/latency_benchmark.json)):** `32.747 ms/image` (`median = 31.86 ms`, `p95 = 38.181 ms`, `n=100` runs).

---

## 2. Investigation of `NORMAL2-*` vs `IM-*` Specificity Difference & Val-to-Test Gap

To explain why `proposed` achieves `95.03%` on patient-grouped validation (`ValAUC = 0.9891`) versus `83.97%` (`Test AUC = 0.9332`) at `tau=0.50` on the untouched Kermany Test set, we audited leakage, preprocessing, class balance, and raw pixel/resolution distributions ([normal2_vs_im_diagnostics.csv](results/normal2_vs_im_diagnostics.csv)):

1. **Leakage & Preprocessing Ruled Out:** `dataset_summary.json` confirms `0` cross-split exact image duplicates and `0` patient-ID overlap across Kermany splits. Both validation (`16`) and test (`624`) are 100% single-channel grayscale (`mode='L'`) and undergo identical ITU-R BT.601 bicubic 150×150 `[0, 1]` preprocessing.
2. **Sharp Specificity Split Inside Test `Normal` (`tau = 0.50`):**
   - `IM-*` Test Normal (`n=69`, `29.5%` of test Normals): `mean_prob = 0.2952`, **`Specificity = 76.81%`** (`68.12%` at `0.35`).
   - `NORMAL2-*` Test Normal (`n=165`, `70.5%` of test Normals): `mean_prob = 0.4392`, **`Specificity = 56.36%`** (`49.09%` at `0.35`).
   - Whereas Train Normal (`n=1,341`) is only `55.5% NORMAL2-*` (`744/1341`) and `44.5% IM-*` (`597/1341`), Test Normal is heavily weighted (`70.5%`) toward `NORMAL2-*`.
3. **Measured Image & Acquisition Characteristics (`train` vs `test`):**

| Split & Cohort | `n` | Median `W × H` | Median Aspect (`W/H`) | Mean Intensity | Pixel Std | 5th Pct (`p05`) | Dark Fraction (`<0.05`) | Outer Border Mean | Central ROI Mean | Mean Model Prob |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `train IM-*` | 597 | 1640 × 1314 | 1.2417 | 0.4758 | 0.2408 | 0.0150 | 0.0999 | 0.3609 | 0.5383 | — |
| `train NORMAL2-*` | 744 | 1639 × 1333 | 1.2116 | 0.4832 | 0.2408 | 0.0237 | 0.0912 | 0.3753 | 0.5373 | — |
| `test IM-*` | 69 | 1910 × 1432 | 1.3405 | **0.5096** | 0.2262 | **0.0791** | **0.0574** | **0.4194** | 0.5482 | **0.2952** |
| `test NORMAL2-*` | 165 | 1700 × 1224 | 1.3534 | **0.4770** | 0.2399 | **0.0202** | **0.0971** | **0.3627** | 0.5412 | **0.4392** |
| `test PNEUMONIA` | 390 | 1111 × 736 | 1.5063 | **0.4675** | 0.2193 | 0.0561* | 0.0672* | **0.3544** | 0.5615 | ~0.944 |

*\*Mean values across `n=390` test pneumonia cases (`median p05=0.0584`, `median dark05=0.0411`).*

- **Objective Evidence (Without Unsupported Causal Claims):** In `train`, `IM-*` and `NORMAL2-*` share very similar resolution (`1640×1314` vs `1639×1333`), aspect ratio (`1.24` vs `1.21`), mean luminance (`0.4758` vs `0.4832`), and border intensity (`0.3609` vs `0.3753`). In `test`, however, BOTH `IM-*` and `NORMAL2-*` shift toward wider aspect ratios (`1.34–1.35`), and `test NORMAL2-*` shows lower image height (`1224` vs `1432`), lower overall brightness (`0.4770` vs `0.5096`), lower outer-border brightness (`0.3627` vs `0.4194`), and darker black margins (`p05=0.0202`, `dark05=9.71%` vs `5.74%`). Noticeably, `test NORMAL2-*` global mean luminance (`0.4770`) and outer-border intensity (`0.3627`) lie closer to `test PNEUMONIA` (`mean=0.4675`, `border=0.3544`) than to `test IM-*` (`mean=0.5096`, `border=0.4194`). Alongside Train-to-Test class prevalence shift (`25.8% -> 37.5%` Normal) and fixed threshold selection without test-set tuning, these acquisition and compositional differences coincide with lower specificity on `test NORMAL2-*`.

---

## 3. Summary of Companion Result Documents

- **[MODEL_COMPARISON.md](MODEL_COMPARISON.md)** — Consolidated 6-model comparison (`proposed`, `no_bn`, `no_dropout`, `low_dropout`, `res_224`, and `multidataset`) across validation & untouched Kermany test (`@0.50`, `@0.35`, ROC-AUC, params, runtime, latency).
- **[ABLATION_RESULTS.md](ABLATION_RESULTS.md)** — Detailed analysis of the five Kermany-only architectural/input/threshold experiments.
- **[CROSS_DATASET_RESULTS.md](CROSS_DATASET_RESULTS.md)** — External zero-retraining validation across NIH ChestX-ray14, IEEE8023 COVID-19, RSNA Stage 2, and CheXpert + separate `multidataset` evaluation + MIMIC-CXR access note.
- **[DISCREPANCY_REGISTER.md](DISCREPANCY_REGISTER.md)** — Paper claims vs. empirical reality & repository audit log.

---

## 4. Grad-CAM & Workstation Verification Summary

- **Grad-CAM (`explainability.py`):** Hooks `block4.relu` (`18×18` spatial map for `150×150`), backpropagates pre-sigmoid logits without artificial dampening. Verified on real Kermany Test scans in `results/gradcam_examples/gradcam_manifest.json` (`kermany_TP p=1.0`, `kermany_TN p=0.0001`, `kermany_FP p=0.9994`, `kermany_FN p=0.0649`) and dynamically (`std=0.2583` Pneumonia, `std=0.2387` Normal).
- **Workstation & API (`app.py`, `test_suite.py`):** Verified full Upload → ITU-R BT.601 Preprocessing → PyTorch Inference → Threshold Adjustment (`0.35` Pneumonia vs `0.50`/`0.85` Normal on `IM-0005-0001.jpeg` `p=0.4488`) → Grad-CAM (`original`, `heatmap`, `blended`, `side_by_side`) → Downloadable HTML report (`HTTP 200`). Automated test suite passes all **11/11** tests.
