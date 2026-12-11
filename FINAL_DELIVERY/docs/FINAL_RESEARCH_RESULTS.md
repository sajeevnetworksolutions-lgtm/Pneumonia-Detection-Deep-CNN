# Final Research Results Report (Cycle 2 Synthesis)

> **Clinical & Research Disclaimer:** Research prototype only. Predictions, saliency overlays, and probability estimates are strictly for academic experimentation and are **not** clinically validated or cleared for medical decision-making.

---

## 1. Executive Summary & Model Selection Verdict

Across eight architectures evaluated identically (`seed = 42`, patient-grouped validation `n=865`, untouched Kermany Official Test `n=624`, and four zero-retraining external cohorts), **`resnet18_domgen` (ImageNet-pretrained ResNet18 fine-tuned with Domain-Generalization CXR Augmentations, Label Smoothing `0.05`, and CosineAnnealingLR)** is the strongest overall research candidate on accuracy, calibration, external generalization, border-mask resilience, and stress-test robustness:

- **Primary Untouched Kermany Test (`n=624`):** Accuracy **`94.23%`** (`95% CI [92.31, 95.99]`), Precision `92.75%`, Sensitivity `98.46%` (`384/390`), Specificity **`87.18%`** (`204/234`; `NORMAL2-*` `83.03%`, `IM-*` `97.10%`), F1 **`95.52%`**, `ROC-AUC = 0.9678 [0.9499, 0.9817]`, `PR-AUC = 0.9745`.
- **Probability Calibration:** Lowest Test ECE (**`0.0406`** vs `0.1135` `proposed`), lowest Test Brier (**`0.0509`** vs `0.1184` `proposed`), lowest Test NLL (`0.1991` vs `0.4173`).
- **External Generalization (`Zero Retraining`):** Highest `RSNA Clean` (`AUC = 0.9323 [0.9059, 0.9552]`, `Acc = 83.75%`), highest `NIH Clean` (`AUC = 0.6934 [0.6286, 0.7512]`, `Acc = 55.68%`), and tied highest `CheXpert Clean` (`AUC = 0.9808 [0.9249, 1.0000]`, `Acc = 91.18%`; small-N caveat: `n=8` positives).
- **Perturbation Robustness (`n=100` Stratified, 12 Conditions):** Highest mean accuracy (`92.75%` vs `82.33%` `proposed`) and mean ROC-AUC (`0.9591`), with `-0.0029` AUC drop under 15% outer-border zero-masking (`0.9678 → 0.9649` vs `-0.1668` for `proposed`).
- **Preservation Policy:** Per project discipline, the original paper CNN (`proposed`, `saved_models/pneumonia_cnn_best.pth`, `3,043,521` params, `31.09 ms` CPU latency) remains preserved intact as the Cycle 1 baseline and default workstation model; `resnet18_domgen` (`11,177,025` params, `117.18 ms` CPU latency) is saved separately under `saved_models/advanced/resnet18_domgen/best_model.pth`. Among lightweight `150×150` models matching the paper's exact CNN architecture, **`scratch_domgen`** (`91.19%` Kermany Test Acc, `0.9524` AUC) provides the highest gain over `proposed`.

---

## 2. Final Architecture Comparison ([MODEL_ARCHITECTURE_COMPARISON.md](MODEL_ARCHITECTURE_COMPARISON.md))

| Model Key | Regime | Params (Tot / Fine-Tuned) | Kermany Acc `@0.50` | Sens / Spec `@0.50` | F1 `@0.50` | ROC-AUC | PR-AUC | Test ECE | Test Brier | Latency (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `proposed` *(Baseline)* | Scratch `150` | 3.04M / 3.04M | 83.97% | 96.92% / 62.39% | 88.32% | 0.9332 | 0.9526 | 0.1135 | 0.1184 | **31.09** |
| `res_224` *(Baseline)* | Scratch `224` | 6.81M / 6.81M | 90.38% | 94.62% / 83.33% | 92.48% | 0.9504 | 0.9647 | 0.0512 | 0.0784 | 71.48 |
| `scratch_focal_ls` | Scratch `150`, Focal+LS | 3.04M / 3.04M | 88.30% | 96.41% / 74.79% | 91.15% | 0.9490 | 0.9648 | 0.0835 | 0.0899 | 31.60 |
| `scratch_domgen` | Scratch `150`, DomGen+Focal+LS | 3.04M / 3.04M | 91.19% | 95.90% / 83.33% | 93.15% | 0.9524 | 0.9656 | 0.0850 | 0.0852 | 48.26 |
| `resnet18_tl` | Pretrained `224`, Std Augs | 11.18M / 11.18M | 90.71% | 98.46% / 77.78% | 92.98% | 0.9724 | 0.9830 | 0.0759 | 0.0763 | 99.14 |
| **`resnet18_domgen`** | **Pretrained `224`, DomGen+LS** | 11.18M / 11.18M | **94.23%** | 98.46% / **87.18%** | **95.52%** | 0.9678 | 0.9745 | **0.0406** | **0.0509** | 117.18 |
| `efficientnet_b0_tl` | Pretrained `224` (`B4-8`), DomGen+LS | 4.01M / 3.94M | 89.10% | **98.72%** / 73.08% | 91.89% | 0.9608 | 0.9615 | 0.1011 | 0.0842 | 78.41 |
| `densenet121_tl` | Pretrained `224` (`B4+norm5`), DomGen+LS | 6.95M / 2.16M | 89.90% | 98.46% / 75.64% | 92.42% | **0.9745** | **0.9838** | 0.0789 | 0.0740 | 169.98 |

---

## 3. External Generalization, Calibration & Statistical Significance ([GENERALIZATION_ANALYSIS.md](GENERALIZATION_ANALYSIS.md), [CALIBRATION_REPORT.md](CALIBRATION_REPORT.md))

- **Statistical Significance vs `proposed` ([statistical_significance_tests.csv](results/advanced/statistical_significance_tests.csv)):**
  - `resnet18_domgen`: Kermany Test McNemar `69` improved vs `5` regressed (`χ² = 53.64`, `p = 2.41e-13`), Kermany `ΔAUC = +0.0346 [0.0189, 0.0517]` (`p < 0.001`), RSNA Clean `ΔAUC = +0.0868 [0.0532, 0.1249]` (`p < 0.001`), IEEE8023 Non-COVID `ΔAUC = +0.1705` (`p = 0.014`). On `NIH Clean` (`n=1,575`, only `39` positives), `ΔAUC = +0.0443 [-0.0355, +0.1128]` (`p = 0.248`) is **not** statistically significant.
  - `densenet121_tl`: Highest Kermany `ΔAUC = +0.0414 [0.0267, 0.0572]` (`p < 0.001`) and `RSNA ΔAUC = +0.0828` (`p < 0.001`).
  - `efficientnet_b0_tl`: Highest IEEE8023 Non-COVID improvement (`ΔAUC = +0.2029`, `p < 0.001`; `78.37%` Acc).
- **Calibration Findings:** Validation-only Temperature Scaling lowers ECE/Brier for `resnet18_tl` (`0.0759 → 0.0532`), `scratch_domgen` (`0.0850 → 0.0642`), and `res_224` (`0.0512 → 0.0489`), whereas `resnet18_domgen` starts best-calibrated (`0.0406`). On external low-prevalence adult cohorts (`NIH 2.48%`, `CheXpert 3.96%`), raw probabilities remain severely miscalibrated (`ECE = 0.5256` / `0.4930` for `proposed`), demonstrating that prior recalibration is mandatory before external probability interpretation.

---

## 4. Robustness & Shortcut Summary ([ROBUSTNESS_RESULTS.md](ROBUSTNESS_RESULTS.md))

- Across 12 perturbations (`n=100` stratified), `resnet18_domgen` averaged `92.75%` accuracy (`max drop -8.0%` on tight center crop) vs `proposed`'s `82.33%` (`max drop -16.0%` on edge crop, `-15.0%` on Gaussian noise) and `res_224`'s `86.33%` (`-27.0%` on `64px` low-resolution blur).
- Outer-15% border zero-masking dropped `proposed` AUC by `-0.1668` (`0.9332 → 0.7664`) vs `-0.0029` for `resnet18_domgen` (`0.9678 → 0.9649`). However, central-60% lung zero-masking retained `0.8386–0.9379` AUC across all models because peripheral lung bases/costophrenic contours extend outside the masked central 60% rectangle—confirming reduced outer-edge reliance without claiming complete anatomical shortcut elimination.

---

## 5. Companion Reports, Limitations & Reproducibility

- Reports: [ADVANCED_EXPERIMENTS.md](ADVANCED_EXPERIMENTS.md), [MODEL_ARCHITECTURE_COMPARISON.md](MODEL_ARCHITECTURE_COMPARISON.md), [CALIBRATION_REPORT.md](CALIBRATION_REPORT.md), [GENERALIZATION_ANALYSIS.md](GENERALIZATION_ANALYSIS.md), [ROBUSTNESS_RESULTS.md](ROBUSTNESS_RESULTS.md).
- Limitations & Incomplete Items:
  - CPU-only execution (`torch 2.12.0+cpu`); `TensorFlow` not installed (`model_keras.py` syntax-checked only).
  - Robustness stress testing used a compact `n=100` (`50+50` pre-scaled `320px`) stratified Kermany Test subset rather than full `n=624` after full-set runs exceeded CPU time limits.
  - Pretrained models trained for 5 epochs (1 warmup + 4 fine-tune); `efficientnet_b0_tl` fine-tuned upper blocks `features.4–8 + classifier` (`98.4%` of params) and `densenet121_tl` fine-tuned `denseblock4 + norm5 + classifier` (`2.16M / 6.95M` params) for CPU feasibility.
  - External adult datasets remain positive-sparse (`NIH=39` pos, `CheXpert=8` pos, `IEEE8023 NoFinding=18` neg), limiting statistical power; `MIMIC-CXR v2.0` remains credential-gated.
- Reproduce Cycle 2 Analysis:
  ```bash
  python advanced_diagnostics.py
  python advanced_experiments.py --eval-only
  python generate_stats_and_plots.py
  python advanced_robustness.py
  python test_suite.py
  ```
