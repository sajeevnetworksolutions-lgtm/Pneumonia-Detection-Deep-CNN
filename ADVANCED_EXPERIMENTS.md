# Advanced Research Experiments Report

> **Research Disclaimer:** Research prototype only. All models, evaluations, and diagnostic claims remain experimental and are **not** clinically validated or ready for diagnostic deployment.

---

## 1. Scientific Motivation (From Phase 1 Diagnostics)

Phase 1 diagnostics ([domain_shift_profiles.csv](results/advanced/domain_shift_profiles.csv), [lung_mask_interventions.csv](results/advanced/lung_mask_interventions.csv), [calibration_comparison.csv](results/advanced/calibration_comparison.csv)) established three concrete failure modes in the baseline scratch CNN (`proposed`, `150×150`):
1. **Border & Collimation Shortcut Dependence:** Zero-masking the outer 15% border collapsed `proposed` Kermany Test specificity from `62.39% → 22.22%` and dropped `ROC-AUC` from `0.9332 → 0.7664` (`-0.1668`). Conversely, zero-masking the central 60% lung box (`Only Border Kept`) still left `ROC-AUC = 0.8386`, and top False Positives (`IM-0022-0001.jpeg`, `prob = 0.9994 → 0.9950`) retained high probability without central lung fields.
2. **Acquisition & Intensity Domain Shift:** Kermany Train/Test exhibit wide pediatric aspect ratios (`1.405` / `1.452`) and dark collimated outer borders (`Outer_Border_Mean = 0.3671`, `Center_Border_Delta = 0.1892`), whereas NIH (`1.000`, `Outer_Border_Mean = 0.4288`, `Delta = 0.0881`), IEEE8023 (`1.067`, `Outer_Border_Mean = 0.5072`, `Delta = 0.0330`, `P05 = 0.1671`), RSNA (`1.000`, `Delta = 0.0962`), and CheXpert (`390×320`, `Laplacian_Var = 2237.9`, `P95 = 0.9525`) differ sharply in geometry and contrast.
3. **Overconfidence & Prior Imbalance Calibration:** `proposed` (`Test ECE = 0.1135`, `60.26%` predictions `≥ 0.90`) over-predicts Pneumonia on `NORMAL2-*` test scans (`Spec = 56.36%` vs `76.81%` on `IM-*`) and yields `ECE = 0.5256` on external NIH (`2.48%` prevalence).

Accordingly, Phase 2 & 3 selected **six targeted experiments** (`seed = 42`, deduplicated `4,325` Kermany Train / `865` patient-grouped Val, untouched `624` Test, zero external retraining):
- **`scratch_focal_ls`:** Scratch 4-tier CNN (`150×150`, 12 epochs) + Focal Loss (`gamma=1.5`) + Label Smoothing (`0.05`) + CosineAnnealingLR.
- **`scratch_domgen`:** Scratch 4-tier CNN (`150×150`, 12 epochs) + Domain-Gen CXR Augmentations (anisotropic aspect jitter `[0.80, 1.20]`, contrast `[0.75, 1.25]`, brightness `±0.14`, blur/noise, random outer-border strip & patch cutout) + Focal+LS + CosineLR.
- **`resnet18_tl`:** ImageNet-pretrained ResNet18 (`224×224`, 5 epochs: 1 head warmup + 4 full fine-tune) + Class-Weighted BCE + Standard CXR Augmentations + ReduceLROnPlateau.
- **`resnet18_domgen`:** ImageNet-pretrained ResNet18 (`224×224`, 5 epochs: 1 head warmup + 4 full fine-tune) + Domain-Gen CXR Augmentations + Label Smoothing (`0.05`) + CosineLR.
- **`efficientnet_b0_tl`:** ImageNet-pretrained EfficientNet-B0 (`224×224`, 5 epochs: 1 head warmup + 4 `features.4–8+classifier` fine-tune) + Domain-Gen CXR Augmentations + Label Smoothing (`0.05`) + CosineLR.
- **`densenet121_tl`:** ImageNet-pretrained DenseNet121 (`224×224`, 5 epochs: 1 head warmup + 4 `denseblock4+norm5+classifier` fine-tune) + Domain-Gen CXR Augmentations + Label Smoothing (`0.05`) + CosineLR.

All checkpoints are preserved cleanly under `saved_models/advanced/<exp>/best_model.pth`, while original `saved_models/pneumonia_cnn_best.pth` and `results/*.json` remain untouched.

---

## 2. Quantitative Experiment Outcomes (`full_architecture_comparison.csv`, `statistical_significance_tests.csv`)

| Model | Val Acc (%) | Val AUC | Test Acc `@0.50` | Test Prec `@0.50` | Test Sens `@0.50` | Test Spec `@0.50` | Test F1 `@0.50` | Test ROC-AUC (`95% CI`) | Test PR-AUC | McNemar `p` vs `proposed` | Paired `ΔAUC` vs `proposed` (`p`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| `proposed` *(baseline)* | 95.03 | 0.9891 | 83.97 | 81.12 | 96.92 | 62.39 | 88.32 | 0.9332 `[0.9124, 0.9524]` | 0.9526 | — | — |
| `res_224` *(baseline)* | 90.87 | 0.9845 | 90.38 | 90.44 | 94.62 | 83.33 | 92.48 | 0.9504 `[0.9320, 0.9676]` | 0.9647 | `2.25e-06` (`54/14`) | `+0.0172` (`p=0.012`) |
| `scratch_focal_ls` | 93.06 | 0.9883 | 88.30 | 86.44 | 96.41 | 74.79 | 91.15 | 0.9490 `[0.9302, 0.9658]` | 0.9648 | `1.06e-04` (`36/9`) | `+0.0159` (`p=0.010`) |
| `scratch_domgen` | 93.18 | 0.9833 | 91.19 | 90.56 | 95.90 | 83.33 | 93.15 | 0.9524 `[0.9343, 0.9685]` | 0.9656 | `4.83e-08` (`55/10`) | `+0.0192` (`p=0.010`) |
| `resnet18_tl` | 95.14 | 0.9963 | 90.71 | 88.07 | 98.46 | 77.78 | 92.98 | 0.9724 `[0.9596, 0.9825]` | 0.9830 | `3.44e-06` (`60/18`) | `+0.0392` (`p<0.001`) |
| **`resnet18_domgen`** | 95.49 | **0.9975** | **94.23** | **92.75** | 98.46 | **87.18** | **95.52** | 0.9678 `[0.9499, 0.9817]` | 0.9745 | **`2.41e-13` (`69/5`)** | `+0.0346` (`p<0.001`) |
| `efficientnet_b0_tl` | **96.76** | 0.9962 | 89.10 | 85.94 | **98.72** | 73.08 | 91.89 | 0.9608 `[0.9399, 0.9781]` | 0.9615 | `1.07e-04` (`48/16`) | `+0.0276` (`p=0.014`) |
| `densenet121_tl` | 95.84 | 0.9939 | 89.90 | 87.07 | 98.46 | 75.64 | 92.42 | **0.9745** `[0.9620, 0.9847]` | **0.9838** | `5.11e-05` (`58/21`) | **`+0.0414` (`p<0.001`)** |

---

## 3. Experimental Discipline Verification

- **Completed vs Incomplete:** All 8 model training runs (`proposed`, `res_224`, plus 6 advanced models), unified cohort evaluations, 1,000-resample bootstrap CIs, paired McNemar & ΔAUC tests, calibration analysis, and 6 plots completed and exited cleanly (`results/advanced/`).
- **Zero Leakage:** Patient-grouped `StratifiedGroupKFold` (`n=865`) and untouched Kermany Official Test (`n=624`) remained strictly isolated; temperature scaling `T` was fitted solely on validation logits.
- **Reproducibility Artifacts:** Saved in [results/advanced/reproducibility_advanced_config.json](results/advanced/reproducibility_advanced_config.json) and per-experiment `results/advanced/history_*.json`.
