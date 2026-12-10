# Probability Calibration & Reliability Report

This report evaluates calibration quality (**Expected Calibration Error (ECE)** with 10 bins, **Brier Score**, **Negative Log-Likelihood (NLL)**), validation-only **Temperature Scaling (`T`)**, and threshold-specific operating trade-offs across all 8 architectures and external cohorts.

> **Strict Anti-Leakage Discipline:** Temperature `T` was fitted **solely** on the `n=865` patient-grouped validation logits (`StratifiedGroupKFold`) by minimizing NLL. Test and external cohorts were never used to fit `T`.

Source artifacts: [results/advanced/calibration_all_models.csv](results/advanced/calibration_all_models.csv), [results/advanced/external_calibration.csv](results/advanced/external_calibration.csv), [results/advanced/advanced_reliability_diagrams.png](results/advanced/advanced_reliability_diagrams.png), [results/advanced/confidence_distributions.png](results/advanced/confidence_distributions.png).

---

## 1. Kermany Validation vs. Untouched Test Calibration

| Model | Val ECE (Raw) | Val Brier (Raw) | Fitted `T` (Val) | Test ECE (Raw) | Test ECE (Post-TS) | Test Brier (Raw) | Test Brier (Post-TS) | Test NLL (Raw → TS) | `@0.35` Sens / Spec (Raw → TS) | `% ≥ 0.90` | `% ≤ 0.10` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|
| `proposed` | 0.0460 | 0.0396 | 0.8631 | 0.1135 | 0.1156 | 0.1184 | 0.1210 | `0.4173 → 0.4516` | `97.69/54.70` → `97.69/54.70` | 60.26% | 11.86% |
| `res_224` | 0.0887 | 0.0623 | 0.9290 | 0.0512 | 0.0489 | 0.0784 | 0.0779 | `0.2807 → 0.2827` | `97.44/73.93` → `97.44/75.64` | 48.56% | 14.42% |
| `scratch_focal_ls` | 0.1154 | 0.0558 | 0.5151 | 0.0835 | 0.0687 | 0.0899 | 0.0857 | `0.3067 → 0.3071` | `97.69/61.97` → `97.69/70.51` | 36.22% | 3.85% |
| `scratch_domgen` | 0.0995 | 0.0570 | 0.5534 | 0.0850 | 0.0642 | 0.0852 | 0.0760 | `0.2979 → 0.2924` | `98.46/66.67` → `97.69/74.36` | 41.03% | 2.24% |
| `resnet18_tl` | 0.0490 | 0.0397 | 1.7709 | 0.0759 | 0.0532 | 0.0763 | 0.0698 | `0.3076 → 0.2331` | `98.46/75.64` → `98.46/73.08` | 63.30% | 25.64% |
| **`resnet18_domgen`** | 0.0527 | 0.0307 | 0.8715 | **0.0406** | **0.0428** | **0.0509** | **0.0508** | **`0.1991 → 0.2054`** | **`98.97/83.76` → `98.72/84.62`** | 59.94% | 23.88% |
| `efficientnet_b0_tl` | **0.0322** | **0.0254** | 0.8511 | 0.1011 | 0.1012 | 0.0842 | 0.0859 | `0.3084 → 0.3337` | `99.49/67.09` → `99.23/67.52` | 64.42% | 16.03% |
| `densenet121_tl` | 0.0383 | 0.0331 | 0.9346 | 0.0789 | 0.0793 | 0.0740 | 0.0746 | `0.2507 → 0.2560` | `98.72/69.23` → `98.72/69.66` | 60.26% | 18.59% |

---

## 2. Key Calibration Findings

1. **`resnet18_domgen` Achieves the Lowest Calibration Error on Test:** Raw Kermany Test `ECE = 0.0406`, `Brier = 0.0509`, `NLL = 0.1991` (nearly `3×` better ECE and `< 0.5×` Brier compared to `proposed`'s `0.1135` / `0.1184`). Because its label-smoothed (`0.05`) logits are already naturally well calibrated (`T=0.8715`), temperature scaling changes ECE minimally (`0.0406 → 0.0428`).
2. **How Focal Loss + Label Smoothing vs Weighted BCE Behave Under Temperature Scaling:**
   - Standard weighted BCE (`resnet18_tl`) over-confidently separates training examples (`T = 1.7709`), so temperature scaling cuts Test NLL from `0.3076 → 0.2331` and Test ECE from `0.0759 → 0.0532`.
   - Focal Loss (`gamma=1.5`) + Label Smoothing (`0.05`) on scratch CNNs (`scratch_focal_ls`, `scratch_domgen`) compresses logits toward `0.5` (`T = 0.5151 / 0.5534`), making temperature scaling reduce Test ECE (`0.0850 → 0.0642` for `scratch_domgen`) and lift triage `@0.35` specificity from `66.67% → 74.36%`.
   - On `proposed`, validation ECE (`0.0460`) underestimated test miscalibration (`0.1135`) caused by test prevalence & `NORMAL2-*` shift, so scalar `T=0.8631` fitted on validation slightly worsened Test ECE (`0.1156`).

---

## 3. External Cohort Calibration Collapse (`proposed`, `external_calibration.csv`)

| External Cohort | `n` | True Positive % | Mean Predicted Prob (`proposed`) | ECE (Raw → Val TS) | Brier (Raw → Val TS) | `% ≥ 0.90` | `% ≤ 0.10` |
|---|---:|---:|---:|---|---|---:|---:|
| `NIH_Clean` | 1,575 | **2.48%** | 0.5504 | `0.5256 → 0.5258` | `0.4556 → 0.4657` | 36.25% | 26.41% |
| `RSNA_Opacity_vs_Norm` | 400 | 50.00% | 0.5914 | `0.1478 → 0.1543` | `0.1796 → 0.1826` | 46.00% | 27.25% |
| `CheXpert_Val` | 202 | **3.96%** | 0.5326 | `0.4930 → 0.4932` | `0.4519 → 0.4606` | 39.60% | 31.68% |
| `IEEE8023_NonCOVID` | 208 | **91.35%** | 0.4896 | `0.4829 → 0.5020` | `0.4350 → 0.4481` | 31.25% | 31.73% |

**Clinical Calibration Warning:** Predicted probabilities **must NOT be interpreted as calibrated clinical risk**. Single-scalar Temperature Scaling fitted on Kermany (`62–74%` prevalence) cannot correct massive base-rate shift on NIH (`2.48%` prevalence → `ECE = 0.5256`) or CheXpert (`3.96%` → `ECE = 0.4930`). Any clinical deployment would require target-site prevalence prior adjustment and prospective multi-site recalibration.
