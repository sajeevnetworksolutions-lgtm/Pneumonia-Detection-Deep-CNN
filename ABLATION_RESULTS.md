# Ablation Study Results (Untouched Kermany Test `n=624`)

All five architectural and input configurations were trained with **identical seed (`42`)**, **identical deduplicated Kermany training set (`4,325` train / `865` patient-grouped val)**, `RMSprop(lr=1e-3, alpha=0.90, eps=1e-7)`, `ReduceLROnPlateau(factor=0.5, patience=2)`, batch size `32`, `12` epochs, and evaluated identically on the **untouched Kermany Official Test set (`n=624`: `234 Normal`, `390 Pneumonia`)**. No test-set tuning was performed.

Source artifacts: [results/ablation_studies.json](results/ablation_studies.json), [results/ablation_comparison_table.csv](results/ablation_comparison_table.csv), [results/ablation_comparison.png](results/ablation_comparison.png).

---

## 1. Consolidated Ablation Table

| Variant | Configuration Changes | Trainable Params | Train Time (s) | Best Ep | Val Loss | Val AUC | Test Acc `@0.50` | Test Sens `@0.50` | Test Spec `@0.50` | Test F1 `@0.50` | Test ROC-AUC | Test PR-AUC | Test Acc `@0.35` | Test Sens `@0.35` | Test Spec `@0.35` | CPU Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`proposed`** | `150×150`, BN=Yes, SpatialDrop `(0.20,0.20,0.25,0.30)`, DenseDrop `0.40` | 3,043,521 | 32,520.53* | 7 | 0.1342 | 0.9891 | 83.97% | 96.92% | 62.39% | 88.32% | 0.9332 | 0.9526 | 81.57% | 97.69% | 54.70% | 31.094 |
| **`no_bn`** | `150×150`, **BN=No**, SpatialDrop `(0.20..0.30)`, DenseDrop `0.40` | 3,042,305 | 2,689.45 | 8 | 0.2093 | 0.9787 | 87.82% | 90.51% | **83.33%** | 90.28% | 0.9306 | 0.9524 | 88.30% | 94.36% | **78.21%** | **28.998** |
| **`no_dropout`** | `150×150`, BN=Yes, **Dropout=0.0 across all blocks & dense** | 3,043,521 | 1,543.62 | 6 | 0.1263 | 0.9917 | 76.76% | **99.49%** | 38.89% | 84.26% | 0.9458 | 0.9612 | 74.36% | **99.49%** | 32.48% | 30.666 |
| **`low_dropout`** | `150×150`, BN=Yes, **Reduced Dropout `(0.10,0.10,0.125,0.15,0.20)`** | 3,043,521 | 1,455.87 | 11 | **0.1202** | **0.9932** | 87.34% | 97.44% | 70.51% | 90.58% | 0.9497 | 0.9652 | 85.74% | 97.69% | 65.81% | 31.017 |
| **`res_224`** | **`224×224`** input (`50,176` flatten), BN=Yes, SpatialDrop `(0.20..0.40)` | 6,811,841 | 6,773.28 | 7 | 0.1719 | 0.9845 | **90.38%** | 94.62% | **83.33%** | **92.48%** | **0.9504** | **0.9627** | **88.62%** | 97.44% | 73.93% | 71.484 |

*\*`proposed` elapsed training timer spanned host sleep pauses during Epochs 2–3 (`epoch_duration_sec` in `results/training_history.json`); active CPU time per epoch was ~155–245s (~33–40 min active total).*

---

## 2. Empirical Interpretation

1. **Effect of Batch Normalization (`proposed` vs `no_bn`):**
   - `proposed` converges substantially faster on patient-grouped validation (`Best ValLoss = 0.1342`, `ValAUC = 0.9891` vs `0.2093`, `0.9787` for `no_bn`; without BN, Epoch 1–2 `TrainAcc` stalls at `52.97%`/`51.42%`).
   - On untouched Kermany Test, however, `no_bn` preserves higher specificity (`83.33%` vs `62.39%` at `tau=0.50`) despite lower overall rank discrimination (`Test ROC-AUC = 0.9306` vs `0.9332`), indicating BatchNorm batch-statistics sensitivity to the `NORMAL2-*` test distribution shift.
2. **Effect of Spatial & Dense Dropout (`proposed` vs `low_dropout` vs `no_dropout`):**
   - **Zero Dropout (`no_dropout`):** Causes extreme validation loss instability (`Epoch 2: 2.4247`, `Epoch 3: 3.6992, ValAcc 29.02%`, `Epoch 5: 1.6975`) and severe over-prediction on Test Normal scans (`Specificity = 38.89% @0.50`, `32.48% @0.35`), dropping Test Accuracy to `76.76%` despite high `ROC-AUC = 0.9458`.
   - **Reduced Spatial Dropout (`low_dropout`: `0.10..0.20`):** Achieves the **best patient-grouped validation score** (`ValLoss = 0.1202`, `ValAUC = 0.9932`) and outperforms `proposed` on Test (`Acc = 87.34%`, `F1 = 90.58%`, `ROC-AUC = 0.9497`, `PR-AUC = 0.9652`) with zero extra parameter or latency cost (`31.017 ms`).
3. **Effect of Input Resolution (`150×150` `proposed` vs `224×224` `res_224`):**
   - Increasing input resolution to `224×224` expands the final feature grid from `9×9×256 (20,736)` to `14×14×256 (50,176)`, raising trainable parameters `2.24×` (`3.04M → 6.81M`) and CPU inference latency `2.30×` (`31.09 ms → 71.48 ms`), while achieving the **highest untouched Test accuracy (`90.38% @0.50`), highest F1 (`92.48%`), and highest ROC-AUC (`0.9504`)**.
4. **Effect of Decision Threshold (`tau=0.50` vs `tau=0.35`):**
   - Across all five models, lowering `tau` from `0.50` to the paper's `0.35` triage cutoff consistently increases Pneumonia sensitivity (`96.92% → 97.69%` for `proposed`; `94.62% → 97.44%` for `res_224`; `90.51% → 94.36%` for `no_bn`) while trading off `5.6–9.4` percentage points of Normal specificity (`62.39% → 54.70%` for `proposed`).
