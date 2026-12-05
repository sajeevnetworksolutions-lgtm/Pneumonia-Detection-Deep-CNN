# Comprehensive Model Comparison (`proposed`, Ablations, and `multidataset`)

All six trained checkpoints (`seed = 42`, PyTorch `2.12.0+cpu`, class-weighted `BCELoss`, `RMSprop(lr=1e-3, rho=0.90, eps=1e-7)`, `ReduceLROnPlateau(factor=0.5, patience=2)`) evaluated on the **identical untouched Kermany Official Test set (`n = 624`: `234 Normal`, `390 Pneumonia`)** with zero test-set threshold tuning.

Source files: [results/ablation_studies.json](results/ablation_studies.json), [results/ablation_comparison_table.csv](results/ablation_comparison_table.csv), [results/optional_multidataset_experiment.json](results/optional_multidataset_experiment.json), [results/training_history.json](results/training_history.json).

---

## 1. Master Model Comparison Table (Untouched Kermany Test `n = 624`)

| Model ID | Training Cohort (`n`) | Epochs | Trainable Params | Train Time (s) | Val Loss (Best Ep) | Val AUC | Test Acc `@0.50` | Test Sens `@0.50` | Test Spec `@0.50` | Test F1 `@0.50` | Test ROC-AUC | Test Acc `@0.35` | Test Sens `@0.35` | Test Spec `@0.35` | Test F1 `@0.35` | CPU Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`proposed`** | Kermany (`4,325`) | 12 | 3,043,521 | 32,520.53* | 0.1342 (Ep 7) | 0.9891 | 83.97% | 96.92% | 62.39% | 88.32% | 0.9332 | 81.57% | 97.69% | 54.70% | 86.89% | 31.094 |
| **`no_bn`** | Kermany (`4,325`) | 12 | 3,042,305 | 2,689.45 | 0.2093 (Ep 8) | 0.9787 | 87.82% | 90.51% | **83.33%** | 90.28% | 0.9306 | 88.30% | 94.36% | **78.21%** | 90.98% | **28.998** |
| **`no_dropout`** | Kermany (`4,325`) | 12 | 3,043,521 | 1,543.62 | 0.1263 (Ep 6) | 0.9917 | 76.76% | **99.49%** | 38.89% | 84.26% | 0.9458 | 74.36% | **99.49%** | 32.48% | 82.91% | 30.666 |
| **`low_dropout`** | Kermany (`4,325`) | 12 | 3,043,521 | 1,455.87 | **0.1202** (Ep 11) | **0.9932** | 87.34% | 97.44% | 70.51% | 90.58% | 0.9497 | 85.74% | 97.69% | 65.81% | 89.54% | 31.017 |
| **`res_224`** | Kermany (`4,325`) | 12 | 6,811,841 | 6,773.28 | 0.1719 (Ep 7) | 0.9845 | **90.38%** | 94.62% | **83.33%** | **92.48%** | **0.9504** | **88.62%** | 97.44% | 73.93% | **91.46%** | 71.484 |
| **`multidataset`** *(separate)* | Kermany + NIH Val (`5,336`) | 8 | 3,043,521 | 1,310.51 | 0.1290 (Ep 7) | 0.9876 | 86.22% | 98.21% | 66.24% | 89.91% | 0.9318 | 84.13% | 99.23% | 58.97% | 88.66% | 10.374† |

*\*`proposed` total wall-clock seconds included host sleep pauses during Epochs 2–3 (`results/training_history.json`); active CPU time per epoch was ~155–245s.*  
*†`multidataset` latency (`n=60`) measured independently after main evaluation batch (`proposed` primary latency across `n=100` runs in `latency_benchmark.json` = `32.747 ms`).*

---

## 2. Selection & Trade-Off Summary

- **Highest Accuracy & Rank Discrimination on Kermany Test:** `res_224` (`90.38%` Acc, `92.48%` F1, `0.9504` ROC-AUC), at `2.24×` more parameters (`6.81M`) and `2.30×` slower CPU latency (`71.48 ms`) than `150×150` models.
- **Best Accuracy/Efficiency Balance at `150×150` (`3.04M` params):** `low_dropout` (`0.1202` best ValLoss, `0.9932` ValAUC, `87.34%` Test Acc, `97.44%` Sens, `0.9497` Test ROC-AUC).
- **Primary Paper Baseline Fidelity:** `proposed` (`3,043,521` params, `SpatialDropout 0.20–0.40`, `83.97%` Test Acc, `96.92%` Sens `@0.50`, `97.69%` Sens `@0.35`, `0.9332` Test ROC-AUC).
- **Highest Adult Normal Specificity (Separate Multi-Dataset Experiment):** `multidataset` raises untouched NIH Clean Test specificity from `45.25%` (`proposed`) to `90.39%` (`Acc = 87.23%`) and Kermany Test Acc to `86.22%`, but collapses NIH adult Pneumonia sensitivity to `13.04%` (`3/23`) due to severe adult positive scarcity (`16` NIH Pneumonia images in training).
