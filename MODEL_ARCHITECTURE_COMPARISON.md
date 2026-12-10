# Model Architecture Comparison (Scratch vs. Pretrained Transfer Learning)

All eight models (`seed = 42`, PyTorch `2.12.0+cpu`, ITU-R BT.601 grayscale bicubic input) were evaluated under identical untouched Kermany Test (`n=624`) and untouched external validation cohorts (`NIH`, `IEEE8023`, `RSNA`, `CheXpert`).

Source files: [results/advanced/full_architecture_comparison.csv](results/advanced/full_architecture_comparison.csv), [results/advanced/architecture_comparison.png](results/advanced/architecture_comparison.png), [results/advanced/advanced_roc_curves.png](results/advanced/advanced_roc_curves.png), [results/advanced/advanced_pr_curves.png](results/advanced/advanced_pr_curves.png), [results/advanced/advanced_confusion_matrices.png](results/advanced/advanced_confusion_matrices.png).

---

## 1. Master Architecture Comparison Matrix

| Model Key | Architecture & Training Regime | Input | Total Params | Fine-Tuned Params | Kermany Test Acc `@0.50` | Prec `@0.50` | Sens `@0.50` | Spec `@0.50` | F1 `@0.50` | ROC-AUC | PR-AUC | Test ECE | Test Brier | CPU Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `proposed` | 4-Tier CNN (Scratch) | 150 | 3,043,521 | 3,043,521 | 83.97% | 81.12% | 96.92% | 62.39% | 88.32% | 0.9332 | 0.9526 | 0.1135 | 0.1184 | **31.094** |
| `res_224` | 4-Tier CNN (Scratch 224) | 224 | 6,811,841 | 6,811,841 | 90.38% | 90.44% | 94.62% | 83.33% | 92.48% | 0.9504 | 0.9647 | 0.0512 | 0.0784 | 71.484 |
| `scratch_focal_ls` | 4-Tier CNN (Scratch, Focal+LS) | 150 | 3,043,521 | 3,043,521 | 88.30% | 86.44% | 96.41% | 74.79% | 91.15% | 0.9490 | 0.9648 | 0.0835 | 0.0899 | 31.598 |
| `scratch_domgen` | 4-Tier CNN (Scratch, DomGen+Focal+LS) | 150 | 3,043,521 | 3,043,521 | 91.19% | 90.56% | 95.90% | 83.33% | 93.15% | 0.9524 | 0.9656 | 0.0850 | 0.0852 | 48.263 |
| `resnet18_tl` | ResNet18 (Pretrained, Std Augs) | 224 | 11,177,025 | 11,177,025 | 90.71% | 88.07% | 98.46% | 77.78% | 92.98% | 0.9724 | 0.9830 | 0.0759 | 0.0763 | 99.142 |
| **`resnet18_domgen`** | **ResNet18 (Pretrained, DomGen+LS)** | 224 | 11,177,025 | 11,177,025 | **94.23%** | **92.75%** | 98.46% | **87.18%** | **95.52%** | 0.9678 | 0.9745 | **0.0406** | **0.0509** | 117.179 |
| `efficientnet_b0_tl` | EfficientNet-B0 (Pretrained `B4-8`, DomGen+LS) | 224 | 4,008,829 | 3,943,099 | 89.10% | 85.94% | **98.72%** | 73.08% | 91.89% | 0.9608 | 0.9615 | 0.1011 | 0.0842 | 78.410 |
| `densenet121_tl` | DenseNet121 (Pretrained `B4+norm5`, DomGen+LS) | 224 | 6,954,881 | 2,161,153 | 89.90% | 87.07% | 98.46% | 75.64% | 92.42% | **0.9745** | **0.9838** | 0.0789 | 0.0740 | 169.983 |

*(Note: Training from scratch (`proposed`, `res_224`, `scratch_focal_ls`, `scratch_domgen`) used 12 epochs; pretrained ImageNet backbones converged in 5 epochs = 1 warmup + 4 fine-tune.)*

---

## 2. Multi-Cohort Performance Comparison

| Model Key | Kermany `IM-*` Spec (`n=69`) | Kermany `NORMAL2-*` Spec (`n=165`) | Kermany `@0.35` Sens / Spec | NIH Clean Acc / AUC (`n=1,575`) | RSNA Clean Acc / AUC (`n=400`) | IEEE8023 NonCOVID Acc / AUC (`n=208`) | CheXpert Absent Acc / AUC (`n=202`) | CheXpert Clean Acc / AUC (`n=34`, `8 pos`) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `proposed` *(scratch)* | 76.81% | 56.36% | 97.69% / 54.70% | 46.10% / 0.6491 | 78.50% / 0.8454 | 47.12% / 0.4667 | 47.52% / 0.6469 | 70.59% / 0.7837 |
| `res_224` *(scratch)* | 89.86% | 80.61% | 97.44% / 73.93% | 53.40% / 0.6633 | 78.75% / 0.8514 | 39.90% / 0.4678 | **69.80%** / 0.6959 | 82.35% / 0.8365 |
| `scratch_focal_ls` *(scratch)* | 88.41% | 69.09% | 97.69% / 61.97% | 51.30% / 0.6455 | 80.00% / 0.8524 | 43.27% / 0.4713 | 62.38% / 0.6804 | 82.35% / 0.8125 |
| `scratch_domgen` *(scratch)* | 95.65% | 78.18% | 98.46% / 66.67% | 47.24% / 0.6561 | 81.25% / 0.8869 | 52.88% / 0.4994 | 49.01% / 0.7004 | 79.41% / 0.8798 |
| `resnet18_tl` *(pretrained)* | 88.41% | 73.33% | 98.46% / 75.64% | 40.25% / 0.6574 | 73.25% / 0.9106 | 71.15% / 0.5383 | 57.92% / 0.7577 | **91.18%** / 0.9327 |
| **`resnet18_domgen`** *(pretrained)* | **97.10%** | **83.03%** | **98.97% / 83.76%** | **55.68% / 0.6934** | **83.75% / 0.9323** | 68.27% / 0.6371 | 36.63% / 0.6927 | **91.18% / 0.9808** |
| `efficientnet_b0_tl` *(pretrained)* | 86.96% | 67.27% | **99.49%** / 67.09% | 41.84% / 0.6428 | 78.00% / 0.9170 | **78.37% / 0.6696** | 27.23% / **0.7803** | 82.35% / **0.9808** |
| `densenet121_tl` *(pretrained)* | 95.65% | 67.27% | 98.72% / 69.23% | 46.29% / 0.6307 | 81.75% / 0.9282 | 71.63% / 0.6535 | 28.22% / 0.7397 | 85.29% / 0.9471 |

---

## 3. Comparative Assessment (Scratch vs. Pretrained)

1. **Overall Strongest Research Model: `resnet18_domgen`** — leads in Kermany Test accuracy (`94.23%`), specificity (`87.18%`), `NORMAL2-*` specificity (`83.03%`), F1 (`95.52%`), raw calibration (`ECE = 0.0406`, `Brier = 0.0509`), external RSNA AUC (`0.9323`, `p < 0.001` vs `proposed`), external NIH AUC (`0.6934`), and outer-border-masked stability (`0.9649`, `-0.0029` drop). Its CPU single-image latency (`117.18 ms`) is `3.77×` slower than `proposed` (`31.09 ms`), still fast enough for workstation single-scan inference (`~0.12s`).
2. **Highest Rank Discrimination on Kermany Test:** `densenet121_tl` (`ROC-AUC = 0.9745`, `PR-AUC = 0.9838`), followed closely by `resnet18_tl` (`0.9724`) and `resnet18_domgen` (`0.9678`). However, `densenet121_tl` has higher CPU latency (`169.98 ms`), worse calibration (`ECE = 0.0789`), and lower Kermany/NIH accuracy (`89.90%` / `46.29%`).
3. **Most Compact / Lightweight Domain-Gen Model:** Among scratch `150×150` models (`3.04M` params), **`scratch_domgen`** improves accuracy by `+7.22 pp` over `proposed` (`83.97% → 91.19%`), `ROC-AUC` (`0.9332 → 0.9524`), and RSNA AUC (`0.8454 → 0.8869`, `p < 0.001`), while keeping the original paper CNN topology intact.
4. **Baseline Preservation:** Per experimental protocol, original `proposed` (`saved_models/pneumonia_cnn_best.pth`) remains the preserved primary baseline in the CAD app by default; `resnet18_domgen` is documented as the verified research-grade upgrade candidate.
