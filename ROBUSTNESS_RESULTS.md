# Robustness Stress-Testing Results

This report evaluates sensitivity across **12 deterministic acquisition, photometric, compression, noise, resolution, and cropping perturbations** on a balanced stratified Kermany Official Test sample (**`n=100`**: `50` Normal, `50` Pneumonia; pre-capped at `320px` longest edge before perturbation, `seed = 42`).

Source artifacts: [results/advanced/robustness_results.csv](results/advanced/robustness_results.csv), [results/advanced/robustness_results.json](results/advanced/robustness_results.json), [results/advanced/robustness_heatmap.png](results/advanced/robustness_heatmap.png).

---

## 1. Accuracy (`@0.50`) Across 12 Perturbations (`%`, `n=100` Stratified)

| Perturbation | `proposed` | `res_224` | `scratch_domgen` | `resnet18_domgen` | `efficientnet_b0_tl` | `densenet121_tl` |
|---|---:|---:|---:|---:|---:|---:|
| **Clean Baseline** | 87.0 | 93.0 | 91.0 | **94.0** | 83.0 | 86.0 |
| Brightness (`+0.15`) | 85.0 (`-2.0`) | 87.0 (`-6.0`) | **94.0** (`+3.0`) | **94.0** (`0.0`) | 85.0 (`+2.0`) | 86.0 (`0.0`) |
| Brightness (`-0.15`) | 82.0 (`-5.0`) | 87.0 (`-6.0`) | 90.0 (`-1.0`) | **94.0** (`0.0`) | 82.0 (`-1.0`) | 87.0 (`+1.0`) |
| Contrast (`0.65x`) | 87.0 (`0.0`) | 77.0 (`-16.0`) | 87.0 (`-4.0`) | **95.0** (`+1.0`) | 81.0 (`-2.0`) | 81.0 (`-5.0`) |
| Contrast (`1.40x`) | 86.0 (`-1.0`) | 91.0 (`-2.0`) | 92.0 (`+1.0`) | **93.0** (`-1.0`) | 84.0 (`+1.0`) | 88.0 (`+2.0`) |
| Low Resolution (`64px`) | 77.0 (`-10.0`) | 66.0 (`-27.0`) | **90.0** (`-1.0`) | 89.0 (`-5.0`) | 82.0 (`-1.0`) | 82.0 (`-4.0`) |
| Gaussian Noise (`sigma=0.05`) | 72.0 (`-15.0`) | 87.0 (`-6.0`) | 88.0 (`-3.0`) | **93.0** (`-1.0`) | 80.0 (`-3.0`) | 90.0 (`+4.0`) |
| JPEG Compression (`Q=20`) | 88.0 (`+1.0`) | 92.0 (`-1.0`) | 91.0 (`0.0`) | **94.0** (`0.0`) | 93.0 (`+10.0`) | 87.0 (`+1.0`) |
| Center Crop (`85%` FOV) | 72.0 (`-15.0`) | 85.0 (`-8.0`) | 80.0 (`-11.0`) | **86.0** (`-8.0`) | 68.0 (`-15.0`) | 74.0 (`-12.0`) |
| Off-Center Edge Crop (`10%`) | 71.0 (`-16.0`) | 87.0 (`-6.0`) | 88.0 (`-3.0`) | **92.0** (`-2.0`) | 75.0 (`-8.0`) | 85.0 (`-1.0`) |
| Acq. Gamma `1.35` + Offset | 90.0 (`+3.0`) | 91.0 (`-2.0`) | 88.0 (`-3.0`) | **94.0** (`0.0`) | 83.0 (`0.0`) | 86.0 (`0.0`) |
| Acq. CLAHE Standardized | 87.0 (`0.0`) | 84.0 (`-9.0`) | 87.0 (`-4.0`) | **95.0** (`+1.0`) | 87.0 (`+4.0`) | 89.0 (`+3.0`) |
| **Mean Across 12 Conditions** | **82.33%** | **86.33%** | **89.67%** | **92.75%** | **82.00%** | **85.08%** |
| **Worst Drop (`vs Clean`)** | `-16.0%` | `-27.0%` | `-11.0%` | **`-8.0%`** | `-15.0%` | `-12.0%` |

---

## 2. ROC-AUC Summary Across Perturbations (`n=100` Stratified)

| Model | Clean AUC | Mean AUC (12 Cond.) | Worst Perturbation AUC | Gaussian Noise AUC | Low-Res `64px` AUC | Center Crop `85%` AUC | Edge Crop `10%` AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `proposed` | 0.9452 | 0.9341 | `0.8936` (Center Crop) | 0.9116 | 0.9448 | 0.8936 | 0.9192 |
| `res_224` | **0.9600** | 0.9514 | `0.9240` (Noise) | 0.9240 | 0.9428 | 0.9460 | 0.9512 |
| `scratch_domgen` | 0.9596 | **0.9577** | **`0.9428`** (Center Crop) | 0.9560 | 0.9568 | 0.9428 | 0.9508 |
| **`resnet18_domgen`** | 0.9560 | **0.9591** | **`0.9464`** (CLAHE) | **0.9776** | **0.9592** | **0.9656** | **0.9644** |
| `efficientnet_b0_tl` | 0.9520 | 0.9410 | `0.8784` (Center Crop) | 0.8976 | 0.9476 | 0.8784 | 0.9200 |
| `densenet121_tl` | 0.9532 | 0.9521 | `0.9220` (Low-Res 64) | 0.9616 | 0.9220 | 0.9576 | 0.9516 |

---

## 3. Key Robustness Takeaways

1. **Baseline Vulnerability Exposed:** Original `proposed` (`150×150`) drops `-15` to `-16 pp` under Gaussian noise, center crop, and off-center edge crop; `res_224` (`224×224`) drops `-27 pp` (`93% → 66%`, `Spec: 88% → 32%`) under `64px` low-resolution blur and `-16 pp` under low contrast.
2. **Domain-Gen Augmentations Dramatically Stabilize Both Scratch & Pretrained Models:**
   - **`resnet18_domgen`** maintains **`92.75%` mean accuracy** and **`0.9591` mean ROC-AUC** across all 12 perturbations (`0.0%` degradation under brightness shifts, JPEG `Q=20`, and Gamma/border offset; `-1.0%` under Gaussian noise and high contrast; max drop `-8.0%` only on tight `85%` crop, where specificity dropped `88% → 72%` while `ROC-AUC` increased to `0.9656`).
   - Among lightweight `150×150` models, **`scratch_domgen`** raises mean perturbed accuracy by `+7.34 pp` over `proposed` (`82.33% → 89.67%`) and keeps `Low Resolution 64px` at `90.0%` (`-1.0%`) vs `proposed`'s `77.0%` (`-10.0%`).
3. **Methodology Note:** Using a compact `n=100` stratified pre-capped (`320px`) benchmark enabled exact testing of all 6 architectures and 12 perturbations within CPU runtime constraints (`robustness_results.csv`).
