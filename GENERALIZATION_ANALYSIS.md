# Deep Generalization, Confidence Intervals, & Shortcut Analysis

Sources: [domain_shift_profiles.csv](results/advanced/domain_shift_profiles.csv), [bootstrap_cis_and_stats.csv](results/advanced/bootstrap_cis_and_stats.csv), [statistical_significance_tests.csv](results/advanced/statistical_significance_tests.csv), [shortcut_masking_all_models.csv](results/advanced/shortcut_masking_all_models.csv), [top_fp_fn_audit.csv](results/advanced/top_fp_fn_audit.csv), [shortcut_masking_comparison.png](results/advanced/shortcut_masking_comparison.png).

---

## 1. Why Kermany Performance Exceeds External Cohorts

1. **Pediatric vs. Adult Acquisition Shift (`domain_shift_profiles.csv`):**
   - `Kermany Train/Test` (`n=5,216 / 624`): Pediatric AP radiographs, wide framing (`Aspect = 1.405–1.452`), darker lateral borders (`Outer_Border_Mean = 0.3638–0.3671`, `Center_Border_Delta = 0.1871–0.1892`), and high positivity (`74.29% / 62.50%`).
   - `NIH CXR-14` (`n=3,009`) & `RSNA Stage 2` (`n=600`): Adult square radiographs (`1024×1024`, `Aspect = 1.000`), brighter outer regions (`Outer_Border_Mean = 0.4288–0.4397`, `Delta = 0.0881–0.0962`), and `1.30%` overall Pneumonia positivity in NIH.
   - `IEEE8023 COVID-19` (`n=697`): Portable/ICU-heavy multi-center collection with elevated black-level floor (`P05 = 0.1671` vs `0.0491` Kermany Test) and nearly flat center-to-border contrast (`Delta = 0.0330`).
   - `CheXpert Val` (`n=202`): Lower spatial dimensions (`390×320`) with sharpest edge contrast (`Laplacian_Var = 2237.9`, `P95 = 0.9525`) and `3.96%` positivity.
2. **Label Definition Mismatches:** Kermany labels binary pediatric normal vs bacterial/viral pneumonia (`0` competing thoracic conditions). NIH (`15` multi-label diseases) and CheXpert (`14` observations) contain edema, effusion, consolidation, and infiltration that trigger positive predictions (`66.81%` FP rate on NIH non-pneumonia pathologies for `proposed`).
3. **Patient-Level Verification:** Official Kermany Train/Test share **0** patient series (`dataset_summary.json`); our `StratifiedGroupKFold` (`4,325` train / `865` val) keeps multi-scan pediatric series (`1.43–1.46` images/patient) strictly separated and deduplicated `26` intra-train exact SHA-256 duplicates.

---

## 2. Bootstrap 95% Confidence Intervals & Investigation of High Validation / CheXpert AUCs

Selected 95% CIs (`1,000` bootstrap resamples, `seed=42`, `bootstrap_cis_and_stats.csv`):

| Cohort (`n`, `Pos / Neg`) | `proposed` AUC (`95% CI`) | `res_224` AUC (`95% CI`) | `scratch_domgen` AUC (`95% CI`) | `resnet18_domgen` AUC (`95% CI`) | `densenet121_tl` AUC (`95% CI`) |
|---|---|---|---|---|---|
| `Kermany_Val` (`865`, `642/223`) | `0.9891` `[0.9833, 0.9943]` | `0.9845` `[0.9776, 0.9909]` | `0.9833` `[0.9756, 0.9905]` | `0.9975` `[0.9955, 0.9990]` | `0.9939` `[0.9902, 0.9969]` |
| `Kermany_Test` (`624`, `390/234`) | `0.9332` `[0.9124, 0.9524]` | `0.9504` `[0.9320, 0.9676]` | `0.9524` `[0.9343, 0.9685]` | `0.9678` `[0.9499, 0.9817]` | **`0.9745`** `[0.9620, 0.9847]` |
| `NIH_Clean` (`1,575`, `39/1,536`) | `0.6491` `[0.5707, 0.7232]` | `0.6633` `[0.5975, 0.7284]` | `0.6561` `[0.5815, 0.7264]` | **`0.6934`** `[0.6286, 0.7512]` | `0.6307` `[0.5512, 0.7006]` |
| `RSNA_Clean` (`400`, `200/200`) | `0.8454` `[0.8020, 0.8817]` | `0.8514` `[0.8114, 0.8886]` | `0.8869` `[0.8511, 0.9187]` | **`0.9323`** `[0.9059, 0.9552]` | `0.9282` `[0.9020, 0.9520]` |
| `IEEE8023_NonCOVID` (`208`, `190/18`) | `0.4667` `[0.3163, 0.6319]` | `0.4678` `[0.3210, 0.6157]` | `0.4994` `[0.3554, 0.6432]` | `0.6371` `[0.4772, 0.7835]` | `0.6535` `[0.5121, 0.7808]` |
| `CheXpert_Absent` (`202`, `8/194`) | `0.6469` `[0.4540, 0.8455]` | `0.6959` `[0.4915, 0.8920]` | `0.7004` `[0.5255, 0.8756]` | `0.6927` `[0.5563, 0.8183]` | `0.7397` `[0.5860, 0.8796]` |
| `CheXpert_Clean` (`34`, `8/26`) | `0.7837` `[0.5961, 0.9250]` | `0.8365` `[0.6507, 0.9789]` | `0.8798` `[0.7580, 0.9760]` | `0.9808` `[0.9249, 1.0000]` | `0.9471` `[0.8620, 1.0000]` |

**Why `Kermany_Val` (`0.9975`) and `CheXpert_Clean` (`0.9808`) AUCs Are High:**
1. **`Kermany_Val` (`n=865`)** shares the exact Train scanner/collimation distribution (`74.2%` Pneumonia, `55.5%` `NORMAL2-*` among Normals), unlike Official Test (`62.5%` Pneumonia, `70.5%` `NORMAL2-*`).
2. **`CheXpert_Clean` (`n=34`)** contains only **`8` positive scans** (`26` `No Finding`), excluding `168` other abnormal CheXpert radiographs. Notice the massive drop once non-pneumonia thoracic findings are included (`CheXpert_Absent n=202`: `resnet18_domgen` drops `0.9808 → 0.6927`, CI `[0.5563, 0.8183]`), and `1` bootstrap failed to sample both classes (`valid_bootstraps=999`). Small positive counts (`n=8` CheXpert, `n=39` NIH, `n=18` IEEE8023 `No Finding`) yield wide uncertainty intervals (`NIH ΔAUC = +0.0443, p = 0.248` is **not** statistically significant vs `proposed`, whereas `Kermany` and `RSNA ΔAUC` improvements **are** statistically significant at `p ≤ 0.014`).

---

## 3. Outer-Border Masking, Shortcut Learning & Grad-CAM Verification (`shortcut_masking_all_models.csv`)

| Model | Full AUC | Outer-15% Border Masked AUC (`ΔAUC Drop`) | Border-Masked Spec `@0.50` | Central-60% Lung Masked AUC (`Only Border`) | Grad-CAM Grid (Uniform Baseline) | Observed TP Central Lung Grad-CAM Mass |
|---|---:|---:|---:|---:|---|---:|
| `proposed` | 0.9332 | `0.7664` (`-0.1668`) | 22.22% | 0.8386 | `18×18` (`0.5216`) | `0.4455` (`< uniform`) |
| `res_224` | 0.9504 | `0.8460` (`-0.1044`) | 77.78% | 0.8961 | `28×28` (`0.4605`) | `0.4326` |
| `scratch_focal_ls` | 0.9490 | `0.7373` (`-0.2117`) | 85.04% | 0.8921 | `18×18` (`0.5216`) | `0.4982` |
| `scratch_domgen` | 0.9524 | `0.8654` (`-0.0870`) | 21.37% | 0.8858 | `18×18` (`0.5216`) | `0.5090` |
| `resnet18_tl` | 0.9724 | `0.9604` (`-0.0120`) | 28.63% | 0.9347 | `7×7` (`0.3265`) | `0.3631` (`> uniform`) |
| **`resnet18_domgen`** | 0.9678 | **`0.9649` (`-0.0029`)** | **73.08%** | 0.8961 | `7×7` (`0.3265`) | `0.3589` (`> uniform`) |
| `efficientnet_b0_tl` | 0.9608 | **`0.9680` (`+0.0072`)** | **73.93%** | 0.9311 | `7×7` (`0.3265`) | `0.3336` (`> uniform`) |
| `densenet121_tl` | 0.9745 | `0.9354` (`-0.0391`) | 47.01% | 0.9379 | `7×7` (`0.3265`) | **`0.4352` (`>> uniform`)** |

**Important Interpretation Guardrail:**
- Scratch models (`proposed`, `scratch_focal_ls`, `res_224`) drop `-0.104` to `-0.212` AUC when the outer 15% border is zeroed, confirming heavy reliance on outer framing/border brightness cues. Domain-generalized pretrained models (`resnet18_domgen`: `-0.0029`, `efficientnet_b0_tl`: `+0.0072`) retain discrimination AND specificity (`73.08–73.93%`) when the outer 15% border is masked, and show central Grad-CAM attribution above their uniform grid area baselines (`densenet121_tl`: `0.4352` vs `0.3265`).
- **Why Masking Does NOT Prove Absence of Shortcuts:** When the central 60% lung box is masked (`Only Border AUC`), **all models—including `resnet18_domgen` (`0.8961`) and `densenet121_tl` (`0.9379`)—still achieve high AUC** because lateral lung bases, costophrenic angles, rib cage aspect framing, and diaphragm contours extend into the outer 20% ring. Thus, rectangular border masking demonstrates reduced sensitivity to outer-edge artifacts rather than strict anatomical pulmonary causality; true lung-masking requires validated thoracic segmentation masks (e.g., U-Net JSRT/Montgomery masks).
