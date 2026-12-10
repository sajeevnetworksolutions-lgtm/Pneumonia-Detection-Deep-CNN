# Manuscript Figure Index (`FIGURE_INDEX.md`)

All figures indexed below exist on disk in the repository, were inspected visually, and are generated directly from actual trained checkpoints and experimental logs without synthetic editing. Manuscript figures (`Fig. 1`–`Fig. 12`) are embedded directly into `research_paper.docx` and `research_paper.pdf`, while supplementary diagnostic figures (`Fig. S1`–`Fig. S20`) remain archived in `results/` for full reproducibility.

---

## Primary Manuscript Figures

| Fig. # | File Path | Resolution (px) | Generating Script | Manuscript Section | Caption / Empirical Scope |
| :---: | :--- | :---: | :--- | :---: | :--- |
| **Fig. 1** | [`Architecture_Diagram.png`](Architecture_Diagram.png) | `4470×2520` | Pre-existing synopsis diagram | Section 9 | End-to-end proposed 4-tier batch-normalized spatial-regularized CNN architecture (`150×150×1` input through `9×9×256` flatten `20,736` and `Dense(128)+BN+Dropout(0.40)`). *Discrepancy note: legacy Box 1 caption reads 5,863 images (`1,590` Normal), whereas SHA-256 disk audit verifies exactly `5,856` Kermany radiographs (`1,583` Normal).* |
| **Fig. 2** | [`results/loss_curve.png`](results/loss_curve.png) | `1200×750` | `evaluate.py` / `train.py` | Section 13 | Training and patient-grouped validation weighted BCE loss over 12 epochs for the baseline `proposed` CNN (`best_epoch=7`, `best_val_loss=0.1342`). |
| **Fig. 3** | [`results/ablation_comparison.png`](results/ablation_comparison.png) | `1500×750` | `evaluate.py` | Section 13 | Cycle 1 architectural ablation comparison on the untouched Kermany Official Test set (`n=624`, `@0.50`) comparing `proposed`, `no_bn`, `no_dropout`, `low_dropout`, and `res_224`. |
| **Fig. 4** | [`results/advanced/architecture_comparison.png`](results/advanced/architecture_comparison.png) | `1950×825` | `generate_stats_and_plots.py` | Section 13 | Unified 8-architecture comparison across Kermany Test Accuracy (`@0.50`), Kermany Test ROC-AUC, RSNA Clean ROC-AUC, and NIH Clean ROC-AUC. |
| **Fig. 5** | [`results/advanced/advanced_confusion_matrices.png`](results/advanced/advanced_confusion_matrices.png) | `2250×1140` | `generate_stats_and_plots.py` | Section 13 | Confusion matrices on the untouched Kermany Official Test set (`n=624`, `@0.50`) across the 7 evaluated model configurations (excluding intermediate `scratch_focal_ls`). |
| **Fig. 6** | [`results/advanced/advanced_roc_curves.png`](results/advanced/advanced_roc_curves.png) | `2400×750` | `generate_stats_and_plots.py` | Section 14 | Multi-architecture ROC curves evaluated on Kermany Official Test (`n=624`), RSNA Clean (`n=400`), and NIH Clean (`n=1,575`). |
| **Fig. 7** | [`results/advanced/advanced_pr_curves.png`](results/advanced/advanced_pr_curves.png) | `1800×750` | `generate_stats_and_plots.py` | Section 14 | Precision-Recall curves and Average Precision (`AP`) scores on Kermany Official Test (`n=624`) and RSNA Clean (`n=400`). |
| **Fig. 8** | [`results/cross_dataset_comparison.png`](results/cross_dataset_comparison.png) | `1500×750` | `evaluate.py` | Section 14 | Baseline `proposed` CNN zero-retraining cross-dataset generalization across Kermany Test, NIH CXR-14 Clean, RSNA Stage 2 (`Opacity vs Normal`), and CheXpert Val (`Pneu vs Absent`). |
| **Fig. 9** | [`results/advanced/advanced_reliability_diagrams.png`](results/advanced/advanced_reliability_diagrams.png) | `2100×1200` | `generate_stats_and_plots.py` | Section 15 | Pre- and post-Temperature-Scaling reliability diagrams and ECE on Kermany Official Test (`n=624`) for 6 representative scratch and pretrained models. |
| **Fig. 10** | [`results/advanced/robustness_heatmap.png`](results/advanced/robustness_heatmap.png) | `2100×900` | `advanced_robustness.py` | Section 17 | Stress-test robustness heatmap (`Acc @0.50` and `ROC-AUC`) across 12 photometric, resolution, noise, compression, crop, and acquisition perturbations (`n=100` stratified Kermany Test). |
| **Fig. 11** | [`results/advanced/shortcut_masking_comparison.png`](results/advanced/shortcut_masking_comparison.png) | `1800×750` | `generate_stats_and_plots.py` | Section 18 | Shortcut masking probe on Kermany Test (`n=624`) comparing full-image AUC against outer-15% border zero-masking and central-60% lung-box zero-masking across all 8 architectures. |
| **Fig. 12** | [`results/advanced/gradcam_proposed_vs_resnet18_domgen.png`](results/advanced/gradcam_proposed_vs_resnet18_domgen.png) | `2947×2447` | `make_gradcam_compare.py` | Section 18 | Side-by-side Grad-CAM saliency comparison between `proposed` (`18×18` Conv Block 4) and `resnet18_domgen` (`7×7` `layer4[-1]`) on `person139_bacteria_664.jpeg` (TP), `NORMAL2-IM-0285-0001.jpeg` (FP recovered to TN), and `IM-0022-0001.jpeg` (shared shortcut FP). |

---

## Supplementary Archival Figures (Not Embedded in Main Print Layout)

| Ref # | File Path | Resolution (px) | Description |
| :--- | :--- | :---: | :--- |
| **Fig. S1** | [`results/accuracy_curve.png`](results/accuracy_curve.png) | `1200×750` | Baseline `proposed` 12-epoch training vs. patient-grouped validation accuracy curve. |
| **Fig. S2** | [`results/roc_curves.png`](results/roc_curves.png) | `1050×750` | Cycle 1 multi-cohort ROC curves for `proposed`. |
| **Fig. S3** | [`results/pr_curves.png`](results/pr_curves.png) | `1050×750` | Cycle 1 multi-cohort PR curves for `proposed`. |
| **Fig. S4** | [`results/confusion_matrices.png`](results/confusion_matrices.png) | `1500×630` | Cycle 1 Kermany Test confusion matrices for `proposed` (`@0.50` vs. `@0.35`). |
| **Fig. S5–S14** | [`results/no_bn_loss_curve.png`](results/no_bn_loss_curve.png), `*_accuracy_curve.png` (`no_bn`, `no_dropout`, `low_dropout`, `res_224`, `multidataset`) | `1200×750` each | Individual Cycle 1 training & validation loss/accuracy trajectories (`10` PNGs total). |
| **Fig. S15** | [`results/advanced/confidence_distributions.png`](results/advanced/confidence_distributions.png) | `1200×675` | Predicted probability histogram for `proposed` on Kermany Test (`n=624`) highlighting extreme confidence concentration and `@0.35`/`@0.50` thresholds. |
| **Fig. S16** | [`results/advanced/reliability_diagrams.png`](results/advanced/reliability_diagrams.png) | `2250×675` | Cycle 1 Phase 1 reliability diagrams across ablation models + external baseline. |
| **Fig. S17–S20** | [`results/gradcam_examples/`](results/gradcam_examples/gradcam_manifest.json) (`TP`, `TN`, `FP`, `FN`) | `1338–2286×388` | Individual 3-panel Original \| Heatmap \| Overlay Grad-CAM examples exported for `proposed`. |
