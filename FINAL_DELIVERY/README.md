# Final Delivery Package (`FINAL_DELIVERY/`)

**Project:** Automated Pneumonia Detection from Chest Radiographs Using Deep CNNs with Batch-Normalized Spatial Regularization  
**Canonical Repository:** `https://github.com/sajeevnetworksolutions-lgtm/Pneumonia-Detection-Deep-CNN`  
**Classification:** Academic M.Tech Research Prototype — **Not Clinically Validated**

---

## Directory Contents

| Artifact Path | Purpose |
| :--- | :--- |
| [`research_paper.pdf`](research_paper.pdf) | Complete 27-page compiled 22-section research manuscript (`12` verified tables, `12` embedded figures). |
| [`research_paper.docx`](research_paper.docx) | Editable Microsoft Word format of the complete research manuscript. |
| [`INSTALLATION_AND_EXECUTION_GUIDE.md`](INSTALLATION_AND_EXECUTION_GUIDE.md) | Step-by-step setup, dataset download, startup, workflow verification, and troubleshooting guide. |
| [`MODEL_CHECKPOINT_INVENTORY.md`](MODEL_CHECKPOINT_INVENTORY.md) | Exact inventory (`bytes`, `SHA-256`, Git tracking status) and regeneration commands for all `19` checkpoint files across Cycle 1 and Cycle 2. |
| [`FINAL_VERIFICATION_REPORT.md`](FINAL_VERIFICATION_REPORT.md) | End-to-end empirical verification of automated tests (`13/13`), manuscript audit (`293/293`), and live Light-Mode FastAPI workflow (`proposed` + `resnet18_domgen`). |
| [`docs/README.md`](docs/README.md) | Repository overview, architecture, API reference, and execution commands. |
| [`docs/FINAL_RESEARCH_RESULTS.md`](docs/FINAL_RESEARCH_RESULTS.md) | Consolidated Cycle 2 8-architecture synthesis and best-model justification. |
| [`docs/DISCREPANCY_REGISTER.md`](docs/DISCREPANCY_REGISTER.md) | Transparent log of differences between initial proposal numbers/claims and empirical disk audits. |
| [`docs/REFERENCES.md`](docs/REFERENCES.md) | Verified bibliographic citations (`[1]`–`[22]`). |
| [`docs/FIGURE_INDEX.md`](docs/FIGURE_INDEX.md) | Complete index and resolutions of all primary and supplementary research figures. |
| [`screenshots/01_diagnostic_cockpit_resnet18_domgen.png`](screenshots/01_diagnostic_cockpit_resnet18_domgen.png) | Live Light-Mode Diagnostic Cockpit running `resnet18_domgen` (`224×224`, `τ=0.35`, `P=97.9%` on `sample_pneumonia_cxr.jpeg`) with Research Prototype Notice banner and Grad-CAM overlay. |
| [`screenshots/02_evaluation_roc_pr_confusion.png`](screenshots/02_evaluation_roc_pr_confusion.png) | Live Light-Mode Evaluation tab showing ROC (`0.9332`), PR (`0.9526`), dynamic `2×2` confusion matrix (`n=624`), and threshold sweep. |
| [`screenshots/03_multidataset_manifest_audit.png`](screenshots/03_multidataset_manifest_audit.png) | Live Light-Mode Multi-Dataset & Manifest Audit panel (`0` cross-split leaks, `0` cross-dataset overlaps, `5` acquired cohorts + restricted MIMIC-CXR v2.0 documentation). |
