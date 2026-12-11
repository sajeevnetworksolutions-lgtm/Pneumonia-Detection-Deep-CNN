# Installation and Execution Guide

## 1. System Prerequisites

| Requirement | Verified Configuration |
| :--- | :--- |
| **OS** | Windows 10 / 11 (compatible with Linux / macOS) |
| **Python** | Python `3.11+` (`3.11.2` verified) |
| **Compute** | 8-core CPU (`PyTorch 2.12.0+cpu`); optional CUDA GPU for accelerated retraining |
| **Disk Space** | ~`150 MB` for repository + tracked checkpoints (`proposed`, `resnet18_domgen`); ~`5–10 GB` extra if downloading all external CXR cohorts |

---

## 2. Environment Installation

```bash
git clone https://github.com/sajeevnetworksolutions-lgtm/Pneumonia-Detection-Deep-CNN.git
cd Pneumonia-Detection-Deep-CNN
pip install -r requirements.txt
```

*Note: `tensorflow` is intentionally optional; [model_torch.py](../model_torch.py) provides the active PyTorch 2.x implementation, while [model_keras.py](../model_keras.py) provides structural Keras parity.*

---

## 3. Running the Live CAD Workstation (Recommended Demo Flow)

Both the baseline `proposed` (`150×150`) and Cycle 2 best `resnet18_domgen` (`224×224`) checkpoints are included in Git, so you can launch the workstation immediately after `pip install -r requirements.txt`:

```bash
python -u run.py
```

Open **http://127.0.0.1:8000** in a desktop browser (`Light Mode UI`).

### Step-by-Step Demonstration Workflow
1. **Confirm Disclaimer & Model Status:** Verify the yellow **RESEARCH PROTOTYPE NOTICE** banner and header checkpoint status pill.
2. **Upload or Select a Radiograph:** Click **Upload Chest X-Ray** (`png`/`jpg`/`jpeg`/`bmp`/`webp`) or pick any sample radiograph below the viewport.
3. **Switch Architecture Variants:** Use the model selector dropdown (`#modelVariantSelect`):
   - `Model: Proposed 4-Tier CNN (150x150)` — Cycle 1 faithful paper baseline (`3,043,521` params, Conv Block 4 Grad-CAM)
   - `Cycle 2 Best: ResNet18 DomGen (224x224)` — Best overall Cycle 2 model (`11,177,025` params, Stage 4 `layer4[-1]` Grad-CAM)
   - Ablation options (`res_224`, `no_bn`, `no_dropout`, `low_dropout`) if regenerated locally
4. **Adjust Threshold & Inspect Grad-CAM:** Toggle between `Default (τ=0.50)` and `Paper Triage (τ=0.35)` or scrub the threshold slider (`0.10–0.90`). Inspect `Grad-CAM Overlay`, `Heatmap Only`, and `Side-by-Side (3-Panel)` views or export the 3-panel PNG.
5. **Generate Printable Prediction Report:** Click **Printable Prediction Report (HTML/PDF)** and print/save as PDF.

---

## 4. Dataset Acquisition & Offline Pipeline Commands

If you want to re-acquire datasets locally (`data/` is gitignored):

```bash
# Acquire public Kermany, NIH ChestX-ray14 subset, IEEE8023, RSNA Stage 2, CheXpert Val & build manifests
python dataset_manager.py

# Optional full Kaggle download instructions (user ~/.kaggle/kaggle.json required) & MIMIC-CXR DUA guide
python download_kaggle_full.py --show-restricted-guides
```

Reproducing offline evaluation, statistics, manuscript builds, and automated checks (without retraining):

```bash
python -u test_suite.py                 # 13 unit, split, API & resnet18_domgen integration tests
python audit_manuscript.py              # 293 automated CSV/JSON/DOCX/PDF consistency checks
python build_manuscript_docs.py         # Rebuild research_paper.docx & research_paper.pdf from research_paper.md
python generate_stats_and_plots.py      # Regenerate Cycle 2 statistical tests & publication plots
```

---

## 5. Troubleshooting

| Symptom | Cause | Resolution |
| :--- | :--- | :--- |
| **`HTTP 404` or `[Checkpoint Missing Locally]` on ablation options** | Secondary ablation checkpoints (`saved_models/*/`) are gitignored | Select `proposed` or `resnet18_domgen` (tracked in Git), or regenerate optional models via `python train.py --exp <name>`. |
| **Dataset sample cards empty on fresh clone** | Raw image archives (`data/`) are not committed to Git | Run `python dataset_manager.py`, or upload your own test chest radiograph via **Upload Chest X-Ray**. |
| **Port `8000` already in use** | Another Uvicorn process is already bound to `127.0.0.1:8000` | Stop the existing Python process or launch on another port via `uvicorn app:app --host 127.0.0.1 --port 8001`. |
| **Stale browser stylesheet or JS cache** | Older dark-mode session cached | Perform a hard refresh (`Ctrl+F5`) or open in an incognito/fresh tab. |
