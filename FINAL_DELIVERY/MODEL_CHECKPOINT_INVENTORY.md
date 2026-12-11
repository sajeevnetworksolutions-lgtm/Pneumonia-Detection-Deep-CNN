# Model & Checkpoint Inventory (`MODEL_CHECKPOINT_INVENTORY.md`)

All checkpoints in `saved_models/` were trained deterministically (`seed = 42`) on patient-grouped Kermany Pediatric CXR splits (`n = 4,325` train / `n = 865` val, `0` cross-split leaks).

---

## 1. GitHub Availability & Size Governance

Because GitHub warns above `50 MB` and rejects blobs above `100 MB` (and retaining optimizer resume states exceeds `390 MB` unnecessarily), `.gitignore` tracks the **two essential demonstrable checkpoints** cleanly (`54.34 MB` combined) while excluding secondary ablations and optimizer states:

- **Included Directly in Canonical Git Repository (`git clone` Ready):**
  1. `saved_models/pneumonia_cnn_best.pth` (`11.63 MB`, `12,192,141` bytes) — **Baseline `proposed`** (`150×150`, `3,043,521` params).
  2. `saved_models/advanced/resnet18_domgen/best_model.pth` (`42.71 MB`, `44,789,133` bytes) — **Cycle 2 Best `resnet18_domgen`** (`224×224`, `11,177,025` params).
- **No Silent Substitution Guarantee (`app.py`):** If any non-baseline optional variant is requested when its `.pth` file is absent locally, `/api/diagnose` returns `HTTP 404` with clear restoration instructions rather than substituting `proposed`.

---

## 2. Complete Checkpoint Manifest (`19` Files Verified on Workstation Disk)

| Relative Path | Size (Bytes / MB) | SHA-256 (Prefix) | Git Status | Role & Regeneration Command |
| :--- | :---: | :---: | :---: | :--- |
| `saved_models/pneumonia_cnn_best.pth` | `12,192,141` (`11.63 MB`) | `4e9eb2cd0a170b49` | **Tracked** | Primary Cycle 1 `proposed` baseline (`python train.py --exp proposed --epochs 12 --seed 42`) |
| `saved_models/advanced/resnet18_domgen/best_model.pth` | `44,789,133` (`42.71 MB`) | `89547b0d50c7c1fb` | **Tracked** | Best Cycle 2 model (`python advanced_experiments.py --exp resnet18_domgen`) |
| `saved_models/proposed/best_model.pth` | `12,191,733` (`11.63 MB`) | `d3665b40b9e4764b` | Gitignored | Same `proposed` best weights (`python train.py --exp proposed`) |
| `saved_models/proposed/last_checkpoint.pth` | `24,380,328` (`23.25 MB`) | `0cc6f8ebaadce8e7` | Gitignored | Epoch 12 optimizer state (`--resume` support) |
| `saved_models/no_bn/best_model.pth` | `12,174,901` (`11.61 MB`) | `0d767ab71e656048` | Gitignored | Cycle 1 No-BatchNorm ablation (`python train.py --exp no_bn --epochs 12 --seed 42`) |
| `saved_models/no_bn/last_checkpoint.pth` | `24,352,775` (`23.22 MB`) | `be671f54dd154635` | Gitignored | Cycle 1 No-BatchNorm resume state |
| `saved_models/no_dropout/best_model.pth` | `12,191,797` (`11.63 MB`) | `a3be6881ae899d20` | Gitignored | Cycle 1 No-Dropout ablation (`python train.py --exp no_dropout --epochs 12 --seed 42`) |
| `saved_models/no_dropout/last_checkpoint.pth` | `24,380,328` (`23.25 MB`) | `afef0812462de76e` | Gitignored | Cycle 1 No-Dropout resume state |
| `saved_models/low_dropout/best_model.pth` | `12,191,797` (`11.63 MB`) | `6a9411bc3372cefa` | Gitignored | Cycle 1 Low-Dropout ablation (`python train.py --exp low_dropout --epochs 12 --seed 42`) |
| `saved_models/low_dropout/last_checkpoint.pth` | `24,380,328` (`23.25 MB`) | `76259556758f4b7c` | Gitignored | Cycle 1 Low-Dropout resume state |
| `saved_models/res_224/best_model.pth` | `27,265,013` (`26.00 MB`) | `05da01f39136c0a4` | Gitignored | Cycle 1 `224×224` CNN ablation (`python train.py --exp res_224 --epochs 12 --seed 42`) |
| `saved_models/res_224/last_checkpoint.pth` | `54,526,888` (`52.00 MB`) | `12169797cc2b42ce` | Gitignored | Cycle 1 `224×224` resume state |
| `saved_models/multidataset/best_model.pth` | `12,191,797` (`11.63 MB`) | `e7f1e8d9df938c96` | Gitignored | Exploratory `Kermany+NIH` run (`python optional_multidataset.py`) |
| `saved_models/multidataset/last_checkpoint.pth` | `24,380,008` (`23.25 MB`) | `25df17899ceac38a` | Gitignored | Exploratory multi-dataset Epoch 8 state |
| `saved_models/advanced/scratch_focal_ls/best_model.pth` | `12,192,117` (`11.63 MB`) | `cd65582fe3089da1` | Gitignored | Cycle 2 Scratch Focal+LS (`python advanced_experiments.py --exp scratch_focal_ls`) |
| `saved_models/advanced/scratch_domgen/best_model.pth` | `12,192,117` (`11.63 MB`) | `7d8e0b8dacac1546` | Gitignored | Cycle 2 Scratch DomGen (`python advanced_experiments.py --exp scratch_domgen`) |
| `saved_models/advanced/resnet18_tl/best_model.pth` | `44,789,133` (`42.71 MB`) | `251afa10dff63f9e` | Gitignored | Cycle 2 Standard ResNet18 (`python advanced_experiments.py --exp resnet18_tl`) |
| `saved_models/advanced/efficientnet_b0_tl/best_model.pth` | `16,337,467` (`15.58 MB`) | `38fc70442fdc5408` | Gitignored | Cycle 2 EfficientNet-B0 (`python advanced_experiments.py --exp efficientnet_b0_tl`) |
| `saved_models/advanced/densenet121_tl/best_model.pth` | `28,428,586` (`27.11 MB`) | `0936021f7283e0ef` | Gitignored | Cycle 2 DenseNet121 (`python advanced_experiments.py --exp densenet121_tl`) |

---

## 3. Setup Procedure for Secondary Checkpoints on a Fresh Machine

If cloning the repository to a new machine and wanting the optional ablation/transfer checkpoints locally:

1. **Ensure Kermany dataset is downloaded and manifested:**
   ```bash
   python dataset_manager.py
   ```
2. **Note on Pretrained Backbones (`ImageNet` Weights):** Training `resnet18_domgen`, `efficientnet_b0_tl`, or `densenet121_tl` from scratch downloads torchvision ImageNet weights once via HTTPS; **inference** with the tracked `resnet18_domgen/best_model.pth` runs 100% offline (`pretrained=False` in `app.py` before loading `model_state_dict`).
3. **Train any desired optional variant:**
   ```bash
   python train.py --exp res_224 --epochs 12 --seed 42
   python advanced_experiments.py --exp scratch_domgen
   ```
4. Reload the workstation UI (`http://127.0.0.1:8000`) — `/api/models` detects local `.pth` files automatically.
