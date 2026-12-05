"""
Reproducible Training Pipeline for Pneumonia Detection CNN
=========================================================

Implements Section 4, 7, 8, and 9 of the research paper:
- Reproducible seeds across Python, NumPy, and PyTorch
- Patient-level grouped stratified validation split carved from Kermany train
  (preserving untouched official test=624 and recording official val=16)
- Class imbalance handling via inverse-frequency sample-weighted BCELoss
- RMSprop optimizer (lr=1e-3, alpha/rho=0.9, eps=1e-7)
- ReduceLROnPlateau (factor=0.5, patience=2)
- 12 epochs, mini-batch size 32
- Best-checkpoint selection, resumable checkpoints, NaN/Inf early failure detection
- Supports primary model + all ablation configurations + optional multi-dataset training
"""

import argparse
import json
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

from data_pipeline import CXRDataset
from model_torch import PneumoniaCNN

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MANIFEST_DIR = os.path.join(BASE_DIR, "results", "manifests")
SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")


EXPERIMENT_PRESETS = {
    "proposed": {
        "description": "Full Proposed 4-Tier CNN (150x150, BatchNorm, Spatial Dropout 0.20-0.40)",
        "input_size": 150,
        "use_bn": True,
        "dropout_rates": (0.20, 0.20, 0.25, 0.30, 0.40),
        "epochs": 12,
        "batch_size": 32,
        "lr": 1e-3,
    },
    "no_bn": {
        "description": "Ablation: Without Batch Normalization (150x150, Spatial Dropout 0.20-0.40)",
        "input_size": 150,
        "use_bn": False,
        "dropout_rates": (0.20, 0.20, 0.25, 0.30, 0.40),
        "epochs": 12,
        "batch_size": 32,
        "lr": 1e-3,
    },
    "no_dropout": {
        "description": "Ablation: Without Spatial/Dense Dropout (150x150, BatchNorm, Dropout 0.0)",
        "input_size": 150,
        "use_bn": True,
        "dropout_rates": (0.0, 0.0, 0.0, 0.0, 0.0),
        "epochs": 12,
        "batch_size": 32,
        "lr": 1e-3,
    },
    "low_dropout": {
        "description": "Ablation: Reduced Spatial Dropout (150x150, BatchNorm, Dropout 0.10-0.20)",
        "input_size": 150,
        "use_bn": True,
        "dropout_rates": (0.10, 0.10, 0.10, 0.15, 0.20),
        "epochs": 12,
        "batch_size": 32,
        "lr": 1e-3,
    },
    "res_224": {
        "description": "Ablation: Higher Input Resolution (224x224, BatchNorm, Dropout 0.20-0.40)",
        "input_size": 224,
        "use_bn": True,
        "dropout_rates": (0.20, 0.20, 0.25, 0.30, 0.40),
        "epochs": 12,
        "batch_size": 32,
        "lr": 1e-3,
    },
}


def set_reproducible_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_path(rel_or_abs: str) -> str:
    if os.path.isabs(rel_or_abs):
        return rel_or_abs
    return os.path.join(BASE_DIR, rel_or_abs)


def build_kermany_patient_splits(seed: int = 42, n_splits: int = 6) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Loads Kermany manifest and:
    1. Keeps the official test split (624 images) 100% untouched.
    2. Excludes any train rows whose SHA-256 or patient_id overlaps with test (leakage prevention).
    3. Splits remaining Kermany train into patient-grouped stratified train (~83.3%) and
       validation (~16.7%) so ReduceLROnPlateau & best-model selection have a reliable validation set
       with ZERO patient overlap.
    4. Also returns the official 16-image val split for reference audit.
    """
    manifest_csv = os.path.join(MANIFEST_DIR, "kermany_manifest.csv")
    if not os.path.exists(manifest_csv):
        raise FileNotFoundError(f"Kermany manifest missing: {manifest_csv}. Run dataset_manager.py first.")

    df = pd.read_csv(manifest_csv)
    df_train_all = df[df["split"] == "train"].copy().reset_index(drop=True)
    df_val_official = df[df["split"] == "val"].copy().reset_index(drop=True)
    df_test_official = df[df["split"] == "test"].copy().reset_index(drop=True)

    # Strict leakage prevention against official test set
    test_shas = set(df_test_official["sha256"].tolist())
    test_pids = set(df_test_official["patient_id"].tolist())
    leak_mask = df_train_all["sha256"].isin(test_shas) | df_train_all["patient_id"].isin(test_pids)
    removed_leaks = int(leak_mask.sum())
    if removed_leaks > 0:
        print(f"[Leakage Guard] Removed {removed_leaks} train images overlapping with official test patients/hashes.")
        df_train_all = df_train_all[~leak_mask].copy().reset_index(drop=True)

    # Also remove intra-train exact SHA duplicates before splitting
    before_dedup = len(df_train_all)
    df_train_all = df_train_all.drop_duplicates(subset=["sha256"]).reset_index(drop=True)
    if len(df_train_all) < before_dedup:
        print(f"[Dedup Guard] Removed {before_dedup - len(df_train_all)} exact duplicate images from train.")

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, val_idx = next(sgkf.split(df_train_all, df_train_all["binary_label"], df_train_all["patient_id"]))

    df_train = df_train_all.iloc[train_idx].copy().reset_index(drop=True)
    df_val = df_train_all.iloc[val_idx].copy().reset_index(drop=True)

    # Sanity assertion: zero patient overlap across train, val, and test
    p_tr = set(df_train["patient_id"])
    p_va = set(df_val["patient_id"])
    p_te = set(df_test_official["patient_id"])
    assert len(p_tr & p_va) == 0, "Patient leakage detected between train and val!"
    assert len(p_tr & p_te) == 0, "Patient leakage detected between train and test!"
    assert len(p_va & p_te) == 0, "Patient leakage detected between val and test!"

    return df_train, df_val, df_val_official, df_test_official


def evaluate_loader(model: nn.Module, loader: DataLoader, device: str, class_weights: Optional[Tuple[float, float]] = None) -> dict:
    model.eval()
    all_probs = []
    all_targets = []
    total_loss = 0.0
    total_count = 0
    bce = nn.BCELoss(reduction="none")

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            probs = model(x)
            probs_clamped = torch.clamp(probs, 1e-7, 1.0 - 1e-7)
            loss_vec = bce(probs_clamped, y)
            if class_weights is not None:
                w0, w1 = class_weights
                weights = torch.where(y > 0.5, torch.tensor(w1, device=device), torch.tensor(w0, device=device))
                loss = (loss_vec * weights).mean()
            else:
                loss = loss_vec.mean()

            total_loss += float(loss.item()) * x.size(0)
            total_count += x.size(0)
            all_probs.extend(probs.squeeze(1).cpu().numpy().tolist())
            all_targets.extend(y.squeeze(1).cpu().numpy().tolist())

    y_true = np.array(all_targets, dtype=int)
    y_prob = np.array(all_probs, dtype=float)
    y_pred = (y_prob >= 0.50).astype(int)
    acc = float(accuracy_score(y_true, y_pred))
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    return {
        "loss": total_loss / max(1, total_count),
        "accuracy": acc * 100.0,
        "roc_auc": auc,
        "y_true": y_true,
        "y_prob": y_prob,
    }


def save_training_plots(history: dict, out_dir: str, prefix: str = ""):
    os.makedirs(out_dir, exist_ok=True)
    epochs = history["epochs"]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], marker="o", label="Train BCE Loss")
    plt.plot(epochs, history["val_loss"], marker="s", label="Validation BCE Loss")
    plt.title(f"Training & Validation Loss ({history['exp_name']})")
    plt.xlabel("Epoch")
    plt.ylabel("Weighted Binary Cross-Entropy Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{prefix}loss_curve.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_acc"], marker="o", label="Train Accuracy (%)")
    plt.plot(epochs, history["val_acc"], marker="s", label="Validation Accuracy (%)")
    plt.title(f"Training & Validation Accuracy ({history['exp_name']})")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{prefix}accuracy_curve.png"), dpi=150)
    plt.close()


def train_experiment(
    exp_name: str = "proposed",
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    seed: int = 42,
    resume: bool = False,
    max_train_samples: Optional[int] = None,
    custom_df_train: Optional[pd.DataFrame] = None,
    custom_df_val: Optional[pd.DataFrame] = None,
) -> dict:
    """
    Runs a full reproducible training experiment and saves checkpoints + history.
    """
    if exp_name not in EXPERIMENT_PRESETS and custom_df_train is None:
        raise ValueError(f"Unknown preset '{exp_name}'. Choose from {list(EXPERIMENT_PRESETS.keys())}")

    preset = EXPERIMENT_PRESETS.get(exp_name, EXPERIMENT_PRESETS["proposed"])
    input_size = preset["input_size"]
    use_bn = preset["use_bn"]
    dropout_rates = preset["dropout_rates"]
    n_epochs = epochs if epochs is not None else preset["epochs"]
    bs = batch_size if batch_size is not None else preset["batch_size"]
    lr = preset["lr"]

    set_reproducible_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 4))

    print("=" * 75)
    print(f"TRAINING EXPERIMENT: {exp_name}")
    print(f"Description: {preset['description']}")
    print(f"Device: {device} | Input: {input_size}x{input_size} | Epochs: {n_epochs} | Batch: {bs} | Seed: {seed}")
    print("=" * 75)

    if custom_df_train is not None and custom_df_val is not None:
        df_train, df_val = custom_df_train, custom_df_val
        df_val_official = None
    else:
        df_train, df_val, df_val_official, _ = build_kermany_patient_splits(seed=seed)

    if max_train_samples is not None and len(df_train) > max_train_samples:
        df_train = df_train.sample(n=max_train_samples, random_state=seed).reset_index(drop=True)

    # Compute inverse-frequency class weights on training set ONLY
    n_total = len(df_train)
    n_pos = int((df_train["binary_label"] == 1).sum())
    n_neg = int((df_train["binary_label"] == 0).sum())
    w_0 = n_total / (2.0 * max(1, n_neg))
    w_1 = n_total / (2.0 * max(1, n_pos))
    class_weights = (w_0, w_1)
    print(f"Train samples: {n_total} (Normal={n_neg}, Pneumonia={n_pos}) | Val samples: {len(df_val)}")
    print(f"Class weights: Normal(0)={w_0:.4f}, Pneumonia(1)={w_1:.4f}")

    train_paths = [resolve_path(p) for p in df_train["image_path"]]
    train_labels = df_train["binary_label"].astype(int).tolist()
    val_paths = [resolve_path(p) for p in df_val["image_path"]]
    val_labels = df_val["binary_label"].astype(int).tolist()

    t_load0 = time.perf_counter()
    cache_dir = os.path.join(BASE_DIR, "data", "_cache")
    train_ds = CXRDataset(train_paths, train_labels, target_size=(input_size, input_size), augment=True, seed=seed, cache_dir=cache_dir)
    val_ds = CXRDataset(val_paths, val_labels, target_size=(input_size, input_size), augment=False, seed=seed, cache_dir=cache_dir)
    print(f"Pre-cached {len(train_ds)} train & {len(val_ds)} val images in {time.perf_counter() - t_load0:.1f}s")

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=0)

    official_val_loader = None
    if df_val_official is not None and len(df_val_official) > 0:
        ov_paths = [resolve_path(p) for p in df_val_official["image_path"]]
        ov_labels = df_val_official["binary_label"].astype(int).tolist()
        ov_ds = CXRDataset(ov_paths, ov_labels, target_size=(input_size, input_size), augment=False, seed=seed, cache_dir=cache_dir)
        official_val_loader = DataLoader(ov_ds, batch_size=bs, shuffle=False, num_workers=0)

    model = PneumoniaCNN(
        input_size=input_size,
        use_bn=use_bn,
        dropout_rates=dropout_rates,
        bn_before_relu=True,
    ).to(device)
    if device == "cpu":
        model = model.to(memory_format=torch.channels_last)
    param_summary = model.get_parameter_summary()
    print(f"Model trainable parameters: {param_summary['trainable_parameters']:,}")

    optimizer = torch.optim.RMSprop(model.parameters(), lr=lr, alpha=0.9, eps=1e-7)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    bce_loss_fn = nn.BCELoss(reduction="none")

    ckpt_dir = os.path.join(SAVED_MODELS_DIR, exp_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    last_ckpt_path = os.path.join(ckpt_dir, "last_checkpoint.pth")
    best_model_path = os.path.join(ckpt_dir, "best_model.pth")

    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0
    history = {
        "exp_name": exp_name,
        "description": preset["description"],
        "seed": seed,
        "device": device,
        "input_size": input_size,
        "use_bn": use_bn,
        "dropout_rates": list(dropout_rates),
        "trainable_parameters": param_summary["trainable_parameters"],
        "train_samples": n_total,
        "train_normal": n_neg,
        "train_pneumonia": n_pos,
        "val_samples": len(df_val),
        "class_weights": {"normal_0": round(w_0, 4), "pneumonia_1": round(w_1, 4)},
        "epochs": [],
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_roc_auc": [],
        "official_val_acc": [],
        "learning_rate": [],
        "epoch_duration_sec": [],
    }

    if resume and os.path.exists(last_ckpt_path):
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt["best_val_loss"]
        best_epoch = ckpt["best_epoch"]
        history = ckpt["history"]
        print(f"Resumed from epoch {ckpt['epoch']} (best_val_loss={best_val_loss:.4f})")

    t_total_start = time.perf_counter()

    for epoch in range(start_epoch, n_epochs + 1):
        t_ep0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_correct = 0
        seen = 0

        for x, y in train_loader:
            x = x.to(device)
            if device == "cpu":
                x = x.to(memory_format=torch.channels_last)
            y = y.to(device)

            optimizer.zero_grad()
            probs = model(x)
            probs_clamped = torch.clamp(probs, 1e-7, 1.0 - 1e-7)
            loss_vec = bce_loss_fn(probs_clamped, y)
            weights = torch.where(y > 0.5, torch.tensor(w_1, device=device), torch.tensor(w_0, device=device))
            loss = (loss_vec * weights).mean()

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss ({loss.item()}) detected at epoch {epoch}!")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            running_loss += float(loss.item()) * x.size(0)
            preds = (probs.detach() >= 0.50).float()
            running_correct += int((preds == y).sum().item())
            seen += x.size(0)

        train_loss = running_loss / max(1, seen)
        train_acc = (running_correct / max(1, seen)) * 100.0

        val_res = evaluate_loader(model, val_loader, device, class_weights=class_weights)
        val_loss = val_res["loss"]
        val_acc = val_res["accuracy"]
        val_auc = val_res["roc_auc"]

        ov_acc = None
        if official_val_loader is not None:
            ov_res = evaluate_loader(model, official_val_loader, device)
            ov_acc = round(ov_res["accuracy"], 2)

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)
        ep_sec = time.perf_counter() - t_ep0

        history["epochs"].append(epoch)
        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["train_acc"].append(round(train_acc, 2))
        history["val_acc"].append(round(val_acc, 2))
        history["val_roc_auc"].append(round(val_auc, 4))
        if ov_acc is not None:
            history["official_val_acc"].append(ov_acc)
        history["learning_rate"].append(float(current_lr))
        history["epoch_duration_sec"].append(round(ep_sec, 2))

        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "exp_name": exp_name,
                "model_config": {
                    "input_size": input_size,
                    "use_bn": use_bn,
                    "dropout_rates": list(dropout_rates),
                    "bn_before_relu": True,
                },
                "model_state_dict": model.state_dict(),
                "best_val_loss": best_val_loss,
                "val_acc": val_acc,
                "val_roc_auc": val_auc,
            }, best_model_path)
            marker = " *BEST*"

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "history": history,
        }, last_ckpt_path)

        ov_str = f" | OffVal16={ov_acc:.1f}%" if ov_acc is not None else ""
        print(
            f"Epoch {epoch:02d}/{n_epochs:02d} ({ep_sec:5.1f}s) | "
            f"LR={current_lr:.2e} | TrainLoss={train_loss:.4f} Acc={train_acc:5.2f}% | "
            f"ValLoss={val_loss:.4f} Acc={val_acc:5.2f}% AUC={val_auc:.4f}{ov_str}{marker}"
        )

    total_duration = round(time.perf_counter() - t_total_start, 2)
    history["total_training_duration_sec"] = total_duration
    history["best_epoch"] = best_epoch
    history["best_val_loss"] = round(best_val_loss, 4)

    # Save JSON history and plots
    if exp_name == "proposed":
        hist_path = os.path.join(RESULTS_DIR, "training_history.json")
        # Also mirror primary best weights to canonical saved_models/pneumonia_cnn_best.pth
        canonical_best = os.path.join(SAVED_MODELS_DIR, "pneumonia_cnn_best.pth")
        best_ckpt = torch.load(best_model_path, map_location="cpu", weights_only=False)
        torch.save(best_ckpt, canonical_best)
        save_training_plots(history, RESULTS_DIR, prefix="")
    else:
        hist_path = os.path.join(RESULTS_DIR, f"training_history_{exp_name}.json")
        save_training_plots(history, RESULTS_DIR, prefix=f"{exp_name}_")

    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)

    print(f"Finished '{exp_name}' in {total_duration:.1f}s. Best epoch={best_epoch}, Best ValLoss={best_val_loss:.4f}")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Pneumonia Detection CNN")
    parser.add_argument("--exp", type=str, default="proposed", choices=list(EXPERIMENT_PRESETS.keys()))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=None)
    args = parser.parse_args()

    train_experiment(
        exp_name=args.exp,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        resume=args.resume,
        max_train_samples=args.max_train_samples,
    )
