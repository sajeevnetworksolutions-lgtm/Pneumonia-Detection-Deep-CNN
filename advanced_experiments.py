"""
Phase 2 & 3 Advanced Generalization & Transfer Learning Experiments
=================================================================

Experiments (all strictly preserving seed=42 deduplicated patient-grouped validation):
1. scratch_focal_ls : Proposed 4-Tier CNN (150x150) + Class-Balanced Focal Loss (gamma=1.5) + Label Smoothing (0.05) + CosineAnnealingLR
2. scratch_domgen   : Proposed 4-Tier CNN (150x150) + Domain-Gen CXR Augmentations (aspect, brightness/contrast, cutout) + Focal+LS
3. resnet18_tl      : ImageNet Pretrained ResNet18 (224x224) + Class-Weighted BCE + Standard CXR Augs
4. resnet18_domgen  : ImageNet Pretrained ResNet18 (224x224) + Domain-Gen CXR Augs + Label Smoothing (0.05) + CosineAnnealingLR
5. efficientnet_b0_tl: ImageNet Pretrained EfficientNet-B0 (224x224) + Domain-Gen CXR Augs + Label Smoothing (0.05) + CosineAnnealingLR
6. densenet121_tl   : ImageNet Pretrained DenseNet121 (224x224, CheXNet-style upper blocks) + Domain-Gen CXR Augs + Label Smoothing (0.05)

All checkpoints -> saved_models/advanced/<exp>/best_model.pth
All results     -> results/advanced/
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from advanced_diagnostics import compute_ece, fit_temperature
from data_pipeline import apply_affine_augmentation, load_image_grayscale, preprocess_radiograph
from evaluate import compute_binary_metrics
from model_torch import PneumoniaCNN
from train import build_kermany_patient_splits, set_reproducible_seed

MANIFEST_DIR = os.path.join(BASE_DIR, "results", "manifests")
ADV_MODELS_DIR = os.path.join(BASE_DIR, "saved_models", "advanced")
ADV_RES_DIR = os.path.join(BASE_DIR, "results", "advanced")
CACHE_DIR = os.path.join(BASE_DIR, "data", "_cache")
os.makedirs(ADV_MODELS_DIR, exist_ok=True)
os.makedirs(ADV_RES_DIR, exist_ok=True)


def apply_domgen_augmentation(img_norm: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Domain-Generalization Radiograph Augmentation targeting measured external shifts:
    - Aspect-ratio & anisotropic scale jitter (addressing 1.40 Kermany vs 1.00 NIH/RSNA)
    - Rotation [-20, +20], Translation [-10%, +10%], Horizontal flip (p=0.50)
    - Brightness/Contrast jitter (addressing IEEE8023/CheXpert intensity shifts)
    - Gaussian blur/noise + Random Border/Patch Cutout (breaking border/collimation shortcuts)
    """
    h, w = img_norm.shape[:2]
    out = img_norm.copy()
    if rng.random() > 0.5:
        out = cv2.flip(out, 1)

    angle = float(rng.uniform(-20.0, 20.0))
    sx = float(rng.uniform(0.80, 1.20))
    sy = float(rng.uniform(0.80, 1.20))
    dx = float(rng.uniform(-0.10 * w, 0.10 * w))
    dy = float(rng.uniform(-0.10 * h, 0.10 * h))

    # Build anisotropic 2x3 affine matrix around center
    cx, cy = w / 2.0, h / 2.0
    rad = np.deg2rad(angle)
    ca, sa = np.cos(rad), np.sin(rad)
    m00, m01 = sx * ca, -sy * sa
    m10, m11 = sx * sa, sy * ca
    tx = cx - (m00 * cx + m01 * cy) + dx
    ty = cy - (m10 * cx + m11 * cy) + dy
    mat = np.array([[m00, m01, tx], [m10, m11, ty]], dtype=np.float32)

    out = cv2.warpAffine(out, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    # Photometric jitter: contrast * (img - mean) + mean + brightness
    contrast = float(rng.uniform(0.75, 1.25))
    brightness = float(rng.uniform(-0.14, 0.14))
    mean_val = float(out.mean())
    out = (out - mean_val) * contrast + mean_val + brightness

    # Mild Gaussian blur or Gaussian sensor noise
    r_noise = rng.random()
    if r_noise < 0.25:
        out = cv2.GaussianBlur(out, (3, 3), sigmaX=float(rng.uniform(0.3, 0.9)))
    elif r_noise < 0.50:
        out = out + rng.normal(0.0, float(rng.uniform(0.01, 0.03)), size=out.shape).astype(np.float32)

    # Border/Patch Random Cutout to disrupt outer-border & marker shortcuts
    if rng.random() < 0.55:
        # Either strip-mask an outer border edge OR erase random block
        if rng.random() < 0.5:
            bw = int(rng.uniform(0.06, 0.16) * w)
            side = int(rng.integers(0, 4))
            fill_v = float(rng.uniform(0.0, 0.5))
            if side == 0:
                out[:bw, :] = fill_v
            elif side == 1:
                out[-bw:, :] = fill_v
            elif side == 2:
                out[:, :bw] = fill_v
            else:
                out[:, -bw:] = fill_v
        else:
            eh = int(rng.uniform(0.10, 0.24) * h)
            ew = int(rng.uniform(0.10, 0.24) * w)
            y0 = int(rng.integers(0, max(1, h - eh)))
            x0 = int(rng.integers(0, max(1, w - ew)))
            out[y0:y0 + eh, x0:x0 + ew] = float(out.mean())

    return np.clip(out, 0.0, 1.0).astype(np.float32)


class AdvancedCXRDataset(Dataset):
    """Disk-cached dataset supporting standard or domain-gen CXR augmentations."""

    def __init__(self, image_paths: List[str], labels: List[int], input_size: int = 224, augment_mode: str = "none", seed: int = 42):
        import hashlib
        self.image_paths = list(image_paths)
        self.labels = np.array(labels, dtype=np.float32)
        self.input_size = input_size
        self.augment_mode = augment_mode
        self.rng = np.random.default_rng(seed)

        os.makedirs(CACHE_DIR, exist_ok=True)
        key_str = f"{input_size}x{input_size}|" + "|".join(self.image_paths)
        h = hashlib.md5(key_str.encode("utf-8")).hexdigest()[:16]
        cache_file = os.path.join(CACHE_DIR, f"resized_{input_size}x{input_size}_{len(self.image_paths)}_{h}.npy")

        if os.path.exists(cache_file) and len(self.image_paths) > 50:
            self.images_uint8 = np.load(cache_file)
        else:
            cached = []
            for p in self.image_paths:
                gray, _ = load_image_grayscale(p)
                res = cv2.resize(gray, (input_size, input_size), interpolation=cv2.INTER_CUBIC)
                cached.append(np.clip(res, 0, 255).astype(np.uint8))
            self.images_uint8 = np.stack(cached, axis=0)
            if len(self.image_paths) > 50:
                np.save(cache_file, self.images_uint8)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img = self.images_uint8[idx].astype(np.float32) / 255.0
        if self.augment_mode == "standard":
            img = apply_affine_augmentation(img, rng=self.rng)
        elif self.augment_mode == "domgen":
            img = apply_domgen_augmentation(img, rng=self.rng)
        tensor = torch.from_numpy(img).unsqueeze(0)
        label = torch.tensor([self.labels[idx]], dtype=torch.float32)
        return tensor, label


class TransferCXRNet(nn.Module):
    """
    Wrapper around ImageNet-pretrained backbones (ResNet18, EfficientNet-B0, DenseNet121)
    with explicit ImageNet channel normalization and regularized binary classification head.
    Exposes forward_logits() + forward() for seamless Grad-CAM & Temperature Scaling parity.
    """

    def __init__(self, arch: str, pretrained: bool = True, dropout_p: float = 0.35, freeze_early_densenet: bool = False):
        super().__init__()
        self.arch = arch
        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        if arch == "resnet18":
            weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
            base = tv_models.resnet18(weights=weights)
            in_feats = base.fc.in_features
            base.fc = nn.Sequential(nn.Dropout(p=dropout_p), nn.Linear(in_feats, 1))
            self.backbone = base
        elif arch == "efficientnet_b0":
            weights = tv_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            base = tv_models.efficientnet_b0(weights=weights)
            in_feats = base.classifier[1].in_features
            base.classifier = nn.Sequential(nn.Dropout(p=dropout_p), nn.Linear(in_feats, 1))
            self.backbone = base
        elif arch == "densenet121":
            weights = tv_models.DenseNet121_Weights.DEFAULT if pretrained else None
            base = tv_models.densenet121(weights=weights)
            in_feats = base.classifier.in_features
            base.classifier = nn.Sequential(nn.Dropout(p=dropout_p), nn.Linear(in_feats, 1))
            if freeze_early_densenet:
                for n, p in base.named_parameters():
                    if not any(k in n for k in ("denseblock4", "norm5", "classifier")):
                        p.requires_grad = False
            self.backbone = base
        else:
            raise ValueError(f"Unsupported arch: {arch}")

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 1:
            x3 = x.repeat(1, 3, 1, 1)
        else:
            x3 = x
        x_norm = ((x3 - self.im_mean) / self.im_std).to(memory_format=torch.channels_last)
        return self.backbone(x_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(x))

    def get_target_layer(self) -> nn.Module:
        if self.arch == "resnet18":
            return self.backbone.layer4[-1]
        if self.arch == "efficientnet_b0":
            return self.backbone.features[-1]
        if self.arch == "densenet121":
            return self.backbone.features.denseblock4
        raise ValueError(self.arch)


def focal_label_smoothed_loss(logits: torch.Tensor, targets: torch.Tensor, sample_weights: torch.Tensor, gamma: float = 0.0, label_smoothing: float = 0.0) -> torch.Tensor:
    """Computes binary focal / label-smoothed BCE loss cleanly from raw logits."""
    if label_smoothing > 0.0:
        targets_s = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing
    else:
        targets_s = targets
    bce = F.binary_cross_entropy_with_logits(logits, targets_s, reduction="none")
    if gamma > 0.0:
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        focal_mod = torch.pow(torch.clamp(1.0 - pt, min=1e-4, max=1.0), gamma)
        loss = bce * focal_mod * sample_weights
    else:
        loss = bce * sample_weights
    return loss.mean()


class GenericGradCAM:
    """Computes Grad-CAM heatmaps on arbitrary convolutional target layers."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._fwd_h = target_layer.register_forward_hook(self._save_act)
        self._bwd_h = target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, m, inp, out):
        self.activations = out.detach()

    def _save_grad(self, m, gi, go):
        self.gradients = go[0].detach()

    def generate(self, x: torch.Tensor) -> np.ndarray:
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        logits = self.model.forward_logits(x)
        logits[0, 0].backward()
        grads = self.gradients[0]
        acts = self.activations[0]
        w = grads.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((w * acts).sum(dim=0)).cpu().numpy()
        mx = float(cam.max())
        if mx > 1e-8:
            cam = cam / mx
        return np.clip(cam, 0.0, 1.0)

    def remove(self):
        self._fwd_h.remove()
        self._bwd_h.remove()


ADVANCED_SPECS: Dict[str, dict] = {
    "scratch_focal_ls": {
        "family": "Scratch CNN",
        "arch": "pneumonia_cnn",
        "pretrained": False,
        "input_size": 150,
        "augment_mode": "standard",
        "loss_type": "focal_ls",
        "gamma": 1.5,
        "label_smoothing": 0.05,
        "optimizer": "rmsprop",
        "lr": 1e-3,
        "scheduler": "cosine",
        "epochs": 12,
        "warmup_epochs": 0,
        "description": "Scratch 4-Tier CNN + Focal Loss (gamma=1.5) + Label Smoothing (0.05) + CosineLR",
    },
    "scratch_domgen": {
        "family": "Scratch CNN",
        "arch": "pneumonia_cnn",
        "pretrained": False,
        "input_size": 150,
        "augment_mode": "domgen",
        "loss_type": "focal_ls",
        "gamma": 1.5,
        "label_smoothing": 0.05,
        "optimizer": "rmsprop",
        "lr": 1e-3,
        "scheduler": "cosine",
        "epochs": 12,
        "warmup_epochs": 0,
        "description": "Scratch 4-Tier CNN + Domain-Gen CXR Augs (Aspect/Photometric/BorderCutout) + Focal+LS",
    },
    "resnet18_tl": {
        "family": "Pretrained ResNet18",
        "arch": "resnet18",
        "pretrained": True,
        "input_size": 224,
        "augment_mode": "standard",
        "loss_type": "weighted_bce",
        "gamma": 0.0,
        "label_smoothing": 0.0,
        "optimizer": "adamw",
        "lr": 2e-4,
        "scheduler": "plateau",
        "epochs": 5,
        "warmup_epochs": 1,
        "description": "ImageNet Pretrained ResNet18 (224x224) + Weighted BCE + Standard CXR Augs",
    },
    "resnet18_domgen": {
        "family": "Pretrained ResNet18",
        "arch": "resnet18",
        "pretrained": True,
        "input_size": 224,
        "augment_mode": "domgen",
        "loss_type": "ls_bce",
        "gamma": 0.0,
        "label_smoothing": 0.05,
        "optimizer": "adamw",
        "lr": 2e-4,
        "scheduler": "cosine",
        "epochs": 5,
        "warmup_epochs": 1,
        "description": "ImageNet Pretrained ResNet18 (224x224) + Domain-Gen CXR Augs + Label Smoothing + CosineLR",
    },
    "efficientnet_b0_tl": {
        "family": "Pretrained EfficientNet-B0",
        "arch": "efficientnet_b0",
        "pretrained": True,
        "input_size": 224,
        "augment_mode": "domgen",
        "loss_type": "ls_bce",
        "gamma": 0.0,
        "label_smoothing": 0.05,
        "optimizer": "adamw",
        "lr": 3e-4,
        "scheduler": "cosine",
        "epochs": 5,
        "warmup_epochs": 1,
        "freeze_early_effnet": True,
        "description": "ImageNet Pretrained EfficientNet-B0 (features.4-8+head) + Domain-Gen CXR Augs + Label Smoothing",
    },
    "densenet121_tl": {
        "family": "Pretrained DenseNet121",
        "arch": "densenet121",
        "pretrained": True,
        "input_size": 224,
        "augment_mode": "domgen",
        "loss_type": "ls_bce",
        "gamma": 0.0,
        "label_smoothing": 0.05,
        "optimizer": "adamw",
        "lr": 3e-4,
        "scheduler": "cosine",
        "epochs": 5,
        "warmup_epochs": 1,
        "freeze_early_densenet": True,
        "description": "ImageNet Pretrained DenseNet121 (denseblock4+norm5+head) + Domain-Gen CXR Augs + LS",
    },
}


def build_model_from_spec(spec: dict) -> nn.Module:
    arch = spec["arch"]
    if arch == "pneumonia_cnn":
        return PneumoniaCNN(input_size=spec["input_size"], use_bn=True, dropout_rates=(0.20, 0.20, 0.25, 0.30, 0.40))
    return TransferCXRNet(
        arch=arch,
        pretrained=spec["pretrained"],
        dropout_p=0.35,
        freeze_early_densenet=spec.get("freeze_early_densenet", False),
    )


def evaluate_logits(model: nn.Module, loader: DataLoader, class_weights: Tuple[float, float], spec: dict, device: str) -> dict:
    model.eval()
    total_loss, total_n = 0.0, 0
    logits_all, y_all = [], []
    w0, w1 = class_weights
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            z = model.forward_logits(x)
            sw = torch.where(y >= 0.5, torch.full_like(y, w1), torch.full_like(y, w0))
            loss = focal_label_smoothed_loss(z, y, sw, gamma=spec["gamma"], label_smoothing=spec["label_smoothing"])
            total_loss += float(loss.item()) * len(y)
            total_n += len(y)
            logits_all.extend(z.squeeze(1).cpu().numpy().tolist())
            y_all.extend(y.squeeze(1).cpu().numpy().tolist())
    logits_np = np.array(logits_all, dtype=np.float64)
    y_np = np.array(y_all, dtype=int)
    probs_np = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -30.0, 30.0)))
    acc = float(accuracy_score(y_np, (probs_np >= 0.50).astype(int)) * 100.0)
    auc = float(roc_auc_score(y_np, probs_np)) if len(np.unique(y_np)) > 1 else 0.0
    return {"loss": total_loss / max(1, total_n), "accuracy": acc, "roc_auc": auc, "logits": logits_np, "probs": probs_np, "y_true": y_np}


def run_single_experiment(exp_name: str, seed: int = 42, batch_size: int = 32) -> dict:
    spec = ADVANCED_SPECS[exp_name]
    set_reproducible_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 4))

    print("=" * 80, flush=True)
    print(f"ADVANCED EXPERIMENT: {exp_name}", flush=True)
    print(f"Desc: {spec['description']} | Epochs: {spec['epochs']} | Input: {spec['input_size']} | Seed: {seed}", flush=True)
    print("=" * 80, flush=True)

    df_train, df_val, _, _ = build_kermany_patient_splits(seed=seed)
    n_total = len(df_train)
    n_pos = int((df_train["binary_label"] == 1).sum())
    n_neg = int((df_train["binary_label"] == 0).sum())
    class_weights = (n_total / (2.0 * max(1, n_neg)), n_total / (2.0 * max(1, n_pos)))

    train_paths = [os.path.join(BASE_DIR, p) for p in df_train["image_path"]]
    val_paths = [os.path.join(BASE_DIR, p) for p in df_val["image_path"]]
    train_ds = AdvancedCXRDataset(train_paths, df_train["binary_label"].astype(int).tolist(), spec["input_size"], spec["augment_mode"], seed=seed)
    val_ds = AdvancedCXRDataset(val_paths, df_val["binary_label"].astype(int).tolist(), spec["input_size"], "none", seed=seed)

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_model_from_spec(spec).to(device).to(memory_format=torch.channels_last)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params:,} | Trainable params: {trainable_params:,}", flush=True)

    # Set up warmup freeze on pretrained backbones for epoch 1
    warmup_epochs = spec.get("warmup_epochs", 0)
    if spec["pretrained"] and warmup_epochs > 0:
        for n, p in model.backbone.named_parameters():
            if not any(k in n for k in ("fc.", "classifier.")):
                p.requires_grad = False

    if spec["optimizer"] == "rmsprop":
        optimizer = torch.optim.RMSprop(model.parameters(), lr=spec["lr"], alpha=0.90, eps=1e-7)
    else:
        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=spec["lr"] * (5.0 if warmup_epochs > 0 else 1.0), weight_decay=1e-4)

    if spec["scheduler"] == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, spec["epochs"] - warmup_epochs), eta_min=1e-5)
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    exp_ckpt_dir = os.path.join(ADV_MODELS_DIR, exp_name)
    os.makedirs(exp_ckpt_dir, exist_ok=True)
    best_ckpt_path = os.path.join(exp_ckpt_dir, "best_model.pth")

    history = {
        "exp_name": exp_name,
        "spec": spec,
        "total_parameters": int(total_params),
        "trainable_parameters": int(trainable_params),
        "seed": seed,
        "epochs": [],
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_roc_auc": [],
        "learning_rate": [],
        "epoch_duration_sec": [],
        "best_epoch": 0,
        "best_val_loss": float("inf"),
        "best_val_auc": 0.0,
    }

    t_start = time.perf_counter()
    for ep in range(1, spec["epochs"] + 1):
        # Unfreeze after warmup epoch(s)
        if spec["pretrained"] and warmup_epochs > 0 and ep == warmup_epochs + 1:
            if spec["arch"] == "densenet121" and spec.get("freeze_early_densenet", False):
                for n, p in model.backbone.named_parameters():
                    if any(k in n for k in ("denseblock4", "norm5", "classifier")):
                        p.requires_grad = True
            elif spec["arch"] == "efficientnet_b0" and spec.get("freeze_early_effnet", False):
                for n, p in model.backbone.named_parameters():
                    if any(k in n for k in ("features.4", "features.5", "features.6", "features.7", "features.8", "classifier")):
                        p.requires_grad = True
            else:
                for p in model.backbone.parameters():
                    p.requires_grad = True
            optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=spec["lr"], weight_decay=1e-4)
            if spec["scheduler"] == "cosine":
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, spec["epochs"] - warmup_epochs), eta_min=1e-5)
            else:
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
            print(f"  -> Epoch {ep}: Unfroze target backbone layers (trainable params={sum(p.numel() for p in model.parameters() if p.requires_grad):,})", flush=True)

        t0 = time.perf_counter()
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        w0, w1 = class_weights

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            if spec["arch"] == "pneumonia_cnn":
                x = x.to(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            z = model.forward_logits(x)
            sw = torch.where(y >= 0.5, torch.full_like(y, w1), torch.full_like(y, w0))
            loss = focal_label_smoothed_loss(z, y, sw, gamma=spec["gamma"], label_smoothing=spec["label_smoothing"])
            loss.backward()
            optimizer.step()

            probs = torch.sigmoid(z.detach())
            tr_loss += float(loss.item()) * len(y)
            tr_correct += int(((probs >= 0.50).float() == y).sum().item())
            tr_total += len(y)

        val_res = evaluate_logits(model, val_loader, class_weights, spec, device)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        if spec["scheduler"] == "cosine":
            if ep > warmup_epochs:
                scheduler.step()
        else:
            if ep > warmup_epochs:
                scheduler.step(val_res["loss"])

        dur = time.perf_counter() - t0
        tr_l = tr_loss / max(1, tr_total)
        tr_a = (tr_correct / max(1, tr_total)) * 100.0

        history["epochs"].append(ep)
        history["train_loss"].append(round(tr_l, 4))
        history["val_loss"].append(round(val_res["loss"], 4))
        history["train_acc"].append(round(tr_a, 2))
        history["val_acc"].append(round(val_res["accuracy"], 2))
        history["val_roc_auc"].append(round(val_res["roc_auc"], 4))
        history["learning_rate"].append(cur_lr)
        history["epoch_duration_sec"].append(round(dur, 2))

        mark = ""
        if val_res["loss"] < history["best_val_loss"]:
            history["best_val_loss"] = round(val_res["loss"], 4)
            history["best_val_auc"] = round(val_res["roc_auc"], 4)
            history["best_epoch"] = ep
            torch.save({
                "exp_name": exp_name,
                "spec": spec,
                "epoch": ep,
                "model_state_dict": model.state_dict(),
                "best_val_loss": history["best_val_loss"],
                "val_roc_auc": history["best_val_auc"],
            }, best_ckpt_path)
            mark = " *BEST*"

        print(f"Epoch {ep:02d}/{spec['epochs']:02d} ({dur:5.1f}s) | LR={cur_lr:.2e} | TrainLoss={tr_l:.4f} Acc={tr_a:5.2f}% | ValLoss={val_res['loss']:.4f} Acc={val_res['accuracy']:5.2f}% AUC={val_res['roc_auc']:.4f}{mark}", flush=True)

    history["total_training_duration_sec"] = round(time.perf_counter() - t_start, 2)
    with open(os.path.join(ADV_RES_DIR, f"history_{exp_name}.json"), "w") as f:
        json.dump(history, f, indent=2)
    return history


def load_adv_model(exp_name: str, device: str = "cpu") -> Tuple[nn.Module, dict]:
    ckpt_path = os.path.join(ADV_MODELS_DIR, exp_name, "best_model.pth")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    spec = ckpt["spec"]
    # Instantiate without fetching remote weights since we load trained state_dict
    spec_local = dict(spec, pretrained=False)
    model = build_model_from_spec(spec_local).to(device).to(memory_format=torch.channels_last)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def predict_adv_paths(model: nn.Module, paths: List[str], input_size: int, device: str = "cpu") -> Tuple[np.ndarray, np.ndarray]:
    ds = AdvancedCXRDataset(paths, [0] * len(paths), input_size=input_size, augment_mode="none")
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    logits = []
    model.eval()
    with torch.no_grad():
        for x, _ in loader:
            z = model.forward_logits(x.to(device)).squeeze(1).cpu().numpy()
            logits.extend(z.tolist())
    logits_np = np.array(logits, dtype=np.float64)
    probs_np = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -30.0, 30.0)))
    return logits_np, probs_np


def benchmark_adv_latency(model: nn.Module, input_size: int, device: str = "cpu", n_runs: int = 50) -> float:
    x = torch.randn(1, 1, input_size, input_size, device=device)
    model.eval()
    with torch.no_grad():
        for _ in range(5):
            _ = model(x)
        ts = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = model(x)
            ts.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.mean(ts)), 3)


def evaluate_all_advanced_models():
    """Evaluates all completed advanced models cleanly across Kermany Test, External Cohorts, Calibration, & Shortcut Masking."""
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    _, df_val, _, _ = build_kermany_patient_splits(seed=42)
    val_paths = [os.path.join(BASE_DIR, p) for p in df_val["image_path"]]
    y_val = df_val["binary_label"].astype(int).to_numpy()

    df_k = pd.read_csv(os.path.join(MANIFEST_DIR, "kermany_manifest.csv"))
    df_ktest = df_k[df_k["split"] == "test"].copy().reset_index(drop=True)
    ktest_paths = [os.path.join(BASE_DIR, p) for p in df_ktest["image_path"]]
    y_ktest = df_ktest["binary_label"].astype(int).to_numpy()
    norm_mask = (y_ktest == 0)
    im_mask = norm_mask & (~df_ktest["filename"].str.startswith("NORMAL2").to_numpy())
    n2_mask = norm_mask & df_ktest["filename"].str.startswith("NORMAL2").to_numpy()

    # Load external datasets
    df_nih = pd.read_csv(os.path.join(MANIFEST_DIR, "nih_chestxray14_manifest.csv"))
    df_nih_clean = df_nih[df_nih["binary_clean_label"].isin([0, 1])].reset_index(drop=True)
    df_rsna = pd.read_csv(os.path.join(MANIFEST_DIR, "rsna_manifest.csv"))
    df_rsna_clean = df_rsna[df_rsna["binary_clean_label"].isin([0, 1])].reset_index(drop=True)
    df_cov = pd.read_csv(os.path.join(MANIFEST_DIR, "covid19_ieee_manifest.csv"))
    df_cov_nc = df_cov[df_cov["subgroup"].isin(["Non-COVID Pneumonia", "No Finding"])].reset_index(drop=True)
    df_chx = pd.read_csv(os.path.join(MANIFEST_DIR, "chexpert_manifest.csv"))
    df_chx_clean = df_chx[df_chx["binary_clean_label"].isin([0, 1])].reset_index(drop=True)

    results_list = []
    for exp_name in ADVANCED_SPECS.keys():
        ckpt_path = os.path.join(ADV_MODELS_DIR, exp_name, "best_model.pth")
        if not os.path.exists(ckpt_path):
            continue
        print(f"Evaluating advanced model: {exp_name}...", flush=True)
        model, ckpt = load_adv_model(exp_name, "cpu")
        spec = ckpt["spec"]
        sz = int(spec["input_size"])

        with open(os.path.join(ADV_RES_DIR, f"history_{exp_name}.json")) as f:
            hist = json.load(f)

        # Validation calibration (strictly NO test data!)
        v_logits, v_probs = predict_adv_paths(model, val_paths, sz)
        T = fit_temperature(v_logits, y_val)

        # Kermany Test
        t_logits, t_probs = predict_adv_paths(model, ktest_paths, sz)
        t_probs_ts = 1.0 / (1.0 + np.exp(-np.clip(t_logits / T, -30.0, 30.0)))
        m50 = compute_binary_metrics(y_ktest, t_probs, 0.50)
        m35 = compute_binary_metrics(y_ktest, t_probs, 0.35)
        cal_raw = compute_ece(y_ktest, t_probs)
        cal_ts = compute_ece(y_ktest, t_probs_ts)

        spec_im = round(float((t_probs[im_mask] < 0.50).mean() * 100.0), 2)
        spec_n2 = round(float((t_probs[n2_mask] < 0.50).mean() * 100.0), 2)

        # External evaluations
        _, p_nih = predict_adv_paths(model, [os.path.join(BASE_DIR, p) for p in df_nih_clean["image_path"]], sz)
        m_nih = compute_binary_metrics(df_nih_clean["binary_clean_label"].astype(int).to_numpy(), p_nih, 0.50)

        _, p_nih_all = predict_adv_paths(model, [os.path.join(BASE_DIR, p) for p in df_nih["image_path"]], sz)
        m_nih_all = compute_binary_metrics(df_nih["binary_label"].astype(int).to_numpy(), p_nih_all, 0.50)

        _, p_rsna = predict_adv_paths(model, [os.path.join(BASE_DIR, p) for p in df_rsna_clean["image_path"]], sz)
        m_rsna = compute_binary_metrics(df_rsna_clean["binary_clean_label"].astype(int).to_numpy(), p_rsna, 0.50)

        _, p_cov_nc = predict_adv_paths(model, [os.path.join(BASE_DIR, p) for p in df_cov_nc["image_path"]], sz)
        m_cov_nc = compute_binary_metrics(df_cov_nc["binary_label"].astype(int).to_numpy(), p_cov_nc, 0.50)

        _, p_chx = predict_adv_paths(model, [os.path.join(BASE_DIR, p) for p in df_chx["image_path"]], sz)
        m_chx = compute_binary_metrics(df_chx["binary_label"].astype(int).to_numpy(), p_chx, 0.50)

        _, p_chx_c = predict_adv_paths(model, [os.path.join(BASE_DIR, p) for p in df_chx_clean["image_path"]], sz)
        m_chx_c = compute_binary_metrics(df_chx_clean["binary_clean_label"].astype(int).to_numpy(), p_chx_c, 0.50)

        # Shortcut check: outer-15% border zero-masked vs central-60% lung zero-masked vs Grad-CAM center energy (100 test imgs for speed)
        b_lo, b_hi = int(0.15 * sz), int(0.85 * sz)
        l_lo, l_hi = int(0.20 * sz), int(0.80 * sz)
        arr_full = AdvancedCXRDataset(ktest_paths, y_ktest.tolist(), sz, "none").images_uint8.astype(np.float32) / 255.0
        arr_nb = arr_full.copy()
        arr_nb[:, :b_lo, :] = 0.0; arr_nb[:, b_hi:, :] = 0.0; arr_nb[:, :, :b_lo] = 0.0; arr_nb[:, :, b_hi:] = 0.0
        arr_ob = arr_full.copy()
        arr_ob[:, l_lo:l_hi, l_lo:l_hi] = 0.0

        def _pred_np(arr):
            x_t = torch.from_numpy(arr).unsqueeze(1).float()
            out = []
            with torch.no_grad():
                for i in range(0, len(x_t), 32):
                    out.extend(model(x_t[i:i+32]).squeeze(1).cpu().numpy().tolist())
            return np.array(out, dtype=float)

        p_nb = _pred_np(arr_nb)
        p_ob = _pred_np(arr_ob)
        auc_nb = round(float(roc_auc_score(y_ktest, p_nb)), 4)
        auc_ob = round(float(roc_auc_score(y_ktest, p_ob)), 4)

        # Grad-CAM central lung mass fraction on 60 TP test samples
        target_layer = model.block4.relu if spec["arch"] == "pneumonia_cnn" else model.get_target_layer()
        gcam = GenericGradCAM(model, target_layer)
        tp_idx = np.where((y_ktest == 1) & (t_probs >= 0.50))[0][:60]
        gc_ratios = []
        for idx in tp_idx:
            hm = gcam.generate(torch.from_numpy(arr_full[idx:idx+1]).unsqueeze(1).float())
            gh, gw = hm.shape
            r0, r1 = int(0.15 * gh), max(int(0.85 * gh), int(0.15 * gh) + 1)
            c0, c1 = int(0.15 * gw), max(int(0.85 * gw), int(0.15 * gw) + 1)
            gc_ratios.append(float(hm[r0:r1, c0:c1].sum()) / (float(hm.sum()) + 1e-8))
        gcam.remove()

        lat_ms = benchmark_adv_latency(model, sz, "cpu", n_runs=40)

        results_list.append({
            "exp_name": exp_name,
            "family": spec["family"],
            "pretrained": spec["pretrained"],
            "input_size": sz,
            "total_params": hist["total_parameters"],
            "trainable_params": hist["trainable_parameters"],
            "epochs": spec["epochs"],
            "train_sec": hist["total_training_duration_sec"],
            "best_epoch": hist["best_epoch"],
            "val_loss": hist["best_val_loss"],
            "val_auc": hist["best_val_auc"],
            "kermany_acc_050": m50["accuracy"],
            "kermany_sens_050": m50["sensitivity"],
            "kermany_spec_050": m50["specificity"],
            "kermany_spec_im": spec_im,
            "kermany_spec_n2": spec_n2,
            "kermany_f1_050": m50["f1_score"],
            "kermany_auc": m50["roc_auc"],
            "kermany_pr_auc": m50["pr_auc"],
            "kermany_acc_035": m35["accuracy"],
            "kermany_sens_035": m35["sensitivity"],
            "kermany_spec_035": m35["specificity"],
            "test_ece_raw": cal_raw["ece"],
            "test_brier_raw": cal_raw["brier"],
            "val_temp_T": round(T, 4),
            "test_ece_ts": cal_ts["ece"],
            "test_brier_ts": cal_ts["brier"],
            "nih_clean_acc": m_nih["accuracy"],
            "nih_clean_sens": m_nih["sensitivity"],
            "nih_clean_spec": m_nih["specificity"],
            "nih_clean_auc": m_nih["roc_auc"],
            "nih_all_auc": m_nih_all["roc_auc"],
            "rsna_clean_acc": m_rsna["accuracy"],
            "rsna_clean_sens": m_rsna["sensitivity"],
            "rsna_clean_spec": m_rsna["specificity"],
            "rsna_clean_auc": m_rsna["roc_auc"],
            "ieee_noncovid_acc": m_cov_nc["accuracy"],
            "ieee_noncovid_auc": m_cov_nc["roc_auc"],
            "chexpert_all_auc": m_chx["roc_auc"],
            "chexpert_clean_acc": m_chx_c["accuracy"],
            "chexpert_clean_auc": m_chx_c["roc_auc"],
            "auc_no_border_mask": auc_nb,
            "auc_only_border_mask": auc_ob,
            "tp_gradcam_center_frac": round(float(np.mean(gc_ratios)) if gc_ratios else 0.0, 4),
            "latency_ms": lat_ms,
        })

    df_out = pd.DataFrame(results_list)
    df_out.to_csv(os.path.join(ADV_RES_DIR, "advanced_experiments_summary.csv"), index=False)
    with open(os.path.join(ADV_RES_DIR, "advanced_experiments_summary.json"), "w") as f:
        json.dump(results_list, f, indent=2)
    print(df_out[["exp_name", "kermany_acc_050", "kermany_auc", "nih_clean_auc", "rsna_clean_auc", "chexpert_clean_auc", "test_ece_raw", "auc_only_border_mask", "tp_gradcam_center_frac"]].to_string(), flush=True)
    return results_list


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exps", nargs="*", default=None, help="Subset of experiment keys to run")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.eval_only:
        targets = args.exps if args.exps else list(ADVANCED_SPECS.keys())
        for name in targets:
            run_single_experiment(name, seed=args.seed)
    evaluate_all_advanced_models()
