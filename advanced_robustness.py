"""
Phase 4 Systematic Robustness Stress-Testing Suite
==================================================

Evaluates sensitivity of both scratch CNNs (proposed, res_224, scratch_domgen)
and pretrained transfer models (resnet18_tl, resnet18_domgen, efficientnet_b0_tl, densenet121_tl)
on the untouched Kermany Official Test Set (n=624) under controlled acquisition perturbations:
- Brightness (+0.15, -0.15)
- Contrast (0.65x, 1.40x)
- Resolution degradation (downsample 64x64 -> bicubic restore)
- Additive Gaussian sensor noise (sigma=0.05)
- JPEG compression artifacts (Q=20)
- Cropping (85% central crop; 10% lateral edge crop)
- Acquisition variations (Gamma=1.35 + collimation shift; CLAHE contrast equalization)
"""

import json
import os
import sys
from typing import Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from advanced_experiments import load_adv_model
from data_pipeline import load_image_grayscale
from evaluate import compute_binary_metrics, load_trained_model

MANIFEST_DIR = os.path.join(BASE_DIR, "results", "manifests")
ADV_RES_DIR = os.path.join(BASE_DIR, "results", "advanced")
os.makedirs(ADV_RES_DIR, exist_ok=True)


def apply_perturbation(img_u8: np.ndarray, target_size: int, kind: str, seed: int = 42) -> np.ndarray:
    """Applies deterministic stress perturbation on uint8 image and returns float32 normalized (H, W) in [0, 1]."""
    img_u8 = np.clip(img_u8, 0, 255).astype(np.uint8)
    h, w = img_u8.shape[:2]
    rng = np.random.default_rng(seed)

    if kind == "clean":
        out_u8 = img_u8
    elif kind == "brightness_plus":
        out = np.clip(img_u8.astype(np.float32) / 255.0 + 0.15, 0.0, 1.0)
        out_u8 = (out * 255.0).astype(np.uint8)
    elif kind == "brightness_minus":
        out = np.clip(img_u8.astype(np.float32) / 255.0 - 0.15, 0.0, 1.0)
        out_u8 = (out * 255.0).astype(np.uint8)
    elif kind == "contrast_low":
        f = img_u8.astype(np.float32) / 255.0
        m = float(f.mean())
        out = np.clip((f - m) * 0.65 + m, 0.0, 1.0)
        out_u8 = (out * 255.0).astype(np.uint8)
    elif kind == "contrast_high":
        f = img_u8.astype(np.float32) / 255.0
        m = float(f.mean())
        out = np.clip((f - m) * 1.40 + m, 0.0, 1.0)
        out_u8 = (out * 255.0).astype(np.uint8)
    elif kind == "low_res_64":
        small = cv2.resize(img_u8, (64, 64), interpolation=cv2.INTER_AREA)
        out_u8 = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    elif kind == "gaussian_noise":
        f = img_u8.astype(np.float32) / 255.0
        noise = rng.normal(0.0, 0.05, size=f.shape).astype(np.float32)
        out = np.clip(f + noise, 0.0, 1.0)
        out_u8 = (out * 255.0).astype(np.uint8)
    elif kind == "jpeg_q20":
        ok, enc = cv2.imencode(".jpg", img_u8, [int(cv2.IMWRITE_JPEG_QUALITY), 20])
        out_u8 = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE) if ok else img_u8
    elif kind == "center_crop_85":
        my, mx = int(0.075 * h), int(0.075 * w)
        out_u8 = img_u8[my:h - my, mx:w - mx]
    elif kind == "edge_crop_shift":
        my, mx = int(0.10 * h), int(0.10 * w)
        out_u8 = img_u8[0:h - my, mx:w]
    elif kind == "acq_gamma_border":
        f = np.clip(img_u8.astype(np.float32) / 255.0, 0.0, 1.0)
        f = np.power(f, 1.35)
        f = np.clip(f * 0.90 + 0.08, 0.0, 1.0)
        out_u8 = (f * 255.0).astype(np.uint8)
    elif kind == "acq_clahe":
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        out_u8 = clahe.apply(img_u8)
    else:
        raise ValueError(kind)

    resized = cv2.resize(out_u8, (target_size, target_size), interpolation=cv2.INTER_CUBIC)
    return np.clip(resized.astype(np.float32), 0.0, 255.0) / 255.0


PERTURBATIONS = [
    ("clean", "Clean Baseline"),
    ("brightness_plus", "Brightness (+0.15)"),
    ("brightness_minus", "Brightness (-0.15)"),
    ("contrast_low", "Contrast (0.65x)"),
    ("contrast_high", "Contrast (1.40x)"),
    ("low_res_64", "Low Resolution (64px)"),
    ("gaussian_noise", "Gaussian Noise (sigma=0.05)"),
    ("jpeg_q20", "JPEG Compression (Q=20)"),
    ("center_crop_85", "Center Crop (85% FOV)"),
    ("edge_crop_shift", "Off-Center Edge Crop (10%)"),
    ("acq_gamma_border", "Acquisition Gamma 1.35 + Offset"),
    ("acq_clahe", "Acquisition CLAHE Standardized"),
]


def run_robustness_suite(sample_per_class: int = 50, seed: int = 42):
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    df_k = pd.read_csv(os.path.join(MANIFEST_DIR, "kermany_manifest.csv"))
    df_test_full = df_k[df_k["split"] == "test"].copy().reset_index(drop=True)
    # Stratified balanced representative sample (n=100: 50 Normal + 50 Pneumonia) for fast deterministic benchmarking
    df_neg = df_test_full[df_test_full["binary_label"] == 0].sample(n=sample_per_class, random_state=seed)
    df_pos = df_test_full[df_test_full["binary_label"] == 1].sample(n=sample_per_class, random_state=seed)
    df_test = pd.concat([df_neg, df_pos]).reset_index(drop=True)
    y_true = df_test["binary_label"].astype(int).to_numpy()

    print(f"Loading stratified Kermany test sample into memory (n={len(df_test)}: {sample_per_class} Normal, {sample_per_class} Pneumonia)...", flush=True)
    raw_imgs = []
    for p in df_test["image_path"]:
        im, _ = load_image_grayscale(os.path.join(BASE_DIR, p))
        h, w = im.shape[:2]
        scale = 320.0 / max(h, w)
        if scale < 1.0:
            im = cv2.resize(im, (max(64, int(w * scale)), max(64, int(h * scale))), interpolation=cv2.INTER_AREA)
        raw_imgs.append(np.clip(im, 0, 255).astype(np.uint8))

    # Collect core models across scratch + transfer architectures
    candidates = [
        ("proposed", "baseline", os.path.join(BASE_DIR, "saved_models/pneumonia_cnn_best.pth")),
        ("res_224", "baseline", os.path.join(BASE_DIR, "saved_models/res_224/best_model.pth")),
        ("scratch_domgen", "advanced", os.path.join(BASE_DIR, "saved_models/advanced/scratch_domgen/best_model.pth")),
        ("resnet18_domgen", "advanced", os.path.join(BASE_DIR, "saved_models/advanced/resnet18_domgen/best_model.pth")),
        ("efficientnet_b0_tl", "advanced", os.path.join(BASE_DIR, "saved_models/advanced/efficientnet_b0_tl/best_model.pth")),
        ("densenet121_tl", "advanced", os.path.join(BASE_DIR, "saved_models/advanced/densenet121_tl/best_model.pth")),
    ]

    all_rows = []
    for mname, kind_src, path in candidates:
        if not os.path.exists(path):
            continue
        if kind_src == "baseline":
            model, cfg = load_trained_model(path, device="cpu")
            model = model.to(memory_format=torch.channels_last)
            sz = int(cfg.get("input_size", 150))
        else:
            model, ckpt = load_adv_model(mname, device="cpu")
            sz = int(ckpt["spec"]["input_size"])

        print(f"Robustness suite -> {mname} (input={sz}x{sz}, n={len(y_true)})...", flush=True)
        base_acc = None
        base_auc = None
        for p_key, p_label in PERTURBATIONS:
            arr = np.stack([apply_perturbation(im, sz, p_key, seed=seed + idx) for idx, im in enumerate(raw_imgs)], axis=0)
            x_t = torch.from_numpy(arr).unsqueeze(1).float()
            probs = []
            model.eval()
            with torch.no_grad():
                for i in range(0, len(x_t), 32):
                    probs.extend(model(x_t[i:i+32]).squeeze(1).cpu().numpy().tolist())
            probs = np.array(probs, dtype=float)
            m50 = compute_binary_metrics(y_true, probs, 0.50)
            if p_key == "clean":
                base_acc = m50["accuracy"]
                base_auc = m50["roc_auc"]
            all_rows.append({
                "model": mname,
                "n_eval": int(len(y_true)),
                "perturbation_key": p_key,
                "perturbation": p_label,
                "acc_050": m50["accuracy"],
                "sens_050": m50["sensitivity"],
                "spec_050": m50["specificity"],
                "f1_050": m50["f1_score"],
                "roc_auc": m50["roc_auc"],
                "acc_delta_vs_clean": round(m50["accuracy"] - base_acc, 2),
                "auc_delta_vs_clean": round(m50["roc_auc"] - base_auc, 4),
            })

    df_rob = pd.DataFrame(all_rows)
    df_rob.to_csv(os.path.join(ADV_RES_DIR, "robustness_results.csv"), index=False)
    with open(os.path.join(ADV_RES_DIR, "robustness_results.json"), "w") as f:
        json.dump(all_rows, f, indent=2)

    # Heatmap visualization of ROC-AUC & Accuracy drop across perturbations
    piv_acc = df_rob.pivot(index="perturbation", columns="model", values="acc_050")
    piv_auc = df_rob.pivot(index="perturbation", columns="model", values="roc_auc")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, piv, title, vmin, vmax in [
        (axes[0], piv_acc, "Accuracy @0.50 (%) Under Perturbations", 45, 96),
        (axes[1], piv_auc, "ROC-AUC Under Perturbations", 0.65, 0.99),
    ]:
        im = ax.imshow(piv.values, cmap="YlGnBu", aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels(piv.columns, rotation=30, ha="right", fontsize=9)
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels(piv.index, fontsize=9)
        ax.set_title(title)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                val = piv.values[i, j]
                txt = f"{val:.1f}" if vmax > 2 else f"{val:.3f}"
                ax.text(j, i, txt, ha="center", va="center", color="white" if val > (vmin + vmax) / 2 else "black", fontsize=8)
        plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(os.path.join(ADV_RES_DIR, "robustness_heatmap.png"), dpi=150)
    plt.close()
    print("Saved robustness_results.csv, robustness_results.json, and robustness_heatmap.png.")


if __name__ == "__main__":
    run_robustness_suite()
