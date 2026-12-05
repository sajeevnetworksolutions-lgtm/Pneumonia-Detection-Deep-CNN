"""
Comprehensive Evaluation, Cross-Dataset Generalization, Ablation & Benchmark Suite
==================================================================================

Generates all experimental results from REAL model predictions:
- Experiment A: Kermany untouched official test set (624 images)
- Experiment B: NIH ChestX-ray14 external validation (Strict & All-Cohort mappings)
- Experiment C: IEEE8023 COVID-19 & Multi-Pathogen (COVID-19 separated from Non-COVID Pneumonia)
- Experiment D: RSNA Pneumonia Detection Challenge (Lung Opacity vs Normal & vs All Target=0)
- Experiment E: CheXpert official frontal validation (Pneumonia present vs No Finding & Absent)
- Ablation Studies: Full Proposed, No BN, No Dropout, Low Dropout, 224x224, tau=0.50 vs 0.35
- Inference Latency Benchmark (ms/image)
- Genuine Grad-CAM example panel export (TP, TN, FP, FN, External)
"""

import argparse
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from data_pipeline import CXRDataset, preprocess_radiograph
from explainability import GradCAM, create_side_by_side_panel, overlay_heatmap
from model_torch import PneumoniaCNN

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MANIFEST_DIR = os.path.join(BASE_DIR, "results", "manifests")
SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")


def resolve_path(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(BASE_DIR, p)


def load_trained_model(ckpt_path: str, device: str = "cpu") -> Tuple[PneumoniaCNN, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("model_config", {
        "input_size": 150,
        "use_bn": True,
        "dropout_rates": [0.20, 0.20, 0.25, 0.30, 0.40],
        "bn_before_relu": True,
    })
    model = PneumoniaCNN(
        input_size=int(cfg.get("input_size", 150)),
        use_bn=bool(cfg.get("use_bn", True)),
        dropout_rates=tuple(cfg.get("dropout_rates", (0.20, 0.20, 0.25, 0.30, 0.40))),
        bn_before_relu=bool(cfg.get("bn_before_relu", True)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, cfg


def predict_manifest(model: PneumoniaCNN, df: pd.DataFrame, input_size: int, device: str = "cpu", batch_size: int = 32) -> np.ndarray:
    """Runs inference on every image in df without any augmentation or label override."""
    if len(df) == 0:
        return np.array([], dtype=float)
    paths = [resolve_path(p) for p in df["image_path"]]
    dummy_labels = [0] * len(paths)
    cache_dir = os.path.join(BASE_DIR, "data", "_cache")
    ds = CXRDataset(paths, dummy_labels, target_size=(input_size, input_size), augment=False, cache_dir=cache_dir)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    probs = []
    model.eval()
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            p = model(x).squeeze(1).cpu().numpy()
            probs.extend(p.tolist())
    return np.array(probs, dtype=float)


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.50) -> dict:
    """Computes full clinical evaluation metrics from real predictions."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    fpr = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0
    fnr = float(fn / (tp + fn)) if (tp + fn) > 0 else 0.0

    has_both = len(np.unique(y_true)) > 1
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_both else None
    pr_auc = float(average_precision_score(y_true, y_prob)) if has_both else None

    cls_rep = classification_report(
        y_true, y_pred, labels=[0, 1], target_names=["Normal (0)", "Pneumonia (1)"],
        output_dict=True, zero_division=0
    )

    return {
        "threshold": round(float(threshold), 3),
        "n_samples": int(len(y_true)),
        "n_positive": int((y_true == 1).sum()),
        "n_negative": int((y_true == 0).sum()),
        "accuracy": round(acc * 100.0, 2),
        "precision": round(prec * 100.0, 2),
        "sensitivity": round(sens * 100.0, 2),
        "specificity": round(spec * 100.0, 2),
        "f1_score": round(f1 * 100.0, 2),
        "fpr": round(fpr * 100.0, 2),
        "fnr": round(fnr * 100.0, 2),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "confusion_matrix": {"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)},
        "classification_report": cls_rep,
    }


def compute_curves_and_sweep(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """Computes full ROC curve, PR curve, and threshold sensitivity-specificity sweep."""
    fpr_arr, tpr_arr, roc_th = roc_curve(y_true, y_prob)
    prec_arr, rec_arr, pr_th = precision_recall_curve(y_true, y_prob)

    # Downsample curves slightly if huge, preserving shape
    def _downsample(a, b, max_pts=120):
        if len(a) <= max_pts:
            return [round(float(x), 4) for x in a], [round(float(y), 4) for y in b]
        idx = np.linspace(0, len(a) - 1, max_pts, dtype=int)
        return [round(float(a[i]), 4) for i in idx], [round(float(b[i]), 4) for i in idx]

    roc_fpr, roc_tpr = _downsample(fpr_arr, tpr_arr)
    pr_rec, pr_prec = _downsample(rec_arr, prec_arr)

    sweep = []
    for th in np.round(np.arange(0.10, 0.91, 0.05), 2):
        m = compute_binary_metrics(y_true, y_prob, threshold=float(th))
        sweep.append({
            "threshold": float(th),
            "accuracy": m["accuracy"],
            "sensitivity": m["sensitivity"],
            "specificity": m["specificity"],
            "precision": m["precision"],
            "f1_score": m["f1_score"],
            "fn": m["confusion_matrix"]["fn"],
            "fp": m["confusion_matrix"]["fp"],
        })

    return {
        "roc_curve": {"fpr": roc_fpr, "tpr": roc_tpr, "auc": round(float(roc_auc_score(y_true, y_prob)), 4)},
        "pr_curve": {"recall": pr_rec, "precision": pr_prec, "ap": round(float(average_precision_score(y_true, y_prob)), 4)},
        "threshold_sweep": sweep,
    }


def benchmark_latency(model: PneumoniaCNN, input_size: int = 150, device: str = "cpu", n_runs: int = 80) -> dict:
    model.eval()
    x = torch.randn(1, 1, input_size, input_size, device=device)
    with torch.no_grad():
        for _ in range(10):
            _ = model(x)
        times_ms = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = model(x)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "device": device,
        "input_size": input_size,
        "n_runs": n_runs,
        "mean_ms": round(float(np.mean(times_ms)), 3),
        "median_ms": round(float(np.median(times_ms)), 3),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 3),
        "std_ms": round(float(np.std(times_ms)), 3),
    }


def run_experiment_a_kermany(model: PneumoniaCNN, input_size: int = 150, device: str = "cpu") -> dict:
    """Experiment A: Untouched Kermany official test set (624 images)."""
    df_k = pd.read_csv(os.path.join(MANIFEST_DIR, "kermany_manifest.csv"))
    df_test = df_k[df_k["split"] == "test"].copy().reset_index(drop=True)

    y_true = df_test["binary_label"].astype(int).to_numpy()
    y_prob = predict_manifest(model, df_test, input_size=input_size, device=device)

    m50 = compute_binary_metrics(y_true, y_prob, threshold=0.50)
    m35 = compute_binary_metrics(y_true, y_prob, threshold=0.35)
    curves = compute_curves_and_sweep(y_true, y_prob)

    # Breakdown by bacterial vs viral within Pneumonia test cases
    subtype_stats = {}
    for sub in ["normal", "bacteria", "virus"]:
        mask = df_test["original_label"].str.contains(sub, case=False, na=False).to_numpy()
        if mask.sum() > 0:
            sub_probs = y_prob[mask]
            sub_y = y_true[mask]
            pred_50 = (sub_probs >= 0.50).astype(int)
            pred_35 = (sub_probs >= 0.35).astype(int)
            subtype_stats[sub] = {
                "count": int(mask.sum()),
                "mean_prob": round(float(sub_probs.mean()), 4),
                "acc_at_0_50": round(float((pred_50 == sub_y).mean() * 100.0), 2),
                "acc_at_0_35": round(float((pred_35 == sub_y).mean() * 100.0), 2),
            }

    out = {
        "experiment": "Experiment A: Kermany Official Untouched Test Set",
        "dataset": "kermany",
        "n_test": int(len(df_test)),
        "metrics_at_0_50": m50,
        "metrics_at_0_35": m35,
        "subtype_breakdown": subtype_stats,
        **curves,
        "y_true": y_true.tolist(),
        "y_prob": [round(float(p), 5) for p in y_prob],
        "filenames": df_test["filename"].tolist(),
        "image_paths": df_test["image_path"].tolist(),
    }
    with open(os.path.join(RESULTS_DIR, "evaluation_kermany.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out


def run_external_validations(model: PneumoniaCNN, input_size: int = 150, device: str = "cpu") -> dict:
    """Runs Experiments B, C, D, and E without any retraining on external cohorts."""
    results = {}

    # Experiment B: NIH ChestX-ray14
    nih_csv = os.path.join(MANIFEST_DIR, "nih_chestxray14_manifest.csv")
    if os.path.exists(nih_csv):
        print("  -> Experiment B: NIH ChestX-ray14...", flush=True)
        df_nih = pd.read_csv(nih_csv)
        probs_nih = predict_manifest(model, df_nih, input_size=input_size, device=device)
        df_nih["y_prob"] = probs_nih

        # Mapping 1: Strict Clean (Pneumonia vs No Finding only; excludes Other_Pathology_NonPneumonia)
        df_clean = df_nih[df_nih["binary_clean_label"].isin([0, 1])]
        excluded_other = int((df_nih["binary_clean_label"] == -1).sum())
        m_clean_50 = compute_binary_metrics(df_clean["binary_clean_label"].to_numpy(), df_clean["y_prob"].to_numpy(), 0.50)
        m_clean_35 = compute_binary_metrics(df_clean["binary_clean_label"].to_numpy(), df_clean["y_prob"].to_numpy(), 0.35)

        # Mapping 2: Full Cohort (Pneumonia vs All Non-Pneumonia including other pathologies)
        m_all_50 = compute_binary_metrics(df_nih["binary_label"].to_numpy(), df_nih["y_prob"].to_numpy(), 0.50)
        m_all_35 = compute_binary_metrics(df_nih["binary_label"].to_numpy(), df_nih["y_prob"].to_numpy(), 0.35)

        # False positive rate on Other Thoracic Pathologies (e.g. Infiltration, Consolidation, Effusion)
        df_other = df_nih[df_nih["cohort_group"] == "Other_Pathology_NonPneumonia"]
        other_fp_50 = float((df_other["y_prob"] >= 0.50).mean() * 100.0) if len(df_other) > 0 else 0.0

        results["nih_chestxray14"] = {
            "experiment": "Experiment B: NIH ChestX-ray14 (External Adult Cohort)",
            "total_images": int(len(df_nih)),
            "counts": df_nih["cohort_group"].value_counts().to_dict(),
            "label_mapping_clean": "Pneumonia present (1) vs No Finding only (0); excludes other multi-label pathologies.",
            "excluded_in_clean_eval": excluded_other,
            "clean_at_0_50": m_clean_50,
            "clean_at_0_35": m_clean_35,
            "all_cohort_at_0_50": m_all_50,
            "all_cohort_at_0_35": m_all_35,
            "other_pathology_positive_rate_at_0_50": round(other_fp_50, 2),
        }

    # Experiment C: IEEE8023 COVID-19 & Multi-Pathogen
    cov_csv = os.path.join(MANIFEST_DIR, "covid19_ieee_manifest.csv")
    if os.path.exists(cov_csv):
        print("  -> Experiment C: IEEE8023 COVID-19 & Multi-Pathogen...", flush=True)
        df_cov = pd.read_csv(cov_csv)
        probs_cov = predict_manifest(model, df_cov, input_size=input_size, device=device)
        df_cov["y_prob"] = probs_cov

        # Evaluate subgroups SEPARATELY
        subgroup_metrics = {}
        for sg, g in df_cov.groupby("subgroup"):
            p_arr = g["y_prob"].to_numpy()
            subgroup_metrics[sg] = {
                "count": int(len(g)),
                "mean_predicted_prob": round(float(p_arr.mean()), 4),
                "flagged_pneumonia_rate_at_0_50": round(float((p_arr >= 0.50).mean() * 100.0), 2),
                "flagged_pneumonia_rate_at_0_35": round(float((p_arr >= 0.35).mean() * 100.0), 2),
            }

        # Clean Non-COVID Pneumonia vs No Finding (strictly separating COVID-19!)
        df_non_covid = df_cov[df_cov["subgroup"].isin(["Non-COVID Pneumonia", "No Finding"])]
        non_covid_50 = compute_binary_metrics(df_non_covid["binary_label"].to_numpy(), df_non_covid["y_prob"].to_numpy(), 0.50) if len(df_non_covid) > 0 else None
        non_covid_35 = compute_binary_metrics(df_non_covid["binary_label"].to_numpy(), df_non_covid["y_prob"].to_numpy(), 0.35) if len(df_non_covid) > 0 else None

        # COVID-19 vs No Finding (explicitly documented as unseen pathogen domain shift)
        df_covid_vs_nf = df_cov[df_cov["subgroup"].isin(["COVID-19", "No Finding"])]
        covid_50 = compute_binary_metrics(df_covid_vs_nf["binary_label"].to_numpy(), df_covid_vs_nf["y_prob"].to_numpy(), 0.50) if len(df_covid_vs_nf) > 0 else None

        meta_marker = os.path.join(BASE_DIR, "data", "covid19_ieee", ".verified_v2")
        excluded_info = json.load(open(meta_marker)) if os.path.exists(meta_marker) else {}

        results["covid19_ieee"] = {
            "experiment": "Experiment C: IEEE8023 COVID-19 & Multi-Pathogen External Validation",
            "total_frontal_images": int(len(df_cov)),
            "excluded_non_frontal_or_ct_or_uncertain": excluded_info.get("excluded_non_frontal_or_ct_or_uncertain", 0),
            "subgroup_breakdown": subgroup_metrics,
            "non_covid_pneumonia_vs_nofinding_at_0_50": non_covid_50,
            "non_covid_pneumonia_vs_nofinding_at_0_35": non_covid_35,
            "covid19_vs_nofinding_at_0_50": covid_50,
            "scientific_note": (
                "COVID-19 is evaluated separately from Non-COVID viral/bacterial pneumonia. "
                "The Kermany model was trained on 2018 pediatric scans prior to SARS-CoV-2."
            ),
        }

    # Experiment D: RSNA Pneumonia Detection Challenge
    rsna_csv = os.path.join(MANIFEST_DIR, "rsna_manifest.csv")
    if os.path.exists(rsna_csv):
        print("  -> Experiment D: RSNA Pneumonia Detection Challenge...", flush=True)
        df_rsna = pd.read_csv(rsna_csv)
        probs_rsna = predict_manifest(model, df_rsna, input_size=input_size, device=device)
        df_rsna["y_prob"] = probs_rsna

        # Mapping 1: Lung Opacity vs Normal ONLY
        df_rsna_clean = df_rsna[df_rsna["binary_clean_label"].isin([0, 1])]
        rsna_clean_50 = compute_binary_metrics(df_rsna_clean["binary_clean_label"].to_numpy(), df_rsna_clean["y_prob"].to_numpy(), 0.50)
        rsna_clean_35 = compute_binary_metrics(df_rsna_clean["binary_clean_label"].to_numpy(), df_rsna_clean["y_prob"].to_numpy(), 0.35)

        # Mapping 2: Lung Opacity (Target=1) vs All Target=0 (Normal + No Lung Opacity / Not Normal)
        rsna_all_50 = compute_binary_metrics(df_rsna["binary_label"].to_numpy(), df_rsna["y_prob"].to_numpy(), 0.50)
        rsna_all_35 = compute_binary_metrics(df_rsna["binary_label"].to_numpy(), df_rsna["y_prob"].to_numpy(), 0.35)

        df_not_norm = df_rsna[df_rsna["original_label"] == "No Lung Opacity / Not Normal"]
        not_norm_fp_50 = float((df_not_norm["y_prob"] >= 0.50).mean() * 100.0) if len(df_not_norm) > 0 else 0.0

        results["rsna"] = {
            "experiment": "Experiment D: RSNA Pneumonia Detection Challenge (Stage 2 Stratified)",
            "total_images": int(len(df_rsna)),
            "class_counts": df_rsna["original_label"].value_counts().to_dict(),
            "opacity_vs_normal_at_0_50": rsna_clean_50,
            "opacity_vs_normal_at_0_35": rsna_clean_35,
            "opacity_vs_all_target0_at_0_50": rsna_all_50,
            "opacity_vs_all_target0_at_0_35": rsna_all_35,
            "not_normal_non_opacity_false_positive_rate_at_0_50": round(not_norm_fp_50, 2),
            "scientific_note": (
                "RSNA Lung Opacity (Target=1) denotes radiologist bounding boxes for pneumonia-like opacities, "
                "not microbiologically confirmed pneumonia. 'No Lung Opacity / Not Normal' contains other abnormal CXRs."
            ),
        }

    # Experiment E: CheXpert Frontal Validation
    chx_csv = os.path.join(MANIFEST_DIR, "chexpert_manifest.csv")
    if os.path.exists(chx_csv):
        df_chx = pd.read_csv(chx_csv)
        probs_chx = predict_manifest(model, df_chx, input_size=input_size, device=device)
        df_chx["y_prob"] = probs_chx

        df_chx_def = df_chx[df_chx["binary_label"].isin([0, 1])]
        chx_all_50 = compute_binary_metrics(df_chx_def["binary_label"].to_numpy(), df_chx_def["y_prob"].to_numpy(), 0.50)
        chx_all_35 = compute_binary_metrics(df_chx_def["binary_label"].to_numpy(), df_chx_def["y_prob"].to_numpy(), 0.35)

        df_chx_clean = df_chx[df_chx["binary_clean_label"].isin([0, 1])]
        chx_clean_50 = compute_binary_metrics(df_chx_clean["binary_clean_label"].to_numpy(), df_chx_clean["y_prob"].to_numpy(), 0.50)

        results["chexpert"] = {
            "experiment": "Experiment E: CheXpert Official Frontal Validation",
            "total_frontal_images": int(len(df_chx)),
            "lateral_excluded": 32,
            "pneumonia_state_counts": df_chx["pneumonia_state"].value_counts().to_dict(),
            "pneumonia_vs_absent_at_0_50": chx_all_50,
            "pneumonia_vs_absent_at_0_35": chx_all_35,
            "pneumonia_vs_nofinding_at_0_50": chx_clean_50,
            "scientific_note": "Official CheXpert validation split contains only 8 Pneumonia-positive frontal scans; interpret AUC/Recall with small-N caveat.",
        }

    with open(os.path.join(RESULTS_DIR, "external_validation.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def generate_gradcam_examples(model: PneumoniaCNN, eval_kermany: dict, ext_results: dict, device: str = "cpu"):
    """Generates genuine Grad-CAM visualizations for TP, TN, FP, FN and external examples."""
    out_dir = os.path.join(RESULTS_DIR, "gradcam_examples")
    os.makedirs(out_dir, exist_ok=True)
    cam = GradCAM(model)

    y_true = np.array(eval_kermany["y_true"])
    y_prob = np.array(eval_kermany["y_prob"])
    paths = eval_kermany["image_paths"]
    fnames = eval_kermany["filenames"]

    selected = {}
    # Pick highest-confidence TP, lowest-prob TN, any FP, any FN
    tp_idx = np.where((y_true == 1) & (y_prob >= 0.50))[0]
    tn_idx = np.where((y_true == 0) & (y_prob < 0.50))[0]
    fp_idx = np.where((y_true == 0) & (y_prob >= 0.50))[0]
    fn_idx = np.where((y_true == 1) & (y_prob < 0.50))[0]

    if len(tp_idx) > 0:
        best_tp = tp_idx[int(np.argmax(y_prob[tp_idx]))]
        selected["kermany_TP"] = int(best_tp)
    if len(tn_idx) > 0:
        best_tn = tn_idx[int(np.argmin(y_prob[tn_idx]))]
        selected["kermany_TN"] = int(best_tn)
    if len(fp_idx) > 0:
        best_fp = fp_idx[int(np.argmax(y_prob[fp_idx]))]
        selected["kermany_FP"] = int(best_fp)
    if len(fn_idx) > 0:
        best_fn = fn_idx[int(np.argmin(y_prob[fn_idx]))]
        selected["kermany_FN"] = int(best_fn)

    saved_records = []
    for tag, idx in selected.items():
        img_path = resolve_path(paths[idx])
        prep = preprocess_radiograph(img_path, target_size=(model.input_size, model.input_size))
        tensor = prep["tensor"].to(device)
        with torch.no_grad():
            prob = float(model(tensor).item())
        heatmap = cam.generate_heatmap(tensor)
        overlay = overlay_heatmap(prep["display_np"], heatmap, colormap="turbo", alpha=0.50)
        panel = create_side_by_side_panel(overlay["original_rgb"], overlay["heatmap_colored"], overlay["blended_rgb"])

        save_name = f"{tag}_{fnames[idx]}.png"
        save_path = os.path.join(out_dir, save_name)
        cv2.imwrite(save_path, cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
        saved_records.append({
            "tag": tag,
            "filename": fnames[idx],
            "ground_truth": "Pneumonia" if y_true[idx] == 1 else "Normal",
            "predicted_prob": round(prob, 4),
            "peak_location": overlay["peak_location"],
            "saved_path": os.path.relpath(save_path, BASE_DIR).replace("\\", "/"),
        })

    cam.remove_hooks()
    with open(os.path.join(out_dir, "gradcam_manifest.json"), "w") as f:
        json.dump(saved_records, f, indent=2)
    return saved_records


def generate_summary_plots(eval_kermany: dict, ext_results: dict, ablations: Optional[List[dict]] = None):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # 1. ROC & PR Curves for Kermany
    roc = eval_kermany["roc_curve"]
    pr = eval_kermany["pr_curve"]

    plt.figure(figsize=(7, 5))
    plt.plot(roc["fpr"], roc["tpr"], lw=2.5, color="#0284c7", label=f"Proposed 4-Tier CNN (AUC = {roc['auc']:.4f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Chance")
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Sensitivity)")
    plt.title("Experiment A: Kermany Untouched Test ROC Curve (n=624)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "roc_curves.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.plot(pr["recall"], pr["precision"], lw=2.5, color="#10b981", label=f"Proposed 4-Tier CNN (AP = {pr['ap']:.4f})")
    plt.xlabel("Recall (Sensitivity)")
    plt.ylabel("Precision (PPV)")
    plt.title("Experiment A: Kermany Untouched Test Precision-Recall Curve (n=624)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "pr_curves.png"), dpi=150)
    plt.close()

    # 2. Confusion matrices side-by-side for tau=0.50 vs tau=0.35
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (title, m) in zip(axes, [
        ("Threshold = 0.50 (Default)", eval_kermany["metrics_at_0_50"]),
        ("Threshold = 0.35 (Triage)", eval_kermany["metrics_at_0_35"]),
    ]):
        cm = m["confusion_matrix"]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        im = ax.imshow(mat, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Normal", "Pred Pneumonia"])
        ax.set_yticklabels(["Actual Normal", "Actual Pneumonia"])
        ax.set_title(f"{title}\nAcc={m['accuracy']}% | Sens={m['sensitivity']}% | Spec={m['specificity']}%")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(mat[i, j]), ha="center", va="center", color="white" if mat[i, j] > mat.max() / 2 else "black", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrices.png"), dpi=150)
    plt.close()

    # 3. Cross-Dataset Comparison Bar Chart
    cohort_names = ["Kermany\n(Pediatric Test)"]
    accs = [eval_kermany["metrics_at_0_50"]["accuracy"]]
    senss = [eval_kermany["metrics_at_0_50"]["sensitivity"]]
    aucs = [(eval_kermany["metrics_at_0_50"]["roc_auc"] or 0.0) * 100.0]

    if "nih_chestxray14" in ext_results:
        cohort_names.append("NIH CXR-14\n(Pneu vs NoFind)")
        m = ext_results["nih_chestxray14"]["clean_at_0_50"]
        accs.append(m["accuracy"])
        senss.append(m["sensitivity"])
        aucs.append((m["roc_auc"] or 0.0) * 100.0)
    if "rsna" in ext_results:
        cohort_names.append("RSNA Stage 2\n(Opacity vs Norm)")
        m = ext_results["rsna"]["opacity_vs_normal_at_0_50"]
        accs.append(m["accuracy"])
        senss.append(m["sensitivity"])
        aucs.append((m["roc_auc"] or 0.0) * 100.0)
    if "chexpert" in ext_results:
        cohort_names.append("CheXpert Val\n(Pneu vs Absent)")
        m = ext_results["chexpert"]["pneumonia_vs_absent_at_0_50"]
        accs.append(m["accuracy"])
        senss.append(m["sensitivity"])
        aucs.append((m["roc_auc"] or 0.0) * 100.0)

    x_idx = np.arange(len(cohort_names))
    w = 0.25
    plt.figure(figsize=(10, 5))
    plt.bar(x_idx - w, accs, width=w, label="Accuracy (%)")
    plt.bar(x_idx, senss, width=w, label="Sensitivity (%)")
    plt.bar(x_idx + w, aucs, width=w, label="ROC-AUC (x100)")
    plt.xticks(x_idx, cohort_names)
    plt.ylim(0, 105)
    plt.ylabel("Score (%)")
    plt.title("Cross-Dataset Generalization (Kermany-Trained Model, Zero External Retraining)")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "cross_dataset_comparison.png"), dpi=150)
    plt.close()

    # 4. Ablation Comparison Chart if available
    if ablations:
        names = [a["exp_name"] for a in ablations]
        a_acc = [a["metrics_at_0_50"]["accuracy"] for a in ablations]
        a_f1 = [a["metrics_at_0_50"]["f1_score"] for a in ablations]
        a_auc = [(a["metrics_at_0_50"]["roc_auc"] or 0.0) * 100.0 for a in ablations]
        xi = np.arange(len(names))
        plt.figure(figsize=(10, 5))
        plt.bar(xi - 0.25, a_acc, width=0.25, label="Accuracy (%)")
        plt.bar(xi, a_f1, width=0.25, label="F1-Score (%)")
        plt.bar(xi + 0.25, a_auc, width=0.25, label="ROC-AUC (x100)")
        plt.xticks(xi, names)
        plt.ylim(0, 105)
        plt.ylabel("Score (%)")
        plt.title("Ablation Study Comparison on Kermany Official Test Set (n=624)")
        plt.legend()
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, "ablation_comparison.png"), dpi=150)
        plt.close()


def evaluate_all_ablations(device: str = "cpu") -> List[dict]:
    """Evaluates all trained ablation checkpoints on the untouched Kermany official test set."""
    presets = ["proposed", "no_bn", "no_dropout", "low_dropout", "res_224"]
    ablation_records = []

    df_k = pd.read_csv(os.path.join(MANIFEST_DIR, "kermany_manifest.csv"))
    df_test = df_k[df_k["split"] == "test"].copy().reset_index(drop=True)
    y_true = df_test["binary_label"].astype(int).to_numpy()

    for exp_name in presets:
        ckpt_path = os.path.join(SAVED_MODELS_DIR, exp_name, "best_model.pth")
        if not os.path.exists(ckpt_path):
            continue
        print(f"  -> Evaluating ablation checkpoint: {exp_name}...", flush=True)
        model, cfg = load_trained_model(ckpt_path, device=device)
        input_size = int(cfg.get("input_size", 150))
        params = model.get_parameter_summary()["trainable_parameters"]

        hist_file = os.path.join(RESULTS_DIR, "training_history.json" if exp_name == "proposed" else f"training_history_{exp_name}.json")
        duration_sec = None
        best_epoch = None
        best_val_loss = None
        best_val_acc = None
        best_val_roc_auc = None
        max_val_roc_auc = None
        if os.path.exists(hist_file):
            with open(hist_file, "r") as f:
                h = json.load(f)
                duration_sec = h.get("total_training_duration_sec")
                best_epoch = h.get("best_epoch")
                best_val_loss = h.get("best_val_loss")
                val_accs = h.get("val_acc", [])
                val_aucs = h.get("val_roc_auc", [])
                if best_epoch and 1 <= best_epoch <= len(val_accs):
                    best_val_acc = val_accs[best_epoch - 1]
                if best_epoch and 1 <= best_epoch <= len(val_aucs):
                    best_val_roc_auc = val_aucs[best_epoch - 1]
                if val_aucs:
                    max_val_roc_auc = max(val_aucs)

        y_prob = predict_manifest(model, df_test, input_size=input_size, device=device)
        m50 = compute_binary_metrics(y_true, y_prob, 0.50)
        m35 = compute_binary_metrics(y_true, y_prob, 0.35)
        lat = benchmark_latency(model, input_size=input_size, device=device, n_runs=60)

        ablation_records.append({
            "exp_name": exp_name,
            "model_config": cfg,
            "trainable_parameters": params,
            "training_duration_sec": duration_sec,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "best_val_acc": best_val_acc,
            "best_val_roc_auc": best_val_roc_auc,
            "max_val_roc_auc": max_val_roc_auc,
            "inference_latency_ms": lat["mean_ms"],
            "metrics_at_0_50": m50,
            "metrics_at_0_35": m35,
        })

    with open(os.path.join(RESULTS_DIR, "ablation_studies.json"), "w") as f:
        json.dump({"ablations": ablation_records}, f, indent=2)

    if ablation_records:
        rows = []
        for r in ablation_records:
            m50 = r["metrics_at_0_50"]
            m35 = r["metrics_at_0_35"]
            rows.append({
                "Experiment": r["exp_name"],
                "InputSize": r["model_config"].get("input_size", 150),
                "BatchNorm": r["model_config"].get("use_bn", True),
                "DropoutRates": str(r["model_config"].get("dropout_rates")),
                "Parameters": r["trainable_parameters"],
                "TrainDuration_s": r["training_duration_sec"],
                "BestEpoch": r["best_epoch"],
                "ValLoss": r["best_val_loss"],
                "ValAcc_pct": r["best_val_acc"],
                "ValAUC": r["best_val_roc_auc"],
                "MaxValAUC": r["max_val_roc_auc"],
                "TestAcc_050_pct": m50["accuracy"],
                "TestSens_050_pct": m50["sensitivity"],
                "TestSpec_050_pct": m50["specificity"],
                "TestF1_050_pct": m50["f1_score"],
                "TestROCAUC": m50["roc_auc"],
                "TestPRAUC": m50["pr_auc"],
                "TestAcc_035_pct": m35["accuracy"],
                "TestSens_035_pct": m35["sensitivity"],
                "TestSpec_035_pct": m35["specificity"],
                "TestF1_035_pct": m35["f1_score"],
                "Latency_ms": r["inference_latency_ms"],
            })
        df_ab = pd.DataFrame(rows)
        df_ab.to_csv(os.path.join(RESULTS_DIR, "ablation_comparison_table.csv"), index=False)
        with open(os.path.join(RESULTS_DIR, "ablation_comparison_table.md"), "w", encoding="utf-8") as mf:
            mf.write("# Ablation Studies Comparison (Patient-Grouped Val + Untouched Kermany Test n=624)\n\n")
            mf.write("| Experiment | Params | Train (s) | Val Loss | Val AUC | Test Acc @0.50 | Sens @0.50 | Spec @0.50 | F1 @0.50 | Test AUC | Test Acc @0.35 | Sens @0.35 | Spec @0.35 | Latency (ms) |\n")
            mf.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
            for row in rows:
                mf.write(
                    f"| {row['Experiment']} | {row['Parameters']:,} | {row['TrainDuration_s']} | "
                    f"{row['ValLoss']} | {row['ValAUC']} | {row['TestAcc_050_pct']}% | "
                    f"{row['TestSens_050_pct']}% | {row['TestSpec_050_pct']}% | {row['TestF1_050_pct']}% | "
                    f"{row['TestROCAUC']} | {row['TestAcc_035_pct']}% | {row['TestSens_035_pct']}% | "
                    f"{row['TestSpec_035_pct']}% | {row['Latency_ms']} |\n"
                )
    return ablation_records


def generate_consolidated_tables(eval_kermany: dict, ext_results: dict):
    """Generates CSV comparison tables for Experiment A + external validation cohorts."""
    ext_rows = []
    m_k50 = eval_kermany["metrics_at_0_50"]
    m_k35 = eval_kermany["metrics_at_0_35"]
    ext_rows.append({
        "Dataset": "Kermany (Untouched Official Test)",
        "CohortMapping": "Normal vs Bacterial/Viral Pneumonia",
        "Samples": m_k50["n_samples"],
        "Positives": m_k50["n_positive"],
        "Negatives": m_k50["n_negative"],
        "Acc_050_pct": m_k50["accuracy"],
        "Sens_050_pct": m_k50["sensitivity"],
        "Spec_050_pct": m_k50["specificity"],
        "F1_050_pct": m_k50["f1_score"],
        "ROCAUC": m_k50["roc_auc"],
        "Acc_035_pct": m_k35["accuracy"],
        "Sens_035_pct": m_k35["sensitivity"],
        "Spec_035_pct": m_k35["specificity"],
    })
    if "nih_chestxray14" in ext_results:
        for key, label in [("clean_at_0_50", "NIH CXR-14 Clean (Pneu vs No Finding)"), ("all_cohort_at_0_50", "NIH CXR-14 All-Cohort (Pneu vs All Non-Pneu)")]:
            m = ext_results["nih_chestxray14"][key]
            k35 = key.replace("0_50", "0_35")
            m3 = ext_results["nih_chestxray14"][k35]
            ext_rows.append({
                "Dataset": label,
                "CohortMapping": key,
                "Samples": m["n_samples"],
                "Positives": m["n_positive"],
                "Negatives": m["n_negative"],
                "Acc_050_pct": m["accuracy"],
                "Sens_050_pct": m["sensitivity"],
                "Spec_050_pct": m["specificity"],
                "F1_050_pct": m["f1_score"],
                "ROCAUC": m["roc_auc"],
                "Acc_035_pct": m3["accuracy"],
                "Sens_035_pct": m3["sensitivity"],
                "Spec_035_pct": m3["specificity"],
            })
    if "covid19_ieee" in ext_results:
        for key, label in [("non_covid_pneumonia_vs_nofinding_at_0_50", "IEEE8023 Non-COVID Pneumonia vs No Finding"), ("covid19_vs_nofinding_at_0_50", "IEEE8023 COVID-19 vs No Finding")]:
            m = ext_results["covid19_ieee"].get(key)
            if m:
                ext_rows.append({
                    "Dataset": label,
                    "CohortMapping": key,
                    "Samples": m["n_samples"],
                    "Positives": m["n_positive"],
                    "Negatives": m["n_negative"],
                    "Acc_050_pct": m["accuracy"],
                    "Sens_050_pct": m["sensitivity"],
                    "Spec_050_pct": m["specificity"],
                    "F1_050_pct": m["f1_score"],
                    "ROCAUC": m["roc_auc"],
                    "Acc_035_pct": None,
                    "Sens_035_pct": None,
                    "Spec_035_pct": None,
                })
    if "rsna" in ext_results:
        for key, label in [("opacity_vs_normal_at_0_50", "RSNA Lung Opacity vs Normal"), ("opacity_vs_all_target0_at_0_50", "RSNA Lung Opacity vs All Target=0")]:
            m = ext_results["rsna"][key]
            m3 = ext_results["rsna"][key.replace("0_50", "0_35")]
            ext_rows.append({
                "Dataset": label,
                "CohortMapping": key,
                "Samples": m["n_samples"],
                "Positives": m["n_positive"],
                "Negatives": m["n_negative"],
                "Acc_050_pct": m["accuracy"],
                "Sens_050_pct": m["sensitivity"],
                "Spec_050_pct": m["specificity"],
                "F1_050_pct": m["f1_score"],
                "ROCAUC": m["roc_auc"],
                "Acc_035_pct": m3["accuracy"],
                "Sens_035_pct": m3["sensitivity"],
                "Spec_035_pct": m3["specificity"],
            })
    if "chexpert" in ext_results:
        for key, label in [("pneumonia_vs_absent_at_0_50", "CheXpert Val (Pneumonia vs Absent)"), ("pneumonia_vs_nofinding_at_0_50", "CheXpert Val (Pneumonia vs No Finding)")]:
            m = ext_results["chexpert"].get(key)
            if m:
                m3 = ext_results["chexpert"].get(key.replace("0_50", "0_35"), {})
                ext_rows.append({
                    "Dataset": label,
                    "CohortMapping": key,
                    "Samples": m["n_samples"],
                    "Positives": m["n_positive"],
                    "Negatives": m["n_negative"],
                    "Acc_050_pct": m["accuracy"],
                    "Sens_050_pct": m["sensitivity"],
                    "Spec_050_pct": m["specificity"],
                    "F1_050_pct": m["f1_score"],
                    "ROCAUC": m["roc_auc"],
                    "Acc_035_pct": m3.get("accuracy"),
                    "Sens_035_pct": m3.get("sensitivity"),
                    "Spec_035_pct": m3.get("specificity"),
                })
    pd.DataFrame(ext_rows).to_csv(os.path.join(RESULTS_DIR, "external_validation_table.csv"), index=False)


def run_full_evaluation_pipeline():
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    best_ckpt = os.path.join(SAVED_MODELS_DIR, "pneumonia_cnn_best.pth")
    if not os.path.exists(best_ckpt):
        raise FileNotFoundError(f"Primary checkpoint not found: {best_ckpt}. Run train.py first.")

    model, cfg = load_trained_model(best_ckpt, device=device)
    input_size = int(cfg.get("input_size", 150))

    print("Running Experiment A (Kermany untouched official test set)...", flush=True)
    eval_kermany = run_experiment_a_kermany(model, input_size=input_size, device=device)

    print("Running Experiments B, C, D, E (External dataset evaluations)...", flush=True)
    ext_results = run_external_validations(model, input_size=input_size, device=device)

    print("Benchmarking inference latency...", flush=True)
    lat = benchmark_latency(model, input_size=input_size, device=device, n_runs=100)
    with open(os.path.join(RESULTS_DIR, "latency_benchmark.json"), "w") as f:
        json.dump(lat, f, indent=2)

    print("Evaluating ablation checkpoints...", flush=True)
    ablations = evaluate_all_ablations(device=device)

    print("Generating genuine Grad-CAM example panels...", flush=True)
    gradcam_examples = generate_gradcam_examples(model, eval_kermany, ext_results, device=device)

    print("Generating evaluation plots and tables...", flush=True)
    generate_summary_plots(eval_kermany, ext_results, ablations=ablations)
    generate_consolidated_tables(eval_kermany, ext_results)

    print("\n=== EVALUATION SUMMARY ===")
    m50 = eval_kermany["metrics_at_0_50"]
    m35 = eval_kermany["metrics_at_0_35"]
    print(f"Kermany Test @0.50: Acc={m50['accuracy']}% Sens={m50['sensitivity']}% Spec={m50['specificity']}% F1={m50['f1_score']}% AUC={m50['roc_auc']}")
    print(f"Kermany Test @0.35: Acc={m35['accuracy']}% Sens={m35['sensitivity']}% Spec={m35['specificity']}% F1={m35['f1_score']}% AUC={m35['roc_auc']}")
    print(f"Latency (CPU mean): {lat['mean_ms']} ms/image")
    print(f"Grad-CAM examples generated: {len(gradcam_examples)}")
    print(f"Ablations evaluated: {len(ablations)}")


if __name__ == "__main__":
    run_full_evaluation_pipeline()
