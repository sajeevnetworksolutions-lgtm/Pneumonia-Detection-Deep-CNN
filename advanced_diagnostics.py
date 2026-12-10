"""
Phase 1 Advanced Diagnostics:
1. Multi-Cohort Domain Shift & Acquisition Profiling
2. Confidence Distributions, ECE, Brier Score & Patient-Val Temperature Scaling
3. Shortcut Learning Probe (Center Lung Masking vs Outer Border Masking vs CLAHE)
4. Conv Block 4 Grad-CAM Central Lung vs Peripheral Border Attribution Analysis
5. False-Positive / False-Negative Case Audit

Strictly read-only on original checkpoints and manifests; writes all outputs to results/advanced/.
"""

import json
import os
import sys
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss, recall_score, roc_auc_score
from torch.utils.data import DataLoader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from data_pipeline import CXRDataset, load_image_grayscale, preprocess_radiograph
from evaluate import compute_binary_metrics, load_trained_model, predict_manifest
from explainability import GradCAM, overlay_heatmap
from train import build_kermany_patient_splits

MANIFEST_DIR = os.path.join(BASE_DIR, "results", "manifests")
ADV_DIR = os.path.join(BASE_DIR, "results", "advanced")
os.makedirs(ADV_DIR, exist_ok=True)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict:
    """Computes Expected Calibration Error (ECE) and bin statistics."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bin_rows = []
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bin_rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": 0, "mean_conf": None, "frac_pos": None, "gap": None})
            continue
        conf = float(y_prob[mask].mean())
        acc = float(y_true[mask].mean())
        gap = abs(acc - conf)
        ece += (cnt / n) * gap
        mce = max(mce, gap)
        bin_rows.append({
            "bin": f"{lo:.1f}-{hi:.1f}",
            "count": cnt,
            "mean_conf": round(conf, 4),
            "frac_pos": round(acc, 4),
            "gap": round(gap, 4),
        })
    return {
        "ece": round(float(ece), 4),
        "mce": round(float(mce), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "nll": round(float(log_loss(y_true, y_prob, labels=[0, 1])), 4),
        "bins": bin_rows,
    }


def predict_logits_and_probs(model, paths, input_size: int = 150, device: str = "cpu", batch_size: int = 32):
    cache_dir = os.path.join(BASE_DIR, "data", "_cache")
    ds = CXRDataset(paths, [0] * len(paths), target_size=(input_size, input_size), augment=False, cache_dir=cache_dir)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    logits = []
    model.eval()
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            z = model.forward_logits(x).squeeze(1).cpu().numpy()
            logits.extend(z.tolist())
    logits = np.array(logits, dtype=np.float64)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    return logits, probs


def fit_temperature(val_logits: np.ndarray, val_true: np.ndarray) -> float:
    """Fits scalar Temperature T > 0 by minimizing NLL strictly on validation logits."""
    def nll_obj(T: float) -> float:
        p = 1.0 / (1.0 + np.exp(-np.clip(val_logits / max(T, 0.05), -30.0, 30.0)))
        return float(log_loss(val_true, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]))

    res = minimize_scalar(nll_obj, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def profile_image_domains() -> pd.DataFrame:
    """Profiles intensity, resolution, border vs center, sharpness, and patient clustering across cohorts."""
    specs = [
        ("Kermany_Train", "kermany_manifest.csv", lambda df: df[df["split"] == "train"], 600),
        ("Kermany_Test", "kermany_manifest.csv", lambda df: df[df["split"] == "test"], None),
        ("NIH_CXR14", "nih_chestxray14_manifest.csv", lambda df: df, 600),
        ("IEEE8023_COVID19", "covid19_ieee_manifest.csv", lambda df: df, None),
        ("RSNA_Stage2", "rsna_manifest.csv", lambda df: df, None),
        ("CheXpert_Val", "chexpert_manifest.csv", lambda df: df, None),
    ]
    rows = []
    rng = np.random.default_rng(42)
    for name, fname, filt, max_n in specs:
        df = pd.read_csv(os.path.join(MANIFEST_DIR, fname))
        df_sub = filt(df).copy().reset_index(drop=True)
        total_n = len(df_sub)
        uniq_pat = int(df_sub["patient_id"].nunique()) if "patient_id" in df_sub.columns else total_n
        if "binary_label" in df_sub.columns:
            pos_rate = float((df_sub["binary_label"] == 1).mean() * 100.0)
        else:
            pos_rate = float("nan")

        if max_n is not None and len(df_sub) > max_n:
            idx = rng.choice(len(df_sub), size=max_n, replace=False)
            df_sample = df_sub.iloc[idx].reset_index(drop=True)
        else:
            df_sample = df_sub

        means, stds, p05s, p95s, borders, centers, edges, widths, heights = [], [], [], [], [], [], [], [], []
        bm = np.ones((150, 150), dtype=bool)
        bm[15:135, 15:135] = False
        for _, r in df_sample.iterrows():
            p = os.path.join(BASE_DIR, r["image_path"]) if not os.path.isabs(r["image_path"]) else r["image_path"]
            prep = preprocess_radiograph(p, target_size=(150, 150))["normalized_np"]
            means.append(float(prep.mean()))
            stds.append(float(prep.std()))
            p05s.append(float(np.percentile(prep, 5)))
            p95s.append(float(np.percentile(prep, 95)))
            borders.append(float(prep[bm].mean()))
            centers.append(float(prep[25:125, 25:125].mean()))
            lap = cv2.Laplacian((prep * 255.0).astype(np.float32), cv2.CV_32F)
            edges.append(float(lap.var()))
            widths.append(float(r["width"]))
            heights.append(float(r["height"]))

        rows.append({
            "Cohort": name,
            "Total_Images": total_n,
            "Unique_Patients": uniq_pat,
            "Images_Per_Patient": round(total_n / max(1, uniq_pat), 2),
            "Positive_Pct": round(pos_rate, 2) if not np.isnan(pos_rate) else None,
            "Profiled_N": len(df_sample),
            "Median_Width": round(float(np.median(widths)), 1),
            "Median_Height": round(float(np.median(heights)), 1),
            "Median_Aspect": round(float(np.median(np.array(widths) / np.array(heights))), 3),
            "Mean_Intensity": round(float(np.mean(means)), 4),
            "Std_Intensity": round(float(np.mean(stds)), 4),
            "P05_Intensity": round(float(np.mean(p05s)), 4),
            "P95_Intensity": round(float(np.mean(p95s)), 4),
            "Outer_Border_Mean": round(float(np.mean(borders)), 4),
            "Center_Lung_Mean": round(float(np.mean(centers)), 4),
            "Center_Border_Delta": round(float(np.mean(centers) - np.mean(borders)), 4),
            "Laplacian_Var": round(float(np.mean(edges)), 1),
        })
    df_prof = pd.DataFrame(rows)
    df_prof.to_csv(os.path.join(ADV_DIR, "domain_shift_profiles.csv"), index=False)
    return df_prof


def run_calibration_audit():
    """Evaluates raw & temperature-scaled calibration across all baseline models & external cohorts."""
    _, df_val, _, _ = build_kermany_patient_splits(seed=42)
    val_paths = [os.path.join(BASE_DIR, p) for p in df_val["image_path"]]
    y_val = df_val["binary_label"].astype(int).to_numpy()

    df_k = pd.read_csv(os.path.join(MANIFEST_DIR, "kermany_manifest.csv"))
    df_ktest = df_k[df_k["split"] == "test"].copy().reset_index(drop=True)
    ktest_paths = [os.path.join(BASE_DIR, p) for p in df_ktest["image_path"]]
    y_ktest = df_ktest["binary_label"].astype(int).to_numpy()

    models_to_audit = [
        ("proposed", "saved_models/pneumonia_cnn_best.pth"),
        ("no_bn", "saved_models/no_bn/best_model.pth"),
        ("no_dropout", "saved_models/no_dropout/best_model.pth"),
        ("low_dropout", "saved_models/low_dropout/best_model.pth"),
        ("res_224", "saved_models/res_224/best_model.pth"),
        ("multidataset", "saved_models/multidataset/best_model.pth"),
    ]

    cal_summary = []
    rel_plot_data = {}
    proposed_T = 1.0
    proposed_bundle = None

    for name, rel_ckpt in models_to_audit:
        ckpt_path = os.path.join(BASE_DIR, rel_ckpt)
        if not os.path.exists(ckpt_path):
            continue
        model, cfg = load_trained_model(ckpt_path, device="cpu")
        sz = int(cfg.get("input_size", 150))
        v_logits, v_probs = predict_logits_and_probs(model, val_paths, input_size=sz)
        t_logits, t_probs = predict_logits_and_probs(model, ktest_paths, input_size=sz)

        T = fit_temperature(v_logits, y_val)
        v_probs_t = 1.0 / (1.0 + np.exp(-np.clip(v_logits / T, -30.0, 30.0)))
        t_probs_t = 1.0 / (1.0 + np.exp(-np.clip(t_logits / T, -30.0, 30.0)))

        raw_val = compute_ece(y_val, v_probs)
        ts_val = compute_ece(y_val, v_probs_t)
        raw_test = compute_ece(y_ktest, t_probs)
        ts_test = compute_ece(y_ktest, t_probs_t)

        m_raw_50 = compute_binary_metrics(y_ktest, t_probs, 0.50)
        m_ts_50 = compute_binary_metrics(y_ktest, t_probs_t, 0.50)
        m_raw_35 = compute_binary_metrics(y_ktest, t_probs, 0.35)
        m_ts_35 = compute_binary_metrics(y_ktest, t_probs_t, 0.35)

        uncertain_frac = float(((t_probs >= 0.35) & (t_probs <= 0.65)).mean() * 100.0)
        extreme_pos = float((t_probs >= 0.90).mean() * 100.0)
        extreme_neg = float((t_probs <= 0.10).mean() * 100.0)

        cal_summary.append({
            "model": name,
            "fitted_temperature_on_val": round(T, 4),
            "val_ece_raw": raw_val["ece"],
            "val_ece_ts": ts_val["ece"],
            "val_brier_raw": raw_val["brier"],
            "val_brier_ts": ts_val["brier"],
            "test_ece_raw": raw_test["ece"],
            "test_ece_ts": ts_test["ece"],
            "test_brier_raw": raw_test["brier"],
            "test_brier_ts": ts_test["brier"],
            "test_nll_raw": raw_test["nll"],
            "test_nll_ts": ts_test["nll"],
            "test_acc_050_raw": m_raw_50["accuracy"],
            "test_acc_050_ts": m_ts_50["accuracy"],
            "test_sens_035_raw": m_raw_35["sensitivity"],
            "test_spec_035_raw": m_raw_35["specificity"],
            "test_sens_035_ts": m_ts_35["sensitivity"],
            "test_spec_035_ts": m_ts_35["specificity"],
            "pct_prob_ge_090": round(extreme_pos, 2),
            "pct_prob_le_010": round(extreme_neg, 2),
            "pct_uncertain_035_065": round(uncertain_frac, 2),
        })
        if name in ("proposed", "res_224", "low_dropout"):
            rel_plot_data[name] = {
                "raw_bins": raw_test["bins"],
                "ts_bins": ts_test["bins"],
                "t_probs": t_probs.tolist(),
                "y_ktest": y_ktest.tolist(),
            }
        if name == "proposed":
            proposed_T = T
            proposed_bundle = (model, t_logits, t_probs, y_ktest)

    # Also compute External Cohort Calibration using saved external validation predictions / re-scored logits
    ext_cal_rows = []
    prop_model = proposed_bundle[0]
    ext_specs = [
        ("NIH_Clean", "nih_chestxray14_manifest.csv", lambda df: df[df["binary_clean_label"].isin([0, 1])], "binary_clean_label"),
        ("RSNA_Opacity_vs_Norm", "rsna_manifest.csv", lambda df: df[df["binary_clean_label"].isin([0, 1])], "binary_clean_label"),
        ("CheXpert_Val", "chexpert_manifest.csv", lambda df: df, "binary_label"),
        ("IEEE8023_NonCOVID", "covid19_ieee_manifest.csv", lambda df: df[df["subgroup"].isin(["Non-COVID Pneumonia", "No Finding"])], "binary_label"),
    ]
    for cname, mfile, filt, col in ext_specs:
        df_e = filt(pd.read_csv(os.path.join(MANIFEST_DIR, mfile))).copy().reset_index(drop=True)
        e_paths = [os.path.join(BASE_DIR, p) for p in df_e["image_path"]]
        y_e = df_e[col].astype(int).to_numpy()
        el, ep = predict_logits_and_probs(prop_model, e_paths, input_size=150)
        ep_ts = 1.0 / (1.0 + np.exp(-np.clip(el / proposed_T, -30.0, 30.0)))
        ec_raw = compute_ece(y_e, ep)
        ec_ts = compute_ece(y_e, ep_ts)
        ext_cal_rows.append({
            "cohort": cname,
            "n": int(len(y_e)),
            "pos_pct": round(float(y_e.mean() * 100.0), 2),
            "mean_pred_prob": round(float(ep.mean()), 4),
            "ece_raw": ec_raw["ece"],
            "ece_ts": ec_ts["ece"],
            "brier_raw": ec_raw["brier"],
            "brier_ts": ec_ts["brier"],
            "pct_ge_090": round(float((ep >= 0.90).mean() * 100.0), 2),
            "pct_le_010": round(float((ep <= 0.10).mean() * 100.0), 2),
        })

    pd.DataFrame(cal_summary).to_csv(os.path.join(ADV_DIR, "calibration_comparison.csv"), index=False)
    pd.DataFrame(ext_cal_rows).to_csv(os.path.join(ADV_DIR, "external_calibration.csv"), index=False)

    # Reliability diagram plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, mname in zip(axes, ["proposed", "low_dropout", "res_224"]):
        if mname not in rel_plot_data:
            continue
        rb = rel_plot_data[mname]["raw_bins"]
        tb = rel_plot_data[mname]["ts_bins"]
        rx = [b["mean_conf"] for b in rb if b["count"] > 0]
        ry = [b["frac_pos"] for b in rb if b["count"] > 0]
        tx = [b["mean_conf"] for b in tb if b["count"] > 0]
        ty = [b["frac_pos"] for b in tb if b["count"] > 0]
        ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect Calibration")
        ax.plot(rx, ry, marker="o", lw=2, label="Raw Model")
        ax.plot(tx, ty, marker="s", lw=2, label="Temp-Scaled (Val T)")
        ax.set_title(f"{mname} Reliability (Kermany Test)")
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Observed Positive Fraction")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(ADV_DIR, "reliability_diagrams.png"), dpi=150)
    plt.close()

    # Confidence histogram plot (Kermany Test TP vs TN vs FP vs FN)
    t_probs_prop = proposed_bundle[2]
    y_k_prop = proposed_bundle[3]
    plt.figure(figsize=(8, 4.5))
    plt.hist(t_probs_prop[y_k_prop == 0], bins=20, alpha=0.65, label="Actual Normal (n=234)", color="#0ea5e9")
    plt.hist(t_probs_prop[y_k_prop == 1], bins=20, alpha=0.65, label="Actual Pneumonia (n=390)", color="#ef4444")
    plt.axvline(0.50, color="black", linestyle="--", label="Threshold 0.50")
    plt.axvline(0.35, color="orange", linestyle=":", label="Threshold 0.35")
    plt.xlabel("Predicted Pneumonia Probability")
    plt.ylabel("Sample Count")
    plt.title("Confidence Distribution by Ground Truth (Proposed CNN, Kermany Test)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(ADV_DIR, "confidence_distributions.png"), dpi=150)
    plt.close()
    return cal_summary, ext_cal_rows


def run_shortcut_and_masking_audit():
    """
    Causal intervention & spatial Grad-CAM localization audit on Kermany Test (n=624):
    - Full Image vs Outer-Border Zero-Masked (outer 15%) vs Central-Lung Zero-Masked (center 60%) vs CLAHE
    - Conv Block 4 Grad-CAM central lung ROI fraction ([0.15:0.85, 0.15:0.85]) across TP/TN/FP/FN and IM-*/NORMAL2-*
    """
    model, _ = load_trained_model(os.path.join(BASE_DIR, "saved_models/pneumonia_cnn_best.pth"), device="cpu")
    df_k = pd.read_csv(os.path.join(MANIFEST_DIR, "kermany_manifest.csv"))
    df_test = df_k[df_k["split"] == "test"].copy().reset_index(drop=True)
    y_true = df_test["binary_label"].astype(int).to_numpy()
    paths = [os.path.join(BASE_DIR, p) for p in df_test["image_path"]]

    # Build 4 image variants in memory cleanly
    imgs_full, imgs_no_border, imgs_only_border, imgs_clahe = [], [], [], []
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    b_lo, b_hi = int(0.15 * 150), int(0.85 * 150)  # central 70% box (49% area)
    l_lo, l_hi = int(0.20 * 150), int(0.80 * 150)  # central 60% lung box masked

    for p in paths:
        norm = preprocess_radiograph(p, target_size=(150, 150))["normalized_np"]
        imgs_full.append(norm)

        nb = norm.copy()
        mask_keep = np.zeros_like(nb)
        mask_keep[b_lo:b_hi, b_lo:b_hi] = 1.0
        nb = nb * mask_keep
        imgs_no_border.append(nb)

        ob = norm.copy()
        ob[l_lo:l_hi, l_lo:l_hi] = 0.0
        imgs_only_border.append(ob)

        u8 = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
        cl = clahe.apply(u8).astype(np.float32) / 255.0
        imgs_clahe.append(cl)

    def _eval_array(arr_list):
        x = torch.from_numpy(np.stack(arr_list, axis=0)).unsqueeze(1).float()
        probs = []
        model.eval()
        with torch.no_grad():
            for i in range(0, len(x), 32):
                probs.extend(model(x[i:i+32]).squeeze(1).cpu().numpy().tolist())
        probs = np.array(probs, dtype=float)
        m50 = compute_binary_metrics(y_true, probs, 0.50)
        return probs, m50

    p_full, m_full = _eval_array(imgs_full)
    p_nb, m_nb = _eval_array(imgs_no_border)
    p_ob, m_ob = _eval_array(imgs_only_border)
    p_cl, m_cl = _eval_array(imgs_clahe)

    # Grad-CAM central lung fraction across all 624 Kermany test images
    cam = GradCAM(model)
    center_ratios = []
    # 18x18 Grad-CAM map: center 12x12 spans indices [3:15, 3:15] (44.4% area)
    for norm in imgs_full:
        t = torch.from_numpy(norm).unsqueeze(0).unsqueeze(0).float()
        hm = cam.generate_heatmap(t)  # (18, 18)
        total_mass = float(hm.sum()) + 1e-8
        center_mass = float(hm[3:15, 3:15].sum())
        center_ratios.append(center_mass / total_mass)

    df_test["y_prob"] = p_full
    df_test["prob_no_border"] = p_nb
    df_test["prob_only_border"] = p_ob
    df_test["prob_clahe"] = p_cl
    df_test["gradcam_center_frac"] = center_ratios
    df_test["series_prefix"] = np.where(df_test["filename"].str.startswith("NORMAL2"), "NORMAL2-*", np.where(df_test["binary_label"] == 0, "IM-*", "Pneumonia"))
    df_test["outcome"] = np.where(
        (df_test["binary_label"] == 1) & (df_test["y_prob"] >= 0.50), "TP",
        np.where((df_test["binary_label"] == 0) & (df_test["y_prob"] < 0.50), "TN",
                 np.where((df_test["binary_label"] == 0) & (df_test["y_prob"] >= 0.50), "FP", "FN"))
    )

    intervention_rows = [
        {"Intervention": "Baseline Full Radiograph (150x150)", "Acc_050": m_full["accuracy"], "Sens_050": m_full["sensitivity"], "Spec_050": m_full["specificity"], "F1_050": m_full["f1_score"], "ROC_AUC": m_full["roc_auc"], "Mean_Prob": round(float(p_full.mean()), 4)},
        {"Intervention": "Outer-15% Border Zero-Masked (Center 70% Kept)", "Acc_050": m_nb["accuracy"], "Sens_050": m_nb["sensitivity"], "Spec_050": m_nb["specificity"], "F1_050": m_nb["f1_score"], "ROC_AUC": m_nb["roc_auc"], "Mean_Prob": round(float(p_nb.mean()), 4)},
        {"Intervention": "Central-60% Lung Box Zero-Masked (Only Border Kept)", "Acc_050": m_ob["accuracy"], "Sens_050": m_ob["sensitivity"], "Spec_050": m_ob["specificity"], "F1_050": m_ob["f1_score"], "ROC_AUC": m_ob["roc_auc"], "Mean_Prob": round(float(p_ob.mean()), 4)},
        {"Intervention": "CLAHE Contrast Standardized", "Acc_050": m_cl["accuracy"], "Sens_050": m_cl["sensitivity"], "Spec_050": m_cl["specificity"], "F1_050": m_cl["f1_score"], "ROC_AUC": m_cl["roc_auc"], "Mean_Prob": round(float(p_cl.mean()), 4)},
    ]
    pd.DataFrame(intervention_rows).to_csv(os.path.join(ADV_DIR, "lung_mask_interventions.csv"), index=False)

    outcome_gradcam = df_test.groupby("outcome").agg(
        count=("filename", "count"),
        mean_prob=("y_prob", "mean"),
        mean_gradcam_center_frac=("gradcam_center_frac", "mean"),
        mean_prob_only_border=("prob_only_border", "mean"),
    ).round(4)

    # Save top FP / FN error audit
    fps = df_test[df_test["outcome"] == "FP"].sort_values("y_prob", ascending=False).head(15)
    fns = df_test[df_test["outcome"] == "FN"].sort_values("y_prob", ascending=True).head(15)
    pd.concat([fps, fns])[["filename", "original_label", "series_prefix", "outcome", "width", "height", "y_prob", "prob_no_border", "prob_only_border", "gradcam_center_frac"]].to_csv(
        os.path.join(ADV_DIR, "top_fp_fn_audit.csv"), index=False
    )

    return intervention_rows, outcome_gradcam.to_dict(orient="index")


def main():
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    print("1. Profiling domain shifts across all 5 cohorts...", flush=True)
    prof = profile_image_domains()
    print(prof.to_string(), flush=True)

    print("\n2. Auditing calibration, ECE, Brier & Validation Temperature Scaling...", flush=True)
    cal_summary, ext_cal = run_calibration_audit()
    print(pd.DataFrame(cal_summary).to_string(), flush=True)
    print("\nExternal Calibration:", flush=True)
    print(pd.DataFrame(ext_cal).to_string(), flush=True)

    print("\n3. Running lung-masking shortcut & Grad-CAM spatial attribution audit...", flush=True)
    interventions, outcome_gc = run_shortcut_and_masking_audit()
    print(pd.DataFrame(interventions).to_string(), flush=True)
    print("\nGrad-CAM Center Lung Mass Fraction (random baseline = 0.444):", outcome_gc, flush=True)

    with open(os.path.join(ADV_DIR, "phase1_diagnostics.json"), "w") as f:
        json.dump({
            "domain_shift_profiles": prof.to_dict(orient="records"),
            "calibration_comparison": cal_summary,
            "external_calibration": ext_cal,
            "lung_mask_interventions": interventions,
            "gradcam_outcome_summary": outcome_gc,
        }, f, indent=2)
    print("\nSaved Phase 1 diagnostics to results/advanced/.", flush=True)


if __name__ == "__main__":
    main()
