"""Fast paired statistical tests (McNemar & Paired Bootstrap Delta-AUC) + all 6 advanced comparison plots."""

import json
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from advanced_analysis_and_plots import CORE_MODELS, load_any_model, mcnemar_test, paired_bootstrap_delta_auc, predict_logits
from advanced_diagnostics import compute_ece, fit_temperature
from advanced_experiments import ADVANCED_SPECS
from evaluate import compute_binary_metrics
from train import build_kermany_patient_splits

MANIFEST_DIR = os.path.join(BASE_DIR, "results", "manifests")
ADV_RES_DIR = os.path.join(BASE_DIR, "results", "advanced")


def main():
    torch.set_num_threads(min(4, os.cpu_count() or 4))

    df_master = pd.read_csv(os.path.join(ADV_RES_DIR, "full_architecture_comparison.csv"))
    df_cal = pd.read_csv(os.path.join(ADV_RES_DIR, "calibration_all_models.csv"))
    df_sc = pd.read_csv(os.path.join(ADV_RES_DIR, "shortcut_masking_all_models.csv"))

    _, df_val, _, _ = build_kermany_patient_splits(seed=42)
    val_paths = [os.path.join(BASE_DIR, p) for p in df_val["image_path"]]
    y_val = df_val["binary_label"].astype(int).to_numpy()

    df_k = pd.read_csv(os.path.join(MANIFEST_DIR, "kermany_manifest.csv"))
    df_ktest = df_k[df_k["split"] == "test"].copy().reset_index(drop=True)
    ktest_paths = [os.path.join(BASE_DIR, p) for p in df_ktest["image_path"]]
    y_ktest = df_ktest["binary_label"].astype(int).to_numpy()

    df_nih = pd.read_csv(os.path.join(MANIFEST_DIR, "nih_chestxray14_manifest.csv"))
    df_nih_clean = df_nih[df_nih["binary_clean_label"].isin([0, 1])].reset_index(drop=True)
    y_nih_c = df_nih_clean["binary_clean_label"].astype(int).to_numpy()

    df_rsna = pd.read_csv(os.path.join(MANIFEST_DIR, "rsna_manifest.csv"))
    df_rsna_clean = df_rsna[df_rsna["binary_clean_label"].isin([0, 1])].reset_index(drop=True)
    y_rsna_c = df_rsna_clean["binary_clean_label"].astype(int).to_numpy()

    df_cov = pd.read_csv(os.path.join(MANIFEST_DIR, "covid19_ieee_manifest.csv"))
    df_cov_nc = df_cov[df_cov["subgroup"].isin(["Non-COVID Pneumonia", "No Finding"])].reset_index(drop=True)
    y_cov_nc = df_cov_nc["binary_label"].astype(int).to_numpy()

    preds_store = {}
    for key, src, path, display_name in CORE_MODELS:
        if not os.path.exists(path):
            continue
        print(f"Scoring {key} for ROC/PR/Reliability/Stats...", flush=True)
        model, sz, _, _, _ = load_any_model(key, src, path)
        v_z, _ = predict_logits(model, val_paths, sz)
        T = fit_temperature(v_z, y_val)
        k_z, k_p = predict_logits(model, ktest_paths, sz)
        k_p_ts = 1.0 / (1.0 + np.exp(-np.clip(k_z / T, -30.0, 30.0)))
        _, p_nih_c = predict_logits(model, [os.path.join(BASE_DIR, p) for p in df_nih_clean["image_path"]], sz)
        _, p_rsna_c = predict_logits(model, [os.path.join(BASE_DIR, p) for p in df_rsna_clean["image_path"]], sz)
        _, p_cov_nc = predict_logits(model, [os.path.join(BASE_DIR, p) for p in df_cov_nc["image_path"]], sz)
        cal_raw = compute_ece(y_ktest, k_p)
        cal_ts = compute_ece(y_ktest, k_p_ts)
        m50 = compute_binary_metrics(y_ktest, k_p, 0.50)
        preds_store[key] = {
            "display": display_name,
            "k_p": k_p, "k_p_ts": k_p_ts,
            "p_nih_c": p_nih_c, "p_rsna_c": p_rsna_c, "p_cov_nc": p_cov_nc,
            "cal_raw_bins": cal_raw["bins"], "cal_ts_bins": cal_ts["bins"],
            "cm": m50["confusion_matrix"],
        }

    print("Running paired McNemar & Bootstrap Delta-AUC tests...", flush=True)
    stat_rows = []
    base = preds_store["proposed"]
    for key, st in preds_store.items():
        if key == "proposed":
            continue
        mc = mcnemar_test(y_ktest, base["k_p"], st["k_p"], 0.50)
        dk = paired_bootstrap_delta_auc(y_ktest, base["k_p"], st["k_p"], n_boot=1000)
        dr = paired_bootstrap_delta_auc(y_rsna_c, base["p_rsna_c"], st["p_rsna_c"], n_boot=1000)
        dn = paired_bootstrap_delta_auc(y_nih_c, base["p_nih_c"], st["p_nih_c"], n_boot=1000)
        dc = paired_bootstrap_delta_auc(y_cov_nc, base["p_cov_nc"], st["p_cov_nc"], n_boot=1000)
        stat_rows.append({
            "model_vs_proposed": key,
            "mcnemar_n10_improved": mc["n10_improved"],
            "mcnemar_n01_regressed": mc["n01_regressed"],
            "mcnemar_chi2": mc["chi2_cc"],
            "mcnemar_p": mc["p_value"],
            "kermany_delta_auc": dk["delta_auc"],
            "kermany_delta_ci95": f"[{dk['delta_ci95_lo']}, {dk['delta_ci95_hi']}]",
            "kermany_delta_p": dk["p_value"],
            "rsna_delta_auc": dr["delta_auc"],
            "rsna_delta_ci95": f"[{dr['delta_ci95_lo']}, {dr['delta_ci95_hi']}]",
            "rsna_delta_p": dr["p_value"],
            "nih_delta_auc": dn["delta_auc"],
            "nih_delta_ci95": f"[{dn['delta_ci95_lo']}, {dn['delta_ci95_hi']}]",
            "nih_delta_p": dn["p_value"],
            "ieee_noncovid_delta_auc": dc["delta_auc"],
            "ieee_noncovid_delta_p": dc["p_value"],
        })
    df_stat = pd.DataFrame(stat_rows)
    df_stat.to_csv(os.path.join(ADV_RES_DIR, "statistical_significance_tests.csv"), index=False)
    print(df_stat.to_string(), flush=True)

    print("Generating plots...", flush=True)
    plot_keys = [k for k in ["proposed", "res_224", "scratch_domgen", "resnet18_tl", "resnet18_domgen", "efficientnet_b0_tl", "densenet121_tl"] if k in preds_store]

    # 1. ROC Curves
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (title, yt_c, field) in zip(axes, [
        ("Kermany Official Test (n=624)", y_ktest, "k_p"),
        ("RSNA Opacity vs Normal (n=400)", y_rsna_c, "p_rsna_c"),
        ("NIH Clean Pneu vs NoFind (n=1575)", y_nih_c, "p_nih_c"),
    ]):
        for k in plot_keys:
            yp = preds_store[k][field]
            fpr, tpr, _ = roc_curve(yt_c, yp)
            auc_v = roc_auc_score(yt_c, yp)
            ax.plot(fpr, tpr, lw=1.8, label=f"{k} ({auc_v:.3f})")
        ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
        ax.set_title(title)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5)
    plt.tight_layout()
    plt.savefig(os.path.join(ADV_RES_DIR, "advanced_roc_curves.png"), dpi=150)
    plt.close()

    # 2. PR Curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (title, yt_c, field) in zip(axes, [
        ("Kermany Official Test PR Curve (n=624)", y_ktest, "k_p"),
        ("RSNA Clean PR Curve (n=400)", y_rsna_c, "p_rsna_c"),
    ]):
        for k in plot_keys:
            yp = preds_store[k][field]
            prec, rec, _ = precision_recall_curve(yt_c, yp)
            ap = average_precision_score(yt_c, yp)
            ax.plot(rec, prec, lw=1.8, label=f"{k} (AP={ap:.3f})")
        ax.set_title(title)
        ax.set_xlabel("Recall (Sensitivity)")
        ax.set_ylabel("Precision")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(ADV_RES_DIR, "advanced_pr_curves.png"), dpi=150)
    plt.close()

    # 3. Confusion Matrices
    cm_keys = plot_keys
    ncols = 4
    nrows = int(np.ceil(len(cm_keys) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 3.8 * nrows))
    axes_flat = axes.flatten()
    for i, k in enumerate(cm_keys):
        ax = axes_flat[i]
        cm = preds_store[k]["cm"]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        ax.imshow(mat, cmap="Blues")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Normal", "Pneu"], fontsize=8); ax.set_yticklabels(["Normal", "Pneu"], fontsize=8)
        row_m = df_master[df_master["model_key"] == k].iloc[0]
        ax.set_title(f"{k}\nAcc={row_m['kermany_acc_050']}% | Sens={row_m['kermany_sens_050']}% | Spec={row_m['kermany_spec_050']}%", fontsize=8.5)
        for r in range(2):
            for c in range(2):
                ax.text(c, r, str(mat[r, c]), ha="center", va="center", color="white" if mat[r, c] > mat.max() / 2 else "black", fontweight="bold")
    for j in range(len(cm_keys), len(axes_flat)):
        axes_flat[j].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(ADV_RES_DIR, "advanced_confusion_matrices.png"), dpi=150)
    plt.close()

    # 4. Reliability Diagrams
    rel_keys = [k for k in ["proposed", "res_224", "scratch_domgen", "resnet18_domgen", "efficientnet_b0_tl", "densenet121_tl"] if k in preds_store]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, k in zip(axes.flatten(), rel_keys):
        rb = preds_store[k]["cal_raw_bins"]
        tb = preds_store[k]["cal_ts_bins"]
        rx = [b["mean_conf"] for b in rb if b["count"] > 0]
        ry = [b["frac_pos"] for b in rb if b["count"] > 0]
        tx = [b["mean_conf"] for b in tb if b["count"] > 0]
        ty = [b["frac_pos"] for b in tb if b["count"] > 0]
        row_c = df_cal[df_cal["model_key"] == k].iloc[0]
        ax.plot([0, 1], [0, 1], "--", color="gray", label="Ideal")
        ax.plot(rx, ry, marker="o", lw=1.8, label=f"Raw (ECE={row_c['test_ece_raw']})")
        ax.plot(tx, ty, marker="s", lw=1.8, label=f"Val-TS T={row_c['val_temp_T']} (ECE={row_c['test_ece_ts']})")
        ax.set_title(f"{k} Reliability")
        ax.set_xlabel("Mean Confidence"); ax.set_ylabel("Observed Pos Frac")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=7.5)
    plt.tight_layout()
    plt.savefig(os.path.join(ADV_RES_DIR, "advanced_reliability_diagrams.png"), dpi=150)
    plt.close()

    # 5. Architecture Comparison Chart
    xi = np.arange(len(df_master))
    w = 0.20
    plt.figure(figsize=(13, 5.5))
    plt.bar(xi - 1.5 * w, df_master["kermany_acc_050"], width=w, label="Kermany Acc (%)")
    plt.bar(xi - 0.5 * w, df_master["kermany_auc"] * 100.0, width=w, label="Kermany AUC (x100)")
    plt.bar(xi + 0.5 * w, df_master["rsna_clean_auc"] * 100.0, width=w, label="RSNA Clean AUC (x100)")
    plt.bar(xi + 1.5 * w, df_master["nih_clean_auc"] * 100.0, width=w, label="NIH Clean AUC (x100)")
    plt.xticks(xi, df_master["model_key"], rotation=20, ha="right")
    plt.ylim(30, 105)
    plt.ylabel("Score (%)")
    plt.title("Scratch vs Pretrained Architecture Comparison (Untouched Test & External Cohorts)")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(ADV_RES_DIR, "architecture_comparison.png"), dpi=150)
    plt.close()

    # 6. Shortcut Masking Comparison
    xi = np.arange(len(df_sc))
    w = 0.25
    plt.figure(figsize=(12, 5))
    plt.bar(xi - w, df_sc["full_auc"], width=w, label="Full Image AUC")
    plt.bar(xi, df_sc["no_border_auc"], width=w, label="Outer-15% Border Masked AUC")
    plt.bar(xi + w, df_sc["only_border_auc"], width=w, label="Central-60% Lung Masked AUC")
    plt.xticks(xi, df_sc["model_key"], rotation=20, ha="right")
    plt.ylim(0.45, 1.02)
    plt.ylabel("ROC-AUC (Kermany Test n=624)")
    plt.title("Shortcut & Masking Probe: Sensitivity to Outer Border vs Central Lung Field")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(ADV_RES_DIR, "shortcut_masking_comparison.png"), dpi=150)
    plt.close()

    with open(os.path.join(ADV_RES_DIR, "reproducibility_advanced_config.json"), "w") as f:
        json.dump({
            "seed": 42,
            "kermany_train_dedup_n": 4325,
            "kermany_patient_grouped_val_n": 865,
            "kermany_official_test_n": 624,
            "specs": ADVANCED_SPECS,
            "evaluated_models": df_master["model_key"].tolist(),
        }, f, indent=2)
    print("All statistical tests and 6 plots saved cleanly.", flush=True)


if __name__ == "__main__":
    main()
