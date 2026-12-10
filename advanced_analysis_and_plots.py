"""
Phase 5 Unified Evaluation, Bootstrap CIs, Statistical Hypothesis Tests, & Visualization Suite
=============================================================================================

Zero retraining: loads saved checkpoints from saved_models/ and saved_models/advanced/,
evaluates every model identically on Kermany Val (865), Untouched Kermany Test (624),
and untouched External Cohorts (NIH, IEEE8023, RSNA, CheXpert), computes 95% bootstrap CIs,
paired McNemar & Delta-AUC hypothesis tests vs original baseline, and generates all plots/CSVs.
"""

import json
import os
import sys
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import chi2
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from advanced_diagnostics import compute_ece, fit_temperature
from advanced_experiments import ADVANCED_SPECS, AdvancedCXRDataset, GenericGradCAM, load_adv_model
from evaluate import compute_binary_metrics, load_trained_model
from train import build_kermany_patient_splits

MANIFEST_DIR = os.path.join(BASE_DIR, "results", "manifests")
ADV_RES_DIR = os.path.join(BASE_DIR, "results", "advanced")
os.makedirs(ADV_RES_DIR, exist_ok=True)


CORE_MODELS = [
    ("proposed", "baseline", os.path.join(BASE_DIR, "saved_models", "pneumonia_cnn_best.pth"), "Proposed CNN (Scratch 150x150)"),
    ("res_224", "baseline", os.path.join(BASE_DIR, "saved_models", "res_224", "best_model.pth"), "Baseline 224x224 CNN (Scratch)"),
    ("scratch_focal_ls", "advanced", os.path.join(BASE_DIR, "saved_models", "advanced", "scratch_focal_ls", "best_model.pth"), "Scratch 150x150 + Focal+LS"),
    ("scratch_domgen", "advanced", os.path.join(BASE_DIR, "saved_models", "advanced", "scratch_domgen", "best_model.pth"), "Scratch 150x150 + DomGen + Focal+LS"),
    ("resnet18_tl", "advanced", os.path.join(BASE_DIR, "saved_models", "advanced", "resnet18_tl", "best_model.pth"), "ResNet18 (Pretrained Standard)"),
    ("resnet18_domgen", "advanced", os.path.join(BASE_DIR, "saved_models", "advanced", "resnet18_domgen", "best_model.pth"), "ResNet18 (Pretrained DomGen+LS)"),
    ("efficientnet_b0_tl", "advanced", os.path.join(BASE_DIR, "saved_models", "advanced", "efficientnet_b0_tl", "best_model.pth"), "EfficientNet-B0 (Pretrained DomGen+LS)"),
    ("densenet121_tl", "advanced", os.path.join(BASE_DIR, "saved_models", "advanced", "densenet121_tl", "best_model.pth"), "DenseNet121 (Pretrained B4+DomGen+LS)"),
]


def load_any_model(key: str, src: str, path: str):
    if src == "baseline":
        model, cfg = load_trained_model(path, device="cpu")
        model = model.to(memory_format=torch.channels_last)
        sz = int(cfg.get("input_size", 150))
        pretrained = False
        tot_p = sum(p.numel() for p in model.parameters())
        train_p = tot_p
        return model, sz, pretrained, tot_p, train_p
    model, ckpt = load_adv_model(key, device="cpu")
    spec = ckpt["spec"]
    sz = int(spec["input_size"])
    tot_p = sum(p.numel() for p in model.parameters())
    # Exact fine-tuned trainable params matching training schedule
    if key == "efficientnet_b0_tl":
        train_p = sum(p.numel() for n, p in model.backbone.named_parameters() if any(k in n for k in ("features.4", "features.5", "features.6", "features.7", "features.8", "classifier")))
    elif key == "densenet121_tl":
        train_p = sum(p.numel() for n, p in model.backbone.named_parameters() if any(k in n for k in ("denseblock4", "norm5", "classifier")))
    else:
        train_p = tot_p
    return model, sz, bool(spec["pretrained"]), int(tot_p), int(train_p)


def predict_logits(model, paths: List[str], sz: int) -> Tuple[np.ndarray, np.ndarray]:
    ds = AdvancedCXRDataset(paths, [0] * len(paths), input_size=sz, augment_mode="none")
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    logits = []
    model.eval()
    with torch.no_grad():
        for x, _ in loader:
            z = model.forward_logits(x).squeeze(1).cpu().numpy()
            logits.extend(z.tolist())
    z_np = np.array(logits, dtype=np.float64)
    p_np = 1.0 / (1.0 + np.exp(-np.clip(z_np, -30.0, 30.0)))
    return z_np, p_np


def bootstrap_auc_and_acc_ci(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.50, n_boot: int = 1000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs, accs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(float(roc_auc_score(yt, yp)))
        accs.append(float(accuracy_score(yt, (yp >= threshold).astype(int)) * 100.0))
    auc_ci = (round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)) if aucs else (None, None)
    acc_ci = (round(float(np.percentile(accs, 2.5)), 2), round(float(np.percentile(accs, 97.5)), 2)) if accs else (None, None)
    return {
        "auc_ci95_lo": auc_ci[0],
        "auc_ci95_hi": auc_ci[1],
        "acc_ci95_lo": acc_ci[0],
        "acc_ci95_hi": acc_ci[1],
        "valid_bootstraps": len(aucs),
    }


def mcnemar_test(y_true: np.ndarray, p_base: np.ndarray, p_new: np.ndarray, th: float = 0.50) -> dict:
    pred_a = (p_base >= th).astype(int) == y_true
    pred_b = (p_new >= th).astype(int) == y_true
    n01 = int((pred_a & (~pred_b)).sum())  # base right, new wrong
    n10 = int(((~pred_a) & pred_b).sum())  # base wrong, new right
    denom = n01 + n10
    if denom == 0:
        return {"n10_improved": n10, "n01_regressed": n01, "chi2_cc": 0.0, "p_value": 1.0}
    chi2_val = ((abs(n10 - n01) - 1.0) ** 2) / denom if denom > 0 else 0.0
    p_val = float(chi2.sf(chi2_val, df=1))
    return {"n10_improved": n10, "n01_regressed": n01, "chi2_cc": round(float(chi2_val), 4), "p_value": p_val}


def paired_bootstrap_delta_auc(y_true: np.ndarray, p_base: np.ndarray, p_new: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        deltas.append(float(roc_auc_score(yt, p_new[idx]) - roc_auc_score(yt, p_base[idx])))
    deltas = np.array(deltas)
    obs = float(roc_auc_score(y_true, p_new) - roc_auc_score(y_true, p_base))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    # Two-sided bootstrap p-value around null delta=0
    p_two = float(2.0 * min((deltas <= 0).mean(), (deltas >= 0).mean()))
    return {
        "delta_auc": round(obs, 4),
        "delta_ci95_lo": round(float(lo), 4),
        "delta_ci95_hi": round(float(hi), 4),
        "p_value": min(1.0, round(p_two, 5)),
    }


def main():
    torch.set_num_threads(min(4, os.cpu_count() or 4))

    # Load cohorts cleanly
    _, df_val, _, _ = build_kermany_patient_splits(seed=42)
    val_paths = [os.path.join(BASE_DIR, p) for p in df_val["image_path"]]
    y_val = df_val["binary_label"].astype(int).to_numpy()

    df_k = pd.read_csv(os.path.join(MANIFEST_DIR, "kermany_manifest.csv"))
    df_ktest = df_k[df_k["split"] == "test"].copy().reset_index(drop=True)
    ktest_paths = [os.path.join(BASE_DIR, p) for p in df_ktest["image_path"]]
    y_ktest = df_ktest["binary_label"].astype(int).to_numpy()
    norm_m = (y_ktest == 0)
    im_m = norm_m & (~df_ktest["filename"].str.startswith("NORMAL2").to_numpy())
    n2_m = norm_m & df_ktest["filename"].str.startswith("NORMAL2").to_numpy()

    df_nih = pd.read_csv(os.path.join(MANIFEST_DIR, "nih_chestxray14_manifest.csv"))
    df_nih_clean = df_nih[df_nih["binary_clean_label"].isin([0, 1])].reset_index(drop=True)
    df_rsna = pd.read_csv(os.path.join(MANIFEST_DIR, "rsna_manifest.csv"))
    df_rsna_clean = df_rsna[df_rsna["binary_clean_label"].isin([0, 1])].reset_index(drop=True)
    df_cov = pd.read_csv(os.path.join(MANIFEST_DIR, "covid19_ieee_manifest.csv"))
    df_cov_nc = df_cov[df_cov["subgroup"].isin(["Non-COVID Pneumonia", "No Finding"])].reset_index(drop=True)
    df_cov_cv = df_cov[df_cov["subgroup"].isin(["COVID-19", "No Finding"])].reset_index(drop=True)
    df_chx = pd.read_csv(os.path.join(MANIFEST_DIR, "chexpert_manifest.csv"))
    df_chx_clean = df_chx[df_chx["binary_clean_label"].isin([0, 1])].reset_index(drop=True)

    # Read latency benchmark for proposed/res_224 if saved
    lat_map = {}
    ab_file = os.path.join(BASE_DIR, "results", "ablation_studies.json")
    if os.path.exists(ab_file):
        for a in json.load(open(ab_file)).get("ablations", []):
            lat_map[a["exp_name"]] = a.get("inference_latency_ms")
    adv_sum_file = os.path.join(ADV_RES_DIR, "advanced_experiments_summary.json")
    if os.path.exists(adv_sum_file):
        for a in json.load(open(adv_sum_file)):
            lat_map[a["exp_name"]] = a.get("latency_ms")

    # Store per-model predictions & rows
    preds_store: Dict[str, dict] = {}
    master_rows = []
    cal_rows = []
    ci_rows = []
    shortcut_rows = []

    for key, src, path, display_name in CORE_MODELS:
        if not os.path.exists(path):
            print(f"Skipping missing checkpoint: {key} ({path})", flush=True)
            continue
        print(f"Unified evaluation -> {key} ({display_name})...", flush=True)
        model, sz, pretrained, tot_p, train_p = load_any_model(key, src, path)

        v_z, v_p = predict_logits(model, val_paths, sz)
        T = fit_temperature(v_z, y_val)

        k_z, k_p = predict_logits(model, ktest_paths, sz)
        k_p_ts = 1.0 / (1.0 + np.exp(-np.clip(k_z / T, -30.0, 30.0)))

        # External predictions
        _, p_nih_c = predict_logits(model, [os.path.join(BASE_DIR, p) for p in df_nih_clean["image_path"]], sz)
        y_nih_c = df_nih_clean["binary_clean_label"].astype(int).to_numpy()
        _, p_nih_a = predict_logits(model, [os.path.join(BASE_DIR, p) for p in df_nih["image_path"]], sz)
        y_nih_a = df_nih["binary_label"].astype(int).to_numpy()
        _, p_rsna_c = predict_logits(model, [os.path.join(BASE_DIR, p) for p in df_rsna_clean["image_path"]], sz)
        y_rsna_c = df_rsna_clean["binary_clean_label"].astype(int).to_numpy()
        _, p_rsna_a = predict_logits(model, [os.path.join(BASE_DIR, p) for p in df_rsna["image_path"]], sz)
        y_rsna_a = df_rsna["binary_label"].astype(int).to_numpy()
        _, p_cov_nc = predict_logits(model, [os.path.join(BASE_DIR, p) for p in df_cov_nc["image_path"]], sz)
        y_cov_nc = df_cov_nc["binary_label"].astype(int).to_numpy()
        _, p_cov_cv = predict_logits(model, [os.path.join(BASE_DIR, p) for p in df_cov_cv["image_path"]], sz)
        y_cov_cv = df_cov_cv["binary_label"].astype(int).to_numpy()
        _, p_chx_a = predict_logits(model, [os.path.join(BASE_DIR, p) for p in df_chx["image_path"]], sz)
        y_chx_a = df_chx["binary_label"].astype(int).to_numpy()
        _, p_chx_c = predict_logits(model, [os.path.join(BASE_DIR, p) for p in df_chx_clean["image_path"]], sz)
        y_chx_c = df_chx_clean["binary_clean_label"].astype(int).to_numpy()

        m_val = compute_binary_metrics(y_val, v_p, 0.50)
        m50 = compute_binary_metrics(y_ktest, k_p, 0.50)
        m35 = compute_binary_metrics(y_ktest, k_p, 0.35)
        m50_ts = compute_binary_metrics(y_ktest, k_p_ts, 0.50)
        m35_ts = compute_binary_metrics(y_ktest, k_p_ts, 0.35)

        cal_val = compute_ece(y_val, v_p)
        cal_raw = compute_ece(y_ktest, k_p)
        cal_ts = compute_ece(y_ktest, k_p_ts)

        m_nih_c = compute_binary_metrics(y_nih_c, p_nih_c, 0.50)
        m_nih_a = compute_binary_metrics(y_nih_a, p_nih_a, 0.50)
        m_rsna_c = compute_binary_metrics(y_rsna_c, p_rsna_c, 0.50)
        m_rsna_a = compute_binary_metrics(y_rsna_a, p_rsna_a, 0.50)
        m_cov_nc = compute_binary_metrics(y_cov_nc, p_cov_nc, 0.50)
        m_cov_cv = compute_binary_metrics(y_cov_cv, p_cov_cv, 0.50)
        m_chx_a = compute_binary_metrics(y_chx_a, p_chx_a, 0.50)
        m_chx_c = compute_binary_metrics(y_chx_c, p_chx_c, 0.50)

        spec_im = round(float((k_p[im_m] < 0.50).mean() * 100.0), 2)
        spec_n2 = round(float((k_p[n2_m] < 0.50).mean() * 100.0), 2)

        # Latency check if missing
        lat = lat_map.get(key)
        if lat is None:
            import time
            x_d = torch.randn(1, 1, sz, sz)
            ts_list = []
            with torch.no_grad():
                for _ in range(5):
                    _ = model(x_d)
                for _ in range(40):
                    t0 = time.perf_counter()
                    _ = model(x_d)
                    ts_list.append((time.perf_counter() - t0) * 1000.0)
            lat = round(float(np.mean(ts_list)), 3)

        master_rows.append({
            "model_key": key,
            "display_name": display_name,
            "pretrained": pretrained,
            "input_size": sz,
            "total_params": tot_p,
            "trainable_params": train_p,
            "val_acc": m_val["accuracy"],
            "val_auc": m_val["roc_auc"],
            "kermany_acc_050": m50["accuracy"],
            "kermany_prec_050": m50["precision"],
            "kermany_sens_050": m50["sensitivity"],
            "kermany_spec_050": m50["specificity"],
            "kermany_spec_im": spec_im,
            "kermany_spec_n2": spec_n2,
            "kermany_f1_050": m50["f1_score"],
            "kermany_auc": m50["roc_auc"],
            "kermany_pr_auc": m50["pr_auc"],
            "kermany_tp": m50["confusion_matrix"]["tp"],
            "kermany_fp": m50["confusion_matrix"]["fp"],
            "kermany_tn": m50["confusion_matrix"]["tn"],
            "kermany_fn": m50["confusion_matrix"]["fn"],
            "kermany_acc_035": m35["accuracy"],
            "kermany_sens_035": m35["sensitivity"],
            "kermany_spec_035": m35["specificity"],
            "kermany_f1_035": m35["f1_score"],
            "test_ece_raw": cal_raw["ece"],
            "test_brier_raw": cal_raw["brier"],
            "val_temp_T": round(T, 4),
            "test_ece_ts": cal_ts["ece"],
            "test_brier_ts": cal_ts["brier"],
            "nih_clean_acc": m_nih_c["accuracy"],
            "nih_clean_sens": m_nih_c["sensitivity"],
            "nih_clean_spec": m_nih_c["specificity"],
            "nih_clean_auc": m_nih_c["roc_auc"],
            "nih_all_acc": m_nih_a["accuracy"],
            "nih_all_auc": m_nih_a["roc_auc"],
            "rsna_clean_acc": m_rsna_c["accuracy"],
            "rsna_clean_sens": m_rsna_c["sensitivity"],
            "rsna_clean_spec": m_rsna_c["specificity"],
            "rsna_clean_auc": m_rsna_c["roc_auc"],
            "rsna_all_auc": m_rsna_a["roc_auc"],
            "ieee_noncovid_acc": m_cov_nc["accuracy"],
            "ieee_noncovid_auc": m_cov_nc["roc_auc"],
            "ieee_covid_auc": m_cov_cv["roc_auc"],
            "chexpert_all_acc": m_chx_a["accuracy"],
            "chexpert_all_auc": m_chx_a["roc_auc"],
            "chexpert_clean_acc": m_chx_c["accuracy"],
            "chexpert_clean_auc": m_chx_c["roc_auc"],
            "latency_ms": lat,
        })

        cal_rows.append({
            "model_key": key,
            "val_ece_raw": cal_val["ece"],
            "val_brier_raw": cal_val["brier"],
            "val_temp_T": round(T, 4),
            "test_ece_raw": cal_raw["ece"],
            "test_ece_ts": cal_ts["ece"],
            "test_brier_raw": cal_raw["brier"],
            "test_brier_ts": cal_ts["brier"],
            "test_nll_raw": cal_raw["nll"],
            "test_nll_ts": cal_ts["nll"],
            "test_sens_035_raw": m35["sensitivity"],
            "test_spec_035_raw": m35["specificity"],
            "test_sens_035_ts": m35_ts["sensitivity"],
            "test_spec_035_ts": m35_ts["specificity"],
            "pct_ge_090": round(float((k_p >= 0.90).mean() * 100.0), 2),
            "pct_le_010": round(float((k_p <= 0.10).mean() * 100.0), 2),
        })

        # Bootstrap CIs across key cohorts
        for c_name, yt_c, yp_c in [
            ("Kermany_Val (n=865)", y_val, v_p),
            ("Kermany_Test (n=624)", y_ktest, k_p),
            ("NIH_Clean (n=1575)", y_nih_c, p_nih_c),
            ("RSNA_Clean (n=400)", y_rsna_c, p_rsna_c),
            ("IEEE8023_NonCOVID (n=208)", y_cov_nc, p_cov_nc),
            ("CheXpert_Absent (n=202)", y_chx_a, p_chx_a),
            ("CheXpert_Clean (n=34)", y_chx_c, p_chx_c),
        ]:
            ci = bootstrap_auc_and_acc_ci(yt_c, yp_c, 0.50, n_boot=1000, seed=42)
            ci_rows.append({
                "model_key": key,
                "cohort": c_name,
                "n_total": int(len(yt_c)),
                "n_pos": int((yt_c == 1).sum()),
                "n_neg": int((yt_c == 0).sum()),
                "roc_auc": round(float(roc_auc_score(yt_c, yp_c)), 4),
                "acc_050": round(float(accuracy_score(yt_c, (yp_c >= 0.50).astype(int)) * 100.0), 2),
                **ci,
            })

        # Shortcut border/lung masking on Kermany Test (n=624)
        arr_full = AdvancedCXRDataset(ktest_paths, y_ktest.tolist(), sz, "none").images_uint8.astype(np.float32) / 255.0
        b_lo, b_hi = int(0.15 * sz), int(0.85 * sz)
        l_lo, l_hi = int(0.20 * sz), int(0.80 * sz)
        arr_nb = arr_full.copy()
        arr_nb[:, :b_lo, :] = 0.0; arr_nb[:, b_hi:, :] = 0.0; arr_nb[:, :, :b_lo] = 0.0; arr_nb[:, :, b_hi:] = 0.0
        arr_ob = arr_full.copy()
        arr_ob[:, l_lo:l_hi, l_lo:l_hi] = 0.0

        def _pred_arr(arr):
            x_t = torch.from_numpy(arr).unsqueeze(1).float()
            out = []
            with torch.no_grad():
                for i in range(0, len(x_t), 32):
                    out.extend(model(x_t[i:i+32]).squeeze(1).cpu().numpy().tolist())
            return np.array(out, dtype=float)

        p_nb = _pred_arr(arr_nb)
        p_ob = _pred_arr(arr_ob)
        m_nb = compute_binary_metrics(y_ktest, p_nb, 0.50)
        m_ob = compute_binary_metrics(y_ktest, p_ob, 0.50)

        target_layer = model.block4.relu if key in ("proposed", "res_224", "scratch_focal_ls", "scratch_domgen") else model.get_target_layer()
        gcam = GenericGradCAM(model, target_layer)
        tp_idx = np.where((y_ktest == 1) & (k_p >= 0.50))[0][:60]
        gc_ratios, gh_shape = [], None
        for idx in tp_idx:
            hm = gcam.generate(torch.from_numpy(arr_full[idx:idx+1]).unsqueeze(1).float())
            gh, gw = hm.shape
            gh_shape = f"{gh}x{gw}"
            r0, r1 = int(0.15 * gh), max(int(0.85 * gh), int(0.15 * gh) + 1)
            c0, c1 = int(0.15 * gw), max(int(0.85 * gw), int(0.15 * gw) + 1)
            area_baseline = ((r1 - r0) * (c1 - c0)) / float(gh * gw)
            gc_ratios.append(float(hm[r0:r1, c0:c1].sum()) / (float(hm.sum()) + 1e-8))
        gcam.remove()

        shortcut_rows.append({
            "model_key": key,
            "full_acc_050": m50["accuracy"],
            "full_auc": m50["roc_auc"],
            "no_border_acc_050": m_nb["accuracy"],
            "no_border_spec_050": m_nb["specificity"],
            "no_border_auc": m_nb["roc_auc"],
            "auc_drop_no_border": round(m50["roc_auc"] - m_nb["roc_auc"], 4),
            "only_border_acc_050": m_ob["accuracy"],
            "only_border_auc": m_ob["roc_auc"],
            "gradcam_grid": gh_shape,
            "uniform_area_baseline": round(area_baseline, 4) if tp_idx.size > 0 else None,
            "tp_gradcam_center_frac": round(float(np.mean(gc_ratios)) if gc_ratios else 0.0, 4),
        })

        preds_store[key] = {
            "display": display_name,
            "k_p": k_p, "k_p_ts": k_p_ts,
            "p_nih_c": p_nih_c, "p_rsna_c": p_rsna_c, "p_cov_nc": p_cov_nc, "p_chx_c": p_chx_c,
            "cal_raw_bins": cal_raw["bins"], "cal_ts_bins": cal_ts["bins"],
            "cm": m50["confusion_matrix"],
        }

    df_master = pd.DataFrame(master_rows)
    df_master.to_csv(os.path.join(ADV_RES_DIR, "full_architecture_comparison.csv"), index=False)
    pd.DataFrame(cal_rows).to_csv(os.path.join(ADV_RES_DIR, "calibration_all_models.csv"), index=False)
    pd.DataFrame(ci_rows).to_csv(os.path.join(ADV_RES_DIR, "bootstrap_cis_and_stats.csv"), index=False)
    pd.DataFrame(shortcut_rows).to_csv(os.path.join(ADV_RES_DIR, "shortcut_masking_all_models.csv"), index=False)

    # Paired statistical tests against 'proposed' baseline
    stat_rows = []
    base = preds_store["proposed"]
    for key, st in preds_store.items():
        if key == "proposed":
            continue
        mc = mcnemar_test(y_ktest, base["k_p"], st["k_p"], 0.50)
        dk = paired_bootstrap_delta_auc(y_ktest, base["k_p"], st["k_p"])
        dr = paired_bootstrap_delta_auc(y_rsna_c, base["p_rsna_c"], st["p_rsna_c"])
        dn = paired_bootstrap_delta_auc(y_nih_c, base["p_nih_c"], st["p_nih_c"])
        dc = paired_bootstrap_delta_auc(y_cov_nc, base["p_cov_nc"], st["p_cov_nc"])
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
    pd.DataFrame(stat_rows).to_csv(os.path.join(ADV_RES_DIR, "statistical_significance_tests.csv"), index=False)

    # --- PLOTS ---
    plot_keys = [k for k in ["proposed", "res_224", "scratch_domgen", "resnet18_tl", "resnet18_domgen", "efficientnet_b0_tl", "densenet121_tl"] if k in preds_store]

    # 1. ROC Curves (Kermany Test, RSNA Clean, NIH Clean)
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

    # 2. PR Curves (Kermany Test + RSNA Clean)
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

    # 3. Confusion Matrices Grid (Kermany Test @0.50)
    cm_keys = [k for k in ["proposed", "res_224", "scratch_domgen", "resnet18_tl", "resnet18_domgen", "efficientnet_b0_tl", "densenet121_tl"] if k in preds_store]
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

    # 4. Reliability Diagrams (6 architectures)
    rel_keys = [k for k in ["proposed", "res_224", "scratch_domgen", "resnet18_domgen", "efficientnet_b0_tl", "densenet121_tl"] if k in preds_store]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, k in zip(axes.flatten(), rel_keys):
        rb = preds_store[k]["cal_raw_bins"]
        tb = preds_store[k]["cal_ts_bins"]
        rx = [b["mean_conf"] for b in rb if b["count"] > 0]
        ry = [b["frac_pos"] for b in rb if b["count"] > 0]
        tx = [b["mean_conf"] for b in tb if b["count"] > 0]
        ty = [b["frac_pos"] for b in tb if b["count"] > 0]
        row_c = [r for r in cal_rows if r["model_key"] == k][0]
        ax.plot([0, 1], [0, 1], "--", color="gray", label="Ideal")
        ax.plot(rx, ry, marker="o", lw=1.8, label=f"Raw (ECE={row_c['test_ece_raw']})")
        ax.plot(tx, ty, marker="s", lw=1.8, label=f"Val-TS T={row_c['val_temp_T']} (ECE={row_c['test_ece_ts']})")
        ax.set_title(f"{k} Reliability")
        ax.set_xlabel("Mean Confidence"); ax.set_ylabel("Observed Pos Frac")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=7.5)
    plt.tight_layout()
    plt.savefig(os.path.join(ADV_RES_DIR, "advanced_reliability_diagrams.png"), dpi=150)
    plt.close()

    # 5. Architecture Comparison Bar Chart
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
    df_sc = pd.DataFrame(shortcut_rows)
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

    # Record reproducibility config
    with open(os.path.join(ADV_RES_DIR, "reproducibility_advanced_config.json"), "w") as f:
        json.dump({
            "seed": 42,
            "kermany_train_dedup_n": 4325,
            "kermany_patient_grouped_val_n": 865,
            "kermany_official_test_n": 624,
            "specs": ADVANCED_SPECS,
            "evaluated_models": [r["model_key"] for r in master_rows],
        }, f, indent=2)

    print("\n=== UNIFIED COMPARISON SUMMARY ===", flush=True)
    print(df_master[["model_key", "pretrained", "total_params", "trainable_params", "kermany_acc_050", "kermany_auc", "rsna_clean_auc", "nih_clean_auc", "chexpert_clean_auc", "test_ece_raw", "latency_ms"]].to_string(), flush=True)


if __name__ == "__main__":
    main()
