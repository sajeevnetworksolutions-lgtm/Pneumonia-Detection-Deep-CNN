"""
Optional Multi-Dataset Training Experiment (Strictly Separate from Primary Kermany Model)
========================================================================================

Trains a separate 4-tier CNN on Kermany train + NIH ChestX-ray14 validation split
(used purely as external training augmentation, NEVER touching NIH test, Kermany test=624,
RSNA, IEEE8023 COVID-19, or CheXpert evaluation cohorts).

Results are stored separately in:
- saved_models/multidataset/best_model.pth
- results/optional_multidataset_experiment.json
"""

import json
import os
import pandas as pd
import torch

from evaluate import (
    compute_binary_metrics,
    load_trained_model,
    predict_manifest,
    run_experiment_a_kermany,
)
from train import BASE_DIR, MANIFEST_DIR, RESULTS_DIR, SAVED_MODELS_DIR, build_kermany_patient_splits, train_experiment


def run_optional_multidataset_training(epochs: int = 8, seed: int = 42) -> dict:
    df_k_train, df_k_val, _, df_k_test = build_kermany_patient_splits(seed=seed)

    # Add NIH validation split ONLY (keeping NIH test split completely untouched for evaluation)
    nih_csv = os.path.join(MANIFEST_DIR, "nih_chestxray14_manifest.csv")
    if os.path.exists(nih_csv):
        df_nih = pd.read_csv(nih_csv)
        df_nih_val = df_nih[(df_nih["split"] == "val") & (df_nih["binary_clean_label"].isin([0, 1]))].copy()
        df_nih_val["binary_label"] = df_nih_val["binary_clean_label"].astype(int)
        df_combined_train = pd.concat([
            df_k_train[["image_path", "binary_label", "patient_id"]],
            df_nih_val[["image_path", "binary_label", "patient_id"]],
        ], ignore_index=True)
    else:
        df_nih_val = pd.DataFrame()
        df_combined_train = df_k_train[["image_path", "binary_label", "patient_id"]].copy()

    history = train_experiment(
        exp_name="multidataset",
        epochs=epochs,
        seed=seed,
        custom_df_train=df_combined_train,
        custom_df_val=df_k_val[["image_path", "binary_label", "patient_id"]].copy(),
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = os.path.join(SAVED_MODELS_DIR, "multidataset", "best_model.pth")
    model, cfg = load_trained_model(ckpt_path, device=device)

    # Evaluate on untouched Kermany official test (624) and untouched NIH test split (not val!)
    y_prob_k = predict_manifest(model, df_k_test, input_size=150, device=device)
    m_k50 = compute_binary_metrics(df_k_test["binary_label"].to_numpy(), y_prob_k, 0.50)

    nih_test_metrics = None
    if os.path.exists(nih_csv):
        df_nih = pd.read_csv(nih_csv)
        df_nih_test = df_nih[(df_nih["split"] == "test") & (df_nih["binary_clean_label"].isin([0, 1]))].copy()
        if len(df_nih_test) > 0:
            y_prob_n = predict_manifest(model, df_nih_test, input_size=150, device=device)
            nih_test_metrics = compute_binary_metrics(df_nih_test["binary_clean_label"].to_numpy(), y_prob_n, 0.50)

    out = {
        "experiment": "Optional Multi-Dataset Training (Kermany Train + NIH Val)",
        "note": "Strictly separated from Experiment A primary Kermany-only benchmark.",
        "extra_nih_val_samples": int(len(df_nih_val)),
        "training_history": history,
        "kermany_official_test_at_0_50": m_k50,
        "nih_untouched_test_clean_at_0_50": nih_test_metrics,
    }
    with open(os.path.join(RESULTS_DIR, "optional_multidataset_experiment.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    run_optional_multidataset_training()
