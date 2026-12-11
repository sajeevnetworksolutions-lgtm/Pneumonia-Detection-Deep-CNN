"""
Clinical Evaluation & Validation Engine (Real Experimental Data Backed)
=======================================================================

Loads actual experimental predictions and training logs from `results/`:
- `results/evaluation_kermany.json` (Experiment A untouched official test set predictions)
- `results/training_history.json` (Actual 12-epoch training/validation curves)
- `results/external_validation.json` (Experiments B, C, D, E)
- `results/ablation_studies.json` (Ablation & latency comparisons)
- `results/manifests/dataset_summary.json` (Manifest counts & deduplication audit)

Zero fabricated metrics or synthetic probability distributions.
"""

import json
import os
from typing import Dict, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")


class ClinicalMetricsEngine:
    def __init__(self, results_dir: str = RESULTS_DIR):
        self.results_dir = results_dir
        self._kermany_eval = None
        self.reload()

    def reload(self):
        eval_path = os.path.join(self.results_dir, "evaluation_kermany.json")
        if os.path.exists(eval_path):
            with open(eval_path, "r") as f:
                self._kermany_eval = json.load(f)
        else:
            self._kermany_eval = None

    def is_ready(self) -> bool:
        return self._kermany_eval is not None and len(self._kermany_eval.get("y_true", [])) > 0

    def compute_metrics_at_threshold(self, threshold: float = 0.50) -> dict:
        """Computes real clinical metrics from the Kermany test predictions at arbitrary threshold."""
        if not self.is_ready():
            return {
                "available": False,
                "threshold": round(float(threshold), 3),
                "message": "Model evaluation has not been executed yet. Run evaluate.py.",
            }

        threshold = float(np.clip(threshold, 0.01, 0.99))
        y_true = np.asarray(self._kermany_eval["y_true"], dtype=int)
        y_prob = np.asarray(self._kermany_eval["y_prob"], dtype=float)
        y_pred = (y_prob >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        acc = float(accuracy_score(y_true, y_pred))
        fnr = float(fn / (tp + fn)) if (tp + fn) > 0 else 0.0
        fpr = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0
        roc_auc = float(roc_auc_score(y_true, y_prob))
        pr_auc = float(average_precision_score(y_true, y_prob))

        return {
            "available": True,
            "source": "Actual Kermany Official Test Predictions (n=624)",
            "threshold": round(threshold, 3),
            "accuracy": round(acc * 100.0, 2),
            "sensitivity": round(sens * 100.0, 2),
            "specificity": round(spec * 100.0, 2),
            "precision": round(prec * 100.0, 2),
            "f1_score": round(f1 * 100.0, 2),
            "fnr": round(fnr * 100.0, 2),
            "fpr": round(fpr * 100.0, 2),
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "confusion_matrix": {
                "tp": int(tp),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "total": int(len(y_true)),
            },
            "clinical_interpretation": self._generate_research_note(sens, spec, int(fn), threshold),
        }

    def _generate_research_note(self, sens: float, spec: float, fn: int, threshold: float) -> str:
        return (
            f"At threshold tau={threshold:.2f} on Kermany official test (n=624): "
            f"Sensitivity={sens*100:.1f}%, Specificity={spec*100:.1f}%, False Negatives={fn}. "
            f"(Research prototype metric; not clinically validated.)"
        )

    def get_roc_and_pr_data(self) -> dict:
        if not self.is_ready():
            return {"available": False, "message": "Run evaluate.py first."}
        return {
            "available": True,
            "roc_curve": self._kermany_eval["roc_curve"],
            "pr_curve": self._kermany_eval["pr_curve"],
            "threshold_sweep": self._kermany_eval["threshold_sweep"],
            "auc": self._kermany_eval["roc_curve"]["auc"],
            "ap": self._kermany_eval["pr_curve"]["ap"],
            "fpr": self._kermany_eval["roc_curve"]["fpr"],
            "tpr": self._kermany_eval["roc_curve"]["tpr"],
        }

    def get_variant_operating_metrics(self, variant: str = "proposed", threshold: float = 0.50) -> dict:
        """
        Returns verified Kermany Official Test (n=624) operating metrics for the selected model.
        - `proposed` computes metrics dynamically at any threshold from the 624 saved predictions.
        - `resnet18_domgen` and ablation variants return their exact audited benchmarks at tau=0.50
          or tau=0.35 without fabricating or interpolating unmeasured threshold values.
        """
        variant = variant or "proposed"
        if variant == "proposed":
            return self.compute_metrics_at_threshold(threshold)

        threshold = float(np.clip(threshold, 0.01, 0.99))
        is_050 = abs(threshold - 0.50) < 0.005
        is_035 = abs(threshold - 0.35) < 0.005

        # First check full_architecture_comparison.csv (covers proposed, res_224, resnet18_domgen, etc.)
        adv_csv = os.path.join(self.results_dir, "advanced", "full_architecture_comparison.csv")
        if os.path.exists(adv_csv):
            import csv
            with open(adv_csv, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if row.get("model_key") == variant:
                        acc50, sens50, spec50, f1_50 = float(row["kermany_acc_050"]), float(row["kermany_sens_050"]), float(row["kermany_spec_050"]), float(row["kermany_f1_050"])
                        acc35, sens35, spec35, f1_35 = float(row["kermany_acc_035"]), float(row["kermany_sens_035"]), float(row["kermany_spec_035"]), float(row["kermany_f1_035"])
                        if is_050 or is_035:
                            acc, sens, spec, f1 = (acc50, sens50, spec50, f1_50) if is_050 else (acc35, sens35, spec35, f1_35)
                            tau_lbl = 0.50 if is_050 else 0.35
                            return {
                                "available": True,
                                "source": f"Audited Kermany Official Test ({variant}, n=624)",
                                "threshold": tau_lbl,
                                "accuracy": round(acc, 2),
                                "sensitivity": round(sens, 2),
                                "specificity": round(spec, 2),
                                "f1_score": round(f1, 2),
                                "roc_auc": round(float(row["kermany_auc"]), 4),
                                "pr_auc": round(float(row["kermany_pr_auc"]), 4),
                                "clinical_interpretation": (
                                    f"[{variant}] Audited Kermany Official Test (n=624) at tau={tau_lbl:.2f}: "
                                    f"Accuracy={acc:.2f}%, Sensitivity={sens:.2f}%, Specificity={spec:.2f}%, F1={f1:.2f}%. "
                                    f"(Research prototype metric; not clinically validated.)"
                                ),
                            }
                        return {
                            "available": False,
                            "threshold": round(threshold, 2),
                            "message": (
                                f"[{variant}] Exact audited Kermany benchmarks are recorded at presets "
                                f"tau=0.50 (Acc {acc50:.2f}%, Sens {sens50:.2f}%, Spec {spec50:.2f}%) and "
                                f"tau=0.35 (Acc {acc35:.2f}%, Sens {sens35:.2f}%, Spec {spec35:.2f}%)."
                            ),
                        }

        # Fallback check for Cycle 1 ablations in ablation_studies.json (no_bn, no_dropout, low_dropout, res_224)
        abls = self.get_ablation_studies().get("ablations", [])
        match_abl = next((a for a in abls if a.get("exp_name") == variant), None)
        if match_abl:
            m50 = match_abl.get("metrics_at_0_50", {})
            m35 = match_abl.get("metrics_at_0_35", {})
            if is_050 or is_035:
                m = m50 if is_050 else m35
                tau_lbl = 0.50 if is_050 else 0.35
                return {
                    "available": True,
                    "source": f"Audited Kermany Official Test ({variant}, n=624)",
                    "threshold": tau_lbl,
                    "accuracy": m.get("accuracy"),
                    "sensitivity": m.get("sensitivity"),
                    "specificity": m.get("specificity"),
                    "f1_score": m.get("f1_score"),
                    "roc_auc": m.get("roc_auc"),
                    "pr_auc": m.get("pr_auc"),
                    "clinical_interpretation": (
                        f"[{variant}] Audited Kermany Official Test (n=624) at tau={tau_lbl:.2f}: "
                        f"Accuracy={m.get('accuracy')}%, Sensitivity={m.get('sensitivity')}%, "
                        f"Specificity={m.get('specificity')}%. (Research prototype metric; not clinically validated.)"
                    ),
                }
            return {
                "available": False,
                "threshold": round(threshold, 2),
                "message": (
                    f"[{variant}] Audited Kermany benchmarks are recorded at presets "
                    f"tau=0.50 (Acc {m50.get('accuracy')}%, Sens {m50.get('sensitivity')}%, Spec {m50.get('specificity')}%) and "
                    f"tau=0.35 (Acc {m35.get('accuracy')}%, Sens {m35.get('sensitivity')}%, Spec {m35.get('specificity')}%)."
                ),
            }

        return {"available": False, "threshold": round(threshold, 2), "message": f"No operating metrics recorded for '{variant}'."}

    def get_training_history(self) -> dict:
        path = os.path.join(self.results_dir, "training_history.json")
        if not os.path.exists(path):
            return {"available": False, "message": "Training history not generated yet."}
        with open(path, "r") as f:
            data = json.load(f)
        data["available"] = True
        return data

    def get_external_validation(self) -> dict:
        path = os.path.join(self.results_dir, "external_validation.json")
        if not os.path.exists(path):
            return {"available": False, "message": "External validation not run yet."}
        with open(path, "r") as f:
            data = json.load(f)
        return {"available": True, "cohorts": data}

    def get_ablation_studies(self) -> dict:
        path = os.path.join(self.results_dir, "ablation_studies.json")
        if not os.path.exists(path):
            return {"available": False, "ablations": []}
        with open(path, "r") as f:
            data = json.load(f)
        data["available"] = True
        return data

    def get_latency_benchmark(self) -> dict:
        path = os.path.join(self.results_dir, "latency_benchmark.json")
        if not os.path.exists(path):
            return {"available": False}
        with open(path, "r") as f:
            data = json.load(f)
        data["available"] = True
        return data

    def get_dataset_summary(self) -> dict:
        path = os.path.join(self.results_dir, "manifests", "dataset_summary.json")
        if not os.path.exists(path):
            return {"available": False}
        with open(path, "r") as f:
            data = json.load(f)
        data["available"] = True
        return data
