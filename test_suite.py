"""
Automated Test Suite for AURA-PNEUMO Research System
====================================================

Explicitly separates:
1. Unit Tests (preprocessing, splitting, duplicate detection, model architecture,
   Grad-CAM, metrics, label mapping, report generation)
2. Integration Tests (FastAPI endpoints, end-to-end upload -> inference -> Grad-CAM -> report)
3. Experimental Artifact Verification Tests (trained checkpoints, Kermany test results,
   external dataset evaluations, ablation results)
"""

import io
import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch
from fastapi.testclient import TestClient
from PIL import Image

from data_pipeline import (
    CXRDataset,
    apply_affine_augmentation,
    preprocess_radiograph,
    rgb_to_clinical_grayscale,
)
from dataset_manager import (
    DATASET_REGISTRY,
    audit_duplicates_and_save_manifests,
    get_all_dataset_status,
    sha256_bytes,
)
from evaluate import compute_binary_metrics
from explainability import GradCAM, create_side_by_side_panel, overlay_heatmap
from model_torch import PneumoniaCNN, initialize_model
from report_generator import build_clinical_report_html
from train import build_kermany_patient_splits

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MANIFEST_DIR = os.path.join(RESULTS_DIR, "manifests")
SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")


def _make_dummy_png_bytes(width: int = 200, height: int = 200) -> bytes:
    arr = np.random.default_rng(123).integers(20, 220, size=(height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


class Test01UnitComponents(unittest.TestCase):
    """Unit tests for core ML, data, and explainability building blocks."""

    def test_itu_bt601_grayscale_and_preprocessing(self):
        # Pure red, green, blue verification of ITU-R BT.601 formula
        rgb = np.zeros((10, 10, 3), dtype=np.uint8)
        rgb[:, :, 0] = 100
        rgb[:, :, 1] = 200
        rgb[:, :, 2] = 50
        gray = rgb_to_clinical_grayscale(rgb)
        expected = 0.299 * 100 + 0.587 * 200 + 0.114 * 50
        self.assertAlmostEqual(float(gray[0, 0]), expected, places=4)

        png_bytes = _make_dummy_png_bytes(320, 280)
        res = preprocess_radiograph(png_bytes, target_size=(150, 150))
        self.assertEqual(res["tensor"].shape, (1, 1, 150, 150))
        self.assertEqual(res["original_shape"], (280, 320))
        self.assertGreaterEqual(float(res["normalized_np"].min()), 0.0)
        self.assertLessEqual(float(res["normalized_np"].max()), 1.0)

        # Reject invalid bytes
        with self.assertRaises(Exception):
            preprocess_radiograph(b"not-a-valid-image")

    def test_affine_augmentation_bounds(self):
        base = np.random.default_rng(7).random((150, 150), dtype=np.float32)
        aug = apply_affine_augmentation(base, seed=7)
        self.assertEqual(aug.shape, (150, 150))
        self.assertGreaterEqual(float(aug.min()), 0.0)
        self.assertLessEqual(float(aug.max()), 1.0)

    def test_model_architecture_and_ablation_variants(self):
        model = initialize_model(device="cpu", input_size=150, use_bn=True)
        summary = model.get_parameter_summary()
        # Exact mathematical parameter count for Section 8 specification: 3,043,521 trainable
        self.assertEqual(summary["trainable_parameters"], 3043521)
        self.assertEqual(summary["flatten_dim"], 20736)

        shapes = model.trace_tensor_dimensions()
        expected_shapes = [
            [1, 1, 150, 150],
            [1, 32, 75, 75],
            [1, 64, 37, 37],
            [1, 128, 18, 18],
            [1, 256, 9, 9],
            [1, 20736],
            [1, 128],
            [1, 1],
        ]
        self.assertEqual([s["shape"] for s in shapes], expected_shapes)

        # Forward propagation check
        x = torch.rand(2, 1, 150, 150)
        probs = model(x)
        self.assertEqual(probs.shape, (2, 1))
        self.assertTrue(((probs >= 0.0) & (probs <= 1.0)).all())

        # Variant checks (no_bn and 224x224)
        m_nobn = initialize_model(device="cpu", input_size=150, use_bn=False)
        self.assertLess(m_nobn.get_parameter_summary()["trainable_parameters"], 3043521)
        m_224 = initialize_model(device="cpu", input_size=224, use_bn=True)
        self.assertEqual(m_224(torch.rand(2, 1, 224, 224)).shape, (2, 1))

    def test_gradcam_real_gradients(self):
        model = initialize_model(device="cpu")
        cam = GradCAM(model)
        x = torch.rand(1, 1, 150, 150)
        heatmap = cam.generate_heatmap(x)
        self.assertEqual(heatmap.shape, (18, 18))
        self.assertGreaterEqual(float(heatmap.min()), 0.0)
        self.assertLessEqual(float(heatmap.max()), 1.0)
        self.assertIsNotNone(cam.gradients)
        self.assertIsNotNone(cam.activations)

        base_img = np.random.default_rng(1).integers(0, 255, (240, 300), dtype=np.uint8)
        overlay = overlay_heatmap(base_img, heatmap, colormap="turbo", alpha=0.5)
        self.assertEqual(overlay["blended_rgb"].shape, (240, 300, 3))
        panel = create_side_by_side_panel(overlay["original_rgb"], overlay["heatmap_colored"], overlay["blended_rgb"])
        self.assertEqual(panel.shape[0], 360 + 28)
        cam.remove_hooks()

    def test_metrics_and_threshold_tradeoff(self):
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.4, 0.8, 0.3, 0.4, 0.7, 0.9])
        m50 = compute_binary_metrics(y_true, y_prob, threshold=0.50)
        m35 = compute_binary_metrics(y_true, y_prob, threshold=0.35)
        self.assertEqual(m50["confusion_matrix"]["tp"] + m50["confusion_matrix"]["fn"], 4)
        self.assertEqual(m50["confusion_matrix"]["tn"] + m50["confusion_matrix"]["fp"], 4)
        self.assertGreaterEqual(m35["sensitivity"], m50["sensitivity"])

    def test_duplicate_detection_logic(self):
        fake_bytes = b"identical-image-payload"
        sha = sha256_bytes(fake_bytes)
        sample_manifests = {
            "test_ds": [
                {"dataset": "test_ds", "split": "train", "filename": "a.png", "patient_id": "p1", "binary_label_str": "Normal", "sha256": sha, "dhash": "0000"},
                {"dataset": "test_ds", "split": "test", "filename": "b.png", "patient_id": "p2", "binary_label_str": "Normal", "sha256": sha, "dhash": "0000"},
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            import dataset_manager as dm
            orig_dir = dm.MANIFEST_DIR
            dm.MANIFEST_DIR = tmp
            try:
                summary = audit_duplicates_and_save_manifests(sample_manifests)
                self.assertEqual(summary["integrity_audit"]["kermany_cross_split_exact_image_leaks"], 1)
            finally:
                dm.MANIFEST_DIR = orig_dir

    def test_case_list_skips_missing_files_on_fresh_clone(self):
        import dataset_manager as dm
        with tempfile.TemporaryDirectory() as tmp:
            orig_dir = dm.MANIFEST_DIR
            dm.MANIFEST_DIR = tmp
            try:
                fake_csv = os.path.join(tmp, "fake_manifest.csv")
                pd.DataFrame([{
                    "filename": "missing.png",
                    "image_path": "data/nonexistent_dir/missing.png",
                    "split": "test",
                    "patient_id": "p0",
                    "original_label": "Normal",
                    "binary_label_str": "Normal",
                }]).to_csv(fake_csv, index=False)
                self.assertEqual(dm.get_dataset_case_list("fake"), [])
            finally:
                dm.MANIFEST_DIR = orig_dir

    def test_report_html_disclaimer(self):
        html = build_clinical_report_html(
            patient_id="SUBJ-1", accession_no="ACC-1", prediction_label="Normal",
            probability=0.12, threshold=0.50, triage_tier="LOW", sensitivity=95.0, specificity=90.0,
            original_b64="data:image/png;base64,AA==", gradcam_b64="data:image/png;base64,AA=="
        )
        self.assertIn("RESEARCH PROTOTYPE DISCLAIMER", html)
        self.assertIn("NOT an independently cleared", html)


class Test02DatasetAndSplitIntegrity(unittest.TestCase):
    """Tests real acquired dataset manifests, label mappings, and zero-leakage splitting."""

    def test_manifests_and_patient_splits(self):
        kermany_csv = os.path.join(MANIFEST_DIR, "kermany_manifest.csv")
        if not os.path.exists(kermany_csv):
            self.skipTest("Datasets not yet acquired locally.")

        df_train, df_val, df_val_off, df_test = build_kermany_patient_splits(seed=42)
        self.assertEqual(len(df_test), 624)
        self.assertEqual(len(df_val_off), 16)
        self.assertGreater(len(df_train), 3500)
        self.assertGreater(len(df_val), 400)

        # Verify zero patient overlap across train, val, and untouched official test
        p_tr = set(df_train["patient_id"])
        p_va = set(df_val["patient_id"])
        p_te = set(df_test["patient_id"])
        self.assertEqual(len(p_tr & p_va), 0)
        self.assertEqual(len(p_tr & p_te), 0)
        self.assertEqual(len(p_va & p_te), 0)


class Test03APIIntegration(unittest.TestCase):
    """End-to-end FastAPI integration tests from image upload through Grad-CAM and reports."""

    @classmethod
    def setUpClass(cls):
        from app import app
        cls.client = TestClient(app)

    def test_endpoints_health_datasets_arch(self):
        r_h = self.client.get("/api/health")
        self.assertEqual(r_h.status_code, 200)
        self.assertIn("research_disclaimer", r_h.json())

        r_d = self.client.get("/api/datasets")
        self.assertEqual(r_d.status_code, 200)
        self.assertGreaterEqual(len(r_d.json()["datasets"]), 5)

        r_a = self.client.get("/api/architecture")
        self.assertEqual(r_a.status_code, 200)
        self.assertEqual(r_a.json()["trainable_parameters"], 3043521)

    def test_upload_inference_gradcam_and_error_handling(self):
        # 1. Invalid image should return HTTP 400
        r_bad = self.client.post(
            "/api/diagnose",
            files={"file": ("corrupt.png", b"invalid-bytes", "image/png")},
            data={"threshold": "0.50"},
        )
        self.assertEqual(r_bad.status_code, 400)

        # 2. Valid image upload -> real inference + Grad-CAM + side-by-side
        img_bytes = _make_dummy_png_bytes(256, 256)
        r_ok = self.client.post(
            "/api/diagnose",
            files={"file": ("test_cxr.png", img_bytes, "image/png")},
            data={"threshold": "0.35", "colormap": "turbo", "alpha": "0.50", "model_variant": "proposed"},
        )
        self.assertEqual(r_ok.status_code, 200)
        body = r_ok.json()
        self.assertTrue(body["success"])
        self.assertIn(body["prediction"], ["Normal", "Pneumonia"])
        self.assertGreaterEqual(body["probability"], 0.0)
        self.assertLessEqual(body["probability"], 1.0)
        self.assertTrue(body["images"]["blended"].startswith("data:image/png;base64,"))
        self.assertTrue(body["images"]["side_by_side"].startswith("data:image/png;base64,"))

        # 3. Printable report endpoint
        r_rep = self.client.post(
            "/api/report/html",
            data={
                "patient_id": "INT-TEST",
                "accession_no": "ACC-INT",
                "prediction_label": body["prediction"],
                "probability": str(body["probability"]),
                "threshold": "0.35",
                "triage_tier": body["triage_tier"],
                "sensitivity": "90.0",
                "specificity": "85.0",
                "original_b64": body["images"]["original"],
                "gradcam_b64": body["images"]["blended"],
            },
        )
        self.assertEqual(r_rep.status_code, 200)
        self.assertIn("RESEARCH PROTOTYPE DISCLAIMER", r_rep.text)

    def test_models_endpoint_and_no_silent_fallback(self):
        r_m = self.client.get("/api/models")
        self.assertEqual(r_m.status_code, 200)
        models = {m["key"]: m for m in r_m.json()["models"]}
        self.assertIn("proposed", models)
        self.assertIn("resnet18_domgen", models)
        self.assertTrue(models["proposed"]["available"])
        self.assertTrue(models["resnet18_domgen"]["available"])

        img_bytes = _make_dummy_png_bytes(200, 200)
        r_unknown = self.client.post(
            "/api/diagnose",
            files={"file": ("x.png", img_bytes, "image/png")},
            data={"model_variant": "unknown_arch"},
        )
        self.assertEqual(r_unknown.status_code, 400)

        # Missing optional checkpoint must raise 404 instead of silently substituting `proposed`
        import app as app_mod
        orig_candidates = list(app_mod.MODEL_SPECS["no_bn"]["candidates"])
        orig_cache = app_mod.MODEL_CACHE.pop("no_bn", None)
        app_mod.MODEL_SPECS["no_bn"]["candidates"] = [os.path.join("saved_models", "does_not_exist_123.pth")]
        try:
            r_missing = self.client.post(
                "/api/diagnose",
                files={"file": ("x.png", img_bytes, "image/png")},
                data={"model_variant": "no_bn"},
            )
            self.assertEqual(r_missing.status_code, 404)
        finally:
            app_mod.MODEL_SPECS["no_bn"]["candidates"] = orig_candidates
            if orig_cache is not None:
                app_mod.MODEL_CACHE["no_bn"] = orig_cache

    def test_resnet18_domgen_inference_gradcam_and_metrics(self):
        img_bytes = _make_dummy_png_bytes(256, 256)
        r50 = self.client.post(
            "/api/diagnose",
            files={"file": ("res18_test.png", img_bytes, "image/png")},
            data={"threshold": "0.50", "colormap": "turbo", "alpha": "0.50", "model_variant": "resnet18_domgen"},
        )
        self.assertEqual(r50.status_code, 200)
        b50 = r50.json()
        self.assertEqual(b50["model_variant"], "resnet18_domgen")
        self.assertEqual(b50["input_resolution"], "224x224")
        self.assertEqual(b50["cam_layer_label"], "ResNet18 Stage 4 (layer4[-1])")
        self.assertEqual(b50["trainable_parameters"], 11177025)
        self.assertTrue(b50["images"]["blended"].startswith("data:image/png;base64,"))
        self.assertTrue(b50["operating_metrics"]["available"])
        self.assertEqual(b50["operating_metrics"]["accuracy"], 94.23)
        self.assertEqual(b50["operating_metrics"]["sensitivity"], 98.46)
        self.assertEqual(b50["operating_metrics"]["specificity"], 87.18)

        # Arbitrary non-preset threshold must not fabricate unmeasured resnet18_domgen metrics
        r62 = self.client.post(
            "/api/diagnose",
            files={"file": ("res18_test.png", img_bytes, "image/png")},
            data={"threshold": "0.62", "model_variant": "resnet18_domgen"},
        )
        self.assertEqual(r62.status_code, 200)
        self.assertFalse(r62.json()["operating_metrics"]["available"])

        r_rep = self.client.post(
            "/api/report/html",
            data={
                "patient_id": "RES18-INT",
                "accession_no": "ACC-R18",
                "prediction_label": b50["prediction"],
                "probability": str(b50["probability"]),
                "threshold": "0.50",
                "triage_tier": b50["triage_tier"],
                "sensitivity": str(b50["operating_metrics"]["sensitivity"]),
                "specificity": str(b50["operating_metrics"]["specificity"]),
                "original_b64": b50["images"]["original"],
                "gradcam_b64": b50["images"]["blended"],
                "model_name": b50["model_display_name"],
                "input_resolution": b50["input_resolution"],
                "cam_layer_label": b50["cam_layer_label"],
            },
        )
        self.assertEqual(r_rep.status_code, 200)
        self.assertIn("ResNet18 DomGen", r_rep.text)
        self.assertIn("ResNet18 Stage 4", r_rep.text)
        self.assertIn("RESEARCH PROTOTYPE DISCLAIMER", r_rep.text)


class Test04ExperimentalOutputsVerification(unittest.TestCase):
    """Verifies real training, evaluation, external validation, and ablation result files exist."""

    def test_experimental_artifacts_exist_and_consistent(self):
        best_ckpt = os.path.join(SAVED_MODELS_DIR, "pneumonia_cnn_best.pth")
        eval_json = os.path.join(RESULTS_DIR, "evaluation_kermany.json")
        if not (os.path.exists(best_ckpt) and os.path.exists(eval_json)):
            self.skipTest("Training/evaluation artifacts not yet generated.")

        with open(eval_json, "r") as f:
            ev = json.load(f)
        self.assertEqual(ev["n_test"], 624)
        self.assertEqual(len(ev["y_true"]), 624)
        self.assertEqual(len(ev["y_prob"]), 624)

        for fname in ["training_history.json", "external_validation.json", "ablation_studies.json", "latency_benchmark.json"]:
            self.assertTrue(os.path.exists(os.path.join(RESULTS_DIR, fname)), f"Missing {fname}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
