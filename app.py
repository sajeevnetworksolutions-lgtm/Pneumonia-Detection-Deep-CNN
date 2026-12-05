"""
AURA-PNEUMO Research Workstation Server
FastAPI backend serving:
- Genuine PyTorch 4-Tier CNN inference (no hardcoded probability overrides)
- Real Conv Block 4 Grad-CAM overlays and downloadable side-by-side panels
- Real Kermany test evaluation, ROC/PR curves, threshold tuning
- Real multi-dataset manifests and external validation metrics
- Real ablation study results and inference latency benchmarks
"""

import base64
import json
import os
from typing import Dict

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image

from data_pipeline import preprocess_radiograph
from dataset_manager import get_all_dataset_status, get_dataset_case_list
from explainability import GradCAM, create_side_by_side_panel, overlay_heatmap
from metrics_engine import ClinicalMetricsEngine
from model_torch import PneumoniaCNN
from report_generator import build_clinical_report_html

app = FastAPI(
    title="AURA-PNEUMO Research Workstation",
    description=(
        "Research prototype implementing Pneumonia Detection from Chest Radiographs "
        "Using Deep CNNs with Batch-Normalized Spatial Regularization. "
        "Not an independently validated medical diagnostic device."
    ),
    version="3.0.0",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")

os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
if os.path.exists(DATA_DIR):
    app.mount("/data", StaticFiles(directory=DATA_DIR), name="data")
app.mount("/results", StaticFiles(directory=RESULTS_DIR), name="results")

templates = Jinja2Templates(directory=TEMPLATES_DIR)
metrics_engine = ClinicalMetricsEngine(results_dir=RESULTS_DIR)

device = "cuda" if torch.cuda.is_available() else "cpu"

# Cache loaded model variants (proposed, no_bn, no_dropout, low_dropout, res_224)
MODEL_CACHE: Dict[str, tuple] = {}


def get_model_bundle(variant: str = "proposed"):
    """Loads real trained model checkpoint and dedicated GradCAM engine for the requested variant."""
    variant = variant or "proposed"
    if variant in MODEL_CACHE:
        return MODEL_CACHE[variant]

    candidates = []
    if variant == "proposed":
        candidates.append(os.path.join(SAVED_MODELS_DIR, "pneumonia_cnn_best.pth"))
        candidates.append(os.path.join(SAVED_MODELS_DIR, "proposed", "best_model.pth"))
    else:
        candidates.append(os.path.join(SAVED_MODELS_DIR, variant, "best_model.pth"))
        candidates.append(os.path.join(SAVED_MODELS_DIR, "pneumonia_cnn_best.pth"))

    ckpt_path = next((p for p in candidates if os.path.exists(p)), None)
    if ckpt_path is not None:
        raw = torch.load(ckpt_path, map_location=device, weights_only=False)
        if isinstance(raw, dict) and "model_state_dict" in raw:
            cfg = raw.get("model_config", {"input_size": 150, "use_bn": True, "dropout_rates": [0.20, 0.20, 0.25, 0.30, 0.40]})
            m = PneumoniaCNN(
                input_size=int(cfg.get("input_size", 150)),
                use_bn=bool(cfg.get("use_bn", True)),
                dropout_rates=tuple(cfg.get("dropout_rates", (0.20, 0.20, 0.25, 0.30, 0.40))),
            ).to(device)
            m.load_state_dict(raw["model_state_dict"])
            status_label = f"Trained Checkpoint ({os.path.basename(ckpt_path)})"
        else:
            m = PneumoniaCNN().to(device)
            m.load_state_dict(raw)
            cfg = {"input_size": 150, "use_bn": True, "dropout_rates": [0.20, 0.20, 0.25, 0.30, 0.40]}
            status_label = f"Legacy Weights ({os.path.basename(ckpt_path)})"
    else:
        m = PneumoniaCNN().to(device)
        cfg = {"input_size": 150, "use_bn": True, "dropout_rates": [0.20, 0.20, 0.25, 0.30, 0.40]}
        status_label = "Untrained Initialized Weights"

    m.eval()
    cam = GradCAM(m)
    MODEL_CACHE[variant] = (m, cam, cfg, status_label)
    return MODEL_CACHE[variant]


def numpy_to_base64_png(img_rgb: np.ndarray) -> str:
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    _, buffer = cv2.imencode(".png", img_bgr)
    b64_str = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/png;base64,{b64_str}"


def get_featured_samples() -> list:
    """Returns genuine curated test samples from real acquired manifests (or fallback if not yet acquired)."""
    featured = []
    # Prefer real Kermany test, NIH, COVID-19, RSNA, CheXpert examples
    manifest_picks = [
        ("kermany", "Normal", "Kermany Official Test (Pediatric Normal)"),
        ("kermany", "Pneumonia", "Kermany Official Test (Pediatric Pneumonia)"),
        ("nih_chestxray14", "Pneumonia", "NIH ChestX-ray14 (Adult Pneumonia)"),
        ("covid19_ieee", "Non-COVID Pneumonia", "IEEE8023 (Non-COVID Pneumonia)"),
        ("rsna", "Lung Opacity", "RSNA Stage 2 (Lung Opacity)"),
    ]
    for ds_key, target_lbl, label_prefix in manifest_picks:
        cases = get_dataset_case_list(ds_key, limit=40)
        match = next((c for c in cases if c["ground_truth"] == target_lbl), None)
        if match:
            featured.append({
                "id": match["id"],
                "title": f"{label_prefix}: {match['filename']}",
                "description": f"Source: {ds_key} | Patient: {match['patient_id']} | Original Label: {match['original_label']}",
                "ground_truth": match["ground_truth"],
                "rel_path": match["rel_path"],
            })
    return featured


@app.get("/", response_class=HTMLResponse)
async def serve_workstation(request: Request):
    metrics_engine.reload()
    _, _, cfg, status_label = get_model_bundle("proposed")
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "samples": get_featured_samples(),
            "datasets": get_all_dataset_status(),
            "device": device.upper(),
            "model_status": status_label,
        },
    )


@app.get("/api/health")
async def health_check():
    m, _, cfg, status_label = get_model_bundle("proposed")
    return JSONResponse({
        "status": "ok",
        "device": device,
        "model_status": status_label,
        "trainable_parameters": m.get_parameter_summary()["trainable_parameters"],
        "evaluation_ready": metrics_engine.is_ready(),
        "research_disclaimer": "Research prototype only. Not an independently validated medical diagnostic device.",
    })


@app.get("/api/samples")
async def get_samples():
    return JSONResponse(get_featured_samples())


@app.get("/api/datasets")
async def get_datasets_endpoint():
    summary = metrics_engine.get_dataset_summary()
    return JSONResponse({
        "datasets": get_all_dataset_status(),
        "integrity_audit": summary.get("integrity_audit", {}) if summary.get("available") else {},
    })


@app.get("/api/datasets/{dataset_key}/cases")
async def get_dataset_cases_endpoint(dataset_key: str, limit: int = 40):
    return JSONResponse(get_dataset_case_list(dataset_key, limit=limit))


@app.get("/api/experiments")
async def get_experiments_endpoint():
    return JSONResponse({
        "ablations": metrics_engine.get_ablation_studies(),
        "latency": metrics_engine.get_latency_benchmark(),
    })


@app.get("/api/cross-dataset-benchmark")
async def get_cross_dataset_benchmark_endpoint():
    return JSONResponse(metrics_engine.get_external_validation())


@app.get("/api/gradcam-examples")
async def get_gradcam_examples_endpoint():
    path = os.path.join(RESULTS_DIR, "gradcam_examples", "gradcam_manifest.json")
    if not os.path.exists(path):
        return JSONResponse({"available": False, "examples": []})
    with open(path, "r") as f:
        return JSONResponse({"available": True, "examples": json.load(f)})


@app.post("/api/diagnose")
async def run_diagnosis(
    file: UploadFile = File(None),
    image_path: str = Form(None),
    threshold: float = Form(0.50),
    colormap: str = Form("turbo"),
    alpha: float = Form(0.50),
    model_variant: str = Form("proposed"),
):
    """
    Executes genuine end-to-end CAD inference + Grad-CAM explainability.
    Strictly NO hardcoded probability overrides or artificial heatmap dampening.
    """
    raw_bytes = None
    case_name = "Uploaded Chest Radiograph"

    if file and file.filename:
        raw_bytes = await file.read()
        if not raw_bytes or len(raw_bytes) == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(raw_bytes) > 25 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="Uploaded file exceeds 25 MB limit.")
        case_name = file.filename
    elif image_path:
        # Prevent directory traversal outside BASE_DIR
        clean_rel = os.path.normpath(image_path).lstrip("\\/")
        abs_img_path = os.path.abspath(os.path.join(BASE_DIR, clean_rel))
        if not abs_img_path.startswith(os.path.abspath(BASE_DIR)):
            raise HTTPException(status_code=400, detail="Invalid image path.")
        if not os.path.exists(abs_img_path):
            raise HTTPException(status_code=404, detail=f"Image path not found: {image_path}")
        with open(abs_img_path, "rb") as f:
            raw_bytes = f.read()
        case_name = os.path.basename(abs_img_path)
    else:
        raise HTTPException(status_code=400, detail="Provide either an uploaded radiograph file or a valid image_path.")

    # Validate image decodability
    try:
        prep_model, cam_engine, cfg, status_label = get_model_bundle(model_variant)
        input_size = int(cfg.get("input_size", 150))
        prep_data = preprocess_radiograph(raw_bytes, target_size=(input_size, input_size))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid or corrupted image file: {exc}")

    threshold = float(np.clip(threshold, 0.01, 0.99))
    alpha = float(np.clip(alpha, 0.05, 0.95))

    tensor = prep_data["tensor"].to(device)
    display_np = prep_data["display_np"]

    # Genuine neural network forward pass (no overrides!)
    with torch.no_grad():
        prob = float(prep_model(tensor).item())

    is_pneumonia = prob >= threshold
    label = "Pneumonia" if is_pneumonia else "Normal"

    if prob < 0.20:
        triage_tier = "LOW PROBABILITY (RESEARCH TRIAGE)"
        triage_color = "green"
        recommendation = "Low model pneumonia score. Research prototype output only — confirm via clinician."
    elif not is_pneumonia:
        triage_tier = "BELOW THRESHOLD / BORDERLINE"
        triage_color = "yellow"
        recommendation = f"Score ({prob*100:.1f}%) is below threshold tau={threshold:.2f}, but elevated above baseline."
    elif prob < 0.80:
        triage_tier = "ELEVATED PNEUMONIA SCORE"
        triage_color = "orange"
        recommendation = f"Model flagged above threshold tau={threshold:.2f}. Inspect Conv Block 4 Grad-CAM regions."
    else:
        triage_tier = "HIGH PNEUMONIA PROBABILITY"
        triage_color = "red"
        recommendation = "Strong convolutional activation above threshold. Inspect localized opacity heatmap."

    # Genuine Conv Block 4 Grad-CAM
    heatmap = cam_engine.generate_heatmap(tensor)
    overlay_result = overlay_heatmap(display_np, heatmap, colormap=colormap, alpha=alpha)
    side_by_side = create_side_by_side_panel(
        overlay_result["original_rgb"],
        overlay_result["heatmap_colored"],
        overlay_result["blended_rgb"],
    )

    orig_b64 = numpy_to_base64_png(overlay_result["original_rgb"])
    blended_b64 = numpy_to_base64_png(overlay_result["blended_rgb"])
    heatmap_b64 = numpy_to_base64_png(overlay_result["heatmap_colored"])
    side_by_side_b64 = numpy_to_base64_png(side_by_side)

    metrics_engine.reload()
    operating_metrics = metrics_engine.compute_metrics_at_threshold(threshold)

    return JSONResponse({
        "success": True,
        "case_name": case_name,
        "model_variant": model_variant,
        "model_status": status_label,
        "input_resolution": f"{input_size}x{input_size}",
        "original_shape": list(prep_data["original_shape"]),
        "prediction": label,
        "probability": round(prob, 4),
        "confidence_percentage": round(prob * 100.0 if is_pneumonia else (1.0 - prob) * 100.0, 2),
        "threshold": threshold,
        "triage_tier": triage_tier,
        "triage_color": triage_color,
        "recommendation": recommendation,
        "peak_location": overlay_result["peak_location"],
        "peak_location_norm": overlay_result["peak_location_norm"],
        "peak_intensity": overlay_result["peak_intensity"],
        "images": {
            "original": orig_b64,
            "blended": blended_b64,
            "heatmap": heatmap_b64,
            "side_by_side": side_by_side_b64,
        },
        "operating_metrics": operating_metrics,
        "research_disclaimer": "Research prototype only. Not an independently validated medical diagnostic device.",
    })


@app.get("/api/metrics")
async def get_metrics(threshold: float = 0.50):
    metrics_engine.reload()
    return JSONResponse(metrics_engine.compute_metrics_at_threshold(threshold))


@app.get("/api/roc")
async def get_roc_curve():
    metrics_engine.reload()
    return JSONResponse(metrics_engine.get_roc_and_pr_data())


@app.get("/api/convergence")
async def get_convergence():
    return JSONResponse(metrics_engine.get_training_history())


@app.get("/api/architecture")
async def get_architecture():
    m, _, cfg, status_label = get_model_bundle("proposed")
    summary = m.get_parameter_summary()
    shapes = m.trace_tensor_dimensions()
    layers_table = [
        {"name": "Input Layer", "config": "ITU-R BT.601 Grayscale + Bicubic + [0,1]", "output_dim": str(shapes[0]["shape"]), "activation": "x in [0, 1]"},
        {"name": "Conv Block 1", "config": "Conv2D(32, 3x3, s=1, p=1) + BatchNorm + ReLU + MaxPool(2x2) + Dropout2d(0.20)", "output_dim": str(shapes[1]["shape"]), "activation": "ReLU"},
        {"name": "Conv Block 2", "config": "Conv2D(64, 3x3, s=1, p=1) + BatchNorm + ReLU + MaxPool(2x2) + Dropout2d(0.20)", "output_dim": str(shapes[2]["shape"]), "activation": "ReLU"},
        {"name": "Conv Block 3", "config": "Conv2D(128, 3x3, s=1, p=1) + BatchNorm + ReLU + MaxPool(2x2) + Dropout2d(0.25)", "output_dim": str(shapes[3]["shape"]), "activation": "ReLU"},
        {"name": "Conv Block 4", "config": "Conv2D(256, 3x3, s=1, p=1) + BatchNorm + ReLU + MaxPool(2x2) + Dropout2d(0.30)", "output_dim": str(shapes[4]["shape"]), "activation": "ReLU (Grad-CAM Hook)"},
        {"name": "Flatten Layer", "config": f"1D Vector Reshaping ({shapes[5]['shape'][1]})", "output_dim": str(shapes[5]["shape"]), "activation": "Identity"},
        {"name": "Dense Hidden", "config": "Linear(128) + BatchNorm1d + ReLU + Dropout(0.40)", "output_dim": str(shapes[6]["shape"]), "activation": "ReLU"},
        {"name": "Output Classifier", "config": "Linear(1) + Sigmoid", "output_dim": str(shapes[7]["shape"]), "activation": "Sigmoid"},
    ]
    return JSONResponse({
        "model_status": status_label,
        "total_parameters": summary["total_parameters"],
        "trainable_parameters": summary["trainable_parameters"],
        "bn_running_state_buffers": summary["bn_running_state_buffers"],
        "layers": layers_table,
        "optimizer": "RMSprop (lr=1e-3, rho=0.9, eps=1e-7, ReduceLROnPlateau factor=0.5 patience=2)",
        "loss": "Class-Weighted Binary Cross-Entropy Loss",
    })


@app.post("/api/report/html", response_class=HTMLResponse)
async def generate_report_html(
    patient_id: str = Form("CASE-001"),
    accession_no: str = Form("RES-2026-001"),
    prediction_label: str = Form("Pneumonia"),
    probability: float = Form(0.50),
    threshold: float = Form(0.50),
    triage_tier: str = Form("RESEARCH OUTPUT"),
    sensitivity: float = Form(0.0),
    specificity: float = Form(0.0),
    original_b64: str = Form(...),
    gradcam_b64: str = Form(...),
    notes: str = Form(""),
    exam_source: str = Form("Chest Radiograph (Research Evaluation)"),
):
    html_content = build_clinical_report_html(
        patient_id=patient_id,
        accession_no=accession_no,
        prediction_label=prediction_label,
        probability=probability,
        threshold=threshold,
        triage_tier=triage_tier,
        sensitivity=sensitivity,
        specificity=specificity,
        original_b64=original_b64,
        gradcam_b64=gradcam_b64,
        notes=notes,
        exam_source=exam_source,
    )
    return HTMLResponse(content=html_content)
