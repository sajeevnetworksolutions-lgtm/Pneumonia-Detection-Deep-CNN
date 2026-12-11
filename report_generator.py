"""
Research Prototype Prediction Report Generator
Produces structured, printable prediction reports with patient/case metadata,
model confidence, threshold parameters, real Kermany test operating metrics,
Grad-CAM localization evidence, and explicit research-only disclaimers.
"""

import datetime


def build_clinical_report_html(
    patient_id: str,
    accession_no: str,
    prediction_label: str,
    probability: float,
    threshold: float,
    triage_tier: str,
    sensitivity: float,
    specificity: float,
    original_b64: str,
    gradcam_b64: str,
    notes: str = "",
    exam_source: str = "Chest Radiograph (Uploaded / Benchmark Case)",
    model_name: str = "4-Tier Regularized CNN (PyTorch 2.x, Trained on Kermany Pediatric CXR)",
    input_resolution: str = "150x150",
    cam_layer_label: str = "Conv Block 4 (block4.relu)",
) -> str:
    """Renders a printable prediction & explainability report for research evaluation."""
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    is_positive = prediction_label.upper() == "PNEUMONIA"

    status_color = "#dc2626" if is_positive else "#16a34a"
    status_bg = "#fef2f2" if is_positive else "#f0fdf4"
    status_border = "#f87171" if is_positive else "#86efac"

    sens_str = f"{sensitivity:.2f}%" if isinstance(sensitivity, (int, float)) and sensitivity > 0 else "See Benchmark Audit (tau=0.35 / 0.50)"
    spec_str = f"{specificity:.2f}%" if isinstance(specificity, (int, float)) and specificity > 0 else "See Benchmark Audit (tau=0.35 / 0.50)"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Research Prediction Report - {accession_no}</title>
    <style>
        @page {{ size: A4 portrait; margin: 15mm; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            color: #1e293b;
            background: #ffffff;
            margin: 0;
            padding: 24px;
            font-size: 13px;
            line-height: 1.5;
        }}
        .research-banner {{
            background: #fffbeb;
            border: 1px solid #f59e0b;
            color: #92400e;
            padding: 8px 12px;
            border-radius: 6px;
            font-size: 11px;
            font-weight: 600;
            margin-bottom: 14px;
        }}
        .header {{
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            border-bottom: 2px solid #0284c7;
            padding-bottom: 14px;
            margin-bottom: 18px;
        }}
        .hospital-brand h1 {{ margin: 0; font-size: 19px; color: #0f172a; }}
        .hospital-brand p {{ margin: 3px 0 0; color: #64748b; font-size: 11px; }}
        .doc-meta {{ text-align: right; font-size: 11px; color: #64748b; }}
        .patient-card {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 12px;
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 12px 16px;
            margin-bottom: 18px;
        }}
        .meta-item label {{ display: block; font-size: 10px; text-transform: uppercase; color: #64748b; font-weight: 600; }}
        .meta-item span {{ font-weight: 600; color: #0f172a; font-size: 12px; }}
        .findings-box {{
            background: {status_bg};
            border: 1px solid {status_border};
            border-radius: 8px;
            padding: 14px 18px;
            margin-bottom: 20px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        .findings-left h2 {{ margin: 0 0 4px; color: {status_color}; font-size: 17px; }}
        .findings-left p {{ margin: 0; color: #475569; font-size: 12px; }}
        .findings-badge {{
            background: {status_color};
            color: #ffffff;
            font-weight: 700;
            font-size: 12px;
            padding: 6px 12px;
            border-radius: 6px;
        }}
        .images-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 20px; }}
        .img-panel {{
            text-align: center;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 10px;
            background: #f8fafc;
        }}
        .img-panel img {{ max-width: 100%; height: 240px; object-fit: contain; border-radius: 4px; background: #000000; }}
        .img-panel caption {{ display: block; margin-top: 8px; font-size: 11px; font-weight: 600; color: #475569; }}
        .metrics-table {{ width: 100%; border-collapse: collapse; margin-bottom: 18px; font-size: 12px; }}
        .metrics-table th, .metrics-table td {{ border: 1px solid #e2e8f0; padding: 8px 12px; text-align: left; }}
        .metrics-table th {{ background: #f1f5f9; color: #475569; font-weight: 600; }}
        .disclaimer {{ margin-top: 16px; font-size: 10px; color: #64748b; text-align: justify; border-top: 1px solid #e2e8f0; padding-top: 10px; }}
        @media print {{ .no-print {{ display: none; }} body {{ padding: 0; }} }}
    </style>
</head>
<body>
    <div class="no-print" style="margin-bottom: 12px; text-align: right;">
        <button onclick="window.print()" style="padding: 8px 18px; background: #0284c7; color: #fff; border: none; border-radius: 6px; cursor: pointer; font-weight: 600;">Print / Save as PDF</button>
    </div>

    <div class="research-banner">
        RESEARCH PROTOTYPE DISCLAIMER: This system is an academic research prototype and is NOT an independently cleared or clinically validated medical diagnostic device. Predictions must not replace professional radiological or clinical assessment.
    </div>

    <div class="header">
        <div class="hospital-brand">
            <h1>AURA-PNEUMO RESEARCH WORKSTATION</h1>
            <p>Automated Pneumonia Detection Using Batch-Normalized Spatial-Regularized Deep CNN</p>
        </div>
        <div class="doc-meta">
            <div>Generated: <strong>{now_str}</strong></div>
            <div>Case Ref: <strong>{accession_no}</strong></div>
            <div>Model: <strong>{model_name}</strong></div>
        </div>
    </div>

    <div class="patient-card">
        <div class="meta-item">
            <label>Case / Subject ID</label>
            <span>{patient_id}</span>
        </div>
        <div class="meta-item">
            <label>Input Source</label>
            <span>{exam_source}</span>
        </div>
        <div class="meta-item">
            <label>Research Triage Tier</label>
            <span style="color: {status_color};">{triage_tier}</span>
        </div>
        <div class="meta-item">
            <label>Decision Threshold</label>
            <span>tau = {threshold:.2f}</span>
        </div>
    </div>

    <div class="findings-box">
        <div class="findings-left">
            <h2>MODEL OUTPUT: {prediction_label.upper()}</h2>
            <p>Predicted Sigmoid Probability: <strong>{probability * 100:.2f}%</strong> (Threshold: {threshold:.2f})</p>
        </div>
        <div class="findings-badge">{triage_tier}</div>
    </div>

    <div class="images-grid">
        <div class="img-panel">
            <img src="{original_b64}" alt="Input Radiograph">
            <caption>Fig 1: Input Chest Radiograph (Grayscale Luminance Standardized)</caption>
        </div>
        <div class="img-panel">
            <img src="{gradcam_b64}" alt="Grad-CAM Overlay">
            <caption>Fig 2: Genuine {cam_layer_label} Grad-CAM Activation Overlay</caption>
        </div>
    </div>

    <table class="metrics-table">
        <thead>
            <tr>
                <th>Benchmark Metric (Kermany Official Test Set, n=624)</th>
                <th>Measured Value at tau={threshold:.2f}</th>
                <th>Notes</th>
            </tr>
        </thead>
        <tbody>
            <tr>
                <td>Model Sensitivity (Recall)</td>
                <td><strong>{sens_str}</strong></td>
                <td>Measured empirically on Kermany official test split without retraining.</td>
            </tr>
            <tr>
                <td>Model Specificity</td>
                <td><strong>{spec_str}</strong></td>
                <td>Measured empirically on Kermany official test Normal cases.</td>
            </tr>
            <tr>
                <td>Single-Case Pneumonia Probability</td>
                <td><strong>{probability * 100:.2f}%</strong></td>
                <td>Raw sigmoid activation from {model_name} ({input_resolution} grayscale).</td>
            </tr>
        </tbody>
    </table>

    <div style="font-size: 12px; color: #334155; background: #f8fafc; padding: 10px 14px; border-radius: 6px; border: 1px solid #e2e8f0;">
        <strong>Research Output Note:</strong> {notes if notes else ("Model predicts elevated pneumonia probability above selected threshold." if is_positive else "Model prediction is below selected threshold.")}
    </div>

    <div class="disclaimer">
        IMPORTANT: This document summarizes output from an academic M.Tech research implementation ({model_name}, {input_resolution} input) trained on the Kermany pediatric chest X-ray cohort. Performance on external adult or multi-pathogen cohorts differs under domain shift and must not be used for clinical decision-making.
    </div>
</body>
</html>
"""
    return html
