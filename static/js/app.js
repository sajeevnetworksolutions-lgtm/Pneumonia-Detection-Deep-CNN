/**
 * AURA-PNEUMO Research Workstation Controller
 * Connects strictly to genuine FastAPI inference, Grad-CAM, and dataset endpoints.
 */

const state = {
    currentImagePath: null,
    uploadedFile: null,
    modelVariant: "proposed",
    threshold: 0.50,
    colormap: "turbo",
    alpha: 0.50,
    viewMode: "blended",

    brightness: 0,
    contrast: 100,
    inverted: false,
    zoom: 1.0,
    panX: 0,
    panY: 0,
    isDragging: false,
    dragStartX: 0,
    dragStartY: 0,
    showReticle: false,

    lastInference: null
};

const cxrImage = document.getElementById("cxrImage");
const dicomViewport = document.getElementById("dicomViewport");
const reticleOverlay = document.getElementById("reticleOverlay");
const focalTargetBox = document.getElementById("focalTargetBox");
const thresholdSlider = document.getElementById("thresholdSlider");
const thresholdValueDisplay = document.getElementById("thresholdValueDisplay");
const brightnessSlider = document.getElementById("brightnessSlider");
const contrastSlider = document.getElementById("contrastSlider");
const alphaSlider = document.getElementById("alphaSlider");
const colormapSelect = document.getElementById("colormapSelect");
const modelVariantSelect = document.getElementById("modelVariantSelect");
const errorAlertBox = document.getElementById("errorAlertBox");

function showError(msg) {
    if (!errorAlertBox) return;
    errorAlertBox.innerText = msg;
    errorAlertBox.style.display = "block";
}

function clearError() {
    if (!errorAlertBox) return;
    errorAlertBox.style.display = "none";
}

// Tabs
document.querySelectorAll(".tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
        document.querySelectorAll(".tab-pane").forEach(p => p.classList.remove("active"));
        btn.classList.add("active");
        const targetPane = document.getElementById(btn.dataset.tab);
        if (targetPane) targetPane.classList.add("active");
    });
});

function applyViewportTransform() {
    if (!cxrImage) return;
    const filterStr = `brightness(${100 + state.brightness}%) contrast(${state.contrast}%) ${state.inverted ? 'invert(100%)' : ''}`;
    const transformStr = `translate(${state.panX}px, ${state.panY}px) scale(${state.zoom})`;
    cxrImage.style.filter = filterStr;
    const frame = document.getElementById("imageFrame");
    if (frame) {
        frame.style.transform = transformStr;
    }
}

dicomViewport.addEventListener("mousedown", (e) => {
    state.isDragging = true;
    state.dragStartX = e.clientX - state.panX;
    state.dragStartY = e.clientY - state.panY;
});

window.addEventListener("mousemove", (e) => {
    if (!state.isDragging) return;
    state.panX = e.clientX - state.dragStartX;
    state.panY = e.clientY - state.dragStartY;
    applyViewportTransform();
});

window.addEventListener("mouseup", () => { state.isDragging = false; });

dicomViewport.addEventListener("wheel", (e) => {
    e.preventDefault();
    const zoomFactor = e.deltaY < 0 ? 0.15 : -0.15;
    state.zoom = Math.min(Math.max(state.zoom + zoomFactor, 0.8), 3.5);
    applyViewportTransform();
});

document.getElementById("btnResetView").addEventListener("click", () => {
    state.brightness = 0;
    state.contrast = 100;
    state.inverted = false;
    state.zoom = 1.0;
    state.panX = 0;
    state.panY = 0;
    if (brightnessSlider) brightnessSlider.value = 0;
    if (contrastSlider) contrastSlider.value = 100;
    document.getElementById("brightnessVal").innerText = "0%";
    document.getElementById("contrastVal").innerText = "100%";
    document.getElementById("btnInvert").classList.remove("active");
    applyViewportTransform();
});

document.getElementById("btnInvert").addEventListener("click", function() {
    state.inverted = !state.inverted;
    this.classList.toggle("active", state.inverted);
    applyViewportTransform();
});

document.getElementById("btnReticle").addEventListener("click", function() {
    state.showReticle = !state.showReticle;
    this.classList.toggle("active", state.showReticle);
    reticleOverlay.classList.toggle("active", state.showReticle);
});

if (brightnessSlider) {
    brightnessSlider.addEventListener("input", (e) => {
        state.brightness = parseInt(e.target.value, 10);
        document.getElementById("brightnessVal").innerText = `${state.brightness > 0 ? '+' : ''}${state.brightness}%`;
        applyViewportTransform();
    });
}

if (contrastSlider) {
    contrastSlider.addEventListener("input", (e) => {
        state.contrast = parseInt(e.target.value, 10);
        document.getElementById("contrastVal").innerText = `${state.contrast}%`;
        applyViewportTransform();
    });
}

if (colormapSelect) {
    colormapSelect.addEventListener("change", (e) => {
        state.colormap = e.target.value;
        runInference();
    });
}

if (alphaSlider) {
    alphaSlider.addEventListener("input", (e) => {
        state.alpha = parseFloat(e.target.value);
        document.getElementById("alphaVal").innerText = `${Math.round(state.alpha * 100)}%`;
        runInference();
    });
}

if (modelVariantSelect) {
    modelVariantSelect.addEventListener("change", (e) => {
        state.modelVariant = e.target.value;
        runInference();
    });
}

document.querySelectorAll(".viewmode-btn").forEach(btn => {
    btn.addEventListener("click", () => {
        document.querySelectorAll(".viewmode-btn").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        state.viewMode = btn.dataset.mode;
        updateViewportImage();
    });
});

function updateViewportImage() {
    if (!state.lastInference) return;
    const emptyHint = document.getElementById("viewportEmptyHint");
    if (emptyHint) emptyHint.style.display = "none";
    if (cxrImage) cxrImage.style.display = "block";
    const imgs = state.lastInference.images;
    if (state.viewMode === "blended") cxrImage.src = imgs.blended;
    else if (state.viewMode === "original") cxrImage.src = imgs.original;
    else if (state.viewMode === "heatmap") cxrImage.src = imgs.heatmap;
    else if (state.viewMode === "side_by_side") cxrImage.src = imgs.side_by_side;

    // Only show focal reticle on single-panel views
    if (state.viewMode !== "side_by_side" && state.lastInference.peak_location_norm) {
        focalTargetBox.style.display = "block";
        focalTargetBox.style.left = `${state.lastInference.peak_location_norm[0] * 100}%`;
        focalTargetBox.style.top = `${state.lastInference.peak_location_norm[1] * 100}%`;
    } else {
        focalTargetBox.style.display = "none";
    }
}

if (thresholdSlider) {
    thresholdSlider.addEventListener("input", (e) => {
        state.threshold = parseFloat(e.target.value);
        thresholdValueDisplay.innerText = state.threshold.toFixed(2);
        runInference();
    });
}

document.querySelectorAll(".btn-preset-th").forEach(btn => {
    btn.addEventListener("click", () => {
        state.threshold = parseFloat(btn.dataset.th);
        thresholdSlider.value = state.threshold;
        thresholdValueDisplay.innerText = state.threshold.toFixed(2);
        runInference();
    });
});

async function runInference() {
    if (!state.uploadedFile && !state.currentImagePath) {
        const firstCard = document.querySelector(".sample-card");
        if (firstCard) {
            state.currentImagePath = firstCard.dataset.path;
            document.getElementById("fileNameDisplay").innerText = firstCard.dataset.title;
        } else {
            return;
        }
    }

    clearError();
    const formData = new FormData();
    formData.append("threshold", state.threshold);
    formData.append("colormap", state.colormap);
    formData.append("alpha", state.alpha);
    formData.append("model_variant", state.modelVariant);

    if (state.uploadedFile) {
        formData.append("file", state.uploadedFile);
    } else if (state.currentImagePath) {
        formData.append("image_path", state.currentImagePath);
    }

    try {
        const response = await fetch("/api/diagnose", { method: "POST", body: formData });
        const data = await response.json();
        if (!response.ok) {
            showError(data.detail || "Inference failed.");
            return;
        }
        state.lastInference = data;
        updateUIWithResults(data);
    } catch (err) {
        showError(`Inference request failed: ${err.message}`);
    }
}

function updateUIWithResults(data) {
    updateViewportImage();

    document.getElementById("activeResolutionBadge").innerText = `${data.input_resolution} (${data.model_variant})`;
    document.getElementById("engineStatusText").innerText = data.model_status;
    if (focalTargetBox && data.cam_layer_label) {
        focalTargetBox.title = `Peak ${data.cam_layer_label} Grad-CAM Activation`;
    }

    const banner = document.getElementById("triageBanner");
    banner.className = `triage-banner ${data.triage_color === 'red' || data.triage_color === 'orange' ? 'pneumonia' : data.triage_color === 'yellow' ? 'warning' : 'normal'}`;
    document.getElementById("triageTitle").innerText = `${data.prediction.toUpperCase()} — ${data.triage_tier}`;
    document.getElementById("triageDesc").innerText = data.recommendation;

    const probPct = (data.probability * 100).toFixed(1);
    document.getElementById("gaugeScore").innerText = `${probPct}%`;
    document.getElementById("probStatusLabel").innerText = `P(PNEUMONIA) @ tau=${data.threshold.toFixed(2)}`;

    const needleAngle = -90 + (data.probability * 180);
    const needleElem = document.getElementById("gaugeNeedle");
    if (needleElem) needleElem.style.transform = `rotate(${needleAngle}deg)`;

    const om = data.operating_metrics || {};
    if (om.available) {
        document.getElementById("operatingSens").innerText = `${om.sensitivity}%`;
        document.getElementById("operatingSpec").innerText = `${om.specificity}%`;
        document.getElementById("operatingF1").innerText = `${om.f1_score}%`;
        document.getElementById("operatingAcc").innerText = `${om.accuracy}%`;
        document.getElementById("clinicalNoteText").innerText = om.clinical_interpretation;
        if (window.updateConfusionMatrixUI) window.updateConfusionMatrixUI(om);
    } else {
        document.getElementById("operatingSens").innerText = "N/A";
        document.getElementById("operatingSpec").innerText = "N/A";
        document.getElementById("operatingF1").innerText = "N/A";
        document.getElementById("operatingAcc").innerText = "N/A";
        document.getElementById("clinicalNoteText").innerText = om.message || "Evaluation pending.";
    }
}

document.querySelectorAll(".sample-card").forEach(card => {
    card.addEventListener("click", () => {
        document.querySelectorAll(".sample-card").forEach(c => c.classList.remove("active"));
        card.classList.add("active");
        state.currentImagePath = card.dataset.path;
        state.uploadedFile = null;
        document.getElementById("fileNameDisplay").innerText = card.dataset.title;
        runInference();
    });
});

// Upload handler
const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("fileInput");

if (dropZone && fileInput) {
    dropZone.addEventListener("click", () => fileInput.click());
    dropZone.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.style.borderColor = "var(--accent-cyan)"; });
    dropZone.addEventListener("dragleave", () => { dropZone.style.borderColor = "var(--border-subtle)"; });
    dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropZone.style.borderColor = "var(--border-subtle)";
        if (e.dataTransfer.files.length > 0) handleFileUpload(e.dataTransfer.files[0]);
    });
    fileInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) handleFileUpload(e.target.files[0]);
    });
}

function handleFileUpload(file) {
    state.uploadedFile = file;
    state.currentImagePath = null;
    document.querySelectorAll(".sample-card").forEach(c => c.classList.remove("active"));
    document.getElementById("fileNameDisplay").innerText = file.name;
    runInference();
}

// Download Grad-CAM side-by-side PNG
const btnDownloadGradcam = document.getElementById("btnDownloadGradcam");
if (btnDownloadGradcam) {
    btnDownloadGradcam.addEventListener("click", () => {
        if (!state.lastInference || !state.lastInference.images.side_by_side) return;
        const link = document.createElement("a");
        link.href = state.lastInference.images.side_by_side;
        const cleanName = (state.lastInference.case_name || "cxr").replace(/[^a-zA-Z0-9_.-]/g, "_");
        link.download = `gradcam_${cleanName}.png`;
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
    });
}

// Report Modal
const reportModal = document.getElementById("reportModal");
const reportIframe = document.getElementById("reportIframe");
const btnGenerateReport = document.getElementById("btnGenerateReport");
const btnCloseModal = document.getElementById("btnCloseModal");

if (btnGenerateReport) {
    btnGenerateReport.addEventListener("click", async () => {
        if (!state.lastInference) return;
        const inf = state.lastInference;
        const om = inf.operating_metrics || {};
        const formData = new FormData();
        formData.append("patient_id", inf.case_name);
        formData.append("accession_no", `RES-${Date.now().toString().slice(-6)}`);
        formData.append("prediction_label", inf.prediction);
        formData.append("probability", inf.probability);
        formData.append("threshold", inf.threshold);
        formData.append("triage_tier", inf.triage_tier);
        formData.append("sensitivity", om.sensitivity || 0);
        formData.append("specificity", om.specificity || 0);
        formData.append("original_b64", inf.images.original);
        formData.append("gradcam_b64", inf.images.blended);
        formData.append("notes", inf.recommendation);
        formData.append("exam_source", inf.case_name);
        formData.append("model_name", inf.model_display_name || inf.model_variant || "Proposed 4-Tier CNN");
        formData.append("input_resolution", inf.input_resolution || "150x150");
        formData.append("cam_layer_label", inf.cam_layer_label || "Conv Block 4 (block4.relu)");

        const resp = await fetch("/api/report/html", { method: "POST", body: formData });
        const html = await resp.text();
        reportModal.classList.add("active");
        reportIframe.srcdoc = html;
    });
}

if (btnCloseModal) {
    btnCloseModal.addEventListener("click", () => reportModal.classList.remove("active"));
}

async function syncAvailableModels() {
    if (!modelVariantSelect) return;
    try {
        const resp = await fetch("/api/models");
        if (!resp.ok) return;
        const data = await resp.json();
        const byKey = {};
        (data.models || []).forEach(m => { byKey[m.key] = m; });
        Array.from(modelVariantSelect.options).forEach(opt => {
            const info = byKey[opt.value];
            if (info && !info.available) {
                opt.disabled = true;
                if (!opt.text.includes("Missing")) {
                    opt.text = `${opt.text} [Checkpoint Missing Locally]`;
                }
            }
        });
    } catch (err) {
        console.warn("Model list sync warning:", err);
    }
}

window.addEventListener("DOMContentLoaded", () => {
    applyViewportTransform();
    syncAvailableModels();
    runInference();
});
