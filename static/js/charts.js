/**
 * Real Experimental Data Visualization Engine
 * Renders ROC Curve, Precision-Recall Curve, Threshold Sweep,
 * 12-Epoch Convergence History, Architecture Parameters, Dataset Manifests,
 * Cross-Dataset Generalization, and Ablation Comparisons directly from backend JSON.
 */

let rocChartInstance = null;
let prChartInstance = null;
let convergenceLossChartInstance = null;
let convergenceAccChartInstance = null;

document.querySelector('[data-tab="tabAudit"]').addEventListener("click", () => {
    loadEvaluationAudit();
});

document.querySelector('[data-tab="tabConvergence"]').addEventListener("click", () => {
    loadConvergenceCharts();
});

document.querySelector('[data-tab="tabArchitecture"]').addEventListener("click", () => {
    loadArchitectureInspector();
});

document.querySelector('[data-tab="tabExperiments"]').addEventListener("click", () => {
    loadDatasetsPanel();
    loadCrossDatasetTable();
    loadAblationTable();
});

async function loadEvaluationAudit() {
    try {
        const resp = await fetch("/api/roc");
        const data = await resp.json();
        if (!data.available) return;

        document.getElementById("rocAucDisplay").innerText = data.auc.toFixed(4);
        document.getElementById("prAucDisplay").innerText = data.ap.toFixed(4);

        // ROC Chart
        if (!rocChartInstance) {
            const ctx = document.getElementById("rocChartCanvas").getContext("2d");
            const pts = data.roc_curve.fpr.map((fpr, i) => ({ x: fpr, y: data.roc_curve.tpr[i] }));
            rocChartInstance = new Chart(ctx, {
                type: "line",
                data: {
                    datasets: [
                        {
                            label: `Proposed 4-Tier CNN (AUC = ${data.auc.toFixed(4)})`,
                            data: pts,
                            borderColor: "#06b6d4",
                            backgroundColor: "rgba(6, 182, 212, 0.15)",
                            borderWidth: 2.5,
                            fill: true,
                            tension: 0.15,
                            pointRadius: 1.5
                        },
                        {
                            label: "Random Chance",
                            data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
                            borderColor: "#64748b",
                            borderDash: [5, 5],
                            borderWidth: 1.5,
                            fill: false,
                            pointRadius: 0
                        }
                    ]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        x: { type: "linear", min: 0, max: 1, title: { display: true, text: "False Positive Rate", color: "#475569" }, grid: { color: "rgba(15,23,42,0.08)" }, ticks: { color: "#475569" } },
                        y: { min: 0, max: 1, title: { display: true, text: "True Positive Rate (Sensitivity)", color: "#475569" }, grid: { color: "rgba(15,23,42,0.08)" }, ticks: { color: "#475569" } }
                    },
                    plugins: { legend: { labels: { color: "#0f172a" } } }
                }
            });
        }

        // PR Chart
        if (!prChartInstance) {
            const ctxPr = document.getElementById("prChartCanvas").getContext("2d");
            const prPts = data.pr_curve.recall.map((r, i) => ({ x: r, y: data.pr_curve.precision[i] }));
            prChartInstance = new Chart(ctxPr, {
                type: "line",
                data: {
                    datasets: [{
                        label: `Precision-Recall (AP = ${data.ap.toFixed(4)})`,
                        data: prPts,
                        borderColor: "#10b981",
                        backgroundColor: "rgba(16, 185, 129, 0.15)",
                        borderWidth: 2.5,
                        fill: true,
                        tension: 0.15,
                        pointRadius: 1.5
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        x: { type: "linear", min: 0, max: 1, title: { display: true, text: "Recall (Sensitivity)", color: "#475569" }, grid: { color: "rgba(15,23,42,0.08)" }, ticks: { color: "#475569" } },
                        y: { min: 0, max: 1.05, title: { display: true, text: "Precision (PPV)", color: "#475569" }, grid: { color: "rgba(15,23,42,0.08)" }, ticks: { color: "#475569" } }
                    },
                    plugins: { legend: { labels: { color: "#0f172a" } } }
                }
            });
        }

        // Threshold Sweep Table
        const sweepBody = document.getElementById("thresholdSweepBody");
        if (sweepBody && sweepBody.children.length === 0 && Array.isArray(data.threshold_sweep)) {
            data.threshold_sweep.forEach(row => {
                const tr = document.createElement("tr");
                const highlight = (row.threshold === 0.35 || row.threshold === 0.50);
                if (highlight) tr.style.background = "rgba(6, 182, 212, 0.08)";
                tr.innerHTML = `
                    <td><strong>${row.threshold.toFixed(2)}</strong></td>
                    <td>${row.accuracy}%</td>
                    <td style="color: var(--accent-emerald);"><strong>${row.sensitivity}%</strong></td>
                    <td style="color: var(--accent-cyan);"><strong>${row.specificity}%</strong></td>
                    <td>${row.precision}%</td>
                    <td>${row.f1_score}%</td>
                    <td style="color: #ef4444;">${row.fn}</td>
                    <td style="color: #f59e0b;">${row.fp}</td>
                `;
                sweepBody.appendChild(tr);
            });
        }
    } catch (e) {
        console.error("Evaluation load error:", e);
    }
}

async function loadConvergenceCharts() {
    try {
        const resp = await fetch("/api/convergence");
        const data = await resp.json();
        const summaryElem = document.getElementById("trainingSummaryText");
        if (!data.available) {
            if (summaryElem) summaryElem.innerText = data.message || "Training history unavailable.";
            return;
        }
        if (summaryElem) {
            summaryElem.innerText =
                `Model: ${data.description} | Seed: ${data.seed} | Device: ${data.device.toUpperCase()} | ` +
                `Train Samples: ${data.train_samples} (Normal=${data.train_normal}, Pneumonia=${data.train_pneumonia}) | ` +
                `Patient-Grouped Val: ${data.val_samples} | Best Epoch: ${data.best_epoch} (ValLoss=${data.best_val_loss}) | ` +
                `Total Duration: ${data.total_training_duration_sec}s`;
        }

        if (!convergenceLossChartInstance) {
            const ctxLoss = document.getElementById("lossChartCanvas").getContext("2d");
            convergenceLossChartInstance = new Chart(ctxLoss, {
                type: "line",
                data: {
                    labels: data.epochs.map(e => `Ep ${e}`),
                    datasets: [
                        { label: "Train Loss", data: data.train_loss, borderColor: "#3b82f6", borderWidth: 2, tension: 0.25 },
                        { label: "Val Loss", data: data.val_loss, borderColor: "#f59e0b", borderWidth: 2, tension: 0.25 }
                    ]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        y: { title: { display: true, text: "Weighted BCE Loss", color: "#475569" }, grid: { color: "rgba(15,23,42,0.08)" }, ticks: { color: "#475569" } },
                        x: { grid: { color: "rgba(15,23,42,0.08)" }, ticks: { color: "#475569" } }
                    },
                    plugins: { legend: { labels: { color: "#0f172a" } } }
                }
            });
        }

        if (!convergenceAccChartInstance) {
            const ctxAcc = document.getElementById("accChartCanvas").getContext("2d");
            convergenceAccChartInstance = new Chart(ctxAcc, {
                type: "line",
                data: {
                    labels: data.epochs.map(e => `Ep ${e}`),
                    datasets: [
                        { label: "Train Acc (%)", data: data.train_acc, borderColor: "#10b981", borderWidth: 2, tension: 0.25 },
                        { label: "Val Acc (%)", data: data.val_acc, borderColor: "#06b6d4", borderWidth: 2, tension: 0.25 }
                    ]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        y: { title: { display: true, text: "Accuracy (%)", color: "#475569" }, grid: { color: "rgba(15,23,42,0.08)" }, ticks: { color: "#475569" } },
                        x: { grid: { color: "rgba(15,23,42,0.08)" }, ticks: { color: "#475569" } }
                    },
                    plugins: { legend: { labels: { color: "#0f172a" } } }
                }
            });
        }
    } catch (e) {
        console.error("Convergence load error:", e);
    }
}

async function loadArchitectureInspector() {
    const tbody = document.getElementById("archTableBody");
    if (!tbody || tbody.children.length > 0) return;
    try {
        const resp = await fetch("/api/architecture");
        const data = await resp.json();
        document.getElementById("archParamBadge").innerText =
            `Trainable Params: ${data.trainable_parameters.toLocaleString()} (+${data.bn_running_state_buffers} BN buffers)`;
        document.getElementById("archOptimizerText").innerText =
            `Status: ${data.model_status} | Optimizer: ${data.optimizer} | Loss: ${data.loss}`;
        data.layers.forEach(l => {
            const tr = document.createElement("tr");
            tr.innerHTML = `<td><strong>${l.name}</strong></td><td>${l.config}</td><td><code>${l.output_dim}</code></td><td>${l.activation}</td>`;
            tbody.appendChild(tr);
        });
    } catch (e) {
        console.error("Architecture load error:", e);
    }
}

async function loadDatasetsPanel() {
    const container = document.getElementById("datasetsContainer");
    if (!container || container.children.length > 0) return;
    try {
        const resp = await fetch("/api/datasets");
        const data = await resp.json();
        const audit = data.integrity_audit || {};
        document.getElementById("integrityBadge").innerText =
            `Exact Cross-Split Leaks: ${audit.kermany_cross_split_exact_image_leaks ?? '--'} | Cross-Dataset Overlaps: ${audit.cross_dataset_exact_overlaps ?? '--'}`;

        data.datasets.forEach(ds => {
            const card = document.createElement("div");
            card.style.cssText = "background: #f8fafc; border: 1px solid var(--border-subtle); border-radius: 8px; padding: 12px; display: flex; flex-direction: column; justify-content: space-between;";
            const splitsStr = Object.entries(ds.splits || {}).map(([k, v]) => `${k}: ${v.total}`).join(" | ") || "Manual / Restricted";
            card.innerHTML = `
                <div>
                    <div style="display: flex; justify-content: space-between; gap: 6px; align-items: flex-start;">
                        <strong style="font-size: 12px; color: var(--text-main);">${ds.title}</strong>
                        <span style="font-size: 9px; padding: 2px 6px; border-radius: 4px; background: ${ds.acquired_images > 0 ? 'rgba(16,185,129,0.15)' : 'rgba(245,158,11,0.15)'}; color: ${ds.acquired_images > 0 ? 'var(--accent-emerald)' : 'var(--accent-amber)'}; font-weight: 600;">${ds.status}</span>
                    </div>
                    <div style="font-size: 10px; color: var(--accent-cyan); margin-top: 4px;">${ds.institution} &bull; ${ds.license}</div>
                    <p style="font-size: 10px; color: var(--text-dim); margin-top: 6px;">${ds.description}</p>
                    <p style="font-size: 10px; color: var(--text-muted); margin-top: 6px;"><strong>Splits:</strong> ${splitsStr}</p>
                </div>
                <div style="margin-top: 10px; padding-top: 8px; border-top: 1px solid var(--border-subtle); display: flex; justify-content: space-between; align-items: center; font-size: 10px;">
                    <span>Images: <strong>${ds.acquired_images}</strong> (Patients: ${ds.unique_patients})</span>
                    ${ds.acquired_images > 0 ? `<button class="tool-btn btn-browse-ds" data-key="${ds.key}" style="font-size: 10px; padding: 3px 8px;">Browse CXRs</button>` : ''}
                </div>
            `;
            container.appendChild(card);
        });

        container.querySelectorAll(".btn-browse-ds").forEach(btn => {
            btn.addEventListener("click", () => openDatasetBrowser(btn.dataset.key));
        });
    } catch (e) {
        console.error("Datasets load error:", e);
    }
}

async function openDatasetBrowser(dsKey) {
    const browser = document.getElementById("datasetCasesBrowser");
    const grid = document.getElementById("datasetCasesGrid");
    document.getElementById("datasetCasesTitle").innerText = `Dataset Images: ${dsKey.toUpperCase()}`;
    browser.style.display = "block";
    grid.innerHTML = "<p style='font-size:11px; color:var(--text-dim);'>Loading...</p>";

    const resp = await fetch(`/api/datasets/${dsKey}/cases?limit=36`);
    const cases = await resp.json();
    grid.innerHTML = "";
    if (!cases || cases.length === 0) {
        grid.innerHTML = "<p style='grid-column:1/-1; font-size:11px; color:var(--text-muted); padding:8px;'>Local raw image files under <code>data/</code> are not present in this clone yet. Run <code>python dataset_manager.py</code> to download public radiographs locally.</p>";
        return;
    }
    cases.forEach(c => {
        const item = document.createElement("div");
        item.style.cssText = "background: #ffffff; border: 1px solid var(--border-subtle); border-radius: 6px; padding: 6px; cursor: pointer; text-align: center;";
        item.innerHTML = `
            <img src="/${c.rel_path}" style="width:100%; height:90px; object-fit:cover; border-radius:4px; background:#e2e8f0;">
            <div style="font-size:9px; font-weight:700; margin-top:4px; color:${c.ground_truth.toLowerCase().includes('normal') || c.ground_truth.toLowerCase().includes('absent') || c.ground_truth.toLowerCase().includes('no finding') ? 'var(--accent-emerald)' : 'var(--accent-crimson)'};">${c.ground_truth}</div>
            <div style="font-size:8px; color:var(--text-dim); overflow:hidden; text-overflow:ellipsis; white-space:nowrap;" title="${c.original_label}">${c.filename}</div>
        `;
        item.addEventListener("click", () => {
            state.currentImagePath = c.rel_path;
            state.uploadedFile = null;
            document.querySelectorAll(".sample-card").forEach(sc => sc.classList.remove("active"));
            document.getElementById("fileNameDisplay").innerText = `[${c.dataset}] ${c.filename} (${c.original_label})`;
            document.querySelector('[data-tab="tabWorkstation"]').click();
            runInference();
        });
        grid.appendChild(item);
    });
}

const btnCloseCasesBrowser = document.getElementById("btnCloseCasesBrowser");
if (btnCloseCasesBrowser) {
    btnCloseCasesBrowser.addEventListener("click", () => {
        document.getElementById("datasetCasesBrowser").style.display = "none";
    });
}

async function loadCrossDatasetTable() {
    const tbody = document.getElementById("crossDatasetTableBody");
    if (!tbody || tbody.children.length > 0) return;
    try {
        const [kResp, extResp] = await Promise.all([fetch("/api/metrics?threshold=0.50"), fetch("/api/cross-dataset-benchmark")]);
        const kData = await kResp.json();
        const extData = await extResp.json();

        const rows = [];
        if (kData.available) {
            rows.push({
                name: "Exp A: Kermany Official Test (In-Domain Pediatric)",
                mapping: "NORMAL (0) vs PNEUMONIA (1)",
                n: 624,
                m: kData
            });
        }
        if (extData.available && extData.cohorts) {
            const c = extData.cohorts;
            if (c.nih_chestxray14) {
                rows.push({ name: "Exp B1: NIH ChestX-ray14 (Strict Clean)", mapping: "Pneumonia vs No Finding (excl. other pathologies)", n: c.nih_chestxray14.clean_at_0_50.n_samples, m: c.nih_chestxray14.clean_at_0_50 });
                rows.push({ name: "Exp B2: NIH ChestX-ray14 (All-Cohort)", mapping: "Pneumonia vs All Non-Pneumonia", n: c.nih_chestxray14.all_cohort_at_0_50.n_samples, m: c.nih_chestxray14.all_cohort_at_0_50 });
            }
            if (c.covid19_ieee) {
                if (c.covid19_ieee.non_covid_pneumonia_vs_nofinding_at_0_50) {
                    rows.push({ name: "Exp C1: IEEE8023 Non-COVID Pneumonia", mapping: "Viral/Bacterial Pneumonia vs No Finding", n: c.covid19_ieee.non_covid_pneumonia_vs_nofinding_at_0_50.n_samples, m: c.covid19_ieee.non_covid_pneumonia_vs_nofinding_at_0_50 });
                }
                if (c.covid19_ieee.covid19_vs_nofinding_at_0_50) {
                    rows.push({ name: "Exp C2: IEEE8023 COVID-19 (Unseen Pathogen)", mapping: "COVID-19 vs No Finding (Evaluated Separately)", n: c.covid19_ieee.covid19_vs_nofinding_at_0_50.n_samples, m: c.covid19_ieee.covid19_vs_nofinding_at_0_50 });
                }
            }
            if (c.rsna) {
                rows.push({ name: "Exp D1: RSNA Stage 2 (Opacity vs Normal)", mapping: "Lung Opacity (Target=1) vs Normal", n: c.rsna.opacity_vs_normal_at_0_50.n_samples, m: c.rsna.opacity_vs_normal_at_0_50 });
                rows.push({ name: "Exp D2: RSNA Stage 2 (Opacity vs All Target=0)", mapping: "Lung Opacity vs Normal + Not Normal", n: c.rsna.opacity_vs_all_target0_at_0_50.n_samples, m: c.rsna.opacity_vs_all_target0_at_0_50 });
            }
            if (c.chexpert) {
                rows.push({ name: "Exp E: CheXpert Frontal Val", mapping: "Pneumonia=present vs Pneumonia=absent", n: c.chexpert.pneumonia_vs_absent_at_0_50.n_samples, m: c.chexpert.pneumonia_vs_absent_at_0_50 });
            }
        }

        rows.forEach(r => {
            const tr = document.createElement("tr");
            tr.innerHTML = `
                <td><strong>${r.name}</strong></td>
                <td style="font-size:10px; color:var(--text-dim);">${r.mapping}</td>
                <td>${r.n}</td>
                <td><strong>${r.m.accuracy}%</strong></td>
                <td>${r.m.sensitivity}%</td>
                <td>${r.m.specificity}%</td>
                <td>${r.m.f1_score}%</td>
                <td>${r.m.roc_auc ?? 'N/A'}</td>
            `;
            tbody.appendChild(tr);
        });
    } catch (e) {
        console.error("Cross dataset load error:", e);
    }
}

async function loadAblationTable() {
    const tbody = document.getElementById("ablationTableBody");
    if (!tbody || tbody.children.length > 0) return;
    try {
        const resp = await fetch("/api/experiments");
        const data = await resp.json();
        const abls = (data.ablations && data.ablations.ablations) || [];
        abls.forEach(a => {
            const m50 = a.metrics_at_0_50;
            const m35 = a.metrics_at_0_35;
            const tr = document.createElement("tr");
            tr.innerHTML = `
                <td><strong>${a.exp_name}</strong></td>
                <td>${a.trainable_parameters.toLocaleString()}</td>
                <td>${a.training_duration_sec ? a.training_duration_sec + 's' : 'N/A'}</td>
                <td>${a.inference_latency_ms} ms</td>
                <td><strong>${m50.accuracy}%</strong></td>
                <td>${m50.sensitivity}%</td>
                <td>${m50.specificity}%</td>
                <td>${m50.f1_score}%</td>
                <td>${m50.roc_auc}</td>
                <td style="color:var(--accent-cyan);"><strong>${m35.sensitivity}%</strong></td>
            `;
            tbody.appendChild(tr);
        });
    } catch (e) {
        console.error("Ablation load error:", e);
    }
}

window.updateConfusionMatrixUI = function(metrics) {
    const cm = metrics.confusion_matrix;
    if (!cm) return;
    document.getElementById("cmThresholdBadge").innerText = metrics.threshold.toFixed(2);
    document.getElementById("cmTP").innerText = cm.tp;
    document.getElementById("cmTN").innerText = cm.tn;
    document.getElementById("cmFP").innerText = cm.fp;
    document.getElementById("cmFN").innerText = cm.fn;
    document.getElementById("auditSens").innerText = `${metrics.sensitivity}%`;
    document.getElementById("auditSpec").innerText = `${metrics.specificity}%`;
    document.getElementById("auditPrec").innerText = `${metrics.precision}%`;
    document.getElementById("auditF1").innerText = `${metrics.f1_score}%`;
    document.getElementById("auditAcc").innerText = `${metrics.accuracy}%`;
    document.getElementById("auditRates").innerText = `FPR: ${metrics.fpr}% | FNR: ${metrics.fnr}%`;
};
