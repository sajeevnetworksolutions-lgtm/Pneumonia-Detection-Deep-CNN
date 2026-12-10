"""
Automated Verification & Scientific Integrity Audit for research_paper.md / .docx / .pdf.
Verifies every reported table value against source CSVs/JSONs without modifying models
or re-running experiments.
"""

import json
import os
import re
import sys

import docx
import pandas as pd
from pypdf import PdfReader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MD_PATH = os.path.join(BASE_DIR, "research_paper.md")
DOCX_PATH = os.path.join(BASE_DIR, "research_paper.docx")
PDF_PATH = os.path.join(BASE_DIR, "research_paper.pdf")
REF_PATH = os.path.join(BASE_DIR, "REFERENCES.md")
FIG_PATH = os.path.join(BASE_DIR, "FIGURE_INDEX.md")


def assert_in_md(md: str, needle: str, label: str, errors: list):
    if needle not in md:
        errors.append(f"MISSING IN MD [{label}]: expected substring `{needle}`")


def main():
    errors = []
    checks = 0

    for p in (MD_PATH, DOCX_PATH, PDF_PATH, REF_PATH, FIG_PATH):
        assert os.path.exists(p) and os.path.getsize(p) > 0, f"Missing artifact: {p}"

    with open(MD_PATH, "r", encoding="utf-8") as f:
        md = f.read()

    # 1. Verify all 22 required headings
    expected_headings = [
        "1. Title", "2. Abstract", "3. Keywords", "4. Introduction", "5. Related Work",
        "6. Research Objectives and Contributions", "7. Dataset Description", "8. Proposed Methodology",
        "9. CNN Architecture", "10. Transfer Learning and Domain Generalization", "11. Experimental Setup",
        "12. Evaluation Metrics", "13. Results and Comparative Analysis", "14. Cross-Dataset Generalization",
        "15. Calibration Analysis", "16. Statistical Significance Analysis", "17. Robustness Evaluation",
        "18. Grad-CAM Explainability", "19. Discussion", "20. Limitations",
        "21. Conclusion and Future Work", "22. References",
    ]
    for h in expected_headings:
        checks += 1
        assert_in_md(md, f"## {h}", f"Heading {h}", errors)

    # 2. Verify full_architecture_comparison.csv (8 models)
    df_full = pd.read_csv(os.path.join(BASE_DIR, "results", "advanced", "full_architecture_comparison.csv"))
    for _, r in df_full.iterrows():
        mk = r["model_key"]
        vals = [
            (f"{r['kermany_acc_050']:.2f}%", f"{mk} kermany_acc_050"),
            (f"{r['kermany_sens_050']:.2f}%", f"{mk} kermany_sens_050"),
            (f"{r['kermany_spec_050']:.2f}%", f"{mk} kermany_spec_050"),
            (f"{r['kermany_f1_050']:.2f}%", f"{mk} kermany_f1_050"),
            (f"{r['kermany_auc']:.4f}", f"{mk} kermany_auc"),
            (f"{r['kermany_pr_auc']:.4f}", f"{mk} kermany_pr_auc"),
            (f"{r['kermany_acc_035']:.2f}%", f"{mk} kermany_acc_035"),
            (f"{r['kermany_sens_035']:.2f}%", f"{mk} kermany_sens_035"),
            (f"{r['kermany_spec_035']:.2f}%", f"{mk} kermany_spec_035"),
            (f"{r['test_ece_raw']:.4f}", f"{mk} test_ece_raw"),
            (f"{r['test_brier_raw']:.4f}", f"{mk} test_brier_raw"),
            (f"{r['nih_clean_auc']:.4f}", f"{mk} nih_clean_auc"),
            (f"{r['rsna_clean_auc']:.4f}", f"{mk} rsna_clean_auc"),
            (f"{r['ieee_noncovid_auc']:.4f}", f"{mk} ieee_noncovid_auc"),
            (f"{r['chexpert_clean_auc']:.4f}", f"{mk} chexpert_clean_auc"),
            (f"{r['latency_ms']:.3f}", f"{mk} latency_ms"),
        ]
        for s, lbl in vals:
            checks += 1
            assert_in_md(md, s, lbl, errors)

    # 3. Verify Cycle 1 Ablation CSV
    df_abl = pd.read_csv(os.path.join(BASE_DIR, "results", "ablation_comparison_table.csv"))
    for _, r in df_abl.iterrows():
        ex = r["Experiment"]
        for s, lbl in [
            (f"{r['Parameters']:,}", f"{ex} params"),
            (f"{r['ValAcc_pct']:.2f}%", f"{ex} ValAcc"),
            (f"{r['TestAcc_050_pct']:.2f}%", f"{ex} TestAcc"),
            (f"{r['TestROCAUC']:.4f}", f"{ex} TestAUC"),
            (f"{r['Latency_ms']:.3f}", f"{ex} Latency"),
        ]:
            checks += 1
            assert_in_md(md, s, lbl, errors)

    # 4. Verify Calibration CSV
    df_cal = pd.read_csv(os.path.join(BASE_DIR, "results", "advanced", "calibration_all_models.csv"))
    for _, r in df_cal.iterrows():
        mk = r["model_key"]
        for s, lbl in [
            (f"{r['val_temp_T']:.4f}", f"{mk} val_temp_T"),
            (f"{r['test_ece_ts']:.4f}", f"{mk} test_ece_ts"),
            (f"{r['test_nll_raw']:.4f}", f"{mk} test_nll_raw"),
            (f"{r['test_nll_ts']:.4f}", f"{mk} test_nll_ts"),
        ]:
            checks += 1
            assert_in_md(md, s, lbl, errors)

    # 5. Verify Domain Shift Profiles
    df_dom = pd.read_csv(os.path.join(BASE_DIR, "results", "advanced", "domain_shift_profiles.csv"))
    for _, r in df_dom.iterrows():
        ch = r["Cohort"]
        for s, lbl in [
            (f"{r['Total_Images']:,}", f"{ch} total"),
            (f"{r['Positive_Pct']:.2f}%", f"{ch} pos%"),
            (f"{r['Median_Aspect']:.3f}", f"{ch} aspect"),
            (f"{r['Center_Border_Delta']:.4f}", f"{ch} cb_delta"),
        ]:
            checks += 1
            assert_in_md(md, s, lbl, errors)

    # 6. Verify Shortcut Masking CSV
    df_sc = pd.read_csv(os.path.join(BASE_DIR, "results", "advanced", "shortcut_masking_all_models.csv"))
    for _, r in df_sc.iterrows():
        mk = r["model_key"]
        for s, lbl in [
            (f"{r['no_border_auc']:.4f}", f"{mk} no_border_auc"),
            (f"{r['auc_drop_no_border']:.4f}", f"{mk} auc_drop"),
            (f"{r['only_border_auc']:.4f}", f"{mk} only_border_auc"),
            (f"{r['tp_gradcam_center_frac']:.4f}", f"{mk} tp_cfrac"),
        ]:
            checks += 1
            assert_in_md(md, s, lbl, errors)

    # 7. Verify Robustness Aggregates (computed fresh from CSV)
    df_rob = pd.read_csv(os.path.join(BASE_DIR, "results", "advanced", "robustness_results.csv"))
    grp12 = df_rob.groupby("model").agg(acc12=("acc_050", "mean"))
    grp11 = df_rob[df_rob["perturbation_key"] != "clean"].groupby("model").agg(
        acc11=("acc_050", "mean"), auc11=("roc_auc", "mean"), w_auc=("auc_delta_vs_clean", "min")
    )
    for mk in grp12.index:
        checks += 4
        assert_in_md(md, f"{grp12.loc[mk, 'acc12']:.2f}%", f"{mk} rob_acc12", errors)
        assert_in_md(md, f"{grp11.loc[mk, 'acc11']:.2f}%", f"{mk} rob_acc11", errors)
        assert_in_md(md, f"{grp11.loc[mk, 'auc11']:.4f}", f"{mk} rob_auc11", errors)
        assert_in_md(md, f"{grp11.loc[mk, 'w_auc']:.4f}", f"{mk} rob_worst_auc_d", errors)

    # 8. Verify DOCX structure
    doc = docx.Document(DOCX_PATH)
    checks += 2
    if len(doc.tables) != 12:
        errors.append(f"DOCX table count mismatch: expected 12, got {len(doc.tables)}")
    if len(doc.inline_shapes) != 12:
        errors.append(f"DOCX inline image count mismatch: expected 12, got {len(doc.inline_shapes)}")

    # 9. Verify PDF structure & check for raw markdown leaks / missing glyphs
    reader = PdfReader(PDF_PATH)
    pdf_text = "\n".join((page.extract_text() or "") for page in reader.pages)
    img_count_pdf = sum(len(page.images) for page in reader.pages)
    checks += 4
    if len(reader.pages) < 10:
        errors.append(f"PDF page count unexpectedly low: {len(reader.pages)}")
    if img_count_pdf < 12:
        errors.append(f"PDF embedded image count < 12: {img_count_pdf}")
    for bad in ("$$", r"\hat{", r"\text{", "**Table "):
        if bad in pdf_text:
            errors.append(f"PDF contains raw markdown/LaTeX artifact: {bad}")
    for h in expected_headings:
        if h not in pdf_text:
            errors.append(f"PDF missing heading text: {h}")

    print(f"AUDIT CHECKS EXECUTED: {checks}")
    print(f"DOCX Tables: {len(doc.tables)} | DOCX Images: {len(doc.inline_shapes)}")
    print(f"PDF Pages: {len(reader.pages)} | PDF Images: {img_count_pdf}")
    if errors:
        print(f"ERRORS FOUND ({len(errors)}):")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    else:
        print("AUDIT RESULT: ALL 100% VERIFIED — ZERO MISMATCHES!")


if __name__ == "__main__":
    main()
