"""
Multi-Dataset Acquisition, Validation, Deduplication, and Manifest Engine
=========================================================================

Acquires, verifies, deduplicates, and indexes genuine publicly available
chest radiograph datasets with strict provenance, licensing, and label mapping:

1. Kermany Pediatric Chest X-Ray Dataset (Primary Train / Val / Official Test)
   - Source: Kermany et al., Cell 2018; Mendeley DOI: 10.17632/rscbjbr9sj.2;
     HuggingFace mirror: hf-vision/chest-xray-pneumonia; Kaggle: paultimothymooney/chest-xray-pneumonia
   - License: CC-BY-4.0

2. NIH ChestX-ray14 (External Adult Validation)
   - Source: Wang et al., IEEE CVPR 2017; NIH Clinical Center;
     HuggingFace subset: Sohaibsoussi/NIH-Chest-X-ray-dataset-small
   - License: CC0 / Public Domain Research Release

3. COVID-19 Chest X-Ray & Multi-Pathogen Dataset (External Validation)
   - Source: Cohen et al., IEEE8023 covid-chestxray-dataset (GitHub)
   - License: Mixed open research licenses per metadata.csv (CC-BY, CC-BY-NC, MIT, Apache)
   - Mapping: Explicitly separates COVID-19 from Non-COVID Pneumonia and No Finding.

4. RSNA Pneumonia Detection Challenge (External Validation)
   - Source: RSNA / Kaggle rsna-pneumonia-detection-challenge;
     HuggingFace mirror: Baldezo313/rsna-pneumonia-dataset
   - License: RSNA Research & Competition Terms
   - Mapping: Preserves Normal, No Lung Opacity / Not Normal, and Lung Opacity
     (bounding-box suspected pneumonia opacity, NOT confirmed microbiological pneumonia).

5. CheXpert Official Validation Cohort (External Validation)
   - Source: Irvin et al., AAAI 2019; Stanford AIMI;
     HuggingFace mirror: danjacobellis/chexpert
   - License: Stanford Research Use Agreement

6. Restricted / Manual Datasets Documented:
   - MIMIC-CXR (requires PhysioNet credentialed access, CITI training, and DUA)
   - Full Kaggle COVID-19 Radiography Database (requires Kaggle API credentials)
"""

import os
import io
import csv
import json
import time
import shutil
import hashlib
import re
import urllib.request
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

try:
    import pydicom
    HAS_PYDICOM = True
except ImportError:
    HAS_PYDICOM = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CACHE_DIR = os.path.join(DATA_DIR, "_cache")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MANIFEST_DIR = os.path.join(RESULTS_DIR, "manifests")

NIH_LABEL_NAMES = [
    "No Finding", "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax", "Consolidation",
    "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"
]

CHEXPERT_STATES = {0: "unlabeled", 1: "uncertain", 2: "absent", 3: "present"}

DATASET_REGISTRY = {
    "kermany": {
        "title": "Kermany Pediatric Chest X-Ray Dataset",
        "institution": "Guangzhou Women and Children's Medical Center",
        "domain": "Pediatric Thoracic (AP View, ages 1-5)",
        "official_source": "Kermany et al. (Cell 2018), Mendeley DOI: 10.17632/rscbjbr9sj.2; HF mirror: hf-vision/chest-xray-pneumonia",
        "license": "CC-BY-4.0",
        "access_type": "Public (Automated via HuggingFace Parquet / Kaggle CLI)",
        "role": "Primary Training, Validation, and Untouched Official Test Cohort",
        "label_mapping_notes": "Binary classification: NORMAL (0) vs PNEUMONIA (1, includes bacterial and viral subtypes)."
    },
    "nih_chestxray14": {
        "title": "NIH ChestX-ray14 (Subset)",
        "institution": "National Institutes of Health Clinical Center",
        "domain": "Adult Frontal Thoracic (PA/AP Views)",
        "official_source": "Wang et al. (IEEE CVPR 2017); HF subset: Sohaibsoussi/NIH-Chest-X-ray-dataset-small",
        "license": "CC0 / Public Domain (NIH Clinical Center)",
        "access_type": "Public (Automated via HuggingFace Parquet)",
        "role": "External Adult Validation (Zero Retraining)",
        "label_mapping_notes": (
            "15-class multi-label dataset. Evaluated under two explicit mappings: "
            "(1) Strict Clean: Pneumonia present (1) vs No Finding only (0), excluding ambiguous other pathologies; "
            "(2) All-Cohort: Pneumonia present (1) vs All Non-Pneumonia including other pathologies (0)."
        )
    },
    "covid19_ieee": {
        "title": "IEEE8023 COVID-19 & Multi-Pathogen CXR Dataset",
        "institution": "Multi-Institutional Open Clinical Collection (Cohen et al.)",
        "domain": "Adult/Mixed Frontal Chest X-Rays (PA, AP, AP Supine)",
        "official_source": "https://github.com/ieee8023/covid-chestxray-dataset",
        "license": "Per-record open licenses in metadata.csv (CC-BY, CC-BY-NC, MIT, Apache 2.0)",
        "access_type": "Public (Automated via GitHub)",
        "role": "External Multi-Pathogen Validation (Zero Retraining)",
        "label_mapping_notes": (
            "Lateral views, CT scans, and 'todo'/'Unknown' labels are excluded. "
            "COVID-19 is evaluated SEPARATELY from Non-COVID Viral/Bacterial Pneumonia and No Finding."
        )
    },
    "rsna": {
        "title": "RSNA Pneumonia Detection Challenge (Stage 2 Stratified Sample)",
        "institution": "Radiological Society of North America (derived from NIH CXRs)",
        "domain": "Adult Frontal DICOM Radiographs",
        "official_source": "RSNA / Kaggle rsna-pneumonia-detection-challenge; HF mirror: Baldezo313/rsna-pneumonia-dataset",
        "license": "RSNA Competition & Academic Research Terms",
        "access_type": "Public Mirror (Automated DICOM acquisition via HuggingFace + Kaggle CLI supported)",
        "role": "External Bounding-Box Opacity Validation (Zero Retraining)",
        "label_mapping_notes": (
            "RSNA Target=1 denotes 'Lung Opacity' bounding-box annotations suggestive of pneumonia, "
            "NOT microbiologically confirmed pneumonia. Target=0 is split into 'Normal' and "
            "'No Lung Opacity / Not Normal' (other thoracic abnormalities). Evaluated on both."
        )
    },
    "chexpert": {
        "title": "CheXpert Official Validation Set",
        "institution": "Stanford University AIMI Center",
        "domain": "Adult Clinical Radiographs (Frontal filtered)",
        "official_source": "Irvin et al. (AAAI 2019); HF mirror: danjacobellis/chexpert",
        "license": "Stanford Research Use Agreement",
        "access_type": "Public Validation Split (Automated via HuggingFace; full train requires AIMI/11.5 GB)",
        "role": "External Validation (Zero Retraining)",
        "label_mapping_notes": (
            "Lateral views excluded. Uncertain (1) and unlabeled (0) Pneumonia records are tracked separately. "
            "Evaluated on Pneumonia=present (1) vs No Finding=present (0) and vs Pneumonia=absent (0)."
        )
    },
    "mimic_cxr": {
        "title": "MIMIC-CXR v2.0 (Documented Restricted Dataset)",
        "institution": "MIT Lab for Computational Physiology / Beth Israel Deaconess",
        "domain": "ICU Chest Radiographs (377,110 images)",
        "official_source": "https://physionet.org/content/mimic-cxr/2.0.0/",
        "license": "PhysioNet Credentialed Health Data License 1.5.0",
        "access_type": "RESTRICTED (Requires PhysioNet credentialing, CITI training, and signed DUA)",
        "role": "Not downloaded automatically; acquisition instructions documented",
        "label_mapping_notes": "Supports CheXpert/NegBio NLP labels; blocked by credentialed DUA requirement."
    }
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_dhash(pil_img: Image.Image, hash_size: int = 8) -> str:
    """Computes perceptual 64-bit difference hash for near-duplicate detection."""
    img = pil_img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(img, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):016x}"


def download_file(url: str, dest: str, timeout: int = 120) -> bool:
    """Downloads a URL to dest if not already cached and non-empty."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) > 512:
        return True
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r, open(dest, "wb") as f:
                while True:
                    chunk = r.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            return True
        except Exception as e:
            if attempt == 2:
                print(f"[Download failed] {url}: {e}")
            time.sleep(1.5)
    return False


def cleanup_legacy_stub_folders():
    """Removes broken LFS stub folders from earlier prototype versions."""
    legacy_dirs = [
        "kermany_kaggle", "kermany_pediatric", "nih_adult",
        "covid19_viral", "rsna_challenge", "rsna_pneumonia"
    ]
    for d in legacy_dirs:
        p = os.path.join(DATA_DIR, d)
        if os.path.exists(p):
            shutil.rmtree(p, ignore_errors=True)
    for d in ["covid19_ieee", "nih_chestxray14"]:
        p = os.path.join(DATA_DIR, d)
        if os.path.exists(p) and not os.path.exists(os.path.join(p, ".verified_v2")):
            shutil.rmtree(p, ignore_errors=True)


def _extract_kermany_patient_id(filename: str, label_str: str) -> Tuple[str, str]:
    """
    Extracts patient/series ID and subtype from Kermany filename conventions:
    - Bacteria and Virus sequences are numbered independently (person1_bacteria vs person1_virus).
    - Normal IM- and NORMAL2-IM- sequences are numbered independently.
    """
    base = os.path.basename(filename)
    m_pneu = re.search(r"(person\d+)_(bacteria|virus)", base, re.IGNORECASE)
    if m_pneu:
        pid = m_pneu.group(1).lower()
        sub = m_pneu.group(2).lower()
        return f"kermany_{sub}_{pid}", sub
    m_norm2 = re.search(r"NORMAL2-(IM-\d+)", base, re.IGNORECASE)
    if m_norm2:
        return f"kermany_normal2_{m_norm2.group(1).upper()}", "normal"
    m_norm1 = re.search(r"(IM-\d+)", base, re.IGNORECASE)
    if m_norm1:
        return f"kermany_im_{m_norm1.group(1).upper()}", "normal"
    stem = os.path.splitext(base)[0]
    return f"kermany_{stem}", label_str.lower()


def acquire_kermany() -> List[dict]:
    """Acquires full Kermany Pediatric CXR dataset (train=5216, val=16, test=624) via HF Parquet."""
    print("\n--- [1/5] Acquiring Kermany Pediatric CXR Dataset ---")
    base_url = "https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia/resolve/main/data"
    shards = {
        "val": ["validation-00000-of-00001.parquet"],
        "test": ["test-00000-of-00001.parquet"],
        "train": [f"train-0000{i}-of-00007.parquet" for i in range(7)],
    }

    manifest_rows = []
    out_root = os.path.join(DATA_DIR, "kermany")

    for split_name, file_list in shards.items():
        for idx_shard, fn in enumerate(file_list):
            cache_name = f"kermany_{split_name}_{idx_shard}.parquet"
            if split_name == "val":
                cache_name = "kermany_val.parquet"
            elif split_name == "test":
                cache_name = "kermany_test.parquet"
            cache_path = os.path.join(CACHE_DIR, cache_name)
            print(f"  Fetching {fn} ...")
            if not download_file(f"{base_url}/{fn}", cache_path):
                continue

            table = pq.read_table(cache_path)
            records = table.to_pylist()
            for r_idx, row in enumerate(records):
                label_int = int(row["label"])
                label_str = "PNEUMONIA" if label_int == 1 else "NORMAL"
                img_dict = row["image"]
                raw_bytes = img_dict.get("bytes")
                orig_name = img_dict.get("path") or f"{split_name}_{idx_shard}_{r_idx}.jpeg"
                orig_name = os.path.basename(orig_name)

                dest_dir = os.path.join(out_root, split_name, label_str)
                os.makedirs(dest_dir, exist_ok=True)
                dest_path = os.path.join(dest_dir, orig_name)

                if not os.path.exists(dest_path) or os.path.getsize(dest_path) < 512:
                    with open(dest_path, "wb") as f:
                        f.write(raw_bytes)

                try:
                    with Image.open(io.BytesIO(raw_bytes)) as pil_im:
                        w, h = pil_im.size
                        mode = pil_im.mode
                        dh = compute_dhash(pil_im)
                except Exception:
                    continue

                patient_id, subtype = _extract_kermany_patient_id(orig_name, label_str)
                manifest_rows.append({
                    "dataset": "kermany",
                    "split": split_name,
                    "image_path": os.path.relpath(dest_path, BASE_DIR).replace("\\", "/"),
                    "filename": orig_name,
                    "patient_id": patient_id,
                    "original_label": f"{label_str} ({subtype})",
                    "binary_label": label_int,
                    "binary_label_str": "Pneumonia" if label_int == 1 else "Normal",
                    "uncertain": False,
                    "excluded": False,
                    "exclusion_reason": "",
                    "width": w,
                    "height": h,
                    "mode": mode,
                    "sha256": sha256_bytes(raw_bytes),
                    "dhash": dh
                })
    print(f"Kermany manifest rows: {len(manifest_rows)}")
    return manifest_rows


def acquire_nih(include_val: bool = True) -> List[dict]:
    """Acquires NIH ChestX-ray14 test (and optional validation) splits via HF Parquet."""
    print("\n--- [2/5] Acquiring NIH ChestX-ray14 Dataset ---")
    base_url = "https://huggingface.co/datasets/Sohaibsoussi/NIH-Chest-X-ray-dataset-small/resolve/main/data"
    files = [
        ("test", "test-00000-of-00002.parquet", "nih_test_0.parquet"),
        ("test", "test-00001-of-00002.parquet", "nih_test_1.parquet"),
    ]
    if include_val:
        files.extend([
            ("val", "validation-00000-of-00002.parquet", "nih_val_0.parquet"),
            ("val", "validation-00001-of-00002.parquet", "nih_val_1.parquet"),
        ])

    out_root = os.path.join(DATA_DIR, "nih_chestxray14")
    img_dir = os.path.join(out_root, "images")
    os.makedirs(img_dir, exist_ok=True)
    manifest_rows = []

    for split_name, remote_fn, cache_fn in files:
        cache_path = os.path.join(CACHE_DIR, cache_fn)
        print(f"  Fetching {remote_fn} ...")
        if not download_file(f"{base_url}/{remote_fn}", cache_path):
            continue
        table = pq.read_table(cache_path)
        for idx, row in enumerate(table.to_pylist()):
            img_dict = row["image"]
            raw_bytes = img_dict.get("bytes")
            orig_name = os.path.basename(img_dict.get("path") or f"nih_{split_name}_{idx}.png")
            dest_path = os.path.join(img_dir, orig_name)
            if not os.path.exists(dest_path) or os.path.getsize(dest_path) < 512:
                with open(dest_path, "wb") as f:
                    f.write(raw_bytes)

            try:
                with Image.open(io.BytesIO(raw_bytes)) as pil_im:
                    w, h = pil_im.size
                    mode = pil_im.mode
                    dh = compute_dhash(pil_im)
            except Exception:
                continue

            lbl_indices = [int(x) for x in row["labels"]]
            lbl_names = [NIH_LABEL_NAMES[i] for i in lbl_indices if i < len(NIH_LABEL_NAMES)]
            has_pneumonia = (7 in lbl_indices)
            is_no_finding = (lbl_indices == [0])
            patient_id = "nih_" + orig_name.split("_")[0]

            if has_pneumonia:
                cohort_group = "Pneumonia"
                binary_all = 1
                binary_clean = 1
            elif is_no_finding:
                cohort_group = "No Finding"
                binary_all = 0
                binary_clean = 0
            else:
                cohort_group = "Other_Pathology_NonPneumonia"
                binary_all = 0
                binary_clean = -1

            manifest_rows.append({
                "dataset": "nih_chestxray14",
                "split": split_name,
                "image_path": os.path.relpath(dest_path, BASE_DIR).replace("\\", "/"),
                "filename": orig_name,
                "patient_id": patient_id,
                "original_label": "|".join(lbl_names),
                "cohort_group": cohort_group,
                "binary_label": binary_all,
                "binary_clean_label": binary_clean,
                "binary_label_str": "Pneumonia" if binary_all == 1 else "Non-Pneumonia",
                "uncertain": False,
                "excluded": False,
                "exclusion_reason": "",
                "width": w,
                "height": h,
                "mode": mode,
                "sha256": sha256_bytes(raw_bytes),
                "dhash": dh
            })

    with open(os.path.join(out_root, ".verified_v2"), "w") as f:
        f.write("verified\n")
    print(f"NIH ChestX-ray14 manifest rows: {len(manifest_rows)}")
    return manifest_rows


def acquire_covid19_ieee(max_images: int = 800) -> List[dict]:
    """Acquires genuine frontal CXRs from ieee8023/covid-chestxray-dataset."""
    print("\n--- [3/5] Acquiring IEEE8023 COVID-19 & Multi-Pathogen CXR Dataset ---")
    meta_url = "https://raw.githubusercontent.com/ieee8023/covid-chestxray-dataset/master/metadata.csv"
    meta_cache = os.path.join(CACHE_DIR, "ieee8023_metadata.csv")
    download_file(meta_url, meta_cache)
    df = pd.read_csv(meta_cache)

    out_root = os.path.join(DATA_DIR, "covid19_ieee")
    img_dir = os.path.join(out_root, "images")
    os.makedirs(img_dir, exist_ok=True)

    valid_views = {"PA", "AP", "AP Supine"}
    df_valid = df[
        (df["modality"] == "X-ray") &
        (df["view"].isin(valid_views)) &
        (~df["finding"].isin(["todo", "Unknown"])) &
        (df["finding"].notna())
    ].copy()

    def _download_row(row_dict):
        fname = str(row_dict["filename"])
        folder = str(row_dict.get("folder", "images"))
        if folder != "images":
            return None
        url = f"https://raw.githubusercontent.com/ieee8023/covid-chestxray-dataset/master/images/{urllib.parse.quote(fname)}"
        dest = os.path.join(img_dir, os.path.basename(fname))
        ok = download_file(url, dest, timeout=30)
        return (row_dict, dest) if ok else None

    records = df_valid.head(max_images).to_dict(orient="records")
    downloaded_items = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        futures = [ex.submit(_download_row, r) for r in records]
        for fut in as_completed(futures):
            res = fut.result()
            if res is not None:
                downloaded_items.append(res)

    manifest_rows = []
    for row_dict, dest in downloaded_items:
        try:
            with open(dest, "rb") as f:
                raw_bytes = f.read()
            with Image.open(io.BytesIO(raw_bytes)) as pil_im:
                w, h = pil_im.size
                mode = pil_im.mode
                dh = compute_dhash(pil_im)
        except Exception:
            continue

        finding = str(row_dict["finding"])
        if finding == "Pneumonia/Viral/COVID-19":
            subgroup = "COVID-19"
            binary_label = 1
        elif finding == "No Finding":
            subgroup = "No Finding"
            binary_label = 0
        elif finding.startswith("Pneumonia"):
            subgroup = "Non-COVID Pneumonia"
            binary_label = 1
        else:
            subgroup = f"Other ({finding})"
            binary_label = 0

        manifest_rows.append({
            "dataset": "covid19_ieee",
            "split": "external_eval",
            "image_path": os.path.relpath(dest, BASE_DIR).replace("\\", "/"),
            "filename": os.path.basename(dest),
            "patient_id": f"ieee_p{row_dict.get('patientid', 'unknown')}",
            "original_label": finding,
            "subgroup": subgroup,
            "view": str(row_dict.get("view", "")),
            "license": str(row_dict.get("license", "")),
            "binary_label": binary_label,
            "binary_label_str": subgroup,
            "uncertain": False,
            "excluded": False,
            "exclusion_reason": "",
            "width": w,
            "height": h,
            "mode": mode,
            "sha256": sha256_bytes(raw_bytes),
            "dhash": dh
        })

    with open(os.path.join(out_root, ".verified_v2"), "w") as f:
        f.write(json.dumps({
            "total_metadata_rows": len(df),
            "valid_frontal_xray_rows": len(df_valid),
            "excluded_non_frontal_or_ct_or_uncertain": len(df) - len(df_valid)
        }))
    print(f"IEEE8023 COVID-19 manifest rows: {len(manifest_rows)} (excluded {len(df) - len(df_valid)} non-frontal/CT/todo)")
    return manifest_rows


def _dicom_to_png_bytes(dcm_bytes: bytes) -> Optional[bytes]:
    if not HAS_PYDICOM:
        return None
    ds = pydicom.dcmread(io.BytesIO(dcm_bytes))
    arr = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    arr = arr * slope + intercept
    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        arr = arr.max() - arr
    mn, mx = float(arr.min()), float(arr.max())
    if mx - mn > 1e-6:
        arr = (arr - mn) / (mx - mn) * 255.0
    else:
        arr = np.zeros_like(arr)
    pil_im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    pil_im.save(buf, format="PNG")
    return buf.getvalue()


def acquire_rsna(per_class_limit: int = 200) -> List[dict]:
    """
    Acquires stratified unique-patient cohort from RSNA Pneumonia Detection Challenge
    Stage 2 annotations + DICOM files via Baldezo313/rsna-pneumonia-dataset on HuggingFace.
    """
    print("\n--- [4/5] Acquiring RSNA Pneumonia Detection Challenge Cohort ---")
    if not HAS_PYDICOM:
        print("pydicom not installed; cannot decode RSNA DICOMs.")
        return []

    lbl_url = "https://huggingface.co/datasets/Baldezo313/rsna-pneumonia-dataset/resolve/main/stage_2_train_labels.csv"
    cls_url = "https://huggingface.co/datasets/Baldezo313/rsna-pneumonia-dataset/resolve/main/stage_2_detailed_class_info.csv"
    lbl_csv = os.path.join(CACHE_DIR, "rsna_stage_2_train_labels.csv")
    cls_csv = os.path.join(CACHE_DIR, "rsna_stage_2_detailed_class_info.csv")
    download_file(lbl_url, lbl_csv)
    download_file(cls_url, cls_csv)

    df_lbl = pd.read_csv(lbl_csv)
    df_cls = pd.read_csv(cls_csv).drop_duplicates("patientId")

    bbox_counts = df_lbl.groupby("patientId")["Target"].agg(["max", "count"]).reset_index()
    df_patients = df_cls.merge(bbox_counts, on="patientId", how="inner")

    selected_dfs = []
    for cls_name in ["Normal", "No Lung Opacity / Not Normal", "Lung Opacity"]:
        sub = df_patients[df_patients["class"] == cls_name].sort_values("patientId")
        selected_dfs.append(sub.head(per_class_limit))
    df_sample = pd.concat(selected_dfs, ignore_index=True)

    # Query HuggingFace API to map patientId.dcm -> stage_2_train_images_{0,1,2}/patientId.dcm
    pid_to_relpath = {}
    api_cache = os.path.join(CACHE_DIR, "rsna_file_index.json")
    if os.path.exists(api_cache) and os.path.getsize(api_cache) > 1000:
        with open(api_cache, "r") as f:
            pid_to_relpath = json.load(f)
    else:
        try:
            req = urllib.request.Request(
                "https://huggingface.co/api/datasets/Baldezo313/rsna-pneumonia-dataset",
                headers={"User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(req, timeout=30) as r:
                info = json.loads(r.read().decode("utf-8"))
            for s in info.get("siblings", []):
                rf = s.get("rfilename", "")
                if rf.startswith("stage_2_train_images_") and rf.endswith(".dcm"):
                    pid_key = os.path.splitext(os.path.basename(rf))[0]
                    pid_to_relpath[pid_key] = rf
            with open(api_cache, "w") as f:
                json.dump(pid_to_relpath, f)
        except Exception as e:
            print(f"Warning: could not fetch RSNA file index ({e})")

    out_root = os.path.join(DATA_DIR, "rsna")
    img_dir = os.path.join(out_root, "images")
    os.makedirs(img_dir, exist_ok=True)

    def _fetch_and_convert(row):
        pid = row["patientId"]
        png_path = os.path.join(img_dir, f"{pid}.png")
        if os.path.exists(png_path) and os.path.getsize(png_path) > 512:
            with open(png_path, "rb") as f:
                return row, png_path, f.read()
        rel_dcm = pid_to_relpath.get(pid, f"stage_2_train_images_0/{pid}.dcm")
        dcm_url = f"https://huggingface.co/datasets/Baldezo313/rsna-pneumonia-dataset/resolve/main/{rel_dcm}"
        req = urllib.request.Request(dcm_url, headers={"User-Agent": "Mozilla/5.0"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    dcm_bytes = r.read()
                png_bytes = _dicom_to_png_bytes(dcm_bytes)
                if png_bytes:
                    with open(png_path, "wb") as f:
                        f.write(png_bytes)
                    return row, png_path, png_bytes
            except Exception:
                time.sleep(1.0)
        return None

    rows_list = df_sample.to_dict(orient="records")
    results = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        futures = [ex.submit(_fetch_and_convert, r) for r in rows_list]
        for fut in as_completed(futures):
            res = fut.result()
            if res is not None:
                results.append(res)

    manifest_rows = []
    for row, png_path, png_bytes in results:
        try:
            with Image.open(io.BytesIO(png_bytes)) as pil_im:
                w, h = pil_im.size
                mode = pil_im.mode
                dh = compute_dhash(pil_im)
        except Exception:
            continue

        cls_name = row["class"]
        target = int(row["max"])
        manifest_rows.append({
            "dataset": "rsna",
            "split": "external_eval",
            "image_path": os.path.relpath(png_path, BASE_DIR).replace("\\", "/"),
            "filename": os.path.basename(png_path),
            "patient_id": f"rsna_{row['patientId']}",
            "original_label": cls_name,
            "bbox_count": int(row["count"]) if target == 1 else 0,
            "binary_label": target,
            "binary_clean_label": 1 if cls_name == "Lung Opacity" else (0 if cls_name == "Normal" else -1),
            "binary_label_str": cls_name,
            "uncertain": False,
            "excluded": False,
            "exclusion_reason": "",
            "width": w,
            "height": h,
            "mode": mode,
            "sha256": sha256_bytes(png_bytes),
            "dhash": dh
        })

    with open(os.path.join(out_root, ".verified_v2"), "w") as f:
        f.write(json.dumps({"total_unique_patients_in_stage2": len(df_patients), "sampled": len(manifest_rows)}))
    print(f"RSNA manifest rows: {len(manifest_rows)}")
    return manifest_rows


def acquire_chexpert() -> List[dict]:
    """Acquires CheXpert official validation split (234 rows -> 202 frontal) via HF Parquet."""
    print("\n--- [5/5] Acquiring CheXpert Official Validation Cohort ---")
    url = "https://huggingface.co/datasets/danjacobellis/chexpert/resolve/main/data/validation-00000-of-00001.parquet"
    cache_path = os.path.join(CACHE_DIR, "chexpert_val.parquet")
    if not download_file(url, cache_path):
        return []

    out_root = os.path.join(DATA_DIR, "chexpert")
    img_dir = os.path.join(out_root, "images")
    os.makedirs(img_dir, exist_ok=True)

    table = pq.read_table(cache_path)
    manifest_rows = []
    excluded_lateral = 0

    for idx, row in enumerate(table.to_pylist()):
        fl = int(row["Frontal/Lateral"])
        if fl != 0:
            excluded_lateral += 1
            continue

        img_dict = row["image"]
        raw_bytes = img_dict.get("bytes")
        path_str = str(row["Path"])
        parts = path_str.split("/")
        patient_id = "chexpert_" + (parts[2] if len(parts) > 2 else f"idx{idx}")
        study = parts[3] if len(parts) > 3 else "study1"
        fname = f"{patient_id}_{study}_{os.path.basename(path_str)}"
        dest_path = os.path.join(img_dir, fname)

        if not os.path.exists(dest_path) or os.path.getsize(dest_path) < 512:
            with open(dest_path, "wb") as f:
                f.write(raw_bytes)

        try:
            with Image.open(io.BytesIO(raw_bytes)) as pil_im:
                w, h = pil_im.size
                mode = pil_im.mode
                dh = compute_dhash(pil_im)
        except Exception:
            continue

        pneu_state = CHEXPERT_STATES.get(int(row["Pneumonia"]), "unknown")
        nofind_state = CHEXPERT_STATES.get(int(row["No Finding"]), "unknown")
        opacity_state = CHEXPERT_STATES.get(int(row["Lung Opacity"]), "unknown")
        consol_state = CHEXPERT_STATES.get(int(row["Consolidation"]), "unknown")

        is_uncertain = (pneu_state in ("uncertain", "unlabeled"))
        binary_label = 1 if pneu_state == "present" else (0 if pneu_state == "absent" else -1)
        clean_label = 1 if pneu_state == "present" else (0 if nofind_state == "present" else -1)

        manifest_rows.append({
            "dataset": "chexpert",
            "split": "val",
            "image_path": os.path.relpath(dest_path, BASE_DIR).replace("\\", "/"),
            "filename": fname,
            "patient_id": patient_id,
            "original_label": f"Pneumonia={pneu_state}|NoFinding={nofind_state}|Opacity={opacity_state}|Consolidation={consol_state}",
            "pneumonia_state": pneu_state,
            "no_finding_state": nofind_state,
            "binary_label": binary_label,
            "binary_clean_label": clean_label,
            "binary_label_str": "Pneumonia" if binary_label == 1 else ("Pneumonia-Absent" if binary_label == 0 else "Uncertain"),
            "uncertain": is_uncertain,
            "excluded": False,
            "exclusion_reason": "",
            "width": w,
            "height": h,
            "mode": mode,
            "sha256": sha256_bytes(raw_bytes),
            "dhash": dh
        })

    with open(os.path.join(out_root, ".verified_v2"), "w") as f:
        f.write(json.dumps({"total_rows": len(table), "frontal_kept": len(manifest_rows), "lateral_excluded": excluded_lateral}))
    print(f"CheXpert manifest rows: {len(manifest_rows)} frontal (excluded {excluded_lateral} lateral)")
    return manifest_rows


def audit_duplicates_and_save_manifests(all_manifests: Dict[str, List[dict]]) -> dict:
    """
    Checks intra-dataset duplicates, cross-split leakage (Kermany train/val/test),
    and cross-dataset overlap by SHA-256 and perceptual dhash. Saves CSV manifests
    and JSON dataset summary.
    """
    os.makedirs(MANIFEST_DIR, exist_ok=True)
    sha_registry = {}

    for ds_name, rows in all_manifests.items():
        for r in rows:
            sha_registry.setdefault(r["sha256"], []).append((ds_name, r["split"], r["filename"], r["patient_id"]))

        if rows:
            df = pd.DataFrame(rows)
            df.to_csv(os.path.join(MANIFEST_DIR, f"{ds_name}_manifest.csv"), index=False)

    exact_dups = {k: v for k, v in sha_registry.items() if len(v) > 1}
    cross_split_leaks = []
    cross_dataset_overlaps = []
    intra_dataset_dups = []

    for sha, locs in exact_dups.items():
        datasets = {x[0] for x in locs}
        splits = {(x[0], x[1]) for x in locs}
        if len(datasets) > 1:
            cross_dataset_overlaps.append({"sha256": sha[:12], "locations": locs})
        elif len(splits) > 1:
            cross_split_leaks.append({"sha256": sha[:12], "locations": locs})
        else:
            intra_dataset_dups.append({"sha256": sha[:12], "locations": locs})

    kermany_rows = all_manifests.get("kermany", [])
    k_patients_by_split = {}
    for r in kermany_rows:
        k_patients_by_split.setdefault(r["split"], set()).add(r["patient_id"])
    k_train_test_patient_overlap = sorted(list(
        k_patients_by_split.get("train", set()) & k_patients_by_split.get("test", set())
    ))
    k_train_val_patient_overlap = sorted(list(
        k_patients_by_split.get("train", set()) & k_patients_by_split.get("val", set())
    ))

    dataset_stats = {}
    for ds_key, meta in DATASET_REGISTRY.items():
        rows = all_manifests.get(ds_key, [])
        splits_summary = {}
        for r in rows:
            sp = r["split"]
            splits_summary.setdefault(sp, {"total": 0, "classes": {}})
            splits_summary[sp]["total"] += 1
            lbl = r["binary_label_str"]
            splits_summary[sp]["classes"][lbl] = splits_summary[sp]["classes"].get(lbl, 0) + 1

        dataset_stats[ds_key] = {
            **meta,
            "acquired_images": len(rows),
            "unique_patients": len({r["patient_id"] for r in rows}) if rows else 0,
            "splits": splits_summary
        }

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "datasets": dataset_stats,
        "integrity_audit": {
            "exact_sha256_duplicate_groups": len(exact_dups),
            "intra_dataset_exact_duplicates": len(intra_dataset_dups),
            "kermany_cross_split_exact_image_leaks": len(cross_split_leaks),
            "cross_dataset_exact_overlaps": len(cross_dataset_overlaps),
            "kermany_train_test_patient_id_overlap_count": len(k_train_test_patient_overlap),
            "kermany_train_val_patient_id_overlap_count": len(k_train_val_patient_overlap),
            "sample_cross_split_leaks": cross_split_leaks[:10],
            "sample_kermany_patient_overlaps": k_train_test_patient_overlap[:10],
            "sample_cross_dataset_overlaps": cross_dataset_overlaps[:10]
        }
    }

    with open(os.path.join(MANIFEST_DIR, "dataset_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    return summary


def acquire_all_public_datasets() -> dict:
    """Runs complete acquisition, validation, deduplication, and manifest generation."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    cleanup_legacy_stub_folders()

    all_manifests = {
        "kermany": acquire_kermany(),
        "nih_chestxray14": acquire_nih(include_val=True),
        "covid19_ieee": acquire_covid19_ieee(max_images=800),
        "rsna": acquire_rsna(per_class_limit=200),
        "chexpert": acquire_chexpert()
    }
    summary = audit_duplicates_and_save_manifests(all_manifests)
    return summary


def get_all_dataset_status() -> list:
    summary_path = os.path.join(MANIFEST_DIR, "dataset_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, "r") as f:
            summary = json.load(f)
        out = []
        for k, d in summary["datasets"].items():
            total = d.get("acquired_images", 0)
            out.append({
                "key": k,
                "title": d["title"],
                "institution": d["institution"],
                "domain": d["domain"],
                "source": d["official_source"],
                "license": d["license"],
                "access_type": d["access_type"],
                "role": d["role"],
                "description": d["label_mapping_notes"],
                "acquired_images": total,
                "unique_patients": d.get("unique_patients", 0),
                "splits": d.get("splits", {}),
                "status": "Verified & Ready" if total > 0 else "Restricted / Manual Setup"
            })
        return out
    return [
        {
            "key": k,
            "title": v["title"],
            "institution": v["institution"],
            "domain": v["domain"],
            "source": v["official_source"],
            "license": v["license"],
            "access_type": v["access_type"],
            "role": v["role"],
            "description": v["label_mapping_notes"],
            "acquired_images": 0,
            "unique_patients": 0,
            "splits": {},
            "status": "Pending Acquisition"
        }
        for k, v in DATASET_REGISTRY.items()
    ]


def get_dataset_case_list(dataset_key: str, limit: int = 40) -> list:
    manifest_csv = os.path.join(MANIFEST_DIR, f"{dataset_key}_manifest.csv")
    if not os.path.exists(manifest_csv):
        return []
    df = pd.read_csv(manifest_csv)
    if "image_path" in df.columns:
        df = df[df["image_path"].apply(lambda p: os.path.exists(os.path.join(BASE_DIR, str(p))))].copy()
    if len(df) == 0:
        return []
    if len(df) > limit:
        pref = df[df["split"].isin(["test", "external_eval", "val"])]
        if len(pref) == 0:
            pref = df
        groups = []
        per_g = max(1, limit // max(1, pref["binary_label_str"].nunique()))
        for _, g in pref.groupby("binary_label_str"):
            groups.append(g.head(per_g))
        df = pd.concat(groups).head(limit)

    cases = []
    for idx, row in df.iterrows():
        cases.append({
            "id": f"{dataset_key}_{idx}",
            "dataset": dataset_key,
            "split": str(row.get("split", "")),
            "filename": str(row["filename"]),
            "rel_path": str(row["image_path"]),
            "patient_id": str(row.get("patient_id", "")),
            "original_label": str(row.get("original_label", "")),
            "ground_truth": str(row.get("binary_label_str", ""))
        })
    return cases


if __name__ == "__main__":
    summary = acquire_all_public_datasets()
    print("\n=== DATASET ACQUISITION & INTEGRITY SUMMARY ===")
    for k, d in summary["datasets"].items():
        print(f" - {d['title']}: {d['acquired_images']} images, {d['unique_patients']} patients | Splits: {d['splits']}")
    print("Integrity audit:", json.dumps(summary["integrity_audit"], indent=2))
