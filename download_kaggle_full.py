"""
Optional Kaggle & Restricted Dataset Acquisition Instructions / Importer
========================================================================
Supports downloading full Kaggle datasets when the user provides valid
credentials via `~/.kaggle/kaggle.json` or environment variables
(`KAGGLE_USERNAME`, `KAGGLE_KEY`) without hardcoding any secrets.

Also documents manual/credentialed acquisition steps for MIMIC-CXR and CheXpert.
"""

import os
import subprocess
import zipfile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")


def download_kaggle_dataset(slug: str, target_subdir: str) -> bool:
    dest = os.path.join(DATA_DIR, target_subdir)
    os.makedirs(dest, exist_ok=True)
    kaggle_json = os.path.join(os.path.expanduser("~"), ".kaggle", "kaggle.json")
    has_env = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    if not os.path.exists(kaggle_json) and not has_env:
        print(f"[Kaggle Skipped] No credentials found for '{slug}'.")
        print("Place kaggle.json in ~/.kaggle/kaggle.json or set KAGGLE_USERNAME/KAGGLE_KEY.")
        return False

    cmd = ["kaggle", "datasets", "download", "-d", slug, "-p", dest, "--unzip"]
    print("Running:", " ".join(cmd))
    res = subprocess.run(cmd, check=False)
    return res.returncode == 0


def print_restricted_dataset_instructions():
    print("\n=== Restricted / Credentialed Datasets Acquisition Guide ===")
    print("1. MIMIC-CXR v2.0 (PhysioNet):")
    print("   - Complete CITI Data or Specimens Only Research training.")
    print("   - Apply for credentialed access at https://physionet.org/content/mimic-cxr/2.0.0/")
    print("   - Sign the PhysioNet Credentialed Health Data Use Agreement (DUA).")
    print("2. CheXpert v1.0 Full Training Set:")
    print("   - Register at https://stanfordaimi.azurewebsites.net/datasets/8cbd9ed4-2eb9-4565-affc-111cf4f7ebe2")
    print("   - Note: The official 234-image CheXpert validation split is acquired automatically via dataset_manager.py.")
    print("3. Kaggle COVID-19 Radiography Database (Rahman et al.):")
    print("   - Slug: tawsifurrahman/covid19-radiography-database (requires Kaggle API credentials).")
    print("   - Note: IEEE8023 frontal CXRs are acquired automatically via dataset_manager.py.")


if __name__ == "__main__":
    print_restricted_dataset_instructions()
    download_kaggle_dataset("paultimothymooney/chest-xray-pneumonia", "kermany_kaggle_cli")
    download_kaggle_dataset("tawsifurrahman/covid19-radiography-database", "covid19_kaggle_cli")
