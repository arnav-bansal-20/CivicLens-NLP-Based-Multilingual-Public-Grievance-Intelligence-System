"""Download and inspect publicly accessible datasets for CivicLens."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import ensure_dir, load_config


def download_file(url: str, dest: Path, timeout: int = 60) -> Path:
    """Stream-download a file if not already cached locally."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[cached] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest
    print(f"[downloading] {url} -> {dest}")
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
    print(f"[saved] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
    return dest


def inspect_dataframe(df: pd.DataFrame, name: str, url: str, license_str: str, intended_use: str, limitations: str) -> dict:
    """Compute factual dataset metadata for documentation."""
    missing = {str(k): int(v) for k, v in df.isna().sum().items()}
    return {
        "name": name,
        "source_url": url,
        "license": license_str,
        "num_samples": int(len(df)),
        "columns": list(df.columns),
        "missing_values": missing,
        "intended_use": intended_use,
        "limitations": limitations,
    }


def main() -> None:
    cfg = load_config()
    raw_dir = ensure_dir(PROJECT_ROOT / cfg["paths"]["raw_dir"])
    reports_doc = ensure_dir(PROJECT_ROOT / "reports" / "documentation")

    metadata_records = []

    # 1. BBMP Sahaaya 2.0 Citizen Grievances (India - Bengaluru)
    bbmp_url = cfg["datasets"]["bbmp"]["url"]
    bbmp_path = raw_dir / "bbmp_citizen_grievances.parquet"
    download_file(bbmp_url, bbmp_path, timeout=120)
    bbmp_df = pd.read_parquet(bbmp_path)
    print(f"BBMP shape: {bbmp_df.shape}, columns: {list(bbmp_df.columns)}")
    print("BBMP sample rows:")
    print(bbmp_df.head(3).to_string())
    metadata_records.append(
        inspect_dataframe(
            bbmp_df,
            name="BBMP Sahaaya 2.0 Citizen Grievances",
            url="https://github.com/Vonter/bbmp-citizen-grievances",
            license_str="ODbL (Open Database License)",
            intended_use="Indian municipal grievance category taxonomy, ward-level spatial analysis, temporal emerging-issue discovery, and staff-remark text analysis.",
            limitations="Contains structured Category/Sub Category and Staff Remarks rather than full free-form citizen narrative descriptions; primarily English municipal terminology with Bengaluru ward names.",
        )
    )

    # 2. NYC 311 Service Requests (SODA API)
    nyc_limit = cfg["datasets"]["nyc311"]["limit"]
    nyc_url = f"{cfg['datasets']['nyc311']['url']}?$limit={nyc_limit}&$order=created_date DESC"
    nyc_path = raw_dir / "nyc_311_sample.csv"
    download_file(nyc_url, nyc_path, timeout=120)
    nyc_df = pd.read_csv(nyc_path, low_memory=False)
    print(f"NYC 311 shape: {nyc_df.shape}")
    metadata_records.append(
        inspect_dataframe(
            nyc_df,
            name="NYC 311 Service Requests (2020-Present Sample)",
            url="https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2020-to-Present/erm2-nwe9",
            license_str="NYC Open Data Terms of Use (Public Domain)",
            intended_use="Cross-municipal complaint classification mapping, temporal/spatial clustering, and structured-descriptor baseline evaluation.",
            limitations="Structured complaint_type and descriptor fields (not free-form citizen paragraphs); English-only; New York City geography.",
        )
    )

    # 3. COMI-LINGUA (Hindi-English Code-Mixed NER, Text Normalization, Matrix Language ID)
    comi_urls = {
        "comi_ner_train.csv": cfg["datasets"]["comi_lingua"]["ner_train_url"],
        "comi_ner_test.csv": cfg["datasets"]["comi_lingua"]["ner_test_url"],
        "comi_tn_train.csv": cfg["datasets"]["comi_lingua"]["tn_train_url"],
        "comi_tn_test.csv": cfg["datasets"]["comi_lingua"]["tn_test_url"],
        "comi_mli_train.csv": cfg["datasets"]["comi_lingua"]["mli_train_url"],
        "comi_mli_test.csv": cfg["datasets"]["comi_lingua"]["mli_test_url"],
    }
    for fname, url in comi_urls.items():
        fpath = raw_dir / fname
        download_file(url, fpath, timeout=120)

    ner_train = pd.read_csv(raw_dir / "comi_ner_train.csv")
    ner_test = pd.read_csv(raw_dir / "comi_ner_test.csv")
    tn_train = pd.read_csv(raw_dir / "comi_tn_train.csv")
    mli_train = pd.read_csv(raw_dir / "comi_mli_train.csv")
    print(f"COMI-LINGUA NER train={len(ner_train)}, test={len(ner_test)}, cols={list(ner_train.columns)}")
    print(f"COMI-LINGUA TN train={len(tn_train)}, cols={list(tn_train.columns)}")
    print(f"COMI-LINGUA MLI train={len(mli_train)}, cols={list(mli_train.columns)}")

    metadata_records.append(
        inspect_dataframe(
            ner_train,
            name="COMI-LINGUA (Hindi-English Code-Mixed NER Train)",
            url="https://github.com/lingo-iitgn/COMI-LINGUA",
            license_str="CC BY-NC-SA 4.0 / Research License (see repository LICENSE.txt)",
            intended_use="Training and evaluating CRF/BiLSTM-CRF Named Entity Recognition on Hindi-English code-mixed and Devanagari/Romanized text.",
            limitations="Social-media/general domain code-mixed text rather than strictly municipal grievances; requires domain adaptation/gazetteers for civic infrastructure entities.",
        )
    )
    metadata_records.append(
        inspect_dataframe(
            tn_train,
            name="COMI-LINGUA (Text Normalization Train)",
            url="https://github.com/lingo-iitgn/COMI-LINGUA",
            license_str="CC BY-NC-SA 4.0 / Research License",
            intended_use="Evaluating Romanized Hindi normalization and transliteration on real code-mixed text.",
            limitations="General code-mixed domain.",
        )
    )

    with open(reports_doc / "datasets_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata_records, f, indent=2, ensure_ascii=False)
    print(f"Saved dataset metadata to {reports_doc / 'datasets_metadata.json'}")


if __name__ == "__main__":
    main()
