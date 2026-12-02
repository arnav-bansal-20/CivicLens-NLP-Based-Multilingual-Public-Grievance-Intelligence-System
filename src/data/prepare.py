"""Dataset unification, leakage-free taxonomy mapping, incident-disjoint splitting, and free-form held-out set."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.preprocessing.pipeline import MultilingualPreprocessor, PreprocessingConfig, anonymize_pii
from src.utils import ensure_dir

TAXONOMY_CATEGORIES = [
    "Water Supply",
    "Electricity",
    "Roads & Infrastructure",
    "Sanitation & Waste",
    "Drainage & Sewage",
    "Public Health",
    "Transportation & Traffic",
    "Environment & Trees",
    "Public Safety",
    "Other",
]


def map_top_level_category(raw_cat: str) -> str:
    """Map ONLY top-level Category / complaint_type to CivicLens taxonomy (no Sub Category/descriptor leakage)."""
    s = (raw_cat or "").strip().lower()
    if any(k in s for k in ("water", "plumbing", "heat/hot water")):
        return "Water Supply"
    if any(k in s for k in ("electrical", "street light")):
        return "Electricity"
    if any(k in s for k in ("storm  water", "storm water", "sewer", "swd")):
        return "Drainage & Sewage"
    if any(k in s for k in ("solid waste", "sanitation", "unsanitary", "dirty condition", "rodent")):
        return "Sanitation & Waste"
    if any(k in s for k in ("road", "street condition", "sidewalk", "curb", "paint/plaster", "door/window")):
        return "Roads & Infrastructure"
    if any(k in s for k in ("health", "veterinary", "corona", "covid", "food")):
        return "Public Health"
    if any(k in s for k in ("traffic", "parking", "driveway", "abandoned vehicle", "taxi")):
        return "Transportation & Traffic"
    if any(k in s for k in ("forest", "parks", "lakes", "tree", "noise")):
        return "Environment & Trees"
    if any(k in s for k in ("safety", "town planning", "fire", "illegal")):
        return "Public Safety"
    return "Other"


def prepare_unified_dataset(
    raw_dir: Path,
    processed_dir: Path,
    splits_dir: Path,
    annotations_dir: Path,
    bbmp_limit: int = 25000,
    nyc_limit: int = 15000,
    seed: int = 42,
) -> dict[str, Any]:
    """Load real BBMP + NYC 311 datasets, map top-level taxonomy, create incident-disjoint & free-form splits."""
    ensure_dir(processed_dir)
    ensure_dir(splits_dir)
    ensure_dir(annotations_dir)
    records = []
    freeform_records = []

    bbmp_path = raw_dir / "bbmp_citizen_grievances.parquet"
    if bbmp_path.exists():
        bbmp = pd.read_parquet(bbmp_path).dropna(subset=["Category", "Sub Category"]).copy()

        remarks_col = bbmp["Staff Remarks"].fillna("").astype(str)
        non_generic = bbmp[
            (~remarks_col.str.lower().str.startswith("1st assignment"))
            & (remarks_col.str.len() >= 30)
        ]
        if len(non_generic) > 0:
            ff_sample = non_generic.sample(n=min(1200, len(non_generic)), random_state=seed)
            for _, row in ff_sample.iterrows():
                rem, _ = anonymize_pii(str(row["Staff Remarks"]).strip())
                cat = map_top_level_category(str(row["Category"]))
                freeform_records.append(
                    {
                        "complaint_id": f"BBMP_FF_{row.get('Complaint ID', '')}",
                        "source": "BBMP_StaffRemarks",
                        "text": rem,
                        "category": cat,
                        "raw_category": str(row["Category"]),
                        "location": str(row.get("Ward Name", "") or ""),
                        "timestamp": str(row.get("Grievance Date", "")) if pd.notna(row.get("Grievance Date")) else None,
                    }
                )

        if len(bbmp) > bbmp_limit:
            bbmp = bbmp.sample(n=bbmp_limit, random_state=seed)
        for _, row in bbmp.iterrows():
            sub = str(row.get("Sub Category", "")).strip()
            ward = str(row.get("Ward Name", "") or "").strip()
            zone = str(row.get("Zone Name", "") or row.get("Zone", "") or "").strip()
            loc_str = f"{ward}, {zone}".strip(", ") if ward and ward.lower() != "nan" else zone
            text = f"{sub} near {loc_str}" if loc_str else sub
            cat = map_top_level_category(str(row.get("Category", "")))
            inc_group = f"BBMP::{sub.lower()}::{ward.lower()}"
            records.append(
                {
                    "complaint_id": f"BBMP_{row.get('Complaint ID', '')}",
                    "source": "BBMP",
                    "text": text,
                    "category": cat,
                    "raw_category": str(row.get("Category", "")),
                    "location": loc_str or None,
                    "timestamp": str(row.get("Grievance Date", "")) if pd.notna(row.get("Grievance Date")) else None,
                    "language": "en",
                    "incident_group": inc_group,
                }
            )

    nyc_path = raw_dir / "nyc_311_sample.csv"
    if nyc_path.exists():
        nyc = pd.read_csv(nyc_path, low_memory=False).dropna(subset=["complaint_type"]).copy()
        if len(nyc) > nyc_limit:
            nyc = nyc.sample(n=nyc_limit, random_state=seed)
        for _, row in nyc.iterrows():
            ctype = str(row.get("complaint_type", "")).strip()
            desc = str(row.get("descriptor", "") or "").strip()
            borough = str(row.get("borough", "") or "").strip()
            street = str(row.get("street_name", "") or "").strip()
            loc_str = f"{street}, {borough}".strip(", ") if street and street.lower() != "nan" else borough
            if loc_str.lower() in ("unspecified", "nan", ""):
                loc_str = ""
            core = desc if (desc and desc.lower() not in ("nan", "other", "n/a")) else ctype
            text = f"{core} at {loc_str}" if loc_str else core
            cat = map_top_level_category(ctype)
            inc_group = f"NYC::{core.lower()}::{borough.lower()}"
            records.append(
                {
                    "complaint_id": f"NYC311_{row.get('unique_key', '')}",
                    "source": "NYC311",
                    "text": text,
                    "category": cat,
                    "raw_category": ctype,
                    "location": loc_str or None,
                    "timestamp": str(row.get("created_date", "")) if pd.notna(row.get("created_date")) else None,
                    "language": "en",
                    "incident_group": inc_group,
                }
            )

    df = pd.DataFrame(records)
    df = df[df["text"].str.len() >= 5].reset_index(drop=True)

    pre = MultilingualPreprocessor(PreprocessingConfig(mode="classical"))
    df["model_text"] = [pre.process(t).model_input_text for t in df["text"]]
    df["detected_language"] = [pre.process(t).detected_language for t in df["text"]]
    df["text_group"] = df["text"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()

    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(gss1.split(df, df["category"], groups=df["incident_group"]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    temp_df = df.iloc[temp_idx].reset_index(drop=True)

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_idx, test_idx = next(gss2.split(temp_df, temp_df["category"], groups=temp_df["incident_group"]))
    val_df = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].reset_index(drop=True)

    df.to_parquet(processed_dir / "unified_grievances.parquet", index=False)
    train_df.to_parquet(splits_dir / "train.parquet", index=False)
    val_df.to_parquet(splits_dir / "val.parquet", index=False)
    test_df.to_parquet(splits_dir / "test.parquet", index=False)

    ff_df = pd.DataFrame()
    if freeform_records:
        ff_df = pd.DataFrame(freeform_records).drop_duplicates(subset=["text"]).reset_index(drop=True)
        ff_df["model_text"] = [pre.process(t).model_input_text for t in ff_df["text"]]
        ff_df.to_parquet(splits_dir / "freeform_test.parquet", index=False)

        ann_batch = ff_df[["complaint_id", "source", "text", "location", "timestamp"]].head(500).copy()
        ann_batch["human_category"] = ""
        ann_batch["human_urgency"] = ""
        ann_batch["human_entities"] = ""
        ann_batch["annotator_id"] = ""
        ann_batch.to_csv(annotations_dir / "human_annotation_queue_500.csv", index=False)

    return {
        "total_records": int(len(df)),
        "train_records": int(len(train_df)),
        "val_records": int(len(val_df)),
        "test_records": int(len(test_df)),
        "freeform_test_records": int(len(ff_df)),
        "unique_incident_groups": int(df["incident_group"].nunique()),
        "sources": df["source"].value_counts().to_dict(),
        "categories": df["category"].value_counts().to_dict(),
    }
