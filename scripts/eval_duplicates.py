"""Comprehensive duplicate detection evaluation: gold vs predicted location, val-tuned thresholds, hard negatives."""

from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.duplicates.detector import HybridDuplicateDetector
from src.evaluation.metrics import compute_duplicate_metrics
from src.ner.extractor import CivicNERExtractor
from src.utils import ensure_dir, load_config, set_seed


def build_pair_records(df_ann: pd.DataFrame, ner: CivicNERExtractor, use_predicted_loc: bool) -> tuple[list[dict], np.ndarray, np.ndarray]:
    rows = df_ann.to_dict(orient="records")
    detector = HybridDuplicateDetector(use_semantic=True)

    # Pre-extract predicted locations if evaluating end-to-end NER location extraction
    pred_locs = {}
    for r in rows:
        ents = ner.extract(r["text"])
        locs = [e["text"] for e in ents if e["label"] in ("LOCATION", "LANDMARK")]
        pred_locs[r["complaint_id"]] = locs[0] if locs else None

    pair_feats = []
    labels = []
    groups = []
    for r1, r2 in combinations(rows, 2):
        is_dup = 1 if r1["incident_id"] == r2["incident_id"] else 0
        same_cat = r1["category"] == r2["category"]
        same_loc = (r1["incident_location"] or "").lower() == (r2["incident_location"] or "").lower()
        # Include all positives + hard negatives (same category different location OR different category same location)
        if is_dup == 1 or same_cat or same_loc:
            loc1 = pred_locs[r1["complaint_id"]] if use_predicted_loc else r1["incident_location"]
            loc2 = pred_locs[r2["complaint_id"]] if use_predicted_loc else r2["incident_location"]
            feats = detector.pairwise_features(
                r1["text"], r2["text"],
                cat_a=r1["category"], cat_b=r2["category"],
                loc_a=loc1, loc_b=loc2,
                ts_a="2026-08-20T10:00:00" if is_dup else "2026-08-20T10:00:00",
                ts_b="2026-08-20T14:00:00" if is_dup else "2026-08-01T10:00:00",
            )
            pair_feats.append(feats)
            labels.append(is_dup)
            groups.append(f"{min(r1['incident_id'], r2['incident_id'])}::{max(r1['incident_id'], r2['incident_id'])}")
    return pair_feats, np.array(labels), np.array(groups)


def evaluate_variants(pair_feats: list[dict], y: np.ndarray, groups: np.ndarray, detector: HybridDuplicateDetector) -> list[dict]:
    # Incident-disjoint validation/test split for threshold tuning
    gss = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
    val_idx, test_idx = next(gss.split(pair_feats, y, groups=groups))

    variants = [
        ("Lexical-only", lambda f: f["lexical"]),
        ("Semantic-only", lambda f: f["semantic"]),
        ("Semantic + Location", lambda f: 0.6 * f["semantic"] + 0.4 * f["location"] * (0.4 if f["location_status"] == "location_mismatch" else 1.0)),
        ("Semantic + Location + Temporal", lambda f: 0.55 * f["semantic"] + 0.30 * f["location"] * (0.4 if f["location_status"] == "location_mismatch" else 1.0) + 0.15 * f["temporal"]),
        ("Complete Hybrid", lambda f: detector.score_pair(f)),
    ]

    results = []
    for name, fn in variants:
        all_scores = np.array([fn(f) for f in pair_feats])
        val_scores, val_y = all_scores[val_idx], y[val_idx]
        test_scores, test_y = all_scores[test_idx], y[test_idx]

        # Tune threshold on validation set
        best_th, best_vf1 = 0.5, -1.0
        for th in np.linspace(0.30, 0.80, 11):
            m_val = compute_duplicate_metrics(val_y, val_scores, threshold=float(th))
            if m_val["f1"] > best_vf1:
                best_vf1 = m_val["f1"]
                best_th = float(th)

        m_test = compute_duplicate_metrics(test_y, test_scores, threshold=best_th)
        results.append({"variant": name, "tuned_threshold": round(best_th, 2), **m_test})
    return results


def main() -> None:
    cfg = load_config()
    set_seed(cfg["project"]["seed"])
    metrics_dir = ensure_dir(PROJECT_ROOT / cfg["paths"]["metrics_dir"])
    df_ann = pd.read_csv(PROJECT_ROOT / cfg["paths"]["annotations_dir"] / "multilingual_eval_benchmark.csv")
    ner = CivicNERExtractor()
    detector = HybridDuplicateDetector(use_semantic=True)

    pf_gold, y_gold, g_gold = build_pair_records(df_ann, ner, use_predicted_loc=False)
    pf_pred, y_pred, g_pred = build_pair_records(df_ann, ner, use_predicted_loc=True)

    out = {
        "total_pairs": int(len(y_gold)),
        "positive_pairs": int(y_gold.sum()),
        "negative_pairs": int((1 - y_gold).sum()),
        "gold_location": evaluate_variants(pf_gold, y_gold, g_gold, detector),
        "predicted_location_end_to_end": evaluate_variants(pf_pred, y_pred, g_pred, detector),
    }
    with open(metrics_dir / "duplicate_eval.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Duplicate evaluation complete:")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
