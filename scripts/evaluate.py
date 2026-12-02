"""Comprehensive held-out evaluation across English, Hindi, Hinglish, and emerging-issue clustering."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.clustering.discovery import run_topic_and_cluster_discovery
from src.data.prepare import TAXONOMY_CATEGORIES
from src.evaluation.metrics import compute_classification_metrics
from src.preprocessing.pipeline import MultilingualPreprocessor, PreprocessingConfig
from src.uncertainty.calibration import risk_coverage_curve
from src.utils import ensure_dir, load_config


def main() -> None:
    cfg = load_config()
    models_dir = PROJECT_ROOT / cfg["paths"]["models_dir"]
    metrics_dir = ensure_dir(PROJECT_ROOT / cfg["paths"]["metrics_dir"])
    splits_dir = PROJECT_ROOT / cfg["paths"]["splits_dir"]
    ann_path = PROJECT_ROOT / cfg["paths"]["annotations_dir"] / "multilingual_eval_benchmark.csv"

    bundle = joblib.load(models_dir / "best_classical_classifier.joblib")
    vec = bundle["vectorizer"]
    clf = bundle["classifier"]
    scaler = bundle["scaler"]

    test_df = pd.read_parquet(splits_dir / "test.parquet")
    cat_to_id = {c: i for i, c in enumerate(TAXONOMY_CATEGORIES)}
    y_test = test_df["category"].map(cat_to_id).to_numpy()
    test_probs = scaler.calibrate_probs(clf.predict_proba(vec.transform(test_df["model_text"].fillna(""))))
    rc_curve = risk_coverage_curve(test_probs, y_test)

    # Language-specific evaluation on independent multilingual benchmark (en, hi, hinglish)
    df_ann = pd.read_csv(ann_path)
    pre = MultilingualPreprocessor(PreprocessingConfig(mode="classical"))
    lang_results = {}
    for lang in ("en", "hi", "hinglish"):
        sub = df_ann[df_ann["language"] == lang]
        if sub.empty:
            continue
        texts = [pre.process(t).model_input_text for t in sub["text"].tolist()]
        y_true = np.array([cat_to_id.get(c, cat_to_id["Other"]) for c in sub["category"].tolist()])
        preds = clf.predict(vec.transform(texts))
        m = compute_classification_metrics(y_true, preds, TAXONOMY_CATEGORIES)
        lang_results[lang] = {"samples": int(len(sub)), "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}

    # Free-form BBMP Staff Remarks held-out evaluation (withholding Sub Category completely)
    ff_path = splits_dir / "freeform_test.parquet"
    freeform_eval = {}
    if ff_path.exists():
        ff_df = pd.read_parquet(ff_path)
        y_ff = ff_df["category"].map(cat_to_id).to_numpy()
        ff_preds = clf.predict(vec.transform(ff_df["model_text"].fillna("")))
        ff_m = compute_classification_metrics(y_ff, ff_preds, TAXONOMY_CATEGORIES)
        freeform_eval = {"samples": int(len(ff_df)), "accuracy": ff_m["accuracy"], "macro_f1": ff_m["macro_f1"]}

    # Emerging issue clustering on a 4,000-sample subset of processed complaints
    full_df = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["processed_dir"] / "unified_grievances.parquet")
    sample_df = full_df.sample(min(4000, len(full_df)), random_state=42)
    topics_res = run_topic_and_cluster_discovery(
        texts=sample_df["text"].tolist(),
        timestamps=sample_df["timestamp"].tolist(),
        locations=sample_df["location"].tolist(),
        n_topics=8,
    )
    with open(metrics_dir / "topics_discovery.json", "w", encoding="utf-8") as f:
        json.dump(topics_res, f, indent=2, ensure_ascii=False)

    eval_out = {
        "risk_coverage_curve": rc_curve,
        "freeform_staff_remarks_eval": freeform_eval,
        "multilingual_benchmark_by_language": lang_results,
        "clustering_comparison": topics_res["comparison"],
    }
    with open(metrics_dir / "full_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(eval_out, f, indent=2)
    print("Evaluation complete:", json.dumps(eval_out, indent=2))


if __name__ == "__main__":
    main()
