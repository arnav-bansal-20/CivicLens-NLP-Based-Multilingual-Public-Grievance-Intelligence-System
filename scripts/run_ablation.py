"""Run ablation studies for duplicate detection, urgency, multilingual processing, and uncertainty."""

from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.prepare import TAXONOMY_CATEGORIES
from src.duplicates.detector import HybridDuplicateDetector
from src.evaluation.metrics import compute_classification_metrics, compute_duplicate_metrics, compute_urgency_metrics
from src.preprocessing.pipeline import MultilingualPreprocessor, PreprocessingConfig
from src.uncertainty.calibration import TemperatureScaler, expected_calibration_error, risk_coverage_curve
from src.urgency.models import HybridUrgencyClassifier, KeywordUrgencyBaseline, URGENCY_TO_ID
from src.utils import ensure_dir, load_config, set_seed


def main() -> None:
    cfg = load_config()
    set_seed(cfg["project"]["seed"])
    ablation_dir = ensure_dir(PROJECT_ROOT / cfg["paths"]["ablation_dir"])
    splits_dir = PROJECT_ROOT / cfg["paths"]["splits_dir"]
    ann_path = PROJECT_ROOT / cfg["paths"]["annotations_dir"] / "multilingual_eval_benchmark.csv"

    df_ann = pd.read_csv(ann_path)
    train_df_full = pd.read_parquet(splits_dir / "train.parquet")
    val_df_full = pd.read_parquet(splits_dir / "val.parquet")
    train_df = train_df_full.head(8000)
    val_df = val_df_full.head(2000)
    cat_to_id = {c: i for i, c in enumerate(TAXONOMY_CATEGORIES)}

    # 1. Duplicate Detection Ablation on annotated multilingual pairs (including hard negatives)
    detector = HybridDuplicateDetector(use_semantic=True)
    pairs = []
    labels = []
    rows = df_ann.to_dict(orient="records")
    for r1, r2 in combinations(rows, 2):
        is_dup = 1 if r1["incident_id"] == r2["incident_id"] else 0
        # Keep all positives + same-category hard negatives + random negatives
        if is_dup == 1 or r1["category"] == r2["category"]:
            feats = detector.pairwise_features(
                r1["text"], r2["text"],
                cat_a=r1["category"], cat_b=r2["category"],
                loc_a=r1["incident_location"], loc_b=r2["incident_location"],
            )
            pairs.append(feats)
            labels.append(is_dup)

    y_dup = np.array(labels)
    dup_ablation = []
    configs = [
        ("Lexical only", lambda f: f["lexical"]),
        ("Semantic only", lambda f: f["semantic"]),
        ("Semantic + Location", lambda f: 0.6 * f["semantic"] + 0.4 * f["location"] * (0.4 if f["location_status"] == "location_mismatch" else 1.0)),
        ("Complete Hybrid (Semantic+Lexical+Cat+Loc+Time)", lambda f: detector.score_pair(f)),
    ]
    for label, fn in configs:
        scores = np.array([fn(f) for f in pairs])
        m = compute_duplicate_metrics(y_dup, scores, threshold=0.52)
        dup_ablation.append({"variant": label, **m})

    # 2. Urgency Prediction Ablation (balanced splits, identical to train_models.py)
    from src.urgency.models import build_balanced_urgency_splits
    (train_urg_txt, y_urg_tr), (val_urg_txt, y_urg_va) = build_balanced_urgency_splits(train_df_full, val_df_full, per_class_cap=500, seed=42)
    y_urg_eval = df_ann["urgency_level"].map(URGENCY_TO_ID).to_numpy()
    ann_texts = df_ann["text"].tolist()

    kw_m = compute_urgency_metrics(y_urg_eval, KeywordUrgencyBaseline().predict(ann_texts))
    vec_u = TfidfVectorizer(max_features=4000, ngram_range=(1, 2))
    clf_u = LogisticRegression(max_iter=500, class_weight="balanced", random_state=42).fit(vec_u.fit_transform(train_urg_txt), y_urg_tr)
    text_only_m = compute_urgency_metrics(y_urg_eval, clf_u.predict(vec_u.transform(ann_texts)))
    hyb_u = HybridUrgencyClassifier().fit(train_urg_txt, y_urg_tr)
    hyb_u.tune_thresholds(val_urg_txt, y_urg_va)
    hyb_m = compute_urgency_metrics(y_urg_eval, hyb_u.predict(ann_texts))

    urgency_ablation = [
        {"variant": "Keyword baseline", **kw_m},
        {"variant": "Text-only TF-IDF", **text_only_m},
        {"variant": "Ordinal Cost-Sensitive Hybrid (Val-Tuned)", **hyb_m},
    ]

    # 3. Multilingual Processing Ablation (Transliteration & Char n-grams on Hinglish/Hindi)
    y_tr = train_df["category"].map(cat_to_id).to_numpy()
    y_ann_cat = np.array([cat_to_id.get(c, cat_to_id["Other"]) for c in df_ann["category"]])
    hing_mask = df_ann["language"].isin(["hi", "hinglish"]).to_numpy()

    multi_ablation = []
    for label, use_translit, use_char in [
        ("Word TF-IDF (no transliteration)", False, False),
        ("Word TF-IDF + Transliteration", True, False),
        ("Word+Char TF-IDF (no transliteration)", False, True),
        ("Complete Multilingual (Word+Char+Transliteration)", True, True),
    ]:
        pre = MultilingualPreprocessor(PreprocessingConfig(mode="classical", transliterate_hinglish=use_translit))
        tr_proc = [pre.process(t).model_input_text for t in train_df["text"]]
        ev_proc = [pre.process(t).model_input_text for t in ann_texts]
        if use_char:
            v = FeatureUnion([("w", TfidfVectorizer(max_features=8000)), ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=8000))])
        else:
            v = TfidfVectorizer(max_features=8000)
        c = LogisticRegression(max_iter=500, class_weight="balanced", random_state=42).fit(v.fit_transform(tr_proc), y_tr)
        preds_all = c.predict(v.transform(ev_proc))
        m_all = compute_classification_metrics(y_ann_cat, preds_all, TAXONOMY_CATEGORIES)
        m_hing = compute_classification_metrics(y_ann_cat[hing_mask], preds_all[hing_mask], TAXONOMY_CATEGORIES)
        multi_ablation.append(
            {
                "variant": label,
                "all_langs_macro_f1": m_all["macro_f1"],
                "hindi_hinglish_macro_f1": m_hing["macro_f1"],
                "hindi_hinglish_acc": m_hing["accuracy"],
            }
        )

    # 4. Uncertainty Ablation
    bundle = joblib.load(PROJECT_ROOT / cfg["paths"]["models_dir"] / "best_classical_classifier.joblib")
    y_va = val_df["category"].map(cat_to_id).to_numpy()
    va_probs = bundle["classifier"].predict_proba(bundle["vectorizer"].transform(val_df["model_text"].fillna("")))
    cal_probs = bundle["scaler"].calibrate_probs(va_probs)
    uncal_ece = expected_calibration_error(va_probs, y_va)
    cal_ece = expected_calibration_error(cal_probs, y_va)
    rc = risk_coverage_curve(cal_probs, y_va, thresholds=[0.0, 0.55, 0.75])

    uncertainty_ablation = {
        "uncalibrated_ece": uncal_ece["ece"],
        "uncalibrated_brier": uncal_ece["brier_score"],
        "calibrated_ece": cal_ece["ece"],
        "calibrated_brier": cal_ece["brier_score"],
        "selective_rejection": rc,
    }

    out = {
        "duplicate_detection": dup_ablation,
        "urgency_prediction": urgency_ablation,
        "multilingual_processing": multi_ablation,
        "uncertainty_calibration": uncertainty_ablation,
    }
    with open(ablation_dir / "ablation_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Ablation studies complete:", json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
