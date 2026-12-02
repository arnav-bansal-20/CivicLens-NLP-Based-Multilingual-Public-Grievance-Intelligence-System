"""Train and evaluate classical ML baselines (BoW, TF-IDF word/char, Word2Vec, FastText) on validation & test."""

from __future__ import annotations

import json
import sys
import time
import tracemalloc
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.classification.embeddings import FastTextSubwordVectorizer, ScratchWord2Vec
from src.data.prepare import TAXONOMY_CATEGORIES
from src.evaluation.metrics import compute_classification_metrics
from src.uncertainty.calibration import TemperatureScaler, expected_calibration_error
from src.utils import ensure_dir, load_config, set_seed


def measure_model(name: str, feat_name: str, vectorizer, clf, X_train_text, y_train, X_val_text, y_val, X_test_text, y_test, class_names, dense_vec=False):
    tracemalloc.start()
    t0 = time.perf_counter()
    if dense_vec:
        X_tr = vectorizer.fit(X_train_text).transform(X_train_text) if hasattr(vectorizer, "fit") else vectorizer.transform(X_train_text)
        X_va = vectorizer.transform(X_val_text)
        X_te = vectorizer.transform(X_test_text)
    else:
        X_tr = vectorizer.fit_transform(X_train_text)
        X_va = vectorizer.transform(X_val_text)
        X_te = vectorizer.transform(X_test_text)

    clf.fit(X_tr, y_train)
    train_time = time.perf_counter() - t0
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    t_inf0 = time.perf_counter()
    val_preds = clf.predict(X_va)
    test_preds = clf.predict(X_te)
    inf_ms = ((time.perf_counter() - t_inf0) / max(len(X_val_text) + len(X_test_text), 1)) * 1000.0

    val_metrics = compute_classification_metrics(y_val, val_preds, class_names)
    test_metrics = compute_classification_metrics(y_test, test_preds, class_names)

    return {
        "model": name,
        "features": feat_name,
        "val_accuracy": val_metrics["accuracy"],
        "val_macro_f1": val_metrics["macro_f1"],
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_weighted_f1": test_metrics["weighted_f1"],
        "train_time_sec": round(train_time, 3),
        "inference_ms_per_sample": round(inf_ms, 4),
        "peak_memory_mb": round(peak_mem / (1024 * 1024), 2),
        "test_confusion_matrix": test_metrics["confusion_matrix"],
        "per_class_f1": {k: v["f1"] for k, v in test_metrics["per_class"].items()},
    }, clf, vectorizer


def main() -> None:
    cfg = load_config()
    set_seed(cfg["project"]["seed"])
    splits_dir = PROJECT_ROOT / cfg["paths"]["splits_dir"]
    models_dir = ensure_dir(PROJECT_ROOT / cfg["paths"]["models_dir"])
    metrics_dir = ensure_dir(PROJECT_ROOT / cfg["paths"]["metrics_dir"])

    train_df = pd.read_parquet(splits_dir / "train.parquet")
    val_df = pd.read_parquet(splits_dir / "val.parquet")
    test_df = pd.read_parquet(splits_dir / "test.parquet")

    # Include disjoint curated natural-language civic training paraphrases (never from test/eval)
    curated_tr_path = PROJECT_ROOT / cfg["paths"]["annotations_dir"] / "curated_train_civic.csv"
    if curated_tr_path.exists():
        from src.preprocessing.pipeline import MultilingualPreprocessor, PreprocessingConfig
        pre_tr = MultilingualPreprocessor(PreprocessingConfig(mode="classical"))
        c_df = pd.read_csv(curated_tr_path)
        c_df["model_text"] = [pre_tr.process(t).model_input_text for t in c_df["text"]]
        # Repeat modest weight so natural-language paraphrases are represented alongside 28K templates
        c_rep = pd.concat([c_df[["text", "model_text", "category"]]] * 25, ignore_index=True)
        train_df = pd.concat([train_df, c_rep], ignore_index=True)

    cat_to_id = {c: i for i, c in enumerate(TAXONOMY_CATEGORIES)}
    y_train = train_df["category"].map(cat_to_id).to_numpy()
    y_val = val_df["category"].map(cat_to_id).to_numpy()
    y_test = test_df["category"].map(cat_to_id).to_numpy()

    X_tr_txt = train_df["model_text"].fillna("").tolist()
    X_va_txt = val_df["model_text"].fillna("").tolist()
    X_te_txt = test_df["model_text"].fillna("").tolist()

    experiments = [
        ("MultinomialNB", "BoW", CountVectorizer(max_features=12000, ngram_range=(1, 2)), MultinomialNB(alpha=0.5), False),
        ("MultinomialNB", "Word TF-IDF", TfidfVectorizer(max_features=12000, ngram_range=(1, 2), sublinear_tf=True), MultinomialNB(alpha=0.3), False),
        ("LogisticRegression", "Word TF-IDF", TfidfVectorizer(max_features=12000, ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(max_iter=600, C=1.5, class_weight="balanced", random_state=42), False),
        ("LogisticRegression", "Char TF-IDF", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=12000, sublinear_tf=True), LogisticRegression(max_iter=600, C=2.0, class_weight="balanced", random_state=42), False),
        (
            "LogisticRegression",
            "Word+Char TF-IDF",
            FeatureUnion([
                ("word", TfidfVectorizer(max_features=12000, ngram_range=(1, 2), sublinear_tf=True)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=12000, sublinear_tf=True)),
            ]),
            LogisticRegression(max_iter=600, C=3.0, class_weight="balanced", random_state=42),
            False,
        ),
        (
            "LinearSVC (Calibrated)",
            "Word+Char TF-IDF",
            FeatureUnion([
                ("word", TfidfVectorizer(max_features=12000, ngram_range=(1, 2), sublinear_tf=True)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=12000, sublinear_tf=True)),
            ]),
            CalibratedClassifierCV(LinearSVC(C=1.5, class_weight="balanced", random_state=42), cv=3),
            False,
        ),
        (
            "RandomForest",
            "Word TF-IDF",
            TfidfVectorizer(max_features=4000, ngram_range=(1, 2)),
            RandomForestClassifier(n_estimators=100, max_depth=25, n_jobs=-1, random_state=42, class_weight="balanced"),
            False,
        ),
        (
            "LogisticRegression",
            "ScratchWord2Vec",
            ScratchWord2Vec(vector_size=64, epochs=3, seed=42),
            LogisticRegression(max_iter=500, C=2.0, class_weight="balanced", random_state=42),
            True,
        ),
        (
            "LogisticRegression",
            "FastTextSubword",
            FastTextSubwordVectorizer(dim=128),
            LogisticRegression(max_iter=500, C=2.0, class_weight="balanced", random_state=42),
            True,
        ),
    ]

    results = []
    best_val_f1 = -1.0
    best_bundle = None
    best_name = ""

    for name, feat, vec, clf, is_dense in experiments:
        print(f"[Training] {name} ({feat})...")
        res, fitted_clf, fitted_vec = measure_model(
            name, feat, vec, clf, X_tr_txt, y_train, X_va_txt, y_val, X_te_txt, y_test, TAXONOMY_CATEGORIES, dense_vec=is_dense
        )
        results.append(res)
        print(f"  -> Val Macro F1: {res['val_macro_f1']} | Test Macro F1: {res['test_macro_f1']} | Acc: {res['test_accuracy']}")
        if res["val_macro_f1"] > best_val_f1:
            best_val_f1 = res["val_macro_f1"]
            best_bundle = (fitted_vec, fitted_clf, res)
            best_name = f"{name} ({feat})"

    # Save best classical model + fit Temperature Scaler on validation probabilities
    assert best_bundle is not None
    best_vec, best_clf, best_res = best_bundle
    val_probs = best_clf.predict_proba(best_vec.transform(X_va_txt))
    test_probs = best_clf.predict_proba(best_vec.transform(X_te_txt))

    scaler = TemperatureScaler()
    opt_temp = scaler.fit(np.log(np.clip(val_probs, 1e-12, 1.0)), y_val)
    cal_test_probs = scaler.calibrate_probs(test_probs, is_logits=False)

    uncal_ece = expected_calibration_error(test_probs, y_test)
    cal_ece = expected_calibration_error(cal_test_probs, y_test)

    joblib.dump({"vectorizer": best_vec, "classifier": best_clf, "scaler": scaler, "categories": TAXONOMY_CATEGORIES, "model_name": best_name}, models_dir / "best_classical_classifier.joblib")
    # Also save Word+Char LogisticRegression specifically for exact linear explainability
    lr_wc = next((r for r in results if r["model"] == "LogisticRegression" and r["features"] == "Word+Char TF-IDF"), None)
    if lr_wc:
        vec_lr = FeatureUnion([
            ("word", TfidfVectorizer(max_features=10000, ngram_range=(1, 2), sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=10000, sublinear_tf=True)),
        ])
        X_tr_lr = vec_lr.fit_transform(X_tr_txt)
        clf_lr = LogisticRegression(max_iter=600, C=2.5, class_weight="balanced", random_state=42).fit(X_tr_lr, y_train)
        joblib.dump({"vectorizer": vec_lr, "classifier": clf_lr, "categories": TAXONOMY_CATEGORIES}, models_dir / "explainable_linear_classifier.joblib")

    with open(metrics_dir / "classical_baselines.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "selected_by_val_macro_f1": best_name,
                "calibration": {"temperature": round(opt_temp, 4), "uncalibrated": uncal_ece, "calibrated": cal_ece},
                "models": results,
            },
            f,
            indent=2,
        )
    print(f"Best classical model (selected on val): {best_name} | Calibrated ECE: {cal_ece['ece']} (was {uncal_ece['ece']})")


if __name__ == "__main__":
    main()
