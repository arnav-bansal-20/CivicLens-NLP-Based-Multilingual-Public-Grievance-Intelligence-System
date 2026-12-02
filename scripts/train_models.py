"""Train deep learning classifiers, COMI-LINGUA CRF NER, ordinal cost-sensitive urgency model, and OOD detector."""

from __future__ import annotations

import argparse
import ast
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn_crfsuite
import torch
from sklearn.utils.class_weight import compute_class_weight
from sklearn_crfsuite import metrics as crf_metrics

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.classification.neural import (
    BiLSTMAttentionClassifier,
    LSTMClassifier,
    TextCNN,
    Vocab,
    predict_neural_logits,
    train_neural_classifier,
)
from src.data.prepare import TAXONOMY_CATEGORIES
from src.evaluation.metrics import compute_classification_metrics, compute_urgency_metrics
from src.ner.extractor import CivicNERExtractor, sent_to_crf_features
from src.uncertainty.calibration import TemperatureScaler, expected_calibration_error
from src.uncertainty.ood import TfidfCentroidOOD
from src.urgency.models import (
    HybridUrgencyClassifier,
    KeywordUrgencyBaseline,
    URGENCY_TO_ID,
    weak_urgency_label,
)
from src.utils import ensure_dir, get_device, load_config, set_seed


def parse_comi_ner_csv(csv_path: Path, max_sentences: int = 3000) -> tuple[list[list[str]], list[list[str]]]:
    """Parse COMI-LINGUA NER CSV (`Annotated by: Annotator 1` list-of-dicts) into tokens and BIO tags."""
    df = pd.read_csv(csv_path)
    if len(df) > max_sentences:
        df = df.head(max_sentences)
    sents_tokens: list[list[str]] = []
    sents_tags: list[list[str]] = []

    ann_col = "Annotated by: Annotator 1" if "Annotated by: Annotator 1" in df.columns else df.columns[-1]
    for raw_ann in df[ann_col].dropna():
        try:
            items = ast.literal_eval(str(raw_ann))
            if not isinstance(items, list) or not items:
                continue
            toks: list[str] = []
            tags: list[str] = []
            prev_ent = "O"
            for item in items:
                w = str(item.get("word", "")).strip()
                ent = str(item.get("entity", "X")).strip().upper()
                if not w:
                    continue
                if ent in ("X", "O", "", "NONE"):
                    tag = "O"
                    prev_ent = "O"
                else:
                    # Normalize rare/noisy tags to standard general-purpose NER labels
                    if ent not in ("PERSON", "LOCATION", "ORGANIZATION", "DATE", "TIME", "NUMBER"):
                        ent = "MISC"
                    prefix = "I-" if prev_ent == ent else "B-"
                    tag = f"{prefix}{ent}"
                    prev_ent = ent
                toks.append(w)
                tags.append(tag)
            if toks:
                sents_tokens.append(toks)
                sents_tags.append(tags)
        except Exception:
            continue
    return sents_tokens, sents_tags


def evaluate_civic_ner_on_benchmark(ner: CivicNERExtractor, df_ann: pd.DataFrame) -> dict[str, float]:
    """Evaluate civic-specific NER (Rules + Gazetteers) against gold entities in multilingual_eval_benchmark.csv."""
    tp = fp = fn = 0
    for _, row in df_ann.iterrows():
        gold_raw = json.loads(row["entities_json"])
        gold_set = {(g["text"].strip().lower(), g["label"].strip().upper()) for g in gold_raw}
        preds = ner.extract(str(row["text"]))
        # Restrict to civic entity types annotated in benchmark
        pred_set = {(p["text"].strip().lower(), p["label"].strip().upper()) for p in preds if p["source"] != "crf"}
        tp += len(gold_set & pred_set)
        fp += len(pred_set - gold_set)
        fn += len(gold_set - pred_set)
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = (2 * p * r) / max(p + r, 1e-8)
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dev", "full"], default="full")
    args = parser.parse_args()

    cfg = load_config()
    set_seed(cfg["project"]["seed"])
    device = get_device(cfg["hardware"]["prefer_device"])
    print(f"[CivicLens] Running train_models.py in '{args.mode}' mode on device: {device}")

    t_cfg = cfg["training"][args.mode]
    splits_dir = PROJECT_ROOT / cfg["paths"]["splits_dir"]
    raw_dir = PROJECT_ROOT / cfg["paths"]["raw_dir"]
    models_dir = ensure_dir(PROJECT_ROOT / cfg["paths"]["models_dir"])
    metrics_dir = ensure_dir(PROJECT_ROOT / cfg["paths"]["metrics_dir"])

    train_df = pd.read_parquet(splits_dir / "train.parquet")
    val_df = pd.read_parquet(splits_dir / "val.parquet")
    test_df = pd.read_parquet(splits_dir / "test.parquet")
    ff_path = splits_dir / "freeform_test.parquet"
    ff_df = pd.read_parquet(ff_path) if ff_path.exists() else None

    if len(train_df) > t_cfg["max_samples"]:
        train_df = train_df.sample(n=t_cfg["max_samples"], random_state=cfg["project"]["seed"]).reset_index(drop=True)

    cat_to_id = {c: i for i, c in enumerate(TAXONOMY_CATEGORIES)}
    y_train = train_df["category"].map(cat_to_id).to_numpy()
    y_val = val_df["category"].map(cat_to_id).to_numpy()
    y_test = test_df["category"].map(cat_to_id).to_numpy()

    X_tr_txt = train_df["model_text"].fillna("").tolist()
    X_va_txt = val_df["model_text"].fillna("").tolist()
    X_te_txt = test_df["model_text"].fillna("").tolist()

    vocab = Vocab(max_size=18000, min_freq=2).fit(X_tr_txt)
    X_tr_ids = vocab.batch_encode(X_tr_txt, max_len=48)
    X_va_ids = vocab.batch_encode(X_va_txt, max_len=48)
    X_te_ids = vocab.batch_encode(X_te_txt, max_len=48)

    classes = np.unique(y_train)
    cw_vals = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weights = np.ones(len(TAXONOMY_CATEGORIES), dtype=np.float32)
    for c_idx, w in zip(classes, cw_vals):
        class_weights[c_idx] = float(w)

    neural_specs = [
        ("TextCNN", TextCNN(len(vocab), t_cfg["embed_dim"], len(TAXONOMY_CATEGORIES))),
        ("LSTM", LSTMClassifier(len(vocab), t_cfg["embed_dim"], t_cfg["hidden_dim"], len(TAXONOMY_CATEGORIES), bidirectional=False)),
        ("BiLSTM", LSTMClassifier(len(vocab), t_cfg["embed_dim"], t_cfg["hidden_dim"], len(TAXONOMY_CATEGORIES), bidirectional=True)),
        ("BiLSTM+Attention", BiLSTMAttentionClassifier(len(vocab), t_cfg["embed_dim"], t_cfg["hidden_dim"], len(TAXONOMY_CATEGORIES))),
    ]

    neural_results = []
    best_val_f1 = -1.0
    best_model_name = ""
    best_model_obj = None
    best_val_logits = None
    best_test_logits = None

    for name, model in neural_specs:
        print(f"[Neural] Training {name}...")
        t0 = time.perf_counter()
        history = train_neural_classifier(
            model,
            X_tr_ids,
            y_train,
            X_va_ids,
            y_val,
            device=device,
            epochs=t_cfg["epochs"],
            batch_size=t_cfg["batch_size"],
            lr=t_cfg["lr"],
            class_weights=class_weights,
        )
        train_sec = time.perf_counter() - t0

        t_inf0 = time.perf_counter()
        val_logits = predict_neural_logits(model, X_va_ids, device)
        test_logits = predict_neural_logits(model, X_te_ids, device)
        inf_ms = ((time.perf_counter() - t_inf0) / max(len(X_va_ids) + len(X_te_ids), 1)) * 1000.0

        val_m = compute_classification_metrics(y_val, val_logits.argmax(axis=1), TAXONOMY_CATEGORIES)
        test_m = compute_classification_metrics(y_test, test_logits.argmax(axis=1), TAXONOMY_CATEGORIES)

        ff_acc = None
        if ff_df is not None and not ff_df.empty:
            X_ff_ids = vocab.batch_encode(ff_df["model_text"].fillna("").tolist(), max_len=48)
            ff_logits = predict_neural_logits(model, X_ff_ids, device)
            y_ff = ff_df["category"].map(cat_to_id).to_numpy()
            ff_acc = round(float((ff_logits.argmax(axis=1) == y_ff).mean()), 4)

        neural_results.append(
            {
                "model": name,
                "mode": args.mode,
                "device": str(device),
                "val_accuracy": val_m["accuracy"],
                "val_macro_f1": val_m["macro_f1"],
                "test_accuracy": test_m["accuracy"],
                "test_macro_f1": test_m["macro_f1"],
                "test_weighted_f1": test_m["weighted_f1"],
                "freeform_staff_remarks_acc": ff_acc,
                "train_time_sec": round(train_sec, 2),
                "inference_ms_per_sample": round(inf_ms, 4),
                "history": history,
                "test_confusion_matrix": test_m["confusion_matrix"],
                "per_class": test_m["per_class"],
            }
        )
        print(f"  -> {name} | Val F1: {val_m['macro_f1']} | Test F1: {test_m['macro_f1']} | Acc: {test_m['accuracy']} | FreeForm Acc: {ff_acc}")
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_model_name = name
            best_model_obj = model
            best_val_logits = val_logits
            best_test_logits = test_logits

    if best_model_obj is not None and best_val_logits is not None and best_test_logits is not None:
        scaler = TemperatureScaler()
        opt_t = scaler.fit(best_val_logits, y_val)
        uncal_probs = torch.softmax(torch.tensor(best_test_logits), dim=1).numpy()
        cal_probs = scaler.calibrate_probs(best_test_logits, is_logits=True)
        torch.save(
            {
                "model_name": best_model_name,
                "state_dict": best_model_obj.cpu().state_dict(),
                "vocab_stoi": vocab.stoi,
                "vocab_itos": vocab.itos,
                "categories": TAXONOMY_CATEGORIES,
                "embed_dim": t_cfg["embed_dim"],
                "hidden_dim": t_cfg["hidden_dim"],
                "temperature": opt_t,
            },
            models_dir / "best_neural_classifier.pt",
        )
        cal_summary = {
            "temperature": round(opt_t, 4),
            "uncalibrated": expected_calibration_error(uncal_probs, y_test),
            "calibrated": expected_calibration_error(cal_probs, y_test),
        }
    else:
        cal_summary = {}

    with open(metrics_dir / "neural_models.json", "w", encoding="utf-8") as f:
        json.dump(
            {"selected_by_val_macro_f1": best_model_name, "mode": args.mode, "calibration": cal_summary, "models": neural_results},
            f,
            indent=2,
        )

    # 2. Fit & save word-level OOD detector for the deployed classical classifier
    cls_bundle_path = models_dir / "best_classical_classifier.joblib"
    if cls_bundle_path.exists():
        cls_bundle = joblib.load(cls_bundle_path)
        ood = TfidfCentroidOOD(percentile=99.0).fit(X_tr_txt, y_train, X_va_txt)
        cls_bundle["ood_detector"] = ood
        joblib.dump(cls_bundle, cls_bundle_path)
        print(f"[OOD] Fitted TfidfCentroidOOD (99th percentile val threshold = {ood.threshold:.4f})")

    # 3. Context-Aware Ordinal Cost-Sensitive Urgency Classifier (balanced splits)
    from src.urgency.models import build_balanced_urgency_splits
    ann_path = PROJECT_ROOT / cfg["paths"]["annotations_dir"] / "multilingual_eval_benchmark.csv"
    df_ann = pd.read_csv(ann_path)
    (urg_train_texts, urg_train_y), (urg_val_texts, urg_val_y) = build_balanced_urgency_splits(train_df, val_df, per_class_cap=500, seed=42)

    hybrid_urg = HybridUrgencyClassifier().fit(urg_train_texts, urg_train_y)
    tuned_th = hybrid_urg.tune_thresholds(urg_val_texts, urg_val_y)
    joblib.dump(hybrid_urg, models_dir / "hybrid_urgency_classifier.joblib")

    y_ann_true = df_ann["urgency_level"].map(URGENCY_TO_ID).to_numpy()
    ann_texts = df_ann["text"].tolist()
    kw_preds = KeywordUrgencyBaseline().predict(ann_texts)
    hyb_preds = hybrid_urg.predict(ann_texts)
    urg_eval = {
        "keyword_baseline": compute_urgency_metrics(y_ann_true, kw_preds),
        "hybrid_context_aware": compute_urgency_metrics(y_ann_true, hyb_preds),
        "tuned_thresholds": tuned_th,
        "eval_samples": int(len(df_ann)),
    }
    with open(metrics_dir / "urgency_eval.json", "w", encoding="utf-8") as f:
        json.dump(urg_eval, f, indent=2)
    print("Urgency evaluation (ordinal + cost-sensitive + val-tuned):", urg_eval)

    # 4. COMI-LINGUA CRF NER + Civic Rule/Gazetteer NER Evaluation
    ner_tr_path = raw_dir / "comi_ner_train.csv"
    ner_te_path = raw_dir / "comi_ner_test.csv"
    crf_metrics_out = {}
    if ner_tr_path.exists() and ner_te_path.exists():
        print("[NER] Training BIO-CRF on COMI-LINGUA...")
        tr_toks, tr_tags = parse_comi_ner_csv(ner_tr_path, max_sentences=2000 if args.mode == "dev" else 4000)
        te_toks, te_tags = parse_comi_ner_csv(ner_te_path, max_sentences=800)
        if tr_toks and te_toks:
            X_ner_tr = [sent_to_crf_features(s) for s in tr_toks]
            X_ner_te = [sent_to_crf_features(s) for s in te_toks]
            crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.1, c2=0.1, max_iterations=50, all_possible_transitions=False)
            crf.fit(X_ner_tr, tr_tags)
            preds_ner = crf.predict(X_ner_te)
            labels_no_o = [l for l in crf.classes_ if l != "O"]
            f1_ner = float(crf_metrics.flat_f1_score(te_tags, preds_ner, average="weighted", labels=labels_no_o, zero_division=0))
            p_ner = float(crf_metrics.flat_precision_score(te_tags, preds_ner, average="weighted", labels=labels_no_o, zero_division=0))
            r_ner = float(crf_metrics.flat_recall_score(te_tags, preds_ner, average="weighted", labels=labels_no_o, zero_division=0))
            joblib.dump(crf, models_dir / "comi_crf_ner.joblib")
            crf_metrics_out = {
                "domain": "COMI-LINGUA General Code-Mixed NER (PERSON, LOCATION, ORGANIZATION, MISC)",
                "train_sentences": len(tr_toks),
                "test_sentences": len(te_toks),
                "precision": round(p_ner, 4),
                "recall": round(r_ner, 4),
                "f1": round(f1_ner, 4),
            }
            print(f"  -> COMI-LINGUA CRF NER: P={p_ner:.4f}, R={r_ner:.4f}, F1={f1_ner:.4f}")

    civic_ner = CivicNERExtractor(crf_model_path=models_dir / "comi_crf_ner.joblib")
    civic_ner_metrics = evaluate_civic_ner_on_benchmark(civic_ner, df_ann)
    print("  -> Civic Rule+Gazetteer NER on Benchmark:", civic_ner_metrics)

    with open(metrics_dir / "ner_eval.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "general_purpose_crf": crf_metrics_out,
                "civic_rule_gazetteer": civic_ner_metrics,
                # Keep top-level keys for backwards compatibility with UI
                "train_sentences": crf_metrics_out.get("train_sentences", 0),
                "test_sentences": crf_metrics_out.get("test_sentences", 0),
                "precision": crf_metrics_out.get("precision", 0.0),
                "recall": crf_metrics_out.get("recall", 0.0),
                "f1": crf_metrics_out.get("f1", 0.0),
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
