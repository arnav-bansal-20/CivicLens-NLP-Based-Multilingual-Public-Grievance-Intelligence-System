"""Robustness stress-testing across noisy, code-mixed, negated, OOD, and hard-negative inputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.duplicates.detector import HybridDuplicateDetector
from src.preprocessing.pipeline import MultilingualPreprocessor, PreprocessingConfig
from src.uncertainty.calibration import evaluate_human_review_decision
from src.utils import ensure_dir, load_config


ROBUSTNESS_CASES = [
    {"id": "ROB_01", "type": "spelling_mistakes", "text": "Electrcity stretlight not wrking nr scool gate", "expected_category": "Electricity"},
    {"id": "ROB_02", "type": "repeated_chars", "text": "Paaaani pipeline leeking badlyyyy in Indiranagar", "expected_category": "Water Supply"},
    {"id": "ROB_03", "type": "hinglish", "text": "Koramangala me 4 din se kachra nahi utha hai", "expected_category": "Sanitation & Waste"},
    {"id": "ROB_04", "type": "hindi_devanagari", "text": "गांधी नगर में पानी की पाइपलाइन लीक हो रही है", "expected_category": "Water Supply"},
    {"id": "ROB_05", "type": "negation_urgency", "text": "There is no fire anymore in the transformer box, only repair needed", "expected_not_urgency": "Critical"},
    {"id": "ROB_06", "type": "very_short", "text": "Pothole", "expected_category": "Roads & Infrastructure"},
    {"id": "ROB_07", "type": "ood_unseen", "text": "Need passport renewal appointment and visa stamping guidance", "expect_review": True},
    {"id": "ROB_08", "type": "critical_safety", "text": "Exposed live electrical wire fallen near Primary School children", "expected_urgency": "Critical", "expect_review": True},
    {"id": "ROB_09", "type": "ood_unseen_finance", "text": "Credit card billing dispute and international forex markup refund", "expect_review": True},
]


def main() -> None:
    cfg = load_config()
    metrics_dir = ensure_dir(PROJECT_ROOT / cfg["paths"]["metrics_dir"])
    models_dir = PROJECT_ROOT / cfg["paths"]["models_dir"]

    bundle = joblib.load(models_dir / "best_classical_classifier.joblib")
    urg_model = joblib.load(models_dir / "hybrid_urgency_classifier.joblib")
    pre = MultilingualPreprocessor(PreprocessingConfig(mode="classical"))

    vec = bundle["vectorizer"]
    clf = bundle["classifier"]
    scaler = bundle["scaler"]
    cats = bundle["categories"]

    from src.urgency.models import URGENCY_LABELS

    results = []
    passed = 0
    for case in ROBUSTNESS_CASES:
        p = pre.process(case["text"])
        X_case = vec.transform([p.model_input_text])
        probs = scaler.calibrate_probs(clf.predict_proba(X_case))[0]
        pred_cat = cats[int(np.argmax(probs))]
        urg_idx = int(urg_model.predict([case["text"]])[0])
        pred_urg = URGENCY_LABELS[urg_idx]
        ood_det = bundle.get("ood_detector")
        if ood_det is not None:
            ood_score = float(ood_det.score_texts([p.model_input_text])[0])
            ood_thresh = float(ood_det.threshold)
        else:
            ood_score = 0.9 if len(p.tokens) == 0 or float(np.max(probs)) < 0.40 else 0.1
            ood_thresh = 0.95
        if ood_score > ood_thresh:
            pred_cat = "Out-of-Scope"
        review = evaluate_human_review_decision(probs, pred_urg, ood_score=ood_score, ood_threshold=ood_thresh)

        ok = True
        if "expected_category" in case and pred_cat != case["expected_category"]:
            ok = False
        if "expected_not_urgency" in case and pred_urg == case["expected_not_urgency"]:
            ok = False
        if "expected_urgency" in case and pred_urg != case["expected_urgency"]:
            ok = False
        if case.get("expect_review") and not review["requires_human_review"]:
            ok = False
        if ok:
            passed += 1

        results.append(
            {
                "id": case["id"],
                "type": case["type"],
                "text": case["text"],
                "detected_language": p.detected_language,
                "predicted_category": pred_cat,
                "predicted_urgency": pred_urg,
                "confidence": review["calibrated_confidence"],
                "requires_human_review": review["requires_human_review"],
                "passed": ok,
            }
        )

    # Hard-negative location mismatch test
    det = HybridDuplicateDetector(use_semantic=False)
    f_same = det.pairwise_features("Streetlight not working near Koramangala", "Koramangala me streetlight band hai", loc_a="Koramangala", loc_b="Koramangala")
    f_diff = det.pairwise_features("Streetlight not working near Koramangala", "Streetlight not working near Whitefield", loc_a="Koramangala", loc_b="Whitefield")
    f_miss = det.pairwise_features("Streetlight not working", "Streetlight not working", loc_a=None, loc_b="Whitefield")

    out = {
        "total_cases": len(ROBUSTNESS_CASES),
        "passed_cases": passed,
        "pass_rate": round(passed / len(ROBUSTNESS_CASES), 4),
        "cases": results,
        "location_robustness": {
            "same_location_score": round(det.score_pair(f_same), 4),
            "different_location_score": round(det.score_pair(f_diff), 4),
            "missing_location_status": f_miss["location_status"],
        },
    }
    with open(metrics_dir / "robustness_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("Robustness suite complete:", json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
