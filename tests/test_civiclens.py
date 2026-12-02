"""Automated unit and integration tests for CivicLens."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app import app
from backend.db import CivicLensDB
from src.duplicates.detector import HybridDuplicateDetector, compute_location_compatibility
from src.ner.extractor import CivicNERExtractor
from src.preprocessing.pipeline import (
    MultilingualPreprocessor,
    PreprocessingConfig,
    anonymize_pii,
    detect_language,
    detect_script,
)
from src.uncertainty.calibration import (
    TemperatureScaler,
    evaluate_human_review_decision,
    expected_calibration_error,
)
from src.urgency.features import extract_urgency_features


def test_language_and_script_detection():
    assert detect_script("Water pipeline leaking") == "Latin"
    assert detect_script("पानी की पाइपलाइन लीक हो रही है") == "Devanagari"
    assert detect_language("Streetlight not working near school") == "en"
    assert detect_language("गांधी नगर में पानी की पाइपलाइन लीक हो रही है") == "hi"
    assert detect_language("Koramangala me 4 din se kachra nahi utha hai") == "hinglish"
    assert detect_language("") == "other"


def test_pii_anonymization_and_preprocessing():
    text = "My name is Rahul Sharma, call me at 9876543210 or rahul@example.com. Water leak for 3 days!"
    anon, counts = anonymize_pii(text)
    assert "[PHONE]" in anon
    assert "[EMAIL]" in anon
    assert counts["phone"] == 1
    assert counts["email"] == 1

    pre = MultilingualPreprocessor(PreprocessingConfig(mode="classical"))
    res = pre.process("There is no fire anymore, paaaani pipeline leeking for 3 days")
    assert "no" in res.negations_found
    assert any("3 days" in d for d in res.durations)
    assert "water" in res.model_input_text


def test_urgency_negation_features():
    f_active = extract_urgency_features("Exposed live wire fire near school")
    f_negated = extract_urgency_features("There is no fire anymore, only repair needed")
    assert f_active[0] > 0  # active_hazard_count
    assert f_negated[2] > 0  # negated_hazard_count
    assert f_negated[0] == 0  # active_hazard_count discounted by negation


def test_ner_extraction():
    ner = CivicNERExtractor()
    ents = ner.extract("Exposed electrical wire fallen near Primary School in Indiranagar for 2 days")
    labels = {e["label"] for e in ents}
    assert "LOCATION" in labels or "LANDMARK" in labels
    assert "DURATION" in labels
    assert ner.extract("") == []


def test_duplicate_location_handling():
    assert compute_location_compatibility("Koramangala", "Koramangala")[0] == 1.0
    assert compute_location_compatibility("Koramangala", "Whitefield") == (0.0, "location_mismatch")
    assert compute_location_compatibility(None, "Whitefield") == (0.5, "missing_location")

    det = HybridDuplicateDetector(use_semantic=False)
    same = det.pairwise_features("Streetlight not working", "Streetlight not working", loc_a="Koramangala", loc_b="Koramangala")
    diff = det.pairwise_features("Streetlight not working", "Streetlight not working", loc_a="Koramangala", loc_b="Whitefield")
    assert det.score_pair(same) > det.score_pair(diff)


def test_uncertainty_and_calibration():
    logits = np.array([[3.0, 0.5, 0.1], [0.2, 2.5, 0.3], [0.1, 0.2, 2.8]])
    y = np.array([0, 1, 2])
    scaler = TemperatureScaler()
    t = scaler.fit(logits, y)
    assert t > 0
    probs = scaler.calibrate_probs(logits, is_logits=True)
    ece = expected_calibration_error(probs, y)
    assert 0.0 <= ece["ece"] <= 1.0

    low_conf_review = evaluate_human_review_decision(np.array([0.4, 0.35, 0.25]), "Low", conf_threshold=0.55)
    assert low_conf_review["requires_human_review"] is True

    crit_review = evaluate_human_review_decision(np.array([0.95, 0.03, 0.02]), "Critical", conf_threshold=0.55)
    assert crit_review["requires_human_review"] is True


def test_sqlite_db(tmp_path: Path):
    db = CivicLensDB(tmp_path / "test.db")
    db.save_analysis(
        "CL_TEST1",
        {
            "text": "Water leak",
            "detected_language": "en",
            "predicted_category": "Water Supply",
            "predicted_urgency": "High",
            "calibrated_confidence": 0.91,
            "requires_human_review": False,
        },
    )
    rows = db.get_recent_complaints()
    assert len(rows) == 1
    assert db.submit_feedback("CL_TEST1", reviewed_category="Drainage & Sewage") is True
    assert db.submit_feedback("NON_EXISTENT") is False


def test_fastapi_endpoints(tmp_path: Path):
    import backend.app as app_mod

    orig_engine = app_mod.engine
    eng = app_mod.CivicLensEngine.__new__(app_mod.CivicLensEngine)
    base = app_mod.get_engine()
    eng.cfg = base.cfg
    eng.models_dir = base.models_dir
    eng.metrics_dir = base.metrics_dir
    eng.ablation_dir = base.ablation_dir
    eng.pre_classical = base.pre_classical
    eng.pre_contextual = base.pre_contextual
    eng.cls_bundle = base.cls_bundle
    eng.lin_bundle = base.lin_bundle
    eng.urg_model = base.urg_model
    eng.ner = base.ner
    eng.db = CivicLensDB(tmp_path / "test_api.db")
    eng.dup_detector = HybridDuplicateDetector(semantic_model_name=eng.cfg["duplicates"]["semantic_model"], use_semantic=True)
    eng._live_topics_cache = {}
    eng._hist_topics_cache = {}
    eng._seed_duplicate_index()
    app_mod.engine = eng
    try:
        client = TestClient(app)
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_an = client.post("/api/analyze", json={"text": "Exposed wire fallen near school in Indiranagar"})
        assert r_an.status_code == 200
        data = r_an.json()
        assert "predicted_category" in data
        assert "predicted_urgency" in data
        assert "entities" in data
        assert "pipeline_trace" in data

        # Edge case: empty input rejected by Pydantic validation
        r_empty = client.post("/api/analyze", json={"text": ""})
        assert r_empty.status_code == 422

            # Regression: critical electrical wire & streetlight classification (never Out-of-Scope)
        r_wire = client.post("/api/analyze", json={"text": "Exposed high-voltage electrical wire has fallen near Government Primary School gate in Indiranagar since morning."}).json()
        assert r_wire["predicted_category"] == "Electricity"
        assert r_wire["predicted_urgency"] == "Critical"
        assert r_wire["requires_human_review"] is True

        r_light = client.post("/api/analyze", json={"text": "Streetlight has not been working for three days."}).json()
        assert r_light["predicted_category"] == "Electricity"

    # Batch CSV upload
        csv_bytes = io.BytesIO(b"text,location\nStreetlight not working,Koramangala\nGarbage dump,BTM Layout\n")
        r_batch = client.post("/api/batch-analyze", files={"file": ("test.csv", csv_bytes, "text/csv")})
        assert r_batch.status_code == 200
        assert r_batch.json()["count"] == 2

        # All dashboard data endpoints (used by Overview, Emerging Issues, Model Lab, Research, Review Queue)
        for ep in ("/api/analytics", "/api/metrics", "/api/models", "/api/topics", "/api/review-queue"):
            resp = client.get(ep)
            assert resp.status_code == 200, f"Endpoint {ep} failed"

        # Unseen multilingual duplicate query (Hinglish vs newly registered English Gandhi Nagar leak)
        client.post("/api/analyze", json={"text": "A water pipeline is leaking near Gandhi Nagar bus stop.", "location": "Gandhi Nagar Bus Stop"})
        r_dup = client.post(
        "/api/duplicates",
        json={
            "text": "Gandhi Nagar bus stop ke paas pani ki pipeline phat gayi hai",
            "location": "Gandhi Nagar Bus Stop",
            "top_k": 3,
        },
        )
        assert r_dup.status_code == 200
        assert len(r_dup.json()["matches"]) >= 1

        # OOD / non-civic query
        r_ood = client.post("/api/analyze", json={"text": "Credit card billing dispute and international forex markup refund"})
        assert r_ood.status_code == 200
        assert "uncertainty" in r_ood.json()

        # Live dynamic indexing + cross-lingual Koramangala vs Whitefield/Gandhi Nagar negative test
        en_kora = client.post("/api/analyze", json={"text": "Sewage overflow near Apollo Pharmacy in Koramangala since morning."}).json()
        assert en_kora["extracted_location"] == "Koramangala"

        hi_kora = client.post("/api/analyze", json={"text": "कोरमंगला में अपोलो फार्मेसी के पास सीवर ओवरफ्लो हो रहा है।"}).json()
        assert hi_kora["extracted_location"] == "कोरमंगला"
        dup_ids_hi = [d["complaint_id"] for d in hi_kora["potential_duplicates"]]
        assert en_kora["complaint_id"] in dup_ids_hi
        assert hi_kora["complaint_id"] not in dup_ids_hi  # no self-match

        hing_kora = client.post("/api/duplicates", json={"text": "Koramangala Apollo Pharmacy ke paas sewage overflow ho raha hai"}).json()
        assert hing_kora["extracted_location"] == "Koramangala"
        assert len(hing_kora["potential_duplicates"]) >= 1

        # Negative examples at different locations must NOT be flagged as duplicates
        neg_wf = client.post("/api/duplicates", json={"text": "Sewage overflow near main road in Whitefield"}).json()
        assert all(d["location"] != "Koramangala" for d in neg_wf["potential_duplicates"])
        neg_gn = client.post("/api/duplicates", json={"text": "Sewage overflow near bus stop in Gandhi Nagar"}).json()
        assert all(d["location"] != "Koramangala" for d in neg_gn["potential_duplicates"])

        # Confirm/Reject duplicate feedback persistence
        r_fb = client.post(
        "/api/duplicate-feedback",
        json={
            "complaint_id_1": en_kora["complaint_id"],
            "complaint_id_2": hi_kora["complaint_id"],
            "similarity_score": 0.78,
            "decision": "confirmed",
        },
        )
        assert r_fb.status_code == 200

        # Role-based login (Operations User vs Administrator)
        assert client.post("/api/login", json={"username": "operator", "password": "civiclens123"}).json()["role"] == "user"
        assert client.post("/api/login", json={"username": "admin", "password": "admin123"}).json()["role"] == "admin"
        assert client.post("/api/login", json={"username": "admin", "password": "wrong"}).status_code == 401

        # Regression: different incident at SAME location (Pothole at Gandhi Nagar vs Water Pipeline at Gandhi Nagar)
        water_gn = client.post("/api/analyze", json={"text": "A water pipeline is leaking near Gandhi Nagar bus stop."}).json()
        pothole_gn = client.post("/api/analyze", json={"text": "Deep pothole on main road near Gandhi Nagar bus stop"}).json()
        water_dup = client.post(
        "/api/duplicates",
        json={"text": "Gandhi Nagar bus stop ke paas pani ki pipeline leak ho rahi hai", "location": "Gandhi Nagar Bus Stop"},
        ).json()
        dup_ids = [d["complaint_id"] for d in water_dup["potential_duplicates"]]
        assert pothole_gn["complaint_id"] not in dup_ids  # Pothole must NOT be flagged as duplicate of water pipeline
        assert water_gn["complaint_id"] in dup_ids

        # Newly uploaded batch complaint must be immediately retrievable without restart
        batch_csv = io.BytesIO(b"text,location\nTransformer sparking near MG Road metro station,MG Road\n")
        r_b = client.post("/api/batch-analyze", files={"file": ("batch.csv", batch_csv, "text/csv")})
        assert r_b.status_code == 200
        r_b_dup = client.post("/api/duplicates", json={"text": "MG Road metro station transformer sparking", "location": "MG Road"}).json()
        assert len(r_b_dup["potential_duplicates"]) >= 1
    finally:
        app_mod.engine = orig_engine


