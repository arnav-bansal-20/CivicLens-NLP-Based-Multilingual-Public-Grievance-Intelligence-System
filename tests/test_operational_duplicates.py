"""End-to-end operational Duplicate Intelligence tests (Tests 1-10)."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient

import backend.app as app_mod
from backend.db import CivicLensDB
from src.duplicates.detector import HybridDuplicateDetector


def _make_fresh_engine(db_path: Path) -> app_mod.CivicLensEngine:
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
    eng.db = CivicLensDB(db_path)
    eng.dup_detector = HybridDuplicateDetector(
        semantic_model_name=eng.cfg["duplicates"]["semantic_model"],
        use_semantic=True,
    )
    eng._live_topics_cache = {}
    eng._hist_topics_cache = {}
    eng._seed_duplicate_index()
    return eng


def test_operational_duplicate_workflow_10_scenarios(tmp_path: Path):
    db_file = tmp_path / "ops_test.db"
    orig_engine = app_mod.engine
    app_mod.engine = _make_fresh_engine(db_file)
    try:
        client = TestClient(app_mod.app)

        # Test 1: Empty operational database
        r1 = client.post("/api/duplicates", json={"text": "Water pipe leak near Gandhi Nagar"}).json()
        assert r1["potential_duplicates"] == []
        assert r1["status_message"] == "No registered complaints available for duplicate comparison."
        assert r1["stats"]["total_registered_complaints"] == 0

        # Test 2: Submit English complaint
        en = client.post("/api/analyze", json={"text": "A water pipeline has burst near Gandhi Nagar bus stop."}).json()
        assert en["complaint_id"].startswith("CL_")
        assert en["incident_id"].startswith("INC_")
        assert en["extracted_location"] == "Gandhi Nagar"
        assert en["duplicate_status_message"] == "No registered complaints available for duplicate comparison."

        # Test 3: Submit Hindi complaint (must retrieve English Gandhi Nagar complaint immediately)
        hi = client.post("/api/analyze", json={"text": "गांधी नगर बस स्टॉप के पास पानी की पाइपलाइन फट गई है।"}).json()
        hi_dup_ids = [d["complaint_id"] for d in hi["potential_duplicates"]]
        assert en["complaint_id"] in hi_dup_ids

        # Test 4: Submit Hinglish complaint (must retrieve previously registered matching complaints)
        hing = client.post("/api/analyze", json={"text": "Gandhi Nagar bus stop ke paas pani ki pipeline toot gayi hai."}).json()
        hing_dup_ids = [d["complaint_id"] for d in hing["potential_duplicates"]]
        assert en["complaint_id"] in hing_dup_ids

        # Test 5: Whitefield complaint must NOT be classified as Gandhi Nagar duplicate
        wf = client.post("/api/analyze", json={"text": "A water pipeline has burst near Whitefield bus stop."}).json()
        wf_dup_ids = [d["complaint_id"] for d in wf["potential_duplicates"]]
        assert en["complaint_id"] not in wf_dup_ids

        # Test 6: Gandhi Nagar pothole must NOT be classified as duplicate of pipeline incident
        pothole = client.post("/api/analyze", json={"text": "There is a large pothole near Gandhi Nagar bus stop."}).json()
        pothole_dup_ids = [d["complaint_id"] for d in pothole["potential_duplicates"]]
        assert en["complaint_id"] not in pothole_dup_ids

        # Test 7: Upload complaints through Batch Analysis -> immediately searchable
        csv_bytes = io.BytesIO(b"text,location\nTransformer sparking near Indiranagar metro station,Indiranagar\n")
        b_res = client.post("/api/batch-analyze", files={"file": ("batch.csv", csv_bytes, "text/csv")}).json()
        batch_cid = b_res["results"][0]["complaint_id"]
        b_search = client.post("/api/duplicates", json={"text": "Indiranagar metro station transformer sparking", "location": "Indiranagar"}).json()
        assert any(d["complaint_id"] == batch_cid and d["source_type"] == "Batch complaint submission" for d in b_search["potential_duplicates"])

        # Test 8: Simulate backend restart -> previously registered SQLite complaints remain searchable
        app_mod.engine = _make_fresh_engine(db_file)
        after_restart = client.post("/api/duplicates", json={"text": "Water pipeline burst near Gandhi Nagar bus stop"}).json()
        assert any(d["complaint_id"] == en["complaint_id"] for d in after_restart["potential_duplicates"])

        # Test 9: Confirm a duplicate -> both complaints linked to same parent incident without deleting either
        fb = client.post(
            "/api/duplicate-feedback",
            json={
                "complaint_id_1": hi["complaint_id"],
                "complaint_id_2": en["complaint_id"],
                "similarity_score": 0.78,
                "decision": "confirmed",
            },
        ).json()
        assert fb["linked_incident_id"] == en["incident_id"]
        assert fb["stats"]["linked_complaint_count"] >= 1
        assert fb["stats"]["total_registered_complaints"] == 6

        # Test 10: Zero historical BBMP, NYC311, or ANN benchmark records in operational index
        all_indexed_ids = [r["complaint_id"] for r in app_mod.engine.dup_detector.records]
        assert all(not cid.startswith(("BBMP_", "NYC311_", "ANN_")) for cid in all_indexed_ids)
    finally:
        app_mod.engine = orig_engine
