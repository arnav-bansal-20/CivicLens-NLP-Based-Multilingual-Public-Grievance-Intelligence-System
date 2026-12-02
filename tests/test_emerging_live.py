"""End-to-end tests for Live Operational vs Historical Emerging Issues & Topic Discovery (Tests 1-10)."""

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


def test_emerging_issues_live_vs_historical_10_scenarios(tmp_path: Path):
    db_file = tmp_path / "emerging_test.db"
    orig_engine = app_mod.engine
    app_mod.engine = _make_fresh_engine(db_file)
    try:
        client = TestClient(app_mod.app)

        # Test 1: Empty operational database -> empty state without historical complaints
        t1 = client.get("/api/topics/live").json()
        assert t1["stats"]["total_registered_complaints"] == 0
        assert t1["topic_discovery"]["status"] == "empty"
        assert t1["topic_discovery"]["status_message"] == "No registered complaints available for live analysis."

        # Test 2: Register 5 complaints -> basic analytics updates, topic discovery reports insufficient data
        samples_5 = [
            "Exposed wire fallen near school in Indiranagar",
            "Streetlight not working in Koramangala",
            "Garbage pile not cleared in BTM Layout",
            "Deep pothole on Jayanagar main road",
            "Overflowing sewage manhole in Malleshwaram",
        ]
        for s in samples_5:
            assert client.post("/api/analyze", json={"text": s}).status_code == 200
        t2 = client.get("/api/topics/live").json()
        assert t2["stats"]["total_registered_complaints"] == 5
        assert t2["topic_discovery"]["status"] == "insufficient_for_topics"
        assert "Insufficient complaints" in t2["topic_discovery"]["status_message"]

        # Test 3: Upload CSV with multiple categories -> appear in live dashboard
        csv_bytes = io.BytesIO(
            b"text,location\n"
            b"Broken transformer sparking near HSR Layout,HSR Layout\n"
            b"Dengue mosquito breeding in stagnant drain near Yelahanka,Yelahanka\n"
            b"Tree branch fallen on footpath in Rajouri Garden,Rajouri Garden\n"
            b"Traffic signal not working at Hebbal junction,Hebbal\n"
        )
        assert client.post("/api/batch-analyze", files={"file": ("ops.csv", csv_bytes, "text/csv")}).status_code == 200
        t3 = client.get("/api/topics/live").json()
        assert t3["stats"]["total_registered_complaints"] == 9
        assert t3["topic_discovery"]["status"] == "ok"
        assert len(t3["topic_discovery"]["topics"]) >= 2

        # Test 4: Register multiple Water Supply complaints -> frequency increases
        w_before = t3["distributions"]["department"].get("Water Supply", 0)
        en = client.post("/api/analyze", json={"text": "A water pipeline has burst near Gandhi Nagar bus stop."}).json()
        hi = client.post("/api/analyze", json={"text": "गांधी नगर बस स्टॉप के पास पानी की पाइपलाइन फट गई है।"}).json()
        hing = client.post("/api/analyze", json={"text": "Gandhi Nagar bus stop ke paas pani ki pipeline toot gayi hai."}).json()
        t4 = client.get("/api/topics/live").json()
        w_after = t4["distributions"]["department"].get("Water Supply", 0)
        assert w_after > w_before

        # Test 5: Confirm duplicate relationships for EN/HI/Hinglish Gandhi Nagar -> 3 reports, 1 unique incident
        client.post("/api/duplicate-feedback", json={"complaint_id_1": hi["complaint_id"], "complaint_id_2": en["complaint_id"], "similarity_score": 0.8, "decision": "confirmed"})
        client.post("/api/duplicate-feedback", json={"complaint_id_1": hing["complaint_id"], "complaint_id_2": en["complaint_id"], "similarity_score": 0.8, "decision": "confirmed"})
        t5 = client.get("/api/topics/live").json()
        assert t5["stats"]["confirmed_duplicate_reports"] == 2
        assert t5["stats"]["total_unique_incidents"] == t5["stats"]["total_registered_complaints"] - 2

        # Test 6: Different pipeline incident in Whitefield -> separate incident counted
        prev_uniq = t5["stats"]["total_unique_incidents"]
        client.post("/api/analyze", json={"text": "A water pipeline has burst near Whitefield bus stop."})
        t6 = client.get("/api/topics/live").json()
        assert t6["stats"]["total_unique_incidents"] == prev_uniq + 1

        # Test 7: Historical Research Analysis -> separate BBMP & NYC311 topics & metrics
        h_comb = client.get("/api/topics/historical?dataset=combined").json()
        h_bbmp = client.get("/api/topics/historical?dataset=bbmp").json()
        assert h_comb["mode"] == "historical_research"
        assert len(h_comb.get("topics", [])) >= 2
        assert h_bbmp["dataset"] == "bbmp"

        # Test 8: Location & Date filters reflect selected subset
        t8 = client.get("/api/topics/live?location=Whitefield").json()
        assert t8["stats"]["total_registered_complaints"] == 1
        assert t8["complaints"][0]["location"] == "Whitefield"

        # Test 9: Backend restart -> registered complaints remain available
        app_mod.engine = _make_fresh_engine(db_file)
        t9 = client.get("/api/topics/live").json()
        assert t9["stats"]["total_registered_complaints"] == 13
        assert t9["stats"]["total_unique_incidents"] == 11

        # Test 10: Source isolation -> zero BBMP_/NYC311_/ANN_ in live operational analytics
        live_cids = [c["complaint_id"] for c in t9["complaints"]]
        assert all(not cid.startswith(("BBMP_", "NYC311_", "ANN_")) for cid in live_cids)
    finally:
        app_mod.engine = orig_engine
