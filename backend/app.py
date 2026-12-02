"""Modular FastAPI backend for CivicLens."""

from __future__ import annotations

import csv
import io
import json
import sys
import uuid
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.db import CivicLensDB
from src.data.prepare import TAXONOMY_CATEGORIES
from src.duplicates.detector import HybridDuplicateDetector
from src.explainability.explainer import counterfactual_leave_one_out, explain_linear_prediction
from src.ner.extractor import CivicNERExtractor
from src.preprocessing.pipeline import MultilingualPreprocessor, PreprocessingConfig
from src.uncertainty.calibration import evaluate_human_review_decision
from src.urgency.models import URGENCY_LABELS
from src.utils import load_config


class ComplaintRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    location: str | None = Field(default=None, max_length=256)
    timestamp: str | None = Field(default=None, max_length=64)
    include_counterfactuals: bool = False


class DuplicateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    category: str | None = None
    location: str | None = None
    timestamp: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)


class FeedbackRequest(BaseModel):
    complaint_id: str
    reviewed_category: str | None = None
    reviewed_urgency: str | None = None
    review_status: str = "reviewed"
    notes: str | None = None


class DuplicateFeedbackRequest(BaseModel):
    complaint_id_1: str
    complaint_id_2: str
    similarity_score: float
    decision: str = Field(..., pattern="^(confirmed|rejected)$")
    notes: str | None = None


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


class CivicLensEngine:
    """Lazy-loaded inference engine connecting all trained CivicLens NLP modules."""

    def __init__(self) -> None:
        self.cfg = load_config()
        self.models_dir = PROJECT_ROOT / self.cfg["paths"]["models_dir"]
        self.metrics_dir = PROJECT_ROOT / self.cfg["paths"]["metrics_dir"]
        self.ablation_dir = PROJECT_ROOT / self.cfg["paths"]["ablation_dir"]
        self.db = CivicLensDB(PROJECT_ROOT / self.cfg["paths"]["db_path"])

        self.pre_classical = MultilingualPreprocessor(PreprocessingConfig(mode="classical"))
        self.pre_contextual = MultilingualPreprocessor(PreprocessingConfig(mode="contextual"))

        self.cls_bundle = self._load_joblib(self.models_dir / "best_classical_classifier.joblib")
        self.lin_bundle = self._load_joblib(self.models_dir / "explainable_linear_classifier.joblib")
        self.urg_model = self._load_joblib(self.models_dir / "hybrid_urgency_classifier.joblib")
        crf_path = self.models_dir / "comi_crf_ner.joblib"
        self.ner = CivicNERExtractor(crf_model_path=crf_path if crf_path.exists() else None)

        self.dup_detector = HybridDuplicateDetector(
            semantic_model_name=self.cfg["duplicates"]["semantic_model"],
            use_semantic=True,  # Lazy-loaded with embedding caching for Apple Silicon efficiency
        )
        self._live_topics_cache: dict[tuple, dict[str, Any]] = {}
        self._hist_topics_cache: dict[str, dict[str, Any]] = {}
        self._seed_duplicate_index()

    def invalidate_live_cache(self) -> None:
        if hasattr(self, "_live_topics_cache"):
            self._live_topics_cache.clear()

    def _load_joblib(self, path: Path) -> Any:
        if path.exists():
            return joblib.load(path)
        return None

    def _seed_duplicate_index(self) -> None:
        """Index ONLY operational complaints stored in SQLite (no historical BBMP/NYC311/benchmark)."""
        records: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        for r in self.db.get_operational_complaints(limit=5000):
            cid = str(r["complaint_id"])
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            records.append(
                {
                    "complaint_id": cid,
                    "incident_id": r.get("incident_id"),
                    "incident_status": r.get("incident_status") or "Open",
                    "source_type": r.get("source_type") or "Individual complaint submission",
                    "text": str(r["text"]),
                    "language": str(r.get("detected_language") or "en"),
                    "category": str(r.get("reviewed_category") or r.get("predicted_category") or "Other"),
                    "category_confidence": float(r.get("calibrated_confidence") or 1.0),
                    "location": r.get("location"),
                    "timestamp": r.get("timestamp"),
                }
            )
        if records:
            self.dup_detector.index_complaints(records)

    def classify(self, text: str) -> dict[str, Any]:
        prep = self.pre_classical.process(text)
        if self.cls_bundle is None:
            raise HTTPException(status_code=503, detail="Classifier model not trained yet.")
        vec = self.cls_bundle["vectorizer"]
        clf = self.cls_bundle["classifier"]
        scaler = self.cls_bundle["scaler"]
        cats = self.cls_bundle["categories"]

        X = vec.transform([prep.model_input_text])
        raw_probs = clf.predict_proba(X)
        cal_probs = scaler.calibrate_probs(raw_probs)[0]
        order = np.argsort(-cal_probs)
        top_idx = int(order[0])
        alternatives = [
            {"category": cats[int(i)], "confidence": round(float(cal_probs[i]), 4)}
            for i in order[1:4]
        ]

        # Explain directly from the actual deployed classifier (supports LinearSVC / CalibratedClassifierCV / LR)
        explanation = explain_linear_prediction(
            vec,
            clf,
            prep.model_input_text,
            cats,
            top_k=8,
        )

        return {
            "predicted_category": cats[top_idx],
            "calibrated_confidence": round(float(cal_probs[top_idx]), 4),
            "probs": cal_probs,
            "alternatives": alternatives,
            "explanation": explanation,
            "preprocessing": prep,
        }

    def predict_urgency(self, text: str) -> dict[str, Any]:
        if self.urg_model is None:
            raise HTTPException(status_code=503, detail="Urgency model not trained yet.")
        probs = self.urg_model.predict_proba([text])[0]
        idx = int(np.argmax(probs))
        signals = self.urg_model.explain_context_signals(text)
        return {
            "predicted_urgency": URGENCY_LABELS[idx],
            "urgency_confidence": round(float(probs[idx]), 4),
            "urgency_probabilities": {URGENCY_LABELS[i]: round(float(probs[i]), 4) for i in range(4)},
            "context_signals": signals,
        }

    def analyze_full(
        self,
        req: ComplaintRequest,
        persist: bool = True,
        source_type: str = "Individual complaint submission",
    ) -> dict[str, Any]:
        import time
        from datetime import datetime, timezone
        t_pipe0 = time.perf_counter()
        sub_ts = req.timestamp or datetime.now(timezone.utc).isoformat()
        t_mod0 = time.perf_counter()
        cls_res = self.classify(req.text)
        urg_res = self.predict_urgency(req.text)
        model_only_ms = (time.perf_counter() - t_mod0) * 1000.0
        entities = self.ner.extract(req.text)
        prep = cls_res["preprocessing"]

        extracted_loc = req.location
        if not extracted_loc:
            loc_ents = [e["text"] for e in entities if e["label"] == "LOCATION"]
            if not loc_ents:
                loc_ents = [e["text"] for e in entities if e["label"] == "LANDMARK"]
            extracted_loc = loc_ents[0] if loc_ents else None

        # Experimentally justified word-level TF-IDF centroid cosine distance OOD check
        ood_det = self.cls_bundle.get("ood_detector") if self.cls_bundle else None
        if ood_det is not None:
            ood_score = float(ood_det.score_texts([prep.model_input_text])[0])
            ood_thresh = float(ood_det.threshold)
        else:
            ood_score = 0.88 if (len(prep.tokens) == 0 or cls_res["calibrated_confidence"] < 0.35) else 0.12
            ood_thresh = 0.96
        is_ood = ood_score > ood_thresh
        review = evaluate_human_review_decision(
            cls_res["probs"],
            urg_res["predicted_urgency"],
            ood_score=ood_score,
            conf_threshold=self.cfg["uncertainty"]["confidence_threshold"],
            entropy_threshold=self.cfg["uncertainty"]["entropy_threshold"],
            ood_threshold=ood_thresh,
        )
        # Keep highest-ranked municipal department unless clearly out-of-domain (no civic entities & ood >= 0.98)
        has_civic_entity = any(e["label"] in ("INFRASTRUCTURE", "INCIDENT", "AFFECTED_POPULATION") for e in entities)
        predicted_cat = "Out-of-Scope" if (is_ood and not has_civic_entity and ood_score >= 0.98) else cls_res["predicted_category"]

        complaint_id = f"CL_{uuid.uuid4().hex[:8].upper()}"
        dup_res = self.dup_detector.find_duplicates(
            query_text=req.text,
            category=predicted_cat,
            location=extracted_loc,
            timestamp=sub_ts,
            top_k=self.cfg["duplicates"]["top_k"],
            threshold=self.cfg["duplicates"]["default_threshold"],
            query_id=complaint_id,
        )
        dups = dup_res["potential_duplicates"]
        related = dup_res["related_complaints"]
        dup_msg = dup_res.get("status_message")

        counterfactuals = []
        if req.include_counterfactuals and self.cls_bundle is not None:
            vec = self.cls_bundle["vectorizer"]
            clf = self.cls_bundle["classifier"]
            cats = self.cls_bundle["categories"]
            counterfactuals = counterfactual_leave_one_out(
                lambda texts: clf.predict_proba(vec.transform([self.pre_classical.process(t).model_input_text for t in texts])),
                req.text,
                cats,
            )

        result = {
            "complaint_id": complaint_id,
            "incident_id": None,
            "source_type": source_type,
            "text": req.text,
            "timestamp": sub_ts,
            "detected_language": prep.detected_language,
            "script": prep.script,
            "predicted_category": predicted_cat,
            "calibrated_confidence": cls_res["calibrated_confidence"],
            "alternative_predictions": cls_res["alternatives"],
            "predicted_urgency": urg_res["predicted_urgency"],
            "urgency_probabilities": urg_res["urgency_probabilities"],
            "urgency_context_signals": urg_res["context_signals"],
            "entities": entities,
            "extracted_location": extracted_loc,
            "potential_duplicates": dups,
            "related_complaints": related,
            "duplicate_status_message": dup_msg,
            "explanation": cls_res["explanation"],
            "counterfactuals": counterfactuals,
            "requires_human_review": review["requires_human_review"],
            "review_status_label": review["status_label"],
            "uncertainty": review,
            "latency_ms": {
                "model_only_ms": round(model_only_ms, 2),
                "total_pipeline_ms": round((time.perf_counter() - t_pipe0) * 1000.0, 2),
            },
            "pipeline_trace": {
                "original_text": prep.original_text,
                "anonymized_text": prep.anonymized_text,
                "normalized_text": prep.normalized_text,
                "transliterated_text": prep.transliterated_text,
                "sentences": prep.sentences,
                "tokens": prep.tokens,
                "word_languages": prep.word_languages,
                "lemmas": prep.lemmas,
                "stems": prep.stems,
                "pos_tags": prep.pos_tags,
                "durations": prep.durations,
                "quantities": prep.quantities,
                "negations_found": prep.negations_found,
                "pii_redactions": prep.pii_redactions,
                "model_input_text": prep.model_input_text,
            },
        }
        if persist:
            inc_id = self.db.save_analysis(complaint_id, result, source_type=source_type)
            result["incident_id"] = inc_id
            self.dup_detector.add_complaint(
                {
                    "complaint_id": complaint_id,
                    "incident_id": inc_id,
                    "incident_status": "Open",
                    "source_type": source_type,
                    "text": req.text,
                    "language": prep.detected_language,
                    "category": predicted_cat,
                    "category_confidence": cls_res["calibrated_confidence"],
                    "location": extracted_loc,
                    "timestamp": sub_ts,
                }
            )
            self.invalidate_live_cache()
        return result


app = FastAPI(title="CivicLens API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine: CivicLensEngine | None = None


def get_engine() -> CivicLensEngine:
    global engine
    if engine is None:
        engine = CivicLensEngine()
    return engine


@app.get("/health")
def health() -> dict[str, Any]:
    eng = get_engine()
    return {
        "status": "ok",
        "models_loaded": {
            "classifier": eng.cls_bundle is not None,
            "urgency": eng.urg_model is not None,
            "crf_ner": eng.ner.crf is not None,
            "duplicate_index_size": len(eng.dup_detector.records),
        },
    }


@app.post("/api/analyze")
def analyze(req: ComplaintRequest) -> dict[str, Any]:
    return get_engine().analyze_full(req, persist=True)


@app.post("/api/classify")
def classify(req: ComplaintRequest) -> dict[str, Any]:
    res = get_engine().classify(req.text)
    return {
        "predicted_category": res["predicted_category"],
        "calibrated_confidence": res["calibrated_confidence"],
        "alternative_predictions": res["alternatives"],
        "explanation": res["explanation"],
    }


@app.post("/api/urgency")
def urgency(req: ComplaintRequest) -> dict[str, Any]:
    return get_engine().predict_urgency(req.text)


@app.post("/api/entities")
def entities(req: ComplaintRequest) -> dict[str, Any]:
    return {"entities": get_engine().ner.extract(req.text)}


@app.post("/api/duplicates")
def duplicates(req: DuplicateRequest) -> dict[str, Any]:
    eng = get_engine()
    extracted_loc = req.location
    if not extracted_loc or not extracted_loc.strip():
        ents = eng.ner.extract(req.text)
        loc_ents = [e["text"] for e in ents if e["label"] == "LOCATION"]
        if not loc_ents:
            loc_ents = [e["text"] for e in ents if e["label"] == "LANDMARK"]
        extracted_loc = loc_ents[0] if loc_ents else None

    cat = req.category
    if not cat and eng.cls_bundle is not None:
        cat = eng.classify(req.text)["predicted_category"]

    res = eng.dup_detector.find_duplicates(
        query_text=req.text,
        category=cat,
        location=extracted_loc,
        timestamp=req.timestamp,
        top_k=req.top_k,
        threshold=eng.cfg["duplicates"]["default_threshold"],
    )
    return {
        "extracted_location": extracted_loc,
        "predicted_category": cat,
        "status_message": res.get("status_message"),
        "potential_duplicates": res["potential_duplicates"],
        "related_complaints": res["related_complaints"],
        "matches": res["potential_duplicates"],
        "stats": eng.db.get_operational_stats(),
    }


@app.get("/api/duplicates/stats")
def duplicate_stats() -> dict[str, int]:
    return get_engine().db.get_operational_stats()


@app.post("/api/batch-analyze")
async def batch_analyze(file: UploadFile = File(...)) -> dict[str, Any]:
    content = await file.read()
    if len(content) > 2 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="CSV file exceeds 2 MB limit.")
    try:
        decoded = content.decode("utf-8")
        reader = csv.DictReader(io.StringIO(decoded))
        rows = list(reader)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {e}")

    if not rows:
        raise HTTPException(status_code=400, detail="CSV file is empty.")
    if len(rows) > 200:
        rows = rows[:200]

    eng = get_engine()
    results = []
    for r in rows:
        text = r.get("text") or r.get("complaint") or r.get("description") or ""
        if not str(text).strip():
            continue
        loc = r.get("location") or r.get("ward") or None
        ts = r.get("timestamp") or r.get("date") or None
        res = eng.analyze_full(
            ComplaintRequest(text=str(text), location=loc, timestamp=ts),
            persist=True,
            source_type="Batch complaint submission",
        )
        results.append(
            {
                "complaint_id": res["complaint_id"],
                "text": res["text"],
                "detected_language": res["detected_language"],
                "predicted_category": res["predicted_category"],
                "predicted_urgency": res["predicted_urgency"],
                "calibrated_confidence": res["calibrated_confidence"],
                "extracted_location": res["extracted_location"],
                "requires_human_review": res["requires_human_review"],
                "top_duplicate_score": res["potential_duplicates"][0]["similarity_score"] if res["potential_duplicates"] else 0.0,
            }
        )
    return {"count": len(results), "results": results}


def _read_json(path: Path) -> Any:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


@app.get("/api/topics")
def get_topics() -> Any:
    eng = get_engine()
    data = _read_json(eng.metrics_dir / "topics_discovery.json")
    return data or {"topics": [], "comparison": [], "temporal_trends": [], "emerging_alerts": [], "embedding_points": []}


def _compute_live_analytics_and_topics(
    date_range: str = "all",
    start_date: str | None = None,
    end_date: str | None = None,
    location: str = "all",
    department: str = "all",
    language: str = "all",
    urgency: str = "all",
) -> dict[str, Any]:
    from collections import Counter
    from src.clustering.discovery import analyze_temporal_trends, run_topic_and_cluster_discovery

    eng = get_engine()
    cache_key = (date_range, start_date or "", end_date or "", location, department, language, urgency)
    if cache_key in eng._live_topics_cache:
        return eng._live_topics_cache[cache_key]

    rows = eng.db.get_operational_filtered(
        date_range=date_range,
        start_date=start_date,
        end_date=end_date,
        location=location,
        department=department,
        language=language,
        urgency=urgency,
    )

    total_registered = len(rows)
    unique_incidents = len({r.get("incident_id") or r["complaint_id"] for r in rows})
    confirmed_duplicates = max(0, total_registered - unique_incidents)
    active_count = sum(1 for r in rows if (r.get("incident_status") or "Open") != "Resolved")
    resolved_count = sum(1 for r in rows if (r.get("incident_status") or "Open") == "Resolved")

    cat_dist = dict(Counter(r["effective_category"] for r in rows))
    urg_dist = dict(Counter(r["effective_urgency"] for r in rows))
    lang_dist = dict(Counter((r.get("detected_language") or "en") for r in rows))
    loc_dist = dict(Counter(r["location"] for r in rows if r.get("location")))

    most_freq_issue = max(cat_dist.items(), key=lambda x: x[1])[0] if cat_dist else None
    most_aff_loc = max(loc_dist.items(), key=lambda x: x[1])[0] if loc_dist else None
    crit_high_count = urg_dist.get("Critical", 0) + urg_dist.get("High", 0)

    trend_records = [
        {
            "complaint_id": r["complaint_id"],
            "category": r["effective_category"],
            "urgency": r["effective_urgency"],
            "location": r.get("location"),
            "timestamp": r.get("timestamp") or r.get("created_at"),
        }
        for r in rows
    ]
    trends = analyze_temporal_trends(trend_records)

    topic_res = run_topic_and_cluster_discovery(
        texts=[r["text"] for r in rows],
        timestamps=[r.get("timestamp") or r.get("created_at") for r in rows],
        locations=[r.get("location") for r in rows],
        complaint_ids=[r["complaint_id"] for r in rows],
        incident_ids=[r.get("incident_id") for r in rows],
        urgencies=[r["effective_urgency"] for r in rows],
        is_live=True,
    )

    payload = {
        "mode": "live_operational",
        "stats": {
            "total_registered_complaints": total_registered,
            "total_unique_incidents": unique_incidents,
            "confirmed_duplicate_reports": confirmed_duplicates,
            "active_complaints": active_count,
            "resolved_complaints": resolved_count,
            "most_frequent_issue": most_freq_issue,
            "most_affected_location": most_aff_loc,
            "critical_and_high_count": crit_high_count,
            "discovered_topics_count": len(topic_res.get("topics", [])),
            "emerging_issues_count": len(trends.get("emerging_issues", [])) + len(topic_res.get("emerging_alerts", [])),
        },
        "distributions": {
            "department": cat_dist,
            "urgency": urg_dist,
            "language": lang_dist,
            "location": loc_dist,
        },
        "trends": trends,
        "topic_discovery": topic_res,
        "complaints": [
            {
                "complaint_id": r["complaint_id"],
                "incident_id": r.get("incident_id"),
                "incident_status": r.get("incident_status", "Open"),
                "source_type": r.get("source_type", "Individual complaint submission"),
                "text": r["text"],
                "category": r["effective_category"],
                "urgency": r["effective_urgency"],
                "language": r.get("detected_language", "en"),
                "location": r.get("location"),
                "timestamp": r.get("timestamp") or r.get("created_at"),
            }
            for r in rows
        ],
    }
    eng._live_topics_cache[cache_key] = payload
    return payload


@app.get("/api/topics/live")
def get_topics_live(
    date_range: str = "all",
    start_date: str | None = None,
    end_date: str | None = None,
    location: str = "all",
    department: str = "all",
    language: str = "all",
    urgency: str = "all",
) -> dict[str, Any]:
    return _compute_live_analytics_and_topics(date_range, start_date, end_date, location, department, language, urgency)


@app.get("/api/analytics/live")
def get_analytics_live(
    date_range: str = "all",
    start_date: str | None = None,
    end_date: str | None = None,
    location: str = "all",
    department: str = "all",
    language: str = "all",
    urgency: str = "all",
) -> dict[str, Any]:
    data = _compute_live_analytics_and_topics(date_range, start_date, end_date, location, department, language, urgency)
    return {"mode": data["mode"], "stats": data["stats"], "distributions": data["distributions"]}


@app.get("/api/trends")
def get_trends(
    date_range: str = "all",
    start_date: str | None = None,
    end_date: str | None = None,
    location: str = "all",
    department: str = "all",
    language: str = "all",
    urgency: str = "all",
) -> dict[str, Any]:
    data = _compute_live_analytics_and_topics(date_range, start_date, end_date, location, department, language, urgency)
    return data["trends"]


@app.get("/api/topics/{topic_id}/complaints")
def get_topic_complaints(topic_id: int) -> dict[str, Any]:
    data = _compute_live_analytics_and_topics()
    topics = data["topic_discovery"].get("topics", [])
    topic = next((t for t in topics if t["topic_id"] == topic_id), None)
    if not topic:
        raise HTTPException(status_code=404, detail="Topic not found in current live analysis.")
    cids = set(topic.get("complaint_ids", []))
    matched = [c for c in data["complaints"] if c["complaint_id"] in cids]
    return {"topic_id": topic_id, "label": topic["label"], "complaints": matched}


@app.get("/api/topics/historical")
def get_topics_historical(dataset: str = "combined") -> dict[str, Any]:
    eng = get_engine()
    ds = dataset.lower()
    if ds == "combined":
        data = _read_json(eng.metrics_dir / "topics_discovery.json") or {}
        return {"mode": "historical_research", "dataset": "combined", "label": "Combined Historical Dataset (BBMP + NYC 311)", **data}

    if ds in eng._hist_topics_cache:
        return eng._hist_topics_cache[ds]

    proc_path = PROJECT_ROOT / eng.cfg["paths"]["processed_dir"] / "unified_grievances.parquet"
    if not proc_path.exists():
        raise HTTPException(status_code=404, detail="Historical dataset not found.")

    from src.clustering.discovery import run_topic_and_cluster_discovery
    df = pd.read_parquet(proc_path)
    src_name = "BBMP" if ds == "bbmp" else "NYC311"
    sub = df[df["source"] == src_name]
    if len(sub) > 2500:
        sub = sub.sample(n=2500, random_state=42)
    res = run_topic_and_cluster_discovery(
        texts=sub["text"].tolist(),
        timestamps=sub["timestamp"].tolist(),
        locations=sub["location"].tolist(),
        n_topics=8,
        is_live=False,
    )
    out = {
        "mode": "historical_research",
        "dataset": ds,
        "label": "BBMP Bengaluru (Historical)" if ds == "bbmp" else "NYC 311 (Historical)",
        **res,
    }
    eng._hist_topics_cache[ds] = out
    return out


@app.get("/api/models")
def get_models() -> dict[str, Any]:
    eng = get_engine()
    return {
        "classical": _read_json(eng.metrics_dir / "classical_baselines.json"),
        "neural": _read_json(eng.metrics_dir / "neural_models.json"),
        "urgency": _read_json(eng.metrics_dir / "urgency_eval.json"),
        "ner": _read_json(eng.metrics_dir / "ner_eval.json"),
    }


@app.get("/api/metrics")
def get_metrics() -> dict[str, Any]:
    eng = get_engine()
    return {
        "eda": _read_json(eng.metrics_dir / "eda_summary.json"),
        "evaluation": _read_json(eng.metrics_dir / "full_evaluation.json"),
        "ablation": _read_json(eng.ablation_dir / "ablation_results.json"),
        "robustness": _read_json(eng.metrics_dir / "robustness_results.json"),
        "datasets": _read_json(PROJECT_ROOT / "reports" / "documentation" / "datasets_metadata.json"),
    }


@app.get("/api/analytics")
def get_analytics() -> dict[str, Any]:
    eng = get_engine()
    eda = _read_json(eng.metrics_dir / "eda_summary.json") or {}
    recent = eng.db.get_recent_complaints(limit=200)
    review_count = sum(1 for r in recent if r.get("requires_human_review") == 1 and r.get("review_status") == "pending")
    return {
        "dataset_total": eda.get("total_complaints", 0),
        "duplicate_exact_texts": eda.get("duplicate_exact_texts", 0),
        "category_distribution": eda.get("category_distribution", {}),
        "source_distribution": eda.get("source_distribution", {}),
        "top_unigrams": eda.get("top_unigrams", []),
        "live_analyzed_count": len(recent),
        "pending_human_review": review_count,
        "recent_complaints": recent[:20],
    }


@app.get("/api/review-queue")
def review_queue(only_pending: bool = True) -> dict[str, Any]:
    items = get_engine().db.list_review_queue(only_pending=only_pending)
    return {"items": items}


@app.post("/api/feedback")
def submit_feedback(req: FeedbackRequest) -> dict[str, Any]:
    ok = get_engine().db.submit_feedback(
        complaint_id=req.complaint_id,
        reviewed_category=req.reviewed_category,
        reviewed_urgency=req.reviewed_urgency,
        review_status=req.review_status,
        notes=req.notes,
    )
    if not ok:
        raise HTTPException(status_code=404, detail="Complaint ID not found.")
    get_engine().invalidate_live_cache()
    return {"status": "saved", "complaint_id": req.complaint_id}


@app.post("/api/duplicate-feedback")
def submit_duplicate_feedback(req: DuplicateFeedbackRequest) -> dict[str, Any]:
    eng = get_engine()
    linked_inc = eng.db.save_duplicate_decision(
        req.complaint_id_1, req.complaint_id_2, req.similarity_score, req.decision, req.notes
    )
    if linked_inc:
        eng.dup_detector.update_record_incident(req.complaint_id_1, incident_id=linked_inc)
    eng.invalidate_live_cache()
    return {"status": "saved", "linked_incident_id": linked_inc, "stats": eng.db.get_operational_stats()}


@app.patch("/api/incidents/{incident_id}/status")
def update_incident_status(incident_id: str, status: str) -> dict[str, Any]:
    eng = get_engine()
    ok = eng.db.update_incident_status(incident_id, status)
    if not ok:
        raise HTTPException(status_code=400, detail="Invalid incident_id or status (must be Open, In Progress, or Resolved).")
    eng.dup_detector.update_record_incident("", incident_id=incident_id, incident_status=status)
    eng.invalidate_live_cache()
    return {"status": "updated", "incident_id": incident_id, "new_status": status}


DEMO_USERS = {
    "operator": {"password": "civiclens123", "role": "user", "display_name": "Municipal Operator"},
    "user": {"password": "civiclens123", "role": "user", "display_name": "Operations User"},
    "admin": {"password": "admin123", "role": "admin", "display_name": "System Administrator"},
}


@app.post("/api/login")
def login(req: LoginRequest) -> dict[str, Any]:
    uname = req.username.strip().lower()
    user = DEMO_USERS.get(uname)
    if not user or user["password"] != req.password:
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    return {
        "status": "ok",
        "username": uname,
        "role": user["role"],
        "display_name": user["display_name"],
    }
