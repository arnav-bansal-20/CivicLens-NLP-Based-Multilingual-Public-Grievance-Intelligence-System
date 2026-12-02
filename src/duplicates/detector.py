"""Cross-lingual, context-aware duplicate complaint detection with FAISS ANN retrieval."""

from __future__ import annotations

import math
import re
from collections import Counter
from datetime import datetime
from typing import Any

import faiss
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocessing.pipeline import MultilingualPreprocessor, PreprocessingConfig


def jaccard_similarity(text_a: str, text_b: str) -> float:
    ta = set(re.findall(r"[\w\u0900-\u097F]+", text_a.lower()))
    tb = set(re.findall(r"[\w\u0900-\u097F]+", text_b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def char_ngram_similarity(text_a: str, text_b: str, n: int = 3) -> float:
    def _grams(s: str) -> set[str]:
        s = re.sub(r"\s+", " ", s.lower().strip())
        if len(s) < n:
            return {s} if s else set()
        return {s[i : i + n] for i in range(len(s) - n + 1)}

    ga, gb = _grams(text_a), _grams(text_b)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


class BM25Retriever:
    """Lightweight BM25 lexical retrieval baseline."""

    def __init__(self, corpus: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.docs = [re.findall(r"[\w\u0900-\u097F]+", d.lower()) for d in corpus]
        self.N = len(self.docs)
        self.avgdl = sum(len(d) for d in self.docs) / max(self.N, 1)
        self.doc_freqs: Counter[str] = Counter()
        self.term_freqs: list[Counter[str]] = []
        for doc in self.docs:
            tf = Counter(doc)
            self.term_freqs.append(tf)
            for term in tf:
                self.doc_freqs[term] += 1

    def score_all(self, query: str) -> np.ndarray:
        q_tokens = re.findall(r"[\w\u0900-\u097F]+", query.lower())
        scores = np.zeros(self.N, dtype=np.float32)
        for q in q_tokens:
            df = self.doc_freqs.get(q, 0)
            if df == 0:
                continue
            idf = math.log((self.N - df + 0.5) / (df + 0.5) + 1.0)
            for idx, tf_map in enumerate(self.term_freqs):
                tf = tf_map.get(q, 0)
                if tf == 0:
                    continue
                dl = len(self.docs[idx])
                denom = tf + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1.0))
                scores[idx] += idf * (tf * (self.k1 + 1)) / denom
        if scores.max() > 0:
            scores = scores / scores.max()
        return scores


LOCATION_CANONICAL_MAP = {
    "कोरमंगला": "koramangala",
    "गांधी नगर": "gandhi nagar",
    "व्हाइटफील्ड": "whitefield",
    "इंदिरानगर": "indiranagar",
    "मल्लेश्वरम": "malleshwaram",
    "जयनगर": "jayanagar",
    "शिवाजीनगर": "shivajinagar",
    "राजौरी गार्डन": "rajouri garden",
    "अपोलो फार्मेसी": "apollo pharmacy",
    "बस स्टॉप": "bus stop",
    "सरकारी स्कूल": "govt school",
    "govt": "government",
}


def normalize_location(loc: str | None) -> str:
    """Normalize English, Hindi (Devanagari), and Hinglish location names to canonical form."""
    if not loc:
        return ""
    s = loc.strip().lower()
    for src, tgt in LOCATION_CANONICAL_MAP.items():
        s = s.replace(src, tgt)
    return re.sub(r"\s+", " ", s).strip()


def compute_location_compatibility(loc_a: str | None, loc_b: str | None) -> tuple[float, str]:
    """Explicitly handle missing locations rather than treating them as matches."""
    a = normalize_location(loc_a)
    b = normalize_location(loc_b)
    if not a or not b or a in ("unknown", "none", "na") or b in ("unknown", "none", "na"):
        return 0.5, "missing_location"
    if a == b or a in b or b in a:
        return 1.0, "location_match"
    ta = set(re.findall(r"[\w\u0900-\u097F]+", a))
    tb = set(re.findall(r"[\w\u0900-\u097F]+", b))
    overlap = len(ta & tb) / max(len(ta | tb), 1)
    if overlap >= 0.5:
        return float(overlap), "partial_location_match"
    return 0.0, "location_mismatch"


INCIDENT_DOMAIN_KEYWORDS = {
    "water": {"water", "paani", "pani", "पानी", "pipeline", "पाइपलाइन", "tap", "drinking", "tanker", "borewell"},
    "road": {"pothole", "gaddha", "गड्ढा", "road", "सड़क", "sadak", "footpath", "sidewalk", "pavement"},
    "electricity": {"wire", "taar", "तार", "streetlight", "light", "transformer", "electricity", "bijli", "बिजली", "pole"},
    "sewage": {"sewage", "sewer", "सीवर", "drain", "naala", "nala", "नाला", "manhole", "overflow", "ओवरफ्लो"},
    "waste": {"garbage", "kachra", "कचरा", "waste", "dump", "trash", "sweeping", "clean"},
    "tree": {"tree", "ped", "पेड़", "branch", "टहनी", "park"},
}


def detect_incident_domains(text: str) -> set[str]:
    toks = set(re.findall(r"[\w\u0900-\u097F]+", text.lower()))
    return {dom for dom, kws in INCIDENT_DOMAIN_KEYWORDS.items() if toks & kws}


def compute_incident_compatibility(text_a: str, text_b: str) -> tuple[float, str]:
    da = detect_incident_domains(text_a)
    db = detect_incident_domains(text_b)
    if not da or not db:
        return 0.5, "unknown_incident"
    if da & db:
        return 1.0, "incident_match"
    return 0.0, "incident_mismatch"


def compute_temporal_proximity(ts_a: str | None, ts_b: str | None, half_life_hours: float = 72.0) -> tuple[float, str]:
    """Explicitly handle missing timestamps rather than assuming proximity."""
    if not ts_a or not ts_b:
        return 0.5, "missing_timestamp"
    try:
        da = datetime.fromisoformat(str(ts_a).replace("Z", "+00:00"))
        db = datetime.fromisoformat(str(ts_b).replace("Z", "+00:00"))
        delta_h = abs((da - db).total_seconds()) / 3600.0
        score = math.exp(-delta_h / half_life_hours)
        return float(score), f"delta_{delta_h:.1f}h"
    except Exception:
        return 0.5, "unparseable_timestamp"


class HybridDuplicateDetector:
    """Proposed context-aware cross-lingual duplicate detector with FAISS ANN retrieval."""

    def __init__(
        self,
        semantic_model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        use_semantic: bool = True,
    ) -> None:
        self.preprocessor = MultilingualPreprocessor(
            PreprocessingConfig(mode="classical", transliterate_hinglish=True, remove_stopwords=True)
        )
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=12000, sublinear_tf=True)
        self.semantic_model_name = semantic_model_name
        self.use_semantic = use_semantic
        self._embedder = None
        self._emb_cache: dict[str, np.ndarray] = {}
        self.records: list[dict[str, Any]] = []
        self.tfidf_matrix = None
        self.sem_matrix: np.ndarray | None = None
        self.faiss_index = None
        self.bm25: BM25Retriever | None = None
        # Tuned weights emphasizing multilingual semantics + incident/category compatibility
        self.weights = {
            "semantic": 0.50,
            "lexical": 0.14,
            "category": 0.14,
            "location": 0.14,
            "temporal": 0.08,
        }
        self.weight_clf: LogisticRegression | None = None

    def _get_embedder(self):
        if self._embedder is None and self.use_semantic:
            import os
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            os.environ.setdefault("OMP_NUM_THREADS", "1")
            from sentence_transformers import SentenceTransformer

            try:
                self._embedder = SentenceTransformer(self.semantic_model_name, local_files_only=True)
            except Exception:
                self._embedder = SentenceTransformer(self.semantic_model_name)
        return self._embedder

    def encode_semantic(self, texts: list[str]) -> np.ndarray:
        embedder = self._get_embedder()
        if embedder is None:
            return np.zeros((len(texts), 1), dtype=np.float32)
        missing = [t for t in texts if t not in self._emb_cache]
        if missing:
            new_embs = embedder.encode(missing, normalize_embeddings=True, show_progress_bar=False)
            for t, vec in zip(missing, new_embs):
                self._emb_cache[t] = np.asarray(vec, dtype=np.float32)
        return np.vstack([self._emb_cache[t] for t in texts]).astype(np.float32)

    def index_complaints(self, records: list[dict[str, Any]]) -> None:
        """Index existing complaints for fast ANN + lexical + metadata duplicate retrieval."""
        self.records = records
        if not records:
            return
        norm_texts = [self.preprocessor.process(r["text"]).model_input_text for r in records]
        raw_texts = [r["text"] for r in records]
        self.tfidf_matrix = self.tfidf.fit_transform(norm_texts)
        self.bm25 = BM25Retriever(norm_texts)

        if self.use_semantic:
            # Lazy-encode semantic FAISS index on first find_duplicates() call for instant API startup
            self.sem_matrix = None
            self.faiss_index = None

    def add_complaint(self, record: dict[str, Any]) -> None:
        """Dynamically add a newly analyzed complaint to the live retrieval index without restarting."""
        if not record.get("text"):
            return
        # Avoid duplicate ID insertion
        cid = record.get("complaint_id")
        if cid and any(r.get("complaint_id") == cid for r in self.records):
            return
        self.records.append(record)
        norm_text = self.preprocessor.process(record["text"]).model_input_text
        if self.tfidf_matrix is None:
            self.tfidf_matrix = self.tfidf.fit_transform([norm_text])
        else:
            from scipy.sparse import vstack
            self.tfidf_matrix = vstack([self.tfidf_matrix, self.tfidf.transform([norm_text])])
        if self.use_semantic and self.faiss_index is not None:
            emb = self.encode_semantic([record["text"]])
            self.faiss_index.add(emb)
            if self.sem_matrix is not None:
                self.sem_matrix = np.vstack([self.sem_matrix, emb])

    def update_record_incident(self, complaint_id: str, incident_id: str | None = None, incident_status: str | None = None) -> None:
        for r in self.records:
            if r.get("complaint_id") == complaint_id or (incident_id and r.get("incident_id") == incident_id and incident_status):
                if incident_id and r.get("complaint_id") == complaint_id:
                    r["incident_id"] = incident_id
                if incident_status:
                    r["incident_status"] = incident_status

    def _ensure_semantic_index(self) -> None:
        if self.use_semantic and self.faiss_index is None and self.records:
            raw_texts = [r["text"] for r in self.records]
            self.sem_matrix = self.encode_semantic(raw_texts)
            dim = self.sem_matrix.shape[1]
            self.faiss_index = faiss.IndexFlatIP(dim)
            self.faiss_index.add(self.sem_matrix)

    def pairwise_features(
        self,
        text_a: str,
        text_b: str,
        cat_a: str | None = None,
        cat_b: str | None = None,
        cat_conf_a: float = 1.0,
        cat_conf_b: float = 1.0,
        loc_a: str | None = None,
        loc_b: str | None = None,
        ts_a: str | None = None,
        ts_b: str | None = None,
        sem_sim: float | None = None,
    ) -> dict[str, Any]:
        pa = self.preprocessor.process(text_a).model_input_text
        pb = self.preprocessor.process(text_b).model_input_text

        # Lexical similarity (Jaccard + char 3-gram + TF-IDF cosine if fitted)
        jac = jaccard_similarity(pa, pb)
        cng = char_ngram_similarity(text_a, text_b, n=3)
        if self.tfidf_matrix is not None:
            va = self.tfidf.transform([pa])
            vb = self.tfidf.transform([pb])
            tfidf_cos = float(cosine_similarity(va, vb)[0, 0])
        else:
            tfidf_cos = 0.0
        lexical = 0.5 * tfidf_cos + 0.25 * jac + 0.25 * cng

        if sem_sim is None:
            if self.use_semantic:
                embs = self.encode_semantic([text_a, text_b])
                sem_sim = float(np.dot(embs[0], embs[1]))
            else:
                sem_sim = lexical

        # Soft category compatibility handling prediction uncertainty
        if cat_a and cat_b:
            if cat_a.strip().lower() == cat_b.strip().lower():
                cat_compat = 1.0
                cat_status = "category_match"
            elif min(cat_conf_a, cat_conf_b) < 0.55:
                cat_compat = 0.4  # uncertain prediction: do not blindly hard-reject
                cat_status = "category_uncertain"
            else:
                cat_compat = 0.0
                cat_status = "category_mismatch"
        else:
            cat_compat = 0.5
            cat_status = "missing_category"

        inc_compat, inc_status = compute_incident_compatibility(pa, pb)
        loc_compat, loc_status = compute_location_compatibility(loc_a, loc_b)
        temp_prox, temp_status = compute_temporal_proximity(ts_a, ts_b)

        return {
            "semantic": max(0.0, min(1.0, float(sem_sim))),
            "lexical": max(0.0, min(1.0, float(lexical))),
            "tfidf_cosine": tfidf_cos,
            "jaccard": jac,
            "char_ngram": cng,
            "category": cat_compat,
            "category_status": cat_status,
            "incident": inc_compat,
            "incident_status": inc_status,
            "location": loc_compat,
            "location_status": loc_status,
            "temporal": temp_prox,
            "temporal_status": temp_status,
        }

    def score_pair(self, feats: dict[str, Any]) -> float:
        if self.weight_clf is not None:
            x = np.array([[feats["semantic"], feats["lexical"], feats["category"], feats["location"], feats["temporal"]]])
            prob = float(self.weight_clf.predict_proba(x)[0, 1])
            if feats["location_status"] == "location_mismatch":
                prob *= 0.25
            if feats.get("incident_status") == "incident_mismatch" or feats.get("category_status") == "category_mismatch":
                prob *= 0.40
            return prob

        score = (
            self.weights["semantic"] * feats["semantic"]
            + self.weights["lexical"] * feats["lexical"]
            + self.weights["category"] * feats["category"]
            + self.weights["location"] * feats["location"]
            + self.weights["temporal"] * feats["temporal"]
        )
        # Penalty for incompatible locations
        if feats["location_status"] == "location_mismatch":
            score *= 0.25
        # Penalty for incompatible incident types or confident category mismatch
        if feats.get("incident_status") == "incident_mismatch":
            score *= 0.40
        elif feats.get("category_status") == "category_mismatch":
            score *= 0.55
        # Prevent location similarity alone from inflating unrelated complaints
        if feats["semantic"] < 0.35 and feats["lexical"] < 0.25:
            score = min(score, 0.35)
        return float(max(0.0, min(1.0, score)))

    def fit_weights(self, pairs_feats: list[dict[str, Any]], labels: list[int]) -> dict[str, float]:
        """Learn feature weights on validation pairs without touching test data."""
        X = np.array([[f["semantic"], f["lexical"], f["category"], f["location"], f["temporal"]] for f in pairs_feats])
        y = np.asarray(labels, dtype=int)
        clf = LogisticRegression(C=2.0, random_state=42)
        clf.fit(X, y)
        self.weight_clf = clf
        coefs = clf.coef_[0]
        return {
            "semantic": round(float(coefs[0]), 4),
            "lexical": round(float(coefs[1]), 4),
            "category": round(float(coefs[2]), 4),
            "location": round(float(coefs[3]), 4),
            "temporal": round(float(coefs[4]), 4),
        }

    def find_duplicates(
        self,
        query_text: str,
        category: str | None = None,
        location: str | None = None,
        timestamp: str | None = None,
        top_k: int = 5,
        threshold: float = 0.48,
        query_id: str | None = None,
    ) -> dict[str, Any]:
        if not self.records:
            return {
                "potential_duplicates": [],
                "related_complaints": [],
                "status_message": "No registered complaints available for duplicate comparison.",
            }

        candidate_indices: list[int] = []
        sem_scores: dict[int, float] = {}

        if self.use_semantic:
            self._ensure_semantic_index()
        if self.use_semantic and self.faiss_index is not None:
            q_emb = self.encode_semantic([query_text])
            k_search = min(len(self.records), max(top_k * 6, 30))
            dists, idxs = self.faiss_index.search(q_emb, k_search)
            for dist, idx in zip(dists[0], idxs[0]):
                if idx >= 0:
                    candidate_indices.append(int(idx))
                    sem_scores[int(idx)] = float(dist)
        else:
            q_norm = self.preprocessor.process(query_text).model_input_text
            sims = cosine_similarity(self.tfidf.transform([q_norm]), self.tfidf_matrix)[0]
            top_idxs = np.argsort(-sims)[: min(len(self.records), max(top_k * 6, 30))]
            candidate_indices = [int(i) for i in top_idxs]

        q_clean = query_text.strip().lower()
        potential_duplicates: list[dict[str, Any]] = []
        related_complaints: list[dict[str, Any]] = []

        for idx in candidate_indices:
            rec = self.records[idx]
            if rec.get("incident_status") == "Resolved":
                continue
            if query_id and rec.get("complaint_id") == query_id:
                continue
            if rec["text"].strip().lower() == q_clean:
                continue
            feats = self.pairwise_features(
                text_a=query_text,
                text_b=rec["text"],
                cat_a=category,
                cat_b=rec.get("category"),
                cat_conf_a=1.0,
                cat_conf_b=float(rec.get("category_confidence", 1.0)),
                loc_a=location,
                loc_b=rec.get("location"),
                ts_a=timestamp,
                ts_b=rec.get("timestamp"),
                sem_sim=sem_scores.get(idx),
            )
            hybrid_score = self.score_pair(feats)
            is_dup = (
                (hybrid_score >= threshold)
                and (feats["location_status"] != "location_mismatch")
                and (feats["incident_status"] != "incident_mismatch")
                and (feats["semantic"] >= 0.40 or not self.use_semantic)
            )
            item = {
                "complaint_id": rec.get("complaint_id", str(idx)),
                "incident_id": rec.get("incident_id"),
                "incident_status": rec.get("incident_status", "Open"),
                "source_type": rec.get("source_type", "Individual complaint submission"),
                "text": rec["text"],
                "language": rec.get("language", "unknown"),
                "category": rec.get("category", "unknown"),
                "location": rec.get("location"),
                "timestamp": rec.get("timestamp"),
                "similarity_score": round(hybrid_score, 4),
                "is_likely_duplicate": is_dup,
                "evidence": {
                    "semantic_similarity": round(feats["semantic"], 3),
                    "lexical_similarity": round(feats["lexical"], 3),
                    "category_match": feats["category"] == 1.0,
                    "category_status": feats["category_status"],
                    "incident_status": feats["incident_status"],
                    "location_status": feats["location_status"],
                    "location_compatibility": round(feats["location"], 3),
                    "temporal_status": feats["temporal_status"],
                    "temporal_proximity": round(feats["temporal"], 3),
                },
            }
            if is_dup:
                potential_duplicates.append(item)
            elif feats["semantic"] >= 0.35 or hybrid_score >= threshold * 0.6:
                related_complaints.append(item)

        potential_duplicates.sort(key=lambda r: r["similarity_score"], reverse=True)
        related_complaints.sort(key=lambda r: r["similarity_score"], reverse=True)
        p_dups = potential_duplicates[:top_k]
        msg = None if p_dups else "No potential duplicate complaints found."
        return {
            "potential_duplicates": p_dups,
            "related_complaints": related_complaints[:top_k],
            "status_message": msg,
        }
