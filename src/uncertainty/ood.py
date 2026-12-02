"""Experimentally justified Out-of-Distribution (OOD) detection via word-level TF-IDF centroid distance."""

from __future__ import annotations

import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CIVIC_DOMAIN_ANCHORS = {
    "water", "paani", "pani", "pipeline", "pipe", "tap", "leak", "leaking",
    "electricity", "electrical", "wire", "streetlight", "light", "transformer", "pole", "power",
    "road", "pothole", "footpath", "sidewalk", "street", "bridge", "traffic", "signal",
    "garbage", "waste", "trash", "dump", "sanitation", "sweeping", "kachra",
    "sewage", "sewer", "drain", "manhole", "overflow", "stormwater",
    "tree", "branch", "park", "dengue", "mosquito", "dog", "stray",
    "पानी", "पाइपलाइन", "बिजली", "तार", "सड़क", "गड्ढा", "कचरा", "सीवर", "नाला",
}


class TfidfCentroidOOD:
    """Computes OOD distance = 1 - max_c cos(x, centroid_c) on word-level TF-IDF, calibrated at 99.5th val percentile."""

    def __init__(self, percentile: float = 99.5) -> None:
        self.percentile = percentile
        self.word_vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 1), sublinear_tf=True)
        self.centroids: np.ndarray | None = None
        self.threshold: float = 0.96

    def fit(self, train_texts: list[str], y: np.ndarray, val_texts: list[str] | None = None) -> "TfidfCentroidOOD":
        X_tr = self.word_vec.fit_transform(train_texts)
        classes = np.unique(y)
        cents = []
        for c in classes:
            mask = y == c
            mean_vec = np.asarray(X_tr[mask].mean(axis=0)).ravel()
            norm = np.linalg.norm(mean_vec)
            if norm > 0:
                mean_vec = mean_vec / norm
            cents.append(mean_vec)
        self.centroids = np.vstack(cents)

        if val_texts:
            val_scores = self.score_texts(val_texts)
            self.threshold = float(min(0.985, max(0.96, np.percentile(val_scores, self.percentile))))
        return self

    def score_texts(self, texts: list[str]) -> np.ndarray:
        assert self.centroids is not None
        X = self.word_vec.transform(texts)
        sims = cosine_similarity(X, self.centroids)
        max_sim = np.max(sims, axis=1)
        scores = np.clip(1.0 - max_sim, 0.0, 1.0)
        # Civic domain anchor check: complaints with explicit civic infrastructure terms are in-domain
        for i, t in enumerate(texts):
            toks = set(re.findall(r"[\w\u0900-\u097F]+", t.lower()))
            if toks & CIVIC_DOMAIN_ANCHORS:
                scores[i] = min(scores[i], 0.65)
        return scores
