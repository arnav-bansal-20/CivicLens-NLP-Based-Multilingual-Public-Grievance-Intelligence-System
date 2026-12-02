"""Urgency prediction models: Keyword baseline, TF-IDF, and Ordinal Cost-Sensitive Hybrid Classifier."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MaxAbsScaler

from src.urgency.features import URGENCY_FEATURE_NAMES, batch_extract_urgency_features, extract_urgency_features

URGENCY_LABELS = ["Low", "Medium", "High", "Critical"]
URGENCY_TO_ID = {lbl: i for i, lbl in enumerate(URGENCY_LABELS)}


def weak_urgency_label(text: str) -> int:
    """Context-aware weak supervision for bootstrapping training data (never used as test ground truth)."""
    feats = extract_urgency_features(text)
    active_haz, active_sev, neg_haz, _, vuln, disrupt, scale, dur_log, _, _ = feats
    # Negated hazards (e.g. 'no fire anymore') map to Medium repair rather than Critical
    if active_sev >= 1 and (vuln >= 1 or active_haz >= 2):
        return URGENCY_TO_ID["Critical"]
    if active_sev >= 1:
        return URGENCY_TO_ID["Critical"] if vuln >= 1 else URGENCY_TO_ID["High"]
    if disrupt >= 1 and (dur_log >= np.log1p(72) or scale >= 1):
        return URGENCY_TO_ID["Critical"] if (dur_log >= np.log1p(72) and scale >= 1) else URGENCY_TO_ID["High"]
    if active_haz >= 1 or dur_log >= np.log1p(48):
        return URGENCY_TO_ID["High"]
    if neg_haz >= 1 or disrupt >= 1 or any(k in text.lower() for k in ("garbage", "dump", "dirty", "blocked", "repair", "replacement", "kachra")):
        return URGENCY_TO_ID["Medium"]
    return URGENCY_TO_ID["Low"]


class KeywordUrgencyBaseline:
    """Simple keyword-only baseline (intentionally naive to negation for experimental comparison)."""

    def predict(self, texts: list[str]) -> np.ndarray:
        preds = []
        for t in texts:
            low = t.lower()
            if any(k in low for k in ("fire", "exposed", "live wire", "manhole", "collapse", "hospital", "school", "aag", "नंगा", "स्कूल")):
                preds.append(URGENCY_TO_ID["Critical"])
            elif any(k in low for k in ("leak", "overflow", "pothole", "dengue", "flooded", "लीक", "गड्ढा", "बदबू")):
                preds.append(URGENCY_TO_ID["High"])
            elif any(k in low for k in ("garbage", "kachra", "repair", "replacement", "कचरा")):
                preds.append(URGENCY_TO_ID["Medium"])
            else:
                preds.append(URGENCY_TO_ID["Low"])
        return np.array(preds, dtype=int)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        preds = self.predict(texts)
        probs = np.full((len(texts), 4), 0.05, dtype=np.float32)
        for i, p in enumerate(preds):
            probs[i, p] = 0.85
        return probs


def build_balanced_urgency_splits(train_df, val_df, per_class_cap: int = 500, seed: int = 42):
    """Sample a class-balanced urgency training & validation slice from real municipal splits."""
    import pandas as pd

    def _sample(df, cap):
        ys = np.array([weak_urgency_label(t) for t in df["text"]], dtype=int)
        df_u = df[["text"]].copy()
        df_u["y"] = ys
        parts = []
        for cls_id in (0, 1, 2, 3):
            sub = df_u[df_u["y"] == cls_id]
            if len(sub) > cap:
                sub = sub.sample(n=cap, random_state=seed)
            if not sub.empty:
                parts.append(sub)
        out = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed)
        return out["text"].tolist(), out["y"].to_numpy()

    return _sample(train_df, per_class_cap), _sample(val_df, max(150, per_class_cap // 3))


class HybridUrgencyClassifier:
    """Ordinal, cost-sensitive context-aware urgency model combining word+char TF-IDF with linguistic features."""

    def __init__(self, max_features: int = 4000, C: float = 1.5, ling_weight: float = 4.0) -> None:
        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=max_features, sublinear_tf=True)
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=max_features, sublinear_tf=True)
        self.scaler = MaxAbsScaler()
        self.ling_weight = ling_weight
        self.C = C
        # 3 ordinal binary classifiers: P(y >= 1), P(y >= 2), P(y >= 3)
        self.ordinal_clfs: list[LogisticRegression] = []
        self.thresholds: list[float] = [0.5, 0.5, 0.45]

    def _build_X(self, texts: list[str], fit: bool = False):
        if fit:
            Xw = self.word_vec.fit_transform(texts)
            Xc = self.char_vec.fit_transform(texts)
            Xl = self.scaler.fit_transform(batch_extract_urgency_features(texts)) * self.ling_weight
        else:
            Xw = self.word_vec.transform(texts)
            Xc = self.char_vec.transform(texts)
            Xl = self.scaler.transform(batch_extract_urgency_features(texts)) * self.ling_weight
        return hstack([Xw, Xc, csr_matrix(Xl)])

    def fit(self, texts: list[str], y: np.ndarray) -> "HybridUrgencyClassifier":
        X = self._build_X(texts, fit=True)
        self.ordinal_clfs = []
        for k in (1, 2, 3):
            y_bin = (y >= k).astype(int)
            if len(np.unique(y_bin)) < 2:
                y_bin = np.copy(y_bin)
                y_bin[0] = 1 - y_bin[0]
            clf = LogisticRegression(
                C=self.C,
                max_iter=800,
                class_weight="balanced",
                random_state=42,
            )
            clf.fit(X, y_bin)
            self.ordinal_clfs.append(clf)
        return self

    def tune_thresholds(self, val_texts: list[str], val_y: np.ndarray) -> list[float]:
        """Tune ordinal threshold tau_3 on validation set to maximize Critical recall without collapsing precision."""
        p_ge = self._predict_ge_probs(val_texts)
        best_score = -1.0
        best_t3 = 0.42
        for t3 in np.linspace(0.25, 0.65, 9):
            preds = self._decode_ordinal(p_ge, [self.thresholds[0], self.thresholds[1], float(t3)])
            crit_mask = val_y == 3
            crit_rec = float((preds[crit_mask] == 3).mean()) if crit_mask.sum() > 0 else 0.0
            under_rate = float((preds < val_y).mean())
            acc = float((preds == val_y).mean())
            score = 0.5 * acc + 0.35 * crit_rec - 0.15 * under_rate
            if score > best_score:
                best_score = score
                best_t3 = float(t3)
        self.thresholds = [self.thresholds[0], self.thresholds[1], round(best_t3, 3)]
        return self.thresholds

    def _predict_ge_probs(self, texts: list[str]) -> np.ndarray:
        X = self._build_X(texts, fit=False)
        return np.column_stack([clf.predict_proba(X)[:, 1] for clf in self.ordinal_clfs])

    def _decode_ordinal(self, p_ge: np.ndarray, thresholds: list[float]) -> np.ndarray:
        preds = np.zeros(len(p_ge), dtype=int)
        for i in range(len(p_ge)):
            if p_ge[i, 2] >= thresholds[2]:
                preds[i] = 3
            elif p_ge[i, 1] >= thresholds[1]:
                preds[i] = 2
            elif p_ge[i, 0] >= thresholds[0]:
                preds[i] = 1
            else:
                preds[i] = 0
        return preds

    def predict(self, texts: list[str]) -> np.ndarray:
        p_ge = self._predict_ge_probs(texts)
        return self._decode_ordinal(p_ge, self.thresholds)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        p_ge = self._predict_ge_probs(texts)
        p1, p2, p3 = p_ge[:, 0], np.minimum(p_ge[:, 0], p_ge[:, 1]), np.minimum(np.minimum(p_ge[:, 0], p_ge[:, 1]), p_ge[:, 2])
        probs = np.column_stack([1.0 - p1, p1 - p2, p2 - p3, p3])
        probs = np.clip(probs, 1e-6, 1.0)
        probs /= probs.sum(axis=1, keepdims=True)
        return probs

    def explain_context_signals(self, text: str) -> dict[str, float]:
        feats = extract_urgency_features(text)
        return {name: round(float(val), 3) for name, val in zip(URGENCY_FEATURE_NAMES, feats)}
