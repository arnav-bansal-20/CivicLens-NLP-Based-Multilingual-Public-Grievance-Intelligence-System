"""Evaluation metrics for classification, urgency, duplicate detection, and NER."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    per_p, per_r, per_f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names))), zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names)))).tolist()
    per_class = {
        name: {
            "precision": round(float(per_p[i]), 4),
            "recall": round(float(per_r[i]), 4),
            "f1": round(float(per_f1[i]), 4),
            "support": int(support[i]),
        }
        for i, name in enumerate(class_names)
    }
    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def compute_urgency_metrics(y_true: np.ndarray, y_pred: np.ndarray, critical_id: int = 3) -> dict[str, Any]:
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    crit_mask = y_true == critical_id
    pred_crit_mask = y_pred == critical_id
    crit_recall = float((y_pred[crit_mask] == critical_id).mean()) if crit_mask.sum() > 0 else 0.0
    crit_prec = float((y_true[pred_crit_mask] == critical_id).mean()) if pred_crit_mask.sum() > 0 else 0.0
    under_prioritization_rate = float((y_pred < y_true).mean())
    ordinal_mae = float(np.abs(y_pred - y_true).mean())
    return {
        "macro_f1": round(macro_f1, 4),
        "critical_recall": round(crit_recall, 4),
        "critical_precision": round(crit_prec, 4),
        "under_prioritization_rate": round(under_prioritization_rate, 4),
        "ordinal_mae": round(ordinal_mae, 4),
    }


def compute_duplicate_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y_pred = (scores >= threshold).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    pr_auc = float(average_precision_score(y_true, scores)) if len(set(y_true)) > 1 else 0.0
    return {
        "precision": round(float(p), 4),
        "recall": round(float(r), 4),
        "f1": round(float(f1), 4),
        "pr_auc": round(pr_auc, 4),
    }
