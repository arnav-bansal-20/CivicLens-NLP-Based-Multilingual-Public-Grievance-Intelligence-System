"""Uncertainty estimation, temperature scaling calibration, OOD detection, and selective abstention."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax


class TemperatureScaler:
    """Post-hoc probability calibration via single-parameter Temperature Scaling (Guo et al., 2017)."""

    def __init__(self) -> None:
        self.temperature: float = 1.0

    def fit(self, logits: np.ndarray, y_true: np.ndarray) -> float:
        def nll_loss(t_arr: np.ndarray) -> float:
            t = max(float(t_arr[0]), 0.05)
            probs = softmax(logits / t, axis=1)
            probs = np.clip(probs, 1e-12, 1.0)
            return float(-np.mean(np.log(probs[np.arange(len(y_true)), y_true])))

        res = minimize(nll_loss, x0=np.array([1.0]), bounds=[(0.1, 10.0)], method="L-BFGS-B")
        self.temperature = float(res.x[0])
        return self.temperature

    def calibrate_probs(self, probs_or_logits: np.ndarray, is_logits: bool = False) -> np.ndarray:
        if is_logits:
            return softmax(probs_or_logits / self.temperature, axis=1)
        log_p = np.log(np.clip(probs_or_logits, 1e-12, 1.0))
        return softmax(log_p / self.temperature, axis=1)


def prediction_entropy(probs: np.ndarray) -> np.ndarray:
    """Compute Shannon entropy H(p) = -sum(p * log(p)) per sample."""
    p = np.clip(probs, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    """Compute ECE, Brier score, and reliability diagram bin statistics."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_stats = []
    n = len(y_true)
    for b_low, b_high in zip(bins[:-1], bins[1:]):
        mask = (confidences > b_low) & (confidences <= b_high)
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(accuracies[mask].mean())
            conf = float(confidences[mask].mean())
            ece += (cnt / max(n, 1)) * abs(acc - conf)
            bin_stats.append(
                {
                    "bin_low": round(float(b_low), 2),
                    "bin_high": round(float(b_high), 2),
                    "count": cnt,
                    "accuracy": round(acc, 4),
                    "confidence": round(conf, 4),
                }
            )
        else:
            bin_stats.append(
                {
                    "bin_low": round(float(b_low), 2),
                    "bin_high": round(float(b_high), 2),
                    "count": 0,
                    "accuracy": None,
                    "confidence": None,
                }
            )

    # Multiclass Brier score
    n_classes = probs.shape[1]
    one_hot = np.eye(n_classes)[y_true]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    return {"ece": round(float(ece), 4), "brier_score": round(brier, 4), "bins": bin_stats}


def risk_coverage_curve(probs: np.ndarray, y_true: np.ndarray, thresholds: list[float] | None = None) -> list[dict[str, float]]:
    """Evaluate accuracy vs coverage trade-off across confidence rejection thresholds."""
    if thresholds is None:
        thresholds = [0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9]
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == y_true).astype(float)

    curve = []
    for th in thresholds:
        accepted = conf >= th
        cov = float(accepted.mean())
        if accepted.sum() > 0:
            acc = float(correct[accepted].mean())
            risk = 1.0 - acc
        else:
            acc = 1.0
            risk = 0.0
        curve.append(
            {
                "threshold": round(float(th), 2),
                "coverage": round(cov, 4),
                "selective_accuracy": round(acc, 4),
                "risk": round(risk, 4),
            }
        )
    return curve


def evaluate_human_review_decision(
    calibrated_probs: np.ndarray,
    urgency_label: str,
    ood_score: float = 0.0,
    conf_threshold: float = 0.55,
    entropy_threshold: float = 1.50,
    ood_threshold: float = 0.85,
) -> dict[str, Any]:
    """Determine whether a complaint requires human review and explain why."""
    max_conf = float(np.max(calibrated_probs))
    ent = float(prediction_entropy(calibrated_probs.reshape(1, -1))[0])
    reasons = []

    if max_conf < conf_threshold:
        reasons.append(f"Low calibrated confidence ({max_conf:.2f} < {conf_threshold:.2f})")
    if ent > entropy_threshold:
        reasons.append(f"High prediction entropy ({ent:.2f} > {entropy_threshold:.2f})")
    if ood_score > ood_threshold:
        reasons.append(f"Potential out-of-distribution / unseen complaint pattern (OOD={ood_score:.2f})")
    if urgency_label == "Critical":
        reasons.append("Critical safety urgency requires mandatory human verification")

    needs_review = len(reasons) > 0
    return {
        "requires_human_review": needs_review,
        "status_label": "Human review required" if needs_review else "Auto-routable",
        "calibrated_confidence": round(max_conf, 4),
        "entropy": round(ent, 4),
        "ood_score": round(float(ood_score), 4),
        "reasons": reasons,
    }
