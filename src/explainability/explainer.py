"""Explainable NLP: linear contributions, LIME, Integrated Gradients, and counterfactuals."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch


def explain_linear_prediction(
    pipeline_or_vectorizer,
    classifier,
    text: str,
    class_names: list[str],
    top_k: int = 8,
) -> dict[str, Any]:
    """Compute exact per-feature contributions (w_k * x_k) for linear classifiers."""
    X = pipeline_or_vectorizer.transform([text])
    probs = None
    if hasattr(classifier, "predict_proba"):
        probs = classifier.predict_proba(X)[0]
    elif hasattr(classifier, "decision_function"):
        df = classifier.decision_function(X)[0]
        exp = np.exp(df - np.max(df))
        probs = exp / exp.sum()

    pred_idx = int(np.argmax(probs)) if probs is not None else int(classifier.predict(X)[0])
    feature_names = pipeline_or_vectorizer.get_feature_names_out()

    if hasattr(classifier, "coef_"):
        coef = classifier.coef_[pred_idx] if classifier.coef_.ndim > 1 else classifier.coef_[0]
    elif hasattr(classifier, "calibrated_classifiers_"):
        # Average linear coefficients across CalibratedClassifierCV folds so explanations match the deployed model
        coefs = [
            cc.estimator.coef_[pred_idx] if cc.estimator.coef_.ndim > 1 else cc.estimator.coef_[0]
            for cc in classifier.calibrated_classifiers_
            if hasattr(cc.estimator, "coef_")
        ]
        if not coefs:
            return {"predicted_class": class_names[pred_idx], "important_terms": []}
        coef = np.mean(coefs, axis=0)
    elif hasattr(classifier, "feature_log_prob_"):
        # MultinomialNB log-odds against mean other classes
        lp = classifier.feature_log_prob_
        other = np.delete(lp, pred_idx, axis=0).mean(axis=0)
        coef = lp[pred_idx] - other
    else:
        return {"predicted_class": class_names[pred_idx], "important_terms": []}

    row = X.toarray()[0]
    nz = np.where(row != 0)[0]
    contribs = [(str(feature_names[i]), float(row[i] * coef[i])) for i in nz]
    contribs.sort(key=lambda item: abs(item[1]), reverse=True)

    return {
        "method": "linear_feature_attribution",
        "predicted_class": class_names[pred_idx],
        "important_terms": [
            {"term": term, "weight": round(val, 4), "direction": "positive" if val >= 0 else "negative"}
            for term, val in contribs[:top_k]
        ],
    }


def explain_with_lime(
    predict_proba_fn: Callable[[list[str]], np.ndarray],
    text: str,
    class_names: list[str],
    num_features: int = 8,
    num_samples: int = 200,
) -> list[dict[str, Any]]:
    """Run LIME local surrogate explanation on a text classifier."""
    from lime.lime_text import LimeTextExplainer

    explainer = LimeTextExplainer(class_names=class_names, random_state=42)
    exp = explainer.explain_instance(text, predict_proba_fn, num_features=num_features, num_samples=num_samples)
    return [
        {"term": word, "weight": round(float(w), 4), "direction": "positive" if w >= 0 else "negative"}
        for word, w in exp.as_list()
    ]


def integrated_gradients_embedding(
    model: torch.nn.Module,
    token_ids: torch.Tensor,
    target_class: int,
    steps: int = 20,
) -> np.ndarray:
    """Compute Integrated Gradients attribution over token embeddings for PyTorch sequence models."""
    model.eval()
    device = next(model.parameters()).device
    token_ids = token_ids.to(device)

    emb_layer = model.embedding
    with torch.no_grad():
        input_emb = emb_layer(token_ids)
    baseline_emb = torch.zeros_like(input_emb)

    total_grad = torch.zeros_like(input_emb)
    for alpha in np.linspace(0.0, 1.0, steps + 1)[1:]:
        interp = (baseline_emb + float(alpha) * (input_emb - baseline_emb)).detach().requires_grad_(True)
        logits = model.forward_from_embeddings(interp)
        score = logits[0, target_class]
        model.zero_grad()
        score.backward()
        if interp.grad is not None:
            total_grad += interp.grad.detach()

    avg_grad = total_grad / steps
    ig = (input_emb - baseline_emb) * avg_grad
    token_attr = ig.sum(dim=-1).squeeze(0).detach().cpu().numpy()
    return token_attr


def counterfactual_leave_one_out(
    predict_proba_fn: Callable[[list[str]], np.ndarray],
    text: str,
    class_names: list[str],
    max_tokens: int = 12,
) -> list[dict[str, Any]]:
    """Measure prediction probability drop when each token is removed (counterfactual sensitivity)."""
    tokens = text.split()
    if len(tokens) < 2:
        return []
    base_probs = predict_proba_fn([text])[0]
    pred_idx = int(np.argmax(base_probs))
    base_conf = float(base_probs[pred_idx])

    candidates = []
    variants = []
    kept_tokens = tokens[:max_tokens]
    for i in range(len(kept_tokens)):
        mod_text = " ".join(tokens[:i] + tokens[i + 1 :])
        variants.append(mod_text)

    var_probs = predict_proba_fn(variants)
    for i, tok in enumerate(kept_tokens):
        new_pred = int(np.argmax(var_probs[i]))
        delta = base_conf - float(var_probs[i, pred_idx])
        candidates.append(
            {
                "removed_token": tok,
                "confidence_drop": round(delta, 4),
                "flipped_prediction": new_pred != pred_idx,
                "new_class": class_names[new_pred],
            }
        )
    candidates.sort(key=lambda c: c["confidence_drop"], reverse=True)
    return candidates[:6]
