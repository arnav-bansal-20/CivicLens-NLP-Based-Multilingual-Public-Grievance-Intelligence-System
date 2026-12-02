"""Context-aware linguistic feature extraction for urgency prediction."""

from __future__ import annotations

import re
import numpy as np

from src.preprocessing.pipeline import DURATION_PATTERN, NEGATION_TOKENS, tokenize_multilingual

HAZARD_KEYWORDS = {
    "fire", "aag", "आग", "spark", "sparking", "shock", "electrocution",
    "exposed", "nanga", "नंगा", "live", "hanging", "collapse", "collapsed",
    "falling", "fallen", "gira", "गिरा", "manhole", "open", "flooded",
    "accident", "injury", "slipping", "dangerous", "dangerously", "toxic",
    "gas", "leak", "leaking", "लीक", "burst", "broken", "toota",
}

SEVERE_HAZARDS = {
    "fire", "aag", "आग", "shock", "electrocution", "exposed", "nanga", "नंगा",
    "live", "collapse", "collapsed", "manhole", "toxic", "gas", "hanging", "accident",
}

VULNERABLE_CUES = {
    "school", "schoolchildren", "children", "kids", "students", "hospital",
    "patients", "elderly", "senior", "pregnant", "clinic", "primary",
    "स्कूल", "अस्पताल", "बच्चे", "bacche",
}

ESSENTIAL_DISRUPTION_CUES = {
    "water", "paani", "pani", "पानी", "drinking", "electricity", "bijli", "बिजली",
    "sewage", "drain", "garbage", "kachra", "कचरा", "dengue", "malaria",
}

SCALE_CUES = {
    "families", "parivar", "परिवार", "residents", "hundreds", "many", "entire",
    "whole", "ward", "area", "all", "everyone",
}

URGENCY_FEATURE_NAMES = [
    "active_hazard_count",
    "active_severe_hazard_count",
    "negated_hazard_count",
    "negation_present",
    "vulnerable_cue_count",
    "essential_disruption_count",
    "scale_cue_count",
    "duration_hours_log",
    "has_quantity_number",
    "exclamation_count",
]


def _estimate_duration_hours(text: str) -> float:
    max_hours = 0.0
    for m in DURATION_PATTERN.finditer(text):
        s = m.group(0).lower()
        num_m = re.search(r"(\d+)", s)
        val = float(num_m.group(1)) if num_m else 1.0
        if any(u in s for u in ("week", "wk", "hafte", "हफ्ते")):
            hrs = val * 24 * 7
        elif any(u in s for u in ("month", "mth", "mahine", "महीने")):
            hrs = val * 24 * 30
        elif any(u in s for u in ("day", "din", "dino", "दिन")):
            hrs = val * 24
        elif any(u in s for u in ("hour", "hr", "ghante", "घंटे", "morning", "subah", "सुबह")):
            hrs = max(val, 4.0)
        else:
            hrs = val * 24
        max_hours = max(max_hours, hrs)
    return max_hours


def extract_urgency_features(text: str) -> np.ndarray:
    """Extract 10-dimensional context-aware linguistic features with negation scope handling."""
    if not text or not text.strip():
        return np.zeros(len(URGENCY_FEATURE_NAMES), dtype=np.float32)

    tokens = [t.lower() for t in tokenize_multilingual(text)]
    active_haz = 0
    active_severe = 0
    negated_haz = 0
    neg_present = 0

    for i, tok in enumerate(tokens):
        if tok in NEGATION_TOKENS:
            neg_present = 1
        if tok in HAZARD_KEYWORDS:
            # Check 4-token backward window and 2-token forward window for negation (e.g. "no fire anymore")
            window = tokens[max(0, i - 4) : min(len(tokens), i + 3)]
            is_negated = any(w in NEGATION_TOKENS for w in window)
            if is_negated:
                negated_haz += 1
            else:
                active_haz += 1
                if tok in SEVERE_HAZARDS:
                    active_severe += 1

    vuln_count = sum(1 for t in tokens if t in VULNERABLE_CUES)
    disrupt_count = sum(1 for t in tokens if t in ESSENTIAL_DISRUPTION_CUES)
    scale_count = sum(1 for t in tokens if t in SCALE_CUES)
    dur_hours = _estimate_duration_hours(text)
    dur_log = float(np.log1p(dur_hours))
    has_qty = 1.0 if re.search(r"\b\d{2,}\b", text) else 0.0
    excl = float(min(text.count("!"), 5))

    return np.array(
        [
            float(active_haz),
            float(active_severe),
            float(negated_haz),
            float(neg_present),
            float(vuln_count),
            float(disrupt_count),
            float(scale_count),
            dur_log,
            has_qty,
            excl,
        ],
        dtype=np.float32,
    )


def batch_extract_urgency_features(texts: list[str]) -> np.ndarray:
    return np.vstack([extract_urgency_features(t) for t in texts])
