"""Named Entity Recognition and Information Extraction (Rules + Gazetteers + CRF)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from src.preprocessing.pipeline import DURATION_PATTERN, QUANTITY_PATTERN, tokenize_multilingual


ENTITY_COLORS = {
    "LOCATION": "#3b82f6",
    "LANDMARK": "#6366f1",
    "INCIDENT": "#ef4444",
    "ORGANIZATION": "#8b5cf6",
    "INFRASTRUCTURE": "#f59e0b",
    "DATE": "#10b981",
    "TIME": "#14b8a6",
    "DURATION": "#06b6d4",
    "QUANTITY": "#ec4899",
    "AFFECTED_POPULATION": "#f97316",
    "REQUIRED_ASSISTANCE": "#84cc16",
}

GAZETTEER_LOCATIONS = {
    "indiranagar", "koramangala", "whitefield", "jayanagar", "malleshwaram",
    "yelahanka", "hebbal", "shivajinagar", "btm layout", "hsr layout",
    "rajouri garden", "gandhi nagar", "bengaluru", "bangalore", "delhi",
    "mumbai", "manhattan", "brooklyn", "queens", "bronx", "staten island",
    "sector 4", "sector 2", "4th block", "3rd block", "2nd stage", "ward 45",
    "इंदिरानगर", "मल्लेश्वरम", "राजौरी गार्डन", "गांधी नगर", "कोरमंगला", "व्हाइटफील्ड",
}

GAZETTEER_LANDMARKS = {
    "government primary school gate", "government primary school", "primary school gate",
    "govt school gate", "district hospital emergency gate", "district hospital",
    "apollo pharmacy", "अपोलो फार्मेसी",
    "school", "primary school", "govt school", "hospital",
    "bus stop", "railway station", "metro station", "park", "lake", "flyover",
    "market", "temple", "mosque", "church", "college",
    "सरकारी स्कूल", "बस स्टॉप", "अस्पताल", "स्टेशन",
}

LANDMARK_COMPOUND_PATTERN = re.compile(
    r"\b(?:government|govt\.?|public|central|district|primary|high)\s+(?:primary\s+)?(?:school|hospital|college|clinic|market)(?:\s+(?:gate|building|compound))?\b",
    re.IGNORECASE,
)

GAZETTEER_INFRASTRUCTURE = {
    "pipeline", "water pipeline", "main pipeline", "streetlight", "street light",
    "transformer", "transformer box", "electrical wire", "wire", "pole",
    "manhole", "sewage", "drain", "road", "main road", "pothole", "footpath",
    "garbage bin", "water tank", "पाइपलाइन", "बिजली के खंभे", "खंभे", "तार",
    "सड़क", "गड्ढा", "नाला", "तालाब",
}

GAZETTEER_ORGANIZATIONS = {
    "bbmp", "bwssb", "bescom", "bmtc", "mcd", "ndmc", "brihanmumbai",
    "nyc311", "dot", "dep", "dsny", "nypd", "fdny", "municipality", "corporation",
}

GAZETTEER_POPULATIONS = {
    "schoolchildren", "school children", "children", "kids", "students",
    "patients", "elderly", "senior citizens", "families", "residents",
    "commuters", "pedestrians", "parivar", "bacche", "log", "परिवार", "बच्चे",
}

GAZETTEER_ASSISTANCE = {
    "replacement", "repair", "ambulance", "fire brigade", "police",
    "cleaning", "restoration", "inspection", "barricade", "fogging",
}

DATE_PATTERN = re.compile(
    r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|yesterday|today|tomorrow|kal|aaj|कल|आज)\b",
    re.IGNORECASE,
)
TIME_PATTERN = re.compile(
    r"\b(?:\d{1,2}:\d{2}\s*(?:am|pm)?|morning|evening|night|afternoon|subah|raat|shaam|सुबह|रात|शाम)\b",
    re.IGNORECASE,
)


@dataclass
class ExtractedEntity:
    text: str
    label: str
    start: int
    end: int
    source: str = "rule"

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "label": self.label,
            "start": self.start,
            "end": self.end,
            "source": self.source,
            "color": ENTITY_COLORS.get(self.label, "#64748b"),
        }


def token_to_crf_features(tokens: list[str], idx: int) -> dict[str, Any]:
    """Extract rich orthographic, lexical, and context features for BIO-CRF NER."""
    word = tokens[idx]
    low = word.lower()
    is_dev = any("\u0900" <= c <= "\u097F" for c in word)
    feats: dict[str, Any] = {
        "bias": 1.0,
        "word.lower": low,
        "word.isupper": word.isupper(),
        "word.istitle": word.istitle(),
        "word.isdigit": word.isdigit(),
        "word.is_devanagari": is_dev,
        "word.len": len(word),
        "prefix2": low[:2],
        "prefix3": low[:3],
        "suffix2": low[-2:],
        "suffix3": low[-3:],
        "in_loc_gaz": low in GAZETTEER_LOCATIONS,
        "in_infra_gaz": low in GAZETTEER_INFRASTRUCTURE,
    }
    if idx > 0:
        prev_w = tokens[idx - 1]
        feats["-1:word.lower"] = prev_w.lower()
        feats["-1:word.istitle"] = prev_w.istitle()
    else:
        feats["BOS"] = True
    if idx < len(tokens) - 1:
        next_w = tokens[idx + 1]
        feats["+1:word.lower"] = next_w.lower()
        feats["+1:word.istitle"] = next_w.istitle()
    else:
        feats["EOS"] = True
    return feats


def sent_to_crf_features(tokens: list[str]) -> list[dict[str, Any]]:
    return [token_to_crf_features(tokens, i) for i in range(len(tokens))]


class CivicNERExtractor:
    """Hybrid Rule + Gazetteer + Optional CRF NER extractor."""

    def __init__(self, crf_model_path: str | Path | None = None) -> None:
        self.crf = None
        if crf_model_path and Path(crf_model_path).exists():
            self.crf = joblib.load(crf_model_path)

    def _find_phrase_matches(self, text: str, phrases: set[str], label: str, source: str) -> list[ExtractedEntity]:
        entities: list[ExtractedEntity] = []
        low = text.lower()
        # Longest phrases first to avoid partial shadowing
        for phrase in sorted(phrases, key=len, reverse=True):
            pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)", re.IGNORECASE)
            for m in pattern.finditer(low):
                entities.append(
                    ExtractedEntity(
                        text=text[m.start() : m.end()],
                        label=label,
                        start=m.start(),
                        end=m.end(),
                        source=source,
                    )
                )
        return entities

    def _find_regex_matches(self, text: str, pattern: re.Pattern[str], label: str) -> list[ExtractedEntity]:
        entities: list[ExtractedEntity] = []
        for m in pattern.finditer(text):
            val = m.group(0).strip()
            if val:
                entities.append(
                    ExtractedEntity(
                        text=val,
                        label=label,
                        start=m.start(),
                        end=m.end(),
                        source="regex",
                    )
                )
        return entities

    def extract(self, text: str) -> list[dict[str, Any]]:
        if not text or not text.strip():
            return []

        candidates: list[ExtractedEntity] = []
        candidates.extend(self._find_regex_matches(text, DURATION_PATTERN, "DURATION"))
        candidates.extend(self._find_regex_matches(text, DATE_PATTERN, "DATE"))
        candidates.extend(self._find_regex_matches(text, TIME_PATTERN, "TIME"))
        for m in QUANTITY_PATTERN.finditer(text):
            val = m.group(0).strip()
            if val and any(c.isdigit() for c in val):
                candidates.append(ExtractedEntity(text=val, label="QUANTITY", start=m.start(), end=m.end(), source="regex"))

        candidates.extend(self._find_regex_matches(text, LANDMARK_COMPOUND_PATTERN, "LANDMARK"))
        candidates.extend(self._find_phrase_matches(text, GAZETTEER_LANDMARKS, "LANDMARK", "gazetteer"))
        candidates.extend(self._find_phrase_matches(text, GAZETTEER_LOCATIONS, "LOCATION", "gazetteer"))
        candidates.extend(self._find_phrase_matches(text, GAZETTEER_INFRASTRUCTURE, "INFRASTRUCTURE", "gazetteer"))
        candidates.extend(self._find_phrase_matches(text, GAZETTEER_ORGANIZATIONS, "ORGANIZATION", "gazetteer"))
        candidates.extend(self._find_phrase_matches(text, GAZETTEER_POPULATIONS, "AFFECTED_POPULATION", "gazetteer"))
        candidates.extend(self._find_phrase_matches(text, GAZETTEER_ASSISTANCE, "REQUIRED_ASSISTANCE", "gazetteer"))

        # Optional CRF model predictions (filtered to clean PERSON/LOCATION/ORGANIZATION spans)
        if self.crf is not None:
            tokens = tokenize_multilingual(text)
            if tokens:
                feats = sent_to_crf_features(tokens)
                tags = self.crf.predict_single(feats)
                cursor = 0
                cur_tokens: list[str] = []
                cur_label: str | None = None
                cur_start = 0
                cur_end = 0
                for tok, tag in zip(tokens, tags):
                    pos = text.find(tok, cursor)
                    if pos == -1:
                        pos = cursor
                    end_pos = pos + len(tok)
                    cursor = end_pos
                    if tag.startswith("B-"):
                        if cur_tokens and cur_label in ("PERSON", "LOCATION", "ORGANIZATION"):
                            span_txt = text[cur_start:cur_end].strip()
                            if span_txt and span_txt.split()[0].lower() not in {"has", "have", "is", "was", "are", "near", "in", "on", "at", "the", "a", "for", "since"}:
                                candidates.append(ExtractedEntity(text=span_txt, label=cur_label, start=cur_start, end=cur_end, source="crf"))
                        cur_label = tag[2:]
                        cur_tokens = [tok]
                        cur_start = pos
                        cur_end = end_pos
                    elif tag.startswith("I-") and cur_label == tag[2:]:
                        cur_tokens.append(tok)
                        cur_end = end_pos
                    else:
                        if cur_tokens and cur_label in ("PERSON", "LOCATION", "ORGANIZATION"):
                            span_txt = text[cur_start:cur_end].strip()
                            if span_txt and span_txt.split()[0].lower() not in {"has", "have", "is", "was", "are", "near", "in", "on", "at", "the", "a", "for", "since"}:
                                candidates.append(ExtractedEntity(text=span_txt, label=cur_label, start=cur_start, end=cur_end, source="crf"))
                        cur_tokens = []
                        cur_label = None

        # Deduplicate overlapping spans: prefer rule/regex/gazetteer over CRF, then longer spans
        source_rank = {"regex": 0, "gazetteer": 1, "crf": 2}
        candidates.sort(key=lambda e: (source_rank.get(e.source, 3), -(e.end - e.start), e.start))
        resolved: list[ExtractedEntity] = []
        for cand in candidates:
            if any(not (cand.end <= r.start or cand.start >= r.end) for r in resolved):
                continue
            resolved.append(cand)

        return [e.to_dict() for e in sorted(resolved, key=lambda e: e.start)]
