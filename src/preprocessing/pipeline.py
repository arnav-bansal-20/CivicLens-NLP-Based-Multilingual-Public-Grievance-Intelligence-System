"""Multilingual NLP preprocessing pipeline for English, Hindi (Devanagari), and Hinglish."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

# Negation tokens preserved across all configurations
NEGATION_TOKENS = {
    "no", "not", "never", "neither", "nor", "none", "nothing", "nowhere", "without",
    "cant", "can't", "cannot", "dont", "don't", "didnt", "didn't", "doesnt", "doesn't",
    "isnt", "isn't", "arent", "aren't", "wasnt", "wasn't", "werent", "weren't",
    "wont", "won't", "wouldnt", "wouldn't", "shouldnt", "shouldn't", "anymore",
    "nahi", "nahin", "nhi", "na", "mat", "bina", "khatam", "bujh",
    "नहीं", "नहि", "न", "मत", "बिना", "कभी नहीं",
}

ENGLISH_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "into",
    "this", "that", "these", "those", "it", "its", "they", "them", "their",
    "we", "our", "you", "your", "he", "she", "his", "her", "and", "or", "but",
    "if", "then", "so", "than", "too", "very", "just", "has", "have", "had",
    "do", "does", "did", "will", "would", "could", "should", "may", "might",
    "there", "here", "when", "where", "which", "who", "what", "how",
} - NEGATION_TOKENS

HINDI_STOPWORDS = {
    "है", "हैं", "था", "थे", "थी", "को", "में", "से", "पर", "के", "का", "की",
    "और", "या", "यह", "वह", "इस", "उस", "एक", "भी", "ही", "तो", "ने", "लिए",
    "हो", "रहा", "रही", "रहे", "गया", "गई", "गए", "कर", "किया",
} - NEGATION_TOKENS

HINGLISH_FUNCTION_WORDS = {
    "hai", "hain", "tha", "thi", "ko", "mein", "pe",
    "ke", "ka", "ki", "aur", "ya", "yeh", "ye", "woh", "wo",
    "bhi", "toh", "ne", "liye", "raha", "rahi", "rahe",
    "gaya", "gayi", "gaye", "kar", "kiya", "hua", "hui", "hue", "paas", "pas",
    "nahi", "nahin", "nhi", "kya", "kab", "kahan", "bahut", "bohot", "bada",
    "pani", "paani", "bijli", "sadak", "kachra", "gaddha", "naala", "nala",
    "ganda", "andhera", "subah", "raat", "din", "dino", "parivar", "log",
    "bacche", "khamba", "taar", "gir", "gira", "band", "toota", "utha", "rehta",
}

ABBREVIATIONS = {
    "govt": "government",
    "gov": "government",
    "rd": "road",
    "st": "street",
    "ave": "avenue",
    "blvd": "boulevard",
    "blk": "block",
    "sec": "sector",
    "hosp": "hospital",
    "elec": "electricity",
    "wtr": "water",
    "dept": "department",
    "nr": "near",
    "opp": "opposite",
    "bldg": "building",
    "apt": "apartment",
    "pkwy": "parkway",
    "ln": "lane",
    "dr": "drive",
    "pl": "place",
    "sq": "square",
    "mgr": "manager",
    "approx": "approximately",
    "pls": "please",
    "plz": "please",
    "u": "you",
    "ur": "your",
    "msg": "message",
    "info": "information",
    "max": "maximum",
    "min": "minimum",
    "hrs": "hours",
    "hr": "hour",
    "wks": "weeks",
    "wk": "week",
    "mths": "months",
    "yr": "year",
    "yrs": "years",
}

# Domain-grounded Romanized Hindi -> Devanagari + English civic gloss
HINGLISH_TRANSLITERATION = {
    "pani": ("पानी", "water"),
    "paani": ("पानी", "water"),
    "jal": ("जल", "water"),
    "bijli": ("बिजली", "electricity"),
    "light": ("लाइट", "light"),
    "taar": ("तार", "wire"),
    "khamba": ("खंभा", "pole"),
    "sadak": ("सड़क", "road"),
    "rasta": ("रास्ता", "road"),
    "gaddha": ("गड्ढा", "pothole"),
    "kachra": ("कचरा", "garbage"),
    "gandagi": ("गंदगी", "filth"),
    "naala": ("नाला", "drain"),
    "nala": ("नाला", "drain"),
    "naali": ("नाली", "drain"),
    "sewer": ("सीवर", "sewage"),
    "badbu": ("बदबू", "stench"),
    "ped": ("पेड़", "tree"),
    "tahni": ("टहनी", "branch"),
    "aag": ("आग", "fire"),
    "bujh": ("बुझ", "extinguished"),
    "nanga": ("नंगा", "exposed"),
    "gira": ("गिरा", "fallen"),
    "gir": ("गिर", "fall"),
    "toota": ("टूटा", "broken"),
    "band": ("बंद", "closed"),
    "andhera": ("अंधेरा", "darkness"),
    "subah": ("सुबह", "morning"),
    "raat": ("रात", "night"),
    "din": ("दिन", "days"),
    "dino": ("दिनों", "days"),
    "paas": ("पास", "near"),
    "pas": ("पास", "near"),
    "nahi": ("नहीं", "not"),
    "nahin": ("नहीं", "not"),
    "nhi": ("नहीं", "not"),
    "parivar": ("परिवार", "families"),
    "bacche": ("बच्चे", "children"),
    "log": ("लोग", "people"),
    "pareshan": ("परेशान", "affected"),
    "bimari": ("बीमारी", "disease"),
    "machhar": ("मच्छर", "mosquito"),
    "kutta": ("कुत्ता", "dog"),
    "kutte": ("कुत्ते", "dogs"),
    "awara": ("आवारा", "stray"),
    "gaadi": ("गाड़ी", "vehicle"),
    "gadi": ("गाड़ी", "vehicle"),
    "bhar": ("भर", "flooded"),
    "beh": ("बह", "flowing"),
    "raha": ("रहा", "is"),
    "rahi": ("रही", "is"),
    "rahe": ("रहे", "are"),
    "hai": ("है", "is"),
    "hain": ("हैं", "are"),
    "me": ("में", "in"),
    "mein": ("में", "in"),
    "se": ("से", "since"),
    "ke": ("के", "of"),
    "ki": ("की", "of"),
    "ka": ("का", "of"),
    "par": ("पर", "on"),
}

DEVANAGARI_GLOSS = {dev: eng for _, (dev, eng) in HINGLISH_TRANSLITERATION.items()}
DEVANAGARI_GLOSS.update({
    "पाइपलाइन": "pipeline",
    "लीक": "leak",
    "खंभे": "pole",
    "खंभा": "pole",
    "स्कूल": "school",
    "अस्पताल": "hospital",
    "बस": "bus",
    "स्टॉप": "stop",
    "लटक": "hanging",
    "टूटकर": "broken",
    "मच्छर": "mosquito",
    "कचरा": "garbage",
    "गाड़ी": "vehicle",
    "बदबू": "stench",
    "फैल": "spreading",
})

COMMON_SPELLING_FIXES = {
    "electrcity": "electricity",
    "eletricity": "electricity",
    "electicity": "electricity",
    "pothol": "pothole",
    "pothols": "potholes",
    "garbge": "garbage",
    "garabge": "garbage",
    "garbaje": "garbage",
    "drainag": "drainage",
    "sewge": "sewage",
    "sewrage": "sewerage",
    "pipelin": "pipeline",
    "leeking": "leaking",
    "leekin": "leaking",
    "streat": "street",
    "stretlight": "streetlight",
    "streeetlight": "streetlight",
    "immediatly": "immediately",
    "emergncy": "emergency",
    "warter": "water",
    "waater": "water",
    "scool": "school",
    "hosptal": "hospital",
    "maintanance": "maintenance",
    "maintenence": "maintenance",
}

DURATION_PATTERN = re.compile(
    r"\b(\d+\s*(?:hours?|hrs?|days?|weeks?|wks?|months?|mths?|years?|yrs?|din|dino|ghante|hafte|mahine|साल|महीने|हफ्ते|दिन|दिनों|घंटे))\b"
    r"|\b(since\s+(?:morning|evening|night|yesterday|last\s+\w+)|subah\s+se|kal\s+se|raat\s+se)\b",
    re.IGNORECASE,
)

QUANTITY_PATTERN = re.compile(
    r"\b(\d+(?:\.\d+)?\s*(?:families|people|persons|houses|homes|kids|children|students|liters?|litres?|km|meters?|metres?|poles?|lights?|trees?|parivar|log|ghar)?)\b",
    re.IGNORECASE,
)


@dataclass
class PreprocessingConfig:
    mode: str = "classical"  # "classical" or "contextual"
    anonymize_pii: bool = True
    expand_abbreviations: bool = True
    normalize_spelling: bool = True
    remove_stopwords: bool = True
    preserve_negation: bool = True
    apply_lemmatization: bool = True
    transliterate_hinglish: bool = True


@dataclass
class PreprocessedResult:
    original_text: str
    anonymized_text: str
    normalized_text: str
    transliterated_text: str
    script: str
    detected_language: str
    sentences: list[str]
    tokens: list[str]
    word_languages: list[dict[str, str]]
    lemmas: list[str]
    stems: list[str]
    pos_tags: list[dict[str, str]]
    durations: list[str]
    quantities: list[str]
    negations_found: list[str]
    model_input_text: str
    pii_redactions: dict[str, int] = field(default_factory=dict)


def detect_script(text: str) -> str:
    """Detect dominant Unicode script: Devanagari, Latin, Mixed, or Other."""
    dev = sum(1 for ch in text if "\u0900" <= ch <= "\u097F")
    lat = sum(1 for ch in text if ("a" <= ch.lower() <= "z"))
    if dev > 0 and lat > 0:
        if dev / (dev + lat) > 0.85:
            return "Devanagari"
        if lat / (dev + lat) > 0.85:
            return "Latin"
        return "Mixed"
    if dev > 0:
        return "Devanagari"
    if lat > 0:
        return "Latin"
    return "Other"


def detect_language(text: str) -> str:
    """Identify complaint language: hi (Devanagari), hinglish (code-mixed), en (English), or other."""
    script = detect_script(text)
    if script == "Devanagari":
        return "hi"
    if script == "Mixed":
        return "hinglish"
    if script == "Other":
        return "other"
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    if not tokens:
        return "other"
    hinglish_hits = sum(1 for t in tokens if t in HINGLISH_FUNCTION_WORDS or t in HINGLISH_TRANSLITERATION)
    if hinglish_hits >= 2 or (len(tokens) > 0 and hinglish_hits / len(tokens) >= 0.18):
        return "hinglish"
    return "en"


def anonymize_pii(text: str) -> tuple[str, dict[str, int]]:
    """Redact phone numbers, emails, Aadhaar-like IDs, and self-reported names."""
    counts = {"phone": 0, "email": 0, "id_number": 0, "name": 0}

    def _sub(pattern: re.Pattern[str], repl: str, key: str, s: str) -> str:
        s_new, n = pattern.subn(repl, s)
        counts[key] += n
        return s_new

    text = _sub(re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "[EMAIL]", "email", text)
    text = _sub(re.compile(r"(?:\+91[\-\s]?)?[6-9]\d{9}\b|\b\d{3}[\-\s]\d{3}[\-\s]\d{4}\b"), "[PHONE]", "phone", text)
    text = _sub(re.compile(r"\b\d{4}[\s\-]?\d{4}[\s\-]?\d{4}\b"), "[ID_NUM]", "id_number", text)
    text = _sub(
        re.compile(r"\b(?:my name is|i am|this is|submitted by)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b"),
        "[PERSON]",
        "name",
        text,
    )
    return text, counts


_LEMMATIZER = None
_STEMMER = None


def _get_nltk_tools():
    global _LEMMATIZER, _STEMMER
    if _LEMMATIZER is None:
        from nltk.stem import PorterStemmer, WordNetLemmatizer

        _LEMMATIZER = WordNetLemmatizer()
        _STEMMER = PorterStemmer()
    return _LEMMATIZER, _STEMMER


def _ptb_to_upos(tag: str) -> str:
    if tag.startswith("JJ"):
        return "ADJ"
    if tag.startswith("VB"):
        return "VERB"
    if tag.startswith("NN"):
        return "NOUN"
    if tag.startswith("RB"):
        return "ADV"
    if tag in ("IN", "TO"):
        return "ADP"
    if tag in ("DT", "PDT", "WDT"):
        return "DET"
    if tag.startswith("PRP") or tag.startswith("WP"):
        return "PRON"
    if tag == "CC":
        return "CCONJ"
    if tag == "CD":
        return "NUM"
    if tag == "MD":
        return "AUX"
    return "NOUN"


def _upos_to_wordnet(upos: str) -> str:
    if upos == "VERB" or upos == "AUX":
        return "v"
    if upos == "ADJ":
        return "a"
    if upos == "ADV":
        return "r"
    return "n"


def tag_tokens_multilingual(tokens: list[str]) -> list[str]:
    """POS-tag multilingual tokens using NLTK Averaged Perceptron Tagger + Hindi/Hinglish rules."""
    import nltk

    # Run NLTK pos_tag on full token sequence for contextual English tagging
    try:
        ptb_tags = [tag for _, tag in nltk.pos_tag(tokens)]
    except Exception:
        ptb_tags = ["NN"] * len(tokens)

    upos_tags: list[str] = []
    for tok, ptb in zip(tokens, ptb_tags):
        low = tok.lower()
        if re.fullmatch(r"\d+(?:\.\d+)?", tok):
            upos_tags.append("NUM")
        elif re.fullmatch(r"[^\w\s]", tok):
            upos_tags.append("PUNCT")
        elif low in NEGATION_TOKENS:
            upos_tags.append("NEG")
        elif low in {"in", "on", "at", "near", "since", "for", "from", "to", "by", "with", "under", "outside", "behind", "opposite"}:
            upos_tags.append("ADP")
        elif any("\u0900" <= c <= "\u097F" for c in tok):
            if low in {"में", "से", "पर", "को", "के", "का", "की", "पास", "लिए"}:
                upos_tags.append("ADP")
            elif low in {"है", "हैं", "था", "थे", "थी", "रहा", "रही", "रहे", "गया", "गई", "गए", "हो"}:
                upos_tags.append("AUX")
            elif low in {"और", "या", "लेकिन"}:
                upos_tags.append("CCONJ")
            else:
                upos_tags.append("NOUN")
        elif low in {"hai", "hain", "tha", "thi", "raha", "rahi", "rahe", "hua", "hui", "hue", "gaya", "gayi", "gaye"}:
            upos_tags.append("AUX")
        elif low in {"me", "mein", "se", "par", "pe", "ko", "ke", "ka", "ki", "paas", "pas", "liye"}:
            upos_tags.append("ADP")
        else:
            upos_tags.append(_ptb_to_upos(ptb))
    return upos_tags


def pos_aware_lemmatize(token: str, upos: str) -> str:
    """POS-aware WordNet lemmatization preserving negation and Devanagari tokens."""
    if len(token) <= 2 or token in NEGATION_TOKENS or any("\u0900" <= c <= "\u097F" for c in token):
        return token
    lemmatizer, _ = _get_nltk_tools()
    try:
        return lemmatizer.lemmatize(token, pos=_upos_to_wordnet(upos))
    except Exception:
        return token


def stem_token(token: str) -> str:
    """Porter stemmer kept strictly separate from lemmatization."""
    if len(token) <= 2 or token in NEGATION_TOKENS or any("\u0900" <= c <= "\u097F" for c in token):
        return token
    _, stemmer = _get_nltk_tools()
    try:
        return stemmer.stem(token)
    except Exception:
        return token


def collapse_repeated_chars(token: str) -> str:
    """Collapse 3+ repeated characters (e.g. 'paaaani' -> 'paani', 'helllp' -> 'hellp')."""
    return re.sub(r"(.)\1{2,}", r"\1\1", token)


def tokenize_multilingual(text: str) -> list[str]:
    """Tokenize preserving Devanagari combining marks, numbers, and bracketed PII tags."""
    return re.findall(r"\[[A-Z_]+\]|[\u0900-\u097F]+|[a-zA-Z0-9]+(?:['’-][a-zA-Z0-9]+)?|[^\w\s]", text)


def segment_sentences(text: str) -> list[str]:
    """Segment English, Hindi (purna viram ।), and Hinglish sentences."""
    parts = re.split(r"(?<=[.!?।])\s+", text.strip())
    return [p for p in parts if p]


def transliterate_tokens(tokens: list[str]) -> str:
    """Transliterate recognized Romanized Hindi tokens to Devanagari and English civic glosses."""
    out = []
    for tok in tokens:
        low = tok.lower()
        if low in HINGLISH_TRANSLITERATION:
            dev, eng = HINGLISH_TRANSLITERATION[low]
            out.append(f"{dev} ({eng})")
        else:
            out.append(tok)
    return " ".join(out)


class MultilingualPreprocessor:
    """Configurable NLP preprocessing pipeline for CivicLens."""

    def __init__(self, config: PreprocessingConfig | None = None) -> None:
        self.config = config or PreprocessingConfig()

    def process(self, text: str) -> PreprocessedResult:
        if not text or not text.strip():
            return PreprocessedResult(
                original_text=text or "",
                anonymized_text="",
                normalized_text="",
                transliterated_text="",
                script="Other",
                detected_language="other",
                sentences=[],
                tokens=[],
                word_languages=[],
                lemmas=[],
                stems=[],
                pos_tags=[],
                durations=[],
                quantities=[],
                negations_found=[],
                model_input_text="",
                pii_redactions={},
            )

        # 1. Unicode NFC normalization
        norm = unicodedata.normalize("NFC", text.strip())

        # 2. PII Anonymization
        pii_counts: dict[str, int] = {}
        if self.config.anonymize_pii:
            norm, pii_counts = anonymize_pii(norm)
        anonymized = norm

        # 3. Script & Language Identification
        script = detect_script(norm)
        lang = detect_language(norm)

        # 4. Extract durations & quantities before aggressive normalization
        durations = [m.group(0).strip() for m in DURATION_PATTERN.finditer(norm) if m.group(0).strip()]
        quantities = [
            m.group(0).strip()
            for m in QUANTITY_PATTERN.finditer(norm)
            if m.group(0).strip() and any(c.isdigit() for c in m.group(0))
        ]

        # 5. Sentence segmentation, Tokenization & contextual POS tagging
        sentences = segment_sentences(norm)
        raw_tokens = tokenize_multilingual(norm)
        raw_pos = tag_tokens_multilingual(raw_tokens)

        cleaned_tokens: list[str] = []
        word_langs: list[dict[str, str]] = []
        lemmas: list[str] = []
        stems: list[str] = []
        pos_tags: list[dict[str, str]] = []
        negations_found: list[str] = []

        for tok, upos in zip(raw_tokens, raw_pos):
            if tok.startswith("[") and tok.endswith("]"):
                cleaned_tokens.append(tok)
                word_langs.append({"token": tok, "lang": "tag"})
                lemmas.append(tok)
                stems.append(tok)
                pos_tags.append({"token": tok, "pos": "TAG"})
                continue

            is_dev = any("\u0900" <= c <= "\u097F" for c in tok)
            t = tok if is_dev else tok.lower()

            if not is_dev and self.config.normalize_spelling:
                t = collapse_repeated_chars(t)
                t = COMMON_SPELLING_FIXES.get(t, t)

            if not is_dev and self.config.expand_abbreviations:
                t = ABBREVIATIONS.get(t, t)

            # Word-level language ID
            if is_dev:
                w_lang = "hi"
            elif t in HINGLISH_FUNCTION_WORDS or t in HINGLISH_TRANSLITERATION:
                w_lang = "hi_rom"
            elif re.fullmatch(r"[a-z0-9'-]+", t):
                w_lang = "en"
            else:
                w_lang = "other"

            if t in NEGATION_TOKENS:
                negations_found.append(t)

            if self.config.mode == "classical" and self.config.remove_stopwords:
                if t in ENGLISH_STOPWORDS or t in HINDI_STOPWORDS:
                    continue

            if re.fullmatch(r"[^\w\s]", t) and self.config.mode == "classical":
                continue

            lemma = pos_aware_lemmatize(t, upos) if (self.config.apply_lemmatization and self.config.mode == "classical") else t
            stem = stem_token(t)

            cleaned_tokens.append(t)
            word_langs.append({"token": t, "lang": w_lang})
            lemmas.append(lemma)
            stems.append(stem)
            pos_tags.append({"token": t, "pos": upos})

        # Negation bigram binding for classical models (e.g. not_working, no_fire)
        model_tokens = list(lemmas)
        if self.config.mode == "classical" and self.config.preserve_negation:
            bound_tokens: list[str] = []
            i = 0
            while i < len(model_tokens):
                if model_tokens[i] in NEGATION_TOKENS and i + 1 < len(model_tokens):
                    bound_tokens.append(f"{model_tokens[i]}_{model_tokens[i + 1]}")
                    i += 2
                else:
                    bound_tokens.append(model_tokens[i])
                    i += 1
            model_tokens = bound_tokens

        translit_text = transliterate_tokens(cleaned_tokens) if self.config.transliterate_hinglish else " ".join(cleaned_tokens)
        if self.config.mode == "classical" and self.config.transliterate_hinglish:
            # Append English civic glosses for Hinglish & Devanagari tokens so classical TF-IDF bridges en/hi/hinglish
            glosses = []
            for t in cleaned_tokens:
                tl = t.lower()
                if tl in HINGLISH_TRANSLITERATION:
                    glosses.append(HINGLISH_TRANSLITERATION[tl][1])
                elif t in DEVANAGARI_GLOSS:
                    glosses.append(DEVANAGARI_GLOSS[t])
            model_input_text = " ".join(model_tokens + glosses)
        elif self.config.mode == "contextual":
            model_input_text = anonymized
        else:
            model_input_text = " ".join(model_tokens)

        normalized_text = " ".join(cleaned_tokens)
        return PreprocessedResult(
            original_text=text,
            anonymized_text=anonymized,
            normalized_text=normalized_text,
            transliterated_text=translit_text,
            script=script,
            detected_language=lang,
            sentences=sentences,
            tokens=cleaned_tokens,
            word_languages=word_langs,
            lemmas=lemmas,
            stems=stems,
            pos_tags=pos_tags,
            durations=durations,
            quantities=quantities,
            negations_found=negations_found,
            model_input_text=model_input_text,
            pii_redactions=pii_counts,
        )
