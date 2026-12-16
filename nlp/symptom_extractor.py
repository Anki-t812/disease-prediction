"""Bilingual (English + Hindi) symptom, negation, and context extractor."""
from __future__ import annotations

import json
import re

from config import META_PATH, SYNONYMS_PATH
from data_utils import normalise_symptom

_EXTRACTOR_CACHE = None

PRE_NEGATION_PATTERNS = [
    r"\bno\b",
    r"\bnot\b",
    r"\bwithout\b",
    r"\bnever\b",
    r"\bdenies\b",
    r"\bdon'?t have\b",
    r"\bdo not have\b",
    r"\bdidn'?t have\b",
    r"बिना",
]

POST_NEGATION_PATTERNS = [
    r"नहीं",
    r"नही",
    r"ना\b",
]

AFFIRMATIVE_TOKENS = {
    "yes", "yeah", "yep", "yup", "correct", "true", "i do", "present",
    "haan", "han", "ha", "ji", "हाँ", "हां", "जी", "जी हां",
}

NEGATIVE_TOKENS = {
    "no", "nope", "nah", "not really", "negative", "none",
    "nahi", "nahin", "na", "नहीं", "नही", "ना",
}


def detect_language(text):
    """Detect Hindi (Devanagari) vs English."""
    if re.search(r"[\u0900-\u097F]", str(text or "")):
        return "hi"
    return "en"


def _load_lexicon():
    global _EXTRACTOR_CACHE
    if _EXTRACTOR_CACHE is None:
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        kb_symptoms = list(meta["symptoms"])
        kb_set = set(kb_symptoms)

        phrase_map = {}
        for s in kb_symptoms:
            phrase_map[s] = s
            # Also allow space-sorted word order for multi-word symptoms ("chest pain" -> "pain chest")
            words = s.split()
            if len(words) == 2:
                phrase_map[f"{words[1]} {words[0]}"] = s

        if SYNONYMS_PATH.exists():
            syn_data = json.loads(SYNONYMS_PATH.read_text(encoding="utf-8"))
            for alias, canonical in syn_data.get("aliases", {}).items():
                if canonical in kb_set:
                    phrase_map[normalise_symptom(alias)] = canonical

        # Longest phrases first so "shortness of breath" matches before "breath" or "pain".
        sorted_phrases = sorted(phrase_map.items(), key=lambda kv: len(kv[0]), reverse=True)
        _EXTRACTOR_CACHE = (sorted_phrases, kb_set)
    return _EXTRACTOR_CACHE


def _is_negated(clause_before_match, clause_after_match=""):
    tail = clause_before_match[-35:].lower()
    head = clause_after_match[:25].lower()
    return any(re.search(pat, tail) for pat in PRE_NEGATION_PATTERNS) or any(
        re.search(pat, head) for pat in POST_NEGATION_PATTERNS
    )


def extract_context(text):
    """Extract severity, duration, and age hints from free text."""
    t = str(text or "").lower()
    ctx = {}

    if any(w in t for w in ("severe", "intense", "unbearable", "extreme", "very bad", "तेज", "बहुत ज्यादा", "गंभीर")):
        ctx["severity"] = "Severe"
    elif any(w in t for w in ("moderate", "medium", "मध्यम")):
        ctx["severity"] = "Moderate"
    elif any(w in t for w in ("mild", "slight", "light", "हल्का", "थोड़ा")):
        ctx["severity"] = "Mild"

    dur_match = re.search(
        r"\b(\d+\s*(?:hour|hours|hr|hrs|day|days|week|weeks|month|months)|yesterday|since morning|today)\b",
        t,
    )
    if dur_match:
        ctx["duration"] = dur_match.group(1)
    else:
        hi_dur = re.search(r"(\d+\s*(?:दिन|हफ्ते|सप्ताह|महीने|घंटे)|कल से|आज से)", text or "")
        if hi_dur:
            ctx["duration"] = hi_dur.group(1)

    age_match = re.search(r"\b(?:age|aged|i am|i'm)\s*(\d{1,3})\b|\b(\d{1,3})\s*(?:years old|yrs old|y/o|साल)\b", t)
    if age_match:
        age_val = int(age_match.group(1) or age_match.group(2))
        if 0 < age_val <= 115:
            ctx["age"] = age_val

    return ctx


def parse_yes_no(text):
    """Return True for affirmative short reply, False for negative, else None."""
    cleaned = re.sub(r"[.!?,।]+", "", str(text or "").strip().lower())
    if cleaned in AFFIRMATIVE_TOKENS:
        return True
    if cleaned in NEGATIVE_TOKENS:
        return False
    return None


def extract_symptoms_from_text(text):
    """Extract confirmed symptoms, denied symptoms, and context from free text."""
    sorted_phrases, _ = _load_lexicon()
    raw = str(text or "").strip()
    if not raw:
        return {
            "confirmed": [],
            "denied": [],
            "matched_phrases": {},
            "context": {},
            "language": "en",
        }

    language = detect_language(raw)
    clauses = re.split(r"[,.;!\n]|\b(?:and|but|also|however|with)\b|और|लेकिन", raw.lower())

    confirmed = []
    denied = []
    contradictions = []
    matched_phrases = {}

    for clause in clauses:
        clause_norm = " ".join(clause.replace("_", " ").split())
        if not clause_norm:
            continue

        occupied = [False] * len(clause_norm)
        for phrase, canonical in sorted_phrases:
            if len(phrase) < 3:
                continue
            is_non_ascii = bool(re.search(r"[^\x00-\x7f]", phrase))
            pattern = re.escape(phrase) if is_non_ascii else rf"\b{re.escape(phrase)}\b"

            for m in re.finditer(pattern, clause_norm):
                start, end = m.span()
                if any(occupied[start:end]):
                    continue
                for idx in range(start, end):
                    occupied[idx] = True

                prefix = clause_norm[:start]
                suffix = clause_norm[end:]
                matched_phrases[phrase] = canonical
                if _is_negated(prefix, suffix):
                    if canonical in confirmed:
                        confirmed.remove(canonical)
                        if canonical not in contradictions:
                            contradictions.append(canonical)
                    elif canonical not in denied and canonical not in contradictions:
                        denied.append(canonical)
                else:
                    if canonical in denied:
                        denied.remove(canonical)
                        if canonical not in contradictions:
                            contradictions.append(canonical)
                    elif canonical not in confirmed and canonical not in contradictions:
                        confirmed.append(canonical)

    return {
        "confirmed": confirmed,
        "denied": denied,
        "contradictions": contradictions,
        "matched_phrases": matched_phrases,
        "context": extract_context(raw),
        "language": language,
    }
