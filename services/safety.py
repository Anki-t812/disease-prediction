"""Deterministic emergency red-flag detection and medical safety guardrails.

Important scope disclaimer:
This module provides rule-based educational safety checks over known keywords
and KB symptoms. It is NOT clinically complete and is NOT a validated medical
triage protocol. Never allows an LLM or prediction loop to delay emergency care.
"""
from __future__ import annotations

import json
import re

from config import REFERENCES_PATH

_REF_CACHE = None


def _load_refs():
    global _REF_CACHE
    if _REF_CACHE is None:
        if REFERENCES_PATH.exists():
            _REF_CACHE = json.loads(REFERENCES_PATH.read_text(encoding="utf-8"))
        else:
            _REF_CACHE = {"emergency_red_flags": [], "ambiguous_cautions": []}
    return _REF_CACHE


def _match_text_phrase(text_lower: str, phrase: str) -> bool:
    """Match phrase with word boundaries (ASCII) and pre/post negation guard."""
    kw_l = phrase.lower().strip()
    if not kw_l or not text_lower:
        return False
    is_non_ascii = bool(re.search(r"[^\x00-\x7f]", kw_l))
    m = re.search(re.escape(kw_l), text_lower) if is_non_ascii else re.search(rf"\b{re.escape(kw_l)}\b", text_lower)
    if not m:
        return False
    prefix = text_lower[max(0, m.start() - 28):m.start()]
    suffix = text_lower[m.end():m.end() + 18]
    negated = bool(
        re.search(r"\b(no|not|without|never|don'?t have|do not have|not having)\s*$", prefix)
        or re.search(r"^\s*(नहीं|नही)", suffix)
    )
    return not negated


def evaluate_safety(symptoms=None, raw_text="", language="en"):
    """Check structured symptoms and raw free-text for emergency red flags and ambiguous cautions.

    Returns:
        {
            "is_emergency": bool,
            "alerts": [...],
            "has_caution": bool,
            "caution_alerts": [...],
            "scope_note": str,
        }
    """
    sym_set = {str(s).strip().lower() for s in (symptoms or []) if str(s).strip()}
    text_lower = str(raw_text or "").strip().lower()
    lang_key = "guidance_hi" if str(language).lower().startswith("hi") else "guidance_en"
    refs = _load_refs()

    alerts = []
    for rule in refs.get("emergency_red_flags", []):
        matched = None

        for s in rule.get("triggers_any", []):
            if s in sym_set:
                matched = s
                break

        if matched is None:
            for combo in rule.get("triggers_all_sets", []):
                if all(item in sym_set for item in combo):
                    matched = " + ".join(combo)
                    break

        if matched is None and text_lower:
            for kw in rule.get("keywords", []):
                if _match_text_phrase(text_lower, kw):
                    matched = kw
                    break

        if matched is None and text_lower:
            for pat in rule.get("regex_patterns", []):
                m = re.search(pat, text_lower)
                if m:
                    matched = m.group(0)
                    break

        if matched is not None:
            alerts.append(
                {
                    "id": rule["id"],
                    "title": rule["title"],
                    "guidance": rule.get(lang_key) or rule.get("guidance_en", ""),
                    "guidance_en": rule.get("guidance_en", ""),
                    "guidance_hi": rule.get("guidance_hi", ""),
                    "source": rule.get("source", "Emergency Care Guidelines"),
                    "matched_trigger": matched,
                }
            )

    caution_alerts = []
    if not alerts:
        for rule in refs.get("ambiguous_cautions", []):
            matched = None
            for s in rule.get("symptoms_any", []):
                if s in sym_set:
                    matched = s
                    break
            if matched is None and text_lower:
                for kw in rule.get("keywords", []):
                    if _match_text_phrase(text_lower, kw):
                        matched = kw
                        break
            if matched is not None:
                caution_alerts.append(
                    {
                        "id": rule["id"],
                        "title": rule["title"],
                        "guidance": rule.get(lang_key) or rule.get("guidance_en", ""),
                        "guidance_en": rule.get("guidance_en", ""),
                        "guidance_hi": rule.get("guidance_hi", ""),
                        "source": rule.get("source", "Educational Precaution"),
                        "matched_trigger": matched,
                    }
                )

    return {
        "is_emergency": len(alerts) > 0,
        "alerts": alerts,
        "has_caution": len(caution_alerts) > 0,
        "caution_alerts": caution_alerts,
        "scope_note": "Rule-based educational safety check only; not clinically complete or a validated triage system.",
    }
