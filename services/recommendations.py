"""Evidence-grounded precaution, lifestyle, and consultation guidance service.

Combines:
- User-reported symptoms
- Patient context (severity, duration, frequency, age)
- Medical Knowledge Graph & curated medical_references.json clusters

Strict constraints:
- Never recommends prescription drugs or dosages.
- Every precaution and reference is traceable to its source.
"""
from __future__ import annotations

import json

from config import REFERENCES_PATH
from graph.knowledge_graph import get_disease_profile, get_knowledge_graph


_REFS_CACHE = None


def _load_references():
    global _REFS_CACHE
    if _REFS_CACHE is None:
        if REFERENCES_PATH.exists():
            _REFS_CACHE = json.loads(REFERENCES_PATH.read_text(encoding="utf-8"))
        else:
            _REFS_CACHE = {"symptom_clusters": [], "general_baseline": {}}
    return _REFS_CACHE


def _dedupe_preserve(items):
    seen = set()
    out = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def generate_recommendations(used_symptoms, top_disease=None, context=None):
    """Build traceable, non-prescriptive health recommendations."""
    refs_data = _load_references()
    used_set = set(used_symptoms or [])
    context = context or {}

    matched_clusters = []
    for cluster in refs_data.get("symptom_clusters", []):
        overlap = used_set & set(cluster.get("matching_symptoms", []))
        if overlap:
            matched_clusters.append((len(overlap), cluster, sorted(overlap)))

    matched_clusters.sort(key=lambda item: item[0], reverse=True)

    precautions = []
    hydration_rest = []
    helpful_habits = []
    avoid = []
    warning_signs = []
    consult_doctor = []
    references = []
    cluster_names = []

    for _, cluster, overlap in matched_clusters[:3]:
        cluster_names.append(f"{cluster['cluster']} (matched: {', '.join(overlap)})")
        precautions.extend(cluster.get("precautions", []))
        if cluster.get("hydration_rest"):
            hydration_rest.append(cluster["hydration_rest"])
        helpful_habits.extend(cluster.get("helpful_habits", []))
        avoid.extend(cluster.get("avoid", []))
        warning_signs.extend(cluster.get("warning_signs", []))
        if cluster.get("consult_doctor"):
            consult_doctor.append(cluster["consult_doctor"])
        references.extend(cluster.get("references", []))

    baseline = refs_data.get("general_baseline", {})
    if not matched_clusters:
        precautions.extend(baseline.get("precautions", []))
        if baseline.get("hydration_rest"):
            hydration_rest.append(baseline["hydration_rest"])
        helpful_habits.extend(baseline.get("helpful_habits", []))
        avoid.extend(baseline.get("avoid", []))
        warning_signs.extend(baseline.get("warning_signs", []))
        if baseline.get("consult_doctor"):
            consult_doctor.append(baseline["consult_doctor"])
        references.extend(baseline.get("references", []))
    else:
        # Always include baseline non-diagnostic safety reminder and general refs.
        precautions.append(baseline.get("precautions", [""])[0])
        references.extend(baseline.get("references", []))

    # Context-aware modifiers (severity / duration / age) without fabricating diagnoses.
    context_notes = []
    severity = str(context.get("severity", "")).lower()
    duration = str(context.get("duration", "")).lower()
    age = context.get("age")

    if severity in ("severe", "high"):
        context_notes.append(
            "You reported severe symptom intensity—prioritize prompt medical evaluation rather than waiting."
        )
    if any(tok in duration for tok in ("week", "month", "> 7", "more than 7", "chronic")):
        context_notes.append(
            "Longer-lasting symptoms (> 1 week) warrant a scheduled clinical checkup to identify underlying causes."
        )
    if isinstance(age, (int, float)) and (age >= 65 or (0 < age <= 12)):
        context_notes.append(
            f"Age context ({int(age)} years): younger children and older adults can dehydrate or worsen faster; maintain a lower threshold for medical consultation."
        )

    # Deduplicate references by title
    unique_refs = []
    seen_titles = set()
    for r in references:
        if r and r.get("title") and r["title"] not in seen_titles:
            seen_titles.add(r["title"])
            unique_refs.append(r)

    kb_note = None
    if top_disease:
        profile = get_disease_profile(top_disease, G=get_knowledge_graph())
        if profile:
            kb_note = (
                f"Top KB pattern '{top_disease}' has {len(profile['symptoms'])} associated symptoms in "
                "disease_symptom_kb.csv. Educational reference only—not a confirmed diagnosis."
            )

    return {
        "matched_clusters": cluster_names,
        "precautions": [p for p in _dedupe_preserve(precautions) if p],
        "hydration_rest": _dedupe_preserve(hydration_rest),
        "helpful_habits": _dedupe_preserve(helpful_habits),
        "avoid": _dedupe_preserve(avoid),
        "warning_signs": _dedupe_preserve(warning_signs),
        "consult_doctor": _dedupe_preserve(consult_doctor),
        "context_notes": context_notes,
        "references": unique_refs,
        "kb_provenance_note": kb_note,
    }
