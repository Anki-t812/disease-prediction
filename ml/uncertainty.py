"""Uncertainty quantification, model disagreement, and OOD input detection.

Important scientific framing:
All scores come from models trained on synthetic patients sampled from
disease_symptom_kb.csv. Uncertainty and disagreement metrics help surface
ambiguous or out-of-distribution inputs; they are NOT calibrated clinical
diagnostic probabilities.
"""
from __future__ import annotations

import numpy as np

from config import MIN_SYMPTOMS_WARN


def normalized_entropy(proba):
    """Compute normalized Shannon entropy in [0, 1]."""
    p = np.asarray(proba, dtype=float)
    p = np.clip(p, 1e-12, 1.0)
    p = p / p.sum()
    ent = float(-np.sum(p * np.log(p)))
    max_ent = float(np.log(len(p))) if len(p) > 1 else 1.0
    return ent / max_ent


def assess_ood(used_symptoms, ignored_symptoms, meta):
    """Detect sparse, unrecognized, or out-of-distribution symptom combinations."""
    used_set = set(used_symptoms)
    total_inputs = len(used_symptoms) + len(ignored_symptoms)
    recognized_ratio = len(used_symptoms) / total_inputs if total_inputs > 0 else 0.0

    best_overlap = 0
    best_jaccard = 0.0
    best_disease = None
    for disease, kb_symptoms in meta.get("ranked", {}).items():
        kb_set = set(kb_symptoms)
        overlap = len(used_set & kb_set)
        union = len(used_set | kb_set)
        jaccard = overlap / union if union else 0.0
        if overlap > best_overlap or (overlap == best_overlap and jaccard > best_jaccard):
            best_overlap = overlap
            best_jaccard = jaccard
            best_disease = disease

    reasons = []
    if len(used_symptoms) < MIN_SYMPTOMS_WARN:
        reasons.append(
            f"Only {len(used_symptoms)} recognized symptom(s) provided (recommended >= {MIN_SYMPTOMS_WARN})."
        )
    if total_inputs > 0 and recognized_ratio < 0.5:
        reasons.append(
            f"Only {recognized_ratio:.0%} of entered terms matched the 376-symptom knowledge base."
        )
    if len(used_symptoms) >= 3 and best_overlap <= 1:
        reasons.append(
            "No single disease in the knowledge base shares more than 1 of these symptoms together "
            "(atypical / multi-system or out-of-distribution combination)."
        )

    return {
        "is_ood": len(reasons) > 0,
        "reasons": reasons,
        "recognized_ratio": round(recognized_ratio, 3),
        "best_kb_overlap": best_overlap,
        "best_kb_jaccard": round(best_jaccard, 3),
        "closest_kb_profile": best_disease,
    }


def evaluate_model_disagreement(aux_models, meta, used_symptoms, primary_disease):
    """Compare predictions across available trained classifiers."""
    if not aux_models or not used_symptoms:
        return {
            "models_evaluated": 0,
            "agreement_ratio": 1.0,
            "disagreement_level": "Unavailable",
            "per_model": [],
        }

    symptoms = meta["symptoms"]
    diseases = meta["diseases"]
    sym_idx = {s: i for i, s in enumerate(symptoms)}
    x = np.zeros((1, len(symptoms)), dtype=np.uint8)
    for s in used_symptoms:
        if s in sym_idx:
            x[0, sym_idx[s]] = 1

    per_model = []
    top3_sets = []
    agree_count = 0
    for name, mdl in aux_models.items():
        proba = mdl.predict_proba(x)[0]
        order = np.argsort(-proba)[:3]
        top3 = [diseases[int(mdl.classes_[i])] for i in order]
        top1 = top3[0]
        top1_pct = float(round(proba[order[0]] * 100, 1))
        if top1 == primary_disease:
            agree_count += 1
        top3_sets.append(set(top3))
        per_model.append(
            {
                "model": name,
                "top1_disease": top1,
                "top1_score_pct": top1_pct,
                "top3": top3,
                "agrees_with_primary": top1 == primary_disease,
            }
        )

    n = len(per_model)
    agreement_ratio = agree_count / n if n else 1.0
    if agreement_ratio >= 0.75:
        level = "Low"
    elif agreement_ratio >= 0.5:
        level = "Moderate"
    else:
        level = "High"

    return {
        "models_evaluated": n,
        "agreement_ratio": round(agreement_ratio, 3),
        "disagreement_level": level,
        "per_model": per_model,
    }


def compute_uncertainty_report(proba, used_symptoms, ignored_symptoms, meta, aux_models=None):
    """Combine entropy, margin, disagreement, and OOD into one structured report."""
    sorted_p = np.sort(proba)[::-1]
    top1 = float(sorted_p[0]) if len(sorted_p) > 0 else 0.0
    top2 = float(sorted_p[1]) if len(sorted_p) > 1 else 0.0
    margin = top1 - top2
    norm_ent = normalized_entropy(proba)

    ood = assess_ood(used_symptoms, ignored_symptoms, meta)
    primary_idx = int(np.argmax(proba))
    primary_disease = meta["diseases"][primary_idx]
    disagreement = evaluate_model_disagreement(aux_models, meta, used_symptoms, primary_disease)

    # Overall qualitative reliability indicator (never a clinical probability).
    if ood["is_ood"] or norm_ent > 0.45 or disagreement["disagreement_level"] == "High":
        reliability = "Low"
    elif norm_ent > 0.25 or margin < 0.20 or disagreement["disagreement_level"] == "Moderate":
        reliability = "Moderate"
    else:
        reliability = "Higher (KB Pattern Match)"

    return {
        "normalized_entropy": round(norm_ent, 3),
        "top1_top2_margin_pct": round(margin * 100, 1),
        "reliability": reliability,
        "ood": ood,
        "disagreement": disagreement,
        "disclaimer": (
            "Scores represent relative pattern-matching similarity on a synthetic KB dataset, "
            "not real-world clinical probability."
        ),
    }
