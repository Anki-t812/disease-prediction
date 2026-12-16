"""Adaptive Question Selection Engine using Expected Information Gain (EIG).

IMPORTANT SCIENTIFIC DISCLAIMER:
This is an experimental active information-gathering algorithm operating over
the static disease-symptom associations in disease_symptom_kb.csv. It is NOT a
clinically validated medical triage system.
"""
from __future__ import annotations

import numpy as np


def _entropy_bits(probs):
    p = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
    p = p / p.sum()
    return float(-np.sum(p * np.log2(p)))


def _posterior_with_known(model, meta, confirmed, denied):
    """Compute disease distribution given confirmed and denied symptoms."""
    symptoms = meta["symptoms"]
    diseases = meta["diseases"]
    sym_idx = {s: i for i, s in enumerate(symptoms)}

    x = np.zeros((1, len(symptoms)), dtype=np.uint8)
    for s in confirmed:
        if s in sym_idx:
            x[0, sym_idx[s]] = 1

    if confirmed:
        proba = model.predict_proba(x)[0].astype(float)
    else:
        proba = np.full(len(diseases), 1.0 / len(diseases), dtype=float)

    # Gently down-weight diseases when their top-3 hallmark symptoms are explicitly denied.
    if denied:
        denied_set = set(denied)
        ranked = meta.get("ranked", {})
        for idx, d_name in enumerate(diseases):
            hallmarks = ranked.get(d_name, [])[:4]
            for rank_pos, h_sym in enumerate(hallmarks):
                if h_sym in denied_set:
                    penalty = 0.25 if rank_pos == 0 else 0.45
                    proba[idx] *= penalty

    total = proba.sum()
    return proba / total if total > 0 else np.full(len(diseases), 1.0 / len(diseases))


_SYMPTOM_PROB_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _symptom_presence_prob_vector(meta):
    """Build P(symptom=1 | disease) matrix shaped (n_diseases, n_symptoms) from KB ranks."""
    diseases = meta["diseases"]
    symptoms = meta["symptoms"]
    cache_key = (len(diseases), len(symptoms))
    if cache_key in _SYMPTOM_PROB_CACHE:
        return _SYMPTOM_PROB_CACHE[cache_key]

    sym_idx = {s: i for i, s in enumerate(symptoms)}
    ranked = meta.get("ranked", {})

    # Small background probability for unlisted symptoms matches noisy real-world reporting.
    mat = np.full((len(diseases), len(symptoms)), 0.02, dtype=float)
    for d_i, d_name in enumerate(diseases):
        s_list = ranked.get(d_name, [])
        if not s_list:
            continue
        probs = np.linspace(0.9, 0.3, len(s_list)) if len(s_list) > 1 else np.array([0.9])
        for s_name, p_val in zip(s_list, probs):
            j = sym_idx.get(s_name)
            if j is not None:
                mat[d_i, j] = float(p_val)
    _SYMPTOM_PROB_CACHE[cache_key] = mat
    return mat


def rank_next_questions(
    model,
    meta,
    confirmed_symptoms,
    denied_symptoms=None,
    top_questions=5,
    candidate_disease_limit=20,
):
    """Rank unasked symptoms by Expected Information Gain (EIG in bits)."""
    denied_symptoms = list(denied_symptoms or [])
    known = set(confirmed_symptoms) | set(denied_symptoms)

    posterior = _posterior_with_known(model, meta, confirmed_symptoms, denied_symptoms)
    current_h = _entropy_bits(posterior)

    # Focus on the top candidate diseases holding most of the posterior mass.
    top_d_idx = np.argsort(-posterior)[:candidate_disease_limit]
    sub_p = posterior[top_d_idx]
    sub_p = sub_p / sub_p.sum()
    sub_h = _entropy_bits(sub_p)

    # Candidate unasked symptoms are those appearing in the top candidate diseases.
    diseases = meta["diseases"]
    ranked = meta.get("ranked", {})
    candidate_symptoms = []
    seen = set()
    for d_i in top_d_idx:
        for s in ranked.get(diseases[int(d_i)], []):
            if s not in known and s not in seen:
                seen.add(s)
                candidate_symptoms.append(s)

    if not candidate_symptoms:
        return {
            "current_entropy_bits": round(current_h, 3),
            "questions": [],
        }

    p_s_given_d = _symptom_presence_prob_vector(meta)[top_d_idx]  # (K, n_symptoms)
    sym_idx = {s: i for i, s in enumerate(meta["symptoms"])}

    scored = []
    for s in candidate_symptoms:
        j = sym_idx[s]
        likelihood_yes = p_s_given_d[:, j]
        likelihood_no = 1.0 - likelihood_yes

        p_yes = float(np.dot(sub_p, likelihood_yes))
        p_no = 1.0 - p_yes
        if p_yes < 1e-4 or p_no < 1e-4:
            continue

        post_yes = (sub_p * likelihood_yes) / p_yes
        post_no = (sub_p * likelihood_no) / p_no
        expected_h = p_yes * _entropy_bits(post_yes) + p_no * _entropy_bits(post_no)
        eig = max(0.0, sub_h - expected_h)

        # Identify which top-5 diseases this symptom most distinguishes.
        top5_idx = top_d_idx[:5]
        supporting_top = [
            diseases[int(d_i)]
            for d_i in top5_idx
            if s in ranked.get(diseases[int(d_i)], [])
        ]

        scored.append(
            {
                "symptom": s,
                "eig_bits": round(eig, 4),
                "p_present": round(p_yes, 3),
                "distinguishes": supporting_top[:3],
                "question_en": f"Are you also experiencing {s}?",
                "question_hi": f"क्या आपको {s} की समस्या भी हो रही है?",
            }
        )

    scored.sort(key=lambda item: item["eig_bits"], reverse=True)
    return {
        "current_entropy_bits": round(current_h, 3),
        "candidate_entropy_bits": round(sub_h, 3),
        "questions": scored[:top_questions],
    }


def should_stop_interview(
    proba,
    confirmed_symptoms,
    turn_count,
    emergency_triggered=False,
    max_turns=5,
):
    """Decide whether enough information has been gathered or urgent escalation applies."""
    if emergency_triggered:
        return True, "Emergency warning signs detected; immediate medical attention prioritized."

    sorted_p = np.sort(proba)[::-1]
    top1 = float(sorted_p[0]) if len(sorted_p) > 0 else 0.0
    top2 = float(sorted_p[1]) if len(sorted_p) > 1 else 0.0
    margin = top1 - top2
    norm_ent = _entropy_bits(proba) / np.log2(max(len(proba), 2))

    if len(confirmed_symptoms) >= 3 and top1 >= 0.70 and margin >= 0.35 and norm_ent <= 0.30:
        return True, "Sufficient symptom specificity gathered to present candidate KB matches."

    if turn_count >= max_turns and len(confirmed_symptoms) >= 1:
        return True, f"Reached maximum interview turn budget ({max_turns} turns)."

    if len(confirmed_symptoms) == 0:
        return False, "No recognized symptoms extracted yet; asking initial symptom prompt."

    return (
        False,
        f"Posterior still dispersed across candidate conditions (top-1={top1:.0%}, margin={margin:.0%}); "
        "asking next highest-information-gain symptom.",
    )
