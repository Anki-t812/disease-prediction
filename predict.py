"""Prediction logic (used by the Streamlit app, chatbot, and command line)."""
import difflib
import json
import sys

import joblib
import numpy as np

from config import AUX_MODELS_PATH, META_PATH, MODEL_PATH, SYNONYMS_PATH
from data_utils import normalise_symptom
from ml.explainer import explain_auxiliary_models, explain_nb_prediction
from ml.question_engine import rank_next_questions
from ml.uncertainty import compute_uncertainty_report

_model = None
_aux_models = None
_meta = None
_synonyms = None
_sym_index = None
_by_words = None


def _load():
    global _model, _aux_models, _meta, _synonyms, _sym_index, _by_words
    if _model is None:
        if not MODEL_PATH.exists() or not META_PATH.exists():
            raise FileNotFoundError("No model found. Run train_model.py first.")
        _model = joblib.load(MODEL_PATH)
        _meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        _sym_index = {s: i for i, s in enumerate(_meta["symptoms"])}
        _by_words = {" ".join(sorted(s.split())): s for s in _meta["symptoms"]}
        if AUX_MODELS_PATH.exists():
            try:
                _aux_models = joblib.load(AUX_MODELS_PATH)
            except Exception:
                _aux_models = None
        if SYNONYMS_PATH.exists():
            try:
                raw_syn = json.loads(SYNONYMS_PATH.read_text(encoding="utf-8"))
                _synonyms = {
                    normalise_symptom(k): v
                    for k, v in raw_syn.get("aliases", {}).items()
                }
            except Exception:
                _synonyms = {}
        else:
            _synonyms = {}
    return _model, _meta, _aux_models, _synonyms or {}


def get_symptom_list():
    """All symptom names the model understands."""
    return list(_load()[1]["symptoms"])


def get_disease_list():
    """All disease names in the model vocabulary."""
    return list(_load()[1]["diseases"])


def get_meta():
    """Return loaded model metadata dictionary."""
    return _load()[1]


def resolve_symptom_token(raw_token):
    """Normalize and map a raw token (including plain-language aliases) to a KB symptom."""
    _, meta, _, synonyms = _load()
    index = _sym_index
    by_words = _by_words

    name = normalise_symptom(raw_token)
    if name in index:
        return name
    if name in synonyms and synonyms[name] in index:
        return synonyms[name]
    reordered = by_words.get(" ".join(sorted(name.split())))
    if reordered in index:
        return reordered
    return None


def predict_with_details(
    symptoms,
    n_results=5,
    n_related=4,
    denied_symptoms=None,
    context=None,
    include_xai=True,
    include_uncertainty=True,
):
    """Rank diseases for the given symptoms with optional XAI and uncertainty.

    Preserves all original output keys while adding:
        - explanation: NB log-odds attribution, contrastive diff, aux attributions
        - uncertainty: normalized entropy, margin, model disagreement, OOD flags
        - next_questions: highest-EIG follow-up symptoms to reduce ambiguity
        - context: optional patient context (severity, duration, frequency, age, sex)
    Raises ValueError if no symptom is recognised.
    """
    model, meta, aux_models, synonyms = _load()
    index = _sym_index
    by_words = _by_words

    used, ignored, suggestions, alias_hits = [], [], {}, {}
    for original in symptoms:
        if not original or not str(original).strip():
            continue
        raw_str = str(original).strip()
        name = normalise_symptom(raw_str)
        resolved = None
        if name in index:
            resolved = name
        elif name in synonyms and synonyms[name] in index:
            resolved = synonyms[name]
            alias_hits[raw_str] = resolved
        else:
            reordered = by_words.get(" ".join(sorted(name.split())))
            if reordered in index:
                resolved = reordered

        if resolved:
            if resolved not in used:
                used.append(resolved)
        else:
            ignored.append(raw_str)
            close = difflib.get_close_matches(name, meta["symptoms"], n=3, cutoff=0.6)
            if close:
                suggestions[raw_str] = close

    if not used:
        raise ValueError("None of the symptoms were recognised. Please choose from the list.")

    x = np.zeros((1, len(meta["symptoms"])), dtype=np.uint8)
    x[0, [index[s] for s in used]] = 1
    proba = model.predict_proba(x)[0].astype(float)

    # Gently down-weight diseases whose top hallmark symptoms were explicitly denied.
    denied_clean = [resolve_symptom_token(d) for d in (denied_symptoms or [])]
    denied_clean = [d for d in denied_clean if d]
    if denied_clean:
        denied_set = set(denied_clean)
        for cls_i, d_idx in enumerate(model.classes_):
            d_name = meta["diseases"][int(d_idx)]
            for rank_pos, h_sym in enumerate(meta.get("ranked", {}).get(d_name, [])[:4]):
                if h_sym in denied_set:
                    proba[cls_i] *= 0.25 if rank_pos == 0 else 0.45
        if proba.sum() > 0:
            proba = proba / proba.sum()

    order = np.argsort(-proba)[:n_results]
    results = [
        (meta["diseases"][int(model.classes_[i])], float(round(proba[i] * 100, 1)))
        for i in order
    ]

    top = results[0][0]
    related = [s for s in meta["ranked"][top] if s not in used and s not in denied_clean][:n_related]

    output = {
        "results": results,
        "disease": top,
        "confidence": results[0][1],
        "used": used,
        "denied": denied_clean,
        "ignored": ignored,
        "alias_hits": alias_hits,
        "suggestions": suggestions,
        "related": related,
        "few_symptoms": len(used) < 3,
        "context": context or {},
    }

    if include_xai:
        nb_exp = explain_nb_prediction(model, meta, used, top_k=min(3, n_results))
        nb_exp["auxiliary_attributions"] = explain_auxiliary_models(
            aux_models, meta, used, top
        )
        output["explanation"] = nb_exp

    if include_uncertainty:
        output["uncertainty"] = compute_uncertainty_report(
            proba, used, ignored, meta, aux_models=aux_models
        )
        output["next_questions"] = rank_next_questions(
            model, meta, used, denied_symptoms=denied_clean, top_questions=4
        )

    return output


def predict_disease(symptoms):
    return predict_with_details(symptoms, include_xai=False, include_uncertainty=False)["disease"]


if __name__ == "__main__":
    raw = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else input("Symptoms, comma separated: ")
    parts = [p for p in raw.split(",") if p.strip()]
    if not parts:
        print("No symptoms given.")
        sys.exit(1)
    try:
        r = predict_with_details(parts)
    except ValueError as err:
        print(err)
        sys.exit(1)
    if r["ignored"]:
        print("Ignored:", ", ".join(r["ignored"]))
        for k, v in r["suggestions"].items():
            print(f"  did you mean for '{k}': {', '.join(v)}")
    if r["few_symptoms"]:
        print("Note: fewer than 3 symptoms, results are unreliable.")
    for i, (name, pct) in enumerate(r["results"], 1):
        print(f"{i}. {name} ({pct}%)")
    if "uncertainty" in r:
        u = r["uncertainty"]
        print(
            f"\nUncertainty -> Reliability: {u['reliability']}, "
            f"Entropy: {u['normalized_entropy']}, "
            f"Disagreement: {u['disagreement']['disagreement_level']}"
        )
