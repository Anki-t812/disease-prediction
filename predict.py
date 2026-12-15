"""Prediction logic (used by app.py and the command line)."""
import difflib
import json
import sys

import joblib
import numpy as np

from config import META_PATH, MODEL_PATH
from data_utils import normalise_symptom

_model = None
_meta = None


def _load():
    global _model, _meta
    if _model is None:
        if not MODEL_PATH.exists() or not META_PATH.exists():
            raise FileNotFoundError("No model found. Run train_model.py first.")
        _model = joblib.load(MODEL_PATH)
        _meta = json.loads(META_PATH.read_text())
    return _model, _meta


def get_symptom_list():
    """All symptom names the model understands."""
    return list(_load()[1]["symptoms"])


def predict_with_details(symptoms, n_results=5, n_related=4):
    """Rank diseases for the given symptoms.

    Returns a dict:
        {
            "results": [("diabetes", 41.2), ...],   # top diseases, relative match %
            "disease": "diabetes", "confidence": 41.2,
            "used": [...], "ignored": [...],
            "suggestions": {"chest pain": ["pain chest"]},  # close matches for ignored
            "related": [...],     # symptoms linked to the top disease, not selected
            "few_symptoms": True, # fewer than 3 symptoms -> unreliable
        }
    Raises ValueError if no symptom is recognised.
    """
    model, meta = _load()
    index = {s: i for i, s in enumerate(meta["symptoms"])}
    # Word-order-insensitive lookup, so "chest pain" finds "pain chest".
    by_words = {" ".join(sorted(s.split())): s for s in meta["symptoms"]}

    used, ignored, suggestions = [], [], {}
    for original in symptoms:
        if not original or not str(original).strip():
            continue
        name = normalise_symptom(original)
        name = by_words.get(" ".join(sorted(name.split())), name)
        if name in index:
            if name not in used:
                used.append(name)
        else:
            ignored.append(str(original).strip())
            close = difflib.get_close_matches(name, meta["symptoms"], n=3, cutoff=0.6)
            if close:
                suggestions[str(original).strip()] = close

    if not used:
        raise ValueError("None of the symptoms were recognised. Please choose from the list.")

    x = np.zeros((1, len(meta["symptoms"])), dtype=np.uint8)
    x[0, [index[s] for s in used]] = 1
    proba = model.predict_proba(x)[0]
    order = np.argsort(-proba)[:n_results]
    results = [(model.classes_[i], float(round(proba[i] * 100, 1))) for i in order]
    results = [(meta["diseases"][int(i)], p) for i, p in results]

    top = results[0][0]
    related = [s for s in meta["ranked"][top] if s not in used][:n_related]

    return {
        "results": results,
        "disease": top,
        "confidence": results[0][1],
        "used": used,
        "ignored": ignored,
        "suggestions": suggestions,
        "related": related,
        "few_symptoms": len(used) < 3,
    }


def predict_disease(symptoms):
    return predict_with_details(symptoms)["disease"]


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
