import sys

import joblib
import pandas as pd

from config import MODEL_PATH
from data_utils import load_dataset, split_features_labels


_model = None
_symptoms = None
_profile = None  # per disease: how often each symptom appears in the data


def _load():
    """Load the saved model and the data needed for explanations, once."""
    global _model, _symptoms, _profile
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"No model found at {MODEL_PATH}. Run train_model.py first."
            )
        X, y = split_features_labels(load_dataset())
        _model = joblib.load(MODEL_PATH)
        _symptoms = list(X.columns)
        _profile = X.groupby(y).mean()
    return _model, _symptoms


def _normalise(name):
    """'High Fever' -> 'high_fever'"""
    return name.strip().lower().replace(" ", "_")


def predict_with_details(symptoms, n_alternatives=3, n_related=3):
    """Predict a disease and explain the result.

    Returns a dict:
        {
            "disease": "Fungal infection",
            "confidence": 86.0,                       # percent
            "used": ["itching", "skin_rash"],
            "ignored": ["bogus"],                     # not in dataset
            "alternatives": [("Allergy", 10.0), ...], # other likely diseases
            "related": ["fatigue", "nausea"],         # common for this disease, not selected
        }

    Raises ValueError if none of the symptoms are recognised.
    """
    model, all_symptoms = _load()
    known = set(all_symptoms)

    used, ignored = [], []
    for original in symptoms:
        if not original or not original.strip():
            continue
        name = _normalise(original)
        if name in known:
            if name not in used:
                used.append(name)
        else:
            ignored.append(original.strip())

    if not used:
        raise ValueError(
            "None of the symptoms were recognised. Please choose from the list."
        )

    row = {col: int(col in used) for col in all_symptoms}
    sample = pd.DataFrame([row], columns=all_symptoms)

    proba = model.predict_proba(sample)[0]
    ranked = sorted(zip(model.classes_, proba), key=lambda p: p[1], reverse=True)

    disease, top_p = ranked[0]
    alternatives = [
        (name, float(round(p * 100, 1)))
        for name, p in ranked[1:1 + n_alternatives]
        if p >= 0.01
    ]

    # Symptoms that usually appear with this disease but weren't selected.
    typical = _profile.loc[disease]
    related = [
        s for s in typical.sort_values(ascending=False).index
        if typical[s] >= 0.5 and s not in used
    ][:n_related]

    return {
        "disease": disease,
        "confidence": float(round(top_p * 100, 1)),
        "used": used,
        "ignored": ignored,
        "alternatives": alternatives,
        "related": related,
    }


def predict_disease(symptoms):
    """Return only the predicted disease name."""
    return predict_with_details(symptoms)["disease"]


if __name__ == "__main__":
    if len(sys.argv) > 1:
        raw = " ".join(sys.argv[1:])
    else:
        raw = input("Enter symptoms separated by commas: ")

    # Commas separate symptoms; otherwise split on spaces.
    parts = raw.split(",") if "," in raw else raw.split()
    user_symptoms = [p for p in parts if p.strip()]

    if not user_symptoms:
        print("No symptoms given.")
        sys.exit(1)

    try:
        result = predict_with_details(user_symptoms)
    except ValueError as err:
        print(err)
        sys.exit(1)

    if result["ignored"]:
        print("Ignored symptoms (not in dataset):", ", ".join(result["ignored"]))
    print(f"Predicted disease: {result['disease']} ({result['confidence']}%)")
    for name, pct in result["alternatives"]:
        print(f"  Also possible: {name} ({pct}%)")