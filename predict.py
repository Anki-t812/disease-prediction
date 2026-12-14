"""Predict a disease from a list of symptoms.

Usage:
    python predict.py high_fever headache nausea
    python predict.py "skin rash, itching"     (commas separate symptoms)
    python predict.py          (asks you to type symptoms)
"""
import sys

import joblib
import pandas as pd

from config import MODEL_PATH
from data_utils import get_symptom_list, load_dataset


_model = None
_symptoms = None


def _load():
    """Load the saved model and symptom list once."""
    global _model, _symptoms
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"No model found at {MODEL_PATH}. Run train_model.py first."
            )
        _model = joblib.load(MODEL_PATH)
        _symptoms = get_symptom_list(load_dataset())
    return _model, _symptoms


def predict_disease(symptoms):
    """Return the predicted disease for a list like ['fever', 'cough'].

    Unknown symptom names are reported and ignored.
    """
    model, all_symptoms = _load()

    normalised = [s.strip().lower().replace(" ", "_") for s in symptoms if s.strip()]
    unknown = [s for s in normalised if s not in all_symptoms]
    if unknown:
        print(f"Ignoring unknown symptoms: {', '.join(unknown)}")

    row = {col: int(col in normalised) for col in all_symptoms}
    sample = pd.DataFrame([row], columns=all_symptoms)
    return model.predict(sample)[0]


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

    print("Predicted disease:", predict_disease(user_symptoms))
