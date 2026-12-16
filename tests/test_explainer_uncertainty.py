"""Explainable AI, uncertainty quantification, and OOD detection tests."""
import numpy as np

from ml.explainer import explain_nb_prediction
from ml.uncertainty import assess_ood, normalized_entropy
from predict import _load, predict_with_details


def test_nb_log_odds_exactness():
    model, meta, _, _ = _load()
    used = ["pain chest", "shortness of breath", "dizziness"]
    exp = explain_nb_prediction(model, meta, used, top_k=3)
    assert exp["disease_explanations"]
    contrast = exp["contrastive"]
    assert contrast is not None

    # Verify contrastive log-odds difference matches model.feature_log_prob_ directly.
    sym_idx = {s: i for i, s in enumerate(meta["symptoms"])}
    d1_cls = list(model.classes_).index(meta["diseases"].index(contrast["top_disease"]))
    d2_cls = list(model.classes_).index(meta["diseases"].index(contrast["runner_up"]))
    for item in contrast["symptom_diffs"]:
        j = sym_idx[item["symptom"]]
        expected_diff = round(float(model.feature_log_prob_[d1_cls, j] - model.feature_log_prob_[d2_cls, j]), 3)
        assert item["log_odds_diff"] == expected_diff


def test_uncertainty_entropy_and_ood_detection():
    uniform = np.ones(134) / 134
    peaked = np.zeros(134)
    peaked[0] = 1.0
    assert normalized_entropy(uniform) > 0.99
    assert normalized_entropy(peaked) < 0.01

    _, meta, _, _ = _load()
    sparse_ood = assess_ood(["fever"], [], meta)
    assert sparse_ood["is_ood"] is True

    res = predict_with_details(["fever", "cough", "headache"])
    unc = res["uncertainty"]
    assert 0.0 <= unc["normalized_entropy"] <= 1.0
    assert unc["disagreement"]["models_evaluated"] >= 1
