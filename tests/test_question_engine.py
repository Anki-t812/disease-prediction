"""Adaptive Expected Information Gain (EIG) question engine tests."""
import numpy as np

from ml.question_engine import rank_next_questions, should_stop_interview
from predict import _load


def test_eig_ranks_unasked_symptoms_and_excludes_known():
    model, meta, _, _ = _load()
    confirmed = ["fever", "cough"]
    denied = ["throat sore"]
    out = rank_next_questions(model, meta, confirmed, denied_symptoms=denied, top_questions=5)

    assert out["questions"]
    for q in out["questions"]:
        assert q["symptom"] not in confirmed
        assert q["symptom"] not in denied
        assert q["eig_bits"] >= 0.0


def test_stopping_rules_honor_emergency_and_confidence():
    peaked = np.zeros(134)
    peaked[0] = 0.85
    peaked[1] = 0.05
    peaked[2:] = 0.10 / 132

    stop_emg, _ = should_stop_interview(np.ones(134) / 134, ["fever"], 1, emergency_triggered=True)
    assert stop_emg is True

    stop_conf, _ = should_stop_interview(peaked, ["fever", "cough", "chill"], 2, emergency_triggered=False)
    assert stop_conf is True

    cont, _ = should_stop_interview(np.ones(134) / 134, ["fever"], 1, emergency_triggered=False)
    assert cont is False
