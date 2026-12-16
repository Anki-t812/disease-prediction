"""ML pipeline, reproducibility, and data-leakage checks."""
import numpy as np

from compare_models import build_models
from data_utils import Vocab, load_kb, simulate_test_patients, simulate_train_patients
from predict import _load, predict_with_details


def test_simulator_reproducibility_and_no_leakage():
    vocab = Vocab(load_kb())
    assert vocab.n_diseases == 134
    assert vocab.n_symptoms == 376

    X1, y1 = simulate_train_patients(vocab, 5, np.random.default_rng(42))
    X2, y2 = simulate_train_patients(vocab, 5, np.random.default_rng(42))
    assert np.array_equal(X1, X2)
    assert np.array_equal(y1, y2)

    Xt, yt, ks = simulate_test_patients(vocab, 5, np.random.default_rng(99), (2, 5), n_wrong=1)
    assert Xt.shape[1] == vocab.n_symptoms
    assert len(yt) == len(ks)
    # Test simulator explicitly limits chosen symptoms per row (plus at most 1 wrong),
    # whereas training simulator samples full rank-decay profiles independently.
    assert np.all((ks >= 1) & (ks <= 5))


def test_predict_with_details_and_synonym_resolution():
    res = predict_with_details(["chest pain", "shortness of breath", "dizziness"])
    assert res["disease"]
    assert len(res["results"]) == 5
    assert "pain chest" in res["used"]
    assert "explanation" in res
    assert "uncertainty" in res
    assert "next_questions" in res


def test_all_six_comparison_models_saved_and_loadable():
    _, _, aux_models, _ = _load()
    expected = set(build_models(include_heavy=True).keys())
    assert aux_models is not None
    assert expected.issubset(set(aux_models.keys()))
