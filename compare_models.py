"""Compare classifiers on simulated patients and save the results.

Models are trained on patients from the TRAINING simulator and tested on
patients from a DIFFERENT simulator (see data_utils.py), so the score is not
just the model recognising its own training rows.

Run from the project folder:
    python compare_models.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB, MultinomialNB

from config import (COMPARISON_PATH, RANDOM_STATE, RESULTS_DIR,
                    TEST_PER_DISEASE, TRAIN_PER_DISEASE)
from data_utils import (Vocab, load_kb, simulate_test_patients,
                        simulate_train_patients)


def build_models():
    return {
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.1),
        "Bernoulli Naive Bayes": BernoulliNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE),
    }


def top_k_accuracy(proba, y, k):
    order = np.argsort(-proba, axis=1)[:, :k]
    return float(np.mean([y[i] in order[i] for i in range(len(y))]))


def score(model, X, y):
    proba = model.predict_proba(X)
    return {f"top{k}": top_k_accuracy(proba, y, k) for k in (1, 3, 5)}


def main():
    vocab = Vocab(load_kb())
    print(f"{vocab.n_diseases} diseases, {vocab.n_symptoms} symptoms\n")

    rng = np.random.default_rng(RANDOM_STATE)
    X_tr, y_tr = simulate_train_patients(vocab, TRAIN_PER_DISEASE, rng)
    models = {n: m.fit(X_tr, y_tr) for n, m in build_models().items()}

    def test_rng(offset):
        return np.random.default_rng(RANDOM_STATE + offset)

    rows = []

    # 1) Typical use: 2-6 symptoms, plus one wrong symptom in 30% of cases.
    X, y, _ = simulate_test_patients(vocab, TEST_PER_DISEASE, test_rng(1),
                                     (2, 6), n_wrong=1, wrong_prob=0.3)
    for name, m in models.items():
        rows.append({"model": name, "test": "typical (2-6 symptoms)", **score(m, X, y)})

    # 2) Accuracy by number of symptoms entered (no wrong symptoms).
    for k in (1, 2, 3, 4, 6):
        X, y, _ = simulate_test_patients(vocab, TEST_PER_DISEASE, test_rng(10 + k), (k, k))
        for name, m in models.items():
            rows.append({"model": name, "test": f"{k} symptom(s)", **score(m, X, y)})

    # 3) Robustness: 4 correct symptoms plus 1 or 2 wrong ones.
    for w in (1, 2):
        X, y, _ = simulate_test_patients(vocab, TEST_PER_DISEASE, test_rng(50 + w),
                                         (4, 4), n_wrong=w)
        for name, m in models.items():
            rows.append({"model": name, "test": f"4 symptoms + {w} wrong", **score(m, X, y)})

    res = pd.DataFrame(rows)
    pd.set_option("display.width", 120)
    for test, g in res.groupby("test", sort=False):
        print(f"--- {test}")
        print(g.drop(columns="test").round(3).to_string(index=False), "\n")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(COMPARISON_PATH, index=False)
    print(f"Saved to {COMPARISON_PATH}")


if __name__ == "__main__":
    main()
