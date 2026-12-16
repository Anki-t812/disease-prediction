"""Compare classifiers on simulated patients and save the evaluation results.

Models are trained on patients from the TRAINING simulator and tested on
patients from a DIFFERENT simulator (see data_utils.py), so the score is not
just the model recognising its own training rows.

Run from the project folder:
    python compare_models.py
"""
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.naive_bayes import BernoulliNB, MultinomialNB
from sklearn.svm import LinearSVC

from config import (COMPARISON_PATH, CONFUSION_PAIRS_PATH, RANDOM_STATE,
                    RESULTS_DIR, TEST_PER_DISEASE, TRAIN_PER_DISEASE)
from data_utils import (Vocab, load_kb, simulate_test_patients,
                        simulate_train_patients)

try:
    from xgboost import XGBClassifier  # type: ignore
except Exception:  # pragma: no cover
    XGBClassifier = None


def build_models(include_heavy=True):
    models = {
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.1),
        "Bernoulli Naive Bayes": BernoulliNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Calibrated LinearSVC": CalibratedClassifierCV(
            LinearSVC(random_state=RANDOM_STATE), cv=3
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=32,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }
    if include_heavy and XGBClassifier is not None:
        models["XGBoost"] = XGBClassifier(
            n_estimators=120,
            max_depth=6,
            learning_rate=0.15,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="mlogloss",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    return models


def top_k_accuracy(proba, y, k):
    order = np.argsort(-proba, axis=1)[:, :k]
    return float(np.mean([y[i] in order[i] for i in range(len(y))]))


def score(model, X, y):
    proba = model.predict_proba(X)
    y_pred = np.argmax(proba, axis=1)
    prec, rec, f1_macro, _ = precision_recall_fscore_support(
        y, y_pred, average="macro", zero_division=0
    )
    _, _, f1_weighted, _ = precision_recall_fscore_support(
        y, y_pred, average="weighted", zero_division=0
    )
    return {
        "top1": top_k_accuracy(proba, y, 1),
        "top3": top_k_accuracy(proba, y, 3),
        "top5": top_k_accuracy(proba, y, 5),
        "precision_macro": float(prec),
        "recall_macro": float(rec),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
    }


def extract_top_confusion_pairs(model, X, y, diseases, top_n=25):
    """Identify the most frequently confused true -> predicted disease pairs."""
    y_pred = model.predict(X)
    cm = confusion_matrix(y, y_pred, labels=np.arange(len(diseases)))
    np.fill_diagonal(cm, 0)
    pairs = []
    flat_order = np.argsort(-cm.ravel())[:top_n]
    n_classes = len(diseases)
    for flat_idx in flat_order:
        count = int(cm.ravel()[flat_idx])
        if count <= 0:
            break
        true_i, pred_j = divmod(int(flat_idx), n_classes)
        pairs.append(
            {
                "true_disease": diseases[true_i],
                "predicted_disease": diseases[pred_j],
                "count": count,
            }
        )
    return pd.DataFrame(pairs)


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
    X_typ, y_typ, _ = simulate_test_patients(
        vocab, TEST_PER_DISEASE, test_rng(1), (2, 6), n_wrong=1, wrong_prob=0.3
    )
    for name, m in models.items():
        rows.append({"model": name, "test": "typical (2-6 symptoms)", **score(m, X_typ, y_typ)})

    # 2) Accuracy by number of symptoms entered (no wrong symptoms).
    for k in (1, 2, 3, 4, 6):
        X, y, _ = simulate_test_patients(vocab, TEST_PER_DISEASE, test_rng(10 + k), (k, k))
        for name, m in models.items():
            rows.append({"model": name, "test": f"{k} symptom(s)", **score(m, X, y)})

    # 3) Robustness: 4 correct symptoms plus 1 or 2 wrong ones.
    for w in (1, 2):
        X, y, _ = simulate_test_patients(
            vocab, TEST_PER_DISEASE, test_rng(50 + w), (4, 4), n_wrong=w
        )
        for name, m in models.items():
            rows.append({"model": name, "test": f"4 symptoms + {w} wrong", **score(m, X, y)})

    res = pd.DataFrame(rows)
    pd.set_option("display.width", 140)
    for test, g in res.groupby("test", sort=False):
        print(f"--- {test}")
        print(g.drop(columns="test").round(3).to_string(index=False), "\n")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(COMPARISON_PATH, index=False)
    print(f"Saved comparison metrics to {COMPARISON_PATH}")

    primary = models["Multinomial Naive Bayes"]
    conf_df = extract_top_confusion_pairs(primary, X_typ, y_typ, vocab.diseases)
    conf_df.to_csv(CONFUSION_PAIRS_PATH, index=False)
    print(f"Saved confusion pairs to {CONFUSION_PAIRS_PATH}")


if __name__ == "__main__":
    main()
