"""Load the disease-symptom knowledge base and simulate patients from it.

The dataset (disease_symptom_kb.csv) is NOT a table of patients. It is a
knowledge base: for each of 134 diseases it lists the symptoms most strongly
associated with it, ordered by `rank` (1 = most associated). `kept` marks the
symptoms that survived the source's filtering; we use only those.

To train and test a classifier we therefore simulate patients from the KB.
Two *different* simulators are used so the test is not a copy of the training:

  * simulate_train_patients: each listed symptom appears with a probability
    that falls with its rank, then some symptoms are randomly "forgotten".
  * simulate_test_patients: a user-style entry, where k symptoms are picked
    from the disease's list (a different weighting), optionally with wrong
    symptoms added.
"""
import numpy as np
import pandas as pd

from config import KB_PATH


def normalise_symptom(name):
    """'  Pain Chest ' -> 'pain chest'"""
    return " ".join(str(name).strip().lower().replace("_", " ").split())


def load_kb(path=KB_PATH):
    """Return the KB rows we use (kept == True), cleaned."""
    kb = pd.read_csv(path)
    kb = kb[kb["kept"].astype(str).str.lower() == "true"].copy()
    kb["disease"] = kb["disease"].str.strip()
    kb["symptom"] = kb["symptom"].map(normalise_symptom)
    return kb.sort_values(["disease", "rank"]).reset_index(drop=True)


class Vocab:
    """Index tables plus each disease's ranked symptom list."""

    def __init__(self, kb):
        self.diseases = sorted(kb["disease"].unique())
        self.symptoms = sorted(kb["symptom"].unique())
        self.symptom_index = {s: i for i, s in enumerate(self.symptoms)}
        self.ranked = {}  # disease index -> symptom indices, best first
        for d, g in kb.groupby("disease"):
            self.ranked[self.diseases.index(d)] = [
                self.symptom_index[s] for s in g["symptom"]
            ]
        counts = np.bincount(
            [s for lst in self.ranked.values() for s in lst],
            minlength=len(self.symptoms),
        ).astype(float)
        self.popularity = counts / counts.sum()  # how common each symptom is overall

    @property
    def n_diseases(self):
        return len(self.diseases)

    @property
    def n_symptoms(self):
        return len(self.symptoms)


def simulate_train_patients(vocab, n_per_disease, rng):
    """Training simulator: rank-based presence + random forgetting."""
    n = vocab.n_diseases * n_per_disease
    X = np.zeros((n, vocab.n_symptoms), dtype=np.uint8)
    y = np.repeat(np.arange(vocab.n_diseases), n_per_disease)
    row = 0
    for d in range(vocab.n_diseases):
        idx = np.array(vocab.ranked[d])
        p = np.linspace(0.9, 0.3, len(idx)) if len(idx) > 1 else np.array([0.9])
        for _ in range(n_per_disease):
            keep = rng.random(len(idx)) < p
            keep &= rng.random(len(idx)) < rng.uniform(0.3, 1.0)  # forgotten symptoms
            if not keep.any():
                keep[rng.integers(len(idx))] = True
            X[row, idx[keep]] = 1
            row += 1
    return X, y


def simulate_test_patients(vocab, n_per_disease, rng, k_range=(2, 6), n_wrong=0,
                           wrong_prob=1.0):
    """Test simulator: a user picks k symptoms of the disease (different weighting
    from training) and may add `n_wrong` unrelated ones.

    Returns X, y, k (symptoms entered per row, before wrong ones).
    """
    rows, labels, ks = [], [], []
    for d in range(vocab.n_diseases):
        idx = np.array(vocab.ranked[d])
        w = 1 / np.sqrt(np.arange(1, len(idx) + 1))
        w /= w.sum()
        for _ in range(n_per_disease):
            k = min(int(rng.integers(k_range[0], k_range[1] + 1)), len(idx))
            x = np.zeros(vocab.n_symptoms, dtype=np.uint8)
            x[rng.choice(idx, size=k, replace=False, p=w)] = 1
            if n_wrong and rng.random() < wrong_prob:
                x[rng.choice(vocab.n_symptoms, size=n_wrong, p=vocab.popularity)] = 1
            rows.append(x)
            labels.append(d)
            ks.append(k)
    return np.array(rows), np.array(labels), np.array(ks)
