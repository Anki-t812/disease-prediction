"""Train the final model and save it with its vocabulary.

Run from the project folder:
    python train_model.py
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from compare_models import build_models, score
from config import (ACCURACY_PLOT_PATH, META_PATH, MODEL_DIR, MODEL_PATH,
                    RANDOM_STATE, TEST_PER_DISEASE, TRAIN_PER_DISEASE)
from data_utils import (Vocab, load_kb, simulate_test_patients,
                        simulate_train_patients)

FINAL_MODEL_NAME = "Multinomial Naive Bayes"  # best top-3 in results/model_comparison.csv


def main():
    kb = load_kb()
    vocab = Vocab(kb)
    rng = np.random.default_rng(RANDOM_STATE)
    X, y = simulate_train_patients(vocab, TRAIN_PER_DISEASE, rng)
    model = build_models()[FINAL_MODEL_NAME].fit(X, y)

    # Accuracy by number of symptoms entered, on the separate test simulator.
    ks, top1, top3, top5 = [1, 2, 3, 4, 5, 6], [], [], []
    for k in ks:
        Xt, yt, _ = simulate_test_patients(
            vocab, TEST_PER_DISEASE, np.random.default_rng(RANDOM_STATE + k), (k, k))
        s = score(model, Xt, yt)
        top1.append(s["top1"]); top3.append(s["top3"]); top5.append(s["top5"])
        print(f"{k} symptom(s): top-1 {s['top1']:.3f}  top-3 {s['top3']:.3f}  top-5 {s['top5']:.3f}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    meta = {
        "model": FINAL_MODEL_NAME,
        "diseases": vocab.diseases,
        "symptoms": vocab.symptoms,
        "ranked": {vocab.diseases[d]: [vocab.symptoms[i] for i in idx]
                   for d, idx in vocab.ranked.items()},
    }
    META_PATH.write_text(json.dumps(meta, indent=1))
    print(f"\nSaved model to {MODEL_PATH}\nSaved vocabulary to {META_PATH}")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for vals, label in ((top1, "Top-1"), (top3, "Top-3"), (top5, "Top-5")):
        ax.plot(ks, vals, marker="o", label=label)
    ax.set_xlabel("Symptoms entered"); ax.set_ylabel("Accuracy"); ax.set_ylim(0, 1.02)
    ax.set_title(f"{FINAL_MODEL_NAME}: accuracy by number of symptoms")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(ACCURACY_PLOT_PATH, dpi=120); plt.close(fig)
    print(f"Saved chart to {ACCURACY_PLOT_PATH}")


if __name__ == "__main__":
    main()
