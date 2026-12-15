# Disease Prediction from Symptoms

A machine learning web app that takes a list of symptoms and ranks the most likely diseases.
B.Tech AI/ML minor project.

> **Disclaimer:** Educational project only. Not a medical diagnosis tool. See a doctor for any health concern.

**Live app:** https://disease-minor-project.streamlit.app/
**Code:** https://github.com/Anki-t812/disease-prediction

---

## The idea in 30 seconds

1. The dataset is a **knowledge base**: for each disease, a ranked list of its most associated symptoms.
2. Since it has no patient rows, we **simulate patients** from it and train a classifier on them.
3. The classifier (**Multinomial Naive Bayes**) scores every disease against the symptoms the user picked and returns the top 5.
4. We test it on patients from a **different simulator**, so the score is not the model re-reading its own training data.

---

## What is used and why

| Part          | Choice                                               | Why                                                                                                               |
| ------------- | ---------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| Dataset       | `disease_symptom_kb.csv`: 134 diseases, 376 symptoms | Real diseases with overlapping symptoms, so accuracy is not trivially 100%                                        |
| Rows used     | `kept == True` only (1,788 of 1,893)                 | `kept` marks the symptoms that passed the source's filtering                                                      |
| Patient data  | Simulated from the knowledge base                    | The dataset lists associations, not individual patients                                                           |
| Final model   | Multinomial Naive Bayes, `alpha=0.1`                 | Best score in the comparison; treats unselected symptoms as _unknown_, not _absent_, which matches how users type |
| Compared with | Bernoulli NB, Logistic Regression, Random Forest     | Standard baselines covering probabilistic, linear and tree-based models                                           |
| Output        | Top 5 diseases                                       | Many diseases share symptoms, so a ranked list is more honest than one answer                                     |
| Metric        | Top-1 / Top-3 / Top-5 accuracy                       | Top-N = the true disease is among the model's N best guesses                                                      |
| Interface     | Streamlit                                            | Quick to build and deploy a web app in Python                                                                     |

---

## Method

**Training simulator** (`data_utils.py`)

- Each symptom of a disease appears with a probability that falls linearly from 0.9 (rank 1) to 0.3 (last rank).
- Each simulated patient then reports only a random 30-100% of those symptoms, like a real user who forgets some.
- 300 patients per disease, 40,200 rows in total.

**Test simulator** (different on purpose)

- A user picks _k_ symptoms from the disease's list, with weight 1/sqrt(rank).
- Optionally 1 or 2 unrelated "wrong" symptoms are added to test robustness.
- 40 patients per disease, seed 42.

---

## Results

Accuracy depends on how many symptoms the user enters:

| Symptoms entered | Top-1 | Top-3 | Top-5 |
| ---------------- | ----- | ----- | ----- |
| 1                | 0.29  | 0.56  | 0.69  |
| 2                | 0.73  | 0.92  | 0.97  |
| 3                | 0.91  | 0.99  | 1.00  |
| 4                | 0.97  | 1.00  | 1.00  |
| 6                | 0.99  | 1.00  | 1.00  |

Typical use (2-6 symptoms, some wrong), top-1 accuracy:

| Model                       | Top-1    |
| --------------------------- | -------- |
| **Multinomial Naive Bayes** | **0.91** |
| Logistic Regression         | 0.89     |
| Bernoulli Naive Bayes       | 0.89     |
| Random Forest               | 0.84     |

Robustness, 4 correct symptoms plus wrong ones: Multinomial NB keeps 0.95 top-1 with 1 wrong and 0.95 with 2 wrong, while Random Forest drops to 0.85 and 0.78.

Full tables: `results/model_comparison.csv`. Chart: `models/accuracy_by_symptom_count.png`.

---

## Limitations

- **Accuracy is measured on simulated patients**, not real clinical cases. It shows the model reads the knowledge base correctly, not that it diagnoses real people.
- With 1 symptom many diseases look alike, so accuracy is low by design. The app warns when fewer than 3 symptoms are chosen.
- Percentages are relative scores between diseases, not the probability of having a disease.
- No age, sex, severity or duration information.

---

## Project structure

```
├── data/disease_symptom_kb.csv   # the knowledge base
├── models/                       # saved model + vocabulary (made by train_model.py)
├── results/                      # comparison table (made by compare_models.py)
├── app.py                        # Streamlit web app
├── config.py                     # paths and settings
├── data_utils.py                 # load knowledge base, simulate patients
├── compare_models.py             # compare the 4 models, save results
├── train_model.py                # train final model, save it
├── predict.py                    # prediction logic and command line
└── requirements.txt
```

---

## How to run

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt

python compare_models.py      # optional, about 1.5 minutes
python train_model.py         # required, creates models/
python -m streamlit run app.py
```

Command line:

```powershell
python predict.py "pain chest, shortness of breath, dizziness"
```

Symptom names follow the dataset (e.g. `pain chest`, `asthenia`). Word order does not matter, and unknown names get "did you mean" suggestions.

---

## Deployment (Streamlit Community Cloud)

Push to GitHub, create the app at share.streamlit.io with main file `app.py`, and commit the `models/` folder. The saved model needs the same scikit-learn version it was trained with, so pin it in `requirements.txt`.

---

## Future work

- Validate on real patient records
- Add age and sex as inputs
- Map technical symptom names to plain language
- Extract symptoms from free text with NLP
