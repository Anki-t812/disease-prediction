# 🩺 Disease Prediction from Symptoms

A machine learning web app that predicts a likely disease from a list of symptoms.
Built as a minor project (B.Tech AI/ML).

> **Disclaimer:** This is a student project for education only. It is **not** a medical
> diagnosis tool. See a doctor for any health concern.

**Live app:** https://YOUR-APP-NAME.streamlit.app _(replace with your link)_
**Source code:** https://github.com/Anki-t812/disease-prediction

---

## Features

- Pick symptoms from a searchable list of 132 symptoms, or use the quick-add buttons
- Type extra symptoms that aren't in the dataset. The app tells you which ones were ignored
- Shows the predicted disease with a confidence percentage
- Lists other possible diseases with their likelihood
- Suggests related symptoms that commonly occur with the predicted disease
- Dark theme interface

---

## Project Structure

```
disease_prediction/
├── .streamlit/
│   └── config.toml          # Theme settings (dark mode and colours)
├── data/
│   ├── Training.csv         # Training records: symptoms (0/1) + disease label
│   └── Testing.csv          # Separate records used to check accuracy
├── models/
│   └── disease_model.joblib # Trained model (created by train_model.py)
├── app.py                   # Streamlit web app (user interface)
├── config.py                # File paths and settings
├── data_utils.py            # Loads and cleans the dataset
├── predict.py               # Prediction logic and command-line prediction
├── train_model.py           # Trains, evaluates, and saves the model
├── requirements.txt         # Python libraries needed
├── .gitignore               # Files Git should ignore
└── README.md
```

---

## Dataset

- **Source:** Kaggle, "Disease Prediction Based on Symptoms" (pasindueranga)
- **Features:** 132 symptom columns, each a binary flag (1 = present, 0 = absent)
- **Target:** `prognosis`, the disease name (41 diseases)
- **Size:** about 4,920 training rows

---

## Method

- **Model:** `RandomForestClassifier` with 200 trees and `class_weight="balanced"`,
  so diseases with fewer records are not ignored
- **Split:** 80/20 train/test, stratified by disease, `random_state=42`
- **Input:** a 0/1 vector across all 132 symptoms
- **Output:** the most likely disease, its probability, and the next most likely diseases

### Results

| Evaluation                | Accuracy  |
| ------------------------- | --------- |
| 20% split of Training.csv | 1.00      |
| Testing.csv (held-out)    | **0.976** |

The 20% split is inflated because the dataset contains many near-identical rows, so
the Testing.csv score is the fair figure to report.

---

## Setup (Windows, VS Code)

1. Open the `disease_prediction` folder in VS Code (**File → Open Folder**).
2. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   ```
3. Install the libraries:
   ```powershell
   python -m pip install -r requirements.txt
   ```

---

## How to Run

**1. Train the model** (only needed once, or after changing the data):

```powershell
python train_model.py
```

This prints the accuracy and per-disease report, saves the model to `models/`,
and shows a confusion matrix chart. Close the chart window to finish.

**2. Start the web app:**

```powershell
streamlit run app.py
```

Open the link shown in the terminal (usually http://localhost:8501).

**3. Or predict from the command line:**

```powershell
python predict.py high_fever headache nausea
python predict.py "skin rash, itching"
```

Use the dataset's symptom names, with underscores instead of spaces. Unknown names are
reported and ignored.

---

## Deployment (Streamlit Community Cloud)

1. Push the project to GitHub.
2. Go to **share.streamlit.io** and click **Create app**.
3. Select the repo, branch `main`, and main file `app.py`.
4. Under **Advanced settings**, set Python to **3.13**. The saved model needs the same
   Python and scikit-learn versions it was trained with.
5. Click **Deploy**.

After the first deployment, every `git push` updates the live app automatically.
If it doesn't refresh, use **Manage app → Reboot app**.

---

## Using the Python Code in Your Own Project

```python
from predict import predict_with_details

result = predict_with_details(["high_fever", "headache", "nausea"])
print(result["disease"], result["confidence"])
print("Ignored:", result["ignored"])
print("Other possibilities:", result["alternatives"])
print("Related symptoms:", result["related"])
```

---

## Future Work

- Symptom severity weighting
- Voice input or a chatbot interface
- NLP to extract symptoms from free text
- Compare more models (Logistic Regression, Gradient Boosting)

---

## Acknowledgements

- Dataset: Kaggle, "Disease Prediction Based on Symptoms" (pasindueranga)
- Project structure inspired by the public notebook by Tanu Nanda Prabhu
  (github.com/Tanu-N-Prabhu/Python)
- Built with scikit-learn, pandas, and Streamlit

This project is for educational purposes only.
