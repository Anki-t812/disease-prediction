# Disease Prediction from Symptoms

A Random Forest model that predicts a likely disease from a list of symptoms.
Built as a minor project. Educational use only, not a medical diagnosis tool.

## Project structure

```
disease_prediction/
├── data/
│   ├── Training.csv          # symptoms (binary 0/1) + prognosis label
│   └── Testing.csv
├── models/                   # trained model is saved here
├── config.py                 # paths and settings
├── data_utils.py             # loading and cleaning the data
├── train_model.py            # trains and evaluates the model
├── predict.py                # predicts disease from symptoms
├── requirements.txt
└── README.md
```

## Setup in VS Code

1. Open the `disease_prediction` folder in VS Code (File → Open Folder).
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```
3. Install the libraries:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Train the model (this also shows the accuracy and a confusion matrix):

```bash
python train_model.py
```

Predict a disease:

```bash
python predict.py high_fever headache nausea
python predict.py "skin rash, itching"
```

Use the symptom names from the dataset (underscores instead of spaces, e.g. `high_fever`).
Unknown names are reported and ignored.

Or from Python:

```python
from predict import predict_disease

print(predict_disease(["high_fever", "headache", "nausea"]))
```

To see every symptom the model knows about:

```python
from data_utils import load_dataset, get_symptom_list
print(get_symptom_list(load_dataset()))
```

## Method

- **Input:** a binary vector, 1 if the symptom is present, 0 if not.
- **Model:** `RandomForestClassifier` with `class_weight="balanced"` to handle diseases with fewer samples.
- **Split:** 80/20 train/test, stratified by disease.
- **Evaluation:** `train_model.py` also scores the model on `Testing.csv`. The
  80/20 split from `Training.csv` gives inflated accuracy (near 1.00) because the
  dataset has many near-identical rows, so use the `Testing.csv` number for a fair result.

## Future work

- Streamlit web app for symptom input
- Symptom severity weighting
- Chatbot or voice input
- NLP for extracting symptoms from free text

## Data source

Kaggle: "Disease Prediction Based on Symptoms" (pasindueranga). Based on the
structure of the public project by Tanu Nanda Prabhu (github.com/Tanu-N-Prabhu/Python).
