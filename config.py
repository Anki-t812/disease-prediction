"""Central place for file paths and settings."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

KB_PATH = BASE_DIR / "data" / "disease_symptom_kb.csv"

MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "disease_model.joblib"
META_PATH = MODEL_DIR / "meta.json"
ACCURACY_PLOT_PATH = MODEL_DIR / "accuracy_by_symptom_count.png"

RESULTS_DIR = BASE_DIR / "results"
COMPARISON_PATH = RESULTS_DIR / "model_comparison.csv"

RANDOM_STATE = 42
TRAIN_PER_DISEASE = 300   # simulated patients generated per disease for training
TEST_PER_DISEASE = 40     # simulated patients per disease for evaluation
TOP_K = 5                 # number of diseases shown in the app
MIN_SYMPTOMS_WARN = 3     # below this the app warns that results are unreliable
