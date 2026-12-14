"""Central place for file paths and settings."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
TRAIN_PATH = BASE_DIR / "data" / "Training.csv"
TEST_PATH = BASE_DIR / "data" / "Testing.csv"
MODEL_PATH = BASE_DIR / "models" / "disease_model.joblib"

TARGET_COLUMN = "prognosis"
RANDOM_STATE = 42
TEST_SIZE = 0.2
