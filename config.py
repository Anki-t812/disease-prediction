"""Central place for file paths and settings."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - fallback if python-dotenv is absent
    load_dotenv = None

BASE_DIR = Path(__file__).resolve().parent

if load_dotenv is not None:
    load_dotenv(BASE_DIR / ".env", override=False)

DATA_DIR = BASE_DIR / "data"
KB_PATH = DATA_DIR / "disease_symptom_kb.csv"
SYNONYMS_PATH = DATA_DIR / "symptom_synonyms.json"
REFERENCES_PATH = DATA_DIR / "medical_references.json"

MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "disease_model.joblib"
AUX_MODELS_PATH = MODEL_DIR / "comparison_models.joblib"
META_PATH = MODEL_DIR / "meta.json"
ACCURACY_PLOT_PATH = MODEL_DIR / "accuracy_by_symptom_count.png"

RESULTS_DIR = BASE_DIR / "results"
COMPARISON_PATH = RESULTS_DIR / "model_comparison.csv"
CONFUSION_PAIRS_PATH = RESULTS_DIR / "confusion_pairs.csv"

STORAGE_DIR = BASE_DIR / "storage"
DB_PATH = STORAGE_DIR / "health_assistant.db"

RANDOM_STATE = 42
TRAIN_PER_DISEASE = 300   # simulated patients generated per disease for training
TEST_PER_DISEASE = 40     # simulated patients per disease for evaluation
TOP_K = 5                 # number of diseases shown in the app
MIN_SYMPTOMS_WARN = 3     # below this the app warns that results are unreliable


def get_llm_config():
    """Read configurable LLM settings from environment variables."""
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip()

    default_models = {
        "gemini": "gemini-2.5-flash",
        "openai": "gpt-4o-mini",
        "groq": "llama-3.3-70b-versatile",
        "ollama": "llama3.1:8b",
    }
    if not model and provider in default_models:
        model = default_models[provider]

    return {
        "provider": provider,
        "api_key": api_key,
        "model": model,
        "base_url": base_url,
    }
