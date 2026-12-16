"""Ensure Disease_Prediction root is on sys.path for pytest regardless of cwd."""
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
