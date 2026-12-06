"""Central configuration."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
RATE_LIMIT = os.getenv("PL_RATE_LIMIT", "60 per minute")
LIME_SAMPLES = int(os.getenv("PL_LIME_SAMPLES", "1000"))
