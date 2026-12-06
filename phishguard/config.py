"""Central configuration (paths + tunables). Override with environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"

FETCH_TIMEOUT = float(os.getenv("PG_FETCH_TIMEOUT", "5"))      # seconds per request
FETCH_MAX_BYTES = int(os.getenv("PG_FETCH_MAX_BYTES", 1_500_000))
FETCH_MAX_REDIRECTS = int(os.getenv("PG_FETCH_MAX_REDIRECTS", "3"))
FETCH_PAGES = os.getenv("PG_FETCH_PAGES", "1") == "1"           # set 0 to run URL-only (offline)
RATE_LIMIT = os.getenv("PG_RATE_LIMIT", "30 per minute")
USER_AGENT = "PhishLens/1.0 (+research; static-analysis only)"
