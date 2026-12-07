
from pathlib import Path

# Project root
ROOT_DIR = Path(__file__).resolve().parents[2]

# Model directory
MODEL_DIR = ROOT_DIR / "models"

MODEL_PATH = MODEL_DIR / "best_model.pkl"
TRANSFORMER_PATH = MODEL_DIR / "transformer.pkl"

# Optional file containing original X.columns
FEATURES_PATH = MODEL_DIR / "feature_columns.json"

# API configuration
API_TITLE = "Coal Mine Bearing Predictive Maintenance API"
API_VERSION = "1.0.0"

API_URL = "http://127.0.0.1:8000"

# Columns excluded during model training
EXCLUDED_COLUMNS = [
    "record_id",
    "timestamp",
    "mine_id",
    "conveyor_id",
    "idler_id",
    "failure_within_7_days"
]

TARGET_COLUMN = "failure_within_7_days"

# Risk thresholds (configurable)
LOW_RISK_THRESHOLD = 0.30
HIGH_RISK_THRESHOLD = 0.70
