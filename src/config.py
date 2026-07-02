"""
config.py

Project configuration and file paths.
"""

from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# -----------------------------
# Data Paths
# -----------------------------
DATA_DIR = BASE_DIR / "data"

RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

RAW_DATA_PATH = RAW_DATA_DIR / "housing.csv"
INPUT_DATA_PATH = PROCESSED_DATA_DIR / "input.csv"
OUTPUT_DATA_PATH = PROCESSED_DATA_DIR / "output.csv"

# -----------------------------
# Model Paths
# -----------------------------
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "model.pkl"
PIPELINE_PATH = MODEL_DIR / "pipeline.pkl"


def create_directories():
    """
    Create required project directories if they do not exist.
    """

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)