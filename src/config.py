"""Project paths and language-identification settings."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
REPORTS_DIR = ROOT_DIR / "reports"
DATA_DIR = ROOT_DIR / "data"
WEB_DIR = ROOT_DIR / "web"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
DATASET_PATH = DATA_DIR / "languages.csv"

RANDOM_STATE = 42
DEFAULT_CV_FOLDS = 3

TARGET = "language"
TEXT_COLUMN = "text"
LANGUAGES = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "pt": "Portuguese",
    "it": "Italian",
}
LANGUAGE_CODES = list(LANGUAGES)

STAT_FEATURES = [
    "char_count",
    "word_count",
    "diacritic_count",
    "non_ascii_ratio",
    "unique_char_ratio",
    "question_count",
    "exclamation_count",
]
FEATURE_NAMES = [TEXT_COLUMN] + STAT_FEATURES
FEATURE_GROUPS = {
    "orthography": [TEXT_COLUMN, "diacritic_count", "non_ascii_ratio"],
    "shape": ["char_count", "word_count", "unique_char_ratio"],
    "punctuation": ["question_count", "exclamation_count"],
}

CONFIDENCE_BANDS = (
    (0.50, "low"),
    (0.70, "moderate"),
    (0.90, "high"),
    (1.01, "very high"),
)
