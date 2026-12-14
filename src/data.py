"""CSV loading, validation and dataset summaries."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import (
    DATASET_PATH,
    FEATURE_NAMES,
    LANGUAGE_CODES,
    LANGUAGES,
    STAT_FEATURES,
    TARGET,
    TEXT_COLUMN,
)


def load_dataset(path: str | Path | None = None) -> dict[str, pd.DataFrame]:
    dataset_path = Path(path or DATASET_PATH)
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}. Run `python scripts/build_dataset.py`."
        )
    frame = pd.read_csv(dataset_path)
    required = set(FEATURE_NAMES + [TARGET, "split"])
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"dataset missing columns: {sorted(missing)}")
    if not set(frame["split"].unique()).issubset({"train", "test"}):
        raise ValueError("split column must contain train or test")
    if not set(frame[TARGET].unique()).issubset(set(LANGUAGE_CODES)):
        raise ValueError("target must contain supported language codes")
    if frame[FEATURE_NAMES].isna().any().any():
        raise ValueError("dataset contains missing feature values")
    if (frame[TEXT_COLUMN].str.strip() == "").any():
        raise ValueError("dataset contains empty texts")
    train = frame[frame["split"] == "train"]
    test = frame[frame["split"] == "test"]
    if len(train) == 0 or len(test) == 0:
        raise ValueError("dataset must contain non-empty train and test splits")
    missing_train = set(LANGUAGE_CODES) - set(train[TARGET].unique())
    missing_test = set(LANGUAGE_CODES) - set(test[TARGET].unique())
    if missing_train or missing_test:
        raise ValueError("each split must contain every supported language")
    return {
        "train": train.drop(columns=["split"]).reset_index(drop=True),
        "test": test.drop(columns=["split"]).reset_index(drop=True),
    }


def split_features_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return frame[FEATURE_NAMES].copy(), frame[TARGET].astype(str)


def dataset_summary(data: dict[str, pd.DataFrame]) -> dict:
    train = data["train"]
    test = data["test"]
    languages = []
    for code in LANGUAGE_CODES:
        train_rows = int((train[TARGET] == code).sum())
        test_rows = int((test[TARGET] == code).sum())
        languages.append(
            {
                "code": code,
                "name": LANGUAGES[code],
                "train_rows": train_rows,
                "test_rows": test_rows,
                "share_train": round(train_rows / max(len(train), 1), 4),
            }
        )
    return {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "language_count": len(LANGUAGE_CODES),
        "languages": languages,
        "stat_features": STAT_FEATURES,
        "mean_char_count_train": round(float(train["char_count"].mean()), 1),
        "mean_word_count_train": round(float(train["word_count"].mean()), 1),
        "non_ascii_rate_train": round(float((train["non_ascii_ratio"] > 0).mean()), 4),
        "diacritic_rate_train": round(float((train["diacritic_count"] > 0).mean()), 4),
    }
