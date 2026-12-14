"""Character n-gram preprocessing for language identification."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import STAT_FEATURES, TEXT_COLUMN


def char_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        min_df=1,
        max_features=7_000,
        sublinear_tf=True,
        lowercase=True,
    )


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        [
            ("char", char_vectorizer(), TEXT_COLUMN),
            ("num", numeric, STAT_FEATURES),
        ],
        remainder="drop",
    )


def build_pipeline(classifier) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", build_preprocessor()),
            ("clf", classifier),
        ]
    )


def build_text_pipeline(classifier) -> Pipeline:
    return Pipeline(
        [
            (
                "preprocess",
                ColumnTransformer(
                    [("char", char_vectorizer(), TEXT_COLUMN)], remainder="drop"
                ),
            ),
            ("clf", classifier),
        ]
    )


def feature_manifest() -> dict:
    return {
        "text": {
            "column": TEXT_COLUMN,
            "char_tfidf": "char_wb 2-4 grams, sublinear, max 7000",
        },
        "stats": {
            "features": STAT_FEATURES,
            "impute": "median",
            "scale": "standard",
        },
        "feature_count": len(STAT_FEATURES) + 1,
    }
