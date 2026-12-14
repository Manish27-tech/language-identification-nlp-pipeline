"""Synthetic multilingual generator behaviour."""

from __future__ import annotations

from src.config import FEATURE_NAMES, LANGUAGES, TARGET
from src.generator import build_dataset, label_counts


def test_build_dataset_returns_requested_rows():
    rows = build_dataset(train_per_language=20, test_per_language=5, seed=3)
    assert len(rows) == 150
    assert sum(row["split"] == "train" for row in rows) == 120
    assert sum(row["split"] == "test" for row in rows) == 30


def test_build_dataset_is_deterministic():
    first = build_dataset(train_per_language=15, test_per_language=5, seed=11)
    second = build_dataset(train_per_language=15, test_per_language=5, seed=11)
    assert first == second


def test_different_seeds_produce_different_rows():
    first = build_dataset(train_per_language=10, test_per_language=4, seed=1)
    second = build_dataset(train_per_language=10, test_per_language=4, seed=2)
    assert first != second


def test_every_text_has_the_full_schema():
    rows = build_dataset(train_per_language=8, test_per_language=3, seed=5)
    expected = set(FEATURE_NAMES + [TARGET, "split", "text_id"])
    for row in rows:
        assert set(row) == expected
        assert row[TARGET] in LANGUAGES
        assert row["text"].strip()
        assert row["char_count"] > 0
        assert row["word_count"] >= 3
        assert 0 <= row["non_ascii_ratio"] <= 1


def test_label_counts_cover_every_language():
    rows = build_dataset(train_per_language=10, test_per_language=4, seed=9)
    train_counts = label_counts(rows, "train")
    test_counts = label_counts(rows, "test")
    assert set(train_counts) == set(LANGUAGES.values())
    assert sum(train_counts.values()) == 60
    assert sum(test_counts.values()) == 24
    assert sum(label_counts(rows).values()) == 84
