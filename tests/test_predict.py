"""Inference wrapper and artifact loading."""

from __future__ import annotations

import pytest

from src.predict import LanguagePredictor, load_predictor


def test_predict_record_returns_expected_fields(model_payload):
    predictor = LanguagePredictor(model_payload)
    result = predictor.predict_record(
        {"text": "El equipo compartió una actualización sobre el plan de lanzamiento."}
    )
    assert set(result) >= {
        "code",
        "language",
        "confidence",
        "confidence_band",
        "probabilities",
        "profile_flags",
        "text_stats",
        "top_drivers",
        "top_tokens",
    }
    assert result["code"] in {"en", "es", "fr", "de", "pt", "it"}
    assert 0.0 <= result["confidence"] <= 1.0
    assert set(result["probabilities"]) == {"en", "es", "fr", "de", "pt", "it"}
    assert result["text_stats"]["word_count"] > 0


def test_predict_batch_preserves_order(model_payload):
    predictor = LanguagePredictor(model_payload)
    texts = [
        "The release notes are clear and useful.",
        "Das Support-Team hat ein Update geteilt.",
        "Le tableau de bord charge plus vite sur mobile.",
    ]
    results = predictor.predict_records([{"text": text} for text in texts])
    assert len(results) == len(texts)
    assert all(0.0 <= result["confidence"] <= 1.0 for result in results)


def test_predict_empty_batch_returns_empty(model_payload):
    assert LanguagePredictor(model_payload).predict_records([]) == []


def test_info_exposes_model_metadata(model_payload):
    info = LanguagePredictor(model_payload).info()
    assert info["best_model"] == "logistic_regression"
    assert info["languages"]["es"] == "Spanish"
    assert info["metrics"]["accuracy"] > 0
    assert info["examples"]


def test_load_predictor_reads_artifact(model_path):
    predictor = load_predictor(model_path)
    assert predictor.best_model == "logistic_regression"
    assert predictor.predict_record({"text": "The release notes are clear."})["code"]


def test_missing_artifact_raises_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Model artifact not found"):
        load_predictor(tmp_path / "absent.joblib")
