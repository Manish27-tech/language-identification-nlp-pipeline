"""FastAPI language-identification endpoints."""

from __future__ import annotations


def test_health_reports_model(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model"] == "logistic_regression"


def test_languages_endpoint_lists_six_languages(client):
    payload = client.get("/api/languages").json()
    assert len(payload["languages"]) == 6
    assert payload["languages"]["it"] == "Italian"


def test_model_endpoint_returns_metadata(client):
    payload = client.get("/api/model").json()
    for key in (
        "best_model",
        "metrics",
        "group_importance",
        "feature_importance",
        "examples",
        "languages",
    ):
        assert key in payload
    assert payload["metrics"]["accuracy"] > 0


def test_examples_endpoint_returns_reference_texts(client):
    payload = client.get("/api/examples").json()
    assert len(payload["examples"]) >= 3
    assert all("profile" in example for example in payload["examples"])


def test_predict_endpoint_returns_language(client):
    response = client.post(
        "/api/predict",
        json={"text": "Gracias por documentar la migración; la lista de soporte ayudó."},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["code"] in {"en", "es", "fr", "de", "pt", "it"}
    assert payload["language"]
    assert 0.0 <= payload["confidence"] <= 1.0
    assert isinstance(payload["probabilities"], dict)
    assert isinstance(payload["profile_flags"], list)
    assert isinstance(payload["top_tokens"], list)
    assert payload["text_stats"]["char_count"] > 0


def test_batch_endpoint_scores_multiple_texts(client):
    response = client.post(
        "/api/predict/batch",
        json={
            "texts": [
                {"text": "The release notes are clear and useful."},
                {"text": "Il team ha condiviso un aggiornamento sul piano di lancio."},
            ]
        },
    )
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2


def test_predict_rejects_blank_text(client):
    assert client.post("/api/predict", json={"text": ""}).status_code == 422


def test_predict_rejects_missing_text(client):
    assert client.post("/api/predict", json={}).status_code == 422


def test_batch_rejects_empty_list(client):
    assert client.post("/api/predict/batch", json={"texts": []}).status_code == 422


def test_index_serves_interface(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Lingua / Lens" in response.text
