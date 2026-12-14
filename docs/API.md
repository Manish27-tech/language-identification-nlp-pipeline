# API Guide

Base URL: `http://127.0.0.1:8000`

Interactive docs: `/docs` (Swagger UI) and `/redoc`.

## Health

```http
GET /api/health
```

```json
{"status": "ok", "model": "logistic_regression"}
```

Returns `503` when the service started without a trained artifact.

## Languages

```http
GET /api/languages
```

```json
{"languages": {"en": "English", "es": "Spanish", "fr": "French", "de": "German", "pt": "Portuguese", "it": "Italian"}}
```

## Model metadata

```http
GET /api/model
```

Returns the selected model, holdout metrics, full probability metadata, feature and group importance, reference examples and training timestamp.

## Examples

```http
GET /api/examples
```

Returns one holdout sample per language with observed label, predicted language, probability, confidence band, script markers and character cues.

## Predict one text

```http
POST /api/predict
Content-Type: application/json
```

```json
{"text": "El equipo de plataforma compartió una actualización sobre el plan de lanzamiento. ¿Qué opinan?"}
```

Validation: `text` is required, 1–2,000 characters.

Response fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `code` | string | winning language code |
| `language` | string | winning language name |
| `confidence` | float | probability of the winning class |
| `confidence_band` | string | low / moderate / high / very high |
| `probabilities` | object | all six codes, sorted descending |
| `profile_flags` | string[] | script markers and length signals |
| `text_stats` | object | character, word, diacritic, ASCII and punctuation statistics |
| `top_drivers` | object[] | strongest global features |
| `top_tokens` | object[] | weighted character n-grams supporting the verdict |

Example (abridged):

```json
{
  "code": "es",
  "language": "Spanish",
  "confidence": 0.9758,
  "confidence_band": "very high",
  "probabilities": {"es": 0.9758, "pt": 0.0107, "fr": 0.0074, "it": 0.0028, "en": 0.0021, "de": 0.0012},
  "profile_flags": ["es: ¿", "non-ASCII characters"],
  "text_stats": {"char_count": 156, "word_count": 25, "diacritic_count": 4, "non_ascii_ratio": 0.0321, "unique_char_ratio": 0.1667, "question_count": 1, "exclamation_count": 0},
  "top_drivers": [{"feature": "text", "group": "orthography", "importance": 0.7795}],
  "top_tokens": [{"token": " el", "weight": 0.1164, "direction": "supports"}]
}
```

## Predict a batch

```http
POST /api/predict/batch
Content-Type: application/json
```

```json
{
  "texts": [
    {"text": "The release notes are clear and useful."},
    {"text": "Das Support-Team hat ein Update geteilt."}
  ]
}
```

Accepts 1–32 texts and returns `{"predictions": [...]}` in request order.

## Errors

| Status | Cause |
| --- | --- |
| `422` | Missing/blank text, text over 2,000 characters, empty or oversized batch |
| `503` | Model artifact missing at startup |
| `500` | Unexpected inference failure |

## CLI equivalents

```bash
python -m src info
python -m src predict --text "Bonjour, la migration est prête."
python -m src predict --file examples/spanish_text.json
python -m src serve --port 8000
```

## Client example

```python
import httpx

response = httpx.post(
    "http://127.0.0.1:8000/api/predict",
    json={"text": "Le tableau de bord charge plus vite sur mobile."},
    timeout=10,
)
response.raise_for_status()
print(response.json()["language"], response.json()["confidence"])
```
