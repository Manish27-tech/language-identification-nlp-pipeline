# Language Identification NLP Pipeline

An end-to-end, CPU-friendly NLP pipeline that identifies the language of short text across **six languages**: English, Spanish, French, German, Portuguese and Italian. It includes deterministic synthetic data, character n-gram and script features, four classifiers, stratified cross-validation, holdout evaluation, permutation importance, character-level evidence, a FastAPI service, a browser interface, tests, CI and documentation.

This is a distinct addition to my public portfolio: earlier NLP projects classified news topics, movie sentiment, support intents, phishing mail and toxic comments. This one is **multilingual orthographic identification** — the signal lives in characters, diacritics and morphology rather than in topic vocabulary.

> **Synthetic benchmark.** The corpus is generated from templates with controlled label noise. Scores validate pipeline mechanics and reproducibility; they are not evidence of forensic or production language identification.

## Highlights

- Six-class language ID: `en`, `es`, `fr`, `de`, `pt`, `it`
- Character TF-IDF (`char_wb`, 2–4 grams) plus seven script/shape signals
- Logistic regression, calibrated linear SVM, SGD log-loss and multinomial Naive Bayes
- 3-fold stratified CV with macro F1, ROC AUC OVR, log loss and balanced accuracy
- Permutation importance by feature and by signal group
- Per-verdict character n-gram evidence
- Confidence bands and script markers (accented characters, ASCII-only, length extremes)
- FastAPI JSON API, batch endpoint and dependency-free browser UI
- Deterministic dataset, committed model artifact, pytest suite and GitHub Actions CI
- MIT licensed

## Results (synthetic holdout, 960 texts)

Best model selected by mean cross-validated macro F1: **logistic regression**.

| Metric | Value |
| --- | --- |
| Accuracy | 0.9625 |
| Balanced accuracy | 0.9627 |
| Macro F1 | 0.9625 |
| Weighted F1 | 0.9625 |
| ROC AUC (OVR) | 0.9772 |
| Log loss | 0.2490 |

Per-language holdout quality:

| Language | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| English | 0.9437 | 0.9679 | 0.9557 | 156 |
| Spanish | 0.9688 | 0.9568 | 0.9627 | 162 |
| French | 0.9625 | 0.9686 | 0.9655 | 159 |
| German | 0.9688 | 0.9394 | 0.9538 | 165 |
| Portuguese | 0.9500 | 0.9560 | 0.9530 | 159 |
| Italian | 0.9812 | 0.9874 | 0.9843 | 159 |

Cross-validation (3 folds, mean scores):

| Model | Accuracy | Macro F1 | ROC AUC | Log loss |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.9727 | 0.9727 | 0.9840 | 0.1952 |
| Linear SVM (calibrated) | 0.9727 | 0.9727 | 0.9847 | 0.1763 |
| SGD log-loss | 0.9682 | 0.9682 | 0.9843 | 0.3247 |
| Multinomial NB | 0.9727 | 0.9727 | 0.9844 | 0.6959 |

Permutation importance assigns about **86%** of the signal to orthography (`text` and non-ASCII ratio), **14%** to shape, and effectively none to punctuation. The most common holdout errors are German↔English and Spanish↔Portuguese — linguistically sensible neighbours in a synthetic Latin-script corpus.

### Figures

| Confusion matrix | Per-language quality |
| --- | --- |
| ![Confusion matrix](reports/confusion_matrix.png) | ![Per-language metrics](reports/class_metrics.png) |

| Model comparison | Balanced corpus |
| --- | --- |
| ![CV comparison](reports/cv_comparison.png) | ![Language support](reports/language_support.png) |

| Signal groups |
| --- |
| ![Group importance](reports/group_importance.png) |

## Dataset

Rebuild the committed CSV deterministically:

```bash
python scripts/build_dataset.py
```

- 4,800 texts: 3,840 train / 960 test
- 640 train + 160 test per language before label noise
- Six languages with language-specific templates, greetings and suffixes
- 8 topic nouns and 8 product nouns per language, 10 templates per language
- Optional multi-sentence samples, uppercase variants and localized punctuation
- 3% random label noise so the corpus is not perfectly separable

Columns: `text_id`, `text`, `char_count`, `word_count`, `diacritic_count`, `non_ascii_ratio`, `unique_char_ratio`, `question_count`, `exclamation_count`, `language`, `split`.

Cross-validation uses only the training split; the holdout split is scored once after model selection.

## Pipeline

1. **Generate** a balanced, deterministic multilingual stream (`src/generator.py`).
2. **Validate** schema, supported labels, split integrity, language coverage and non-empty text (`src/data.py`).
3. **Preprocess** text with character n-gram TF-IDF and median-imputed, standardized script features (`src/features.py`).
4. **Compare** four classifiers with 3-fold stratified CV on accuracy, balanced accuracy, macro/weighted F1, ROC AUC OVR and log loss (`src/models.py`).
5. **Select** the best model by mean macro F1 and refit on the full training split.
6. **Evaluate** once on the holdout split; write metrics, 6×6 confusion matrix, per-class chart, model comparison and corpus chart (`src/evaluate.py`).
7. **Explain** with permutation importance and linear character n-gram weights (`src/explain.py`).
8. **Serve** the artifact through FastAPI and the browser UI (`src/api.py`, `web/`).

## Quickstart

```bash
python -m pip install -r requirements.txt
python scripts/build_dataset.py
python -m src.train --cv-folds 3
python -m pytest
python -m ruff check src tests scripts
```

Serve the app:

```bash
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. Committed `artifacts/model.joblib` and `artifacts/metadata.json` let the API start without retraining.

CLI examples:

```bash
python scripts/predict_example.py
python scripts/predict_example.py --file examples/spanish_text.json
python -m src predict --text "Bonjour, la migration est prête."
python -m src info
```

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Liveness and model name |
| `GET` | `/api/languages` | Supported codes and names |
| `GET` | `/api/examples` | Reference holdout texts |
| `GET` | `/api/model` | Metadata, metrics, importances and examples |
| `POST` | `/api/predict` | Identify one text |
| `POST` | `/api/predict/batch` | Identify 1–32 texts |
| `GET` | `/` | Browser interface |

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"El equipo de plataforma compartió una actualización sobre el plan de lanzamiento. ¿Qué opinan?"}'
```

Response (abridged):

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

The live model returns the full probability and evidence lists.

## Project Structure

```text
.
├── .github/workflows/ci.yml    # lint, dataset rebuild, tests, train, readiness
├── artifacts/                  # committed model.joblib + metadata.json
├── data/languages.csv          # committed synthetic dataset
├── docs/                       # architecture, model card, data card, API guide
├── examples/                   # English, Spanish and German payloads
├── reports/                    # metrics and generated figures
├── scripts/                    # dataset build, readiness, example scoring
├── src/                        # config, generator, features, models, train, API
├── tests/                      # pytest suite
├── web/                        # browser interface
├── Dockerfile
├── Makefile
├── pyproject.toml
└── requirements.txt
```

## Docker

```bash
docker build -t language-identification .
docker run --rm -p 8000:8000 language-identification
```

The image rebuilds the dataset, trains the reference pipeline and serves the API with a health check.

## Engineering Notes

- **Determinism:** fixed seed, fixed split and fixed random state for CV, estimators and permutation importance.
- **Leakage control:** vectorizer, imputer and scaler live inside the scikit-learn pipeline, fitted within each fold.
- **Model selection:** cross-validated macro F1, with ROC AUC and log loss reported as secondary checks. The holdout split is untouched until the final evaluation.
- **Serialization:** one joblib payload stores the model, language registry, metrics, importances, confidence bands and UI examples.
- **Tests:** cover configuration, generator determinism, schema validation, character features, model registry, multiclass metrics, cues, inference, API contracts and full training orchestration.
- **Lint and CI:** ruff (`E`, `F`, `I`, `B`) and GitHub Actions on Python 3.11.
- **No network dependency:** all data is generated locally.

## Limitations

- Template-generated text is repetitive; real social text includes code-switching, transliteration, slang and very short inputs.
- Latin-script languages share many characters, so short or numeric strings are inherently ambiguous.
- The 3% label noise is uniform and random, unlike real annotation disagreement or multilingual authors.
- Character models can learn corpus artefacts (topics, name spellings) rather than language structure.
- Six languages only; no script detection beyond Latin characters.
- A probability is not a statement about the author's nationality or identity.

## Ethical Use

Language identification can be misused for profiling. This project is a benchmark and portfolio demonstration, not a surveillance tool. Do not infer ethnicity, nationality or intent from a predicted language, and do not deploy without validation on the target domain, human review and a privacy assessment.

## License

MIT. See [LICENSE](LICENSE).
