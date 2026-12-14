# Architecture

## Flow

```text
scripts/build_dataset.py
        │
        ▼
data/languages.csv ──► src/data.py ──► train / test split
                                          │        │
                                          │        └── holdout (used once)
                                          ▼
                                   src/features.py
                       char_wb TF-IDF + 7 script/shape signals
                                          │
                                          ▼
                                    src/models.py
                     CV over 4 classifiers, select by macro F1
                                          │
                                          ▼
                                    src/train.py
               final fit ──► evaluation ──► importance ──► artifacts
                                          │
                     ┌────────────────────┼────────────────────┐
                     ▼                    ▼                    ▼
               joblib payload       JSON reports        PNG figures
                     │
                     ▼
               src/predict.py ──► src/api.py ──► web/
```

## Modules

| Module | Responsibility |
| --- | --- |
| `src/config.py` | Paths, seeds, language registry, schema, feature groups, confidence bands |
| `src/text.py` | Character statistics, distinctive-script markers and confidence banding |
| `src/generator.py` | Deterministic multilingual template corpus with label noise |
| `src/data.py` | CSV loading, validation and dataset summaries |
| `src/features.py` | Character TF-IDF pipeline and numeric preprocessing |
| `src/models.py` | Candidate estimators, CV scoring and model selection |
| `src/evaluate.py` | Multiclass metrics and report figures |
| `src/explain.py` | Permutation importance and character n-gram evidence |
| `src/train.py` | Orchestration, artifact and report export |
| `src/predict.py` | Artifact loading and inference |
| `src/schemas.py` | Pydantic request/response contracts |
| `src/api.py` | FastAPI routes and static UI mount |
| `src/__main__.py` | CLI: `info`, `predict`, `serve` |

## Data contract

Rows must contain `text`, seven script/shape features, a supported `language` code and `split ∈ {train, test}`. Loading fails on missing columns, unknown splits, unsupported codes, missing values, blank text or a split that lacks any language. No preprocessing state is learned before the train/test split.

## Feature design

- **Character TF-IDF:** `char_wb`, 2–4 grams, sublinear TF, 7,000 features, lowercase. Captures prefixes, suffixes, digraphs, accents and punctuation conventions.
- **Script block:** character count, word count, diacritic count, non-ASCII ratio, unique-character ratio, question marks and exclamation marks. Median-imputed and standardized inside the pipeline.
- **Text-only baseline:** multinomial Naive Bayes uses character counts without numeric features, since its likelihood model expects non-negative inputs.

Character n-grams are the right inductive bias for language ID: function words, morphology and orthography produce stable substrings, while word-level topic vocabulary does not.

## Model selection

Stratified 3-fold CV on the training split, shared folds, six scoring functions. Selection is by mean macro F1 because all six languages matter equally and each has roughly equal support. ROC AUC OVR and log loss act as secondary checks: a model can win F1 while being poorly calibrated, and that trade-off is visible.

The holdout split is scored once after selection. Metrics, confusion matrix, importances and evidence come from that single pass.

## Inference contract

`LanguagePredictor` recomputes script statistics from raw text, assembles the model frame, runs `predict_proba`, and returns the full probability distribution sorted descending, plus confidence band, script markers and weighted character n-gram evidence for the winning class. Evidence weights come from linear coefficients; calibrated SVMs read coefficients from the fitted base estimator, and Naive Bayes falls back to log-probability differences.

## Failure behaviour

- Missing artifact: startup returns an app whose `/api/health` responds `503` with a training hint.
- Empty, missing or oversized text: rejected by Pydantic (`422`).
- Batch size outside 1–32: rejected by Pydantic (`422`).
- Unknown model file: `FileNotFoundError` with the expected path.

## Determinism

Generator, split, CV folds, estimators and permutation importance use seed `42`. Rebuilding and retraining reproduces the committed metrics on the same scikit-learn major version. CI retrains from scratch to catch drift.
