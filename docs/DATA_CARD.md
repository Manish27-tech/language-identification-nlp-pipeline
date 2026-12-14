# Data Card — Synthetic Multilingual Corpus

## Summary

`data/languages.csv` is a deterministic, synthetic corpus of 4,800 English, Spanish, French, German, Portuguese and Italian comments built for language-identification experiments. It contains no real users, no scraped content and no personal data.

## Generation

```bash
python scripts/build_dataset.py --train-per-language 640 --test-per-language 160 --seed 42
```

The generator in `src/generator.py` combines:

- 10 language-specific sentence templates per language
- 8 topic nouns and 8 product nouns per language
- Localized greetings and suffixes
- Optional second sentence, uppercase variants and punctuation
- 3% random label noise across supported languages
- A shuffled final order with stable `L00000` text IDs

The split is fixed per language before shuffling: 3,840 train / 960 test.

## Schema

| Column | Type | Description |
| --- | --- | --- |
| `text_id` | string | `L00000`-style identifier |
| `text` | string | comment body |
| `char_count` | integer | character count |
| `word_count` | integer | whitespace-token count |
| `diacritic_count` | integer | non-ASCII alphabetic characters |
| `non_ascii_ratio` | float | non-ASCII characters / total characters |
| `unique_char_ratio` | float | distinct lowercase characters / total characters |
| `question_count` | integer | `?` count |
| `exclamation_count` | integer | `!` count |
| `language` | string | one of `en`, `es`, `fr`, `de`, `pt`, `it` |
| `split` | string | `train` or `test` |

## Validation

`src/data.py` rejects:

- missing file or missing columns
- splits other than `train` / `test`
- unsupported language codes
- missing feature values
- blank texts
- empty train or test partitions
- a split that misses any supported language

## Privacy

No real comment, author, email address, IP address or platform identifier is present. Templates and noun banks were authored for this repository.

## Known biases

- Templates are repetitive, English-centric in structure, and cover only six Latin-script languages.
- Language-specific vocabulary and accents make classes easier to separate than organic short text.
- The 3% random noise is uniform; real annotation disagreement clusters around ambiguous or code-switched inputs.
- Uppercase variants preserve accents and vocabulary, which may inflate robustness compared with real social text.
- No dialect, regional or register variation is modelled.

## Appropriate use

Pipeline validation, regression testing, demos and teaching. Not suitable for estimating real-world language-ID accuracy, and not suitable for identity inference or profiling.
