"""Character statistics and script markers for language identification."""

from __future__ import annotations

import re
import unicodedata

WORD_RE = re.compile(r"\S+")
DISTINCTIVE = {
    "es": "ñ¿¡",
    "fr": "çœ",
    "de": "äöüß",
    "pt": "ãõç",
    "it": "àèìòù",
}


def compute_text_stats(text: str) -> dict:
    letters = [char for char in text if char.isalpha()]
    non_ascii = [char for char in text if ord(char) > 127]
    return {
        "char_count": len(text),
        "word_count": len(WORD_RE.findall(text)),
        "diacritic_count": sum(
            1 for char in letters if unicodedata.combining(char) or ord(char) > 127
        ),
        "non_ascii_ratio": round(len(non_ascii) / max(len(text), 1), 4),
        "unique_char_ratio": round(len(set(text.lower())) / max(len(text), 1), 4),
        "question_count": text.count("?"),
        "exclamation_count": text.count("!"),
    }


def script_markers(text: str) -> list[str]:
    lowered = text.lower()
    markers = []
    for code, characters in DISTINCTIVE.items():
        hits = sorted({char for char in characters if char in lowered})
        if hits:
            markers.append(f"{code}: {' '.join(hits)}")
    if any(ord(char) > 127 for char in text):
        markers.append("non-ASCII characters")
    if all(ord(char) < 128 for char in text):
        markers.append("ASCII only")
    if len(text) < 24:
        markers.append("very short text")
    if len(WORD_RE.findall(text)) >= 28:
        markers.append("long text")
    return markers


def confidence_band(confidence: float, bands) -> str:
    for threshold, label in bands:
        if confidence < threshold:
            return label
    return bands[-1][1]
