"""Character statistics, script markers and confidence bands."""

from __future__ import annotations

from src.config import CONFIDENCE_BANDS
from src.text import compute_text_stats, confidence_band, script_markers


def test_stats_count_characters_and_words():
    stats = compute_text_stats("The platform team shared an update.")
    assert stats["char_count"] == 35
    assert stats["word_count"] == 6
    assert stats["diacritic_count"] == 0
    assert stats["non_ascii_ratio"] == 0.0


def test_stats_count_diacritics():
    stats = compute_text_stats("El equipo compartió una actualización técnica.")
    assert stats["diacritic_count"] == 3
    assert stats["non_ascii_ratio"] > 0


def test_stats_count_question_and_exclamation_marks():
    stats = compute_text_stats("¿Qué opinan? ¡Es urgente!")
    assert stats["question_count"] == 1
    assert stats["exclamation_count"] == 1


def test_script_markers_identify_distinctive_characters():
    assert any("ñ" in marker for marker in script_markers("El niño llegó."))
    assert any("ß" in marker for marker in script_markers("Die Straße ist frei."))
    assert any("non-ASCII" in marker for marker in script_markers("Ceci est déjà prêt."))


def test_ascii_text_is_marked():
    markers = script_markers("The release notes are clear.")
    assert "ASCII only" in markers
    assert "very short text" not in markers


def test_confidence_bands_map_boundaries():
    assert confidence_band(0.49, CONFIDENCE_BANDS) == "low"
    assert confidence_band(0.50, CONFIDENCE_BANDS) == "moderate"
    assert confidence_band(0.70, CONFIDENCE_BANDS) == "high"
    assert confidence_band(0.90, CONFIDENCE_BANDS) == "very high"
