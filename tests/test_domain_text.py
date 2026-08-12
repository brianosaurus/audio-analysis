"""Frozen normalisation golden cases — D-20, I-021, R-004."""

from __future__ import annotations

import pytest

from audio_data_value.domain.text import NormalizerConfig, normalize

DIGITS = {
    str(i): w
    for i, w in enumerate(
        ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    )
}

CFG = NormalizerConfig(
    unicode_form="NFKC",
    lowercase=True,
    strip_punctuation=True,
    keep_intra_word_apostrophe=True,
    collapse_whitespace=True,
    digit_expansion=DIGITS,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # punctuation
        ("Hello, world!", "hello world"),
        ("well -- maybe; not.", "well maybe not"),
        # casing
        ("THE QUICK Brown FOX", "the quick brown fox"),
        # contractions keep their intra-word apostrophe
        ("don't stop", "don't stop"),
        ("Don’t stop", "don't stop"),
        ("'quoted'", "quoted"),
        # numerals expand via the declared table
        ("i have 3 cats", "i have three cats"),
        ("route 66", "route six six"),
        # whitespace
        ("  spaced   out \n text ", "spaced out text"),
        # empty hypothesis is legal and normalises to empty
        ("", ""),
        ("   ", ""),
        # unicode form
        ("ﬁnal", "final"),
    ],
)
def test_normalisation_golden_cases(raw: str, expected: str) -> None:
    assert normalize(raw, CFG) == expected


def test_special_and_language_tokens_are_stripped_as_punctuation() -> None:
    """Whisper special tokens are removed before scoring; angle brackets are symbols."""
    assert normalize("<|en|><|transcribe|> hello", CFG) == "en transcribe hello"


def test_normalisation_is_idempotent() -> None:
    once = normalize("Hello, World's 7 Wonders!", CFG)
    assert normalize(once, CFG) == once


def test_disabled_options_are_honoured() -> None:
    cfg = NormalizerConfig("NFKC", False, False, False, False, {})
    assert normalize("Hello,  World!", cfg) == "Hello,  World!"


def test_apostrophe_can_be_dropped_when_not_kept() -> None:
    cfg = NormalizerConfig("NFKC", True, True, False, True, {})
    assert normalize("don't", cfg) == "don t"
