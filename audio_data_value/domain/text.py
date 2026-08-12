"""Frozen evaluation-time text normalisation (D-20, I-021).

Two conforming ASR implementations can differ by several WER points on
normalisation alone, so every parameter of the normaliser lives in
`experiments.yaml:eval_protocol.normalizer` and is hashed into
``eval_protocol_hash`` on every result row. Nothing here reads a value that is
not passed in.

Applied identically to reference and hypothesis:

1. Unicode normalisation to the declared form.
2. Lowercasing, when declared.
3. Digit expansion via the declared table.
4. Punctuation stripping, optionally preserving intra-word apostrophes.
5. Whitespace collapsing.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from .coerce import as_str, as_str_map

#: Typographic apostrophes unified to U+0027 so `keep_intra_word_apostrophe` is
#: a single rule rather than a per-codepoint parameter.
_APOSTROPHES = "’ʼ՚‘´`"

_WORD_APOSTROPHE = re.compile(r"(?<=\w)'(?=\w)")
_WHITESPACE = re.compile(r"\s+")
_DIGITS = re.compile(r"^\d+$")

UnicodeForm = Literal["NFC", "NFD", "NFKC", "NFKD"]
_FORMS: Mapping[str, UnicodeForm] = {"NFC": "NFC", "NFD": "NFD", "NFKC": "NFKC", "NFKD": "NFKD"}


def unicode_form(value: object) -> UnicodeForm:
    """Narrow a declared normalisation form, rejecting anything `unicodedata` cannot apply."""
    text = as_str(value)
    if text not in _FORMS:
        raise ValueError(f"unicode_form must be one of {sorted(_FORMS)}, got {text!r}")
    return _FORMS[text]


@dataclass(frozen=True)
class NormalizerConfig:
    """The manifest's normalizer block, as a plain value object."""

    unicode_form: UnicodeForm
    lowercase: bool
    strip_punctuation: bool
    keep_intra_word_apostrophe: bool
    collapse_whitespace: bool
    digit_expansion: Mapping[str, str]


def normalize(text: str, cfg: NormalizerConfig) -> str:
    """Normalise ``text`` under the frozen protocol (D-20)."""
    out = unicodedata.normalize(cfg.unicode_form, text)
    for ch in _APOSTROPHES:
        out = out.replace(ch, "'")
    if cfg.lowercase:
        out = out.lower()
    if cfg.digit_expansion:
        out = _expand_digits(out, cfg.digit_expansion)
    if cfg.strip_punctuation:
        out = _strip_punctuation(out, cfg.keep_intra_word_apostrophe)
    if cfg.collapse_whitespace:
        out = _WHITESPACE.sub(" ", out).strip()
    return out


def _expand_digits(text: str, table: Mapping[str, str]) -> str:
    tokens = text.split()
    out: list[str] = []
    for token in tokens:
        if token in table:
            out.append(table[token])
        elif _DIGITS.match(token):
            # Fall back to digit-by-digit expansion so an undeclared number is
            # still normalised deterministically rather than left as digits.
            expanded = [table.get(d, d) for d in token]
            out.append(" ".join(expanded))
        else:
            out.append(token)
    return " ".join(out)


def _strip_punctuation(text: str, keep_intra_word_apostrophe: bool) -> str:
    if keep_intra_word_apostrophe:
        placeholder = "\x00"
        text = _WORD_APOSTROPHE.sub(placeholder, text)
    else:
        placeholder = None  # type: ignore[assignment]
    kept: list[str] = []
    for ch in text:
        if ch == "\x00":
            kept.append(ch)
        elif ch.isspace() or unicodedata.category(ch).startswith(("P", "S")):
            kept.append(" ")
        else:
            kept.append(ch)
    out = "".join(kept)
    if keep_intra_word_apostrophe:
        out = out.replace("\x00", "'")
    return out


def config_from_manifest(block: Mapping[str, object]) -> NormalizerConfig:
    return NormalizerConfig(
        unicode_form=unicode_form(block["unicode_form"]),
        lowercase=bool(block["lowercase"]),
        strip_punctuation=bool(block["strip_punctuation"]),
        keep_intra_word_apostrophe=bool(block["keep_intra_word_apostrophe"]),
        collapse_whitespace=bool(block["collapse_whitespace"]),
        digit_expansion=as_str_map(block["digit_expansion"]),
    )
