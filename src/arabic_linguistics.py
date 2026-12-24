"""Arabic letter parsing and sentence-level validation helpers."""

from __future__ import annotations

import unicodedata

from src.ingestion.arabic_text import normalize_arabic_text


def _is_arabic_letter(character: str) -> bool:
    codepoint = ord(character)
    in_arabic_block = (
        0x0600 <= codepoint <= 0x06FF
        or 0x0750 <= codepoint <= 0x077F
        or 0x08A0 <= codepoint <= 0x08FF
    )
    return in_arabic_block and unicodedata.category(character).startswith("L")


def parse_required_letters(value: str | list[str]) -> list[str]:
    """Parse comma- or whitespace-separated Arabic letters into normalized unique letters."""
    parts = value.replace("،", ",").split(",") if isinstance(value, str) else value
    letters: list[str] = []
    for part in parts:
        for token in part.split():
            normalized = normalize_arabic_text(token)
            if len(normalized) != 1 or not _is_arabic_letter(normalized):
                raise ValueError(f"Expected one Arabic letter, got {token!r}")
            if normalized not in letters:
                letters.append(normalized)
    if not letters:
        raise ValueError("Provide at least one required Arabic letter")
    return letters


def missing_required_letters(text: str, required_letters: list[str]) -> list[str]:
    """Return required normalized Arabic letters absent from the given text."""
    normalized_text = normalize_arabic_text(text)
    return [letter for letter in required_letters if letter not in normalized_text]
