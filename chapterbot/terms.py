"""Shared word rules: which words are too generic to score or to flag for review."""

from __future__ import annotations

import unicodedata

# Everyday tech words: hearing or writing them right says nothing about proper-noun handling.
GENERIC = {
    "AI", "OSS", "OS", "PC", "PR", "LLM", "API", "CLI", "UI", "URL", "IT", "SNS", "AND", "THE", "OF", "TO",
    "IN", "IS",
}


def is_generic(word: str) -> bool:
    w = unicodedata.normalize("NFKC", word).strip()
    return len(w) < 2 or w.isdigit() or w.upper() in GENERIC
