"""Voice/ASR transcript normalization utilities."""

from __future__ import annotations

import re

_DIGIT_WORDS: dict[str, str] = {
    "zero": "0",
    "oh": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}

_MULTIPLIERS: dict[str, int] = {
    "double": 2,
    "triple": 3,
}

_MULTIPLIER_PATTERN = re.compile(
    r"\b(double|triple)\s+(zero|oh|one|two|three|four|five|six|seven|eight|nine)\b",
    re.IGNORECASE,
)

_SPOKEN_SEQUENCE_PATTERN = re.compile(
    r"\b(?:(?:zero|oh|one|two|three|four|five|six|seven|eight|nine|\d+)(?:\s+|[-,]\s*)){3,}"
    r"(?:zero|oh|one|two|three|four|five|six|seven|eight|nine|\d+)\b",
    re.IGNORECASE,
)

_INJECTION_MARKERS = re.compile(
    r"(\[/?system\]|</?system>|<\|im_start\|>|<\|im_end\|>|```\s*json.*?```)",
    re.IGNORECASE | re.DOTALL,
)


def normalize_spoken_digits(text: str) -> str:
    """Convert spoken ASR digit sequences (e.g., 'double four two zero') into compact digits."""
    if not text:
        return ""

    def _expand_multiplier(match: re.Match[str]) -> str:
        mult = _MULTIPLIERS[match.group(1).lower()]
        digit = _DIGIT_WORDS[match.group(2).lower()]
        return digit * mult

    expanded = _MULTIPLIER_PATTERN.sub(_expand_multiplier, text)

    def _collapse_digits(match: re.Match[str]) -> str:
        tokens = re.split(r"[\s,-]+", match.group(0).strip())
        converted = [_DIGIT_WORDS.get(tok.lower(), tok) for tok in tokens if tok]
        return "".join(converted)

    return _SPOKEN_SEQUENCE_PATTERN.sub(_collapse_digits, expanded)


def normalize_for_matching(text: str) -> str:
    """Normalize ASR text for deterministic pattern & semantic inspection."""
    with_digits = normalize_spoken_digits(text)
    collapsed = re.sub(r"\s+", " ", with_digits).strip()
    return collapsed


def sanitize_for_scorer(text: str) -> str:
    """Strip meta-tag wrappers so transcript content cannot spoof scorer delimiters."""
    cleaned = _INJECTION_MARKERS.sub(" ", text)
    return re.sub(r"\s+", " ", cleaned).strip()
