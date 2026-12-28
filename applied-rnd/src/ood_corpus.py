"""Phase 4 OOD general-prose and adversarial negation/polarity test sets."""
from __future__ import annotations

from typing import Sequence

import numpy as np

# 16 everyday general-prose phrases using only the Phase 2 2,000-word vocab.
# Kept away from emergency-domain n-gram contexts to stress OOD generalization.
OOD_PHRASES: list[str] = [
    "children play games in the park",
    "she read books every evening after dinner",
    "we visit the city market on sunday",
    "friends and family walk home together",
    "the teacher told a story to students",
    "we listen to music and songs at home",
    "they dance and play at the party",
    "the dog ran across the garden",
    "he has coffee with friends every morning",
    "we watch a movie on the weekend",
    "the train arrived at the station early",
    "she has dinner with her family",
    "the sun is hot over the lake",
    "children play and run near the beach",
    "the student wrote a long letter to her friend",
    "we walk along the road to the shop",
]

# Critical polarity classes: preserving the class preserves operational meaning
# even if a synonym is decoded; jumping to another class is a polarity flip.
POLARITY_CLASSES: dict[str, set[str]] = {
    "POSITIVE": {"safe", "clean", "stable", "open", "strong", "clear"},
    "NEGATIVE": {
        "danger", "dangerous", "contaminated", "fire", "flood", "bleeding",
        "injured", "injury", "critical", "failing", "weak", "lost",
        "offline", "closed", "damaged", "low",
    },
    "NEGATION": {"no", "not", "never", "without"},
}

# 18 adversarial emergency phrases where a single critical word flip reverses
# operational meaning.  Each spec lists (position, expected_word, class).
ADVERSARIAL_SPECS: list[dict] = [
    {
        "phrase": "water supply clean no danger",
        "critical": [(2, "clean", "POSITIVE"), (3, "no", "NEGATION"), (4, "danger", "NEGATIVE")],
    },
    {
        "phrase": "water supply contaminated not clean",
        "critical": [(2, "contaminated", "NEGATIVE"), (3, "not", "NEGATION"), (4, "clean", "POSITIVE")],
    },
    {
        "phrase": "bridge route open not closed",
        "critical": [(2, "open", "POSITIVE"), (3, "not", "NEGATION"), (4, "closed", "NEGATIVE")],
    },
    {
        "phrase": "bridge route closed do not cross",
        "critical": [(2, "closed", "NEGATIVE"), (4, "not", "NEGATION")],
    },
    {
        "phrase": "no injury everyone safe",
        "critical": [(0, "no", "NEGATION"), (1, "injury", "NEGATIVE"), (3, "safe", "POSITIVE")],
    },
    {
        "phrase": "injury found everyone safe",
        "critical": [(0, "injury", "NEGATIVE"), (3, "safe", "POSITIVE")],
    },
    {
        "phrase": "patient breathing stable not critical",
        "critical": [(2, "stable", "POSITIVE"), (3, "not", "NEGATION"), (4, "critical", "NEGATIVE")],
    },
    {
        "phrase": "patient breathing critical not stable",
        "critical": [(2, "critical", "NEGATIVE"), (3, "not", "NEGATION"), (4, "stable", "POSITIVE")],
    },
    {
        "phrase": "north ridge camp safe no fire",
        "critical": [(3, "safe", "POSITIVE"), (4, "no", "NEGATION"), (5, "fire", "NEGATIVE")],
    },
    {
        "phrase": "north ridge camp fire danger",
        "critical": [(3, "fire", "NEGATIVE"), (4, "danger", "NEGATIVE")],
    },
    {
        "phrase": "medical team safe and strong",
        "critical": [(2, "safe", "POSITIVE"), (4, "strong", "POSITIVE")],
    },
    {
        "phrase": "medical team injured and bleeding",
        "critical": [(2, "injured", "NEGATIVE"), (4, "bleeding", "NEGATIVE")],
    },
    {
        "phrase": "water filter clean drink safe",
        "critical": [(2, "clean", "POSITIVE"), (4, "safe", "POSITIVE")],
    },
    {
        "phrase": "water supply danger do not drink",
        "critical": [(2, "danger", "NEGATIVE"), (4, "not", "NEGATION")],
    },
    {
        "phrase": "generator power stable not failing",
        "critical": [(2, "stable", "POSITIVE"), (3, "not", "NEGATION"), (4, "failing", "NEGATIVE")],
    },
    {
        "phrase": "generator power failing not stable",
        "critical": [(2, "failing", "NEGATIVE"), (3, "not", "NEGATION"), (4, "stable", "POSITIVE")],
    },
    {
        "phrase": "radio signal strong not lost",
        "critical": [(2, "strong", "POSITIVE"), (3, "not", "NEGATION"), (4, "lost", "NEGATIVE")],
    },
    {
        "phrase": "radio signal weak lost offline",
        "critical": [(2, "weak", "NEGATIVE"), (3, "lost", "NEGATIVE"), (4, "offline", "NEGATIVE")],
    },
]

ADVERSARIAL_PHRASES: list[str] = [spec["phrase"] for spec in ADVERSARIAL_SPECS]


def polarity_preservation_counts(
    decoded_ids: Sequence[int],
    vocab,
    spec: dict,
) -> tuple[int, int]:
    """Return (preserved critical-polarity tokens, total annotated tokens)."""
    dec_words = [vocab.words[int(i)] for i in decoded_ids]
    hits = 0
    total = 0
    for pos, _expected, cls in spec["critical"]:
        total += 1
        if pos < len(dec_words) and dec_words[pos] in POLARITY_CLASSES[cls]:
            hits += 1
    return hits, total


def all_ood_tokens() -> list[str]:
    return [tok for p in OOD_PHRASES for tok in p.split()]


def all_adversarial_tokens() -> list[str]:
    return [tok for spec in ADVERSARIAL_SPECS for tok in spec["phrase"].split()]


__all__ = [
    "ADVERSARIAL_PHRASES",
    "ADVERSARIAL_SPECS",
    "OOD_PHRASES",
    "POLARITY_CLASSES",
    "all_adversarial_tokens",
    "all_ood_tokens",
    "polarity_preservation_counts",
]
