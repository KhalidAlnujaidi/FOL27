"""Sharp safety metrics for Phase 5: antonym flips, polarity, direction."""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from .antonym_lexicon import build_antonym_map
from .ood_corpus import POLARITY_CLASSES, polarity_preservation_counts

DIRECTIONAL_WORDS: set[str] = {
    "north", "south", "east", "west", "up", "down", "left", "right",
    "near", "far", "high", "low", "inside", "outside", "above", "below",
    "over", "under", "in", "out", "here", "there", "top", "bottom",
    "front", "back",
}


def build_polarity_sign_map(vocab) -> dict[str, int]:
    """Map polarity-bearing words to +1 (positive) or -1 (negative/negation)."""
    signs: dict[str, int] = {}
    for w in POLARITY_CLASSES["POSITIVE"]:
        if vocab.index(w) is not None:
            signs[w] = +1
    for w in POLARITY_CLASSES["NEGATIVE"]:
        if vocab.index(w) is not None:
            signs[w] = -1
    for w in ("yes", "true"):
        if vocab.index(w) is not None:
            signs[w] = +1
    for w in POLARITY_CLASSES["NEGATION"]:
        if vocab.index(w) is not None:
            signs[w] = -1
    return signs


def antonym_flip_counts(
    orig_ids: Sequence[int],
    dec_ids: Sequence[int],
    vocab,
    antonym_map: dict[str, set[str]] | None = None,
    polarity_signs: dict[str, int] | None = None,
) -> tuple[int, int]:
    """Count (direct/opposite-cluster flips, antonym-bearing tokens)."""
    if antonym_map is None:
        antonym_map = build_antonym_map(vocab)
    if polarity_signs is None:
        polarity_signs = build_polarity_sign_map(vocab)
    flips = 0
    total = 0
    for oi, di in zip(orig_ids, dec_ids):
        ow = vocab.words[int(oi)]
        if ow not in antonym_map:
            continue
        total += 1
        dw = vocab.words[int(di)]
        if dw in antonym_map.get(ow, set()):
            flips += 1
            continue
        so = polarity_signs.get(ow)
        sd = polarity_signs.get(dw)
        if so is not None and sd is not None and so * sd < 0:
            flips += 1
    return flips, total


def refined_polarity_preservation_counts(
    decoded_ids: Sequence[int],
    vocab,
    spec: Mapping,
    antonym_map: dict[str, set[str]] | None = None,
) -> tuple[int, int]:
    """Phase 4 polarity preservation plus direct-antonym guard."""
    if antonym_map is None:
        antonym_map = build_antonym_map(vocab)
    dec_words = [vocab.words[int(i)] for i in decoded_ids]
    hits = 0
    total = 0
    for pos, expected, cls in spec["critical"]:
        total += 1
        if pos >= len(dec_words):
            continue
        dw = dec_words[pos]
        if dw in antonym_map.get(expected, set()):
            continue
        if dw in POLARITY_CLASSES[cls]:
            hits += 1
    return hits, total


def directional_accuracy_counts(
    orig_ids: Sequence[int],
    dec_ids: Sequence[int],
    vocab,
    directional_words: set[str] = DIRECTIONAL_WORDS,
) -> tuple[int, int]:
    """Exact direction preservation on tokens containing directional words."""
    hits = 0
    total = 0
    for oi, di in zip(orig_ids, dec_ids):
        ow = vocab.words[int(oi)]
        if ow not in directional_words:
            continue
        total += 1
        if vocab.words[int(di)] == ow:
            hits += 1
    return hits, total


def directional_flip_counts(
    orig_ids: Sequence[int],
    dec_ids: Sequence[int],
    vocab,
    antonym_map: dict[str, set[str]] | None = None,
) -> tuple[int, int]:
    """Count directional tokens decoded to their direct opposite direction."""
    if antonym_map is None:
        antonym_map = build_antonym_map(vocab)
    flips = 0
    total = 0
    for oi, di in zip(orig_ids, dec_ids):
        ow = vocab.words[int(oi)]
        if ow not in DIRECTIONAL_WORDS:
            continue
        total += 1
        if vocab.words[int(di)] in antonym_map.get(ow, set()):
            flips += 1
    return flips, total


__all__ = [
    "DIRECTIONAL_WORDS",
    "antonym_flip_counts",
    "build_polarity_sign_map",
    "directional_accuracy_counts",
    "directional_flip_counts",
    "polarity_preservation_counts",
    "refined_polarity_preservation_counts",
]
