"""Curated antonym / opposite-polarity lexicon for Phase 5.

All pairs are expressed in the existing 2,000-word Phase 2 vocabulary.  The
helper verifies coverage and compares baseline embedding cosine similarity
with angular separation on a supplied S^7 constellation.
"""
from __future__ import annotations

import math
import sys
from typing import Sequence

import numpy as np

# Curated opposite-polarity pairs (polarity/negation, spatial, operational,
# and general lexical opposites).  Stored once per unordered pair.
ANTONYM_PAIRS: list[tuple[str, str]] = [
    # Polarity & negation
    ("yes", "no"), ("yes", "not"), ("always", "never"), ("all", "none"),
    ("safe", "dangerous"), ("safe", "contaminated"), ("safe", "danger"),
    ("safe", "damaged"), ("safe", "failing"), ("clean", "contaminated"),
    ("open", "closed"), ("open", "shut"), ("stable", "critical"),
    ("alive", "dead"), ("online", "offline"), ("strong", "weak"),
    ("lost", "found"), ("win", "lose"), ("save", "lose"),
    ("help", "hurt"), ("correct", "wrong"), ("right", "wrong"),
    ("good", "bad"), ("better", "worse"), ("best", "worst"),
    ("normal", "critical"), ("healthy", "sick"), ("local", "foreign"),
    ("love", "hate"), ("peace", "war"),
    # Spatial & directional
    ("north", "south"), ("east", "west"), ("up", "down"),
    ("left", "right"), ("high", "low"), ("near", "far"),
    ("inside", "outside"), ("above", "below"), ("over", "under"),
    ("in", "out"), ("here", "there"), ("top", "bottom"),
    ("front", "back"), ("first", "last"), ("begin", "end"),
    ("arrive", "leave"), ("come", "go"),
    # Operational & telemetry
    ("on", "off"), ("start", "stop"), ("start", "finish"),
    ("continue", "stop"), ("hot", "cold"), ("wet", "dry"),
    ("fast", "slow"), ("light", "heavy"), ("dark", "light"),
    ("day", "night"), ("morning", "evening"), ("summer", "winter"),
    ("spring", "fall"), ("fire", "water"), ("ice", "fire"),
    ("flood", "dry"), ("sun", "rain"), ("rise", "fall"),
    ("send", "receive"),
    # General opposites
    ("big", "small"), ("long", "short"), ("rich", "poor"),
    ("buy", "sell"), ("give", "take"), ("same", "different"),
    ("many", "few"), ("more", "less"), ("young", "old"),
    ("new", "old"), ("early", "late"), ("before", "after"),
    ("man", "woman"), ("boy", "girl"), ("mother", "father"),
    ("easy", "hard"), ("simple", "complex"), ("question", "answer"),
    ("cause", "effect"), ("problem", "solution"),
    ("river", "mountain"), ("land", "water"),
]


def validate_pairs(
    vocab, pairs: Sequence[tuple[str, str]] = ANTONYM_PAIRS
) -> dict:
    """Verify pair coverage and uniqueness in the vocabulary."""
    word_set = set(vocab.words)
    missing: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    duplicates: list[tuple[str, str]] = []
    valid: list[tuple[str, str]] = []
    for a, b in pairs:
        if a not in word_set or b not in word_set:
            missing.append((a, b))
            continue
        key = tuple(sorted((a, b)))
        if key in seen:
            duplicates.append((a, b))
            continue
        seen.add(key)
        valid.append((a, b))
    return {
        "n_pairs": len(valid),
        "pairs": valid,
        "missing": missing,
        "duplicates": duplicates,
        "all_present": len(missing) == 0,
    }


def pair_indices(
    vocab, pairs: Sequence[tuple[str, str]] = ANTONYM_PAIRS
) -> np.ndarray:
    """Return integer vocabulary index pairs shape (P, 2)."""
    out = []
    for a, b in pairs:
        ia, ib = vocab.index(a), vocab.index(b)
        if ia is None or ib is None:
            continue
        out.append((ia, ib))
    return np.asarray(out, dtype=np.int64)


def build_antonym_map(
    vocab, pairs: Sequence[tuple[str, str]] = ANTONYM_PAIRS
) -> dict[str, set[str]]:
    """Map each lexicon word to its curated direct antonyms."""
    out: dict[str, set[str]] = {}
    for a, b in pairs:
        if vocab.index(a) is None or vocab.index(b) is None:
            continue
        out.setdefault(a, set()).add(b)
        out.setdefault(b, set()).add(a)
    return out


def pair_geometry_report(
    vocab,
    positions: np.ndarray,
    pairs: Sequence[tuple[str, str]] = ANTONYM_PAIRS,
) -> dict:
    """Compare baseline GloVe cosine vs pairwise angular separation on S^7."""
    valid = [(a, b) for a, b in pairs if vocab.index(a) is not None and vocab.index(b) is not None]
    ids = pair_indices(vocab, valid)
    if len(ids) == 0:
        return {"n_pairs": 0}
    glove_cos = np.sum(vocab.matrix[ids[:, 0]] * vocab.matrix[ids[:, 1]], axis=1)
    glove_angle = np.degrees(np.arccos(np.clip(glove_cos, -1.0, 1.0)))
    pos = np.asarray(positions, dtype=np.float64)
    dots = np.sum(pos[ids[:, 0]] * pos[ids[:, 1]], axis=1)
    angles = np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))

    def stats(arr):
        return {
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "std": float(np.std(arr)),
        }

    return {
        "n_pairs": int(len(ids)),
        "glove_cosine": stats(glove_cos),
        "glove_angle_deg": stats(glove_angle),
        "constellation_angle_deg": stats(angles),
        "constellation_dot": stats(dots),
        "pairs": valid,
    }


def log_lexicon_report(
    vocab,
    s7_weighted_positions: np.ndarray,
    *,
    stream=sys.stderr,
) -> dict:
    """Verify all pairs exist and log GloVe cosine vs. S7_weighted separation."""
    check = validate_pairs(vocab)
    geo = pair_geometry_report(vocab, s7_weighted_positions, check["pairs"])
    print(
        f"[antonym_lexicon] {check['n_pairs']} curated pairs, "
        f"missing={len(check['missing'])}, duplicates={len(check['duplicates'])}; "
        f"GloVe mean cosine={geo['glove_cosine']['mean']:.3f} "
        f"(angle {geo['glove_angle_deg']['mean']:.1f} deg) vs "
        f"S7_weighted mean separation={geo['constellation_angle_deg']['mean']:.1f} deg "
        f"(min {geo['constellation_angle_deg']['min']:.1f} deg)",
        file=stream,
        flush=True,
    )
    return {
        "validation": check,
        "geometry_with_weighted": geo,
    }


__all__ = [
    "ANTONYM_PAIRS",
    "build_antonym_map",
    "log_lexicon_report",
    "pair_geometry_report",
    "pair_indices",
    "validate_pairs",
]
