"""Polarity/negation guard bits and polarity-aware top-path rescoring.

The hybrid header carries 4 guard bits computed from the intended phrase:
  bit3: explicit negation marker present
  bit2: positive-polarity token present
  bit1: negative-polarity token present
  bit0: hazard/critical token present
The receiver can use these bits to prefer lattice/LM paths whose decoded
polarity profile matches the header, instead of accepting a fluent but
opposite-polarity sentence.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .constellations_v2 import CRITICAL_WORDS
from .phase2_ood import AUG_NEG_COMPOUNDS, NEGATION_TOKENS
from .phase2_vocab_aug import AUG_POLARITY_CLASSES, COMPOUNDS, COMPOUND_INFO
from .ood_corpus import POLARITY_CLASSES
from .semantic_receiver import channel_candidates_batch
from .fast_decoder import _batch_lm_scores

HAZARD_WORDS = set(CRITICAL_WORDS) | {
    "fire", "flood", "bleeding", "critical", "failing", "danger",
    "dangerous", "contaminated", "injured", "injury", "unconscious",
    "wildfire", "cyclone", "tornado", "smoke", "storm", "mudslide",
    "not_safe", "not_stable", "not_clean", "power_down", "power_out",
    "no_power", "no_water", "not_strong",
}


def flags_from_tokens(
    tokens: Sequence[str],
    classes: dict[str, set[str]],
    neg_markers: set[str] | None = None,
) -> int:
    negs = set(NEGATION_TOKENS) | set(AUG_NEG_COMPOUNDS)
    if neg_markers is not None:
        negs = neg_markers
    ts = list(tokens)
    b_neg = any(w in negs for w in ts)
    b_pos = any(w in classes.get("POSITIVE", set()) for w in ts)
    b_negv = any(w in classes.get("NEGATIVE", set()) for w in ts)
    b_haz = any(w in HAZARD_WORDS for w in ts)
    return (
        (int(b_neg) << 3)
        | (int(b_pos) << 2)
        | (int(b_negv) << 1)
        | int(b_haz)
    )


def flags_from_ids(
    ids: Sequence[int],
    vocab,
    classes: dict[str, set[str]],
    neg_markers: set[str] | None = None,
) -> int:
    return flags_from_tokens(
        [vocab.words[int(i)] for i in ids], classes, neg_markers
    )


def mismatch_bits(a: int, b: int) -> int:
    return int(bin((int(a) ^ int(b)) & 0xF).count("1"))


def beam_paths_from_candidates(
    cand_ids: np.ndarray,
    cand_ll: np.ndarray,
    lm_scorer,
    *,
    lm_weight: float = 0.5,
    beam_width: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Beam search returning all final paths (B, T) and their scores."""
    ids = np.asarray(cand_ids, dtype=np.int64)
    ll = np.asarray(cand_ll, dtype=np.float64)
    T, K = ids.shape
    B = max(1, int(beam_width))
    if T == 0 or K == 0:
        return np.empty((0, T), dtype=np.int64), np.empty(0, dtype=np.float64)
    beam_scores = np.zeros(1, dtype=np.float64)
    beam_seqs = np.empty((1, 0), dtype=np.int64)
    for t in range(T):
        c_ids = ids[t]
        c_ll = ll[t]
        contexts = [tuple(row.tolist()) for row in beam_seqs]
        lm_scores = _batch_lm_scores(lm_scorer, contexts, c_ids.tolist())
        totals = (
            beam_scores[:, None] + c_ll[None, :]
            + float(lm_weight) * lm_scores
        )
        flat = totals.ravel()
        order = np.argsort(-flat, kind="stable")[: min(B, flat.size)]
        parent = order // K
        rank = order % K
        new_seqs = np.empty((order.size, t + 1), dtype=np.int64)
        if t:
            new_seqs[:, :t] = beam_seqs[parent]
        new_seqs[:, t] = c_ids[rank]
        beam_seqs = new_seqs
        beam_scores = flat[order]
    order = np.argsort(-beam_scores, kind="stable")
    return beam_seqs[order], beam_scores[order]


def guarded_decode_phrase(
    received: np.ndarray,
    codebook: np.ndarray,
    lm_scorer,
    sigma: float,
    *,
    expected_flags: int | None = None,
    vocab=None,
    classes: dict[str, set[str]] | None = None,
    neg_markers: set[str] | None = None,
    lm_weight: float = 0.5,
    beam_width: int = 16,
    top_k: int = 15,
    fading_gains: np.ndarray | None = None,
    mode: str = "hard",
    penalty: float = 6.0,
) -> dict:
    """Decode with optional header-guided polarity/negation re-ranking."""
    y = np.asarray(received, dtype=np.float64)
    if y.ndim == 1:
        y = y[None, :]
    cand_ids, cand_ll = channel_candidates_batch(
        y, codebook, sigma, top_k=top_k, fading_gains=fading_gains
    )
    paths, scores = beam_paths_from_candidates(
        cand_ids, cand_ll, lm_scorer,
        lm_weight=lm_weight, beam_width=beam_width,
    )
    if paths.shape[0] == 0:
        return {"decoded": np.zeros(y.shape[0], dtype=np.int64), "mismatch": 0,
                "flags": 0, "expected_flags": expected_flags, "used_guard": False}
    if expected_flags is None or vocab is None or classes is None:
        return {
            "decoded": paths[0],
            "mismatch": 0,
            "flags": flags_from_ids(paths[0], vocab, classes, neg_markers) if vocab else 0,
            "expected_flags": expected_flags,
            "used_guard": False,
        }
    flags = np.asarray([
        flags_from_ids(seq, vocab, classes, neg_markers) for seq in paths
    ], dtype=np.int64)
    mism = np.asarray([
        mismatch_bits(int(f), int(expected_flags)) for f in flags
    ], dtype=np.int64)
    if mode == "hard":
        order = np.lexsort((-scores, mism))
    else:
        adjusted = scores - float(penalty) * mism
        order = np.lexsort((-adjusted, mism))
    best = int(order[0])
    return {
        "decoded": paths[best],
        "mismatch": int(mism[best]),
        "flags": int(flags[best]),
        "expected_flags": int(expected_flags),
        "used_guard": True,
        "guard_changed": bool(best != 0),
    }


__all__ = [
    "HAZARD_WORDS",
    "beam_paths_from_candidates",
    "flags_from_ids",
    "flags_from_tokens",
    "guarded_decode_phrase",
    "mismatch_bits",
]
