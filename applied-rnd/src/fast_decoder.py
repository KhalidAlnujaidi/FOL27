"""Sprint 4: fast vectorized causal lattice/beam decoder.

Keeps exact channel log-likelihoods (no flat/unweighted Top-K discarding) and
scores LM transitions in batches for n-gram scoring.  For arbitrary LM
backends without a batch method it falls back to per-beam calls.
"""
from __future__ import annotations

import math
import time
from typing import Sequence

import numpy as np

from .common import normalize_rows
from .semantic_receiver import (
    DEFAULT_BEAM_WIDTH,
    DEFAULT_LAMBDA,
    DEFAULT_TOP_K,
    BaseLMScorer,
    channel_candidates_batch,
    decode_phrase_raw,
)


def _batch_lm_scores(
    lm_scorer: BaseLMScorer,
    contexts: Sequence[Sequence[int]],
    cand_ids: Sequence[int],
) -> np.ndarray:
    if hasattr(lm_scorer, "batch_log_prob_next_ids"):
        return np.asarray(
            lm_scorer.batch_log_prob_next_ids(contexts, cand_ids), dtype=np.float64
        )
    rows = [
        lm_scorer.log_prob_next_ids(ctx, cand_ids) for ctx in contexts
    ]
    return np.asarray(rows, dtype=np.float64)


def fast_beam_decode_from_candidates(
    cand_ids: np.ndarray,
    cand_ll: np.ndarray,
    lm_scorer: BaseLMScorer,
    *,
    lm_weight: float = DEFAULT_LAMBDA,
    beam_width: int = DEFAULT_BEAM_WIDTH,
) -> np.ndarray:
    """Vectorized beam search over the exact Top-K acoustic lattice."""
    ids = np.asarray(cand_ids, dtype=np.int64)
    ll = np.asarray(cand_ll, dtype=np.float64)
    if ids.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    if lm_weight == 0.0:
        return ids[:, 0].astype(np.int64)
    T, K = ids.shape
    B = max(1, int(beam_width))
    if K == 0:
        return np.zeros(T, dtype=np.int64)
    beam_scores = np.zeros(1, dtype=np.float64)
    beam_seqs = np.empty((1, 0), dtype=np.int64)
    for t in range(T):
        c_ids = ids[t]
        c_ll = ll[t]
        contexts = [tuple(row.tolist()) for row in beam_seqs]
        lm_scores = _batch_lm_scores(lm_scorer, contexts, c_ids.tolist())
        totals = (
            beam_scores[:, None]
            + c_ll[None, :]
            + float(lm_weight) * lm_scores
        )
        flat = totals.ravel()
        order = np.argsort(-flat, kind="stable")
        # Stable sort preserves beam-major/rank order for exact ties; current
        # slow decoder tie-breaks by rank then sequence.  Ties are vanishingly
        # rare with continuous channel log-likelihoods.
        take = order[: min(B, flat.size)]
        parent = take // K
        rank = take % K
        new_seqs = np.empty((take.size, t + 1), dtype=np.int64)
        if t:
            new_seqs[:, :t] = beam_seqs[parent]
        new_seqs[:, t] = c_ids[rank]
        beam_seqs = new_seqs
        beam_scores = flat[take]
    return beam_seqs[int(np.argmax(beam_scores))].astype(np.int64)


def fast_beam_decode_with_candidates(
    cand_ids: np.ndarray,
    cand_ll: np.ndarray,
    lm_scorer: BaseLMScorer,
    *,
    lm_weight: float = DEFAULT_LAMBDA,
    beam_width: int = DEFAULT_BEAM_WIDTH,
    flat_unweighted: bool = False,
) -> np.ndarray:
    """Fast beam decode; optional flat_unweighted ablation for diagnostics."""
    if flat_unweighted:
        # Diagnostic ablation: discard acoustic LL weights, keep only Top-K
        # membership (all candidates equal channel score).
        ll = np.zeros_like(np.asarray(cand_ll, dtype=np.float64))
        return fast_beam_decode_from_candidates(
            cand_ids, ll, lm_scorer, lm_weight=lm_weight, beam_width=beam_width
        )
    return fast_beam_decode_from_candidates(
        cand_ids, cand_ll, lm_scorer,
        lm_weight=lm_weight, beam_width=beam_width,
    )


def fast_decode_phrase(
    received: np.ndarray,
    codebook: np.ndarray,
    lm_scorer: BaseLMScorer,
    sigma: float,
    *,
    lm_weight: float = DEFAULT_LAMBDA,
    beam_width: int = DEFAULT_BEAM_WIDTH,
    top_k: int = DEFAULT_TOP_K,
    fading_gains: np.ndarray | None = None,
    flat_unweighted: bool = False,
) -> np.ndarray:
    y = np.asarray(received, dtype=np.float64)
    if y.ndim == 1:
        y = y[None, :]
    T = y.shape[0]
    if T == 0:
        return np.zeros(0, dtype=np.int64)
    if lm_weight == 0.0:
        return decode_phrase_raw(y, codebook, fading_gains=fading_gains)
    cand_ids, cand_ll = channel_candidates_batch(
        y, codebook, sigma, top_k=top_k, fading_gains=fading_gains
    )
    if flat_unweighted:
        cand_ll = np.zeros_like(cand_ll)
    return fast_beam_decode_from_candidates(
        cand_ids, cand_ll, lm_scorer,
        lm_weight=lm_weight, beam_width=beam_width,
    )


def _dict_bytes(obj, seen=None) -> int:
    """Very small recursive memory-ish estimator for reporting footprint."""
    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen:
        return 0
    seen.add(oid)
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    total = 64  # rough object overhead
    if isinstance(obj, dict):
        for k, v in obj.items():
            total += _dict_bytes(k, seen) + _dict_bytes(v, seen)
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            total += _dict_bytes(v, seen)
    elif isinstance(obj, (int, float, bool, str)):
        return 0
    elif hasattr(obj, "__dict__"):
        total += _dict_bytes(obj.__dict__, seen)
    return total


def model_memory_report(lm_scorer: BaseLMScorer, codebook: np.ndarray) -> dict:
    cb32 = np.asarray(codebook, dtype=np.float32)
    cb64 = np.asarray(codebook, dtype=np.float64)
    out = {
        "codebook_float32_kb": cb32.nbytes / 1024.0,
        "codebook_float64_kb": cb64.nbytes / 1024.0,
        "candidate_lattice_kb_T6_K15": (
            6 * 15 * (8 + 8) + 6 * 15 * 8 + 8 * 6 * 8
        ) / 1024.0,
        "lm_backend": lm_scorer.backend_name,
        "lm_vocab_size": int(lm_scorer.vocab_size),
    }
    if hasattr(lm_scorer, "bi") and lm_scorer.bi is not None:
        out["lm_bigram_matrix_kb"] = float(lm_scorer.bi.nbytes / 1024.0)
    if hasattr(lm_scorer, "tri") and isinstance(lm_scorer.tri, dict):
        out["lm_trigram_rows_kb"] = float(
            sum(v.nbytes for v in lm_scorer.tri.values()) / 1024.0
        )
        out["lm_trigram_dict_entries"] = int(len(lm_scorer.tri))
    if hasattr(lm_scorer, "uni"):
        out["lm_unigram_kb"] = float(lm_scorer.uni.nbytes / 1024.0)
    out["estimated_total_kb"] = float(sum(
        v for k, v in out.items() if k.endswith("_kb")
    ))
    return out


__all__ = [
    "fast_beam_decode_from_candidates",
    "fast_beam_decode_with_candidates",
    "fast_decode_phrase",
    "model_memory_report",
]
