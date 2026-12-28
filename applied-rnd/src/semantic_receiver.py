"""Soft-decision semantic receiver for Phase 3.

Combines exact AWGN Gaussian log-likelihoods on a word constellation with a
language-model prior through beam search:

    score(w_1:T) = sum_t [ log P(y_t | w_t) + lambda * log P_LM(w_t | w_<t) ]
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .common import normalize_rows
from .lm_scorer import BaseLMScorer

DEFAULT_TOP_K = 15
DEFAULT_BEAM_WIDTH = 8
DEFAULT_LAMBDA = 1.0


def awgn_log_likelihood(
    received: np.ndarray,
    candidates: np.ndarray,
    sigma: float,
    *,
    include_constant: bool = True,
) -> np.ndarray:
    """Exact Gaussian AWGN log-likelihood log P(y | c) for each candidate.

    ``received`` is shape ``(d,)``, ``candidates`` shape ``(K, d)``.
    If ``include_constant`` is True the normalized Gaussian density constant
    ``-0.5*d*log(2*pi*sigma^2)`` is included; it cancels in candidate ranking.
    """
    y = np.asarray(received, dtype=np.float64)
    c = np.asarray(candidates, dtype=np.float64)
    if c.ndim == 1:
        c = c[None, :]
    sigma = float(max(sigma, 1e-12))
    diff = y[None, :] - c
    dist2 = np.sum(diff * diff, axis=1)
    ll = -dist2 / (2.0 * sigma * sigma)
    if include_constant:
        ll = ll - 0.5 * c.shape[1] * math.log(2.0 * math.pi * sigma * sigma)
    return ll.astype(np.float64)


def fading_awgn_log_likelihood(
    received: np.ndarray,
    candidates: np.ndarray,
    h_gain: float,
    sigma: float,
    *,
    include_constant: bool = True,
) -> np.ndarray:
    """Exact AWGN log-likelihood under known flat-fading gain h_t.

    log P(y | c, h) = -||y - h*c||^2 / (2*sigma^2) + normalization constant.
    With h_gain=1 this is identical to :func:`awgn_log_likelihood`.
    """
    y = np.asarray(received, dtype=np.float64)
    c = np.asarray(candidates, dtype=np.float64)
    if c.ndim == 1:
        c = c[None, :]
    sigma = float(max(sigma, 1e-12))
    h = float(h_gain)
    diff = y[None, :] - h * c
    dist2 = np.sum(diff * diff, axis=1)
    ll = -dist2 / (2.0 * sigma * sigma)
    if include_constant:
        ll = ll - 0.5 * c.shape[1] * math.log(2.0 * math.pi * sigma * sigma)
    return ll.astype(np.float64)


def channel_candidates_batch(
    received_batch: np.ndarray,
    codebook: np.ndarray,
    sigma: float,
    *,
    top_k: int = DEFAULT_TOP_K,
    codebook_norms: np.ndarray | None = None,
    fading_gains: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return top-K codebook ids and exact AWGN/fading log-likelihoods.

    ``received_batch`` is shape ``(T, d)``, ``codebook`` shape ``(V, d)``.
    ``fading_gains`` (optional) are known per-word CSI gains h_t of length T.
    Candidate pre-selection maximizes ``2*h_t*y_t.c - h_t^2*||c||^2``, which is
    exactly minus the Euclidean distance (up to y-only terms); final
    log-likelihoods always use the exact squared distance to ``h_t*c``.
    """
    y = np.asarray(received_batch, dtype=np.float64)
    if y.ndim == 1:
        y = y[None, :]
    cb = np.asarray(codebook, dtype=np.float64)
    T, d = y.shape
    V = cb.shape[0]
    k = min(int(top_k), V)
    if fading_gains is None:
        h = np.ones(T, dtype=np.float64)
    else:
        h = np.asarray(fading_gains, dtype=np.float64).reshape(-1)
        if h.shape[0] != T:
            raise ValueError(f"fading_gains length {h.shape[0]} != received rows {T}")
    dots = y @ cb.T
    if codebook_norms is None:
        norms2 = np.sum(cb * cb, axis=1)
    else:
        norms2 = np.asarray(codebook_norms, dtype=np.float64)
    pre = 2.0 * h[:, None] * dots - (h * h)[:, None] * norms2[None, :]
    idx = np.argpartition(-pre, k - 1, axis=1)[:, :k]
    row_idx = np.arange(T)[:, None]
    pre_sel = pre[row_idx, idx]
    order = np.argsort(-pre_sel, axis=1, kind="stable")
    idx = idx[row_idx, order]

    c_sel = cb[idx]  # (T, K, d)
    predicted = h[:, None, None] * c_sel
    diff = y[:, None, :] - predicted
    dist2 = np.sum(diff * diff, axis=2)
    sigma = float(max(sigma, 1e-12))
    constant = -0.5 * d * math.log(2.0 * math.pi * sigma * sigma)
    ll = constant - dist2 / (2.0 * sigma * sigma)
    return idx.astype(np.int64), ll.astype(np.float64)


def decode_phrase_raw(
    received: np.ndarray,
    codebook: np.ndarray,
    fading_gains: np.ndarray | None = None,
) -> np.ndarray:
    """Phase 2 nearest-neighbour / top-1 receiver (with optional known CSI)."""
    y = np.asarray(received, dtype=np.float64)
    if y.ndim == 1:
        y = y[None, :]
    cb = np.asarray(codebook, dtype=np.float64)
    dots = y @ cb.T
    if fading_gains is None:
        scores = dots
    else:
        h = np.asarray(fading_gains, dtype=np.float64).reshape(-1)
        norms2 = np.sum(cb * cb, axis=1)
        scores = 2.0 * h[:, None] * dots - (h * h)[:, None] * norms2[None, :]
    return np.argmax(scores, axis=1).astype(np.int64)


def soft_beam_decode_from_candidates(
    cand_ids: np.ndarray,
    cand_ll: np.ndarray,
    lm_scorer: BaseLMScorer,
    *,
    lm_weight: float = DEFAULT_LAMBDA,
    beam_width: int = DEFAULT_BEAM_WIDTH,
) -> np.ndarray:
    """Beam search given precomputed top-K channel candidates per position."""
    if cand_ids.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    if lm_weight == 0.0:
        return cand_ids[:, 0].astype(np.int64)
    B = max(1, int(beam_width))
    beams: list[tuple[float, tuple[int, ...]]] = [(0.0, tuple())]
    for t in range(cand_ids.shape[0]):
        c_ids = cand_ids[t].tolist()
        c_ll = cand_ll[t]
        expanded: list[tuple[float, tuple[int, ...], int]] = []
        for score, seq in beams:
            lm_scores = lm_scorer.log_prob_next_ids(seq, c_ids)
            total = score + c_ll + float(lm_weight) * lm_scores
            for rank, (cid, val) in enumerate(zip(c_ids, total)):
                expanded.append((float(val), seq + (int(cid),), rank))
        expanded.sort(key=lambda item: (-item[0], item[2], item[1]))
        beams = [(score, seq) for score, seq, _rank in expanded[:B]]
    return np.asarray(beams[0][1], dtype=np.int64)


def soft_beam_decode_phrase(
    received: np.ndarray,
    codebook: np.ndarray,
    lm_scorer: BaseLMScorer,
    sigma: float,
    *,
    lm_weight: float = DEFAULT_LAMBDA,
    beam_width: int = DEFAULT_BEAM_WIDTH,
    top_k: int = DEFAULT_TOP_K,
    fading_gains: np.ndarray | None = None,
) -> np.ndarray:
    """Decode one phrase with exact channel likelihoods + LM beam search.

    Supports known-CSI flat fading via ``fading_gains``.  ``lm_weight == 0``
    reduces exactly to the Phase 2 top-1 nearest-neighbour decoder.
    """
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
    return soft_beam_decode_from_candidates(
        cand_ids,
        cand_ll,
        lm_scorer,
        lm_weight=lm_weight,
        beam_width=beam_width,
    )

def soft_beam_decode_with_trace(
    received: np.ndarray,
    codebook: np.ndarray,
    lm_scorer: BaseLMScorer,
    sigma: float,
    *,
    lm_weight: float = DEFAULT_LAMBDA,
    beam_width: int = DEFAULT_BEAM_WIDTH,
    top_k: int = DEFAULT_TOP_K,
    fading_gains: np.ndarray | None = None,
) -> tuple[np.ndarray, list[dict]]:
    """Beam decoder returning per-step c_byte / c_gate entropy trajectories.

    At each word position t, ``c_byte`` is the raw top-K channel posterior
    softmax(log P(y_t | c_w)); ``c_gate`` aggregates the LM-conditioned beam
    expansion probabilities over the same K candidate words.  Entropy is in
    bits and bounded by log2(K).
    """
    y = np.asarray(received, dtype=np.float64)
    if y.ndim == 1:
        y = y[None, :]
    T = y.shape[0]
    if T == 0:
        return np.zeros(0, dtype=np.int64), []
    cand_ids, cand_ll = channel_candidates_batch(
        y, codebook, sigma, top_k=top_k, fading_gains=fading_gains
    )
    B = max(1, int(beam_width))
    beams: list[tuple[float, tuple[int, ...]]] = [(0.0, tuple())]
    trace: list[dict] = []
    for t in range(T):
        c_ids = cand_ids[t].tolist()
        c_ll = cand_ll[t]

        # c_byte: raw channel posterior over top-K candidates.
        cb = c_ll - np.max(c_ll)
        p_byte = np.exp(cb)
        p_byte /= max(float(p_byte.sum()), 1e-30)
        h_byte = float(-np.sum(p_byte * np.log2(np.maximum(p_byte, 1e-30))))
        top1_byte = float(np.max(p_byte))
        eff_byte = float(2.0 ** h_byte)

        expanded: list[tuple[float, tuple[int, ...], int]] = []
        for score, seq in beams:
            lm_scores = lm_scorer.log_prob_next_ids(seq, c_ids)
            total = score + c_ll + float(lm_weight) * lm_scores
            for rank, (cid, val) in enumerate(zip(c_ids, total)):
                expanded.append((float(val), seq + (int(cid),), rank))

        # c_gate: LM-conditioned beam expansion posterior aggregated by word.
        scores_arr = np.asarray([e[0] for e in expanded], dtype=np.float64)
        weights = np.exp(scores_arr - np.max(scores_arr))
        weights /= max(float(weights.sum()), 1e-30)
        mass = np.zeros(len(c_ids), dtype=np.float64)
        for (_, _seq, rank), prob in zip(expanded, weights):
            mass[rank] += prob
        mass /= max(float(mass.sum()), 1e-30)
        h_gate = float(-np.sum(mass * np.log2(np.maximum(mass, 1e-30))))
        top1_gate = float(np.max(mass))
        eff_gate = float(2.0 ** h_gate)
        top_rank = int(np.argmax(mass))
        trace.append(
            {
                "h_byte": h_byte,
                "h_gate": h_gate,
                "top1_byte": top1_byte,
                "top1_gate": top1_gate,
                "eff_k_byte": eff_byte,
                "eff_k_gate": eff_gate,
                "top_id": int(c_ids[top_rank]),
            }
        )

        expanded.sort(key=lambda item: (-item[0], item[2], item[1]))
        beams = [(score, seq) for score, seq, _rank in expanded[:B]]
    return np.asarray(beams[0][1], dtype=np.int64), trace


def build_digital_codebook(scheme, vocab_size: int) -> np.ndarray:
    """All dictionary codewords as unit-norm real BPSK symbol vectors."""
    return scheme.encode_batch(np.arange(vocab_size, dtype=np.int64)).astype(
        np.float64
    )


def build_s7_codebook(vocab_matrix: np.ndarray) -> np.ndarray:
    """Rebuild the exact Phase 2 learned S^7 constellation (R^8)."""
    from .constellations import optimize_sphere, pca_sphere_init

    init = pca_sphere_init(vocab_matrix, 8)
    return optimize_sphere(
        vocab_matrix,
        dim=8,
        steps=80,
        lr=0.015,
        top_k=8,
        lambda_attr=1.0,
        lambda_rep=20.0,
        seed=2,
        init=init,
    ).astype(np.float64)


__all__ = [
    "DEFAULT_BEAM_WIDTH",
    "DEFAULT_LAMBDA",
    "DEFAULT_TOP_K",
    "awgn_log_likelihood",
    "build_digital_codebook",
    "build_s7_codebook",
    "channel_candidates_batch",
    "decode_phrase_raw",
    "fading_awgn_log_likelihood",
    "soft_beam_decode_from_candidates",
    "soft_beam_decode_phrase",
    "soft_beam_decode_with_trace",
]
