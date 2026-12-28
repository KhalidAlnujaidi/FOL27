"""Antonym-Repulsive S^7 constellation (Phase 5).

Extends the Phase 4 importance-weighted S^7 optimizer with a Counter-Fitting
antonym-repulsion loss.  Semantic attraction is zeroed for curated antonym
pairs, and surviving violations of the antipodal margin are pushed apart:

    L_AR = lambda_ant * sum_(u,w in A) max(0, delta - (1 - c_u.c_w))^2

with ``delta`` in [1.5, 2.0] (default 1.85; dot <= -0.85, ~148 deg).
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.sparse import csr_matrix

from .common import normalize_rows
from .constellations import _attraction_operator, pca_sphere_init


def _attraction_operator_zeroed(
    emb: np.ndarray,
    top_k: int,
    pair_indices: np.ndarray,
    weight_power: float = 2.0,
) -> csr_matrix:
    """Top-k semantic attraction graph with antonym edges zeroed."""
    x = normalize_rows(emb)
    n = x.shape[0]
    k = min(top_k, n - 1)
    sims = x @ x.T
    np.fill_diagonal(sims, -np.inf)
    idx = np.argpartition(sims, -k, axis=1)[:, -k:]
    rows = np.repeat(np.arange(n, dtype=np.int64), k)
    cols = idx.reshape(-1)
    vals = np.clip(sims[rows, cols], 0.0, None) ** weight_power
    if pair_indices is not None and len(pair_indices):
        blocked = np.zeros((n, n), dtype=bool)
        pi = pair_indices[:, 0]
        pj = pair_indices[:, 1]
        blocked[pi, pj] = True
        blocked[pj, pi] = True
        vals = vals.copy()
        vals[blocked[rows, cols]] = 0.0
    a = csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32)
    a = (a + a.T) * 0.5
    row_sum = np.asarray(a.sum(axis=1)).ravel()
    inv = np.where(row_sum > 1e-12, 1.0 / np.maximum(row_sum, 1e-12), 0.0)
    return csr_matrix(a.multiply(inv[:, None]))


def antonym_separation_stats(
    positions: np.ndarray,
    pair_indices: np.ndarray,
) -> dict:
    """Mean/min/max angular separation (degrees) between antonym pairs."""
    p = normalize_rows(positions).astype(np.float64)
    if pair_indices is None or len(pair_indices) == 0:
        return {"mean_deg": 0.0, "min_deg": 0.0, "max_deg": 0.0, "mean_dot": 0.0}
    dots = np.sum(p[pair_indices[:, 0]] * p[pair_indices[:, 1]], axis=1)
    angles = np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))
    return {
        "mean_deg": float(np.mean(angles)),
        "median_deg": float(np.median(angles)),
        "min_deg": float(np.min(angles)),
        "max_deg": float(np.max(angles)),
        "mean_dot": float(np.mean(dots)),
    }


def non_antonym_topk_neighbor_cosine(
    positions: np.ndarray,
    emb: np.ndarray,
    pair_indices: np.ndarray,
    k: int = 6,
) -> float:
    """Mean top-k embedding cosine over geometric neighbours excluding antonyms."""
    p = normalize_rows(positions)
    x = normalize_rows(emb)
    n = p.shape[0]
    k = min(k, n - 1)
    dots = p @ p.T
    np.fill_diagonal(dots, -2.0)
    if pair_indices is not None and len(pair_indices):
        dots[pair_indices[:, 0], pair_indices[:, 1]] = -2.0
        dots[pair_indices[:, 1], pair_indices[:, 0]] = -2.0
    top_idx = np.argpartition(dots, -k, axis=1)[:, -k:]
    src = np.repeat(np.arange(n), k)
    dst = top_idx.reshape(-1)
    return float(np.mean(np.sum(x[src] * x[dst], axis=1)))


def optimize_antonym_sphere(
    emb: np.ndarray,
    *,
    pair_indices: np.ndarray,
    dim: int = 8,
    critical_mask: np.ndarray | None = None,
    critical_weight: float = 2.5,
    delta: float = 1.9,
    lambda_ant: float = 2.0,
    steps: int = 100,
    lr: float = 0.015,
    top_k: int = 8,
    lambda_attr: float = 2.0,
    lambda_rep: float = 20.0,
    seed: int = 2,
    init: np.ndarray | None = None,
    verbose: bool = False,
) -> np.ndarray:
    """Optimize S^7 with semantic attraction + weighted Thomson + AR loss."""
    n = emb.shape[0]
    if init is None:
        p = pca_sphere_init(emb, dim).astype(np.float32)
    else:
        p = normalize_rows(np.asarray(init, dtype=np.float32))
    if critical_mask is None:
        mask = np.zeros(n, dtype=bool)
    else:
        mask = np.asarray(critical_mask, dtype=bool)
    weights = np.where(mask, float(critical_weight), 1.0).astype(np.float32)

    w_attr = _attraction_operator_zeroed(emb, top_k, pair_indices)
    w_attr_t = w_attr.T.tocsr()
    pi = pair_indices[:, 0].astype(np.int64) if len(pair_indices) else np.empty(0, np.int64)
    pj = pair_indices[:, 1].astype(np.int64) if len(pair_indices) else np.empty(0, np.int64)

    m = np.zeros_like(p)
    v = np.zeros_like(p)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    inv_n = 1.0 / n
    eye_shift = 1e-8
    pair_weights = weights[:, None] * weights[None, :]

    for t in range(1, steps + 1):
        # 1) Semantic attraction (antonym edges already zeroed).
        g_attr = -0.5 * (w_attr @ p + w_attr_t @ p)

        # 2) Importance-weighted Thomson/Coulomb repulsion.
        dots = p @ p.T
        np.clip(dots, -1.0 + eye_shift, 1.0 - eye_shift, out=dots)
        r2 = np.maximum(2.0 - 2.0 * dots, 1e-8)
        r = np.sqrt(r2)
        np.maximum(r, 1e-4, out=r)
        f = (pair_weights / (r * r * r)).astype(np.float32)
        np.fill_diagonal(f, 0.0)
        fp = f @ p
        row_sum = f.sum(axis=1)
        g_rep = (fp - row_sum[:, None] * p) * inv_n

        # 3) Counter-fitting antonym repulsion toward antipodal margin delta.
        g_ar = np.zeros_like(p)
        if pi.size:
            pair_dots = np.sum(p[pi] * p[pj], axis=1)
            violation = np.maximum(0.0, float(delta) - (1.0 - pair_dots))
            coeff = (2.0 * float(lambda_ant) * violation).astype(np.float32)
            np.add.at(g_ar, pi, coeff[:, None] * p[pj])
            np.add.at(g_ar, pj, coeff[:, None] * p[pi])

        g = lambda_attr * g_attr + lambda_rep * g_rep + g_ar
        g = g - np.sum(g * p, axis=1, keepdims=True) * p

        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g * g)
        m_hat = m / (1.0 - beta1**t)
        v_hat = v / (1.0 - beta2**t)
        step = lr * m_hat / (np.sqrt(v_hat) + eps)
        p = normalize_rows(p.astype(np.float32) - step.astype(np.float32))

        if verbose and (t == 1 or t % 25 == 0 or t == steps):
            stats = antonym_separation_stats(p, pair_indices)
            print(
                f"  [antonym S7] step {t}/{steps} mean antonym sep="
                f"{stats['mean_deg']:.1f} deg (min {stats['min_deg']:.1f})",
                flush=True,
            )
    return normalize_rows(p)


__all__ = [
    "antonym_separation_stats",
    "non_antonym_topk_neighbor_cosine",
    "optimize_antonym_sphere",
]
