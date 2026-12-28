"""Importance-weighted S^7 constellation with wider critical-word guard bands.

Safety-critical words (negations, medical urgency, hazards) receive a higher
repulsion weight during the same projected-Adam attraction + Thomson repulsion
optimization used for the uniform S^7 Phase 2/3 constellation.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .common import normalize_rows
from .constellations import _attraction_operator, pca_sphere_init

# Curated safety-critical tokens (filtered to the actual vocabulary).
CRITICAL_WORDS: list[str] = [
    # Negations / polarity reversals
    "no", "not", "never", "without",
    # Medical urgency
    "medical", "emergency", "urgent", "injured", "injury", "bleeding",
    "blood", "oxygen", "rescue", "ambulance", "patient", "breathing",
    "critical", "unconscious", "doctor", "nurse", "medicine", "help",
    "needs", "needed", "stable", "victim", "casualty",
    # Hazard / safety state
    "safe", "danger", "dangerous", "fire", "flood", "storm", "wildfire",
    "smoke", "cyclone", "tornado", "ice", "snow", "contaminated",
    "damaged", "failing", "low", "weak", "lost", "offline", "closed",
    "trapped", "collapse", "collapsed",
]


def critical_mask_for_vocab(
    words: Sequence[str],
    critical_words: Sequence[str] = CRITICAL_WORDS,
) -> np.ndarray:
    crit = set(critical_words)
    return np.asarray([w in crit for w in words], dtype=bool)


def optimize_weighted_sphere(
    emb: np.ndarray,
    *,
    dim: int = 8,
    critical_mask: np.ndarray | None = None,
    critical_weight: float = 2.5,
    steps: int = 80,
    lr: float = 0.015,
    top_k: int = 8,
    lambda_attr: float = 1.0,
    lambda_rep: float = 20.0,
    seed: int = 2,
    init: np.ndarray | None = None,
    verbose: bool = False,
) -> np.ndarray:
    """Optimize word positions with importance-weighted Thomson repulsion.

    Repulsion pair weight is ``alpha_ij = w_i * w_j`` where
    ``w_i = critical_weight`` for critical words and 1 otherwise.  This makes
    critical-to-any repulsion stronger, widening their Voronoi guard zones
    while top-k semantic attraction preserves local semantic neighborhoods.
    """
    n = emb.shape[0]
    if init is None:
        p = pca_sphere_init(emb, dim).astype(np.float32)
    else:
        p = normalize_rows(np.asarray(init, dtype=np.float32))
    if critical_mask is None:
        mask = np.zeros(n, dtype=bool)
    else:
        mask = np.asarray(critical_mask, dtype=bool)
        if mask.shape[0] != n:
            raise ValueError("critical_mask length mismatch")
    weights = np.where(mask, float(critical_weight), 1.0).astype(np.float32)

    w_attr = _attraction_operator(emb, top_k=top_k)
    w_attr_t = w_attr.T.tocsr()

    m = np.zeros_like(p)
    v = np.zeros_like(p)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    inv_n = 1.0 / n
    eye_shift = 1e-8
    pair_weights = weights[:, None] * weights[None, :]

    for t in range(1, steps + 1):
        g_attr = -0.5 * (w_attr @ p + w_attr_t @ p)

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

        g = lambda_attr * g_attr + lambda_rep * g_rep
        g = g - np.sum(g * p, axis=1, keepdims=True) * p

        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g * g)
        m_hat = m / (1.0 - beta1**t)
        v_hat = v / (1.0 - beta2**t)
        step = lr * m_hat / (np.sqrt(v_hat) + eps)
        p = normalize_rows(p.astype(np.float32) - step.astype(np.float32))
        if verbose and (t == 1 or t % 40 == 0 or t == steps):
            angles = nearest_neighbor_angles(p)
            print(
                f"  [weighted {dim}D] step {t}/{steps} "
                f"crit mean={math.degrees(float(angles[mask].mean())):.1f} deg "
                f"noncrit mean={math.degrees(float(angles[~mask].mean())):.1f} deg",
                flush=True,
            )
    return normalize_rows(p)


def nearest_neighbor_angles(positions: np.ndarray) -> np.ndarray:
    """Angular distance (radians) to each point's nearest geometric neighbour."""
    p = normalize_rows(positions)
    dots = p @ p.T
    np.fill_diagonal(dots, -2.0)
    max_dot = np.max(dots, axis=1)
    return np.arccos(np.clip(max_dot, -1.0, 1.0)).astype(np.float64)


def margin_report(
    uniform_positions: np.ndarray,
    weighted_positions: np.ndarray,
    critical_mask: np.ndarray,
) -> dict:
    """Compare nearest-neighbour angular margins critical vs non-critical."""
    mask = np.asarray(critical_mask, dtype=bool)
    u = nearest_neighbor_angles(uniform_positions)
    w = nearest_neighbor_angles(weighted_positions)

    def stats(vals):
        return {
            "mean_rad": float(np.mean(vals)) if vals.size else 0.0,
            "min_rad": float(np.min(vals)) if vals.size else 0.0,
            "mean_deg": float(np.degrees(np.mean(vals))) if vals.size else 0.0,
            "min_deg": float(np.degrees(np.min(vals))) if vals.size else 0.0,
        }

    out = {
        "n_critical": int(mask.sum()),
        "n_non_critical": int((~mask).sum()),
        "uniform": {
            "critical": stats(u[mask]),
            "non_critical": stats(u[~mask]),
        },
        "weighted": {
            "critical": stats(w[mask]),
            "non_critical": stats(w[~mask]),
        },
    }
    out["critical_mean_margin_gain_rad"] = (
        out["weighted"]["critical"]["mean_rad"] - out["uniform"]["critical"]["mean_rad"]
    )
    out["critical_mean_margin_gain_deg"] = (
        out["weighted"]["critical"]["mean_deg"] - out["uniform"]["critical"]["mean_deg"]
    )
    out["critical_min_margin_gain_rad"] = (
        out["weighted"]["critical"]["min_rad"] - out["uniform"]["critical"]["min_rad"]
    )
    return out


__all__ = [
    "CRITICAL_WORDS",
    "critical_mask_for_vocab",
    "margin_report",
    "nearest_neighbor_angles",
    "optimize_weighted_sphere",
]
