"""Constellation hardening: PAPR regularization on the repelled S^7 codebook."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from .common import normalize_rows
from .constellations import pca_sphere_init
from .constellations_v3 import (
    _attraction_operator_zeroed,
    antonym_separation_stats,
)
from .constellations_v2 import nearest_neighbor_angles
from .impairments import papr_metrics


def optimize_antonym_papr_sphere(
    emb: np.ndarray,
    *,
    pair_indices: np.ndarray,
    dim: int = 8,
    critical_mask: np.ndarray | None = None,
    critical_weight: float = 2.5,
    delta: float = 1.9,
    lambda_ant: float = 2.0,
    papr_weight: float = 0.0,
    steps: int = 40,
    lr: float = 0.010,
    top_k: int = 8,
    lambda_attr: float = 2.0,
    lambda_rep: float = 20.0,
    seed: int = 2,
    init: np.ndarray | None = None,
    verbose: bool = False,
) -> np.ndarray:
    """Projected-Adam S^7 optimizer with explicit per-symbol PAPR penalty.

    Adds to the Phase-5 antipodal objective:
        L_PAPR = papr_weight * mean_i mean_m (|s_{i,m}|^2 - 1/4)^2
    where each word's 4 complex symbols are |s_{i,m}|^2 = p[2m]^2+p[2m+1]^2.
    The gradient is projected to the tangent plane before Adam update.
    """
    n = emb.shape[0]
    if init is None:
        p = pca_sphere_init(emb, dim).astype(np.float32)
    else:
        p = normalize_rows(np.asarray(init, dtype=np.float32))
    if p.shape[1] != dim:
        raise ValueError(f"init dim {p.shape[1]} != requested dim {dim}")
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
    n_sym = dim // 2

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

        g_ar = np.zeros_like(p)
        if pi.size:
            pair_dots = np.sum(p[pi] * p[pj], axis=1)
            violation = np.maximum(0.0, float(delta) - (1.0 - pair_dots))
            coeff = (2.0 * float(lambda_ant) * violation).astype(np.float32)
            np.add.at(g_ar, pi, coeff[:, None] * p[pj])
            np.add.at(g_ar, pj, coeff[:, None] * p[pi])

        g = lambda_attr * g_attr + lambda_rep * g_rep + g_ar
        if papr_weight > 0.0 and dim % 2 == 0:
            q = p[:, 0::2] ** 2 + p[:, 1::2] ** 2  # (N, n_sym)
            dev = q - 0.25
            # d/dp [mean_i mean_m (q_im-0.25)^2] = 4/(N*n_sym) * dev_im * p_ik
            g_papr = np.zeros_like(p)
            coeff = (4.0 * float(papr_weight) / (n * n_sym)) * dev
            g_papr[:, 0::2] = coeff * p[:, 0::2]
            g_papr[:, 1::2] = coeff * p[:, 1::2]
            g = g + g_papr
        g = g - np.sum(g * p, axis=1, keepdims=True) * p

        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g * g)
        m_hat = m / (1.0 - beta1**t)
        v_hat = v / (1.0 - beta2**t)
        step = lr * m_hat / (np.sqrt(v_hat) + eps)
        p = normalize_rows(p.astype(np.float32) - step.astype(np.float32))
        if verbose and (t == 1 or t % 10 == 0 or t == steps):
            pm = papr_metrics(p)
            st = antonym_separation_stats(p, pair_indices)
            ang = nearest_neighbor_angles(p)
            print(
                f"  [papr S7 w={papr_weight}] step {t}/{steps} "
                f"PAPR={pm['mean_papr_db']:.2f} dB "
                f"ant={st['mean_deg']:.1f}° min_nn={np.degrees(ang.min()):.1f}°",
                flush=True,
            )
    return normalize_rows(p)


def papr_tradeoff_report(codebook: np.ndarray, pairs: np.ndarray) -> dict:
    from .constellations_v3 import non_antonym_topk_neighbor_cosine
    from .constellations_v2 import nearest_neighbor_angles

    st = antonym_separation_stats(codebook, pairs)
    nn = np.degrees(nearest_neighbor_angles(codebook))
    return {
        **papr_metrics(codebook),
        "antonym_mean_deg": st["mean_deg"],
        "antonym_min_deg": st["min_deg"],
        "nearest_neighbor_mean_deg": float(np.mean(nn)),
        "nearest_neighbor_min_deg": float(np.min(nn)),
    }


__all__ = ["optimize_antonym_papr_sphere", "papr_tradeoff_report"]
