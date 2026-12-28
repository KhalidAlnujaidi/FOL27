"""Phase 6 scalable O(N*M) negative-sampling projected-Adam S^d optimizer.

Supports N up to 50,000 on CPU.  Semantic attraction uses a precomputed kNN
graph (exact cKDTree on the 50-d embedding for N<=10k; for N=50k an exact
cKDTree on a 16-d PCA semantic subspace is used to stay within CPU budget).
Thomson/Coulomb repulsion is estimated with M uniformly sampled negatives per
anchor, and antonym/importance weights follow the Phase 5 objective.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from .common import normalize_rows
from .constellations import neighbor_metrics

MAX_EXACT_KNN_N = 12000
LARGE_KNN_PCA_DIM = 16


def pca_semantic_matrix(emb: np.ndarray, n_components: int = 32) -> np.ndarray:
    from sklearn.decomposition import PCA

    k = min(n_components, emb.shape[1], emb.shape[0])
    z = PCA(n_components=k, random_state=0, svd_solver="randomized").fit_transform(emb)
    return z.astype(np.float32)


def build_semantic_knn(
    emb: np.ndarray,
    top_k: int = 8,
    *,
    pair_indices: np.ndarray | None = None,
    max_exact_n: int = MAX_EXACT_KNN_N,
    pca_dim_large: int = LARGE_KNN_PCA_DIM,
) -> tuple[np.ndarray, np.ndarray]:
    """Return kNN neighbor indices and row-normalized semantic weights."""
    x = normalize_rows(emb).astype(np.float32)
    n = x.shape[0]
    k = min(int(top_k), n - 1)
    query_points = x
    used_subspace = "full-50d"
    if n > max_exact_n:
        query_points = pca_semantic_matrix(x, pca_dim_large)
        used_subspace = f"pca-{query_points.shape[1]}d"
    tree = cKDTree(query_points)
    dist, idx = tree.query(query_points, k=k + 1, workers=-1)
    if idx.ndim == 1:
        idx = idx[:, None]
    rows = np.arange(n)
    if np.all(idx[:, 0] == rows):
        nbr_idx = idx[:, 1 : k + 1]
    else:
        nbr_idx = np.empty((n, k), dtype=np.int64)
        for i in range(n):
            row = [int(j) for j in idx[i] if int(j) != i][:k]
            if len(row) < k:
                extra = [j for j in range(n) if j != i and j not in row]
                row.extend(extra[: k - len(row)])
            nbr_idx[i] = row
    # Compute original-embedding cosine weights for selected neighbors.
    cos = np.empty((n, k), dtype=np.float32)
    for j in range(k):
        cos[:, j] = np.sum(x * x[nbr_idx[:, j]], axis=1)
    w = np.clip(cos, 0.0, None) ** 2
    # Zero antonym edges (if any) and row-normalize.
    if pair_indices is not None and len(pair_indices):
        valid = pair_indices[
            (pair_indices[:, 0] < n) & (pair_indices[:, 1] < n)
        ]
        if len(valid):
            blocked_codes = set(
                (int(min(a, b)) * n + int(max(a, b)))
                for a, b in valid
            )
            row_rep = np.repeat(rows, k)
            col_rep = nbr_idx.reshape(-1)
            codes = np.minimum(row_rep, col_rep) * n + np.maximum(row_rep, col_rep)
            mask = np.fromiter(
                (int(c) in blocked_codes for c in codes),
                dtype=bool,
                count=codes.shape[0],
            ).reshape(n, k)
            w = w.copy()
            w[mask] = 0.0
    row_sum = w.sum(axis=1, keepdims=True)
    w = w / np.maximum(row_sum, 1e-12)
    return nbr_idx.astype(np.int64), w.astype(np.float32)


def build_attraction_csr(
    nbr_idx: np.ndarray,
    nbr_w: np.ndarray,
    n: int | None = None,
) -> csr_matrix:
    """Build the symmetric row-normalized kNN attraction operator W."""
    if n is None:
        n = int(nbr_idx.shape[0])
    k = nbr_idx.shape[1]
    rows = np.repeat(np.arange(n, dtype=np.int64), k)
    cols = np.asarray(nbr_idx, dtype=np.int64).reshape(-1)
    vals = np.asarray(nbr_w, dtype=np.float32).reshape(-1)
    a = csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32)
    w = ((a + a.T) * 0.5).tocsr()
    row_sum = np.asarray(w.sum(axis=1)).ravel()
    inv = np.where(row_sum > 1e-12, 1.0 / np.maximum(row_sum, 1e-12), 0.0)
    return csr_matrix(w.multiply(inv[:, None])).tocsr()


def optimize_scalable_sphere(
    emb: np.ndarray,
    sphere_dim: int,
    *,
    nbr_idx: np.ndarray | None = None,
    nbr_w: np.ndarray | None = None,
    attraction_csr: csr_matrix | None = None,
    pair_indices: np.ndarray | None = None,
    critical_mask: np.ndarray | None = None,
    critical_weight: float = 2.5,
    delta: float = 1.9,
    lambda_ant: float = 2.0,
    lambda_attr: float = 2.0,
    lambda_rep: float = 20.0,
    top_k: int = 8,
    steps: int | None = None,
    batch_size: int | None = None,
    n_neg: int = 32,
    lr: float = 0.015,
    seed: int = 0,
    init: np.ndarray | None = None,
    verbose: bool = False,
) -> dict:
    """Mini-batched negative-sampling projected-Adam optimizer on S^d.

    ``sphere_dim`` is d (manifold S^d embedded in R^(d+1)); e.g., S^7 -> R^8.
    Returns positions plus chosen optimization metadata.
    """
    x = normalize_rows(emb).astype(np.float32)
    n = x.shape[0]
    real_dim = int(sphere_dim) + 1
    if init is None:
        z = pca_semantic_matrix(x, real_dim)
        p = normalize_rows(z).astype(np.float32)
    else:
        arr = np.asarray(init, dtype=np.float32)
        if arr.shape[1] > real_dim:
            arr = arr[:, :real_dim]
        p = normalize_rows(arr).astype(np.float32)
    if p.shape != (n, real_dim):
        raise ValueError(f"init shape {p.shape} != {(n, real_dim)}")

    if attraction_csr is not None:
        w_attr = attraction_csr.tocsr()
        w_attr_t = w_attr.T.tocsr()
    else:
        if nbr_idx is None or nbr_w is None:
            nbr_idx, nbr_w = build_semantic_knn(
                x, top_k=top_k, pair_indices=pair_indices
            )
        else:
            nbr_idx = np.asarray(nbr_idx, dtype=np.int64)
            nbr_w = np.asarray(nbr_w, dtype=np.float32)
        w_attr = build_attraction_csr(nbr_idx, nbr_w, n)
        w_attr_t = w_attr.T.tocsr()

    if critical_mask is None:
        mask = np.zeros(n, dtype=bool)
    else:
        mask = np.asarray(critical_mask, dtype=bool)
    weights = np.where(mask, float(critical_weight), 1.0).astype(np.float32)
    if pair_indices is None:
        pairs = np.zeros((0, 2), dtype=np.int64)
    else:
        pairs = np.asarray(pair_indices, dtype=np.int64)
        pairs = pairs[(pairs[:, 0] < n) & (pairs[:, 1] < n)]

    if batch_size is None:
        if n <= 2000:
            batch_size = n
        elif n <= 10000:
            batch_size = min(n, 4096)
        else:
            batch_size = min(n, 8192)
    B = min(int(batch_size), n)
    if steps is None:
        if n <= 2000:
            steps = 100
        elif n <= 10000:
            steps = 70
        else:
            steps = 55
    if n <= 2000:
        n_neg = max(n_neg, 256)
    elif n <= 15000:
        n_neg = max(n_neg, 48)
    elif n >= 30000:
        n_neg = min(n_neg, 20)

    rng = np.random.default_rng(seed)
    m = np.zeros_like(p)
    v = np.zeros_like(p)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    pi = pairs[:, 0] if len(pairs) else np.empty(0, dtype=np.int64)
    pj = pairs[:, 1] if len(pairs) else np.empty(0, dtype=np.int64)

    for t in range(1, steps + 1):
        if B == n:
            idx = np.arange(n, dtype=np.int64)
        else:
            idx = rng.choice(n, size=B, replace=False).astype(np.int64)
        p_b = p[idx]
        w_b = weights[idx]

        # 1) Full sparse kNN semantic attraction O(N*K*D), exact Phase 2/5 form.
        g_attr_all = -0.5 * (w_attr @ p + w_attr_t @ p)
        g_attr = g_attr_all[idx]

        # 2) Mini-batch negative-sampling Thomson/Coulomb repulsion.
        offsets = rng.integers(1, n, size=(B, n_neg), dtype=np.int64)
        neg = (idx[:, None] + offsets) % n
        p_neg = p[neg]  # (B, M, D)
        dots = np.einsum("bd,bmd->bm", p_b, p_neg)
        r2 = np.maximum(2.0 - 2.0 * dots, 1e-8)
        r = np.sqrt(r2)
        np.maximum(r, 1e-4, out=r)
        coeff = (
            w_b[:, None] * weights[neg] / (r * r * r)
        ).astype(np.float32)
        g_rep = np.einsum("bm,bmd->bd", coeff, p_neg - p_b[:, None, :]) / float(n_neg)

        g = lambda_attr * g_attr + lambda_rep * g_rep

        # 3) Counter-fitting antonym repulsion for pairs touching the batch.
        if pi.size:
            local = np.full(n, -1, dtype=np.int64)
            local[idx] = np.arange(B, dtype=np.int64)
            li = local[pi]
            lj = local[pj]
            active = (li >= 0) | (lj >= 0)
            if np.any(active):
                p_i = p[pi[active]]
                p_j = p[pj[active]]
                pair_dots = np.sum(p_i * p_j, axis=1)
                violation = np.maximum(0.0, float(delta) - (1.0 - pair_dots))
                c = (2.0 * float(lambda_ant) * violation).astype(np.float32)
                a_i = li[active]
                a_j = lj[active]
                g_ar = np.zeros_like(g)
                mi = a_i >= 0
                mj = a_j >= 0
                if np.any(mi):
                    np.add.at(g_ar, a_i[mi], c[mi, None] * p_j[mi])
                if np.any(mj):
                    np.add.at(g_ar, a_j[mj], c[mj, None] * p_i[mj])
                g = g + g_ar

        # Tangent projection + sparse projected-Adam update.
        g = g - np.sum(g * p_b, axis=1, keepdims=True) * p_b
        m_b = beta1 * m[idx] + (1.0 - beta1) * g
        v_b = beta2 * v[idx] + (1.0 - beta2) * (g * g)
        m[idx] = m_b
        v[idx] = v_b
        m_hat = m_b / (1.0 - beta1**t)
        v_hat = v_b / (1.0 - beta2**t)
        step = lr * m_hat / (np.sqrt(v_hat) + eps)
        p[idx] = normalize_rows(p_b - step.astype(np.float32))

        if verbose and (t == 1 or t % 25 == 0 or t == steps):
            print(
                f"  [scalable S^{sphere_dim} N={n}] step {t}/{steps}",
                flush=True,
            )

    return {
        "positions": normalize_rows(p),
        "sphere_dim": int(sphere_dim),
        "real_dim": int(real_dim),
        "steps": int(steps),
        "batch_size": int(B),
        "n_neg": int(n_neg),
        "energy_norm_mean": float(np.mean(np.sum(p * p, axis=1))),
    }


def scaled_geometry_metrics(
    positions: np.ndarray,
    emb: np.ndarray,
    pair_indices: np.ndarray | None = None,
    *,
    k: int = 6,
    query_size: int = 600,
    seed: int = 7,
    chunk: int = 512,
) -> dict:
    """Top-k semantic cosine, angular margin, and antonym separation.

    For N > 2000, metrics are averaged over a deterministic query subset using
    exact matmul against all N constellation points (chunked for memory).
    """
    p = normalize_rows(positions).astype(np.float64)
    x = normalize_rows(emb).astype(np.float64)
    n = p.shape[0]
    if n <= 2000:
        query_idx = np.arange(n, dtype=np.int64)
    else:
        rng = np.random.default_rng(seed)
        query_idx = np.sort(
            rng.choice(n, size=min(int(query_size), n), replace=False)
        )
    p_t = np.ascontiguousarray(p.T)
    all_top6_cos = []
    all_nn_angles = []
    for start in range(0, len(query_idx), chunk):
        q_idx = query_idx[start : start + chunk]
        dots = p[q_idx] @ p_t
        for r, qi in enumerate(q_idx):
            dots[r, qi] = -2.0
        kk = min(k, n - 1)
        top_idx = np.argpartition(-dots, kk - 1, axis=1)[:, :kk]
        src = np.repeat(np.arange(len(q_idx)), kk)
        dst = top_idx.reshape(-1)
        emb_src = x[q_idx][src]
        emb_dst = x[dst]
        all_top6_cos.append(float(np.mean(np.sum(emb_src * emb_dst, axis=1))))
        nn_dot = np.max(dots, axis=1)
        all_nn_angles.append(float(np.mean(np.degrees(np.arccos(np.clip(nn_dot, -1.0, 1.0))))))
    out = {
        "n_queries": int(len(query_idx)),
        "top6_neighbor_cosine": float(np.mean(all_top6_cos)),
        "mean_nearest_angle_deg": float(np.mean(all_nn_angles)),
    }
    if pair_indices is not None and len(pair_indices):
        valid = pair_indices[
            (pair_indices[:, 0] < n) & (pair_indices[:, 1] < n)
        ]
        if len(valid):
            dots = np.sum(p[valid[:, 0]] * p[valid[:, 1]], axis=1)
            ang = np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))
            out["antonym_mean_separation_deg"] = float(np.mean(ang))
            out["antonym_min_separation_deg"] = float(np.min(ang))
            out["antonym_pairs_present"] = int(len(valid))
    return out


__all__ = [
    "build_attraction_csr",
    "build_semantic_knn",
    "optimize_scalable_sphere",
    "pca_semantic_matrix",
    "scaled_geometry_metrics",
]
