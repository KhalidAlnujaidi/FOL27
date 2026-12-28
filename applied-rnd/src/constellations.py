"""Geometric word constellations for single-word semantic transmission.

Implements:
  * 1D semantic circle S^1 (Phase 1 semantic ring ordering)
  * 2D rigid Fibonacci sphere S^2 (Phase 1 serpentine lattice)
  * 2D learned semantic sphere S^2 (attraction + Thomson repulsion)
  * learned hyperspheres S^3 (R^4) and S^7 (R^8), corresponding to 2 and 4
    orthogonal complex IQ channel uses per word.

All positions are unit vectors.  Optimization uses vectorized NumPy with
projected Adam on the sphere, no PyTorch dependency.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.sparse import csr_matrix

from .common import TWO_PI, normalize_rows
from .embeddings import semantic_ring_order
from .exp4_sphere_encoding import fibonacci_serpentine


@dataclass
class Constellation:
    name: str
    positions: np.ndarray             # (N, dim), unit rows, indexed by vocab id
    kind: str                         # circle | sphere | hypersphere
    description: str
    order: np.ndarray | None = None   # semantic ring order used for baselines
    metadata: dict | None = None

    @property
    def dim(self) -> int:
        return int(self.positions.shape[1])

    @property
    def size(self) -> int:
        return int(self.positions.shape[0])

    @property
    def complex_channel_uses(self) -> float:
        return self.dim / 2.0

    def decode(self, received: np.ndarray) -> np.ndarray:
        return nearest_neighbor_decode(received, self.positions)


def nearest_neighbor_decode(received: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Maximum inner-product (nearest Euclidean) decoder on unit sphere."""
    q = np.asarray(received, dtype=np.float32)
    if q.ndim == 1:
        q = q[None, :]
    n = positions.shape[0]
    out = np.empty(q.shape[0], dtype=np.int64)
    # Chunk to bound temporary memory; BLAS handles each moderate block.
    block = 2048
    pos_t = np.ascontiguousarray(positions.T)
    for start in range(0, q.shape[0], block):
        scores = q[start : start + block] @ pos_t
        out[start : start + block] = np.argmax(scores, axis=1)
    return out


def circle_positions(vocab_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map semantic-ring rank to equally spaced points on S^1 in R^2."""
    order = semantic_ring_order(normalize_rows(vocab_matrix))
    n = len(order)
    angles = TWO_PI * np.arange(n, dtype=np.float64) / max(1, n)
    unit = np.stack([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)
    positions = np.empty((n, 2), dtype=np.float32)
    positions[order] = unit
    return positions, order


def rigid_sphere_positions(vocab_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map semantic-ring rank along a serpentine Fibonacci lattice on S^2."""
    order = semantic_ring_order(normalize_rows(vocab_matrix))
    n = len(order)
    unit = fibonacci_serpentine(n).astype(np.float32)
    positions = np.empty((n, 3), dtype=np.float32)
    positions[order] = unit
    return positions, order


def _attraction_operator(
    emb: np.ndarray, top_k: int = 12, weight_power: float = 2.0
) -> csr_matrix:
    """Row-stochastic sparse graph over top-k embedding neighbours."""
    x = normalize_rows(emb)
    n = x.shape[0]
    k = min(top_k, n - 1)
    sims = x @ x.T
    np.fill_diagonal(sims, -np.inf)
    idx = np.argpartition(sims, -k, axis=1)[:, -k:]
    rows = np.repeat(np.arange(n, dtype=np.int64), k)
    cols = idx.reshape(-1)
    vals = np.clip(sims[rows, cols], 0.0, None) ** weight_power
    # Symmetrize then row-normalize so each word is pulled toward the mean of
    # its semantic neighbours; keep zero rows safe.
    a = csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32)
    a = (a + a.T) * 0.5
    row_sum = np.asarray(a.sum(axis=1)).ravel()
    inv = np.where(row_sum > 1e-12, 1.0 / np.maximum(row_sum, 1e-12), 0.0)
    return csr_matrix(a.multiply(inv[:, None]))


def _init_learned_positions(
    emb: np.ndarray,
    dim: int,
    seed: int,
    init: np.ndarray | None = None,
) -> np.ndarray:
    if init is not None:
        return normalize_rows(init.astype(np.float32))
    rng = np.random.default_rng(seed)
    return normalize_rows(rng.normal(size=(emb.shape[0], dim)).astype(np.float32))


def pca_sphere_init(emb: np.ndarray, dim: int) -> np.ndarray:
    """Normalized PCA projection of the semantic embeddings onto R^dim."""
    from sklearn.decomposition import PCA

    k = min(dim, emb.shape[0], emb.shape[1])
    z = PCA(n_components=k, random_state=0).fit_transform(emb)
    if k < dim:
        z = np.hstack([z, np.zeros((z.shape[0], dim - k), dtype=z.dtype)])
    return normalize_rows(z.astype(np.float32))


def cluster_sphere_init(
    emb: np.ndarray,
    *,
    dim: int = 3,
    n_clusters: int = 128,
    radius: float = 0.14,
    seed: int = 0,
) -> np.ndarray:
    """KMeans clusters with centroids spread by a Fibonacci sphere.

    Words inside a cluster are placed on a local tangent sunflower disk.  This
    gives the S^2 optimizer a semantic starting layout; the subsequent
    attraction + repulsion gradient steps then refine both local semantics and
    sphere-wide guard spacing.
    """
    from sklearn.cluster import MiniBatchKMeans

    x = normalize_rows(emb)
    n = x.shape[0]
    k = max(2, min(n_clusters, n))
    km = MiniBatchKMeans(
        n_clusters=k, random_state=seed, n_init=5, batch_size=min(n, 1024)
    )
    labels = km.fit_predict(x)
    centers = normalize_rows(km.cluster_centers_)
    order = semantic_ring_order(centers)
    if dim == 3:
        base_pts = fibonacci_serpentine(k).astype(np.float32)
    else:
        rng = np.random.default_rng(seed)
        base_pts = normalize_rows(rng.normal(size=(k, dim)).astype(np.float32))
    cpos = np.empty((k, dim), dtype=np.float32)
    cpos[order] = base_pts

    pos = np.zeros((n, dim), dtype=np.float32)
    for c in range(k):
        ids = np.flatnonzero(labels == c)
        m = len(ids)
        if m == 0:
            continue
        base = cpos[c]
        if dim == 3:
            a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            if abs(float(base[0])) > 0.9:
                a = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            u = np.cross(base, a)
            u /= max(float(np.linalg.norm(u)), 1e-12)
            v = np.cross(base, u)
            r = radius * np.sqrt((np.arange(m) + 0.5) / max(1, m))
            theta = math.pi * (3.0 - math.sqrt(5.0)) * np.arange(m)
            tangent = (
                u[None, :] * (r * np.cos(theta))[:, None]
                + v[None, :] * (r * np.sin(theta))[:, None]
            )
        else:
            r = radius * np.sqrt((np.arange(m) + 0.5) / max(1, m))
            rng = np.random.default_rng(seed + c + 1)
            t = rng.normal(size=(m, dim)).astype(np.float32)
            t -= np.sum(t * base, axis=1, keepdims=True) * base
            t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
            tangent = t * r[:, None]
        p = base[None, :] + tangent
        pos[ids] = normalize_rows(p)
    return pos


def optimize_sphere(
    emb: np.ndarray,
    dim: int = 3,
    *,
    steps: int = 140,
    lr: float = 0.025,
    top_k: int = 12,
    lambda_attr: float = 1.0,
    lambda_rep: float = 1.0,
    seed: int = 0,
    init: np.ndarray | None = None,
    verbose: bool = False,
) -> np.ndarray:
    """Learn unit-sphere word positions with semantic attraction + repulsion.

    Loss (per word):
      - lambda_attr * p_i . mean_{j in top-k(i)} p_j     (semantic attraction)
      + lambda_rep  * mean_{j != i} 1 / ||p_i - p_j||    (Thomson Coulomb)
    Gradients are projected onto the tangent plane and Adam updates are
    renormalized back to the unit sphere after every step.
    """
    n = emb.shape[0]
    p = _init_learned_positions(emb, dim, seed, init).astype(np.float32)
    if p.shape[1] != dim:
        raise ValueError(f"init dim {p.shape[1]} != requested dim {dim}")

    w = _attraction_operator(emb, top_k=top_k)
    w_t = w.T.tocsr()

    m = np.zeros_like(p)
    v = np.zeros_like(p)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    inv_n = 1.0 / n
    eye_shift = 1e-8

    for t in range(1, steps + 1):
        # Attraction: negative gradient of -sum_ij W_ij p_i.p_j (row-stoch W).
        # Use both directions so the gradient is exact for the directed graph.
        g_attr = -0.5 * (w @ p + w_t @ p)

        # Repulsion: F_ij = 1/r_ij^3 for i != j; grad_i = mean_j (p_j-p_i)/r^3.
        dots = p @ p.T
        np.clip(dots, -1.0 + eye_shift, 1.0 - eye_shift, out=dots)
        r2 = np.maximum(2.0 - 2.0 * dots, 1e-8)
        r = np.sqrt(r2)
        np.maximum(r, 1e-4, out=r)
        f = 1.0 / (r * r * r)
        np.fill_diagonal(f, 0.0)
        fp = f @ p
        row_sum = f.sum(axis=1)
        g_rep = (fp - row_sum[:, None] * p) * inv_n

        g = lambda_attr * g_attr + lambda_rep * g_rep
        # Project onto the tangent plane of the sphere.
        radial = np.sum(g * p, axis=1, keepdims=True)
        g = g - radial * p

        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g * g)
        m_hat = m / (1.0 - beta1**t)
        v_hat = v / (1.0 - beta2**t)
        step = lr * m_hat / (np.sqrt(v_hat) + eps)
        p = normalize_rows(p.astype(np.float32) - step.astype(np.float32))
        if verbose and (t == 1 or t % 40 == 0 or t == steps):
            d = np.clip(p @ p.T, -1.0, 1.0)
            np.fill_diagonal(d, -1.0)
            ang = np.arccos(np.max(d, axis=1))
            print(
                f"  [{dim}D] step {t}/{steps} median NN angle="
                f"{math.degrees(float(np.median(ang))):.1f} deg",
                flush=True,
            )
    return normalize_rows(p)


def build_constellations(
    vocab_matrix: np.ndarray,
    *,
    include_s7: bool = True,
    optimize_steps: int = 130,
    verbose: bool = False,
) -> dict[str, Constellation]:
    """Build all Phase 2 constellations indexed by vocabulary id."""
    positions_s1, order = circle_positions(vocab_matrix)
    positions_rigid, _ = rigid_sphere_positions(vocab_matrix)
    n = vocab_matrix.shape[0]

    # Learned S^2 starts from KMeans semantic clusters spread on a Fibonacci
    # sphere, then runs projected-Adam attraction + Thomson repulsion.
    s2_init = cluster_sphere_init(vocab_matrix, dim=3, n_clusters=128, radius=0.14, seed=0)
    learned_s2 = optimize_sphere(
        vocab_matrix,
        dim=3,
        steps=40,
        lr=0.010,
        top_k=8,
        lambda_attr=1.0,
        lambda_rep=12.0,
        seed=0,
        init=s2_init,
        verbose=verbose,
    )
    # Higher-dimensional spheres start from their normalized PCA projection.
    s3_init = pca_sphere_init(vocab_matrix, 4)
    learned_s3 = optimize_sphere(
        vocab_matrix,
        dim=4,
        steps=80,
        lr=0.015,
        top_k=8,
        lambda_attr=1.0,
        lambda_rep=10.0,
        seed=1,
        init=s3_init,
        verbose=verbose,
    )
    out = {
        "circle_s1": Constellation(
            name="1D Semantic Circle (S1)",
            positions=positions_s1,
            kind="circle",
            description="Semantic ring ordering mapped to equally spaced S^1 angles",
            order=order,
        ),
        "rigid_s2": Constellation(
            name="2D Rigid Fibonacci Sphere (S2)",
            positions=positions_rigid,
            kind="sphere",
            description="Semantic ring ordering mapped along serpentine Fibonacci lattice",
            order=order,
        ),
        "learned_s2": Constellation(
            name="2D Learned Semantic Sphere (S2)",
            positions=learned_s2,
            kind="sphere",
            description="Projected-Adam sphere with semantic top-12 attraction + Thomson repulsion",
        ),
        "learned_s3": Constellation(
            name="Learned Hypersphere (S3)",
            positions=learned_s3,
            kind="hypersphere",
            description="Optimized S^3 in R^4 (2 orthogonal complex IQ channel uses)",
        ),
    }
    if include_s7:
        s7_init = pca_sphere_init(vocab_matrix, 8)
        learned_s7 = optimize_sphere(
            vocab_matrix,
            dim=8,
            steps=80,
            lr=0.015,
            top_k=8,
            lambda_attr=1.0,
            lambda_rep=20.0,
            seed=2,
            init=s7_init,
            verbose=verbose,
        )
        out["learned_s7"] = Constellation(
            name="Learned Hypersphere (S7)",
            positions=learned_s7,
            kind="hypersphere",
            description="Optimized S^7 in R^8 (4 orthogonal complex IQ channel uses)",
        )
    return out


def neighbor_metrics(
    positions: np.ndarray,
    emb: np.ndarray,
    k: int = 6,
) -> dict:
    """Geometric neighbourhood quality and guard spacing on a unit sphere.

    Returns top-k mean embedding cosine over geometric nearest neighbours,
    mean/min nearest-neighbour angle (radians) and mean all-pairs angle.
    """
    p = normalize_rows(positions)
    n = p.shape[0]
    k = min(k, n - 1)
    x = normalize_rows(emb)
    dots = p @ p.T
    np.fill_diagonal(dots, -2.0)
    top_idx = np.argpartition(dots, -k, axis=1)[:, -k:]
    # Embedding cosine between each word and its geometric neighbours.
    src = np.repeat(np.arange(n), k)
    dst = top_idx.reshape(-1)
    top_cos = float(np.mean(np.sum(x[src] * x[dst], axis=1)))

    nearest_dot = np.max(dots, axis=1)
    nearest_angle = np.arccos(np.clip(nearest_dot, -1.0, 1.0))
    # Sample all-pairs mean angle (exact for n <= 2500 avoids huge memory?).
    tri = np.triu_indices(n, k=1)
    angles = np.arccos(np.clip(dots[tri], -1.0, 1.0))
    return {
        "top6_neighbor_cosine": top_cos,
        "mean_nearest_angle_rad": float(np.mean(nearest_angle)),
        "min_nearest_angle_rad": float(np.min(nearest_angle)),
        "median_nearest_angle_rad": float(np.median(nearest_angle)),
        "mean_pairwise_angle_rad": float(np.mean(angles)),
    }


def constellation_summary(
    constellations: dict[str, Constellation], emb: np.ndarray
) -> dict:
    out = {}
    for key, c in constellations.items():
        nm = neighbor_metrics(c.positions, emb, k=6)
        bits = math.log2(c.size)
        out[key] = {
            "name": c.name,
            "kind": c.kind,
            "dim": c.dim,
            "complex_channel_uses_per_word": c.complex_channel_uses,
            "bits_per_real_dim_equiv": bits / c.dim,
            "bits_per_complex_use_equiv": bits / c.complex_channel_uses,
            "energy_per_word": 1.0,
            **nm,
        }
    return out
