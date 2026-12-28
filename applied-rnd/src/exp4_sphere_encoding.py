"""Experiment 4: 2D sphere (S^2) Fibonacci lattice vs 1D semantic circle.

Words are ordered by the same semantic ring ordering as Experiment 1 and laid
out along a continuous serpentine traversal of an N-point Fibonacci lattice on
S^2.  The serpentine ordering keeps consecutive semantic neighbours geometrically
adjacent while giving every point multi-directional (roughly 6) sphere
neighbours.  Isotropic Gaussian noise is added in R^3, the noisy point is
renormalized, and decoding picks the nearest lattice point by dot product.
"""
from __future__ import annotations

import math

import numpy as np

from .common import TWO_PI, normalize_rows
from .embeddings import get_semantic_context, neighbor_cosine


def fibonacci_lattice(n: int) -> np.ndarray:
    """Return ``n`` nearly uniform unit vectors on S^2 (Fibonacci spiral)."""
    if n <= 0:
        return np.zeros((0, 3), dtype=np.float32)
    i = np.arange(n, dtype=np.float64) + 0.5
    z = 1.0 - 2.0 * i / n
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    theta = golden_angle * i
    pts = np.stack([r * np.cos(theta), r * np.sin(theta), z], axis=1)
    return pts.astype(np.float32)


def fibonacci_serpentine(n: int) -> np.ndarray:
    """Uniform Fibonacci points ordered as a continuous band-by-band snake."""
    pts = fibonacci_lattice(n)
    if n <= 4:
        return pts
    n_bands = max(2, int(round(math.sqrt(n / 2.0))))
    order: list[int] = []
    for b, band in enumerate(np.array_split(np.arange(n), n_bands)):
        if len(band) == 0:
            continue
        theta = np.arctan2(pts[band, 1], pts[band, 0])
        local = band[np.argsort(theta, kind="stable")]
        if b % 2 == 0:
            order.extend(local.tolist())
        else:
            order.extend(local[::-1].tolist())
    return pts[np.asarray(order, dtype=np.int64)]


def circle_decode(angle: np.ndarray, n: int) -> np.ndarray:
    """Nearest equal-arc grid index on the circle for noisy angles."""
    idx = np.floor((angle % TWO_PI) / TWO_PI * n + 0.5).astype(np.int64)
    return idx % n


def sphere_decode(noisy_vectors: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Nearest sphere point by maximum dot product."""
    q = normalize_rows(noisy_vectors)
    if q.shape[0] > 4000:
        out = np.empty(q.shape[0], dtype=np.int64)
        for start in range(0, q.shape[0], 2000):
            block = q[start : start + 2000]
            out[start : start + 2000] = np.argmax(block @ positions.T, axis=1)
        return out
    return np.argmax(q @ positions.T, axis=1).astype(np.int64)


def _evaluate(
    order_emb: np.ndarray,
    positions: np.ndarray,
    sigmas: np.ndarray,
    sampled: np.ndarray,
    noise: np.ndarray,
    *,
    sphere: bool,
) -> tuple[list[float], list[float]]:
    n = order_emb.shape[0]
    reps = noise.shape[1] // max(1, len(sampled))
    base_idx = np.repeat(sampled, reps)
    orig_vec = order_emb[base_idx]
    exact_curve: list[float] = []
    cosine_curve: list[float] = []
    for si, sigma in enumerate(sigmas):
        if sphere:
            noisy = positions[base_idx] + sigma * noise[si]
            dec = sphere_decode(noisy, positions)
        else:
            angles = TWO_PI * base_idx / n
            dec = circle_decode(angles + sigma * noise[si, :, 0], n)
        exact_curve.append(float(np.mean(dec == base_idx)))
        dec_vec = order_emb[dec]
        cosine_curve.append(float(np.mean(np.sum(orig_vec * dec_vec, axis=1))))
    return exact_curve, cosine_curve


def run(n_semantic: int = 25_000, num_samples: int = 250, reps: int = 3) -> dict:
    ctx = get_semantic_context(n_semantic)
    order_emb = ctx["emb_sem"][:n_semantic]
    # Words in semantic order occupy positions 0..N-1.
    positions = normalize_rows(fibonacci_serpentine(n_semantic))

    sigmas = np.logspace(-5, -1, 9)
    rng = np.random.default_rng(7)
    sampled = rng.choice(n_semantic, size=num_samples, replace=False)
    noise = rng.normal(size=(len(sigmas), num_samples * reps, 3)).astype(np.float32)

    circle_exact, circle_sem = _evaluate(
        order_emb, positions, sigmas, sampled, noise, sphere=False
    )
    sphere_exact, sphere_sem = _evaluate(
        order_emb, positions, sigmas, sampled, noise, sphere=True
    )

    # Neighbourhood semantics: circle has 2 fixed neighbours; sphere has ~6.
    circle_hop = neighbor_cosine(order_emb)
    k_nn = 6
    q = positions[sampled]
    sims = q @ positions.T
    # exclude self (wire por sampled indices)
    for row, idx in enumerate(sampled):
        sims[row, idx] = -2.0
    topk = np.argpartition(sims, -k_nn, axis=1)[:, -k_nn:]
    sphere_hop = float(
        np.mean(np.sum(order_emb[sampled][:, None, :] * order_emb[topk], axis=2))
    )

    # Geometric step length along the snake path (radians).
    dots = np.clip(np.sum(positions * np.roll(positions, -1, axis=0), axis=1), -1, 1)
    path_step = float(np.mean(np.arccos(dots)))

    return {
        "n_semantic": n_semantic,
        "mapping": "fibonacci_serpentine",
        "num_samples": num_samples,
        "reps": reps,
        "sigmas": [float(s) for s in sigmas],
        "circle": {
            "exact": circle_exact,
            "semantic_cosine": circle_sem,
            "neighbor_cosine": circle_hop,
        },
        "sphere": {
            "exact": sphere_exact,
            "semantic_cosine": sphere_sem,
            "top6_neighbor_cosine": sphere_hop,
            "mean_path_step_rad": path_step,
            "num_geometric_neighbors": k_nn,
        },
    }


def print_report(res: dict) -> str:
    sig = res["sigmas"]
    mid = min(range(len(sig)), key=lambda i: abs(sig[i] - 1e-2))
    low = min(range(len(sig)), key=lambda i: abs(sig[i] - 3e-4))
    return "\n".join(
        [
            "## Experiment 4 — 2D Sphere (Fibonacci Serpentine) vs Semantic Circle",
            "",
            f"- Circle 1-hop semantic cosine: {res['circle']['neighbor_cosine']:.4f}; "
            f"sphere top-6 geometric neighbour cosine: "
            f"{res['sphere']['top6_neighbor_cosine']:.4f}",
            f"- At σ={sig[low]:.1e}: exact circle {100*res['circle']['exact'][low]:.1f}% "
            f"vs sphere {100*res['sphere']['exact'][low]:.1f}%; semantic "
            f"{res['circle']['semantic_cosine'][low]:.3f} vs "
            f"{res['sphere']['semantic_cosine'][low]:.3f}",
            f"- At σ={sig[mid]:.1e}: exact circle {100*res['circle']['exact'][mid]:.1f}% "
            f"vs sphere {100*res['sphere']['exact'][mid]:.1f}%; semantic "
            f"{res['circle']['semantic_cosine'][mid]:.3f} vs "
            f"{res['sphere']['semantic_cosine'][mid]:.3f}",
        ]
    )


if __name__ == "__main__":
    import json

    from .common import jsonable

    print(json.dumps(jsonable(run()), indent=2))
