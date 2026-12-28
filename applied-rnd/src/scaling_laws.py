"""Phase 6 Hypothesis A: vocabulary scaling, Zipf participation and fits."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

from .common import CACHE_DIR, ensure_dirs, normalize_rows
from .embeddings import load_embeddings

PHASE6_NS = [1000, 2000, 5000, 15000, 50000]
MASTER_N = 50000


def _clean_word(w: str) -> bool:
    return bool(re.fullmatch(r"[a-z]{2,}", w)) or w in {"a", "i"}


def build_master_vocab(target: int = MASTER_N, use_cache: bool = True) -> list[str]:
    ensure_dirs()
    cache = CACHE_DIR / f"phase6_vocab_clean_{target}.json"
    if use_cache and cache.exists():
        words = json.loads(cache.read_text(encoding="utf-8"))
        if len(words) == target:
            return list(words)
    from wordfreq import top_n_list

    chosen: list[str] = []
    seen: set[str] = set()
    for w in top_n_list("en", max(target * 4, 200000)):
        w = w.lower()
        if _clean_word(w) and w not in seen:
            seen.add(w)
            chosen.append(w)
            if len(chosen) >= target:
                break
    if len(chosen) < target:
        raise RuntimeError(f"Could not build Phase 6 vocab of size {target}")
    if use_cache:
        cache.write_text(json.dumps(chosen, ensure_ascii=False), encoding="utf-8")
    return chosen


def load_master_assets(
    target: int = MASTER_N, use_cache: bool = True
) -> dict:
    """Load clean frequency-ranked vocab, centered GloVe matrix and Zipf probs."""
    ensure_dirs()
    words = build_master_vocab(target, use_cache=use_cache)
    emb_cache = CACHE_DIR / f"phase6_glove50_centered_{target}.npz"
    matrix = None
    if use_cache and emb_cache.exists():
        data = np.load(emb_cache, allow_pickle=False)
        if list(data["words"]) == words:
            matrix = data["matrix"].astype(np.float32)
    if matrix is None:
        store = load_embeddings(words, use_cache=True)
        centered = store.matrix - store.matrix.mean(axis=0, keepdims=True)
        matrix = normalize_rows(centered).astype(np.float32)
        if use_cache:
            np.savez_compressed(emb_cache, words=np.asarray(words), matrix=matrix)

    prob_cache = CACHE_DIR / f"phase6_zipf_probs_{target}.npy"
    if use_cache and prob_cache.exists():
        probs = np.load(prob_cache)
        if probs.shape[0] != len(words):
            probs = None
    else:
        probs = None
    if probs is None:
        from wordfreq import zipf_frequency

        z = np.asarray([zipf_frequency(w, "en") for w in words], dtype=np.float64)
        p = np.power(10.0, z)
        s = float(p.sum())
        if s <= 0:
            p = np.ones_like(p)
            s = float(p.sum())
        probs = (p / s).astype(np.float64)
        if use_cache:
            np.save(prob_cache, probs)
    return {"words": words, "matrix": matrix, "probs": probs}


def effective_vocab_metrics(probs: np.ndarray, mass: float = 0.95) -> dict:
    p = np.asarray(probs, dtype=np.float64)
    p = p / max(float(p.sum()), 1e-30)
    participation = 1.0 / max(float(np.sum(p * p)), 1e-30)
    order = np.argsort(-p)
    cum = np.cumsum(p[order])
    k = int(np.searchsorted(cum, mass) + 1)
    k = min(k, len(p))
    return {
        "participation_ratio": float(participation),
        "mass95_vocab": float(k),
        "entropy_bits": float(-np.sum(p * np.log2(np.maximum(p, 1e-30)))),
    }


def fit_scaling_models(ns: np.ndarray, ys: np.ndarray) -> dict:
    """Fit y = a + b ln N, y = a + b (ln N)^2, y = c N^alpha, and linear."""
    n = np.asarray(ns, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    x = np.log(n)
    x2 = x * x

    def r2(pred):
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        return 1.0 - ss_res / ss_tot if ss_tot > 1e-30 else 1.0

    out: dict = {}
    # O(ln N)
    coef = np.polyfit(x, y, 1)
    out["log"] = {
        "a": float(coef[1]),
        "b": float(coef[0]),
        "r2": r2(coef[0] * x + coef[1]),
    }
    # O((ln N)^2)
    coef2 = np.polyfit(x2, y, 1)
    out["log_squared"] = {
        "a": float(coef2[1]),
        "b": float(coef2[0]),
        "r2": r2(coef2[0] * x2 + coef2[1]),
    }
    # Power law y = c N^alpha
    logy = np.log(np.maximum(y, 1e-12))
    pa = np.polyfit(x, logy, 1)
    alpha = float(pa[0])
    c = float(np.exp(pa[1]))
    out["power"] = {
        "alpha": alpha,
        "c": c,
        "r2": r2(c * np.power(n, alpha)),
    }
    # Linear through origin reference y = c*N
    c_lin = float(np.dot(n, y) / max(float(np.dot(n, n)), 1e-30))
    out["linear"] = {"c": c_lin, "r2": r2(c_lin * n)}
    return out


def semantic_error_experiment(
    matrix: np.ndarray,
    probs: np.ndarray,
    *,
    snr_db: float,
    n_samples: int = 300,
    seed: int = 1234,
    cosine_threshold: float = 0.5,
) -> dict:
    """Zipf-weighted AWGN nearest-neighbour exact/semantic error on embeddings."""
    emb = normalize_rows(matrix).astype(np.float32)
    n = emb.shape[0]
    p = np.asarray(probs, dtype=np.float64)
    p = p / max(float(p.sum()), 1e-30)
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=min(n_samples, n), replace=True, p=p)
    snr_lin = 10.0 ** (snr_db / 10.0)
    sigma = math.sqrt(1.0 / (2.0 * snr_lin))
    x = emb[idx]
    y = x + sigma * rng.normal(size=x.shape).astype(np.float32)
    # Chunked decoding to keep memory bounded at N=50k.
    dec = np.empty(len(idx), dtype=np.int64)
    emb_t = np.ascontiguousarray(emb.T)
    for start in range(0, len(idx), 128):
        block = y[start : start + 128]
        scores = block @ emb_t
        dec[start : start + 128] = np.argmax(scores, axis=1)
    cos_vals = np.sum(x * emb[dec], axis=1)
    exact_err = float(np.mean(dec != idx))
    sem_err = float(np.mean(cos_vals < cosine_threshold))
    return {
        "snr_db": float(snr_db),
        "n_samples": int(len(idx)),
        "exact_error_rate": exact_err,
        "semantic_error_rate": sem_err,
        "mean_cosine": float(np.mean(cos_vals)),
        "cosine_threshold": float(cosine_threshold),
    }


__all__ = [
    "MASTER_N",
    "PHASE6_NS",
    "build_master_vocab",
    "effective_vocab_metrics",
    "fit_scaling_models",
    "load_master_assets",
    "semantic_error_experiment",
]
