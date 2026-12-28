"""Lightweight word embeddings for semantic experiments.

Primary source: GloVe 50d (gensim-data ``glove-wiki-gigaword-50`` cache, ~66 MB
compressed).  The loader streams the gzip file and keeps only the requested
vocabulary, then caches a compact ``.npz``.  If the file cannot be downloaded
(for example in an offline CI environment), it falls back to a character
n-gram TF-IDF + TruncatedSVD embedding built with scikit-learn.
"""
from __future__ import annotations

import gzip
import math
import sys
import urllib.request
from pathlib import Path
from typing import Sequence

import numpy as np

from .common import CACHE_DIR, ensure_dirs, load_vocab, normalize_rows, short_hash

GLOVE_FILENAME = "glove-wiki-gigaword-50.gz"
GLOVE_URL = (
    "https://github.com/RaRe-Technologies/gensim-data/releases/download/"
    "glove-wiki-gigaword-50/glove-wiki-gigaword-50.gz"
)
DEFAULT_EMB_DIM = 50
_CONTEXT_CACHE: dict[tuple[int, str], dict] = {}


class EmbeddingStore:
    """Normalized embedding matrix plus word -> row lookup."""

    def __init__(self, words: Sequence[str], matrix: np.ndarray, name: str = "glove50"):
        self.words = list(words)
        self.matrix = normalize_rows(np.asarray(matrix, dtype=np.float32))
        self.name = name
        self.word_to_index = {w: i for i, w in enumerate(self.words)}
        self.dim = int(self.matrix.shape[1])

    def index(self, word: str) -> int | None:
        return self.word_to_index.get(word.lower())

    def vector(self, word: str) -> np.ndarray:
        idx = self.index(word)
        if idx is None:
            return np.zeros(self.dim, dtype=np.float32)
        return self.matrix[idx]

    def cosine_words(self, a: str, b: str) -> float:
        ia, ib = self.index(a), self.index(b)
        if ia is None or ib is None:
            return 0.0
        return float(np.dot(self.matrix[ia], self.matrix[ib]))

    def reordered(self, order: Sequence[int], pad_zero: bool = True) -> np.ndarray:
        out = self.matrix[np.asarray(order, dtype=np.int64)]
        if pad_zero:
            out = np.vstack([out, np.zeros((1, self.dim), dtype=np.float32)])
        return out


def _download_glove(dest: Path) -> bool:
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        print(f"[embeddings] downloading GloVe 50d -> {dest} ...", flush=True, file=sys.stderr)
        urllib.request.urlretrieve(GLOVE_URL, tmp)
        tmp.replace(dest)
        return True
    except Exception as exc:  # pragma: no cover - network dependent
        print(f"[embeddings] GloVe download failed ({exc}); using SVD fallback", flush=True, file=sys.stderr)
        return False


def _parse_glove_for_words(gz_path: Path, words: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    targets = set(words)
    dim = DEFAULT_EMB_DIM
    found: dict[str, np.ndarray] = {}
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            sp = line.find(" ")
            if sp <= 0:
                continue
            w = line[:sp]
            if w not in targets:
                continue
            try:
                vec = np.fromstring(line[sp + 1 :], sep=" ", dtype=np.float32)
            except Exception:
                continue
            if vec.shape[0] == dim:
                found[w] = vec
    return _fill_matrix(words, found, dim), sorted(found)


def _fill_matrix(
    words: Sequence[str], found: dict[str, np.ndarray], dim: int
) -> np.ndarray:
    """Assemble matrix; fill rare missing words with prefix-neighbour mean."""
    missing = [w for w in words if w not in found]
    if not missing:
        return np.vstack([found[w] for w in words]).astype(np.float32)

    # Prefix-neighbour smoothing keeps missing spellings inside the GloVe space.
    prefix_sums: dict[str, np.ndarray] = {}
    prefix_counts: dict[str, int] = {}
    all_sum = np.zeros(dim, dtype=np.float32)
    for w, vec in found.items():
        all_sum += vec
        pref = w[:3]
        if pref not in prefix_sums:
            prefix_sums[pref] = vec.copy()
            prefix_counts[pref] = 1
        else:
            prefix_sums[pref] += vec
            prefix_counts[pref] += 1
    global_mean = all_sum / max(1, len(found))
    rows = []
    for w in words:
        if w in found:
            rows.append(found[w])
        else:
            pref = w[:3]
            if pref in prefix_sums:
                rows.append(prefix_sums[pref] / prefix_counts[pref])
            else:
                rows.append(global_mean.copy())
    return np.vstack(rows).astype(np.float32)


def _fallback_embeddings(words: Sequence[str], dim: int = DEFAULT_EMB_DIM) -> np.ndarray:
    """Character n-gram TF-IDF + TruncatedSVD fallback (no network/torch)."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 4), max_features=24_000, lowercase=True
    )
    X = vec.fit_transform(list(words))
    n_comp = min(dim, X.shape[1] - 1, X.shape[0] - 1)
    svd = TruncatedSVD(n_components=max(2, n_comp), random_state=0)
    out = svd.fit_transform(X).astype(np.float32)
    if out.shape[1] < dim:
        out = np.hstack(
            [out, np.zeros((out.shape[0], dim - out.shape[1]), dtype=np.float32)]
        )
    return out


def load_embeddings(
    words: Sequence[str],
    *,
    prefer_fallback: bool = False,
    use_cache: bool = True,
) -> EmbeddingStore:
    """Load normalized 50d embeddings for exactly ``words`` (in that order)."""
    ensure_dirs()
    words = list(words)
    if use_cache:
        key = short_hash("\n".join(words), 12)
        glove_cache = CACHE_DIR / f"emb_glove50_{len(words)}_{key}.npz"
        if glove_cache.exists() and not prefer_fallback:
            data = np.load(glove_cache, allow_pickle=False)
            if list(data["words"]) == words:
                return EmbeddingStore(words, data["matrix"], name="glove50")
        fallback_cache = CACHE_DIR / f"emb_svd50_{len(words)}_{key}.npz"
        if fallback_cache.exists() and prefer_fallback:
            data = np.load(fallback_cache, allow_pickle=False)
            if list(data["words"]) == words:
                return EmbeddingStore(words, data["matrix"], name="svd-char-ngram")

    if not prefer_fallback:
        gz_path = CACHE_DIR / GLOVE_FILENAME
        if not gz_path.exists():
            _download_glove(gz_path)
        if gz_path.exists():
            matrix, found_words = _parse_glove_for_words(gz_path, words)
            store = EmbeddingStore(words, matrix, name="glove50")
            if use_cache:
                key = short_hash("\n".join(words), 12)
                np.savez_compressed(
                    CACHE_DIR / f"emb_glove50_{len(words)}_{key}.npz",
                    words=np.asarray(words),
                    matrix=store.matrix,
                )
            print(
                f"[embeddings] GloVe coverage {len(found_words)}/{len(words)} "
                f"({100.0 * len(found_words) / max(1, len(words)):.1f}%)",
                flush=True,
                file=sys.stderr,
            )
            return store

    matrix = _fallback_embeddings(words)
    store = EmbeddingStore(words, matrix, name="svd-char-ngram")
    if use_cache:
        key = short_hash("\n".join(words), 12)
        np.savez_compressed(
            CACHE_DIR / f"emb_svd50_{len(words)}_{key}.npz",
            words=np.asarray(words),
            matrix=store.matrix,
        )
    return store


# ---- semantic orderings ---------------------------------------------------
def pca_angle_order(matrix: np.ndarray) -> np.ndarray:
    """Sort rows by atan2 of their 2D PCA projection."""
    from sklearn.decomposition import PCA

    X = normalize_rows(matrix)
    n_comp = min(2, X.shape[0], X.shape[1])
    if n_comp < 2:
        return np.arange(X.shape[0])
    pcs = PCA(n_components=2, random_state=0).fit_transform(X)
    angles = np.arctan2(pcs[:, 1], pcs[:, 0])
    return np.argsort(angles, kind="stable")


def _greedy_cosine_chain(ids: list[int], emb: np.ndarray) -> list[int]:
    if len(ids) <= 2:
        return list(ids)
    remaining = list(ids)
    chain = [remaining.pop(0)]
    while remaining:
        cur = emb[chain[-1]]
        cand = emb[remaining]
        scores = cand @ cur
        j = int(np.argmax(scores))
        chain.append(remaining.pop(j))
    return chain


def semantic_ring_order(
    matrix: np.ndarray, n_clusters: int | None = None, seed: int = 0
) -> np.ndarray:
    """Hierarchical semantic ring ordering.

    KMeans clusters are ordered around the circle by their centroid PCA angle,
    and each cluster is traversed with a greedy cosine nearest-neighbour chain.
    This avoids the radial-jump weakness of sorting raw words by PCA angle
    while staying O(N * sqrt(N)) and fully deterministic.
    """
    from sklearn.cluster import MiniBatchKMeans

    X = normalize_rows(matrix)
    n = X.shape[0]
    if n <= 4:
        return np.arange(n)
    k = n_clusters or max(2, min(n, int(round(math.sqrt(n)))))
    k = max(2, min(k, n))
    km = MiniBatchKMeans(
        n_clusters=k,
        random_state=seed,
        n_init=3,
        batch_size=min(n, 2048),
        max_iter=100,
    )
    labels = km.fit_predict(X)
    centroids = normalize_rows(km.cluster_centers_)

    # Order cluster centroids by PCA angle.
    if k >= 2:
        from sklearn.decomposition import PCA

        if centroids.shape[1] >= 2:
            c_pcs = PCA(n_components=2, random_state=0).fit_transform(centroids)
        else:
            c_pcs = np.hstack([centroids, np.zeros((k, 1))])
        c_angles = np.arctan2(c_pcs[:, 1], c_pcs[:, 0])
        cluster_order = np.argsort(c_angles, kind="stable")
    else:
        cluster_order = np.arange(k)

    order: list[int] = []
    for cid in cluster_order:
        members = np.flatnonzero(labels == cid).tolist()
        if not members:
            continue
        # Start each cluster from its highest-frequency word (smallest index).
        members.sort()
        order.extend(_greedy_cosine_chain(members, X))
    return np.asarray(order, dtype=np.int64)


def get_semantic_context(n: int = 25_000, method: str = "ring") -> dict:
    """Load top-``n`` words, embeddings, and both alphabetical/quasi-TSP orders."""
    key = (int(n), method)
    if key in _CONTEXT_CACHE:
        return _CONTEXT_CACHE[key]

    words = load_vocab(n)
    emb = load_embeddings(words)
    alpha_order = np.asarray(sorted(range(n), key=lambda i: words[i]), dtype=np.int64)
    if method == "pca":
        sem_order = pca_angle_order(emb.matrix)
    else:
        sem_order = semantic_ring_order(emb.matrix)

    alpha_words = [words[i] for i in alpha_order]
    sem_words = [words[i] for i in sem_order]
    # Embedding rows in each codec's positional order (+ zero row for <EMPTY>).
    emb_alpha = emb.reordered(alpha_order, pad_zero=True)
    emb_sem = emb.reordered(sem_order, pad_zero=True)

    ctx = {
        "n": n,
        "method": method,
        "base_words": words,
        "embeddings": emb,
        "alpha_order": alpha_order,
        "sem_order": sem_order,
        "alpha_words": alpha_words,
        "sem_words": sem_words,
        "word_to_base": emb.word_to_index,
        "word_to_alpha": {w: i for i, w in enumerate(alpha_words)},
        "word_to_sem": {w: i for i, w in enumerate(sem_words)},
        "emb_alpha": emb_alpha,
        "emb_sem": emb_sem,
    }
    _CONTEXT_CACHE[key] = ctx
    return ctx


def neighbor_cosine(rows: np.ndarray, count: int | None = None) -> float:
    """Mean cosine between consecutive circular neighbours in a normalized matrix."""
    n = rows.shape[0] if count is None else count
    if n < 2:
        return 1.0
    a = rows[:n]
    b = np.roll(rows[:n], -1, axis=0)
    return float(np.mean(np.sum(a * b, axis=1)))
