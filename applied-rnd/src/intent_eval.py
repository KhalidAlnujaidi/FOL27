"""Emergency intent recovery evaluation via zero-shot prototype centroids."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .emergency_corpus import CATEGORY_NAMES, CATEGORY_PROTOTYPE_PHRASES


def build_category_centroids(
    vocab,
    prototype_phrases: dict[str, list[str]] | None = None,
) -> tuple[list[str], np.ndarray]:
    """Build normalized embedding centroids for zero-shot intent categories.

    Each category centroid is the mean of normalized mean-pooled prototype
    phrase embeddings; prediction is nearest centroid by cosine similarity.
    """
    protos = prototype_phrases or CATEGORY_PROTOTYPE_PHRASES
    names: list[str] = []
    rows: list[np.ndarray] = []
    for name in CATEGORY_NAMES:
        phrases = protos.get(name, [])
        phrase_vecs: list[np.ndarray] = []
        for phrase in phrases:
            ids = [
                vocab.index(w)
                for w in phrase.split()
                if vocab.index(w) is not None
            ]
            if not ids:
                continue
            vec = vocab.matrix[ids].mean(axis=0)
            norm = float(np.linalg.norm(vec))
            if norm > 1e-12:
                phrase_vecs.append(vec / norm)
        if not phrase_vecs:
            continue
        centroid = np.mean(phrase_vecs, axis=0)
        norm = float(np.linalg.norm(centroid))
        if norm <= 1e-12:
            continue
        names.append(name)
        rows.append(centroid / norm)
    return names, np.vstack(rows).astype(np.float32)


def classify_word_ids(
    word_ids: Sequence[int],
    vocab,
    names: list[str],
    centroids: np.ndarray,
) -> tuple[str, float]:
    """Zero-shot nearest-centroid classification of a decoded message."""
    ids = np.asarray(list(word_ids), dtype=np.int64)
    if ids.size == 0:
        return names[0], 0.0
    mean_vec = vocab.matrix[ids].mean(axis=0)
    norm = float(np.linalg.norm(mean_vec))
    if norm <= 1e-12:
        return names[0], 0.0
    mean_vec = mean_vec / norm
    sims = centroids @ mean_vec
    best = int(np.argmax(sims))
    return names[best], float(sims[best])


def evaluate_intent_accuracy(
    decoded_ids_batch: Sequence[Sequence[int]],
    true_labels: Sequence[str],
    vocab,
    names: list[str],
    centroids: np.ndarray,
) -> dict:
    """Fraction of decoded trials whose predicted category matches truth."""
    preds = [
        classify_word_ids(ids, vocab, names, centroids)[0]
        for ids in decoded_ids_batch
    ]
    correct = sum(int(p == y) for p, y in zip(preds, true_labels))
    total = len(preds)
    per_class: dict[str, list[int]] = {}
    for p, y in zip(preds, true_labels):
        per_class.setdefault(y, [0, 0])
        per_class[y][1] += 1
        if p == y:
            per_class[y][0] += 1
    return {
        "accuracy": correct / max(1, total),
        "correct": correct,
        "total": total,
        "per_class_accuracy": {
            k: v[0] / max(1, v[1]) for k, v in sorted(per_class.items())
        },
        "predictions": preds,
    }


__all__ = [
    "build_category_centroids",
    "classify_word_ids",
    "evaluate_intent_accuracy",
]
