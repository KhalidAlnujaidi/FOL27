"""Phase 2 vocabulary and normalized word embeddings.

Builds a deterministic 2,000-word emergency/telemetry + general English
vocabulary.  Domain words cover medical, navigation, weather, supplies,
energy/telemetry and numbers; the remainder is filled from high-frequency
English words.  Embeddings come from the Phase 1 GloVe-50d loader (cached
subset), with its character-n-gram TF-IDF + SVD fallback if the GloVe file is
unavailable offline.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .common import CACHE_DIR, ensure_dirs, normalize_rows, tokenize_words
from .embeddings import EmbeddingStore, load_embeddings

DEFAULT_VOCAB_SIZE = 2000

# Curated high-value terms for emergency / telemetry traffic.  Categories are
# also used to label semantic clusters in the constellation plot.
EMERGENCY_CATEGORIES: dict[str, list[str]] = {
    "medical": [
        "medical", "help", "needed", "emergency", "injured", "injury", "doctor",
        "nurse", "medicine", "hospital", "blood", "pain", "sick", "patient",
        "urgent", "rescue", "first", "aid", "ambulance", "oxygen", "bleeding",
        "stable", "critical", "triage", "wound", "fever", "unconscious",
        "breathing", "team", "needs", "victim", "casualty", "clinic", "drug",
        "bandage", "stretcher", "evacuate", "survivor", "health", "treatment",
    ],
    "navigation": [
        "north", "south", "east", "west", "ridge", "base", "camp", "route",
        "road", "bridge", "valley", "hill", "river", "coast", "port", "sector",
        "zone", "position", "coordinates", "location", "map", "bearing",
        "distance", "return", "returning", "arrive", "arrived", "shelter",
        "convoy", "patrol", "path", "trail", "summit", "alternate", "use",
        "toward", "approach", "approaching", "ridge", "base", "creek", "harbor",
    ],
    "weather": [
        "weather", "storm", "rain", "wind", "snow", "flood", "fire", "smoke",
        "temperature", "cold", "hot", "dry", "wet", "fog", "ice", "heat",
        "freeze", "cloud", "visibility", "lightning", "thunder", "cyclone",
        "tornado", "hurricane", "gust", "frost", "mudslide", "wildfire",
    ],
    "supplies": [
        "water", "supply", "supplies", "contaminated", "safe", "danger",
        "dangerous", "send", "filter", "purify", "clean", "drink", "food",
        "blanket", "clothing", "tools", "repair", "spare", "delivery", "drop",
        "package", "kit", "fuel", "battery", "power", "charge", "charging",
        "airdrop", "ration", "medicine", "sandbag", "tent", "generator",
        "equipment", "gear", "insulin", "antibiotic", "vaccine", "mask",
    ],
    "telemetry": [
        "radio", "signal", "lost", "weak", "strong", "generator", "engine",
        "offline", "online", "transmit", "receive", "status", "update", "check",
        "backup", "voltage", "energy", "solar", "damaged", "failure", "channel",
        "frequency", "antenna", "beacon", "transmission", "packet", "sensor",
        "telemetry", "link", "ground", "control", "station", "relay", "code",
        "device", "system", "powered", "failing", "critical", "low", "percent",
    ],
    "numbers": [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
        "nine", "ten", "eleven", "twelve", "twenty", "fifty", "hundred",
        "thousand", "million", "half", "meter", "meters", "kilometer",
        "kilometers", "knots", "minute", "minutes", "hour", "hours", "day",
        "days", "kilogram", "kilograms", "liter", "liters", "degrees",
    ],
}

PHRASES: list[str] = [
    "medical help needed north ridge",
    "low battery returning to base",
    "water supply contaminated send filter",
    "storm approaching east valley shelter now",
    "convoy has medical supplies and fuel",
    "injured team needs oxygen and rescue",
    "sector seven bridge damaged use alternate route",
    "radio signal weak battery ten percent",
    "doctor and nurse reached injured patient",
    "flood water rising near south camp",
    "generator failing check fuel and battery",
    "send clean water and medical kit",
]


def _clean_emergency_words() -> list[str]:
    words: set[str] = set()
    for vals in EMERGENCY_CATEGORIES.values():
        words.update(vals)
    for phrase in PHRASES:
        words.update(tokenize_words(phrase))
    return sorted(w for w in words if re.fullmatch(r"[a-z]+", w))


def _is_clean_word(w: str) -> bool:
    return bool(re.fullmatch(r"[a-z]{2,}", w)) or w in {"a", "i"}


def build_vocab(target: int = DEFAULT_VOCAB_SIZE, use_cache: bool = True) -> list[str]:
    """Return a deterministic clean emergency/general vocabulary of size target."""
    ensure_dirs()
    cache = CACHE_DIR / f"vocab_phase2_en_{target}.json"
    emergency = _clean_emergency_words()
    if use_cache and cache.exists():
        data = json.loads(cache.read_text(encoding="utf-8"))
        if isinstance(data, list) and len(data) == target:
            if all(p in set(data) for p in _clean_emergency_words()):
                return list(data)

    from wordfreq import top_n_list

    selected: set[str] = set(emergency)
    for w in top_n_list("en", max(8000, target * 3)):
        w = w.lower()
        if _is_clean_word(w) and w not in selected:
            selected.add(w)
            if len(selected) >= target:
                break
    if len(selected) < target:
        raise RuntimeError(f"Could not build vocabulary of size {target}")
    # Put emergency/domain words first so their indices are stable, then
    # frequency-ordered general words; sort general tail for reproducibility.
    chosen = list(emergency)
    rest = sorted(selected - set(chosen))
    words = (chosen + rest)[:target]
    # Verify all phrase tokens are present.
    missing = {t for p in PHRASES for t in tokenize_words(p) if t not in set(words)}
    if missing:
        raise RuntimeError(f"Phrase words missing from vocabulary: {sorted(missing)}")

    if use_cache:
        cache.write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
    return words


@dataclass
class Phase2Vocab:
    words: list[str]
    matrix: np.ndarray
    embedding_name: str
    word_to_index: dict[str, int]
    categories: dict[str, list[str]]
    phrases: list[str]

    @property
    def size(self) -> int:
        return len(self.words)

    @property
    def dim(self) -> int:
        return int(self.matrix.shape[1])

    def index(self, word: str) -> int | None:
        return self.word_to_index.get(word.lower())

    def indices(self, phrase: str) -> list[int]:
        out: list[int] = []
        for tok in tokenize_words(phrase):
            idx = self.index(tok)
            if idx is None:
                raise KeyError(f"Word {tok!r} not in Phase 2 vocabulary")
            out.append(idx)
        return out

    def phrase_indices(self) -> list[list[int]]:
        return [self.indices(p) for p in self.phrases]

    def vectors(self, ids: Iterable[int]) -> np.ndarray:
        return self.matrix[np.asarray(list(ids), dtype=np.int64)]

    def mean_embedding(self, ids: Iterable[int]) -> np.ndarray:
        rows = self.vectors(ids)
        if rows.size == 0:
            return np.zeros(self.dim, dtype=np.float32)
        mean = rows.mean(axis=0)
        n = np.linalg.norm(mean)
        return mean / max(float(n), 1e-12)

    def cosine_indices(self, i: int, j: int) -> float:
        return float(np.dot(self.matrix[i], self.matrix[j]))

    def word_cosine(self, a: str, b: str) -> float:
        ia, ib = self.index(a), self.index(b)
        if ia is None or ib is None:
            return 0.0
        return self.cosine_indices(ia, ib)

    def semantic_clusters(self, n_clusters: int = 8, seed: int = 0) -> tuple[np.ndarray, list[str]]:
        """KMeans on embeddings; clusters named by nearest curated domain."""
        from sklearn.cluster import KMeans

        k = max(2, min(n_clusters, self.size))
        km = KMeans(n_clusters=k, random_state=seed, n_init=10)
        labels = km.fit_predict(self.matrix.astype(np.float64))
        centers = normalize_rows(km.cluster_centers_.astype(np.float32))

        # Domain centroid for each curated category.
        cat_names = list(self.categories.keys())
        cat_centers = []
        for name in cat_names:
            ids = [self.index(w) for w in self.categories[name] if self.index(w) is not None]
            if ids:
                cat_centers.append(normalize_rows(self.matrix[ids].mean(axis=0, keepdims=True))[0])
            else:
                cat_centers.append(np.zeros(self.dim, dtype=np.float32))
        cat_centers = np.vstack(cat_centers)

        names: list[str] = []
        used: dict[str, int] = {}
        for ci in range(k):
            sims = cat_centers @ centers[ci]
            best = int(np.argmax(sims))
            base = cat_names[best]
            used[base] = used.get(base, 0) + 1
            names.append(base if used[base] == 1 else f"{base}-{used[base]}")
        return labels.astype(np.int64), names


_VOCAB_CACHE: dict[int, Phase2Vocab] = {}


def load_phase2_vocab(
    target: int = DEFAULT_VOCAB_SIZE,
    *,
    use_cache: bool = True,
    prefer_fallback: bool = False,
) -> Phase2Vocab:
    """Load vocabulary + normalized embeddings (cached)."""
    if target in _VOCAB_CACHE and not prefer_fallback:
        return _VOCAB_CACHE[target]
    words = build_vocab(target, use_cache=use_cache)
    store: EmbeddingStore = load_embeddings(
        words, prefer_fallback=prefer_fallback, use_cache=use_cache
    )
    # Remove the shared GloVe common-mode vector before L2 normalization.
    # Without centering, unrelated GloVe words still average ~0.33 cosine and
    # random-phrase mean vectors score ~0.7-0.8; centering makes cosine a
    # discriminative semantic-preservation metric (random baseline ~0.05).
    centered = store.matrix - store.matrix.mean(axis=0, keepdims=True)
    vocab = Phase2Vocab(
        words=list(words),
        matrix=normalize_rows(centered),
        embedding_name=f"{store.name}+centered",
        word_to_index={w: i for i, w in enumerate(words)},
        categories={k: list(v) for k, v in EMERGENCY_CATEGORIES.items()},
        phrases=list(PHRASES),
    )
    if not prefer_fallback:
        _VOCAB_CACHE[target] = vocab
    return vocab


if __name__ == "__main__":  # pragma: no cover
    v = load_phase2_vocab()
    print(f"{v.size} words, dim={v.dim}, embeddings={v.embedding_name}")
    for p in v.phrases[:3]:
        print(p, v.indices(p))
