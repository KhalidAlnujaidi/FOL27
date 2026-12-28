"""AWGN channel simulation and semantic metrics for Phase 2."""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np

from .common import normalize_rows
from .constellations import Constellation, nearest_neighbor_decode
from .digital_baselines import ASCIIUncodedScheme, IndexScheme

SNRS_DB = np.arange(-10.0, 20.1, 2.0, dtype=np.float64)


def snr_to_sigma(snr_db: float | np.ndarray) -> float | np.ndarray:
    """Per-real-dimension noise std for unit-energy words.

    Es = 1 per word, N0 = 1/SNR_lin, noise variance per real dimension
    sigma^2 = N0 / 2 = 1/(2*SNR_lin).
    """
    snr_lin = 10.0 ** (np.asarray(snr_db, dtype=np.float64) / 10.0)
    sigma = np.sqrt(1.0 / (2.0 * snr_lin))
    return float(sigma) if np.ndim(snr_db) == 0 else sigma


def _phrase_spans(phrases: Sequence[str], vocab) -> tuple[list[tuple[int, int]], np.ndarray]:
    spans: list[tuple[int, int]] = []
    flat: list[int] = []
    pos = 0
    for phrase in phrases:
        ids = vocab.indices(phrase)
        spans.append((pos, pos + len(ids)))
        flat.extend(ids)
        pos += len(ids)
    return spans, np.asarray(flat, dtype=np.int64)


def _phrase_cosine(
    decoded: np.ndarray,
    orig_flat: np.ndarray,
    phrases: Sequence[str],
    vocab,
    spans: list[tuple[int, int]],
) -> float:
    """Mean cosine between normalized mean-pooled original/decoded phrases."""
    reps = decoded.shape[0]
    orig_vecs = vocab.matrix[orig_flat]
    scores: list[float] = []
    for (start, end), phrase in zip(spans, phrases):
        orig_mean = orig_vecs[start:end].mean(axis=0)
        on = float(np.linalg.norm(orig_mean))
        if on <= 1e-12:
            continue
        orig_mean = orig_mean / on
        dec_vecs = vocab.matrix[decoded[:, start:end]]  # (reps, L, D)
        dec_means = dec_vecs.mean(axis=1)
        dn = np.linalg.norm(dec_means, axis=1, keepdims=True)
        dec_means = dec_means / np.maximum(dn, 1e-12)
        scores.extend((dec_means @ orig_mean).astype(float).tolist())
    return float(np.mean(scores)) if scores else 0.0


def _metric_bundle(
    decoded: np.ndarray,
    orig_flat: np.ndarray,
    vocab,
    phrases: Sequence[str],
    spans: list[tuple[int, int]],
    *,
    extra_vectors: np.ndarray | None = None,
) -> dict:
    """Compute exact, word-semantic and phrase-semantic metrics."""
    reps, n_tok = decoded.shape
    exact = float(np.mean(decoded == orig_flat[None, :]))
    orig_vecs = vocab.matrix[orig_flat]  # (T, D)
    if extra_vectors is not None:
        # ASCII unknown-token path: decoded vectors already materialized.
        word_cos = float(
            np.mean(np.sum(orig_vecs[None, :, :] * extra_vectors, axis=2))
        )
        phr = _phrase_cosine_vectors(extra_vectors, orig_flat, vocab, phrases, spans)
    else:
        dec_vecs = vocab.matrix[decoded]  # (reps, T, D)
        word_cos = float(
            np.mean(np.sum(orig_vecs[None, :, :] * dec_vecs, axis=2))
        )
        phr = _phrase_cosine(decoded, orig_flat, phrases, vocab, spans)
    return {
        "exact": exact,
        "semantic_cosine": word_cos,
        "phrase_cosine": phr,
    }


def _phrase_cosine_vectors(
    dec_vecs: np.ndarray,
    orig_flat: np.ndarray,
    vocab,
    phrases: Sequence[str],
    spans: list[tuple[int, int]],
) -> float:
    orig_vecs = vocab.matrix[orig_flat]
    scores: list[float] = []
    for (start, end), _ in zip(spans, phrases):
        orig_mean = orig_vecs[start:end].mean(axis=0)
        on = float(np.linalg.norm(orig_mean))
        if on <= 1e-12:
            continue
        orig_mean = orig_mean / on
        dec_means = dec_vecs[:, start:end].mean(axis=1)
        dn = np.linalg.norm(dec_means, axis=1, keepdims=True)
        dec_means = dec_means / np.maximum(dn, 1e-12)
        scores.extend((dec_means @ orig_mean).astype(float).tolist())
    return float(np.mean(scores)) if scores else 0.0


def simulate_constellation(
    constellation: Constellation,
    vocab,
    phrase_indices: Sequence[Sequence[int]],
    snrs_db: np.ndarray,
    *,
    reps: int = 20,
    seed: int = 101,
) -> dict:
    """Sweep AWGN SNR for an analog spherical constellation."""
    phrases = vocab.phrases
    spans, flat = _phrase_spans(phrases, vocab)
    assert len(flat) == sum(len(p) for p in phrase_indices)
    orig_vecs = vocab.matrix[flat]
    pos = constellation.positions[flat].astype(np.float32)
    d = constellation.dim
    rng = np.random.default_rng(seed)

    exact, sem, phr = [], [], []
    for snr in snrs_db:
        sigma = float(snr_to_sigma(snr))
        noise = rng.normal(size=(reps, len(flat), d)).astype(np.float32)
        received = pos[None, :, :] + sigma * noise
        dec = constellation.decode(received.reshape(-1, d)).reshape(reps, len(flat))
        m = _metric_bundle(dec, flat, vocab, phrases, spans)
        exact.append(m["exact"])
        sem.append(m["semantic_cosine"])
        phr.append(m["phrase_cosine"])
    return {
        "snr_db": snrs_db.tolist(),
        "exact": exact,
        "semantic_cosine": sem,
        "phrase_cosine": phr,
    }


def simulate_index_scheme(
    scheme: IndexScheme,
    vocab,
    phrase_indices: Sequence[Sequence[int]],
    snrs_db: np.ndarray,
    *,
    reps: int = 20,
    seed: int = 202,
) -> dict:
    """Sweep AWGN SNR for an uncoded or FEC dictionary-index scheme."""
    phrases = vocab.phrases
    spans, flat = _phrase_spans(phrases, vocab)
    symbols = scheme.encode_batch(flat)  # (T, d), unit norm
    d = scheme.real_dims
    rng = np.random.default_rng(seed)

    exact, sem, phr = [], [], []
    for snr in snrs_db:
        sigma = float(snr_to_sigma(snr))
        noise = rng.normal(size=(reps, len(flat), d)).astype(np.float32)
        received = symbols[None, :, :] + sigma * noise
        flat_recv = received.reshape(-1, d)
        mapped, _raw = scheme.decode_batch(flat_recv)
        dec = mapped.reshape(reps, len(flat))
        m = _metric_bundle(dec, flat, vocab, phrases, spans)
        exact.append(m["exact"])
        sem.append(m["semantic_cosine"])
        phr.append(m["phrase_cosine"])
    return {
        "snr_db": snrs_db.tolist(),
        "exact": exact,
        "semantic_cosine": sem,
        "phrase_cosine": phr,
    }


def simulate_ascii_scheme(
    scheme: ASCIIUncodedScheme,
    vocab,
    phrase_indices: Sequence[Sequence[int]],
    snrs_db: np.ndarray,
    *,
    reps: int = 20,
    seed: int = 303,
) -> dict:
    """Sweep AWGN SNR for uncoded ASCII BPSK (variable-length words)."""
    phrases = vocab.phrases
    spans, flat = _phrase_spans(phrases, vocab)
    flat_words = [vocab.words[i] for i in flat]
    encoded = [scheme.encode_word(w) for w in flat_words]
    d = vocab.dim
    rng = np.random.default_rng(seed)

    exact, sem, phr = [], [], []
    for snr in snrs_db:
        sigma = float(snr_to_sigma(snr))
        dec_words: list[list[str]] = []
        exact_hits = 0
        total = 0
        word_cos_terms: list[float] = []
        # decoded vectors for phrase metrics: (reps, T, D), unknown -> zero.
        dec_vecs = np.zeros((reps, len(flat), d), dtype=np.float32)
        for ti, (word, sym) in enumerate(zip(flat_words, encoded)):
            noise = rng.normal(size=(reps, len(sym))).astype(np.float32)
            bit_rx = (sym[None, :] + sigma * noise > 0.0)
            # Vectorized byte decode via bit reconstruction.
            n_bytes = len(sym) // 8
            bits = bit_rx.reshape(reps, n_bytes, 8).astype(np.uint8)
            powers = (1 << np.arange(7, -1, -1, dtype=np.uint8))
            bytes_arr = (bits * powers).sum(axis=2).astype(np.uint8)
            trial_words = []
            for r in range(reps):
                chars = []
                for b in bytes_arr[r]:
                    c = chr(int(b))
                    chars.append(c if 32 <= int(b) < 127 else "?")
                s = "".join(chars)
                decoded_idx = vocab.word_to_index.get(s)
                trial_words.append(s)
                total += 1
                if s == word:
                    exact_hits += 1
                oi = vocab.word_to_index[word]
                if decoded_idx is not None:
                    dec_vecs[r, ti] = vocab.matrix[decoded_idx]
                    word_cos_terms.append(float(vocab.matrix[oi] @ vocab.matrix[decoded_idx]))
                else:
                    word_cos_terms.append(0.0)
            dec_words.append(trial_words)
        # Build pseudo-index matrix only for ASCII word exact/lookup already done;
        # phrase metrics use decoded vectors directly.
        exact.append(exact_hits / max(1, total))
        sem.append(float(np.mean(word_cos_terms)) if word_cos_terms else 0.0)
        phr.append(_phrase_cosine_vectors(dec_vecs, flat, vocab, phrases, spans))
    return {
        "snr_db": snrs_db.tolist(),
        "exact": exact,
        "semantic_cosine": sem,
        "phrase_cosine": phr,
    }


def evaluate_all_schemes(
    constellations: Mapping[str, Constellation],
    index_schemes: Mapping[str, IndexScheme],
    ascii_scheme: ASCIIUncodedScheme,
    vocab,
    *,
    snrs_db: np.ndarray = SNRS_DB,
    reps: int = 20,
    seed: int = 7,
) -> dict:
    phrases = vocab.phrases
    phrase_indices = [vocab.indices(p) for p in phrases]
    curves: dict[str, dict] = {}
    for i, (key, c) in enumerate(constellations.items()):
        curves[key] = simulate_constellation(
            c, vocab, phrase_indices, snrs_db, reps=reps, seed=seed + 11 * (i + 1)
        )
    for i, (key, s) in enumerate(index_schemes.items()):
        curves[key] = simulate_index_scheme(
            s, vocab, phrase_indices, snrs_db, reps=reps, seed=seed + 100 + 11 * i
        )
    curves[ascii_scheme.key] = simulate_ascii_scheme(
        ascii_scheme, vocab, phrase_indices, snrs_db, reps=reps, seed=seed + 200
    )
    return curves


def decode_phrases_at_snr(
    schemes: Mapping[str, object],
    vocab,
    snr_db: float,
    *,
    seed: int = 999,
    phrase_count: int = 3,
) -> dict[str, list[str]]:
    """Decode sample phrases once at a specified SNR for side-by-side tables."""
    sigma = float(snr_to_sigma(snr_db))
    phrases = vocab.phrases[:phrase_count]
    out: dict[str, list[str]] = {}
    for key, scheme in schemes.items():
        rng = np.random.default_rng(seed + abs(hash(key)) % 10000)
        decoded_phrases: list[str] = []
        if isinstance(scheme, Constellation):
            for p in phrases:
                ids = np.asarray(vocab.indices(p), dtype=np.int64)
                pos = scheme.positions[ids]
                noise = rng.normal(size=pos.shape).astype(np.float32)
                dec = scheme.decode(pos + sigma * noise)
                decoded_phrases.append(" ".join(vocab.words[j] for j in dec))
        elif isinstance(scheme, IndexScheme):
            for p in phrases:
                ids = np.asarray(vocab.indices(p), dtype=np.int64)
                sym = scheme.encode_batch(ids)
                noise = rng.normal(size=sym.shape).astype(np.float32)
                mapped, _ = scheme.decode_batch(sym + sigma * noise)
                decoded_phrases.append(" ".join(vocab.words[j] for j in mapped))
        elif isinstance(scheme, ASCIIUncodedScheme):
            for p in phrases:
                words = [vocab.words[i] for i in vocab.indices(p)]
                toks = []
                for w in words:
                    sym = scheme.encode_word(w)
                    noise = rng.normal(size=sym.shape).astype(np.float32)
                    toks.append(scheme.decode_word(sym + sigma * noise))
                decoded_phrases.append(" ".join(toks))
        else:  # pragma: no cover
            raise TypeError(f"Unknown scheme type: {type(scheme)}")
        out[key] = decoded_phrases
    return out
