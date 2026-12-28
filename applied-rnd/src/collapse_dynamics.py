"""Phase 6 Hypothesis C: c_byte -> c_gate -> c_bit collapse dynamics."""
from __future__ import annotations

import itertools
from typing import Sequence

import numpy as np

from .channel_sim import snr_to_sigma
from .common import tokenize_words
from .ood_corpus import OOD_PHRASES
from .semantic_receiver import soft_beam_decode_with_trace


def build_prose_sentences(
    vocab,
    n_sentences: int = 12,
    *,
    min_words: int = 10,
    max_words: int = 15,
) -> list[str]:
    """Construct 10-15 word general-prose sentences from Phase 2 vocabulary."""
    chunks = []
    for phrase in OOD_PHRASES:
        words = tokenize_words(phrase)
        if all(w in vocab.word_to_index for w in words):
            chunks.append(words)
    candidates: list[str] = []
    for a, b in itertools.combinations(range(len(chunks)), 2):
        words = chunks[a] + chunks[b]
        if min_words <= len(words) <= max_words:
            candidates.append(" ".join(words))
        if len(candidates) >= 3 * n_sentences:
            break
    if len(candidates) < n_sentences:
        # allow repeated phrase pairs if needed
        for a in range(len(chunks)):
            for b in range(len(chunks)):
                if a == b:
                    continue
                words = chunks[a] + chunks[b]
                if min_words <= len(words) <= max_words:
                    sentence = " ".join(words)
                    if sentence not in candidates:
                        candidates.append(sentence)
                if len(candidates) >= n_sentences:
                    break
            if len(candidates) >= n_sentences:
                break
    rng = np.random.default_rng(42)
    # deduplicate while preserving deterministic shuffled diversity
    unique = list(dict.fromkeys(candidates))
    rng.shuffle(unique)
    return unique[:n_sentences]


def build_semantic_attractors(
    positions: np.ndarray,
    n_clusters: int = 20,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """K-means clustering of S^d positions into semantic attractors."""
    from sklearn.cluster import KMeans

    p = np.asarray(positions, dtype=np.float64)
    p = p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-12)
    k = min(int(n_clusters), p.shape[0])
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels = km.fit_predict(p)
    return labels.astype(np.int64), km.cluster_centers_


def residence_run_lengths(
    decoded_sequences: Sequence[Sequence[int]],
    attractor_labels: np.ndarray,
) -> list[int]:
    """Lengths of consecutive runs where the top beam stays in one attractor."""
    lengths: list[int] = []
    for seq in decoded_sequences:
        att = [int(attractor_labels[int(w)]) for w in seq]
        if not att:
            continue
        run = 1
        for prev, cur in zip(att[:-1], att[1:]):
            if cur == prev:
                run += 1
            else:
                lengths.append(run)
                run = 1
        lengths.append(run)
    return lengths


def attractor_span_lengths(
    decoded_sequences: Sequence[Sequence[int]],
    attractor_labels: np.ndarray,
) -> list[int]:
    """Stay-or-return residence spans for each attractor occurring per sentence.

    For an attractor first seen at position t0 and last seen at t1 (including
    intervening returns), residence span = t1 - t0 + 1.  This generalizes
    consecutive run length to episodes where the beam leaves and returns.
    """
    lengths: list[int] = []
    for seq in decoded_sequences:
        att = [int(attractor_labels[int(w)]) for w in seq]
        if not att:
            continue
        pos: dict[int, list[int]] = {}
        for t, a in enumerate(att):
            pos.setdefault(a, []).append(t)
        for _a, ts in pos.items():
            lengths.append(int(ts[-1] - ts[0] + 1))
    return lengths


def fit_residence_tail(lengths: Sequence[int]) -> dict:
    """Fit power-law vs exponential CCDF on residence-time samples."""
    arr = np.asarray(list(lengths), dtype=np.float64)
    if arr.size == 0:
        return {"n_obs": 0, "power_law": {}, "exponential": {}}
    uniq = np.unique(arr)
    ccdf = np.asarray([np.mean(arr >= l) for l in uniq], dtype=np.float64)
    mask = ccdf > 0
    x = uniq[mask]
    y = ccdf[mask]
    out: dict = {
        "n_obs": int(arr.size),
        "mean": float(np.mean(arr)),
        "max": float(np.max(arr)),
        "cv": float(np.std(arr) / max(np.mean(arr), 1e-12)),
        "unique_lengths": [int(v) for v in uniq.tolist()],
        "ccdf": [float(v) for v in ccdf.tolist()],
    }
    if len(x) >= 3:
        # Power-law survival: log P(L>=l) = c - beta * log(l)
        logx = np.log(x)
        logy = np.log(y)
        coef = np.polyfit(logx, logy, 1)
        beta = float(-coef[0])
        pred_p = coef[0] * logx + coef[1]
        r2_p = 1.0 - float(np.sum((logy - pred_p) ** 2)) / max(
            float(np.sum((logy - np.mean(logy)) ** 2)), 1e-30
        )
        out["power_law"] = {
            "ccdf_exponent_beta": beta,
            "pdf_tail_alpha": 1.0 + beta,
            "intercept": float(coef[1]),
            "r2_log_ccdf": float(r2_p),
        }
        # Exponential survival: ln P(L>=l) = c - lambda * l
        coef_e = np.polyfit(x, np.log(y), 1)
        lam = float(-coef_e[0])
        pred_e = coef_e[0] * x + coef_e[1]
        r2_e = 1.0 - float(np.sum((np.log(y) - pred_e) ** 2)) / max(
            float(np.sum((np.log(y) - np.mean(np.log(y))) ** 2)), 1e-30
        )
        out["exponential"] = {
            "decay_lambda": lam,
            "tau": float(1.0 / lam) if lam > 0 else None,
            "intercept": float(coef_e[1]),
            "r2_semilog_ccdf": float(r2_e),
        }
        out["preferred_tail"] = (
            "power_law" if r2_p > r2_e else "exponential"
        )
    else:
        out["power_law"] = {"r2_log_ccdf": None}
        out["exponential"] = {"r2_semilog_ccdf": None}
        out["preferred_tail"] = "insufficient_points"
    return out


def run_collapse_experiment(
    vocab,
    codebook: np.ndarray,
    lm_scorer,
    sentences: Sequence[str] | None = None,
    *,
    snrs: Sequence[float] = (4.0, 6.0, 8.0),
    n_attractors: int = 20,
    lm_weight: float = 0.5,
    beam_width: int = 8,
    top_k: int = 15,
    seed: int = 99,
) -> dict:
    """Decode prose sentences with c_byte/c_gate traces and residence times."""
    if sentences is None:
        sentences = build_prose_sentences(vocab)
    cb = np.asarray(codebook, dtype=np.float64)
    attractor_labels, _centers = build_semantic_attractors(
        cb, n_clusters=n_attractors, seed=0
    )
    per_snr: dict[str, dict] = {}
    pooled_residences: list[int] = []
    for snr in snrs:
        sigma = float(snr_to_sigma(snr))
        traces: list[list[dict]] = []
        decoded_sequences: list[np.ndarray] = []
        for si, sentence in enumerate(sentences):
            ids = np.asarray(vocab.indices(sentence), dtype=np.int64)
            T = len(ids)
            rng = np.random.default_rng(seed + int(snr) * 1000 + si)
            y = cb[ids] + sigma * rng.normal(size=cb[ids].shape)
            dec, trace = soft_beam_decode_with_trace(
                y,
                cb,
                lm_scorer,
                sigma,
                lm_weight=lm_weight,
                beam_width=beam_width,
                top_k=top_k,
            )
            traces.append(trace)
            decoded_sequences.append(dec)
        max_len = max(len(tr) for tr in traces)
        def by_pos(key, scale=1.0):
            vals = []
            for t in range(max_len):
                obs = [tr[t][key] for tr in traces if t < len(tr)]
                vals.append(float(scale * np.mean(obs)) if obs else None)
            return vals
        mean_h_byte = float(
            np.mean([step["h_byte"] for tr in traces for step in tr])
        )
        mean_h_gate = float(
            np.mean([step["h_gate"] for tr in traces for step in tr])
        )
        mean_top1_gate = float(
            np.mean([step["top1_gate"] for tr in traces for step in tr])
        )
        mean_eff_gate = float(
            np.mean([step["eff_k_gate"] for tr in traces for step in tr])
        )
        gate_below = float(
            np.mean(
                [step["h_gate"] <= step["h_byte"] + 1e-12 for tr in traces for step in tr]
            )
        )
        run_lengths = residence_run_lengths(decoded_sequences, attractor_labels)
        residences = attractor_span_lengths(decoded_sequences, attractor_labels)
        pooled_residences.extend(residences)
        per_snr[str(int(snr))] = {
            "entropy_byte_by_pos": by_pos("h_byte"),
            "entropy_gate_by_pos": by_pos("h_gate"),
            "top1_byte_by_pos": by_pos("top1_byte"),
            "top1_gate_by_pos": by_pos("top1_gate"),
            "eff_k_byte_by_pos": by_pos("eff_k_byte"),
            "eff_k_gate_by_pos": by_pos("eff_k_gate"),
            "mean_entropy_byte": mean_h_byte,
            "mean_entropy_gate": mean_h_gate,
            "entropy_reduction_bits": mean_h_byte - mean_h_gate,
            "mean_eff_candidates_gate": mean_eff_gate,
            "mean_top1_gate": mean_top1_gate,
            "fraction_gate_below_byte": gate_below,
            "residences": [int(x) for x in residences],
            "run_lengths": [int(x) for x in run_lengths],
            "mean_run_length": float(np.mean(run_lengths)) if run_lengths else 0.0,
            "tail_fit": fit_residence_tail(residences),
        }
    pooled_fit = fit_residence_tail(pooled_residences)
    return {
        "sentences": list(sentences),
        "n_attractors": int(n_attractors),
        "attractor_counts": [int((attractor_labels == i).sum()) for i in range(int(attractor_labels.max()) + 1)],
        "per_snr": per_snr,
        "pooled_residences": [int(x) for x in pooled_residences],
        "pooled_tail_fit": pooled_fit,
    }


__all__ = [
    "attractor_span_lengths",
    "build_prose_sentences",
    "build_semantic_attractors",
    "fit_residence_tail",
    "residence_run_lengths",
    "run_collapse_experiment",
]
