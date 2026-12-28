"""Follow-up experiments after the IEEE Communications Letters submission.

Four experiments:
  E1. Full end-to-end soft-beam receiver at N=50,000 (with N=2k/10k scaling
      references), using Phase-6 critical dimensions and the augmented nested
      emergency+frequency vocabulary.
  E2. Matched-bandwidth LDPC/Polar strong-FEC baselines (pure NumPy).
  E3. Compact on-device neural LM (float32 and int8-quantized) vs fallback
      trigram LM in the soft beam receiver, with lambda calibration and latency.
  E4. SDR-style baseband waveform + RF-impairment loopback validation
      (explicitly software loopback: no physical SDR attached in this environment).
"""
from __future__ import annotations

import json
import math
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .antonym_lexicon import build_antonym_map, pair_indices
from .bit_decoders import bit_decode_word_psk
from .ldpc_polar import (
    build_ldpc16_psk_codebook,
    build_ldpc20_psk_codebook,
    build_ldpc24_psk_codebook,
    build_polar16_psk_codebook,
)
from .channel_sim import snr_to_sigma
from .common import ROOT, jsonable, normalize_rows, tokenize_words
from .compact_neural_lm import CompactNeuralLM, load_prose_text
from .constellations_v2 import critical_mask_for_vocab
from .emergency_corpus import (
    CATEGORY_PROTOTYPE_PHRASES,
    PHRASE_BANK,
)
from .fading_channel import rayleigh_gains
from .intent_eval import build_category_centroids, classify_word_ids
from .ldpc_polar import (
    build_bch16_nd_codebook,
    build_ldpc16_codebook,
    build_ldpc20_codebook,
    build_ldpc24_codebook,
    build_polar16_codebook,
    build_rs53_nd_codebook,
    fec_metadata_ldpc_polar,
)
from .lm_scorer import BaseLMScorer, FallbackNgramLM
from .ood_corpus import (
    ADVERSARIAL_PHRASES,
    ADVERSARIAL_SPECS,
    OOD_PHRASES,
)
from .polarity_metrics import (
    antonym_flip_counts,
    build_polarity_sign_map,
    refined_polarity_preservation_counts,
)
from .rf_loopback import evaluate_rf_loopback
from .scalable_constellations import (
    build_attraction_csr,
    build_semantic_knn,
    optimize_scalable_sphere,
    pca_semantic_matrix,
    scaled_geometry_metrics,
)
from .scaling_laws import load_master_assets
from .semantic_receiver import (
    DEFAULT_BEAM_WIDTH,
    DEFAULT_TOP_K,
    soft_beam_decode_phrase,
)
from .vocab_embeddings import load_phase2_vocab

OUT_DIR = ROOT / "results_post_letters"
CACHE_DIR = OUT_DIR / "cache"
LETTERS_LAMBDA = 0.5
SNRS = np.arange(2.0, 12.1, 2.0, dtype=np.float64)


@dataclass
class VocabView:
    words: list[str]
    matrix: np.ndarray
    word_to_index: dict[str, int]
    categories: dict[str, list[str]]
    phrases: list[str]
    embedding_name: str = "phase6-centered-gloo50-subset"

    @property
    def size(self) -> int:
        return len(self.words)

    @property
    def dim(self) -> int:
        return int(self.matrix.shape[1])

    def index(self, word: str) -> int | None:
        return self.word_to_index.get(word.lower())

    def indices(self, phrase: str) -> list[int]:
        out = []
        for tok in tokenize_words(phrase):
            idx = self.index(tok)
            if idx is None:
                raise KeyError(f"Word {tok!r} not in vocabulary")
            out.append(idx)
        return out

    def mean_embedding(self, ids: Iterable[int]) -> np.ndarray:
        rows = self.matrix[np.asarray(list(ids), dtype=np.int64)]
        mean = rows.mean(axis=0)
        return mean / max(float(np.linalg.norm(mean)), 1e-12)


def _phrase_mean(vocab, ids: np.ndarray) -> np.ndarray:
    m = vocab.matrix[ids].mean(axis=0)
    n = float(np.linalg.norm(m))
    return m / max(n, 1e-12)


# ---------------------------------------------------------------------------
# Experiment 1: full end-to-end receiver at N=50k
# ---------------------------------------------------------------------------
EXP1_NS = [2000, 10000, 50000]
EXP1_DIMS = {2000: 15, 10000: 15, 50000: 31}


def build_nested_vocab(n: int, master: dict, phase2) -> VocabView:
    """Phase-2 emergency vocabulary + top master words up to size n.

    This keeps all held-out/adversarial/OOD phrase words present at every N
    while using the same centered GloVe-50 embedding space for scaling.
    """
    n = int(n)
    base_words = list(phase2.words)
    if len(base_words) > n:
        words = base_words[:n]
    else:
        master_words = list(master["words"])
        base_set = set(base_words)
        extra = [w for w in master_words if w not in base_set][: n - len(base_words)]
        words = base_words + extra
    if len(words) != n:
        raise RuntimeError(f"Could not build nested vocab of size {n} (got {len(words)})")

    master_w2i = {w: i for i, w in enumerate(master["words"])}
    master_matrix = master["matrix"].astype(np.float32)
    rows = []
    for w in words:
        j = master_w2i.get(w)
        if j is not None:
            rows.append(master_matrix[j])
        else:
            j2 = phase2.index(w)
            if j2 is None:
                raise KeyError(w)
            rows.append(phase2.matrix[j2].astype(np.float32))
    matrix = normalize_rows(np.asarray(rows, dtype=np.float32))
    return VocabView(
        words=words,
        matrix=matrix,
        word_to_index={w: i for i, w in enumerate(words)},
        categories={k: list(v) for k, v in phase2.categories.items()},
        phrases=list(phase2.phrases),
    )


def _get_or_build_exp1_positions(
    vocab: VocabView,
    n: int,
    d: int,
    *,
    pair_idx: np.ndarray,
    crit_mask: np.ndarray,
) -> tuple[np.ndarray, dict]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"exp1_N{n}_S{d}.npz"
    if cache_path.exists():
        z = np.load(cache_path, allow_pickle=True)
        pos = z["positions"].astype(np.float64)
        info = json.loads(str(z["meta"]))
        info["from_cache"] = True
        return pos, info

    t0 = time.perf_counter()
    emb = vocab.matrix
    nbr_idx, nbr_w = build_semantic_knn(emb, top_k=8, pair_indices=pair_idx)
    w_attr = build_attraction_csr(nbr_idx, nbr_w)
    target_cols = max(32, d + 1)
    pca_init = pca_semantic_matrix(emb, min(target_cols, emb.shape[1]))
    if pca_init.shape[1] < d + 1:
        pad = np.zeros((pca_init.shape[0], d + 1 - pca_init.shape[1]), dtype=np.float32)
        pca_init = np.concatenate([pca_init, pad], axis=1)
    res = optimize_scalable_sphere(
        emb,
        d,
        attraction_csr=w_attr,
        pair_indices=pair_idx,
        critical_mask=crit_mask,
        init=pca_init,
        seed=2,
    )
    opt_s = time.perf_counter() - t0
    pos = np.asarray(res["positions"], dtype=np.float64)
    info = {
        "n": int(n),
        "sphere_dim": int(d),
        "real_dim": int(d + 1),
        "optimize_seconds": float(opt_s),
        "steps": int(res["steps"]),
        "batch_size": int(res["batch_size"]),
        "n_neg": int(res["n_neg"]),
        "energy_norm_mean": float(res["energy_norm_mean"]),
        "attraction_csr_nnz": int(w_attr.nnz),
        "attraction_csr_memory_mb": float(
            (w_attr.data.nbytes + w_attr.indices.nbytes + w_attr.indptr.nbytes) / 1e6
        ),
        "codebook_float32_mb": float(pos.astype(np.float32).nbytes / 1e6),
        "from_cache": False,
    }
    np.savez_compressed(
        cache_path,
        positions=pos.astype(np.float32),
        meta=json.dumps(info),
    )
    return pos, info


def _score_in_domain_decoded(
    decoded: list[np.ndarray],
    ids_list: list[np.ndarray],
    vocab: VocabView,
    orig_means: np.ndarray,
    categories: list[str],
    intent_names: list[str],
    intent_centroids: np.ndarray,
) -> dict:
    hits = total = 0
    word_cos = phrase_cos = 0.0
    intent_hits = 0
    n_phr = 0
    for pi, dec_ids in enumerate(decoded):
        ids = ids_list[pi]
        dec = np.asarray(dec_ids, dtype=np.int64)
        hits += int(np.sum(dec == ids))
        total += len(ids)
        word_cos += float(np.sum(vocab.matrix[ids] * vocab.matrix[dec]))
        dm = vocab.matrix[dec].mean(axis=0)
        dn = float(np.linalg.norm(dm))
        phrase_cos += float(orig_means[pi] @ (dm / max(dn, 1e-12)))
        pred, _ = classify_word_ids(dec, vocab, intent_names, intent_centroids)
        intent_hits += int(pred == categories[pi])
        n_phr += 1
    return {
        "exact": hits / max(1, total),
        "semantic_cosine": word_cos / max(1, total),
        "phrase_cosine": phrase_cos / max(1, n_phr),
        "intent_accuracy": intent_hits / max(1, n_phr),
    }


def _score_adversarial_decoded(
    decoded: list[np.ndarray],
    ids_list: list[np.ndarray],
    specs: list[dict],
    vocab: VocabView,
    amap: dict,
    signs: dict,
    orig_means: np.ndarray,
) -> dict:
    flips = bearing = pol_hits = pol_total = 0
    phrase_cos = 0.0
    exact = total = 0
    for pi, dec_ids in enumerate(decoded):
        ids = ids_list[pi]
        dec = np.asarray(dec_ids, dtype=np.int64)
        f, b = antonym_flip_counts(ids, dec, vocab, amap, signs)
        flips += f
        bearing += b
        h, t = refined_polarity_preservation_counts(
            dec, vocab, specs[pi], amap
        )
        pol_hits += h
        pol_total += t
        dm = vocab.matrix[dec].mean(axis=0)
        dn = float(np.linalg.norm(dm))
        phrase_cos += float(orig_means[pi] @ (dm / max(dn, 1e-12)))
        exact += int(np.sum(dec == ids))
        total += len(ids)
    return {
        "antonym_flip_rate": flips / max(1, bearing),
        "polarity_preservation": pol_hits / max(1, pol_total),
        "phrase_cosine": phrase_cos / max(1, len(decoded)),
        "exact": exact / max(1, total),
    }


def run_exp1_full_scale_receiver(*, trials: int = 3) -> dict:
    print("[E1] loading master/phase2 vocabularies ...", file=sys.stderr, flush=True)
    master = load_master_assets()
    phase2 = load_phase2_vocab()
    results = []
    for n in EXP1_NS:
        d = EXP1_DIMS[n]
        tN = time.time()
        print(f"[E1] building N={n:,} S^{d} constellation ...", file=sys.stderr, flush=True)
        vocab = build_nested_vocab(n, master, phase2)
        # Verify critical corpora are fully present.
        for p in [p for p, _ in PHRASE_BANK] + list(ADVERSARIAL_PHRASES) + list(OOD_PHRASES):
            _ = vocab.indices(p)
        pairs = pair_indices(vocab)
        crit_mask = critical_mask_for_vocab(vocab.words)
        pos, opt_info = _get_or_build_exp1_positions(
            vocab, n, d, pair_idx=pairs, crit_mask=crit_mask
        )
        geom = scaled_geometry_metrics(
            pos,
            vocab.matrix,
            pairs,
            k=6,
            query_size=400 if n >= 10000 else 600,
            seed=7,
        )
        lm = FallbackNgramLM(vocab.words)
        intent_names, intent_centroids = build_category_centroids(vocab)
        in_phrases = [p for p, _ in PHRASE_BANK]
        in_cats = [c for _, c in PHRASE_BANK]
        in_ids = [np.asarray(vocab.indices(p), dtype=np.int64) for p in in_phrases]
        in_means = np.vstack([_phrase_mean(vocab, ids) for ids in in_ids])
        adv_ids = [np.asarray(vocab.indices(p), dtype=np.int64) for p in ADVERSARIAL_PHRASES]
        adv_means = np.vstack([_phrase_mean(vocab, ids) for ids in adv_ids])
        ood_ids = [np.asarray(vocab.indices(p), dtype=np.int64) for p in OOD_PHRASES]
        ood_means = np.vstack([_phrase_mean(vocab, ids) for ids in ood_ids])
        amap = build_antonym_map(vocab)
        signs = build_polarity_sign_map(vocab)
        real_dim = pos.shape[1]
        print(
            f"[E1] N={n:,} S^{d} ready (real dim={real_dim}, LM={lm.backend_name}); "
            f"opt {opt_info['optimize_seconds']:.1f}s",
            file=sys.stderr,
            flush=True,
        )

        awgn_rows = []
        for si, snr in enumerate(SNRS):
            sigma = float(snr_to_sigma(float(snr)))
            # In-domain
            in_dec = []
            lat_ms = []
            for trial in range(trials):
                for pi, ids in enumerate(in_ids):
                    rng = np.random.default_rng(
                        810_000 + si * 1000 + trial * 10000 + pi
                    )
                    y = pos[ids] + sigma * rng.normal(size=pos[ids].shape)
                    t0 = time.perf_counter()
                    dec = soft_beam_decode_phrase(
                        y,
                        pos,
                        lm,
                        sigma,
                        lm_weight=LETTERS_LAMBDA,
                        beam_width=DEFAULT_BEAM_WIDTH,
                        top_k=DEFAULT_TOP_K,
                    )
                    lat_ms.append((time.perf_counter() - t0) * 1000.0)
                    in_dec.append(dec)
            # Adversarial
            adv_dec = []
            for trial in range(trials):
                for pi, ids in enumerate(adv_ids):
                    rng = np.random.default_rng(
                        910_000 + si * 1000 + trial * 10000 + pi
                    )
                    y = pos[ids] + sigma * rng.normal(size=pos[ids].shape)
                    dec = soft_beam_decode_phrase(
                        y,
                        pos,
                        lm,
                        sigma,
                        lm_weight=LETTERS_LAMBDA,
                        beam_width=DEFAULT_BEAM_WIDTH,
                        top_k=DEFAULT_TOP_K,
                    )
                    adv_dec.append(dec)
            # Re-score trial-wise using the same flattened lists
            in_ids_rep = [ids for _ in range(trials) for ids in in_ids]
            cats_rep = [c for _ in range(trials) for c in in_cats]
            means_rep = np.vstack([in_means for _ in range(trials)])
            m_in = _score_in_domain_decoded(
                in_dec, in_ids_rep, vocab, means_rep, cats_rep,
                intent_names, intent_centroids,
            )
            adv_ids_rep = [ids for _ in range(trials) for ids in adv_ids]
            specs_rep = [spec for _ in range(trials) for spec in ADVERSARIAL_SPECS]
            adv_means_rep = np.vstack([adv_means for _ in range(trials)])
            m_adv = _score_adversarial_decoded(
                adv_dec, adv_ids_rep, specs_rep, vocab, amap, signs, adv_means_rep
            )
            lat = np.asarray(lat_ms, dtype=np.float64)
            awgn_rows.append(
                {
                    "snr_db": float(snr),
                    "in_domain": m_in,
                    "adversarial": m_adv,
                    "decode_mean_ms": float(np.mean(lat)),
                    "decode_median_ms": float(np.median(lat)),
                    "decode_p95_ms": float(np.percentile(lat, 95)),
                }
            )
            print(
                f"[E1] N={n:,} {snr:.0f} dB intent={100*m_in['intent_accuracy']:.1f}% "
                f"exact={100*m_in['exact']:.1f}% phrase_cos={m_in['phrase_cosine']:.3f} "
                f"flip={100*m_adv['antonym_flip_rate']:.2f}%",
                file=sys.stderr,
                flush=True,
            )

        # Rayleigh / burst at 6 dB
        fading_rows = {}
        sigma6 = float(snr_to_sigma(6.0))
        for label, burst in (("rayleigh_6dB", False), ("burst_6dB", True)):
            in_dec = []
            for trial in range(trials):
                for pi, ids in enumerate(in_ids):
                    rng = np.random.default_rng(
                        (970_000 if burst else 950_000)
                        + trial * 10000 + pi
                    )
                    h = rayleigh_gains(len(ids), rng, burst=burst, burst_db=-15.0)
                    y = h[:, None] * pos[ids] + sigma6 * rng.normal(size=pos[ids].shape)
                    dec = soft_beam_decode_phrase(
                        y,
                        pos,
                        lm,
                        sigma6,
                        lm_weight=LETTERS_LAMBDA,
                        beam_width=DEFAULT_BEAM_WIDTH,
                        top_k=DEFAULT_TOP_K,
                        fading_gains=h,
                    )
                    in_dec.append(dec)
            in_ids_rep = [ids for _ in range(trials) for ids in in_ids]
            cats_rep = [c for _ in range(trials) for c in in_cats]
            means_rep = np.vstack([in_means for _ in range(trials)])
            fading_rows[label] = _score_in_domain_decoded(
                in_dec, in_ids_rep, vocab, means_rep, cats_rep,
                intent_names, intent_centroids,
            )

        # OOD phrase cosine at 6 dB (1 trial for speed)
        ood_dec = []
        for pi, ids in enumerate(ood_ids):
            rng = np.random.default_rng(990_000 + pi)
            y = pos[ids] + sigma6 * rng.normal(size=pos[ids].shape)
            dec = soft_beam_decode_phrase(
                y, pos, lm, sigma6,
                lm_weight=LETTERS_LAMBDA,
                beam_width=DEFAULT_BEAM_WIDTH,
                top_k=DEFAULT_TOP_K,
            )
            ood_dec.append(dec)
        m_ood = _score_in_domain_decoded(
            ood_dec, ood_ids, vocab, ood_means, ["OOD"] * len(ood_ids),
            intent_names, intent_centroids,
        )

        bits_word = math.log2(n)
        complex_uses = real_dim / 2.0
        results.append(
            {
                "N": int(n),
                "sphere_dim": int(d),
                "real_dim": int(real_dim),
                "complex_channel_uses": float(complex_uses),
                "bits_per_word_log2N": float(bits_word),
                "effective_bpcu": float(bits_word / complex_uses),
                "optimization": opt_info,
                "geometry": geom,
                "lm_backend": lm.backend_name,
                "awgn": awgn_rows,
                "fading": fading_rows,
                "ood_phrase_cosine_6dB": m_ood["phrase_cosine"],
                "runtime_s": float(time.time() - tN),
            }
        )
        print(f"[E1] N={n:,} finished in {time.time()-tN:.1f}s", file=sys.stderr, flush=True)
    return {"experiment": "E1_full_scale_receiver", "trials": int(trials), "results": results}


# ---------------------------------------------------------------------------
# Experiment 2: matched-bandwidth LDPC/Polar strong FEC baseline
# ---------------------------------------------------------------------------
EXP2_SCHEMES = [
    "s7_antonym",
    "bch16",
    "rs53",
    "ldpc16",
    "ldpc20",
    "ldpc24",
    "polar16",
]
EXP2_LABELS = {
    "s7_antonym": "S7_antonym + Soft LM (proposed, 8 dims / 4 IQ)",
    "bch16": "BCH [16,11,4] + 16-QAM (collision-free I/Q) + Soft LM",
    "rs53": "RS(5,3) GF(16) + 32-QAM (collision-free I/Q) + Soft LM",
    "ldpc16": "LDPC [16,11] + 16-QAM + Soft LM",
    "ldpc20": "LDPC [20,11] + 32-QAM + Soft LM",
    "ldpc24": "LDPC [24,11] + 64-QAM + Soft LM",
    "polar16": "Polar [16,11] + 16-QAM + Soft LM",
}


def _exp2_codebooks(assets: dict) -> dict[str, np.ndarray]:
    v = assets["vocab"].size
    return {
        "s7_antonym": assets["codebooks"]["antonym"].astype(np.float64),
        "bch16": build_bch16_nd_codebook(v).astype(np.float64),
        "rs53": build_rs53_nd_codebook(v).astype(np.float64),
        "ldpc16": build_ldpc16_codebook(v).astype(np.float64),
        "ldpc20": build_ldpc20_codebook(v).astype(np.float64),
        "ldpc24": build_ldpc24_codebook(v).astype(np.float64),
        "polar16": build_polar16_codebook(v).astype(np.float64),
    }


def _exp2_phrase_metrics(
    dec_ids, ids, orig_mean, cat, vocab, intent_names, intent_centroids
) -> dict:
    from .intent_eval import classify_word_ids

    dec = np.asarray(dec_ids, dtype=np.int64)
    ids = np.asarray(ids, dtype=np.int64)
    hits = int(np.sum(dec == ids))
    wc = float(np.mean(np.sum(vocab.matrix[ids] * vocab.matrix[dec], axis=1)))
    dm = vocab.matrix[dec].mean(axis=0)
    dn = float(np.linalg.norm(dm))
    pc = float(orig_mean @ (dm / max(dn, 1e-12)))
    pred, _ = classify_word_ids(dec, vocab, intent_names, intent_centroids)
    return {
        "exact": hits / max(1, len(ids)),
        "semantic_cosine": wc,
        "phrase_cosine": pc,
        "intent_accuracy": float(pred == cat),
    }


def _cluster_bootstrap_mean_ci(
    arr: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, list[float]]:
    """95% bootstrap CI resampling phrases (columns), retaining all trials."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        a = a[None, :]
    trials, n_phr = a.shape
    mean = float(np.mean(a))
    if n_phr <= 1:
        return mean, [mean, mean]
    rng = np.random.default_rng(seed)
    boots = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        idx = rng.integers(0, n_phr, size=n_phr)
        boots[b] = float(np.mean(a[:, idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mean, [float(lo), float(hi)]


def _summarize_exp2_metric_arrays(
    arrays: dict,
    *,
    n_boot: int,
    seed: int,
) -> dict:
    keys = ("exact", "semantic_cosine", "phrase_cosine", "intent_accuracy")
    out = {}
    for key in keys:
        mean, ci = _cluster_bootstrap_mean_ci(arrays[key], n_boot=n_boot, seed=seed)
        out[key] = mean
        out.setdefault("ci", {})[key] = ci
    return out


def _exp2_decode_scheme_block(
    assets: dict,
    cbs: dict,
    schemes: Sequence[str],
    *,
    snrs: Sequence[float],
    trials: int,
    n_boot: int,
    seed_base: int,
    include_adv_like: bool = False,
) -> dict:
    vocab = assets["vocab"]
    lm = assets["lm"]
    ds = assets["in_domain"]
    names = assets["intent_names"]
    centroids = assets["intent_centroids"]
    result = {}
    for scheme in schemes:
        result[scheme] = {"rows": [], "arrays": {}}
    for si, snr in enumerate(snrs):
        sigma = float(snr_to_sigma(float(snr)))
        arrays = {
            s: {
                k: np.zeros((trials, len(ds["ids"])), dtype=np.float64)
                for k in ("exact", "semantic_cosine", "phrase_cosine", "intent_accuracy")
            }
            for s in schemes
        }
        for trial in range(trials):
            for pi, ids in enumerate(ds["ids"]):
                ids_arr = np.asarray(ids, dtype=np.int64)
                rng = np.random.default_rng(
                    seed_base + si * 1000 + trial * 10000 + pi
                )
                noise = rng.normal(size=(len(ids_arr), 8))
                for scheme in schemes:
                    y = cbs[scheme][ids_arr] + sigma * noise
                    dec = soft_beam_decode_phrase(
                        y, cbs[scheme], lm, sigma,
                        lm_weight=LETTERS_LAMBDA,
                        beam_width=DEFAULT_BEAM_WIDTH,
                        top_k=DEFAULT_TOP_K,
                    )
                    m = _exp2_phrase_metrics(
                        dec, ids_arr, ds["orig_means"][pi], ds["categories"][pi],
                        vocab, names, centroids,
                    )
                    for k, v in m.items():
                        arrays[scheme][k][trial, pi] = v
        s7_arrays = arrays["s7_antonym"] if "s7_antonym" in arrays else None
        for scheme in schemes:
            row = {"snr_db": float(snr)}
            summary = _summarize_exp2_metric_arrays(
                arrays[scheme], n_boot=n_boot, seed=1000 + si
            )
            row.update(summary)
            if s7_arrays is not None and scheme != "s7_antonym":
                paired = {}
                for k in ("exact", "semantic_cosine", "phrase_cosine", "intent_accuracy"):
                    diff = s7_arrays[k] - arrays[scheme][k]
                    dm, dci = _cluster_bootstrap_mean_ci(
                        diff, n_boot=n_boot, seed=2000 + si
                    )
                    paired[k] = {"mean": dm, "ci": dci}
                row["paired_s7_minus_scheme"] = paired
            result[scheme]["rows"].append(row)
            result[scheme]["arrays"][str(snr)] = {
                k: v.tolist() for k, v in arrays[scheme].items()
            }
    return result


def _exp2_bit_level(assets: dict, *, trials: int = 5) -> dict:
    vocab = assets["vocab"]
    ds = assets["in_domain"]
    sizes = vocab.size
    psk_cbs = {
        "ldpc16_psk": build_ldpc16_psk_codebook(sizes).astype(np.float64),
        "ldpc20_psk": build_ldpc20_psk_codebook(sizes).astype(np.float64),
        "ldpc24_psk": build_ldpc24_psk_codebook(sizes).astype(np.float64),
        "polar16_psk": build_polar16_psk_codebook(sizes).astype(np.float64),
    }
    key_map = {
        "ldpc16_psk": "ldpc16",
        "ldpc20_psk": "ldpc20",
        "ldpc24_psk": "ldpc24",
        "polar16_psk": "polar16",
    }
    names = assets["intent_names"]
    centroids = assets["intent_centroids"]
    rows = []
    for si, snr in enumerate(SNRS):
        sigma = float(snr_to_sigma(float(snr)))
        arrays = {
            s: {
                k: np.zeros((trials, len(ds["ids"])), dtype=np.float64)
                for k in ("exact", "semantic_cosine", "phrase_cosine", "intent_accuracy", "invalid_rate")
            }
            for s in psk_cbs
        }
        for trial in range(trials):
            for pi, ids in enumerate(ds["ids"]):
                ids_arr = np.asarray(ids, dtype=np.int64)
                rng = np.random.default_rng(
                    745_000 + si * 1000 + trial * 10000 + pi
                )
                noise = rng.normal(size=(len(ids_arr), 8))
                for s, cb in psk_cbs.items():
                    y = cb[ids_arr] + sigma * noise
                    dec = []
                    inv = 0
                    for t in range(len(ids_arr)):
                        did, invalid = bit_decode_word_psk(y[t], sigma, key_map[s])
                        dec.append(did)
                        inv += int(invalid)
                    m = _exp2_phrase_metrics(
                        dec, ids_arr, ds["orig_means"][pi], ds["categories"][pi],
                        vocab, names, centroids,
                    )
                    for k in ("exact", "semantic_cosine", "phrase_cosine", "intent_accuracy"):
                        arrays[s][k][trial, pi] = m[k]
                    arrays[s]["invalid_rate"][trial, pi] = inv / max(1, len(ids_arr))
        for s in psk_cbs:
            out = {
                "snr_db": float(snr),
                "scheme": s,
                "decoder": "bit-level standard decoder (PSK soft demapper, no LM beam)",
                "exact": float(np.mean(arrays[s]["exact"])),
                "semantic_cosine": float(np.mean(arrays[s]["semantic_cosine"])),
                "phrase_cosine": float(np.mean(arrays[s]["phrase_cosine"])),
                "intent_accuracy": float(np.mean(arrays[s]["intent_accuracy"])),
                "invalid_index_rate": float(np.mean(arrays[s]["invalid_rate"])),
                "ci": {},
            }
            for k in ("exact", "semantic_cosine", "phrase_cosine", "intent_accuracy"):
                _, ci = _cluster_bootstrap_mean_ci(arrays[s][k])
                out["ci"][k] = ci
            rows.append(out)
    return {
        "trials": int(trials),
        "schemes": list(psk_cbs.keys()),
        "rows": rows,
        "note": (
            "Standard bit-level LDPC BP (min-sum) and Polar exact-SC marginal decoders "
            "on constant-modulus PSK codebooks (8 real dims / 4 IQ uses); no LM beam. "
            "Oracle codebook ML + Soft LM is the stronger digital upper baseline in the main table."
        ),
    }


def run_exp2_ldpc_polar(
    assets: dict, *, trials: int = 8, bit_level_trials: int = 5, n_boot: int = 2000
) -> dict:
    print("[E2] running matched LDPC/Polar + BCH/RS baselines ...", file=sys.stderr, flush=True)
    cbs = _exp2_codebooks(assets)
    vocab = assets["vocab"]
    lm = assets["lm"]
    ds = assets["in_domain"]
    meta = fec_metadata_ldpc_polar(vocab.size)
    known_dmin = {"bch16": 4, "rs53": 3}
    cb_checks = {}
    for key in ("bch16", "rs53", "ldpc16", "ldpc20", "ldpc24", "polar16"):
        cb = cbs[key]
        cb_checks[key] = {
            "shape": list(cb.shape),
            "max_norm_error": float(np.max(np.abs(np.linalg.norm(cb, axis=1) - 1.0))),
            "unique_rows": int(len(np.unique(cb, axis=0))),
            "dmin": meta[key]["dmin"] if key in meta else known_dmin.get(key),
        }

    main = _exp2_decode_scheme_block(
        assets, cbs, EXP2_SCHEMES,
        snrs=SNRS, trials=trials, n_boot=n_boot, seed_base=710_000,
    )
    awgn = {
        s: [
            {k: v for k, v in row.items() if k not in ("paired_s7_minus_scheme",)}
            | ({"paired_s7_minus_scheme": row["paired_s7_minus_scheme"]} if "paired_s7_minus_scheme" in row else {})
            for row in main[s]["rows"]
        ]
        for s in EXP2_SCHEMES
    }
    # Fading at 6 dB (same seed protocol, paired noise across schemes)
    fading = {}
    sigma6 = float(snr_to_sigma(6.0))
    for label, burst in (("rayleigh_6dB", False), ("burst_6dB", True)):
        arrays = {
            s: {
                k: np.zeros((trials, len(ds["ids"])), dtype=np.float64)
                for k in ("exact", "semantic_cosine", "phrase_cosine", "intent_accuracy")
            }
            for s in EXP2_SCHEMES
        }
        for trial in range(trials):
            for pi, ids in enumerate(ds["ids"]):
                ids_arr = np.asarray(ids, dtype=np.int64)
                rng = np.random.default_rng(
                    (730_000 if burst else 720_000) + trial * 10000 + pi
                )
                h = rayleigh_gains(len(ids_arr), rng, burst=burst, burst_db=-15.0)
                noise = rng.normal(size=(len(ids_arr), 8))
                for scheme in EXP2_SCHEMES:
                    y = h[:, None] * cbs[scheme][ids_arr] + sigma6 * noise
                    dec = soft_beam_decode_phrase(
                        y, cbs[scheme], lm, sigma6,
                        lm_weight=LETTERS_LAMBDA,
                        beam_width=DEFAULT_BEAM_WIDTH,
                        top_k=DEFAULT_TOP_K,
                        fading_gains=h,
                    )
                    m = _exp2_phrase_metrics(
                        dec, ids_arr, ds["orig_means"][pi], ds["categories"][pi],
                        vocab, assets["intent_names"], assets["intent_centroids"],
                    )
                    for k, v in m.items():
                        arrays[scheme][k][trial, pi] = v
        fading[label] = {}
        for scheme in EXP2_SCHEMES:
            row = _summarize_exp2_metric_arrays(
                arrays[scheme], n_boot=n_boot, seed=3000
            )
            fading[label][scheme] = row

    # Sensitivity: standard uniform QAM vs collision-free QAM, paired seeds.
    std_cbs = {
        "bch16_std": assets["codebooks"]["fec_bch16"].astype(np.float64),
        "rs53_std": assets["codebooks"]["fec_rs53"].astype(np.float64),
        "bch16_nd": cbs["bch16"],
        "rs53_nd": cbs["rs53"],
    }
    sens = _exp2_decode_scheme_block(
        assets, std_cbs, ["bch16_std", "rs53_std", "bch16_nd", "rs53_nd"],
        snrs=[6.0, 12.0], trials=trials, n_boot=n_boot, seed_base=760_000,
    )
    sensitivity = {
        "unique_rows": {
            "bch16_std": int(len(np.unique(std_cbs["bch16_std"], axis=0))),
            "rs53_std": int(len(np.unique(std_cbs["rs53_std"], axis=0))),
            "bch16_nd": int(len(np.unique(std_cbs["bch16_nd"], axis=0))),
            "rs53_nd": int(len(np.unique(std_cbs["rs53_nd"], axis=0))),
        },
        "rows": {
            s: [
                {k: v for k, v in row.items() if k != "paired_s7_minus_scheme"}
                for row in sens[s]["rows"]
            ]
            for s in sens
        },
    }

    # Standard bit-level decoders (PSK codebooks, no LM beam)
    bit_level = _exp2_bit_level(assets, trials=bit_level_trials)

    capacity = []
    for snr in SNRS:
        snr_lin = 10.0 ** (float(snr) / 10.0)
        cap_bits_word = 4.0 * math.log2(1.0 + snr_lin / 4.0)
        capacity.append(
            {
                "snr_db": float(snr),
                "capacity_bits_per_word": float(cap_bits_word),
                "capacity_bpcu": float(cap_bits_word / 4.0),
            }
        )

    idx = {float(s): i for i, s in enumerate(SNRS)}
    def _crossover(metric: str, scheme: str) -> float | None:
        n_snr = len(SNRS)
        for j, snr in enumerate(SNRS):
            if all(
                awgn[scheme][k][metric] >= awgn["s7_antonym"][k][metric]
                for k in range(j, n_snr)
            ):
                return float(snr)
        return None
    crossover = {
        s: {
            "intent_first_ge_s7": _crossover("intent_accuracy", s),
            "exact_first_ge_s7": _crossover("exact", s),
            "phrase_cosine_first_ge_s7": _crossover("phrase_cosine", s),
        }
        for s in EXP2_SCHEMES if s != "s7_antonym"
    }
    print("[E2] done", file=sys.stderr, flush=True)
    return {
        "experiment": "E2_matched_ldpc_polar_baseline",
        "trials": int(trials),
        "bootstrap": {"n_boot": int(n_boot), "cluster": "held-out phrases"},
        "schemes": EXP2_SCHEMES,
        "labels": EXP2_LABELS,
        "codebooks": cb_checks,
        "metadata": {
            "energy_convention": "Es=1 per word; SNR=Es/N0; sigma^2=N0/2=1/(2*SNR_lin); all 8 real dims / 4 IQ uses",
            "fec_baselines": {
                **assets_meta_fec(assets),
                **meta,
            },
            "capacity": capacity,
        },
        "awgn": awgn,
        "fading": fading,
        "crossover": crossover,
        "qam_sensitivity_paired": sensitivity,
        "bit_level_standard_decoders": bit_level,
    }


def assets_meta_fec(assets: dict) -> dict:
    from .letters_eval import fec_metadata

    return fec_metadata(assets["vocab"].size)


# ---------------------------------------------------------------------------
# Experiment 3: compact on-device neural LM
# ---------------------------------------------------------------------------
class InterpolatedLM(BaseLMScorer):
    """Linear log-prob interpolation of two LM scorers (for robustness check)."""
    backend_name = "interpolated_compact_neural_plus_ngram"

    def __init__(self, a: BaseLMScorer, b: BaseLMScorer, w_a: float = 0.5):
        super().__init__(a.words)
        self.a = a
        self.b = b
        self.w_a = float(w_a)
        self.backend_detail = f"{w_a:.2f}*{a.backend_name} + {1-w_a:.2f}*{b.backend_name}"

    def log_prob_next_ids(self, context_ids, candidate_ids):
        return self.w_a * self.a.log_prob_next_ids(context_ids, candidate_ids) + (
            1.0 - self.w_a
        ) * self.b.log_prob_next_ids(context_ids, candidate_ids)


def _eval_lm_on_phrases(
    vocab,
    lm: BaseLMScorer,
    codebook: np.ndarray,
    in_ids: list[np.ndarray],
    in_cats: list[str],
    in_means: np.ndarray,
    adv_ids: list[np.ndarray],
    adv_means: np.ndarray,
    adv_specs: list[dict],
    amap: dict,
    signs: dict,
    intent_names: list[str],
    intent_centroids: np.ndarray,
    *,
    snrs: Sequence[float],
    trials: int,
    seed_base: int,
    lam: float,
    include_adv: bool = True,
) -> dict:
    vocab_metrics = {"intent_names": intent_names, "intent_centroids": intent_centroids}
    rows = []
    for si, snr in enumerate(snrs):
        sigma = float(snr_to_sigma(float(snr)))
        in_dec = []
        lat_ms = []
        for trial in range(trials):
            for pi, ids in enumerate(in_ids):
                rng = np.random.default_rng(seed_base + si * 1000 + trial * 10000 + pi)
                y = codebook[ids] + sigma * rng.normal(size=codebook[ids].shape)
                t0 = time.perf_counter()
                dec = soft_beam_decode_phrase(
                    y, codebook, lm, sigma,
                    lm_weight=lam,
                    beam_width=DEFAULT_BEAM_WIDTH,
                    top_k=DEFAULT_TOP_K,
                )
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                in_dec.append(dec)
        in_ids_rep = [ids for _ in range(trials) for ids in in_ids]
        cats_rep = [c for _ in range(trials) for c in in_cats]
        means_rep = np.vstack([in_means for _ in range(trials)])
        # intent classifier needs a vocab with .matrix/.words; build scorer wrapper not available
        # Instead compute manual metrics using helper closure supplied by caller? Use vocab arg.
        m_in_counts = {
            "hits": 0, "total": 0, "wc": 0.0, "pc": 0.0,
            "intent": 0, "n_phr": 0, "flips": 0, "bearing": 0,
            "pol_hits": 0, "pol_total": 0, "adv_pc": 0.0, "adv_n": 0,
        }
        for pi, dec_ids in enumerate(in_dec):
            ids = in_ids_rep[pi]
            dec = np.asarray(dec_ids, dtype=np.int64)
            m_in_counts["hits"] += int(np.sum(dec == ids))
            m_in_counts["total"] += len(ids)
            m_in_counts["wc"] += float(np.sum(vocab.matrix[ids] * vocab.matrix[dec]))
            dm = vocab.matrix[dec].mean(axis=0)
            dn = float(np.linalg.norm(dm))
            m_in_counts["pc"] += float(means_rep[pi] @ (dm / max(dn, 1e-12)))
            pred, _ = classify_word_ids(dec, vocab, intent_names, intent_centroids)
            m_in_counts["intent"] += int(pred == cats_rep[pi])
            m_in_counts["n_phr"] += 1
        adv_dec = []
        if include_adv:
            for trial in range(trials):
                for pi, ids in enumerate(adv_ids):
                    rng = np.random.default_rng(seed_base + 50_000 + si * 1000 + trial * 10000 + pi)
                    y = codebook[ids] + sigma * rng.normal(size=codebook[ids].shape)
                    dec = soft_beam_decode_phrase(
                        y, codebook, lm, sigma,
                        lm_weight=lam,
                        beam_width=DEFAULT_BEAM_WIDTH,
                        top_k=DEFAULT_TOP_K,
                    )
                    adv_dec.append(dec)
            adv_ids_rep = [ids for _ in range(trials) for ids in adv_ids]
            specs_rep = [spec for _ in range(trials) for spec in adv_specs]
            adv_means_rep = np.vstack([adv_means for _ in range(trials)])
            m_adv = _score_adversarial_decoded(
                adv_dec, adv_ids_rep, specs_rep, vocab, amap, signs, adv_means_rep
            )
        else:
            m_adv = {"antonym_flip_rate": None, "polarity_preservation": None, "phrase_cosine": None, "exact": None}
        lat = np.asarray(lat_ms)
        rows.append(
            {
                "snr_db": float(snr),
                "exact": m_in_counts["hits"] / max(1, m_in_counts["total"]),
                "semantic_cosine": m_in_counts["wc"] / max(1, m_in_counts["total"]),
                "phrase_cosine": m_in_counts["pc"] / max(1, m_in_counts["n_phr"]),
                "intent_accuracy": m_in_counts["intent"] / max(1, m_in_counts["n_phr"]),
                "adversarial": m_adv,
                "decode_mean_ms": float(np.mean(lat)),
                "decode_median_ms": float(np.median(lat)),
                "decode_p95_ms": float(np.percentile(lat, 95)),
            }
        )
    return {"rows": rows}


def run_exp3_neural_lm(assets: dict, *, trials: int = 3) -> dict:
    print("[E3] training compact neural LM ...", file=sys.stderr, flush=True)
    vocab = assets["vocab"]
    cb = assets["codebooks"]["antonym"]
    in_phrases = [p for p, _ in PHRASE_BANK]
    in_cats = [c for _, c in PHRASE_BANK]
    in_ids = [np.asarray(vocab.indices(p), dtype=np.int64) for p in in_phrases]
    in_means = np.vstack([_phrase_mean(vocab, ids) for ids in in_ids])
    adv_ids = [np.asarray(vocab.indices(p), dtype=np.int64) for p in ADVERSARIAL_PHRASES]
    adv_means = np.vstack([_phrase_mean(vocab, ids) for ids in adv_ids])
    amap = assets["antonym_map"]
    signs = assets["polarity_signs"]

    prose = load_prose_text()
    neural = CompactNeuralLM(
        vocab.words,
        vocab.matrix,
        context_len=3,
        hidden_dim=64,
        unigram_mix=0.08,
        prose_text=prose,
        emergency_repeat=12,
        prose_token_cap=6000,
        epochs=8,
        batch_size=256,
        lr=3e-3,
        weight_decay=2e-4,
        seed=42,
        train=True,
    )
    neural_q = neural.quantized_copy()
    print(
        f"[E3] trained {neural.parameter_summary()['n_parameters_trainable']} params "
        f"in {neural.train_seconds:.2f}s; final loss="
        f"{neural.training_history[-1]['loss']:.3f}; int8="
        f"{neural_q.int8_bytes} B",
        file=sys.stderr,
        flush=True,
    )
    fallback = assets["lm"]
    models = {
        "fallback_ngram": fallback,
        "compact_neural_f32": neural,
        "compact_neural_int8": neural_q,
    }
    sweeps = {}
    for key, lm in models.items():
        sweeps[key] = _eval_lm_on_phrases(
            vocab, lm, cb, in_ids, in_cats, in_means,
            adv_ids, adv_means, ADVERSARIAL_SPECS, amap, signs,
            assets["intent_names"], assets["intent_centroids"],
            snrs=SNRS, trials=trials, seed_base=600_000, lam=LETTERS_LAMBDA,
            include_adv=True,
        )
        print(f"[E3] {key} sweep done", file=sys.stderr, flush=True)

    # Lambda calibration at 6 dB for fallback and neural (float32).
    lam_values = [0.0, 0.25, 0.5, 1.0, 2.0]
    lam_rows = []
    for key in ("fallback_ngram", "compact_neural_f32"):
        lm = models[key]
        for lam in lam_values:
            res = _eval_lm_on_phrases(
                vocab, lm, cb, in_ids, in_cats, in_means,
                adv_ids, adv_means, ADVERSARIAL_SPECS, amap, signs,
                assets["intent_names"], assets["intent_centroids"],
                snrs=[6.0], trials=2, seed_base=650_000, lam=lam,
                include_adv=True,
            )
            row = res["rows"][0]
            lam_rows.append(
                {
                    "lm": key,
                    "lambda": float(lam),
                    "intent_accuracy": row["intent_accuracy"],
                    "phrase_cosine": row["phrase_cosine"],
                    "exact": row["exact"],
                    "antonym_flip_rate": row["adversarial"]["antonym_flip_rate"],
                }
            )

    # High-SNR guard (20 dB) for each LM, 1 trial
    guard = {}
    for key, lm in models.items():
        res = _eval_lm_on_phrases(
            vocab, lm, cb, in_ids, in_cats, in_means,
            adv_ids, adv_means, ADVERSARIAL_SPECS, amap, signs,
            assets["intent_names"], assets["intent_centroids"],
            snrs=[20.0], trials=1, seed_base=660_000, lam=LETTERS_LAMBDA,
            include_adv=False,
        )
        guard[key] = res["rows"][0]

    # Latency profiling (warm cache) at 6 dB: 30 phrases x 3 repeats.
    sigma6 = float(snr_to_sigma(6.0))
    rng = np.random.default_rng(670_000)
    received6 = [
        cb[ids] + sigma6 * rng.normal(size=cb[ids].shape) for ids in in_ids
    ]
    latency = {}
    for key, lm in models.items():
        # warm-up
        for y in received6[:3]:
            soft_beam_decode_phrase(
                y, cb, lm, sigma6, lm_weight=LETTERS_LAMBDA,
                beam_width=DEFAULT_BEAM_WIDTH, top_k=DEFAULT_TOP_K,
            )
        vals = []
        for _ in range(3):
            for y in received6:
                t0 = time.perf_counter()
                soft_beam_decode_phrase(
                    y, cb, lm, sigma6, lm_weight=LETTERS_LAMBDA,
                    beam_width=DEFAULT_BEAM_WIDTH, top_k=DEFAULT_TOP_K,
                )
                vals.append((time.perf_counter() - t0) * 1000.0)
        arr = np.asarray(vals)
        latency[key] = {
            "mean_ms_per_phrase": float(np.mean(arr)),
            "median_ms_per_phrase": float(np.median(arr)),
            "p95_ms_per_phrase": float(np.percentile(arr, 95)),
        }

    return {
        "experiment": "E3_compact_neural_lm",
        "trials": int(trials),
        "lambda_default": LETTERS_LAMBDA,
        "neural_summary": neural.parameter_summary(),
        "neural_quantized_summary": {
            **neural_q.parameter_summary(),
            "int8_bytes": neural_q.int8_bytes,
            "float32_bytes": neural_q.float32_bytes,
        },
        "lm_models": list(models.keys()),
        "snr_sweeps": sweeps,
        "lambda_calibration_6dB": lam_rows,
        "high_snr_20dB_guard": guard,
        "latency_6dB": latency,
    }


# ---------------------------------------------------------------------------
# Experiment 4: SDR-style RF impairment loopback
# ---------------------------------------------------------------------------
def run_exp4_rf_loopback(assets: dict, *, trials: int = 3) -> dict:
    print("[E4] running SDR-style RF impairment loopback ...", file=sys.stderr, flush=True)
    vocab = assets["vocab"]
    cb = assets["codebooks"]["antonym"].astype(np.float64)
    lm = assets["lm"]
    in_phrases = [p for p, _ in PHRASE_BANK]
    cats = [c for _, c in PHRASE_BANK]
    in_ids = [np.asarray(vocab.indices(p), dtype=np.int64) for p in in_phrases]
    in_means = np.vstack([_phrase_mean(vocab, ids) for ids in in_ids])
    names = assets["intent_names"]
    centroids = assets["intent_centroids"]

    ideal = evaluate_rf_loopback(
        vocab, cb, lm, in_ids, in_means,
        categories=cats, intent_names=names, intent_centroids=centroids,
        snrs=SNRS, trials=trials, impaired=False, rayleigh=False, burst=False,
        seed_base=860_000,
    )
    print("[E4] ideal reference done", file=sys.stderr, flush=True)
    impaired = evaluate_rf_loopback(
        vocab, cb, lm, in_ids, in_means,
        categories=cats, intent_names=names, intent_centroids=centroids,
        snrs=SNRS, trials=trials, impaired=True, rayleigh=True, burst=False,
        seed_base=870_000,
    )
    print("[E4] impaired sweep done", file=sys.stderr, flush=True)
    burst = evaluate_rf_loopback(
        vocab, cb, lm, in_ids, in_means,
        categories=cats, intent_names=names, intent_centroids=centroids,
        snrs=[6.0], trials=trials, impaired=True, rayleigh=True, burst=True,
        seed_base=875_000,
    )
    # Component impairment ablation at 6 dB (30 phrases x 2 trials each): use
    # direct rf_loopback call with specific flags by monkey-patching defaults.
    import src.rf_loopback as rfl

    comp_rows = []
    variants = {
        "no_sync_impairments": dict(
            cfo_cycles_per_symbol=0.0,
            timing_offset_samples=0.0,
            phase_noise_std_per_symbol=0.0,
            rayleigh=False,
            adc_bits=None,
        ),
        "sync_only": dict(
            rayleigh=False, adc_bits=None,
        ),
        "rayleigh_only": dict(
            cfo_cycles_per_symbol=0.0,
            timing_offset_samples=0.0,
            phase_noise_std_per_symbol=0.0,
            rayleigh=True, adc_bits=None,
        ),
        "adc_and_phase_only": dict(
            cfo_cycles_per_symbol=0.0,
            timing_offset_samples=0.0,
            phase_noise_std_per_symbol=0.006,
            rayleigh=False, adc_bits=8,
        ),
    }
    sigma6 = float(snr_to_sigma(6.0))
    for name, kw in variants.items():
        hits = total = n_phr = intent_hits = 0
        pc = 0.0
        evs = []
        for trial in range(3):
            for pi, ids in enumerate(in_ids):
                rng = np.random.default_rng(862_000 + trial * 10000 + pi)
                out = rfl.rf_loopback_transmit_receive(
                    cb, ids, lm, 6.0, rng,
                    impaired=True, rayleigh=kw.get("rayleigh", True),
                    burst=False, lm_weight=LETTERS_LAMBDA, **{
                        k: v for k, v in kw.items() if k != "rayleigh"
                    },
                )
                dec = np.asarray(out["decoded"], dtype=np.int64)
                hits += int(np.sum(dec == ids))
                total += len(ids)
                dm = vocab.matrix[dec].mean(axis=0)
                dn = float(np.linalg.norm(dm))
                pc += float(in_means[pi] @ (dm / max(dn, 1e-12)))
                pred, _ = classify_word_ids(dec, vocab, names, centroids)
                intent_hits += int(pred == cats[pi])
                n_phr += 1
                evs.append(out["evm"])
        comp_rows.append(
            {
                "variant": name,
                "snr_db": 6.0,
                "exact": hits / max(1, total),
                "phrase_cosine": pc / max(1, n_phr),
                "intent_accuracy": intent_hits / max(1, n_phr),
                "evm_rms": float(np.sqrt(np.mean(np.square(evs)))),
            }
        )
    print("[E4] done", file=sys.stderr, flush=True)
    return {
        "experiment": "E4_rf_impairment_loopback",
        "hardware_note": (
            "No physical USRP/PlutoSDR or RF front-end was attached to this host. "
            "This is a sample-level CPU SDR-style waveform/impairment loopback "
            "(rectangular pulse, 8 samples/symbol, CFO, fractional timing, phase "
            "noise, Rayleigh flat fading, -15 dB burst deep fade, AGC, 8-bit ADC, "
            "pilot-based timing/CFO/CSI estimation, imperfect CSI)."
        ),
        "trials": int(trials),
        "ideal_symbol_level": ideal,
        "impaired_loopback": impaired,
        "burst_6dB": burst,
        "component_ablation_6dB": comp_rows,
    }


__all__ = [
    "EXP1_DIMS",
    "EXP1_NS",
    "EXP2_LABELS",
    "EXP2_SCHEMES",
    "build_nested_vocab",
    "run_exp1_full_scale_receiver",
    "run_exp2_ldpc_polar",
    "run_exp3_neural_lm",
    "run_exp4_rf_loopback",
]
