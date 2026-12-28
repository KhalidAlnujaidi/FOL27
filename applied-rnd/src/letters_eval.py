"""Reviewer-proofing experiments for the IEEE Communications Letters paper.

Three compact studies close the standard ComSoc objections:
  1. A stronger FEC baseline at the exact bandwidth/energy of S^7_antonym
     (4 complex IQ channel uses = 8 real dimensions, Es = 1 per word), using
     pure-NumPy extended BCH [16,11,4] + 16-QAM and RS(5,3) over GF(16) + 32-QAM.
  2. A four-row constellation loss ablation including the missing
     Attraction-Only S^7 row.
  3. Edge-deployability / spectral-efficiency profiling of S7_antonym + Soft LM.

All channel/energy conventions match Phases 2-5 exactly:
    ||c_w||_2 = 1, SNR = Es/N0 per word,
    sigma^2 = N0/2 = 1/(2*SNR_lin) per real dimension.
"""
from __future__ import annotations

import math
import time
from typing import Sequence

import numpy as np

from .antonym_lexicon import build_antonym_map, pair_indices
from .channel_sim import snr_to_sigma
from .common import normalize_rows
from .constellations import (
    neighbor_metrics,
    optimize_sphere,
    pca_sphere_init,
)
from .constellations_v2 import (
    critical_mask_for_vocab,
    nearest_neighbor_angles,
    optimize_weighted_sphere,
)
from .constellations_v3 import (
    antonym_separation_stats,
    optimize_antonym_sphere,
)
from .digital_baselines import build_index_schemes
from .emergency_corpus import PHRASE_BANK
from .fading_channel import rayleigh_gains
from .intent_eval import build_category_centroids, classify_word_ids
from .polarity_metrics import (
    antonym_flip_counts,
    build_polarity_sign_map,
    refined_polarity_preservation_counts,
)
from .ood_corpus import ADVERSARIAL_PHRASES, ADVERSARIAL_SPECS
from .semantic_receiver import (
    DEFAULT_BEAM_WIDTH,
    DEFAULT_TOP_K,
    build_digital_codebook,
    build_s7_codebook,
    decode_phrase_raw,
    soft_beam_decode_phrase,
)
from .vocab_embeddings import load_phase2_vocab

LETTERS_LAMBDA = 0.5
LETTERS_SNRS = np.arange(2.0, 12.1, 2.0, dtype=np.float64)

# ---------------------------------------------------------------------------
# GF(16) / Reed-Solomon (5,3) and extended BCH/Hamming [16,11,4]
# ---------------------------------------------------------------------------
_GF16_POLY = 0x13  # x^4 + x + 1
_GF16_EXP = [0] * 30
_GF16_LOG = [0] * 16
_x = 1
for _i in range(15):
    _GF16_EXP[_i] = _x
    _GF16_LOG[_x] = _i
    _x <<= 1
    if _x & 0x10:
        _x ^= _GF16_POLY
for _i in range(15, 30):
    _GF16_EXP[_i] = _GF16_EXP[_i - 15]


def gf16_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _GF16_EXP[_GF16_LOG[int(a)] + _GF16_LOG[int(b)]]


def gf16_pow(a: int, p: int) -> int:
    if a == 0:
        return 0
    return _GF16_EXP[(_GF16_LOG[int(a)] * p) % 15]


def rs_generator_poly(n: int, k: int) -> list[int]:
    """Generator poly prod_{i=0}^{n-k-1}(x - alpha^i), high degree first."""
    g = [1]
    for i in range(n - k):
        root = _GF16_EXP[i]
        ng = [0] * (len(g) + 1)
        for j, c in enumerate(g):
            ng[j] ^= c
            ng[j + 1] ^= gf16_mul(c, root)
        g = ng
    return g


def rs_encode_nibbles(data: Sequence[int], n: int = 5, k: int = 3) -> list[int]:
    """Systematic RS(n,k) over GF(16), high-degree first, data then parity."""
    if len(data) != k:
        raise ValueError(f"RS({n},{k}) expects {k} data nibbles")
    msg = [int(v) & 0xF for v in data] + [0] * (n - k)
    gen = rs_generator_poly(n, k)
    for i in range(k):
        coef = msg[i]
        if coef:
            for j, g in enumerate(gen):
                msg[i + j] ^= gf16_mul(g, coef)
    return [int(v) & 0xF for v in list(data) + msg[k:]]


def _gf16_eval(coeffs: Sequence[int], x: int) -> int:
    acc = 0
    for c in coeffs:
        acc = gf16_mul(acc, x) ^ int(c)
    return acc


def rs_decode_nibbles(codeword: Sequence[int], n: int = 5, k: int = 3) -> list[int]:
    """Correct up to one GF(16) symbol error for RS(n,k) with n-k=2."""
    if len(codeword) != n:
        raise ValueError(f"RS({n},{k}) expects {n} coded nibbles")
    c = [int(v) & 0xF for v in codeword]
    s0 = _gf16_eval(c, _GF16_EXP[0])
    s1 = _gf16_eval(c, _GF16_EXP[1])
    if s0 != 0 and s1 != 0:
        # S0 = e, S1 = e * alpha^(n-1-pos)
        ratio = gf16_mul(s1, _GF16_EXP[(15 - _GF16_LOG[s0]) % 15])
        exponent = _GF16_LOG[ratio] if ratio != 0 else None
        if exponent is not None:
            pos = (n - 1 - exponent) % 15
            if 0 <= pos < n:
                c[pos] ^= s0
    return c[:k]


def index_to_nibbles12(idx: int) -> list[int]:
    return [(idx >> 8) & 0xF, (idx >> 4) & 0xF, idx & 0xF]


def nibbles_to_index12(nibs: Sequence[int]) -> int:
    return ((int(nibs[0]) & 0xF) << 8) | ((int(nibs[1]) & 0xF) << 4) | (int(nibs[2]) & 0xF)


def rs53_encode_bits20(index12: int) -> np.ndarray:
    nibbles = rs_encode_nibbles(index_to_nibbles12(index12), n=5, k=3)
    return np.asarray(
        [(nibbles[i] >> (3 - j)) & 1 for i in range(5) for j in range(4)],
        dtype=np.uint8,
    )


def rs53_decode_bits20(bits20: np.ndarray) -> int:
    b = np.asarray(bits20, dtype=np.uint8).reshape(5, 4)
    nibbles = [
        int((int(row[0]) << 3) | (int(row[1]) << 2) | (int(row[2]) << 1) | int(row[3]))
        for row in b
    ]
    data = rs_decode_nibbles(nibbles, n=5, k=3)
    return nibbles_to_index12(data)


_BCH_DATA_POS = [3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15]  # 1-indexed positions


def bch16_encode_bits11(index11: int) -> np.ndarray:
    """Systematic extended Hamming/BCH [16,11,4] encoder."""
    bits = np.zeros(16, dtype=np.uint8)
    d = np.asarray([(int(index11) >> (10 - j)) & 1 for j in range(11)], dtype=np.uint8)
    for val, pos in zip(d, _BCH_DATA_POS):
        bits[pos - 1] = val
    for p in (1, 2, 4, 8):
        par = 0
        for pos in range(1, 16):
            if pos != p and (pos & p):
                par ^= int(bits[pos - 1])
        bits[p - 1] = par
    bits[15] = int(np.sum(bits[:15]) & 1)
    return bits


def bch16_decode_bits11(bits16: np.ndarray) -> int:
    """Single-error-correcting hard decoder for extended BCH [16,11,4]."""
    b = np.asarray(bits16, dtype=np.uint8).copy()[:16]
    overall = int(np.sum(b) & 1)
    syndrome = 0
    for p in (1, 2, 4, 8):
        par = 0
        for pos in range(1, 16):
            if pos & p:
                par ^= int(b[pos - 1])
        if par:
            syndrome |= p
    if overall == 1:
        if syndrome != 0:
            b[syndrome - 1] ^= 1
        else:
            b[15] ^= 1
    # overall==0 & syndrome!=0: double error detected; leave uncorrected.
    val = 0
    for pos in _BCH_DATA_POS:
        val = (val << 1) | int(b[pos - 1])
    return val


# 32-QAM cross constellation (6x6 grid minus four corners), 5 bits/symbol.
_QAM32_COORDS = []
for _xv in (-5, -3, -1, 1, 3, 5):
    for _yv in (-5, -3, -1, 1, 3, 5):
        if abs(_xv) == 5 and abs(_yv) == 5:
            continue
        _QAM32_COORDS.append((float(_xv), float(_yv)))
_QAM32 = np.asarray(_QAM32_COORDS, dtype=np.float64) / math.sqrt(80.0)

# 16-QAM square constellation (4x4 grid), 4 bits/symbol.
_QAM16_COORDS = []
for _xv in (-3, -1, 1, 3):
    for _yv in (-3, -1, 1, 3):
        _QAM16_COORDS.append((float(_xv), float(_yv)))
_QAM16 = np.asarray(_QAM16_COORDS, dtype=np.float64) / math.sqrt(40.0)


def _bits_to_qam_symbols(bits: np.ndarray, bits_per_symbol: int, qam: np.ndarray) -> np.ndarray:
    b = np.asarray(bits, dtype=np.uint8)
    nsym = b.size // bits_per_symbol
    out = np.zeros(nsym, dtype=np.complex128)
    for si in range(nsym):
        val = 0
        for j in range(bits_per_symbol):
            val = (val << 1) | int(b[si * bits_per_symbol + j])
        p = qam[val]
        out[si] = p[0] + 1j * p[1]
    return out


def _symbols_to_iq(syms: np.ndarray) -> np.ndarray:
    """Interleave I/Q into a real vector, keeping the QAM amplitudes."""
    flat = np.zeros(2 * len(syms), dtype=np.float64)
    flat[0::2] = syms.real
    flat[1::2] = syms.imag
    return flat


def _symbols_to_real8(syms: np.ndarray) -> np.ndarray:
    """Interleave I/Q and scale this one word to unit energy.

    Not suitable for multi-amplitude QAM codebooks: codewords that differ only
    by a common scale factor become identical. Use _unit_average_energy instead.
    """
    flat = _symbols_to_iq(syms)
    norm = float(np.linalg.norm(flat))
    return flat / max(norm, 1e-12)


def _unit_average_energy(codebook: np.ndarray) -> np.ndarray:
    """Scale a whole codebook by one factor so its mean word energy is Es = 1."""
    x = np.asarray(codebook, dtype=np.float64)
    return x / math.sqrt(float(np.mean(np.sum(x ** 2, axis=1))))


def bch16_word_symbols(index11: int) -> np.ndarray:
    bits = bch16_encode_bits11(index11)
    syms = _bits_to_qam_symbols(bits, 4, _QAM16)
    return _symbols_to_iq(syms)


def rs53_word_symbols(index12: int) -> np.ndarray:
    bits = rs53_encode_bits20(index12)
    syms = _bits_to_qam_symbols(bits, 5, _QAM32)
    return _symbols_to_iq(syms)


def build_bch16_codebook(vocab_size: int) -> np.ndarray:
    """Matched-bandwidth extended BCH [16,11,4]+16-QAM word codebook (V,8)."""
    rows = []
    for idx in range(vocab_size):
        rows.append(bch16_word_symbols(idx % 2048))
    return _unit_average_energy(rows).astype(np.float32)


def build_rs53_codebook(vocab_size: int) -> np.ndarray:
    """Matched-bandwidth RS(5,3) GF(16)+32-QAM word codebook (V,8)."""
    rows = []
    for idx in range(vocab_size):
        rows.append(rs53_word_symbols(idx % 4096))
    return _unit_average_energy(rows).astype(np.float32)


def fec_metadata(vocab_size: int = 2000) -> dict:
    source_bits = math.log2(vocab_size)
    return {
        "bch16": {
            "key": "bch16",
            "name": "Extended BCH/Hamming [16,11,4] + 16-QAM",
            "code": "extended BCH/Hamming [16,11,4] (single-error correcting)",
            "modulation": "16-QAM (4 complex symbols/word)",
            "data_bits": 11,
            "coded_bits": 16,
            "real_dims": 8,
            "complex_channel_uses": 4.0,
            "energy_per_word": 1.0,
            "energy_per_real_dim": 1.0 / 8.0,
            "effective_source_bits_per_word": source_bits,
            "effective_bpcu": source_bits / 4.0,
        },
        "rs53": {
            "key": "rs53",
            "name": "Reed-Solomon RS(5,3) over GF(16) + 32-QAM",
            "code": "RS(5,3) over GF(2^4), t=1 GF(16) symbol error",
            "modulation": "32-QAM cross (4 complex symbols/word)",
            "data_bits": 12,
            "coded_bits": 20,
            "real_dims": 8,
            "complex_channel_uses": 4.0,
            "energy_per_word": 1.0,
            "energy_per_real_dim": 1.0 / 8.0,
            "effective_source_bits_per_word": source_bits,
            "effective_bpcu": source_bits / 4.0,
        },
    }


# ---------------------------------------------------------------------------
# Assets
# ---------------------------------------------------------------------------
def _phrase_mean(vocab, ids: np.ndarray) -> np.ndarray:
    m = vocab.matrix[ids].mean(axis=0)
    n = float(np.linalg.norm(m))
    return m / max(n, 1e-12)


def build_ablation_codebooks(vocab) -> dict[str, np.ndarray]:
    """Build all four S^7 ablation constellations from the same PCA8 init."""
    s7_init = pca_sphere_init(vocab.matrix, 8)
    attract_only = optimize_sphere(
        vocab.matrix,
        dim=8,
        steps=80,
        lr=0.015,
        top_k=8,
        lambda_attr=1.0,
        lambda_rep=0.0,
        seed=2,
        init=s7_init,
    )
    uniform = build_s7_codebook(vocab.matrix)
    weighted = optimize_weighted_sphere(
        vocab.matrix,
        dim=8,
        critical_mask=critical_mask_for_vocab(vocab.words),
        critical_weight=2.5,
        steps=80,
        lr=0.015,
        top_k=8,
        lambda_attr=1.0,
        lambda_rep=20.0,
        seed=2,
        init=s7_init,
    )
    pairs = pair_indices(vocab)
    antonym = optimize_antonym_sphere(
        vocab.matrix,
        pair_indices=pairs,
        dim=8,
        critical_mask=critical_mask_for_vocab(vocab.words),
        critical_weight=2.5,
        delta=1.9,
        lambda_ant=2.0,
        steps=80,
        lr=0.015,
        top_k=8,
        lambda_attr=2.0,
        lambda_rep=20.0,
        seed=2,
        init=weighted,
    )
    return {
        "attract_only": normalize_rows(attract_only).astype(np.float64),
        "uniform": normalize_rows(uniform).astype(np.float64),
        "weighted": normalize_rows(weighted).astype(np.float64),
        "antonym": normalize_rows(antonym).astype(np.float64),
    }


def prepare_letters_assets() -> dict:
    """Prepare vocabulary, LM, codebooks, corpora, and label centroids."""
    vocab = load_phase2_vocab()
    from .lm_scorer import FallbackNgramLM

    lm = FallbackNgramLM(vocab.words)
    critical_mask = critical_mask_for_vocab(vocab.words)
    pairs = pair_indices(vocab)
    ablation_codebooks = build_ablation_codebooks(vocab)

    index_schemes = build_index_schemes(vocab.size, n_bits=12)
    digital_uncoded_cb = build_digital_codebook(
        index_schemes["digital_uncoded"], vocab.size
    ).astype(np.float64)
    digital_hamming_cb = build_digital_codebook(
        index_schemes["digital_fec"], vocab.size
    ).astype(np.float64)

    bch_cb = build_bch16_codebook(vocab.size).astype(np.float64)
    rs_cb = build_rs53_codebook(vocab.size).astype(np.float64)

    intent_names, intent_centroids = build_category_centroids(vocab)

    phrases = [p for p, _ in PHRASE_BANK]
    categories = [c for _, c in PHRASE_BANK]
    in_ids = [np.asarray(vocab.indices(p), dtype=np.int64) for p in phrases]
    in_means = np.vstack([_phrase_mean(vocab, ids) for ids in in_ids])

    adv_ids = [np.asarray(vocab.indices(p), dtype=np.int64) for p in ADVERSARIAL_PHRASES]
    adv_means = np.vstack([_phrase_mean(vocab, ids) for ids in adv_ids])

    return {
        "vocab": vocab,
        "lm": lm,
        "critical_mask": critical_mask,
        "pairs": pairs,
        "antonym_map": build_antonym_map(vocab),
        "polarity_signs": build_polarity_sign_map(vocab),
        "intent_names": intent_names,
        "intent_centroids": intent_centroids,
        "codebooks": {
            "attract_only": ablation_codebooks["attract_only"],
            "uniform": ablation_codebooks["uniform"],
            "weighted": ablation_codebooks["weighted"],
            "antonym": ablation_codebooks["antonym"],
            "digital_uncoded": digital_uncoded_cb,
            "digital_hamming": digital_hamming_cb,
            "fec_bch16": bch_cb,
            "fec_rs53": rs_cb,
        },
        "index_schemes": index_schemes,
        "in_domain": {
            "phrases": phrases,
            "categories": categories,
            "ids": in_ids,
            "orig_means": in_means,
        },
        "adversarial": {
            "phrases": ADVERSARIAL_PHRASES,
            "specs": ADVERSARIAL_SPECS,
            "ids": adv_ids,
            "orig_means": adv_means,
        },
    }


# ---------------------------------------------------------------------------
# Geometry & scoring helpers
# ---------------------------------------------------------------------------
def constellation_geometry(
    positions: np.ndarray,
    vocab,
    pairs: np.ndarray,
    critical_mask: np.ndarray,
) -> dict:
    nm = neighbor_metrics(positions, vocab.matrix, k=6)
    angles = nearest_neighbor_angles(positions)
    ant = antonym_separation_stats(positions, pairs)
    return {
        "top6_neighbor_cosine": float(nm["top6_neighbor_cosine"]),
        "critical_margin_deg": float(np.degrees(np.mean(angles[critical_mask]))),
        "critical_min_margin_deg": float(np.degrees(np.min(angles[critical_mask]))),
        "noncritical_margin_deg": float(np.degrees(np.mean(angles[~critical_mask]))),
        "antonym_separation_deg": float(ant["mean_deg"]),
        "antonym_min_separation_deg": float(ant["min_deg"]),
    }


def antonym_angle_arrays(assets: dict) -> dict:
    vocab = assets["vocab"]
    pairs = assets["pairs"]
    i, j = pairs[:, 0], pairs[:, 1]

    def angles(pos: np.ndarray) -> np.ndarray:
        dots = np.sum(pos[i] * pos[j], axis=1)
        return np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))

    glove_dots = np.sum(vocab.matrix[i] * vocab.matrix[j], axis=1)
    glove_angles = np.degrees(np.arccos(np.clip(glove_dots, -1.0, 1.0)))
    return {
        "n_pairs": int(len(pairs)),
        "glove_angles_deg": glove_angles.tolist(),
        "glove_mean_deg": float(np.mean(glove_angles)),
        "weighted_angles_deg": angles(assets["codebooks"]["weighted"]).tolist(),
        "weighted_mean_deg": float(
            np.mean(angles(assets["codebooks"]["weighted"]))
        ),
        "antonym_angles_deg": angles(assets["codebooks"]["antonym"]).tolist(),
        "antonym_mean_deg": float(
            np.mean(angles(assets["codebooks"]["antonym"]))
        ),
    }


def _score_in_domain(decoded: list[np.ndarray], ds: dict, assets: dict) -> dict:
    vocab = assets["vocab"]
    names = assets["intent_names"]
    centroids = assets["intent_centroids"]
    hits = total = 0
    word_cos = 0.0
    phrase_cos = 0.0
    intent_hits = 0
    n_phr = 0
    for pi, dec_ids in enumerate(decoded):
        orig = ds["ids"][pi]
        dec = np.asarray(dec_ids, dtype=np.int64)
        hits += int(np.sum(dec == orig))
        total += len(orig)
        word_cos += float(np.sum(vocab.matrix[orig] * vocab.matrix[dec]))
        dm = vocab.matrix[dec].mean(axis=0)
        dn = float(np.linalg.norm(dm))
        phrase_cos += float(ds["orig_means"][pi] @ (dm / max(dn, 1e-12)))
        pred, _ = classify_word_ids(dec, vocab, names, centroids)
        intent_hits += int(pred == ds["categories"][pi])
        n_phr += 1
    return {
        "exact": hits / max(1, total),
        "semantic_cosine": word_cos / max(1, total),
        "phrase_cosine": phrase_cos / max(1, n_phr),
        "intent_accuracy": intent_hits / max(1, n_phr),
    }


def _score_adversarial(decoded: list[np.ndarray], ds: dict, assets: dict) -> dict:
    vocab = assets["vocab"]
    amap = assets["antonym_map"]
    signs = assets["polarity_signs"]
    flips = bearing = pol_hits = pol_total = 0
    for pi, dec_ids in enumerate(decoded):
        orig = ds["ids"][pi]
        dec = np.asarray(dec_ids, dtype=np.int64)
        f, b = antonym_flip_counts(orig, dec, vocab, amap, signs)
        flips += f
        bearing += b
        h, t = refined_polarity_preservation_counts(
            dec, vocab, ds["specs"][pi], amap
        )
        pol_hits += h
        pol_total += t
    return {
        "antonym_flip_rate": flips / max(1, bearing),
        "antonym_flips": flips,
        "antonym_bearing": bearing,
        "polarity_preservation": pol_hits / max(1, pol_total),
        "polarity_hits": pol_hits,
        "polarity_total": pol_total,
    }


def _make_noisy_word(
    codeword: np.ndarray,
    rng: np.random.Generator,
    sigma: float,
    h: np.ndarray | None,
    noise: np.ndarray | None = None,
) -> np.ndarray:
    noise_arr = rng.normal(size=codeword.shape)
    if h is not None:
        return h[:, None] * codeword + sigma * noise_arr
    return codeword + sigma * noise_arr


# ---------------------------------------------------------------------------
# Experiment 1: stronger FEC baseline
# ---------------------------------------------------------------------------
FEC_SCHEMES = [
    "digital_raw",
    "digital_soft_lm",
    "digital_hamming_soft_lm",
    "digital_strong_fec_soft_lm",
    "digital_rs53_soft_lm",
    "s7_raw",
    "s7_antonym_soft_lm",
]
FEC_MAIN_SCHEMES = [
    "digital_raw",
    "digital_strong_fec_soft_lm",
    "s7_raw",
    "s7_antonym_soft_lm",
]


def _decode_fec_at_snr(
    assets: dict,
    snr_db: float,
    channel: str,
    *,
    trials: int,
    seed_base: int,
    burst: bool = False,
) -> dict[str, list[list[np.ndarray]]]:
    vocab = assets["vocab"]
    lm = assets["lm"]
    ds = assets["in_domain"]
    cbs = assets["codebooks"]
    sigma = float(snr_to_sigma(snr_db))
    fading = channel == "rayleigh"
    out: dict[str, list[list[np.ndarray]]] = {s: [] for s in FEC_SCHEMES}

    for trial in range(trials):
        per: dict[str, list[np.ndarray]] = {s: [] for s in FEC_SCHEMES}
        for pi, ids in enumerate(ds["ids"]):
            ids = np.asarray(ids, dtype=np.int64)
            T = len(ids)
            rng = np.random.default_rng(seed_base + trial * 10000 + pi)
            if fading:
                h = rayleigh_gains(T, rng, burst=burst, burst_db=-15.0)
                gains = h
            else:
                h = None
                gains = None

            # Digital uncoded 12-bit BPSK (12 real dims, 6 IQ uses).
            y_dig = _make_noisy_word(
                cbs["digital_uncoded"][ids], rng, sigma, h
            )
            raw_dig = decode_phrase_raw(
                y_dig, cbs["digital_uncoded"], fading_gains=gains
            )
            soft_dig = soft_beam_decode_phrase(
                y_dig, cbs["digital_uncoded"], lm, sigma,
                lm_weight=LETTERS_LAMBDA, beam_width=DEFAULT_BEAM_WIDTH,
                top_k=DEFAULT_TOP_K, fading_gains=gains,
            )
            # Hamming(7,4) + soft LM baseline (21 real dims).
            y_ham = _make_noisy_word(
                cbs["digital_hamming"][ids], rng, sigma, h
            )
            soft_ham = soft_beam_decode_phrase(
                y_ham, cbs["digital_hamming"], lm, sigma,
                lm_weight=LETTERS_LAMBDA, beam_width=DEFAULT_BEAM_WIDTH,
                top_k=DEFAULT_TOP_K, fading_gains=gains,
            )
            # Stronger FEC matched 4 complex uses = 8 real dims (BCH16 & RS53).
            y_bch = _make_noisy_word(cbs["fec_bch16"][ids], rng, sigma, h)
            soft_bch = soft_beam_decode_phrase(
                y_bch, cbs["fec_bch16"], lm, sigma,
                lm_weight=LETTERS_LAMBDA, beam_width=DEFAULT_BEAM_WIDTH,
                top_k=DEFAULT_TOP_K, fading_gains=gains,
            )
            y_rs = _make_noisy_word(cbs["fec_rs53"][ids], rng, sigma, h)
            soft_rs = soft_beam_decode_phrase(
                y_rs, cbs["fec_rs53"], lm, sigma,
                lm_weight=LETTERS_LAMBDA, beam_width=DEFAULT_BEAM_WIDTH,
                top_k=DEFAULT_TOP_K, fading_gains=gains,
            )
            # S7_antonym raw and + Soft LM (8 real dims = 4 IQ uses).
            y_s7 = _make_noisy_word(cbs["antonym"][ids], rng, sigma, h)
            raw_s7 = decode_phrase_raw(y_s7, cbs["antonym"], fading_gains=gains)
            soft_s7 = soft_beam_decode_phrase(
                y_s7, cbs["antonym"], lm, sigma,
                lm_weight=LETTERS_LAMBDA, beam_width=DEFAULT_BEAM_WIDTH,
                top_k=DEFAULT_TOP_K, fading_gains=gains,
            )
            per["digital_raw"].append(raw_dig.astype(np.int64))
            per["digital_soft_lm"].append(soft_dig.astype(np.int64))
            per["digital_hamming_soft_lm"].append(soft_ham.astype(np.int64))
            per["digital_strong_fec_soft_lm"].append(soft_bch.astype(np.int64))
            per["digital_rs53_soft_lm"].append(soft_rs.astype(np.int64))
            per["s7_raw"].append(raw_s7.astype(np.int64))
            per["s7_antonym_soft_lm"].append(soft_s7.astype(np.int64))
        for key in FEC_SCHEMES:
            out[key].append(per[key])
    return out


def _empty_metric_store(schemes: Sequence[str]) -> dict:
    keys = ("exact", "semantic_cosine", "phrase_cosine", "intent_accuracy")
    return {s: {k: [] for k in keys} for s in schemes}


def run_stronger_fec_benchmark(
    assets: dict,
    *,
    snrs: np.ndarray = LETTERS_SNRS,
    trials: int = 2,
) -> dict:
    awgn = _empty_metric_store(FEC_SCHEMES)
    rayleigh = _empty_metric_store(FEC_SCHEMES)
    for si, snr in enumerate(snrs):
        for channel, store, base in (
            ("awgn", awgn, 120_000),
            ("rayleigh", rayleigh, 220_000),
        ):
            dec = _decode_fec_at_snr(
                assets, float(snr), channel, trials=trials,
                seed_base=base + si * 1000,
            )
            for scheme in FEC_SCHEMES:
                for ti in range(trials):
                    m = _score_in_domain(dec[scheme][ti], assets["in_domain"], assets)
                    for key in m:
                        store[scheme][key].append(m[key])
    # Normalize list-of-trials into per-SNR means after collecting; simpler
    # recompute means by chunking: above loops append per trial, so average
    # over trials for each SNR index.
    def collapse(store: dict) -> dict:
        out = {}
        n_snr = len(snrs)
        for scheme in FEC_SCHEMES:
            out[scheme] = {}
            for key, vals in store[scheme].items():
                arr = np.asarray(vals, dtype=np.float64).reshape(n_snr, trials)
                out[scheme][key] = arr.mean(axis=1).tolist()
        return out

    awgn = collapse(awgn)
    rayleigh = collapse(rayleigh)

    # Burst deep-fade (-15 dB, 1-2 words) at 6 dB for Panel B.
    dec_burst = _decode_fec_at_snr(
        assets, 6.0, "rayleigh", trials=trials, seed_base=320_000, burst=True
    )
    burst = {}
    for scheme in FEC_SCHEMES:
        vals = {k: [] for k in ("exact", "semantic_cosine", "phrase_cosine", "intent_accuracy")}
        for ti in range(trials):
            m = _score_in_domain(dec_burst[scheme][ti], assets["in_domain"], assets)
            for k in vals:
                vals[k].append(m[k])
        burst[scheme] = {k: float(np.mean(v)) for k, v in vals.items()}

    return {
        "snrs_db": snrs.tolist(),
        "awgn": awgn,
        "rayleigh": rayleigh,
        "burst_6dB": burst,
        "trials": trials,
        "main_schemes": FEC_MAIN_SCHEMES,
        "all_schemes": FEC_SCHEMES,
        "metadata": {
            "energy_convention": "Es=1 per word; SNR=Es/N0; sigma^2=N0/2=1/(2*SNR_lin)",
            "fec_baselines": fec_metadata(assets["vocab"].size),
        },
    }


# ---------------------------------------------------------------------------
# Experiment 2: four-row constellation loss ablation
# ---------------------------------------------------------------------------
ABLATION_SCHEMES = ["attract_only", "uniform", "weighted", "antonym"]
ABLATION_LABELS = {
    "attract_only": "S7_attract_only (Attraction only)",
    "uniform": "S7_uniform (+ Thomson repulsion)",
    "weighted": "S7_weighted (+ 2.5x critical weights)",
    "antonym": "S7_antonym (+ antipodal L_AR)",
}


def run_four_row_ablation(
    assets: dict,
    *,
    trials: int = 2,
    phrase_limit: int | None = None,
) -> dict:
    vocab = assets["vocab"]
    lm = assets["lm"]
    cbs = assets["codebooks"]
    ds_in = dict(assets["in_domain"])
    ds_adv = dict(assets["adversarial"])
    if phrase_limit is not None:
        ds_in = {
            **ds_in,
            "ids": ds_in["ids"][:phrase_limit],
            "orig_means": ds_in["orig_means"][:phrase_limit],
            "categories": ds_in["categories"][:phrase_limit],
            "phrases": ds_in["phrases"][:phrase_limit],
        }
        ds_adv = {
            **ds_adv,
            "ids": ds_adv["ids"][:phrase_limit],
            "orig_means": ds_adv["orig_means"][:phrase_limit],
            "specs": ds_adv["specs"][:phrase_limit],
            "phrases": ds_adv["phrases"][:phrase_limit],
        }

    geometry = {}
    for scheme in ABLATION_SCHEMES:
        geometry[scheme] = constellation_geometry(
            cbs[scheme], vocab, assets["pairs"], assets["critical_mask"]
        )

    # Use the identical Phase-5 AWGN seeds/trials so the two reference rows
    # (S7_weighted, S7_antonym) match the published Phase-5 benchmark exactly.
    by_snr: dict[str, dict] = {}
    for snr in (6.0, 8.0):
        si = int(round((snr - 2.0) / 2.0))
        sigma = float(snr_to_sigma(snr))
        # Aggregate event counts (not per-phrase means) as in Phase 5.
        counts = {
            scheme: {
                "in": {"hits": 0, "total": 0, "wc": 0.0, "pc": 0.0, "n_phr": 0, "intent": 0},
                "adv": {"flips": 0, "bearing": 0, "pol_hits": 0, "pol_total": 0},
            }
            for scheme in ABLATION_SCHEMES
        }
        for trial in range(trials):
            for pi, ids in enumerate(ds_in["ids"]):
                ids = np.asarray(ids, dtype=np.int64)
                T = len(ids)
                rng = np.random.default_rng(
                    100_000 + si * 1000 + trial * 10000 + pi
                )
                noise = rng.normal(size=(T, 8))
                for scheme in ABLATION_SCHEMES:
                    y = cbs[scheme][ids] + sigma * noise
                    dec = soft_beam_decode_phrase(
                        y, cbs[scheme], lm, sigma,
                        lm_weight=LETTERS_LAMBDA,
                        beam_width=DEFAULT_BEAM_WIDTH,
                        top_k=DEFAULT_TOP_K,
                    )
                    c = counts[scheme]["in"]
                    c["hits"] += int(np.sum(dec == ids))
                    c["total"] += len(ids)
                    c["wc"] += float(np.sum(vocab.matrix[ids] * vocab.matrix[dec]))
                    dm = vocab.matrix[dec].mean(axis=0)
                    dn = float(np.linalg.norm(dm))
                    c["pc"] += float(
                        ds_in["orig_means"][pi] @ (dm / max(dn, 1e-12))
                    )
                    pred, _ = classify_word_ids(
                        dec, vocab, assets["intent_names"], assets["intent_centroids"]
                    )
                    c["intent"] += int(pred == ds_in["categories"][pi])
                    c["n_phr"] += 1
            for pi, ids in enumerate(ds_adv["ids"]):
                ids = np.asarray(ids, dtype=np.int64)
                T = len(ids)
                rng = np.random.default_rng(
                    300_000 + si * 1000 + trial * 10000 + pi
                )
                noise = rng.normal(size=(T, 8))
                for scheme in ABLATION_SCHEMES:
                    y = cbs[scheme][ids] + sigma * noise
                    dec = soft_beam_decode_phrase(
                        y, cbs[scheme], lm, sigma,
                        lm_weight=LETTERS_LAMBDA,
                        beam_width=DEFAULT_BEAM_WIDTH,
                        top_k=DEFAULT_TOP_K,
                    )
                    f, b = antonym_flip_counts(
                        ids, dec, vocab, assets["antonym_map"], assets["polarity_signs"]
                    )
                    h, t = refined_polarity_preservation_counts(
                        dec, vocab, ds_adv["specs"][pi], assets["antonym_map"]
                    )
                    c = counts[scheme]["adv"]
                    c["flips"] += f
                    c["bearing"] += b
                    c["pol_hits"] += h
                    c["pol_total"] += t
        snr_out = {}
        for scheme in ABLATION_SCHEMES:
            ci = counts[scheme]["in"]
            ca = counts[scheme]["adv"]
            snr_out[scheme] = {
                "in_domain": {
                    "exact": ci["hits"] / max(1, ci["total"]),
                    "semantic_cosine": ci["wc"] / max(1, ci["total"]),
                    "phrase_cosine": ci["pc"] / max(1, ci["n_phr"]),
                    "intent_accuracy": ci["intent"] / max(1, ci["n_phr"]),
                },
                "adversarial": {
                    "antonym_flip_rate": ca["flips"] / max(1, ca["bearing"]),
                    "polarity_preservation": ca["pol_hits"] / max(1, ca["pol_total"]),
                },
            }
        by_snr[str(int(snr))] = snr_out

    rows = []
    for scheme in ABLATION_SCHEMES:
        g = geometry[scheme]
        rows.append(
            {
                "key": scheme,
                "label": ABLATION_LABELS[scheme],
                "top6_neighbor_cosine": g["top6_neighbor_cosine"],
                "critical_margin_deg": g["critical_margin_deg"],
                "antonym_separation_deg": g["antonym_separation_deg"],
                "intent_6dB": by_snr["6"][scheme]["in_domain"]["intent_accuracy"],
                "antonym_flip_8dB": by_snr["8"][scheme]["adversarial"]["antonym_flip_rate"],
            }
        )
    return {
        "rows": rows,
        "geometry": geometry,
        "by_snr": by_snr,
        "trials": trials,
    }


# ---------------------------------------------------------------------------
# Experiment 2b: antonym flip SNR sweep for Fig. 3
# ---------------------------------------------------------------------------
def run_antonym_flip_sweep(
    assets: dict,
    *,
    snrs: np.ndarray = LETTERS_SNRS,
    trials: int = 2,
) -> dict:
    vocab = assets["vocab"]
    lm = assets["lm"]
    cbs = assets["codebooks"]
    ds = assets["adversarial"]
    out = {
        "snrs_db": snrs.tolist(),
        "s7_weighted_soft_lm": [],
        "s7_antonym_soft_lm": [],
        "s7_weighted_polarity": [],
        "s7_antonym_polarity": [],
    }
    schemes = {
        "s7_weighted_soft_lm": "weighted",
        "s7_antonym_soft_lm": "antonym",
    }
    for si, snr in enumerate(snrs):
        sigma = float(snr_to_sigma(float(snr)))
        agg = {
            scheme: {"flips": 0, "bearing": 0, "pol_hits": 0, "pol_total": 0}
            for scheme in schemes
        }
        for trial in range(trials):
            for pi, ids in enumerate(ds["ids"]):
                ids = np.asarray(ids, dtype=np.int64)
                rng = np.random.default_rng(
                    300_000 + si * 1000 + trial * 10000 + pi
                )
                noise = rng.normal(size=(len(ids), 8))
                for scheme, cb_key in schemes.items():
                    y = cbs[cb_key][ids] + sigma * noise
                    dec = soft_beam_decode_phrase(
                        y, cbs[cb_key], lm, sigma,
                        lm_weight=LETTERS_LAMBDA,
                        beam_width=DEFAULT_BEAM_WIDTH,
                        top_k=DEFAULT_TOP_K,
                    )
                    f, b = antonym_flip_counts(
                        ids, dec, vocab, assets["antonym_map"], assets["polarity_signs"]
                    )
                    h, t = refined_polarity_preservation_counts(
                        dec, vocab, ds["specs"][pi], assets["antonym_map"]
                    )
                    agg[scheme]["flips"] += f
                    agg[scheme]["bearing"] += b
                    agg[scheme]["pol_hits"] += h
                    agg[scheme]["pol_total"] += t
        out["s7_weighted_soft_lm"].append(
            agg["s7_weighted_soft_lm"]["flips"] / max(1, agg["s7_weighted_soft_lm"]["bearing"])
        )
        out["s7_antonym_soft_lm"].append(
            agg["s7_antonym_soft_lm"]["flips"] / max(1, agg["s7_antonym_soft_lm"]["bearing"])
        )
        out["s7_weighted_polarity"].append(
            agg["s7_weighted_soft_lm"]["pol_hits"] / max(1, agg["s7_weighted_soft_lm"]["pol_total"])
        )
        out["s7_antonym_polarity"].append(
            agg["s7_antonym_soft_lm"]["pol_hits"] / max(1, agg["s7_antonym_soft_lm"]["pol_total"])
        )
    return out


# ---------------------------------------------------------------------------
# Experiment 3: edge-deployability & spectral efficiency profile
# ---------------------------------------------------------------------------
def run_edge_profile(assets: dict, *, repeats: int = 4) -> dict:
    vocab = assets["vocab"]
    lm = assets["lm"]
    cb = assets["codebooks"]["antonym"]
    ids_list = assets["in_domain"]["ids"]
    sigma = float(snr_to_sigma(6.0))
    rng = np.random.default_rng(777_000)
    received = []
    for ids in ids_list:
        ids = np.asarray(ids, dtype=np.int64)
        y = cb[ids] + sigma * rng.normal(size=(len(ids), 8))
        received.append(y)
    synth = {
        "ids": ids_list,
        "phrases": assets["in_domain"]["phrases"],
    }
    # Warm-up (also populates dense LM lookup caches if any).
    for y in received[:5]:
        soft_beam_decode_phrase(
            y, cb, lm, sigma,
            lm_weight=LETTERS_LAMBDA,
            beam_width=DEFAULT_BEAM_WIDTH,
            top_k=DEFAULT_TOP_K,
        )
    latencies_ms = []
    for _ in range(repeats):
        for y in received:
            t0 = time.perf_counter()
            soft_beam_decode_phrase(
                y, cb, lm, sigma,
                lm_weight=LETTERS_LAMBDA,
                beam_width=DEFAULT_BEAM_WIDTH,
                top_k=DEFAULT_TOP_K,
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    lat = np.asarray(latencies_ms, dtype=np.float64)
    vocab_size = vocab.size
    bits_per_word = math.log2(vocab_size)
    complex_uses = 4.0
    real_dims = 8
    memory_f32_kb = cb.astype(np.float32).nbytes / 1024.0
    memory_f64_kb = cb.astype(np.float64).nbytes / 1024.0
    return {
        "vocab_size": int(vocab_size),
        "bits_per_word_log2_vocab": bits_per_word,
        "real_dimensions_per_word": real_dims,
        "complex_channel_uses_per_word": complex_uses,
        "effective_bpcu": bits_per_word / complex_uses,
        "bits_per_real_dimension": bits_per_word / real_dims,
        "total_energy_per_word": 1.0,
        "energy_per_real_dimension": 1.0 / real_dims,
        "constellation_memory_footprint_kb": memory_f32_kb,
        "constellation_memory_float64_kb": memory_f64_kb,
        "mean_cpu_decoding_latency_ms_per_phrase": float(np.mean(lat)),
        "median_cpu_decoding_latency_ms_per_phrase": float(np.median(lat)),
        "p95_cpu_decoding_latency_ms_per_phrase": float(np.percentile(lat, 95)),
        "latency_measurements": int(lat.size),
        "beam_width": DEFAULT_BEAM_WIDTH,
        "top_k": DEFAULT_TOP_K,
        "lambda": LETTERS_LAMBDA,
        "lm_backend": lm.backend_name,
        "latency_note": "mean over 30 held-out phrases x repeats on CPU, warm cache",
    }


# ---------------------------------------------------------------------------
# Qualitative 6 dB transcripts
# ---------------------------------------------------------------------------
def build_6dB_transcripts(assets: dict) -> list[dict]:
    vocab = assets["vocab"]
    lm = assets["lm"]
    cbs = assets["codebooks"]
    sigma = float(snr_to_sigma(6.0))
    ad = assets["adversarial"]
    selected = [0, 1, 4, 6, 8, 12, 14, 17]
    rows = []
    for j, idx in enumerate(selected):
        ids = np.asarray(ad["ids"][idx], dtype=np.int64)
        rng = np.random.default_rng(900_000 + j)
        noise = rng.normal(size=(len(ids), 8))
        decs = {}
        for key, label in (
            ("weighted", "s7_weighted_soft_lm"),
            ("antonym", "s7_antonym_soft_lm"),
            ("fec_bch16", "digital_strong_fec_soft_lm"),
        ):
            y = cbs[key][ids] + sigma * noise
            dec = soft_beam_decode_phrase(
                y, cbs[key], lm, sigma,
                lm_weight=LETTERS_LAMBDA,
                beam_width=DEFAULT_BEAM_WIDTH,
                top_k=DEFAULT_TOP_K,
            )
            decs[label] = " ".join(vocab.words[int(i)] for i in dec)
        rows.append(
            {
                "ground_truth": ad["phrases"][idx],
                "critical": [
                    f"{ad['phrases'][idx].split()[p]} ({cls})"
                    for p, _exp, cls in ad["specs"][idx]["critical"]
                ],
                **decs,
            }
        )
    return rows


__all__ = [
    "ABLATION_LABELS",
    "ABLATION_SCHEMES",
    "FEC_MAIN_SCHEMES",
    "FEC_SCHEMES",
    "LETTERS_LAMBDA",
    "LETTERS_SNRS",
    "antonym_angle_arrays",
    "bch16_decode_bits11",
    "bch16_encode_bits11",
    "build_6dB_transcripts",
    "build_ablation_codebooks",
    "build_bch16_codebook",
    "build_rs53_codebook",
    "constellation_geometry",
    "fec_metadata",
    "gf16_mul",
    "index_to_nibbles12",
    "nibbles_to_index12",
    "prepare_letters_assets",
    "rs53_decode_bits20",
    "rs53_encode_bits20",
    "rs_decode_nibbles",
    "rs_encode_nibbles",
    "rs_generator_poly",
    "run_antonym_flip_sweep",
    "run_edge_profile",
    "run_four_row_ablation",
    "run_stronger_fec_benchmark",
]
