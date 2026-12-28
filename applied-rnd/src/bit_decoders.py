"""Bit-level soft demapper + standard LDPC BP and Polar SC decoders.

Standard bit-level decoding requires a known symbol scale.  The main oracle-ML
codebooks use per-word unit-energy-normalised QAM, whose raw scale varies per
word; therefore the standard bit-level decoders here operate on matched
constant-modulus PSK codebooks (same 8 real dims / 4 complex uses / 2.74 bpcu),
where unit-normalisation is a fixed global scale.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .ldpc_polar import (
    _ENCODERS,
    _H_LDPC16,
    _H_LDPC20,
    _H_LDPC24,
    _POLAR_INFO,
    _POLAR_N,
    _PSK16,
    _PSK32,
    _PSK64,
    _int_to_bits11,
    polar_encode_bits11,
)

_BIT_SPECS = {
    "ldpc16": {"H": _H_LDPC16, "grid": _PSK16, "bps": 4},
    "ldpc20": {"H": _H_LDPC20, "grid": _PSK32, "bps": 5},
    "ldpc24": {"H": _H_LDPC24, "grid": _PSK64, "bps": 6},
    "polar16": {"grid": _PSK16, "bps": 4},
}


def _logsumexp(vals: np.ndarray) -> float:
    if vals.size == 0:
        return -1e300
    m = float(np.max(vals))
    return m + math.log(float(np.sum(np.exp(vals - m))))


def soft_demap_psk_word_llrs(
    y_real8: np.ndarray,
    sigma: float,
    grid: np.ndarray,
    bits_per_symbol: int,
) -> np.ndarray:
    y = np.asarray(y_real8, dtype=np.float64).reshape(8)
    z = y[0::2] + 1j * y[1::2]
    # codebook rows are raw complex symbols / 2 (four unit-modulus symbols)
    q = (grid[:, 0] + 1j * grid[:, 1]) / 2.0
    sig = max(float(sigma), 1e-9)
    d2 = np.abs(z[:, None] - q[None, :]) ** 2
    logp = -d2 / (2.0 * sig * sig)
    nsym = z.size
    llrs = np.empty(nsym * bits_per_symbol, dtype=np.float64)
    for si in range(nsym):
        lp = logp[si]
        for j in range(bits_per_symbol):
            shift = bits_per_symbol - 1 - j
            mask1 = ((np.arange(q.size) >> shift) & 1).astype(bool)
            llrs[si * bits_per_symbol + j] = _logsumexp(lp[~mask1]) - _logsumexp(lp[mask1])
    return llrs


def _ldpc_decode_min_sum(llr: np.ndarray, H: np.ndarray, *, max_iter: int = 20, scale: float = 0.8) -> np.ndarray:
    H = np.asarray(H, dtype=np.uint8)
    m, n = H.shape
    check_edges = []
    edge_var = []
    eid = 0
    for i in range(m):
        e = []
        for j in np.flatnonzero(H[i]):
            e.append(eid)
            edge_var.append(int(j))
            eid += 1
        check_edges.append(e)
    var_edges = [[] for _ in range(n)]
    for e, j in enumerate(edge_var):
        var_edges[j].append(e)
    E = eid
    c2v = np.zeros(E, dtype=np.float64)
    v2c = llr[edge_var].copy()
    bits = np.zeros(n, dtype=np.uint8)
    for _ in range(int(max_iter)):
        for i in range(m):
            eids = check_edges[i]
            vals = v2c[eids]
            signs = np.where(vals >= 0.0, 1.0, -1.0)
            mags = np.abs(vals)
            neg_count = int(np.sum(signs < 0))
            order = np.argsort(mags)
            min1 = mags[order[0]]
            min2 = mags[order[1]] if len(order) > 1 else min1
            for k, e in enumerate(eids):
                sign = -1.0 if ((neg_count - (1 if signs[k] < 0 else 0)) % 2) else 1.0
                mag = min2 if k == order[0] else min1
                c2v[e] = scale * sign * mag
        posterior = llr.copy()
        for j in range(n):
            eids = var_edges[j]
            if eids:
                posterior[j] += float(np.sum(c2v[eids]))
        bits = (posterior < 0.0).astype(np.uint8)
        if not np.any((H @ bits) % 2):
            break
        for e, j in enumerate(edge_var):
            v2c[e] = posterior[j] - c2v[e]
    return bits


def ldpc_bit_decode_psk(y_real8: np.ndarray, sigma: float, key: str) -> tuple[int, np.ndarray]:
    spec = _BIT_SPECS[key]
    llrs = soft_demap_psk_word_llrs(y_real8, sigma, spec["grid"], spec["bps"])
    bits = _ldpc_decode_min_sum(llrs, spec["H"])
    enc = _ENCODERS[key]
    info = bits[enc["free"]]
    idx = 0
    for b in info:
        idx = (idx << 1) | int(b)
    return idx, llrs


# Precompute Polar all-codeword table for exact marginalised SC decoding.
_POLAR_U = np.zeros((2048, _POLAR_N), dtype=np.uint8)
_POLAR_C = np.zeros((2048, _POLAR_N), dtype=np.uint8)
for _i in range(2048):
    _u = np.zeros(_POLAR_N, dtype=np.uint8)
    _u[_POLAR_INFO] = _int_to_bits11(_i)
    _POLAR_U[_i] = _u
    _POLAR_C[_i] = polar_encode_bits11(_i)


def polar_sc_decode_llrs(llrs: np.ndarray) -> int:
    L = np.asarray(llrs, dtype=np.float64).reshape(_POLAR_N)
    scores = -(_POLAR_C @ L)
    mask = np.ones(2048, dtype=bool)
    for pos in range(_POLAR_N):
        if pos not in _POLAR_INFO:
            mask &= _POLAR_U[:, pos] == 0
            continue
        m0 = mask & (_POLAR_U[:, pos] == 0)
        m1 = mask & (_POLAR_U[:, pos] == 1)
        s0 = _logsumexp(scores[m0]) if np.any(m0) else -1e300
        s1 = _logsumexp(scores[m1]) if np.any(m1) else -1e300
        mask = m0 if s0 >= s1 else m1
    survivors = np.flatnonzero(mask)
    if survivors.size == 0:
        return int(np.argmax(scores))
    info = _POLAR_U[survivors[0], _POLAR_INFO]
    idx = 0
    for b in info:
        idx = (idx << 1) | int(b)
    return idx


def polar_bit_decode_psk(y_real8: np.ndarray, sigma: float) -> tuple[int, np.ndarray]:
    spec = _BIT_SPECS["polar16"]
    llrs = soft_demap_psk_word_llrs(y_real8, sigma, spec["grid"], spec["bps"])
    return polar_sc_decode_llrs(llrs), llrs


def bit_decode_word_psk(y_real8: np.ndarray, sigma: float, key: str) -> tuple[int, bool]:
    if key.startswith("ldpc"):
        idx, _ = ldpc_bit_decode_psk(y_real8, sigma, key)
    elif key == "polar16":
        idx, _ = polar_bit_decode_psk(y_real8, sigma)
    else:
        raise ValueError(key)
    invalid = idx >= 2000
    return int(idx % 2000), bool(invalid)


__all__ = [
    "bit_decode_word_psk",
    "ldpc_bit_decode_psk",
    "polar_bit_decode_psk",
    "polar_sc_decode_llrs",
    "soft_demap_psk_word_llrs",
]
