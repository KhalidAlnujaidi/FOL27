"""Short-block LDPC and Polar codebooks for the matched-bandwidth FEC baseline.

All codebooks live in R^8 (4 complex IQ channel uses) with unit-energy words,
matching the S^7 semantic constellation and the BCH/RS baselines exactly.

- LDPC [16,11] over GF(2) + 16-QAM (16 coded bits / 4 complex symbols)
- LDPC [20,11] over GF(2) + 32-QAM (20 coded bits / 4 complex symbols)
- LDPC [24,11] over GF(2) + 64-QAM (24 coded bits / 4 complex symbols)
- Polar [16,11] (Arikan transform, 5 frozen channels) + 16-QAM

The receiver in the comparison experiment uses the exact codebook Gaussian
likelihood over the 2,000 valid dictionary codewords (ML constrained-codebook
detection), which is at least as strong as bit-level BP/SC decoding, followed
by the same LM beam receiver as all other schemes.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .letters_eval import (
    _QAM16,
    _QAM32,
    _bits_to_qam_symbols,
    _symbols_to_real8,
    bch16_encode_bits11,
    rs53_encode_bits20,
)

# Parity-check matrices H (m x n) with full row rank; codewords satisfy H c^T=0.
# Their generator matrices are obtained by GF(2) RREF so the first 11 bits are
# the dictionary-index information bits.  Matrices were selected deterministically
# for their minimum distance (LDPC16 dmin=3, LDPC20 dmin=4, LDPC24 dmin=6).
_H_LDPC16 = np.asarray(
    [
        [1, 0, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1],
        [0, 0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0],
        [0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1],
        [1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1],
        [0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0],
    ],
    dtype=np.uint8,
)

_H_LDPC20 = np.asarray(
    [
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 0],
        [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0],
        [1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1],
        [0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0],
    ],
    dtype=np.uint8,
)

_H_LDPC24 = np.asarray(
    [
        [0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
        [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0],
        [0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 0],
        [0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0],
        [0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1],
        [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
        [0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0],
        [1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0],
    ],
    dtype=np.uint8,
)

def _gf2_rref(H: np.ndarray) -> tuple[np.ndarray, list[int]]:
    M = np.asarray(H, dtype=np.uint8).copy() % 2
    m, n = M.shape
    piv: list[int] = []
    r = 0
    for c in range(n):
        if r >= m:
            break
        candidates = np.flatnonzero(M[r:, c])
        if candidates.size == 0:
            continue
        p = r + int(candidates[0])
        if p != r:
            M[[r, p]] = M[[p, r]]
        for i in range(m):
            if i != r and M[i, c]:
                M[i] ^= M[r]
        piv.append(c)
        r += 1
    return M, piv


def _systematic_encoder(H: np.ndarray) -> dict:
    Hr, piv = _gf2_rref(H)
    m, n = H.shape
    if len(piv) != m:
        raise ValueError("Parity-check matrix is not full row rank")
    free = [c for c in range(n) if c not in piv]
    A = Hr[:, free]
    return {
        "H": np.asarray(H, dtype=np.uint8),
        "piv": piv,
        "free": free,
        "A": A,
        "n": n,
        "k": len(free),
        "m": m,
    }


_ENCODERS = {
    "ldpc16": _systematic_encoder(_H_LDPC16),
    "ldpc20": _systematic_encoder(_H_LDPC20),
    "ldpc24": _systematic_encoder(_H_LDPC24),
}


def ldpc_encode_bits(key: str, info_bits: Sequence[int]) -> np.ndarray:
    enc = _ENCODERS[key]
    bits = np.asarray(info_bits, dtype=np.uint8).reshape(-1)
    if bits.size != enc["k"]:
        raise ValueError(f"{key} expects {enc['k']} info bits, got {bits.size}")
    cw = np.zeros(enc["n"], dtype=np.uint8)
    cw[enc["free"]] = bits
    cw[enc["piv"]] = (enc["A"] @ bits) % 2
    return cw


def _int_to_bits11(index11: int) -> np.ndarray:
    v = int(index11) % 2048
    return np.asarray([(v >> (10 - j)) & 1 for j in range(11)], dtype=np.uint8)


def ldpc_encode_index(key: str, index11: int) -> np.ndarray:
    return ldpc_encode_bits(key, _int_to_bits11(index11))


def _polar_bhattacharyya_order(N: int = 16, p: float = 0.5) -> list[int]:
    z = np.asarray([p], dtype=np.float64)
    while z.size < N:
        new = np.empty(z.size * 2, dtype=np.float64)
        new[0::2] = np.clip(2.0 * z - z * z, 0.0, 1.0)
        new[1::2] = z * z
        z = new
    # smallest Bhattacharyya parameter = most reliable channels
    return [int(i) for i in np.argsort(z)]


def _polar_matrix(N: int = 16) -> np.ndarray:
    F = np.asarray([[1, 0], [1, 1]], dtype=np.uint8)
    G = np.asarray([[1]], dtype=np.uint8)
    while G.shape[0] < N:
        G = np.kron(G, F) % 2
    return G


_POLAR_N = 16
_POLAR_K = 11
_POLAR_INFO = sorted(_polar_bhattacharyya_order(_POLAR_N, 0.5)[:_POLAR_K])
_POLAR_G = _polar_matrix(_POLAR_N)


def polar_encode_bits11(index11: int) -> np.ndarray:
    data = _int_to_bits11(index11)
    u = np.zeros(_POLAR_N, dtype=np.uint8)
    u[_POLAR_INFO] = data
    return (u @ _POLAR_G) % 2


def _qam64_coords() -> np.ndarray:
    rows = []
    for x in (-7, -5, -3, -1, 1, 3, 5, 7):
        for y in (-7, -5, -3, -1, 1, 3, 5, 7):
            rows.append((float(x), float(y)))
    arr = np.asarray(rows, dtype=np.float64)
    # normalize so average symbol energy is 1; word normalization is applied later
    return arr / math.sqrt(42.0)


_QAM64 = _qam64_coords()

# Collision-free rectangular QAM grids with slightly incommensurate I/Q
# spacing.  With standard uniform QAM, two distinct symbol sequences can be
# scalar multiples (e.g. all-inner vs all-corner symbols) and therefore become
# identical after unit-energy word normalisation; these grids eliminate that
# scale ambiguity while preserving the QAM packing geometry.
_QAM16_ND = np.asarray(
    [(float(x), float(y)) for x in (-3, -1, 1, 3) for y in (-3.17, -1.03, 1.03, 3.17)],
    dtype=np.float64,
)
_QAM32_ND = np.asarray(
    [
        (float(x), float(y))
        for x in (-5, -3, -1, 1, 3, 5)
        for y in (-5.19, -3.07, -1.02, 1.02, 3.07, 5.19)
        if not (abs(x) == 5 and abs(y) > 5.0)
    ],
    dtype=np.float64,
)
_QAM64_ND = np.asarray(
    [
        (float(x), float(y))
        for x in (-7, -5, -3, -1, 1, 3, 5, 7)
        for y in (-7.23, -5.11, -3.04, -1.01, 1.01, 3.04, 5.11, 7.23)
    ],
    dtype=np.float64,
)


def _bits_to_qam(bits: np.ndarray, bits_per_symbol: int, qam: np.ndarray) -> np.ndarray:
    b = np.asarray(bits, dtype=np.uint8)
    if b.size % bits_per_symbol != 0:
        raise ValueError("bit count not divisible by bits/symbol")
    nsym = b.size // bits_per_symbol
    out = np.zeros(nsym, dtype=np.complex128)
    for si in range(nsym):
        val = 0
        for j in range(bits_per_symbol):
            val = (val << 1) | int(b[si * bits_per_symbol + j])
        p = qam[val]
        out[si] = p[0] + 1j * p[1]
    return out


def ldpc16_word_symbols(index11: int) -> np.ndarray:
    bits = ldpc_encode_index("ldpc16", index11)
    syms = _bits_to_qam(bits, 4, _QAM16_ND)
    return _symbols_to_real8(syms)


def ldpc20_word_symbols(index11: int) -> np.ndarray:
    bits = ldpc_encode_index("ldpc20", index11)
    syms = _bits_to_qam(bits, 5, _QAM32_ND)
    return _symbols_to_real8(syms)


def ldpc24_word_symbols(index11: int) -> np.ndarray:
    bits = ldpc_encode_index("ldpc24", index11)
    syms = _bits_to_qam(bits, 6, _QAM64_ND)
    return _symbols_to_real8(syms)


def polar16_word_symbols(index11: int) -> np.ndarray:
    bits = polar_encode_bits11(index11)
    syms = _bits_to_qam(bits, 4, _QAM16_ND)
    return _symbols_to_real8(syms)


def bch16_nd_word_symbols(index11: int) -> np.ndarray:
    bits = bch16_encode_bits11(index11)
    syms = _bits_to_qam(bits, 4, _QAM16_ND)
    return _symbols_to_real8(syms)


def rs53_nd_word_symbols(index11: int) -> np.ndarray:
    bits = rs53_encode_bits20(index11)
    syms = _bits_to_qam(bits, 5, _QAM32_ND)
    return _symbols_to_real8(syms)


def build_bch16_nd_codebook(vocab_size: int) -> np.ndarray:
    return np.asarray(
        [bch16_nd_word_symbols(i % 2048) for i in range(vocab_size)], dtype=np.float32
    )


def build_rs53_nd_codebook(vocab_size: int) -> np.ndarray:
    return np.asarray(
        [rs53_nd_word_symbols(i % 2048) for i in range(vocab_size)], dtype=np.float32
    )


def build_ldpc16_codebook(vocab_size: int) -> np.ndarray:
    return np.asarray(
        [ldpc16_word_symbols(i % 2048) for i in range(vocab_size)], dtype=np.float32
    )


def build_ldpc20_codebook(vocab_size: int) -> np.ndarray:
    return np.asarray(
        [ldpc20_word_symbols(i % 2048) for i in range(vocab_size)], dtype=np.float32
    )


def build_ldpc24_codebook(vocab_size: int) -> np.ndarray:
    return np.asarray(
        [ldpc24_word_symbols(i % 2048) for i in range(vocab_size)], dtype=np.float32
    )


def build_polar16_codebook(vocab_size: int) -> np.ndarray:
    return np.asarray(
        [polar16_word_symbols(i % 2048) for i in range(vocab_size)], dtype=np.float32
    )


def code_min_distance(key: str) -> int:
    if key == "polar16":
        bits = np.asarray(
            [polar_encode_bits11(i) for i in range(2048)], dtype=np.uint8
        )
        return int(bits[1:].sum(axis=1).min())
    enc = _ENCODERS[key]
    cws = np.asarray(
        [ldpc_encode_index(key, i) for i in range(2048)], dtype=np.uint8
    )
    return int(cws[1:].sum(axis=1).min())


def fec_metadata_ldpc_polar(vocab_size: int = 2000) -> dict:
    bits_word = math.log2(vocab_size)
    base = {
        "real_dims": 8,
        "complex_channel_uses": 4.0,
        "energy_per_word": 1.0,
        "energy_per_real_dim": 1.0 / 8.0,
        "effective_source_bits_per_word": bits_word,
        "effective_bpcu": bits_word / 4.0,
    }
    specs = {
        "ldpc16": {
            "name": "LDPC [16,11] + 16-QAM (collision-free I/Q)",
            "code": "Systematic LDPC [16,11] over GF(2), sparse full-rank H",
            "modulation": "16-QAM (4 complex symbols/word)",
            "data_bits": 11,
            "coded_bits": 16,
            "dmin": code_min_distance("ldpc16"),
        },
        "ldpc20": {
            "name": "LDPC [20,11] + 32-QAM (collision-free I/Q)",
            "code": "Systematic LDPC [20,11] over GF(2), sparse full-rank H",
            "modulation": "32-QAM cross (4 complex symbols/word)",
            "data_bits": 11,
            "coded_bits": 20,
            "dmin": code_min_distance("ldpc20"),
        },
        "ldpc24": {
            "name": "LDPC [24,11] + 64-QAM (collision-free I/Q)",
            "code": "Systematic LDPC [24,11] over GF(2), sparse full-rank H",
            "modulation": "64-QAM (4 complex symbols/word)",
            "data_bits": 11,
            "coded_bits": 24,
            "dmin": code_min_distance("ldpc24"),
        },
        "polar16": {
            "name": "Polar [16,11] + 16-QAM (collision-free I/Q)",
            "code": "Arikan polar [16,11], 5 frozen channels (BEC p=0.5 order)",
            "modulation": "16-QAM (4 complex symbols/word)",
            "data_bits": 11,
            "coded_bits": 16,
            "dmin": code_min_distance("polar16"),
        },
    }
    out = {}
    for k, v in specs.items():
        out[k] = {"key": k, **v, **base}
    return out


# Constant-modulus PSK grids for the standard bit-level decoder baseline.
# Because every symbol has identical magnitude, unit-energy word normalisation
# is a fixed global scale and a standard soft demapper needs no per-word AGC
# estimate.  (QAM codebooks above use per-word norms only for oracle ML.)
def _psk_grid(bits_per_symbol: int) -> np.ndarray:
    M = 1 << int(bits_per_symbol)
    ang = 2.0 * math.pi * np.arange(M, dtype=np.float64) / float(M)
    return np.stack([np.cos(ang), np.sin(ang)], axis=1) * (1.0 / math.sqrt(2.0))


_PSK16 = _psk_grid(4)
_PSK32 = _psk_grid(5)
_PSK64 = _psk_grid(6)


def _psk_word_symbols(bits: np.ndarray, bps: int, grid: np.ndarray) -> np.ndarray:
    b = np.asarray(bits, dtype=np.uint8)
    nsym = b.size // bps
    syms = np.zeros(nsym, dtype=np.complex128)
    for si in range(nsym):
        val = 0
        for j in range(bps):
            val = (val << 1) | int(b[si * bps + j])
        p = grid[val]
        # p is unit complex? grid real/imag with magnitude 1/sqrt(2)? wait
        syms[si] = p[0] + 1j * p[1]
    return _symbols_to_real8(syms)


# Grid above has unit-energy real/imag? cos/sin magnitude 1; p=(cos/√2,sin/√2)
# gives |complex p| = 1/√2; multiply by √2 for unit-modulus complex symbols.
_PSK16 = _psk_grid(4) * math.sqrt(2.0)
_PSK32 = _psk_grid(5) * math.sqrt(2.0)
_PSK64 = _psk_grid(6) * math.sqrt(2.0)


def _psk_builtin(bits: np.ndarray, bps: int, grid: np.ndarray) -> np.ndarray:
    b = np.asarray(bits, dtype=np.uint8)
    nsym = b.size // bps
    syms = np.zeros(nsym, dtype=np.complex128)
    for si in range(nsym):
        val = 0
        for j in range(bps):
            val = (val << 1) | int(b[si * bps + j])
        p = grid[val]
        syms[si] = p[0] + 1j * p[1]
    return _symbols_to_real8(syms)


def ldpc16_psk_word(index11: int) -> np.ndarray:
    return _psk_builtin(ldpc_encode_index("ldpc16", index11), 4, _PSK16)


def ldpc20_psk_word(index11: int) -> np.ndarray:
    return _psk_builtin(ldpc_encode_index("ldpc20", index11), 5, _PSK32)


def ldpc24_psk_word(index11: int) -> np.ndarray:
    return _psk_builtin(ldpc_encode_index("ldpc24", index11), 6, _PSK64)


def polar16_psk_word(index11: int) -> np.ndarray:
    return _psk_builtin(polar_encode_bits11(index11), 4, _PSK16)


def build_ldpc16_psk_codebook(vocab_size: int) -> np.ndarray:
    return np.asarray([ldpc16_psk_word(i % 2048) for i in range(vocab_size)], dtype=np.float32)


def build_ldpc20_psk_codebook(vocab_size: int) -> np.ndarray:
    return np.asarray([ldpc20_psk_word(i % 2048) for i in range(vocab_size)], dtype=np.float32)


def build_ldpc24_psk_codebook(vocab_size: int) -> np.ndarray:
    return np.asarray([ldpc24_psk_word(i % 2048) for i in range(vocab_size)], dtype=np.float32)


def build_polar16_psk_codebook(vocab_size: int) -> np.ndarray:
    return np.asarray([polar16_psk_word(i % 2048) for i in range(vocab_size)], dtype=np.float32)


__all__ = [
    "build_bch16_nd_codebook",
    "build_ldpc16_codebook",
    "build_ldpc16_psk_codebook",
    "build_ldpc20_psk_codebook",
    "build_ldpc24_psk_codebook",
    "build_polar16_psk_codebook",
    "build_ldpc20_codebook",
    "build_ldpc24_codebook",
    "build_polar16_codebook",
    "build_rs53_nd_codebook",
    "code_min_distance",
    "fec_metadata_ldpc_polar",
    "ldpc_encode_bits",
    "ldpc_encode_index",
    "ldpc16_word_symbols",
    "ldpc20_word_symbols",
    "ldpc24_word_symbols",
    "polar_encode_bits11",
    "polar16_word_symbols",
]
