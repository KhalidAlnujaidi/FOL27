"""Sprint 3: hybrid split-brain burst frame.

Frame (152 complex symbols, total energy 38 at uniform 0.25/symbol):
  [ Zadoff-Chu preamble: 32 sym ] [ hard header: 96 QPSK sym = 192 coded bits ]
  [ semantic sphere payload: 6 words x 4 complex sym = 24 sym ]

Hard header:
  16 payload bits = 6-bit node ID + 5-bit grid sector + 1-bit emergency status
  + 4-bit polarity/negation guard flags (negation, positive, negative, hazard/critical)
  + 4-bit CRC (x^4+x+1) -> 20 protected information bits
  split into blocks (7,7,6) bits, each block encoded with a length-64
  biorthogonal Hadamard code (d_min=32, soft correlation ML decode).
Total coded bits = 192 -> 96 QPSK symbols (2 bits/symbol).

Matched full-message digital baseline uses the same 152-symbol, energy-38 burst:
  [ same 32-symbol preamble ] + 5x repetition of 6 x Polar[16,11]/16-QAM words.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .channel_sim import snr_to_sigma
from .impairments import (
    complex_words_to_real8,
    real8_to_complex_words,
    zadoff_chu,
)
from .semantic_receiver import soft_beam_decode_phrase

PREAMBLE_LEN = 32
HEADER_PAYLOAD_BITS = 16
HEADER_CRC_BITS = 4
HEADER_INFO_BITS = 20
HEADER_BLOCKS = (7, 7, 6)
HEADER_CODED_BITS = 192
HEADER_SYMBOLS = 96
SEMANTIC_WORDS = 6
SEMANTIC_SYMBOLS = 24
TOTAL_SYMBOLS = PREAMBLE_LEN + HEADER_SYMBOLS + SEMANTIC_SYMBOLS
SYMBOL_AMPLITUDE = 0.5  # |s|^2 = 0.25, same average energy as word symbols
PREAMBLE = zadoff_chu(PREAMBLE_LEN, root=1) * SYMBOL_AMPLITUDE


def _hadamard(n: int = 64) -> np.ndarray:
    H = np.asarray([[1]], dtype=np.int8)
    while H.shape[0] < n:
        H = np.kron(H, np.asarray([[1, 1], [1, -1]], dtype=np.int8))
    return H.astype(np.int8)


HADAMARD64 = _hadamard(64)
HADAMARD32 = _hadamard(32)  # retained for reference/back-compat


def _bits_to_int(bits: Sequence[int]) -> int:
    v = 0
    for b in bits:
        v = (v << 1) | (int(b) & 1)
    return v


def _int_to_bits(v: int, n: int) -> list[int]:
    return [int((int(v) >> (n - 1 - i)) & 1) for i in range(n)]


def crc4_bits(payload_bits: Sequence[int]) -> list[int]:
    """CRC-4 with generator x^4 + x + 1 over payload bits (MSB first)."""
    reg = 0
    for b in payload_bits:
        top = (reg >> 3) & 1
        reg = ((reg << 1) & 0xF) ^ (0x3 if (top ^ (int(b) & 1)) else 0x0)
    return _int_to_bits(reg, 4)


def make_header_payload(node_id: int, sector: int, status: int,
                        polarity_flags: int = 0) -> np.ndarray:
    """16 payload bits: [6-bit node][5-bit sector][1-bit status][4 guard bits]."""
    node_id = int(node_id) % 64
    sector = int(sector) % 32
    status = int(status) & 1
    flags = int(polarity_flags) & 0xF
    return np.asarray(
        _int_to_bits(node_id, 6) + _int_to_bits(sector, 5) + [status]
        + _int_to_bits(flags, 4),
        dtype=np.uint8,
    )


def header_info_bits(payload12: Sequence[int]) -> np.ndarray:
    p = [int(b) & 1 for b in payload12]
    if len(p) != HEADER_PAYLOAD_BITS:
        raise ValueError(f"expected {HEADER_PAYLOAD_BITS} payload bits")
    return np.asarray(p + crc4_bits(p), dtype=np.uint8)


def h_encode_block(bits: Sequence[int], k: int) -> np.ndarray:
    """Encode k bits (up to 7) as length-64 biorthogonal Hadamard."""
    b = [int(x) & 1 for x in bits]
    if len(b) != k:
        raise ValueError(f"block expects {k} bits")
    idx = _bits_to_int(b[:-1])
    sign = b[-1]
    row = HADAMARD64[idx].copy()
    if sign:
        row = -row
    return (row < 0).astype(np.uint8)


def header_encode_coded_bits(payload12: Sequence[int]) -> np.ndarray:
    info = header_info_bits(payload12)
    blocks = []
    pos = 0
    for k in HEADER_BLOCKS:
        blocks.append(h_encode_block(info[pos:pos + k], k))
        pos += k
    return np.concatenate(blocks).astype(np.uint8)


def bits_to_qpsk_symbols(coded_bits: Sequence[int], amplitude: float = SYMBOL_AMPLITUDE) -> np.ndarray:
    b = np.asarray(coded_bits, dtype=np.uint8).reshape(-1)
    if b.size % 2:
        raise ValueError("QPSK requires even coded bits")
    pairs = b.reshape(-1, 2)
    scale = amplitude / math.sqrt(2.0)
    re = (1.0 - 2.0 * pairs[:, 0].astype(np.float64)) * scale
    im = (1.0 - 2.0 * pairs[:, 1].astype(np.float64)) * scale
    return re + 1j * im


def header_encode_symbols(payload12: Sequence[int]) -> np.ndarray:
    return bits_to_qpsk_symbols(header_encode_coded_bits(payload12))


def qpsk_symbols_to_soft_bits(symbols: np.ndarray) -> np.ndarray:
    s = np.asarray(symbols, dtype=np.complex128).reshape(-1)
    out = np.empty(2 * s.size, dtype=np.float64)
    out[0::2] = s.real
    out[1::2] = s.imag
    return out


def h_decode_block(soft: np.ndarray, k: int) -> tuple[list[int], float]:
    # Soft values are positive for bit 0, negative for bit 1.
    n_rows = 1 << (k - 1)
    corr = HADAMARD64[:n_rows] @ np.asarray(soft, dtype=np.float64)
    idx = int(np.argmax(np.abs(corr)))
    sign = 1 if corr[idx] < 0 else 0
    bits = _int_to_bits(idx, k - 1) + [sign]
    margin = float(abs(corr[idx]) - np.sort(np.abs(corr))[-2]) if n_rows > 1 else float(abs(corr[idx]))
    return bits, margin


def header_decode_symbols(
    header_symbols: np.ndarray,
) -> dict:
    """Decode 96 header QPSK symbols with soft Hadamard correlation + CRC."""
    s = np.asarray(header_symbols, dtype=np.complex128).reshape(-1)
    if s.size != HEADER_SYMBOLS:
        raise ValueError(f"expected {HEADER_SYMBOLS} header symbols, got {s.size}")
    soft = qpsk_symbols_to_soft_bits(s)
    info: list[int] = []
    pos = 0
    margins = []
    for k in HEADER_BLOCKS:
        block_soft = soft[pos:pos + 64]  # length-64 block = 32 QPSK symbols
        bits, margin = h_decode_block(block_soft, k)
        info.extend(bits)
        margins.append(margin)
        pos += 64
    payload = np.asarray(info[:HEADER_PAYLOAD_BITS], dtype=np.uint8)
    crc_rx = np.asarray(info[HEADER_PAYLOAD_BITS:HEADER_INFO_BITS], dtype=np.uint8)
    crc_ok = list(crc_rx) == crc4_bits(list(payload))
    return {
        "payload_bits": payload,
        "crc_received": crc_rx,
        "crc_ok": bool(crc_ok),
        "info_bits": np.asarray(info, dtype=np.uint8),
        "margins": margins,
    }


def preamble_metric(rx: np.ndarray, preamble: np.ndarray = PREAMBLE) -> float:
    a = np.asarray(rx, dtype=np.complex128).reshape(-1)
    P = len(preamble)
    if a.size < P:
        return 0.0
    seg = a[:P]
    num = abs(np.sum(seg * np.conj(preamble)))
    den = math.sqrt(
        max(float(np.sum(np.abs(seg) ** 2)), 1e-30)
        * max(float(np.sum(np.abs(preamble) ** 2)), 1e-30)
    )
    return float(num / den)


def detect_sync(rx: np.ndarray, *, threshold: float = 0.30) -> tuple[bool, float]:
    rho = preamble_metric(rx)
    return bool(rho >= threshold), rho


def estimate_phase_from_preamble(rx: np.ndarray) -> float:
    P = PREAMBLE_LEN
    c = np.sum(np.asarray(rx[:P], dtype=np.complex128) * np.conj(PREAMBLE))
    return float(np.angle(c))


def build_hybrid_tx(codebook: np.ndarray, word_ids: Sequence[int],
                    payload12: Sequence[int]) -> np.ndarray:
    cb = np.asarray(codebook, dtype=np.float64)
    ids = np.asarray(word_ids, dtype=np.int64)
    if ids.size < 1:
        raise ValueError("hybrid payload requires at least one word")
    header = header_encode_symbols(payload12)
    payload = real8_to_complex_words(cb[ids]).reshape(-1)
    return np.concatenate([PREAMBLE, header, payload]).astype(np.complex128)


def build_digital_tx(digital_codebook: np.ndarray, word_ids: Sequence[int],
                     repeats: int = 5) -> np.ndarray:
    cb = np.asarray(digital_codebook, dtype=np.float64)
    ids = np.asarray(word_ids, dtype=np.int64)
    if ids.size != SEMANTIC_WORDS:
        raise ValueError(f"digital baseline requires {SEMANTIC_WORDS} words")
    data = real8_to_complex_words(cb[ids]).reshape(-1)  # 24 symbols
    frame = [PREAMBLE]
    for _ in range(int(repeats)):
        frame.append(data)
    return np.concatenate(frame).astype(np.complex128)


def add_awgn_frame(tx: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    sigma = float(snr_to_sigma(snr_db))
    noise = sigma * (
        rng.normal(size=tx.size) + 1j * rng.normal(size=tx.size)
    )
    return tx + noise


def estimate_sigma_from_frame_preamble(frame_symbols: np.ndarray) -> float:
    """Estimate per-real-dim sigma from the known preamble of a frame.

    Uses preamble-based phase/gain alignment; returns the RMS real-equivalent
    noise sigma (complex residual variance / 2, square-rooted).
    """
    z = np.asarray(frame_symbols, dtype=np.complex128).reshape(-1)
    P = PREAMBLE_LEN
    if z.size < P:
        return 0.0
    p = PREAMBLE
    seg = z[:P]
    phase = estimate_phase_from_preamble(z)
    seg_c = seg * np.exp(-1j * phase)
    gain = complex(np.sum(seg_c * np.conj(p)) / max(float(np.sum(np.abs(p) ** 2)), 1e-15))
    if abs(gain) < 1e-9:
        gain = 1.0 + 0j
    resid = seg_c / gain - p
    var_c = float(np.mean(np.abs(resid) ** 2))
    return float(math.sqrt(max(var_c / 2.0, 1e-12)))


def preamble_half_metrics(frame_symbols: np.ndarray) -> tuple[float, float]:
    """Normalized correlation on first/second halves of the preamble."""
    z = np.asarray(frame_symbols, dtype=np.complex128).reshape(-1)
    P = PREAMBLE_LEN
    if z.size < P:
        return 0.0, 0.0
    h = P // 2
    out = []
    for a, b in ((0, h), (h, P)):
        seg = z[a:b]
        p = PREAMBLE[a:b]
        num = abs(np.sum(seg * np.conj(p)))
        den = math.sqrt(max(float(np.sum(np.abs(seg) ** 2)), 1e-30)
                        * max(float(np.sum(np.abs(p) ** 2)), 1e-30))
        out.append(float(num / den))
    return out[0], out[1]


def detect_sync_two_stage(
    frame_symbols: np.ndarray,
    *,
    threshold_full: float = 0.30,
    threshold_half: float = 0.22,
) -> tuple[bool, dict]:
    """Two-stage preamble confirmation: full correlation + both half checks."""
    full = preamble_metric(frame_symbols)
    h1, h2 = preamble_half_metrics(frame_symbols)
    ok = (full >= threshold_full and h1 >= threshold_half and h2 >= threshold_half)
    return bool(ok), {"full": float(full), "half1": float(h1), "half2": float(h2)}


def decode_hybrid_symbols(
    frame_symbols: np.ndarray,
    codebook: np.ndarray,
    lm_scorer,
    sigma: float,
    *,
    lm_weight: float = 0.5,
    beam_width: int = 8,
    top_k: int = 15,
    sync_threshold: float = 0.30,
    phase_sync: bool = False,
) -> dict:
    """Decode an already symbol-synchronized hybrid frame at known sigma.

    Used by the audio/SDR receiver after matched filtering, timing recovery,
    CFO/phase/gain equalization.  If ``phase_sync`` is True, additional phase
    correction from the preamble is applied here.
    """
    z = np.asarray(frame_symbols, dtype=np.complex128).copy()
    payload_symbols = z.size - PREAMBLE_LEN - HEADER_SYMBOLS
    if payload_symbols <= 0 or payload_symbols % 4 != 0:
        raise ValueError(
            f"invalid frame length {z.size}: expected preamble+header+4*n_words"
        )
    n_words = payload_symbols // 4
    synced, rho = detect_sync(z, threshold=sync_threshold)
    if phase_sync:
        ph = estimate_phase_from_preamble(z)
        z = z * np.exp(-1j * ph)
    header_rx = z[PREAMBLE_LEN : PREAMBLE_LEN + HEADER_SYMBOLS]
    h = header_decode_symbols(header_rx)
    payload_rx = z[PREAMBLE_LEN + HEADER_SYMBOLS :]
    y_real = complex_words_to_real8(payload_rx.reshape(n_words, 4))
    dec = soft_beam_decode_phrase(
        y_real, codebook, lm_scorer, float(sigma),
        lm_weight=lm_weight, beam_width=beam_width, top_k=top_k,
    )
    return {
        "synced": bool(synced),
        "sync_metric": rho,
        "header_decode": h,
        "header_ok": bool(h["crc_ok"]),
        "decoded": dec,
        "n_words": int(n_words),
    }


def decode_hybrid_rx(
    rx: np.ndarray,
    codebook: np.ndarray,
    lm_scorer,
    snr_db: float,
    *,
    lm_weight: float = 0.5,
    beam_width: int = 8,
    top_k: int = 15,
    sync_threshold: float = 0.30,
    phase_sync: bool = True,
) -> dict:
    sigma = float(snr_to_sigma(snr_db))
    z = np.asarray(rx, dtype=np.complex128).copy()
    if phase_sync:
        ph = estimate_phase_from_preamble(z)
        z = z * np.exp(-1j * ph)
    # decode_hybrid_symbols with phase_sync=False because already corrected.
    return decode_hybrid_symbols(
        z, codebook, lm_scorer, sigma,
        lm_weight=lm_weight, beam_width=beam_width, top_k=top_k,
        sync_threshold=sync_threshold, phase_sync=False,
    )


def decode_digital_rx(
    rx: np.ndarray,
    digital_codebook: np.ndarray,
    lm_scorer,
    snr_db: float,
    *,
    repeats: int = 3,
    lm_weight: float = 0.5,
    beam_width: int = 8,
    top_k: int = 15,
    sync_threshold: float = 0.30,
    phase_sync: bool = True,
) -> dict:
    sigma = float(snr_to_sigma(snr_db))
    synced, rho = detect_sync(rx, threshold=sync_threshold)
    z = np.asarray(rx, dtype=np.complex128).copy()
    if phase_sync:
        ph = estimate_phase_from_preamble(z)
        z = z * np.exp(-1j * ph)
    data = z[PREAMBLE_LEN : PREAMBLE_LEN + repeats * SEMANTIC_WORDS * 4]
    blocks = data.reshape(repeats, SEMANTIC_WORDS * 4)
    avg = np.mean(blocks, axis=0)
    y_real = complex_words_to_real8(avg.reshape(SEMANTIC_WORDS, 4))
    sigma_eff = sigma / math.sqrt(float(repeats))
    dec = soft_beam_decode_phrase(
        y_real, digital_codebook, lm_scorer, sigma_eff,
        lm_weight=lm_weight, beam_width=beam_width, top_k=top_k,
    )
    return {
        "synced": bool(synced),
        "sync_metric": rho,
        "decoded": dec,
    }


__all__ = [
    "HADAMARD32",
    "HADAMARD64",
    "HEADER_BLOCKS",
    "HEADER_CODED_BITS",
    "HEADER_CRC_BITS",
    "HEADER_INFO_BITS",
    "HEADER_PAYLOAD_BITS",
    "HEADER_SYMBOLS",
    "PREAMBLE",
    "PREAMBLE_LEN",
    "SEMANTIC_SYMBOLS",
    "SEMANTIC_WORDS",
    "SYMBOL_AMPLITUDE",
    "TOTAL_SYMBOLS",
    "add_awgn_frame",
    "bits_to_qpsk_symbols",
    "build_digital_tx",
    "build_hybrid_tx",
    "crc4_bits",
    "decode_digital_rx",
    "decode_hybrid_rx",
    "decode_hybrid_symbols",
    "detect_sync",
    "detect_sync_two_stage",
    "estimate_sigma_from_frame_preamble",
    "preamble_half_metrics",
    "estimate_phase_from_preamble",
    "h_decode_block",
    "h_encode_block",
    "header_decode_symbols",
    "header_encode_coded_bits",
    "header_encode_symbols",
    "header_info_bits",
    "make_header_payload",
    "preamble_metric",
    "qpsk_symbols_to_soft_bits",
]
