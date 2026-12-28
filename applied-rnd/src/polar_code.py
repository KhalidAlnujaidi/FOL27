"""Bit-level short-block Polar + CRC8 packet for a stronger digital baseline.

Code: systematic-information Polar code, N=256, K=74 (66 payload bits for
6 x 11-bit word indices + 8-bit CRC), rate 74/256, designed for the
non-systematic Arikan transform G = F^{otimes 8}.  The first 240 coded bits
are transmitted over 120 QPSK symbols (same 152-symbol / energy-38 burst as
the hybrid frame after the shared 32-symbol preamble); the last 16 coded bits
are punctured with known erasure LLR=0 at the receiver.

Decoder: successive-cancellation list (SCL) decoder with CRC8-aided path
selection.  This is a bit-level packet (not a word-level QAM codebook), as a
stronger matched-budget baseline to the split-brain hybrid frame.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .hybrid_frame import PREAMBLE, PREAMBLE_LEN, SYMBOL_AMPLITUDE, detect_sync, estimate_phase_from_preamble

N_POLAR = 256
PUNCTURE = 16
N_CODED_TX = N_POLAR - PUNCTURE  # 240 coded bits = 120 QPSK symbols
N_WORDS = 6
INFO_BITS_PER_WORD = 11
PAYLOAD_BITS = N_WORDS * INFO_BITS_PER_WORD  # 66
CRC_BITS = 8
K_INFO = PAYLOAD_BITS + CRC_BITS  # 74
QPSK_SYMBOLS = N_CODED_TX // 2  # 120
TOTAL_TX_SYMBOLS = PREAMBLE_LEN + QPSK_SYMBOLS  # 152
QPSK_SCALE = SYMBOL_AMPLITUDE / math.sqrt(2.0)


def _bhattacharyya_order(n: int = N_POLAR, p: float = 0.5) -> np.ndarray:
    z = np.asarray([p], dtype=np.float64)
    while z.size < n:
        new = np.empty(z.size * 2, dtype=np.float64)
        new[0::2] = np.clip(2.0 * z - z * z, 0.0, 1.0)
        new[1::2] = z * z
        z = new
    return np.argsort(z)  # most reliable (smallest Bhattacharyya) first


_RELIABILITY_ORDER = _bhattacharyya_order(N_POLAR, 0.5)
INFO_POSITIONS = np.sort(_RELIABILITY_ORDER[:K_INFO]).astype(np.int64)
_FROZEN = np.ones(N_POLAR, dtype=bool)
_FROZEN[INFO_POSITIONS] = False


def _polar_matrix(n: int = N_POLAR) -> np.ndarray:
    F = np.asarray([[1, 0], [1, 1]], dtype=np.uint8)
    G = np.asarray([[1]], dtype=np.uint8)
    while G.shape[0] < n:
        G = np.kron(G, F) % 2
    return G


_G = _polar_matrix(N_POLAR)


def int_to_bits(v: int, n: int) -> list[int]:
    return [int((int(v) >> (n - 1 - i)) & 1) for i in range(n)]


def bits_to_int(bits: Sequence[int]) -> int:
    v = 0
    for b in bits:
        v = (v << 1) | (int(b) & 1)
    return v


def crc8_bits(bits: Sequence[int]) -> list[int]:
    """CRC-8 polynomial 0x07 (x^8 + x^2 + x + 1), init 0, MSB-first."""
    crc = 0
    for b in bits:
        top = (crc >> 7) & 1
        crc = ((crc << 1) & 0xFF) ^ (0x07 if (top ^ (int(b) & 1)) else 0)
    return int_to_bits(crc, 8)


def words_to_payload_bits(words: Sequence[int]) -> np.ndarray:
    if len(words) != N_WORDS:
        raise ValueError(f"expected {N_WORDS} word indices")
    bits = []
    for w in words:
        bits.extend(int_to_bits(int(w) % 2048, INFO_BITS_PER_WORD))
    return np.asarray(bits, dtype=np.uint8)


def payload_bits_to_words(bits: Sequence[int]) -> list[int]:
    b = list(bits)
    return [bits_to_int(b[i * INFO_BITS_PER_WORD:(i + 1) * INFO_BITS_PER_WORD])
            for i in range(N_WORDS)]


def encode_words_to_info(words: Sequence[int]) -> np.ndarray:
    payload = words_to_payload_bits(words)
    crc = crc8_bits(payload)
    return np.concatenate([payload, np.asarray(crc, dtype=np.uint8)])


def polar_encode_info(info_bits: Sequence[int]) -> np.ndarray:
    info = np.asarray(info_bits, dtype=np.uint8).reshape(-1)
    if info.size != K_INFO:
        raise ValueError(f"expected {K_INFO} info bits, got {info.size}")
    u = np.zeros(N_POLAR, dtype=np.uint8)
    u[INFO_POSITIONS] = info
    c = (u @ _G) % 2
    return c.astype(np.uint8)


def encode_words_to_coded(words: Sequence[int]) -> np.ndarray:
    return polar_encode_info(encode_words_to_info(words))


def coded_bits_to_qpsk(coded_tx: Sequence[int], amplitude: float = SYMBOL_AMPLITUDE) -> np.ndarray:
    b = np.asarray(coded_tx, dtype=np.uint8).reshape(-1)
    if b.size != N_CODED_TX:
        raise ValueError(f"expected {N_CODED_TX} transmitted coded bits")
    pairs = b.reshape(-1, 2).astype(np.float64)
    scale = amplitude / math.sqrt(2.0)
    return ((1.0 - 2.0 * pairs[:, 0]) * scale
            + 1j * (1.0 - 2.0 * pairs[:, 1]) * scale)


def build_polar_packet_tx(words: Sequence[int]) -> np.ndarray:
    coded = encode_words_to_coded(words)
    tx_bits = coded[:N_CODED_TX]
    syms = coded_bits_to_qpsk(tx_bits)
    return np.concatenate([PREAMBLE, syms]).astype(np.complex128)


def qpsk_to_llrs(symbols: np.ndarray, sigma: float) -> np.ndarray:
    s = np.asarray(symbols, dtype=np.complex128).reshape(-1)
    if s.size != QPSK_SYMBOLS:
        raise ValueError(f"expected {QPSK_SYMBOLS} QPSK symbols, got {s.size}")
    sigma2 = max(float(sigma) ** 2, 1e-12)
    out = np.empty(2 * s.size, dtype=np.float64)
    # bit 0 maps to +A real, bit 1 to -A real; LLR = 2*A*y/sigma^2.
    out[0::2] = 2.0 * QPSK_SCALE * s.real / sigma2
    out[1::2] = 2.0 * QPSK_SCALE * s.imag / sigma2
    return out


def _f_llr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, a + b) - np.logaddexp(a, b)


def _g_llr(a: np.ndarray, b: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return b + (1.0 - 2.0 * beta.astype(np.float64)) * a


def _scl_decode_root(
    llr: np.ndarray,
    *,
    list_size: int = 8,
) -> tuple[list[np.ndarray], list[float]]:
    """SCL decoder returning candidate u arrays and path metrics."""
    L = max(1, int(list_size))
    frozen = _FROZEN

    def rec(states, stage: int, offset: int):
        n = 1 << stage
        if stage == 0:
            out = []
            for st in states:
                Lval = float(st["alpha"][0])
                if frozen[offset]:
                    bits = (0,)
                else:
                    bits = (0, 1)
                for b in bits:
                    pen = float(np.logaddexp(0.0, -(1.0 - 2.0 * b) * Lval))
                    ns = {
                        "u": st["u"].copy(),
                        "metric": st["metric"] + pen,
                        "saved": st["saved"],
                        "betas_left": st["betas_left"],
                    }
                    ns["u"][offset] = b
                    ns["beta"] = np.asarray([b], dtype=np.uint8)
                    out.append(ns)
            out.sort(key=lambda x: x["metric"])
            out = out[:L]
            betas = np.stack([o["beta"] for o in out], axis=0)
            return out, betas
        half = n // 2
        left_states = []
        for st in states:
            a = st["alpha"][:half]
            b = st["alpha"][half:]
            alpha_l = _f_llr(a, b)
            saved = dict(st["saved"])
            saved[stage] = st["alpha"]
            left_states.append({
                "u": st["u"], "metric": st["metric"],
                "alpha": alpha_l, "saved": saved,
                "betas_left": st["betas_left"],
            })
        states_l, betas_l = rec(left_states, stage - 1, offset)
        right_states = []
        for row, st in enumerate(states_l):
            node_alpha = st["saved"][stage]
            a = node_alpha[:half]
            b = node_alpha[half:]
            beta_l = betas_l[row]
            alpha_r = _g_llr(a, b, beta_l)
            bl_dict = dict(st["betas_left"])
            bl_dict[stage] = beta_l
            right_states.append({
                "u": st["u"], "metric": st["metric"],
                "alpha": alpha_r, "saved": st["saved"],
                "betas_left": bl_dict,
            })
        states_r, betas_r = rec(right_states, stage - 1, offset + half)
        out_states = []
        out_betas = []
        for row, st in enumerate(states_r):
            bl = st["betas_left"][stage]
            br = betas_r[row]
            beta = np.concatenate([bl ^ br, br]).astype(np.uint8)
            out_states.append(st)
            out_betas.append(beta)
        return out_states, np.stack(out_betas, axis=0)

    root_states = [{
        "u": np.zeros(N_POLAR, dtype=np.uint8),
        "metric": 0.0,
        "alpha": np.asarray(llr, dtype=np.float64),
        "saved": {},
        "betas_left": {},
    }]
    states, _ = rec(root_states, int(round(math.log2(N_POLAR))), 0)
    states.sort(key=lambda x: x["metric"])
    us = [st["u"] for st in states]
    metrics = [float(st["metric"]) for st in states]
    return us, metrics


def decode_llrs_to_words(
    llr: np.ndarray,
    *,
    list_size: int = 8,
) -> dict:
    """Decode punctured N=256 LLR vector (240 valid + 16 zero-erasure)."""
    L = np.asarray(llr, dtype=np.float64).reshape(-1)
    if L.size != N_POLAR:
        raise ValueError(f"expected {N_POLAR} LLRs, got {L.size}")
    us, metrics = _scl_decode_root(L, list_size=list_size)
    best = None
    for rank, (u, metric) in enumerate(zip(us, metrics)):
        info = u[INFO_POSITIONS].astype(np.uint8)
        payload = info[:PAYLOAD_BITS]
        crc_rx = info[PAYLOAD_BITS:]
        crc_ok = list(crc_rx) == crc8_bits(payload)
        words = payload_bits_to_words(payload)
        rec = {
            "crc_ok": bool(crc_ok),
            "words": words,
            "info_bits": info,
            "metric": metric,
            "rank": rank,
        }
        if crc_ok:
            return rec
        if best is None:
            best = rec
    return best


def decode_polar_packet_rx(
    rx: np.ndarray,
    sigma: float,
    *,
    list_size: int = 8,
    sync_threshold: float = 0.30,
    phase_sync: bool = True,
) -> dict:
    z = np.asarray(rx, dtype=np.complex128).reshape(-1)
    synced, rho = detect_sync(z, threshold=sync_threshold)
    if phase_sync:
        ph = estimate_phase_from_preamble(z)
        z = z * np.exp(-1j * ph)
    q = z[PREAMBLE_LEN:PREAMBLE_LEN + QPSK_SYMBOLS]
    llr_tx = qpsk_to_llrs(q, sigma)
    llr = np.zeros(N_POLAR, dtype=np.float64)
    llr[:N_CODED_TX] = llr_tx
    out = decode_llrs_to_words(llr, list_size=list_size)
    out["synced"] = bool(synced)
    out["sync_metric"] = float(rho)
    return out


__all__ = [
    "CRC_BITS",
    "INFO_BITS_PER_WORD",
    "INFO_POSITIONS",
    "K_INFO",
    "N_CODED_TX",
    "N_POLAR",
    "N_WORDS",
    "PAYLOAD_BITS",
    "PUNCTURE",
    "QPSK_SYMBOLS",
    "TOTAL_TX_SYMBOLS",
    "bits_to_int",
    "build_polar_packet_tx",
    "coded_bits_to_qpsk",
    "crc8_bits",
    "decode_llrs_to_words",
    "decode_polar_packet_rx",
    "encode_words_to_coded",
    "encode_words_to_info",
    "int_to_bits",
    "payload_bits_to_words",
    "polar_encode_info",
    "qpsk_to_llrs",
    "words_to_payload_bits",
]
