"""Digital baselines for Phase 2: BPSK/QPSK dictionary indices + FEC + ASCII.

Energy convention (shared with the analog constellations in channel_sim.py):
every transmitted word codeword has total energy E_s = 1 (unit norm over its
real channel uses), and per-word SNR is Es/N0 with AWGN per real dimension
N0/2 = 1/(2*SNR_lin).  Thus BPSK bit error probability is
Q(sqrt(2 * Eb/N0)) with Eb/N0 = SNR_lin / n_bits.

The 2,000-word vocabulary uses a 12-bit dictionary index (2^12 = 4,096).
Uncoded transmission sends 12 BPSK real dimensions (6 complex QPSK uses).
Hamming(7,4) FEC encodes each nibble (3 blocks) to 21 coded bits (10.5 complex
QPSK uses).  Hard-decision blocks correct one bit error per 7-bit block.
Decoded indices outside the vocabulary wrap deterministically modulo V,
forming a random-word garbage baseline at low SNR.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


def q_func(x: float | np.ndarray) -> float | np.ndarray:
    """Gaussian Q-function using erfc."""
    x_arr = np.asarray(x, dtype=np.float64)
    val = 0.5 * np.vectorize(math.erfc)(x_arr / math.sqrt(2.0))
    return float(val) if np.ndim(x) == 0 else val


def bpsk_ber(snr_db: float, n_bits: int) -> float:
    """Hard-decision BPSK BER for unit-energy word spread over n_bits dims."""
    snr_lin = 10.0 ** (snr_db / 10.0)
    return float(0.5 * math.erfc(math.sqrt(snr_lin / n_bits)))


def index_to_bits(indices: Sequence[int] | np.ndarray, n_bits: int = 12) -> np.ndarray:
    idx = np.asarray(indices, dtype=np.int64).reshape(-1)
    shifts = np.arange(n_bits - 1, -1, -1, dtype=np.int64)
    return ((idx[:, None] >> shifts[None, :]) & 1).astype(np.uint8)


def bits_to_index(bits: np.ndarray) -> np.ndarray:
    b = np.asarray(bits, dtype=np.int64)
    n_bits = b.shape[-1]
    weights = (1 << np.arange(n_bits - 1, -1, -1, dtype=np.int64))
    return (b * weights).sum(axis=-1)


def hamming74_encode_data(data_bits: np.ndarray) -> np.ndarray:
    """Encode nibbles (..., 4) into Hamming(7,4) codewords (..., 7)."""
    d = np.asarray(data_bits, dtype=np.uint8)
    d0, d1, d2, d3 = d[..., 0], d[..., 1], d[..., 2], d[..., 3]
    p1 = d0 ^ d1 ^ d3
    p2 = d0 ^ d2 ^ d3
    p4 = d1 ^ d2 ^ d3
    return np.stack([p1, p2, d0, p4, d1, d2, d3], axis=-1).astype(np.uint8)


def hamming74_decode_data(codewords: np.ndarray) -> np.ndarray:
    """Hard-decision Hamming(7,4) corrector returning nibbles (..., 4)."""
    c = np.asarray(codewords, dtype=np.uint8).copy()
    c0, c1, c2, c3, c4, c5, c6 = [c[..., i] for i in range(7)]
    s1 = c0 ^ c2 ^ c4 ^ c6
    s2 = c1 ^ c2 ^ c5 ^ c6
    s4 = c3 ^ c4 ^ c5 ^ c6
    err = s1.astype(np.int64) * 1 + s2.astype(np.int64) * 2 + s4.astype(np.int64) * 4
    for pos in range(1, 8):
        mask = err == pos
        c[..., pos - 1] ^= mask.astype(np.uint8)
    return np.stack([c[..., 2], c[..., 4], c[..., 5], c[..., 6]], axis=-1)


def hamming74_encode_bits(data_bits: np.ndarray) -> np.ndarray:
    """Encode a multiple-of-4 bit vector (..., 12) -> coded bits (..., 21)."""
    d = np.asarray(data_bits, dtype=np.uint8)
    n_data = d.shape[-1]
    assert n_data % 4 == 0
    blocks = d.reshape(d.shape[:-1] + (n_data // 4, 4))
    coded = hamming74_encode_data(blocks)
    return coded.reshape(d.shape[:-1] + (n_data * 7 // 4,))


def hamming74_decode_bits(coded_bits: np.ndarray) -> np.ndarray:
    c = np.asarray(coded_bits, dtype=np.uint8)
    n_coded = c.shape[-1]
    assert n_coded % 7 == 0
    blocks = c.reshape(c.shape[:-1] + (n_coded // 7, 7))
    decoded = hamming74_decode_data(blocks)
    return decoded.reshape(c.shape[:-1] + (n_coded * 4 // 7,))


def _bits_to_symbols(bits: np.ndarray) -> np.ndarray:
    """Map 0/1 bits to unit-norm BPSK real symbols (+1/-1)/sqrt(N)."""
    b = np.asarray(bits, dtype=np.float32)
    n = b.shape[-1]
    return ((2.0 * b - 1.0) / math.sqrt(n)).astype(np.float32)


@dataclass
class IndexScheme:
    name: str
    key: str
    vocab_size: int
    n_bits: int = 12
    fec: bool = False

    @property
    def data_bits(self) -> int:
        return self.n_bits

    @property
    def coded_bits(self) -> int:
        return (self.n_bits * 7 // 4) if self.fec else self.n_bits

    @property
    def real_dims(self) -> int:
        return self.coded_bits

    @property
    def channel_uses(self) -> float:
        """Complex IQ channel uses (2 real BPSK dimensions per complex use)."""
        return self.real_dims / 2.0

    @property
    def bits_per_symbol(self) -> float:
        # Real baseband BPSK is 1 bit/real dimension; pairing I/Q gives QPSK
        # at 2 bits per complex channel use.
        return 1.0

    @property
    def bits_per_complex_use(self) -> float:
        return 2.0

    @property
    def bits_per_word(self) -> int:
        return self.coded_bits

    @property
    def energy_per_word(self) -> float:
        return 1.0

    def metadata(self) -> dict:
        return {
            "key": self.key,
            "name": self.name,
            "kind": "digital",
            "modulation": "BPSK real baseband / equivalent QPSK on complex IQ pairs",
            "fec": "none" if not self.fec else "Hamming(7,4) hard-decision (t=1)",
            "data_bits_per_word": self.data_bits,
            "coded_bits_per_word": self.coded_bits,
            "bits_per_symbol_real": self.bits_per_symbol,
            "bits_per_complex_use": self.bits_per_complex_use,
            "real_channel_uses_per_word": self.real_dims,
            "complex_channel_uses_per_word": self.channel_uses,
            "energy_per_word": self.energy_per_word,
        }

    def encode_bits(self, indices: np.ndarray) -> np.ndarray:
        data = index_to_bits(indices, self.n_bits)
        coded = hamming74_encode_bits(data) if self.fec else data
        return _bits_to_symbols(coded)

    def decode_bits(self, received: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raw_bits = (np.asarray(received) > 0.0).astype(np.uint8)
        data_bits = hamming74_decode_bits(raw_bits) if self.fec else raw_bits
        raw_idx = bits_to_index(data_bits)
        mapped = raw_idx % self.vocab_size
        return mapped.astype(np.int64), raw_idx.astype(np.int64)

    def encode_batch(self, indices: np.ndarray) -> np.ndarray:
        return self.encode_bits(np.asarray(indices, dtype=np.int64))

    def decode_batch(self, received: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.decode_bits(received)


def build_index_schemes(vocab_size: int, n_bits: int = 12) -> dict[str, IndexScheme]:
    return {
        "digital_uncoded": IndexScheme(
            name="Digital Uncoded 12-bit Index (BPSK/QPSK)",
            key="digital_uncoded",
            vocab_size=vocab_size,
            n_bits=n_bits,
            fec=False,
        ),
        "digital_fec": IndexScheme(
            name="Digital 12-bit Index + Hamming(7,4) FEC",
            key="digital_fec",
            vocab_size=vocab_size,
            n_bits=n_bits,
            fec=True,
        ),
    }


class ASCIIUncodedScheme:
    """Uncoded 8-bit ASCII letters over BPSK (variable channel uses)."""

    key = "ascii_uncoded"
    name = "Digital Uncoded ASCII (8-bit BPSK)"
    bits_per_symbol = 1.0
    bits_per_complex_use = 2.0
    energy_per_word = 1.0

    def __init__(self, words: Sequence[str]):
        self.words = list(words)
        self.word_set = set(self.words)
        self.vocab_size = len(self.words)
        lengths = [len(w.encode("ascii")) for w in self.words]
        self.avg_bits_per_word = float(8.0 * np.mean(lengths))
        self.max_bits = int(8 * max(lengths))

    def metadata(self) -> dict:
        return {
            "key": self.key,
            "name": self.name,
            "kind": "digital",
            "modulation": "BPSK real baseband / equivalent QPSK on complex IQ pairs",
            "fec": "none",
            "bits_per_symbol_real": self.bits_per_symbol,
            "bits_per_complex_use": self.bits_per_complex_use,
            "bits_per_word": "variable (8 * chars); mean="
            f"{self.avg_bits_per_word:.1f}",
            "real_channel_uses_per_word": f"variable; mean={self.avg_bits_per_word:.1f}",
            "complex_channel_uses_per_word": f"variable; mean={self.avg_bits_per_word / 2:.1f}",
            "energy_per_word": self.energy_per_word,
        }

    def encode_word(self, word: str) -> np.ndarray:
        data = np.frombuffer(word.encode("ascii"), dtype=np.uint8)
        bits = np.unpackbits(data)
        return _bits_to_symbols(bits)

    def decode_word(self, received: np.ndarray) -> str:
        bits = (np.asarray(received) > 0.0).astype(np.uint8)
        # Pad to whole bytes if needed; always multiple of 8 here.
        n = (len(bits) // 8) * 8
        if n == 0:
            return ""
        data = np.packbits(bits[:n])
        chars = []
        for b in data:
            c = chr(int(b))
            chars.append(c if 32 <= int(b) < 127 else "?")
        return "".join(chars)


__all__ = [
    "ASCIIUncodedScheme",
    "IndexScheme",
    "bits_to_index",
    "bpsk_ber",
    "build_index_schemes",
    "hamming74_decode_bits",
    "hamming74_decode_data",
    "hamming74_encode_bits",
    "hamming74_encode_data",
    "index_to_bits",
    "q_func",
]
