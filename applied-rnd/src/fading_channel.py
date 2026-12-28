"""Rayleigh flat-fading + AWGN channel with known CSI at the receiver.

Per-word fading gain h_t is drawn from a Rayleigh distribution with
E[|h_t|^2] = 1 (component scale 1/sqrt(2)), so average received word energy is
unchanged from the AWGN model: E[|h_t c_w|^2] = 1 for unit-energy words.
An optional burst deep-fade multiplies 1-2 consecutive words by an amplitude
factor 10^(burst_db/20) (default -15 dB power attenuation).
"""
from __future__ import annotations

import math

import numpy as np


def rayleigh_gains(
    n_words: int,
    rng: np.random.Generator,
    *,
    burst: bool = False,
    burst_db: float = -15.0,
    burst_start: int | None = None,
    burst_len: int | None = None,
) -> np.ndarray:
    """Draw E[|h|^2]=1 Rayleigh gains, optionally with a burst deep fade."""
    n = int(n_words)
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    # numpy rayleigh(scale) has E[X^2] = 2*scale^2 -> scale=1/sqrt(2) gives 1.
    h = rng.rayleigh(scale=1.0 / math.sqrt(2.0), size=n).astype(np.float64)
    if burst:
        max_len = min(2, n)
        length = int(burst_len) if burst_len is not None else int(rng.integers(1, max_len + 1))
        length = max(1, min(length, n))
        if burst_start is None:
            start = int(rng.integers(0, n - length + 1))
        else:
            start = int(max(0, min(int(burst_start), n - length)))
        amplitude = 10.0 ** (float(burst_db) / 20.0)
        h[start : start + length] *= amplitude
    return h


def apply_fading_awgn(
    symbols: np.ndarray,
    gains: np.ndarray,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return y_t = h_t * x_t + n_t for unit-energy symbol rows ``symbols``."""
    x = np.asarray(symbols, dtype=np.float64)
    h = np.asarray(gains, dtype=np.float64).reshape(-1)
    if x.ndim == 1:
        x = x[None, :]
    if h.shape[0] != x.shape[0]:
        raise ValueError(f"gains length {h.shape[0]} != symbols rows {x.shape[0]}")
    noise = float(sigma) * rng.normal(size=x.shape)
    return h[:, None] * x + noise


def awgn_channel(
    symbols: np.ndarray,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    x = np.asarray(symbols, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    return x + float(sigma) * rng.normal(size=x.shape)


def effective_snr_db(snr_db: float, gains: np.ndarray) -> np.ndarray:
    """Per-word effective SNR after fading: SNR_dB + 10 log10(|h|^2)."""
    h = np.asarray(gains, dtype=np.float64)
    return float(snr_db) + 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))


__all__ = [
    "apply_fading_awgn",
    "awgn_channel",
    "effective_snr_db",
    "rayleigh_gains",
]
