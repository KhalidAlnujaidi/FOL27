"""Joint RF impairments + preamble equalization for the hybrid frame.

Applies PA saturation (Rapp/clip), CFO + random carrier phase + Wiener phase
noise, Rayleigh/Rician block fading, semantic-word burst deep fade, and AWGN
to complex hybrid frame symbols.  Receiver performs two-stage preamble sync,
CFO periodogram equalization, preamble LS gain/phase normalization, and noise
variance estimation from the preamble residual.
"""
from __future__ import annotations

import math

import numpy as np

from .hybrid_frame import (
    HEADER_SYMBOLS,
    PREAMBLE,
    PREAMBLE_LEN,
    detect_sync_two_stage,
)
from .impairments import apply_hard_clip, apply_rapp_pa


def _complex_gaussian(rng: np.random.Generator) -> complex:
    return complex(rng.normal(0.0, 1.0 / math.sqrt(2.0)),
                   rng.normal(0.0, 1.0 / math.sqrt(2.0)))


def apply_hybrid_impairments(
    tx_symbols: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
    *,
    cfo_cycles_per_symbol: float | None = None,
    phase0: float | None = None,
    phase_noise_std: float = 0.0,
    fading: str = "none",
    rician_k: float = 8.0,
    papr_mode: str = "none",
    ibo_db: float = 2.0,
    clip_papr_db: float = 3.0,
    burst_deep_fade: bool = False,
    burst_db: float = -15.0,
    burst_words: int | None = None,
) -> dict:
    z = np.asarray(tx_symbols, dtype=np.complex128).reshape(-1).copy()
    n_total = z.size
    payload_start = PREAMBLE_LEN + HEADER_SYMBOLS
    # PA saturation before the antenna/channel.
    if papr_mode == "rapp":
        z = apply_rapp_pa(z, ibo_db=ibo_db)
    elif papr_mode == "clip":
        z = apply_hard_clip(z, clip_papr_db=clip_papr_db)
    elif papr_mode != "none":
        raise ValueError(f"unknown papr_mode {papr_mode}")

    # Draw transmitter oscillator phase.
    if cfo_cycles_per_symbol is None:
        cfo = float(rng.uniform(-0.015, 0.015))
    else:
        cfo = float(cfo_cycles_per_symbol)
    if phase0 is None:
        phase0 = float(rng.uniform(-math.pi, math.pi))
    else:
        phase0 = float(phase0)
    k = np.arange(n_total, dtype=np.float64)
    phase = phase0 + 2.0 * math.pi * cfo * k
    if phase_noise_std > 0:
        walk = np.cumsum(rng.normal(0.0, phase_noise_std, size=n_total))
        walk -= walk[:PREAMBLE_LEN].mean()
        phase = phase + walk
    z = z * np.exp(1j * phase)

    # Flat block fading with E[|h|^2]=1.
    if fading == "rayleigh":
        h = _complex_gaussian(rng)
    elif fading == "rician":
        K = float(rician_k)
        los = math.sqrt(K / (K + 1.0))
        h = los + _complex_gaussian(rng) / math.sqrt(K + 1.0)
    elif fading in ("none", "awgn", ""):
        h = 1.0 + 0.0j
    else:
        raise ValueError(f"unknown fading {fading}")
    z = z * h

    # Deep fade on 1-2 consecutive semantic words (could erase negation slot).
    n_payload_syms = n_total - payload_start
    n_words = max(1, n_payload_syms // 4)
    burst_slice = []
    if burst_deep_fade:
        length = int(burst_words) if burst_words is not None else int(rng.integers(1, min(2, n_words) + 1))
        length = max(1, min(length, n_words))
        start_w = int(rng.integers(0, n_words - length + 1))
        amp = 10.0 ** (float(burst_db) / 20.0)
        s0 = payload_start + start_w * 4
        s1 = payload_start + (start_w + length) * 4
        z[s0:s1] *= amp
        burst_slice = [s0, s1]

    sigma = 1.0 / math.sqrt(2.0 * 10.0 ** (float(snr_db) / 10.0))
    rx = z + sigma * (
        rng.normal(size=n_total) + 1j * rng.normal(size=n_total)
    )
    return {
        "rx": rx.astype(np.complex128),
        "sigma_true": float(sigma),
        "true_cfo": cfo,
        "true_phase0": phase0,
        "true_h": h,
        "burst_slice": burst_slice,
    }


def equalize_hybrid_frame(
    rx_symbols: np.ndarray,
    *,
    max_cfo_cycles: float = 0.03,
    cfo_grid_points: int = 241,
    threshold_full: float = 0.30,
    threshold_half: float = 0.22,
    cfo_mode: str = "grid",
    true_cfo: float | None = None,
) -> dict:
    """Preamble-aided sync, CFO/phase/gain equalization, sigma estimation.

    cfo_mode:
      * "grid" — blind periodogram CFO grid search (coarse+fine)
      * "phase_only" — no CFO search (f_hat=0); use when CFO is known absent
      * "oracle" — use supplied true_cfo as an upper-bound diagnostic
    """
    rx = np.asarray(rx_symbols, dtype=np.complex128).reshape(-1)
    P = PREAMBLE_LEN
    p = PREAMBLE
    synced, sync_metrics = detect_sync_two_stage(
        rx, threshold_full=threshold_full, threshold_half=threshold_half)
    seg = rx[:P]
    k = np.arange(P, dtype=np.float64)
    if cfo_mode == "phase_only":
        f_hat = 0.0
    elif cfo_mode == "oracle":
        f_hat = float(true_cfo) if true_cfo is not None else 0.0
    elif cfo_mode == "grid":
        fs = np.linspace(-float(max_cfo_cycles), float(max_cfo_cycles),
                         int(cfo_grid_points))
        E = np.exp(-1j * 2.0 * math.pi * fs[:, None] * k[None, :])
        corr = np.abs(E @ (seg * np.conj(p)))
        idx = int(np.argmax(corr))
        f_hat = float(fs[idx])
        step = float(fs[1] - fs[0]) if len(fs) > 1 else 0.001
        fs_fine = np.linspace(f_hat - step, f_hat + step, 81)
        E_fine = np.exp(-1j * 2.0 * math.pi * fs_fine[:, None] * k[None, :])
        corr_fine = np.abs(E_fine @ (seg * np.conj(p)))
        f_hat = float(fs_fine[int(np.argmax(corr_fine))])
    else:
        raise ValueError(f"unknown cfo_mode {cfo_mode}")
    all_k = np.arange(rx.size, dtype=np.float64)
    z = rx * np.exp(-1j * 2.0 * math.pi * f_hat * all_k)
    denom = float(np.sum(np.abs(p) ** 2))
    h_est = complex(np.sum(z[:P] * np.conj(p)) / max(denom, 1e-15))
    if abs(h_est) < 1e-9:
        h_est = 1.0 + 0j
    z = z / h_est
    resid = z[:P] - p
    var_c = float(np.mean(np.abs(resid) ** 2))
    sigma_est = float(math.sqrt(max(var_c / 2.0, 1e-12)))
    return {
        "frame_symbols": z.astype(np.complex128),
        "synced": bool(synced),
        "sync_metrics": sync_metrics,
        "cfo_cycles_per_symbol": f_hat,
        "phase_est_rad": float(np.angle(h_est)),
        "gain_abs": float(abs(h_est)),
        "sigma_est": sigma_est,
    }


__all__ = ["apply_hybrid_impairments", "equalize_hybrid_frame"]
