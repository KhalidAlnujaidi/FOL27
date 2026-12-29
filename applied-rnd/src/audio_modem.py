"""Sprint 4: acoustic passband modem + clean complex64 baseband interface.

Transport split:
  frame symbols (complex, hybrid_frame)
    -> modulate_baseband()  [RRC pulse shaping, complex64 samples at fs]
    -> baseband_to_passband() [real audible carrier ~1.5 kHz]
    -> WAV / live speaker
    -> passband_to_baseband() [complex64 samples at fs]
    -> demodulate_baseband()  [RRC matched filter, fine timing correlation,
                               CFO grid search, phase/gain equalization,
                               noise variance estimate]
    -> decode_hybrid_symbols() [header + semantic payload]

Swapping the acoustic wrapper for SoapySDR/UHD/IIO only requires replacing
modulate_baseband / baseband_to_passband and passband_to_baseband /
demodulate_baseband: the frame symbol representation is standard complex64.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.signal import upfirdn

from .impairments import zadoff_chu

DEFAULT_FS = 8000
DEFAULT_SYMBOL_RATE = 500.0
DEFAULT_CENTER_HZ = 1500.0
DEFAULT_ROLLOFF = 0.35
DEFAULT_SPAN = 6


def rrc_taps(sps: int, rolloff: float = DEFAULT_ROLLOFF,
             span: int = DEFAULT_SPAN) -> np.ndarray:
    """Unit-energy root-raised-cosine filter (length 2*span*sps+1)."""
    beta = float(rolloff)
    n = np.arange(-span * sps, span * sps + 1, dtype=np.float64)
    t = n / float(sps)
    h = np.zeros_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[i] = 1.0 - beta + 4.0 * beta / math.pi
        elif beta > 0 and abs(abs(ti) - 1.0 / (4.0 * beta)) < 1e-9:
            h[i] = (beta / math.sqrt(2.0)) * (
                (1.0 + 2.0 / math.pi) * math.sin(math.pi / (4.0 * beta))
                + (1.0 - 2.0 / math.pi) * math.cos(math.pi / (4.0 * beta))
            )
        else:
            num = (
                math.sin(math.pi * ti * (1.0 - beta))
                + 4.0 * beta * ti * math.cos(math.pi * ti * (1.0 + beta))
            )
            den = math.pi * ti * (1.0 - (4.0 * beta * ti) ** 2)
            h[i] = num / den
    e = float(np.sqrt(np.sum(h * h)))
    if e > 0:
        h /= e
    return h.astype(np.float64)


def _check_sps(fs: float, symbol_rate: float) -> int:
    sps = int(round(float(fs) / float(symbol_rate)))
    if sps <= 0 or abs(sps * float(symbol_rate) - float(fs)) > 1e-6:
        raise ValueError("fs must be an integer multiple of symbol_rate")
    return sps


def modulate_baseband(
    frame_symbols: np.ndarray,
    *,
    fs: float = DEFAULT_FS,
    symbol_rate: float = DEFAULT_SYMBOL_RATE,
    rolloff: float = DEFAULT_ROLLOFF,
    span: int = DEFAULT_SPAN,
) -> np.ndarray:
    """Pulse-shape complex frame symbols with RRC -> complex64 baseband."""
    s = np.asarray(frame_symbols, dtype=np.complex128).reshape(-1)
    sps = _check_sps(fs, symbol_rate)
    h = rrc_taps(sps, rolloff, span)
    x = upfirdn(h, s, up=sps)
    return np.asarray(x, dtype=np.complex64)


def demodulate_matched(
    baseband: np.ndarray,
    *,
    fs: float = DEFAULT_FS,
    symbol_rate: float = DEFAULT_SYMBOL_RATE,
    rolloff: float = DEFAULT_ROLLOFF,
    span: int = DEFAULT_SPAN,
) -> np.ndarray:
    """Apply the RRC matched filter to complex baseband samples."""
    sps = _check_sps(fs, symbol_rate)
    h = rrc_taps(sps, rolloff, span)
    x = np.convolve(np.asarray(baseband, dtype=np.complex128), h, mode="full")
    return x.astype(np.complex128)


def baseband_to_passband(
    baseband: np.ndarray,
    *,
    fs: float = DEFAULT_FS,
    center_hz: float = DEFAULT_CENTER_HZ,
) -> np.ndarray:
    """Real passband audio from complex baseband samples (upconversion)."""
    x = np.asarray(baseband, dtype=np.complex128).reshape(-1)
    n = np.arange(x.size, dtype=np.float64)
    carrier = np.exp(1j * 2.0 * math.pi * float(center_hz) * n / float(fs))
    return np.real(x * carrier).astype(np.float64)


def passband_to_baseband(
    audio: np.ndarray,
    *,
    fs: float = DEFAULT_FS,
    center_hz: float = DEFAULT_CENTER_HZ,
) -> np.ndarray:
    """Downconvert real passband audio to complex baseband samples."""
    a = np.asarray(audio, dtype=np.float64).reshape(-1)
    n = np.arange(a.size, dtype=np.float64)
    lo = np.exp(-1j * 2.0 * math.pi * float(center_hz) * n / float(fs))
    return (a * lo).astype(np.complex128)


def modulate_passband(
    frame_symbols: np.ndarray,
    *,
    fs: float = DEFAULT_FS,
    symbol_rate: float = DEFAULT_SYMBOL_RATE,
    center_hz: float = DEFAULT_CENTER_HZ,
    rolloff: float = DEFAULT_ROLLOFF,
    span: int = DEFAULT_SPAN,
    cfo_hz: float = 0.0,
    lead_ms: float = 50.0,
    trail_ms: float = 50.0,
    peak: float = 0.8,
) -> dict:
    """Modulate frame symbols to a real audio waveform with silence padding."""
    baseband = modulate_baseband(
        frame_symbols, fs=fs, symbol_rate=symbol_rate,
        rolloff=rolloff, span=span,
    ).astype(np.complex128)
    # A transmitter oscillator offset is a carrier shift; receiver downconverts
    # at nominal center_hz and sees residual CFO = cfo_hz.
    n = np.arange(baseband.size, dtype=np.float64)
    carrier = np.exp(
        1j * 2.0 * math.pi * (float(center_hz) + float(cfo_hz)) * n / float(fs)
    )
    audio_active = np.real(baseband * carrier)
    maxabs = float(np.max(np.abs(audio_active))) if audio_active.size else 0.0
    if maxabs > 0:
        audio_active = audio_active * (float(peak) / maxabs)
    active_rms = float(np.sqrt(np.mean(audio_active ** 2))) if audio_active.size else 0.0
    lead = int(round(float(lead_ms) * float(fs) / 1000.0))
    trail = int(round(float(trail_ms) * float(fs) / 1000.0))
    audio = np.concatenate([
        np.zeros(lead, dtype=np.float64),
        audio_active.astype(np.float64),
        np.zeros(trail, dtype=np.float64),
    ])
    return {
        "audio": audio,
        "baseband": baseband.astype(np.complex64),
        "active_rms": active_rms,
        "fs": float(fs),
        "symbol_rate": float(symbol_rate),
        "center_hz": float(center_hz),
    }


def add_waveform_awgn(audio: np.ndarray, snr_db: float, active_rms: float,
                      rng: np.random.Generator) -> np.ndarray:
    """Add real AWGN at waveform SNR relative to active signal RMS."""
    a = np.asarray(audio, dtype=np.float64)
    sigma = float(active_rms) / (10.0 ** (float(snr_db) / 20.0))
    return a + sigma * rng.normal(size=a.size)


def demodulate_passband(
    audio: np.ndarray,
    preamble: np.ndarray,
    n_symbols: int,
    *,
    fs: float = DEFAULT_FS,
    symbol_rate: float = DEFAULT_SYMBOL_RATE,
    center_hz: float = DEFAULT_CENTER_HZ,
    rolloff: float = DEFAULT_ROLLOFF,
    span: int = DEFAULT_SPAN,
    timing_step: float = 0.25,
    max_cfo_cycles_per_symbol: float = 0.05,
    cfo_grid_points: int = 201,
    sync_threshold: float = 0.60,
    sync_half_threshold: float = 0.50,
) -> dict:
    """Matched filter, fine timing sync, CFO/phase/gain equalization.

    Returns equalized frame symbols (complex128) and synchronization stats.
    """
    sps = _check_sps(fs, symbol_rate)
    baseband = passband_to_baseband(audio, fs=fs, center_hz=center_hz)
    mf = demodulate_matched(
        baseband, fs=fs, symbol_rate=symbol_rate,
        rolloff=rolloff, span=span,
    )
    P = int(len(preamble))
    p = np.asarray(preamble, dtype=np.complex128).reshape(-1)
    pre_energy = float(np.sum(np.abs(p) ** 2))
    n_samples = mf.size
    n_sym_max = int(n_samples // sps)
    ramp = np.arange(n_samples, dtype=np.float64)

    def _interp_samples(positions: np.ndarray) -> np.ndarray:
        pos = np.asarray(positions, dtype=np.float64)
        re = np.interp(pos, ramp, mf.real, left=0.0, right=0.0)
        im = np.interp(pos, ramp, mf.imag, left=0.0, right=0.0)
        return re + 1j * im

    # Stage 1: coarse timing phase + lag via normalized preamble correlation.
    best_coarse = {"rho": -1.0, "start_sample": 0.0}
    phases = np.arange(0.0, float(sps), float(timing_step))
    for ph in phases:
        positions = np.arange(0, n_sym_max, dtype=np.float64) * sps + ph
        positions = positions[positions < n_samples]
        if positions.size < P + int(n_symbols):
            continue
        seq = _interp_samples(positions)
        corr = np.correlate(seq, p, mode="valid")
        abs2 = np.abs(seq) ** 2
        csum = np.concatenate([[0.0], np.cumsum(abs2)])
        win_energy = csum[P:] - csum[:-P]
        denom = np.sqrt(np.maximum(win_energy, 1e-30) * max(pre_energy, 1e-30))
        rho = np.abs(corr) / denom
        # A valid burst start must leave room for the full frame, not just
        # the preamble.  Without this restriction, reverb/noise tails near
        # the end of the capture can produce a spurious late peak that wins
        # the normalized correlation (then stage 2 cannot recover the frame).
        max_lag = int(positions.size - int(n_symbols))
        if max_lag < 0:
            continue
        rho = rho[: max_lag + 1]
        lag = int(np.argmax(rho))
        val = float(rho[lag])
        if val > best_coarse["rho"]:
            best_coarse = {
                "rho": val,
                "start_sample": float(lag * sps + ph),
            }
    if best_coarse["rho"] < -0.5:
        raise ValueError("audio too short for frame + preamble")

    # Stage 2: joint fine timing + CFO refinement using the preamble's
    # CFO-profiled coherent correlation.  This resolves the ambiguity where a
    # fractional timing offset can mimic part of a CFO ramp under plain
    # correlation.
    fs_grid = np.linspace(
        -float(max_cfo_cycles_per_symbol),
        float(max_cfo_cycles_per_symbol),
        int(cfo_grid_points),
    )
    k = np.arange(P, dtype=np.float64)
    E = np.exp(-1j * 2.0 * math.pi * fs_grid[:, None] * k[None, :])
    coarse_start = best_coarse["start_sample"]
    offsets = np.arange(-2.0 * float(sps), 2.0 * float(sps) + 1e-9, float(timing_step))
    best_fine = {"rho": -1.0, "start_sample": coarse_start, "f_hat": 0.0}
    for off in offsets:
        st = coarse_start + float(off)
        positions = st + k * sps
        if positions[0] < 0 or positions[-1] >= n_samples:
            continue
        # Also require room for the entire frame from this candidate start.
        if st + (int(n_symbols) - 1) * sps >= n_samples:
            continue
        seq_p = _interp_samples(positions)
        z = seq_p * np.conj(p)
        corr_f = np.abs(E @ z)
        denom = math.sqrt(max(float(np.sum(np.abs(seq_p) ** 2)) * pre_energy, 1e-30))
        j = int(np.argmax(corr_f))
        score = float(corr_f[j] / denom)
        if score > best_fine["rho"]:
            best_fine = {
                "rho": score, "start_sample": st,
                "f_hat": float(fs_grid[j]),
            }
    start_sample = best_fine["start_sample"]
    f_hat = best_fine["f_hat"]
    rho_best = float(best_fine["rho"])
    synced = bool(rho_best >= float(sync_threshold))
    positions = start_sample + np.arange(int(n_symbols), dtype=np.float64) * sps
    frame = _interp_samples(positions).astype(np.complex128)
    all_k = np.arange(frame.size, dtype=np.float64)
    frame = frame * np.exp(-1j * 2.0 * math.pi * f_hat * all_k)
    denom = float(np.sum(np.abs(p) ** 2))
    gain = complex(np.sum(frame[:P] * np.conj(p)) / max(denom, 1e-15))
    if abs(gain) < 1e-9:
        gain = 1.0 + 0.0j
    frame = frame / gain
    resid = frame[:P] - p
    var_c = float(np.mean(np.abs(resid) ** 2))
    sigma_est = float(math.sqrt(max(var_c / 2.0, 1e-12)))
    rho_after = float(
        abs(np.sum(frame[:P] * np.conj(p)))
        / max(math.sqrt(float(np.sum(np.abs(frame[:P]) ** 2)) * pre_energy), 1e-30)
    )
    half = P // 2
    half_metrics = []
    for a, b in ((0, half), (half, P)):
        seg = frame[a:b]
        pref = p[a:b]
        num = abs(np.sum(seg * np.conj(pref)))
        den = math.sqrt(max(float(np.sum(np.abs(seg) ** 2)), 1e-30)
                        * max(float(np.sum(np.abs(pref) ** 2)), 1e-30))
        half_metrics.append(float(num / den))
    sync_primary = bool(synced)
    sync_confirmed = bool(
        sync_primary
        and half_metrics[0] >= float(sync_half_threshold)
        and half_metrics[1] >= float(sync_half_threshold)
    )
    return {
        "frame_symbols": frame.astype(np.complex128),
        "synced": sync_confirmed,
        "sync_primary": sync_primary,
        "sync_half1": half_metrics[0],
        "sync_half2": half_metrics[1],
        "sync_half_threshold": float(sync_half_threshold),
        "sync_rho": rho_best,
        "rho_after_equalization": rho_after,
        "timing_start_sample": float(start_sample),
        "timing_phase_samples": float(start_sample % sps),
        "start_symbol": int(start_sample // sps),
        "cfo_cycles_per_symbol": f_hat,
        "cfo_hz": float(f_hat * float(symbol_rate)),
        "gain_abs": float(abs(gain)),
        "phase_est_rad": float(np.angle(gain)),
        "sigma_est": sigma_est,
        "sps": int(sps),
    }


__all__ = [
    "DEFAULT_CENTER_HZ",
    "DEFAULT_FS",
    "DEFAULT_ROLLOFF",
    "DEFAULT_SPAN",
    "DEFAULT_SYMBOL_RATE",
    "add_waveform_awgn",
    "baseband_to_passband",
    "demodulate_matched",
    "demodulate_passband",
    "modulate_baseband",
    "modulate_passband",
    "passband_to_baseband",
    "rrc_taps",
]
