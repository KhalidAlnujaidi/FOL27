"""Realistic physical-channel impairments and physical-layer recovery fixes.

Word-level representation:
  * real vector x in R^8, ||x||_2 = 1 (one word, 4 complex I/Q symbols)
  * complex vector z in C^4 with interleaved I/Q: z_m = x[2m] + j*x[2m+1]
  * per-real-dim AWGN std sigma = sqrt(1/(2*SNR_lin)) for Es=1

Impairments implemented independently and jointly:
  * carrier frequency offset (CFO) + random carrier phase + Wiener phase noise
  * Rayleigh / Rician block fading, drifting per-word fading, burst deep fade
  * Rapp soft-limiter / hard clipping (PA saturation / PAPR sensitivity)
  * blind noise-variance estimation (moment estimator, no oracle sigma)

Recovery strategies:
  * pilot-assisted burst equalization using a compact Zadoff-Chu/QPSK pilot
  * phase-invariant projective decoding on CP^3 via |<y, c>| Hermitian scores
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .channel_sim import snr_to_sigma
from .semantic_receiver import soft_beam_decode_from_candidates


# ---------------------------------------------------------------------------
# Geometry / representation helpers
# ---------------------------------------------------------------------------
def real8_to_complex_words(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 1:
        a = a[None, :]
    if a.shape[1] % 2:
        raise ValueError("real dimension must be even to map to complex symbols")
    return a[:, 0::2] + 1j * a[:, 1::2]


def complex_words_to_real8(z: np.ndarray) -> np.ndarray:
    a = np.asarray(z, dtype=np.complex128)
    if a.ndim == 1:
        a = a[None, :]
    out = np.empty((a.shape[0], 2 * a.shape[1]), dtype=np.float64)
    out[:, 0::2] = a.real
    out[:, 1::2] = a.imag
    return out


def symbol_powers(x: np.ndarray) -> np.ndarray:
    """Per-word per-complex-symbol powers, shape (N, dim/2)."""
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 1:
        a = a[None, :]
    if a.shape[1] % 2:
        raise ValueError("real dimension must be even")
    return a[:, 0::2] ** 2 + a[:, 1::2] ** 2


def papr_metrics(x: np.ndarray) -> dict:
    """Per-word symbol PAPR for unit-energy real vectors."""
    q = symbol_powers(x)
    p_avg = np.mean(q, axis=1)
    papr_lin = np.max(q, axis=1) / np.maximum(p_avg, 1e-15)
    papr_db = 10.0 * np.log10(np.maximum(papr_lin, 1e-15))
    # Also express relative to ideal constant-modulus power 1/4.
    ideal = 4.0 * np.max(q, axis=1)
    ideal_db = 10.0 * np.log10(np.maximum(ideal, 1e-15))
    return {
        "mean_papr_db": float(np.mean(papr_db)),
        "median_papr_db": float(np.median(papr_db)),
        "p95_papr_db": float(np.percentile(papr_db, 95)),
        "max_papr_db": float(np.max(papr_db)),
        "mean_papr_vs_const_mod_db": float(np.mean(ideal_db)),
        "mean_symbol_power_dev": float(np.mean(np.abs(q - 0.25))),
        "max_symbol_power": float(np.max(q)),
        "min_symbol_power": float(np.min(q)),
        "fraction_symbols_below_0p1": float(np.mean(q < 0.10)),
    }


# ---------------------------------------------------------------------------
# Transmitter PA models
# ---------------------------------------------------------------------------
def apply_rapp_pa(z: np.ndarray, *, ibo_db: float = 8.0, p: float = 3.0) -> np.ndarray:
    """Rapp soft-limiter with input back-off relative to burst RMS amplitude.

    For an ideal constant-modulus word the 4 complex symbols all have amplitude
    0.5 (RMS=0.5).  A= RMS * 10^(IBO/20) sets the saturation knee.
    """
    a = np.asarray(z, dtype=np.complex128)
    r = np.abs(a)
    rms = float(np.sqrt(np.mean(r * r))) if r.size else 0.0
    if rms < 1e-15 or ibo_db is None:
        return a.copy()
    A = rms * (10.0 ** (float(ibo_db) / 20.0))
    # g(r) = r / (1 + (r/A)^(2p))^(1/(2p))
    base = np.maximum(r / max(A, 1e-15), 1e-15)
    g = 1.0 / np.power(1.0 + np.power(base, 2.0 * p), 1.0 / (2.0 * p))
    out_r = r * g
    scale = np.where(r > 1e-15, out_r / np.maximum(r, 1e-15), 1.0)
    return a * scale


def apply_hard_clip(z: np.ndarray, *, clip_papr_db: float = 6.0) -> np.ndarray:
    """Hard envelope limiter at RMS amplitude * 10^(clip_papr_db/20)."""
    a = np.asarray(z, dtype=np.complex128)
    r = np.abs(a)
    rms = float(np.sqrt(np.mean(r * r))) if r.size else 0.0
    if rms < 1e-15:
        return a.copy()
    A = rms * (10.0 ** (float(clip_papr_db) / 20.0))
    return np.where(r > A, a * (A / np.maximum(r, 1e-15)), a)


# ---------------------------------------------------------------------------
# Synchronization / channel primitives
# ---------------------------------------------------------------------------
def zadoff_chu(n: int, root: int = 1) -> np.ndarray:
    """Unit-modulus Zadoff-Chu sequence (length n, root coprime to n)."""
    k = np.arange(int(n), dtype=np.float64)
    if int(n) % 2 == 0:
        phase = -math.pi * root * k * k / n
    else:
        phase = -math.pi * root * k * (k + 1) / n
    return np.exp(1j * phase).astype(np.complex128)


def qpsk_pilot(n: int = 8, seed: int = 17, amplitude: float = 0.5) -> np.ndarray:
    """Deterministic constant-modulus QPSK pilot (|p|=amplitude, default 0.5).

    Amplitude 0.5 matches the average per-symbol energy (0.25) of a
    unit-energy 4-symbol word, so pilot/data energy accounting is exact.
    """
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=(n, 2))
    s = (1.0 - 2.0 * bits[:, 0]) + 1j * (1.0 - 2.0 * bits[:, 1])
    return (amplitude * s / math.sqrt(2.0)).astype(np.complex128)


def _cfo_and_phase(
    n_symbols: int,
    *,
    cfo_cycles_per_symbol: float | None,
    phase0: float | None,
    phase_noise_std: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float, float]:
    if cfo_cycles_per_symbol is None:
        cfo = float(rng.uniform(-0.015, 0.015))
    else:
        cfo = float(cfo_cycles_per_symbol)
    if phase0 is None:
        phase0 = float(rng.uniform(-math.pi, math.pi))
    else:
        phase0 = float(phase0)
    k = np.arange(n_symbols, dtype=np.float64)
    phase = phase0 + 2.0 * math.pi * cfo * k
    if phase_noise_std > 0:
        steps = rng.normal(0.0, float(phase_noise_std), size=n_symbols)
        walk = np.cumsum(steps)
        walk -= walk[: max(1, min(8, n_symbols))].mean()
        phase = phase + walk
    return phase, cfo, phase0


# ---------------------------------------------------------------------------
# Fading
# ---------------------------------------------------------------------------
def draw_fading_gains(
    n_words: int,
    rng: np.random.Generator,
    *,
    fading: str = "none",
    rician_k: float = 8.0,
    drift_rho: float = 0.95,
    symbols_per_word: int = 4,
) -> np.ndarray:
    """Return per-symbol complex gains shape (n_words, symbols_per_word)."""
    T = int(n_words)
    S = int(symbols_per_word)
    if T <= 0:
        return np.zeros((0, S), dtype=np.complex128)
    if fading in ("none", "awgn", ""):
        return np.ones((T, S), dtype=np.complex128)

    def one_block() -> complex:
        # Proper CN(0,1): real/imag each N(0, 1/2).
        return complex(rng.normal(0.0, 1.0 / math.sqrt(2.0)),
                       rng.normal(0.0, 1.0 / math.sqrt(2.0)))

    if fading in ("rayleigh_block", "rayleigh_per_burst"):
        h = complex(rng.normal(0.0, 1.0 / math.sqrt(2.0)),
                    rng.normal(0.0, 1.0 / math.sqrt(2.0)))
        return np.full((T, S), h, dtype=np.complex128)
    if fading in ("rician_block", "rician_per_burst"):
        k = float(rician_k)
        los = math.sqrt(k / (k + 1.0))
        scat = one_block() / math.sqrt(k + 1.0)
        h = los + scat
        return np.full((T, S), h, dtype=np.complex128)
    if fading in ("rayleigh_drifting",):
        h = np.empty(T, dtype=np.complex128)
        h[0] = one_block()
        for t in range(1, T):
            rho = float(drift_rho)
            h[t] = rho * h[t - 1] + math.sqrt(max(1.0 - rho * rho, 0.0)) * one_block()
        return np.repeat(h[:, None], S, axis=1)
    if fading in ("rician_drifting",):
        k = float(rician_k)
        los = math.sqrt(k / (k + 1.0))
        scat = np.empty(T, dtype=np.complex128)
        scat[0] = one_block()
        rho = float(drift_rho)
        for t in range(1, T):
            scat[t] = rho * scat[t - 1] + math.sqrt(max(1.0 - rho * rho, 0.0)) * one_block()
        h = los + scat / math.sqrt(k + 1.0)
        return np.repeat(h[:, None], S, axis=1)
    if fading in ("rayleigh_per_symbol",):
        return (rng.normal(0.0, 1.0 / math.sqrt(2.0), size=(T, S))
                + 1j * rng.normal(0.0, 1.0 / math.sqrt(2.0), size=(T, S)))
    raise ValueError(f"unknown fading model: {fading}")


def apply_burst_fade(
    gains: np.ndarray,
    rng: np.random.Generator,
    *,
    burst: bool = False,
    burst_db: float = -15.0,
    burst_start: int | None = None,
    burst_len: int | None = None,
    erasure: bool = False,
) -> np.ndarray:
    """Multiply 1-2 consecutive words by a deep fade (or zero-erasure)."""
    g = np.array(gains, dtype=np.complex128, copy=True)
    T = g.shape[0]
    if not burst or T == 0:
        return g
    max_len = min(2, T)
    length = int(burst_len) if burst_len is not None else int(rng.integers(1, max_len + 1))
    length = max(1, min(length, T))
    if burst_start is None:
        start = int(rng.integers(0, T - length + 1))
    else:
        start = int(max(0, min(int(burst_start), T - length)))
    amp = 0.0 if erasure else 10.0 ** (float(burst_db) / 20.0)
    g[start : start + length] *= amp
    return g


# ---------------------------------------------------------------------------
# Full word-level impairment channel
# ---------------------------------------------------------------------------
def apply_impairments(
    x_words: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
    *,
    fading: str = "none",
    rician_k: float = 8.0,
    drift_rho: float = 0.95,
    cfo_cycles_per_symbol: float | None = 0.0,
    phase0: float | None = 0.0,
    phase_noise_std: float = 0.0,
    papr_mode: str = "none",
    ibo_db: float = 8.0,
    rapp_p: float = 3.0,
    clip_papr_db: float = 6.0,
    burst: bool = False,
    burst_db: float = -15.0,
    burst_start: int | None = None,
    burst_len: int | None = None,
    burst_erasure: bool = False,
    sigma: float | None = None,
    return_tx: bool = False,
) -> dict:
    """Apply joint RF impairments to unit-energy word vectors.

    Energy convention: each input word has ``||x||_2=1``; AWGN per real dim is
    ``sigma``.  Fading E[|h|^2]=1; burst fade attenuates power by ``burst_db``.
    CFO/phase noise are applied at the complex-symbol rate across the burst.
    """
    x = np.asarray(x_words, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    T = x.shape[0]
    z = real8_to_complex_words(x)  # (T, 4)
    if papr_mode == "rapp":
        z = apply_rapp_pa(z, ibo_db=ibo_db, p=rapp_p)
    elif papr_mode == "clip":
        z = apply_hard_clip(z, clip_papr_db=clip_papr_db)
    elif papr_mode not in ("none", ""):
        raise ValueError(f"unknown papr_mode: {papr_mode}")

    gains = draw_fading_gains(
        T, rng, fading=fading, rician_k=rician_k, drift_rho=drift_rho,
        symbols_per_word=z.shape[1],
    )
    if burst:
        gains = apply_burst_fade(
            gains, rng, burst=True, burst_db=burst_db,
            burst_start=burst_start, burst_len=burst_len, erasure=burst_erasure,
        )
    n_sym = T * z.shape[1]
    phase, cfo, ph0 = _cfo_and_phase(
        n_sym, cfo_cycles_per_symbol=cfo_cycles_per_symbol,
        phase0=phase0, phase_noise_std=phase_noise_std, rng=rng,
    )
    phase = phase.reshape(T, z.shape[1])
    tx_imp = z * gains * np.exp(1j * phase)
    sigma_true = float(snr_to_sigma(snr_db)) if sigma is None else float(sigma)
    noise = sigma_true * (
        rng.normal(size=tx_imp.shape) + 1j * rng.normal(size=tx_imp.shape)
    )
    rx = tx_imp + noise
    out = {
        "rx": rx,
        "tx_clean": z,
        "gains": gains,
        "sigma": sigma_true,
        "cfo_cycles_per_symbol": cfo,
        "phase0": ph0,
        "phase": phase,
    }
    if return_tx:
        out["tx_impaired_before_noise"] = tx_imp
    return out


# ---------------------------------------------------------------------------
# Blind noise variance estimation
# ---------------------------------------------------------------------------
def estimate_sigma_blind(
    y: np.ndarray,
    *,
    mode: str = "moments",
    sigma_floor: float = 5e-3,
) -> float:
    """Blind per-real-dim noise sigma estimate from a burst of words.

    ``mode='moments'`` uses the energy moment identity for unit-energy words
    under an unknown flat complex gain |h|²:
        E[||y||²] = |h|² + 8 sigma²
        Var(||y||²) = 4 |h|² sigma² + 16 sigma^4
    => sigma² = (m - sqrt(max(m² - 4v, 0))) / 8.
    ``mode='known_gain'`` assumes |h|=1: sigma² = max(mean(||y||²)-1, 0)/8.
    """
    if np.iscomplexobj(y):
        a = complex_words_to_real8(np.asarray(y, dtype=np.complex128))
        if a.ndim == 1:
            a = a[None, :]
    else:
        a = np.asarray(y, dtype=np.float64)
        if a.ndim == 1:
            a = a[None, :]
    energies = np.sum(a * a, axis=1)
    m = float(np.mean(energies))
    d = a.shape[1]
    if mode == "known_gain":
        s2 = max(m - 1.0, 0.0) / float(d)
    else:
        v = float(np.var(energies, ddof=1)) if energies.size > 1 else 0.0
        disc = max(m * m - 4.0 * v, 0.0)
        s2 = (m - math.sqrt(disc)) / (2.0 * float(d))
        if not math.isfinite(s2) or s2 <= 0:
            s2 = max(m - 1.0, 0.0) / float(d)
    return float(max(math.sqrt(max(s2, 0.0)), sigma_floor))


def estimate_sigma_from_pilots(
    rx_pilots: np.ndarray,
    tx_pilots: np.ndarray,
    h_est: complex,
) -> float:
    """Estimate per-real-dim sigma from pilot residuals."""
    resid = rx_pilots - h_est * tx_pilots
    var_c = float(np.mean(np.abs(resid) ** 2))
    # complex residual variance = 2*sigma^2 (two real dimensions)
    return float(math.sqrt(max(var_c / 2.0, 1e-12)))


# ---------------------------------------------------------------------------
# Pilot-assisted burst equalization
# ---------------------------------------------------------------------------
def pilot_overhead_scale(n_data_symbols: int, n_pilot_symbols: int) -> float:
    """Amplitude scale keeping total burst energy equal to the no-pilot case.

    No-pilot burst: n_data symbols at 0.25 energy each -> total 0.25*n_data.
    With pilots, all symbols share that total energy over n_total symbols.
    """
    n_total = n_data_symbols + n_pilot_symbols
    if n_total <= 0:
        return 1.0
    return math.sqrt(float(n_data_symbols) / float(n_total))


def pilot_equalize_burst(
    x_words: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
    *,
    n_pilot: int = 8,
    pilot: np.ndarray | None = None,
    pilot_overhead: bool = True,
    cfo_grid_max: float = 0.03,
    cfo_grid_points: int = 241,
    **impairment_kwargs,
) -> dict:
    """Transmit pilot + data burst with fixed total energy; estimate/equalize.

    Returns equalized complex data words shape (T,4), estimated channel, CFO,
    sigma estimates (pilot-based and blind), and pilot overhead metadata.
    """
    x = np.asarray(x_words, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    T = x.shape[0]
    data_syms = real8_to_complex_words(x)  # (T,4)
    n_data = T * data_syms.shape[1]
    p = qpsk_pilot(n_pilot) if pilot is None else np.asarray(pilot, dtype=np.complex128).reshape(-1)
    P = int(p.size)
    frame = np.concatenate([p, data_syms.reshape(-1)])  # complex symbols
    scale = pilot_overhead_scale(n_data, P) if pilot_overhead else 1.0
    frame = frame * scale  # keeps total burst energy constant
    # Pass frame through the same impairment routine by mapping to real 8-d
    # pseudo-words of 4 complex symbols. Frame length P+n_data may not divide 4;
    # process at symbol level directly here.
    # Apply flat/block feeds via a flat gain plus an optional
    # per-word drifting gain vector, matching apply_impairments' semantics.
    fading = impairment_kwargs.get("fading", "none")
    gains_words = draw_fading_gains(
        T, rng, fading=fading,
        rician_k=impairment_kwargs.get("rician_k", 8.0),
        drift_rho=impairment_kwargs.get("drift_rho", 0.95),
        symbols_per_word=4,
    )
    if impairment_kwargs.get("burst", False):
        gains_words = apply_burst_fade(
            gains_words, rng,
            burst=True,
            burst_db=impairment_kwargs.get("burst_db", -15.0),
            burst_start=impairment_kwargs.get("burst_start"),
            burst_len=impairment_kwargs.get("burst_len"),
            erasure=impairment_kwargs.get("burst_erasure", False),
        )
    if fading in ("rayleigh_block", "rayleigh_per_burst", "none", "awgn", ""):
        # Pilot uses the same block channel gain as the burst.
        if gains_words.shape[0] > 0:
            h_block = gains_words[0, 0]
        else:
            h_block = 1.0 + 0.0j
        gains_syms = np.full(P + n_data, h_block, dtype=np.complex128)
        gains_syms[:P] = h_block
        gains_syms_data = gains_syms[P:]
        # include burst fade on data only
        gains_syms_data = gains_words.reshape(-1)
    else:
        # Drifting: assign pilot the first word's gain.
        gains_syms_data = gains_words.reshape(-1)
        gains_syms = np.concatenate([
            np.full(P, gains_words[0, 0] if T else 1.0 + 0j), gains_syms_data
        ])

    # PA on the whole frame (same RMS normalization as word-level apply_impairments).
    papr_mode = impairment_kwargs.get("papr_mode", "none")
    if papr_mode == "rapp":
        frame = apply_rapp_pa(frame, ibo_db=impairment_kwargs.get("ibo_db", 8.0),
                              p=impairment_kwargs.get("rapp_p", 3.0))
    elif papr_mode == "clip":
        frame = apply_hard_clip(frame, clip_papr_db=impairment_kwargs.get("clip_papr_db", 6.0))

    n_total = P + n_data
    phase, cfo, ph0 = _cfo_and_phase(
        n_total,
        cfo_cycles_per_symbol=impairment_kwargs.get("cfo_cycles_per_symbol", 0.0),
        phase0=impairment_kwargs.get("phase0", 0.0),
        phase_noise_std=impairment_kwargs.get("phase_noise_std", 0.0),
        rng=rng,
    )
    tx_imp = frame * gains_syms * np.exp(1j * phase)
    sigma = float(snr_to_sigma(snr_db))
    rx = tx_imp + sigma * (
        rng.normal(size=n_total) + 1j * rng.normal(size=n_total)
    )
    # --- Receiver: pilot-based estimation ---
    rx_pilot = rx[:P]
    pilot_tx = p * scale
    # Grid-search periodogram CFO estimator: maximize |sum rx_k conj(pt_k)
    # exp(-j 2 pi f k)|^2 over f in [-fmax, fmax].  Much more robust than
    # adjacent-phase differences at low pilot SNR.
    if P >= 2:
        ks = np.arange(P, dtype=np.float64)
        fs = np.linspace(-float(cfo_grid_max), float(cfo_grid_max),
                         int(cfo_grid_points))
        E = np.exp(-1j * 2.0 * math.pi * fs[:, None] * ks[None, :])
        z = rx_pilot * np.conj(pilot_tx)
        corr = np.abs(E @ z)
        f_hat = float(fs[int(np.argmax(corr))])
    else:
        f_hat = 0.0
    k = np.arange(n_total, dtype=np.float64)
    rx_cfo = rx * np.exp(-1j * 2.0 * math.pi * f_hat * k)
    # Estimate complex channel from CFO-corrected pilots (LS with known tx).
    denom = float(np.sum(np.abs(pilot_tx) ** 2))
    h_est = complex(np.sum(rx_cfo[:P] * np.conj(pilot_tx)) / max(denom, 1e-15))
    sigma_pilot = estimate_sigma_from_pilots(rx_cfo[:P], pilot_tx, h_est)
    # Phase/amplitude equalization to real gain |h| (preserves noise variance).
    h_abs = max(float(abs(h_est)), 1e-9)
    rot = np.conj(h_est) / h_abs
    data_eq = rx_cfo[P:] * rot  # y ≈ (|h|*scale) * c + rotated noise
    return {
        "data_eq": data_eq.reshape(T, 4),
        "h_est": h_est,
        "h_abs": h_abs,
        "effective_gain": h_abs * scale,
        "cfo_est": f_hat,
        "sigma_pilot": sigma_pilot,
        "sigma_used": sigma_pilot,
        "scale": scale,
        "pilot_overhead_fraction": P / float(n_total),
        "n_pilot": P,
        "n_data_symbols": n_data,
        "rx_frame": rx,
        "tx_frame": frame,
    }


# ---------------------------------------------------------------------------
# Phase-invariant projective decoding on CP^3
# ---------------------------------------------------------------------------
def projective_angles_deg(codebook: np.ndarray, pairs: np.ndarray) -> dict:
    """Projective CP^3 separation angle arccos(|dot|) for cosine pairs."""
    c = np.asarray(codebook, dtype=np.float64)
    if pairs is None or len(pairs) == 0:
        return {"mean_deg": 0.0, "min_deg": 0.0, "fraction_lt_30": 0.0}
    dots = np.sum(c[pairs[:, 0]] * c[pairs[:, 1]], axis=1)
    absd = np.clip(np.abs(dots), 0.0, 1.0)
    ang = np.degrees(np.arccos(absd))
    real_ang = np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))
    return {
        "mean_deg": float(np.mean(ang)),
        "median_deg": float(np.median(ang)),
        "min_deg": float(np.min(ang)),
        "max_deg": float(np.max(ang)),
        "mean_real_angle_deg": float(np.mean(real_ang)),
        "fraction_lt_30_deg": float(np.mean(ang < 30.0)),
        "fraction_lt_15_deg": float(np.mean(ang < 15.0)),
        "exact_antipodal_equivalence_fraction": float(np.mean(absd > 1.0 - 1e-6)),
    }


def projective_candidates_batch(
    received_words_z: np.ndarray,
    codebook_real: np.ndarray,
    sigma: float,
    *,
    top_k: int = 15,
    normalize_burst: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Top-K candidates + Gaussian profile LL under global phase invariance.

    For complex y in C^4 and unit complex c in C^4, the likelihood after
    maximizing over an unknown common phase e^{j theta} is proportional to
    exp(-d^2/(2 sigma^2)) with
        d^2 = ||y - e^{j theta} c||^2 = ||y||^2 + ||c||^2 - 2|<y,c>|.
    This is invariant to global phase rotation (CP^3) but also identifies
    c with -c = e^{j pi} c, so antipodal codebook pairs become collisions.
    """
    Y = np.asarray(received_words_z, dtype=np.complex128)
    if Y.ndim == 1:
        Y = Y[None, :]
    T = Y.shape[0]
    cb_complex = real8_to_complex_words(codebook_real)  # (V,4)
    if normalize_burst:
        # Remove unknown flat channel amplitude without using pilots.
        power = float(np.mean(np.sum(np.abs(Y) ** 2, axis=1)))
        scale = 1.0 / math.sqrt(max(power, 1e-12))
        Yn = Y * scale
        sigma_eff = float(sigma) * scale
    else:
        Yn = Y
        sigma_eff = float(sigma)
    norms_y = np.sum(np.abs(Yn) ** 2, axis=1)  # (T,)
    dots = Yn @ np.conj(cb_complex).T  # (T,V) complex: sum y_m conj(c_m)
    abs_dots = np.abs(dots)
    k = min(int(top_k), cb_complex.shape[0])
    # Pre-rank by |inner product| (larger is better).
    idx = np.argpartition(-abs_dots, k - 1, axis=1)[:, :k]
    row_idx = np.arange(T)[:, None]
    sel_abs = abs_dots[row_idx, idx]
    order = np.argsort(-sel_abs, axis=1, kind="stable")
    idx = idx[row_idx, order]
    sel_abs = abs_dots[row_idx, idx]
    norms2 = np.sum(cb_complex.real ** 2 + cb_complex.imag ** 2, axis=1)
    # profile residual distance (using original norm or normalized? use Yn)
    d2 = norms_y[:, None] + norms2[idx] - 2.0 * sel_abs
    d2 = np.maximum(d2, 0.0)
    sigma_eff = max(float(sigma_eff), 1e-12)
    const = -0.5 * Y.shape[1] * math.log(2.0 * math.pi * sigma_eff * sigma_eff)
    ll = const - d2 / (2.0 * sigma_eff * sigma_eff)
    return idx.astype(np.int64), ll.astype(np.float64)


def soft_beam_decode_projective(
    received_words_z: np.ndarray,
    codebook_real: np.ndarray,
    lm_scorer,
    sigma: float,
    *,
    lm_weight: float = 0.5,
    beam_width: int = 8,
    top_k: int = 15,
    normalize_burst: bool = True,
) -> np.ndarray:
    idx, ll = projective_candidates_batch(
        received_words_z, codebook_real, sigma, top_k=top_k,
        normalize_burst=normalize_burst,
    )
    return soft_beam_decode_from_candidates(
        idx, ll, lm_scorer, lm_weight=lm_weight, beam_width=beam_width
    )


__all__ = [
    "apply_burst_fade",
    "apply_hard_clip",
    "apply_impairments",
    "apply_rapp_pa",
    "complex_words_to_real8",
    "draw_fading_gains",
    "estimate_sigma_blind",
    "estimate_sigma_from_pilots",
    "papr_metrics",
    "pilot_equalize_burst",
    "pilot_overhead_scale",
    "projective_angles_deg",
    "projective_candidates_batch",
    "qpsk_pilot",
    "real8_to_complex_words",
    "soft_beam_decode_projective",
    "symbol_powers",
    "zadoff_chu",
]
