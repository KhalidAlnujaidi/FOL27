"""SDR-style baseband waveform + RF-impairment loopback validation.

No physical USRP/PlutoSDR hardware is attached in this environment.  This
module therefore implements the full sample-level transmitter/receiver chain
that would run on an SDR (pulse shaping, carrier frequency offset, timing
offset, phase noise, flat fading/burst deep fade, AWGN, AGC, 8-bit ADC,
pilot-based timing/CFO/channel estimation, and soft semantic decoding) and
runs it as a CPU loopback.  Results are reported explicitly as an impairment
loopback, not as over-the-air measurements.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .channel_sim import snr_to_sigma
from .semantic_receiver import soft_beam_decode_phrase

# Known QPSK preamble (unit-energy symbols) used for timing/CFO/CSI estimation.
_PILOT_BITS = np.asarray(
    [1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1], dtype=np.uint8
)
_PILOT = (
    (1.0 - 2.0 * _PILOT_BITS[0::2])
    + 1j * (1.0 - 2.0 * _PILOT_BITS[1::2])
) / math.sqrt(2.0)
N_PILOT = int(_PILOT.size)


def real8_to_symbols(x: np.ndarray) -> np.ndarray:
    """Convert real 8-d word rows to 4 complex symbols per word."""
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 1:
        a = a[None, :]
    if a.shape[1] % 2 != 0:
        raise ValueError("even real dimension required")
    return a[:, 0::2] + 1j * a[:, 1::2]


def symbols_to_real8(z: np.ndarray) -> np.ndarray:
    """Convert complex symbols (4 per word) back to real 8-d rows."""
    a = np.asarray(z, dtype=np.complex128)
    if a.ndim == 1:
        a = a[None, :]
    out = np.empty((a.shape[0], 2 * a.shape[1]), dtype=np.float64)
    out[:, 0::2] = a.real
    out[:, 1::2] = a.imag
    return out


def _upsample_rect(symbols: np.ndarray, sps: int) -> np.ndarray:
    """Upsample complex symbols with a unit-energy rectangular pulse."""
    a = np.asarray(symbols, dtype=np.complex128).reshape(-1)
    scale = 1.0 / math.sqrt(float(sps))
    return np.repeat(a * scale, sps)


def _match_filter_rect(samples: np.ndarray, sps: int) -> np.ndarray:
    """Integrate-and-dump matched filter at symbol centres (aligned start)."""
    a = np.asarray(samples, dtype=np.complex128)
    n_sym = a.size // sps
    if n_sym <= 0:
        return np.zeros(0, dtype=np.complex128)
    block = a[: n_sym * sps].reshape(n_sym, sps)
    return block.sum(axis=1) / math.sqrt(float(sps))


def _shift_samples(samples: np.ndarray, delay_samples: float) -> np.ndarray:
    """Fractional advance/delay using linear interpolation (complex-safe)."""
    a = np.asarray(samples, dtype=np.complex128)
    n = np.arange(a.size, dtype=np.float64) - float(delay_samples)
    re = np.interp(n, np.arange(a.size, dtype=np.float64), a.real, left=0.0, right=0.0)
    im = np.interp(n, np.arange(a.size, dtype=np.float64), a.imag, left=0.0, right=0.0)
    return re + 1j * im


def _estimate_timing_and_demod(
    rx_wave: np.ndarray,
    sps: int,
    n_data_symbols: int,
) -> np.ndarray:
    """Estimate fractional sample timing from preamble and demodulate frame."""
    n_total_sym = N_PILOT + n_data_symbols
    total_len = n_total_sym * sps
    best_score = -1.0
    best_tau = 0.0
    best_syms = None
    # Coarse/fine scan of fractional sampling offset in [-0.75, 0.75] samples.
    for tau in np.linspace(-0.75, 0.75, 31):
        shifted = _shift_samples(rx_wave, tau)
        syms = _match_filter_rect(shifted, sps)
        if syms.size < N_PILOT:
            continue
        # Correlate preamble against known pilot pattern (CFO-tolerant magnitude).
        corr = np.sum(syms[:N_PILOT] * np.conj(_PILOT))
        score = float(abs(corr))
        if score > best_score:
            best_score = score
            best_tau = float(tau)
            best_syms = syms
    if best_syms is None:
        shifted = _shift_samples(rx_wave, 0.0)
        best_syms = _match_filter_rect(shifted, sps)
    return best_syms[:n_total_sym]


def _correct_cfo_and_estimate_channel(
    syms: np.ndarray,
    n_data_symbols: int,
    timing_sps: int = 1,
) -> tuple[np.ndarray, complex, float]:
    """Estimate and remove CFO from pilot symbols, then estimate channel gain."""
    pilot = syms[:N_PILOT]
    # ratio[k] ≈ h * exp(j*2*pi*f*k)
    ratio = pilot * np.conj(_PILOT)
    # Average adjacent phase advance robustly.
    if N_PILOT >= 2:
        prod = np.sum(ratio[1:] * np.conj(ratio[:-1]))
        f_est = float(np.angle(prod) / (2.0 * math.pi))
    else:
        f_est = 0.0
    # Correct phase across all symbols (symbol-rate CFO).
    k = np.arange(syms.size, dtype=np.float64)
    corrected = syms * np.exp(-1j * 2.0 * math.pi * f_est * k)
    # After CFO correction, estimate complex channel from pilots (LS).
    pilot_corr = corrected[:N_PILOT]
    h_est = complex(np.sum(pilot_corr * np.conj(_PILOT)) / N_PILOT)
    # Residual pilot error gives an empirical noise estimate (complex variance).
    resid = pilot_corr - h_est * _PILOT
    # complex noise variance -> per-real-dim sigma² = var_complex/2
    var_c = float(np.mean(np.abs(resid) ** 2))
    sigma_est = math.sqrt(max(var_c / 2.0, 1e-12))
    return corrected, h_est, sigma_est


def rf_loopback_transmit_receive(
    codebook: np.ndarray,
    word_ids: Sequence[int],
    lm_scorer,
    snr_db: float,
    rng: np.random.Generator,
    *,
    sps: int = 8,
    impaired: bool = True,
    rayleigh: bool = True,
    per_word_fading: bool = False,
    burst: bool = False,
    burst_db: float = -15.0,
    cfo_cycles_per_symbol: float | None = None,
    timing_offset_samples: float | None = None,
    phase_noise_std_per_symbol: float = 0.006,
    adc_bits: int = 8,
    lm_weight: float = 0.5,
    beam_width: int = 8,
    top_k: int = 15,
) -> dict:
    """Run one phrase through the sample-level SDR-style loopback.

    Returns decoded ids and diagnostic impairment/EVM information.
    """
    ids = np.asarray(word_ids, dtype=np.int64)
    T = int(ids.size)
    if T == 0:
        return {"decoded": np.zeros(0, dtype=np.int64)}

    cb = np.asarray(codebook, dtype=np.float64)
    x_words = cb[ids]  # (T, 8)
    data_syms = real8_to_symbols(x_words).reshape(-1)
    n_data = int(data_syms.size)
    frame_syms = np.concatenate([_PILOT, data_syms])
    n_total = int(frame_syms.size)
    wave = _upsample_rect(frame_syms, sps)

    if not impaired:
        # Ideal reference: no CFO/timing/phase/AGC/ADC/fading, rectangular symbol
        # samples with independent AWGN at exact matched-filter SNR.
        sigma_real = float(snr_to_sigma(snr_db))
        # per-complex-sample noise std such that matched-filter output complex
        # noise variance = N0_complex = 2*sigma_real^2 = 1/SNR_lin.
        sigma_sample = math.sqrt(2.0 * sigma_real * sigma_real)
        rx = wave + sigma_sample * (rng.normal(size=wave.size) + 1j * rng.normal(size=wave.size)) / math.sqrt(2.0)
        syms = _match_filter_rect(rx, sps)[:n_total]
        data_hat = syms[N_PILOT : N_PILOT + n_data]
        z = symbols_to_real8(data_hat.reshape(T, 4))
        dec = soft_beam_decode_phrase(
            z, cb, lm_scorer, sigma_real,
            lm_weight=lm_weight, beam_width=beam_width, top_k=top_k,
        )
        return {
            "decoded": dec,
            "evm": 0.0,
            "cfo_est": 0.0,
            "timing_tau": 0.0,
            "h_abs": 1.0,
            "sigma_est": sigma_real,
            "sigma_used": sigma_real,
            "tx_symbols": data_syms,
            "rx_equalized_symbols": data_hat,
        }

    # Draw impairments.
    if cfo_cycles_per_symbol is None:
        cfo_cycles_per_symbol = float(rng.uniform(-0.01, 0.01))
    if timing_offset_samples is None:
        timing_offset_samples = float(rng.uniform(-0.6, 0.6))
    sigma_real = float(snr_to_sigma(snr_db))
    # Per-complex-sample AWGN variance: matched-filter output complex variance
    # = N0_complex = 1/SNR_lin = 2*sigma_real^2.
    sigma_sample = math.sqrt(2.0 * sigma_real * sigma_real)

    # Flat Rayleigh channel (quasi-static over the short phrase), optionally
    # with independent per-word Rayleigh gains inside the phrase.
    if rayleigh:
        h = complex(
            rng.normal(0.0, 1.0 / math.sqrt(2.0)),
            rng.normal(0.0, 1.0 / math.sqrt(2.0)),
        )
    else:
        h = 1.0 + 0.0j
    gain_syms = np.full(n_total, h, dtype=np.complex128)
    if rayleigh and per_word_fading:
        for wi in range(T):
            hw = complex(
                rng.normal(0.0, 1.0 / math.sqrt(2.0)),
                rng.normal(0.0, 1.0 / math.sqrt(2.0)),
            )
            gain_syms[N_PILOT + wi * 4 : N_PILOT + (wi + 1) * 4] = hw
    if burst and T > 0:
        max_len = min(2, T)
        length = int(rng.integers(1, max_len + 1))
        start = int(rng.integers(0, T - length + 1))
        amp = 10.0 ** (float(burst_db) / 20.0)
        s0 = N_PILOT + start * 4
        s1 = N_PILOT + (start + length) * 4
        gain_syms[s0:s1] *= amp

    # Symbol-level channel + phase noise, then sample waveform.
    phase_noise = np.zeros(n_total, dtype=np.float64)
    if phase_noise_std_per_symbol > 0:
        steps = rng.normal(0.0, phase_noise_std_per_symbol, size=n_total)
        phase_noise = np.cumsum(steps)
        phase_noise -= phase_noise[:N_PILOT].mean()
    # CFO phase at each symbol index (repeated per sample by upsample).
    k_sym = np.arange(n_total, dtype=np.float64)
    cfo_phase = 2.0 * math.pi * float(cfo_cycles_per_symbol) * k_sym
    # Initial random carrier phase estimated by receiver from pilot.
    init_phase = float(rng.uniform(-math.pi, math.pi))
    sym_gains = gain_syms * np.exp(1j * (cfo_phase + phase_noise + init_phase))
    tx_wave = _upsample_rect(frame_syms * sym_gains, sps)
    # Fractional timing offset (samples): delay waveform.
    tx_wave = _shift_samples(tx_wave, float(timing_offset_samples))
    # AGC: random amplitude scale then normalisation at receiver; here apply
    # a random gain and add AWGN at sample level.
    agc_gain = float(rng.uniform(0.25, 4.0))
    rx_wave = agc_gain * tx_wave
    noise = (
        rng.normal(size=rx_wave.size) + 1j * rng.normal(size=rx_wave.size)
    ) * (sigma_sample / math.sqrt(2.0))
    # Note: per-complex noise variance = 2*(sigma_sample/sqrt2)^2 = sigma_sample^2.
    rx_wave = rx_wave + noise

    # Receiver AGC: normalise RMS to 0.5 (fixed headroom), then 8-bit ADC.
    rms = float(np.sqrt(np.mean(np.abs(rx_wave) ** 2)))
    agc_scale = 1.0
    if rms > 1e-12:
        agc_scale = 0.5 / rms
        rx_wave = rx_wave * agc_scale
    sigma_rx = float(sigma_real) * agc_scale
    if adc_bits is not None and adc_bits > 0:
        levels = 2 ** (int(adc_bits) - 1)
        # full-scale [-1, 1] then signed uniform quantiser
        re_q = np.clip(rx_wave.real, -1.0, 1.0)
        im_q = np.clip(rx_wave.imag, -1.0, 1.0)
        step = 2.0 / (2 * levels)
        re_q = np.round((re_q + 1.0) / step) * step - 1.0
        im_q = np.round((im_q + 1.0) / step) * step - 1.0
        rx_wave = re_q + 1j * im_q

    # Receiver: timing + matched filter.
    syms = _estimate_timing_and_demod(rx_wave, sps, n_data)
    # CFO correction and channel estimate.
    corrected, h_est, sigma_est = _correct_cfo_and_estimate_channel(syms, n_data)
    # Phase compensate and keep real amplitude for known-CSI likelihood.
    h_abs = float(abs(h_est))
    if h_abs < 1e-9:
        h_abs = 1e-9
        phase_rot = 1.0 + 0.0j
    else:
        phase_rot = np.conj(h_est) / h_abs
    data_hat = corrected[N_PILOT : N_PILOT + n_data] * phase_rot
    z = symbols_to_real8(data_hat.reshape(T, 4))
    # Use the larger of AGC-scaled thermal sigma and residual-pilot noise
    # estimate so the receiver does not become overconfident under phase or
    # quantisation noise.
    sigma_used = max(float(sigma_rx), float(sigma_est))
    fading_gains = np.full(T, h_abs, dtype=np.float64)
    dec = soft_beam_decode_phrase(
        z,
        cb,
        lm_scorer,
        sigma_used,
        lm_weight=lm_weight,
        beam_width=beam_width,
        top_k=top_k,
        fading_gains=fading_gains,
    )
    # EVM with respect to ideal transmitted data symbols (after delay/phase align).
    # data_hat is phase-aligned, so compare against |h|*data_syms (burst words
    # intentionally differ when a deep fade is present, so EVM includes them).
    nominal_h = max(abs(h), 1e-12)
    ideal = (
        gain_syms[N_PILOT : N_PILOT + n_data] / nominal_h
    ) * h_abs * data_syms
    evm = float(
        np.sqrt(
            np.mean(np.abs(data_hat - ideal) ** 2)
            / max(np.mean(np.abs(ideal) ** 2), 1e-12)
        )
    ) if data_syms.size else 0.0
    return {
        "decoded": dec,
        "evm": evm,
        "cfo_est": float(0.0),  # reserved / filled by caller if needed
        "timing_tau": float(0.0),
        "h_abs": h_abs,
        "sigma_est": float(sigma_est),
        "sigma_used": float(sigma_used),
        "tx_symbols": data_syms,
        "rx_equalized_symbols": data_hat,
    }


def _boot_ci(vals: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, list[float]]:
    a = np.asarray(vals, dtype=np.float64)
    mean = float(np.mean(a))
    if a.size <= 1:
        return mean, [mean, mean]
    rng = np.random.default_rng(seed)
    boots = np.empty(int(n_boot), dtype=np.float64)
    for i in range(int(n_boot)):
        idx = rng.integers(0, a.size, size=a.size)
        boots[i] = float(np.mean(a[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mean, [float(lo), float(hi)]


def evaluate_rf_loopback(
    vocab,
    codebook: np.ndarray,
    lm_scorer,
    phrase_ids: Sequence[np.ndarray],
    orig_means: np.ndarray,
    *,
    categories: Sequence[str] | None = None,
    intent_names: Sequence[str] | None = None,
    intent_centroids: np.ndarray | None = None,
    snrs: Sequence[float] = (4.0, 6.0, 8.0, 10.0, 12.0),
    trials: int = 3,
    impaired: bool = True,
    rayleigh: bool = True,
    per_word_fading: bool = False,
    burst: bool = False,
    seed_base: int = 880_000,
    lm_weight: float = 0.5,
    n_boot: int = 1000,
) -> dict:
    """Run SNR sweep over in-domain phrases and collect semantic/RF metrics."""
    from .intent_eval import classify_word_ids

    # Intent centroids are built by caller and passed via attribute? keep simple:
    # compute raw metrics here; intent/centroids handled in post_letters_eval.
    cb = np.asarray(codebook, dtype=np.float64)
    rows = []
    for si, snr in enumerate(snrs):
        sigma = float(snr_to_sigma(float(snr)))
        nphr = len(phrase_ids)
        exact_arr = np.zeros((int(trials), nphr), dtype=np.float64)
        word_arr = np.zeros_like(exact_arr)
        phrase_arr = np.zeros_like(exact_arr)
        intent_arr = np.zeros_like(exact_arr)
        lat_arr = np.zeros_like(exact_arr)
        evm_arr = np.zeros_like(exact_arr)
        # pilot overhead: 8 pilot symbols per phrase + 4 data symbols/word
        uses_arr = np.zeros_like(exact_arr)
        import time as _time

        for trial in range(int(trials)):
            for pi, ids in enumerate(phrase_ids):
                ids = np.asarray(ids, dtype=np.int64)
                rng = np.random.default_rng(
                    int(seed_base) + si * 1000 + trial * 10000 + pi
                )
                t0 = _time.perf_counter()
                out = rf_loopback_transmit_receive(
                    cb, ids, lm_scorer, float(snr), rng,
                    impaired=impaired, rayleigh=rayleigh,
                    per_word_fading=per_word_fading, burst=burst,
                    lm_weight=lm_weight,
                )
                lat_arr[trial, pi] = (_time.perf_counter() - t0) * 1000.0
                dec = np.asarray(out["decoded"], dtype=np.int64)
                exact_arr[trial, pi] = np.sum(dec == ids) / max(1, len(ids))
                word_arr[trial, pi] = float(np.mean(np.sum(vocab.matrix[ids] * vocab.matrix[dec], axis=1)))
                dm = vocab.matrix[dec].mean(axis=0)
                dn = float(np.linalg.norm(dm))
                phrase_arr[trial, pi] = float(orig_means[pi] @ (dm / max(dn, 1e-12)))
                if categories is not None and intent_names is not None and intent_centroids is not None:
                    pred, _ = classify_word_ids(dec, vocab, list(intent_names), intent_centroids)
                    intent_arr[trial, pi] = float(pred == categories[pi])
                evm_arr[trial, pi] = out["evm"]
                uses_arr[trial, pi] = (len(ids) * 4.0 + N_PILOT) / max(1, len(ids))
        def _stat(arr, seed_off=0):
            mean, ci = _boot_ci(arr.reshape(-1), n_boot=n_boot, seed=si * 10 + seed_off)
            return mean, ci
        ex_m, ex_ci = _stat(exact_arr, 1)
        wc_m, wc_ci = _stat(word_arr, 2)
        pc_m, pc_ci = _stat(phrase_arr, 3)
        it_m, it_ci = _stat(intent_arr, 4)
        ev_flat = evm_arr.reshape(-1)
        lat_flat = lat_arr.reshape(-1)
        payload_bits = math.log2(vocab.size)
        avg_uses = float(np.mean(uses_arr))
        rows.append(
            {
                "snr_db": float(snr),
                "exact": ex_m,
                "semantic_cosine": wc_m,
                "phrase_cosine": pc_m,
                "intent_accuracy": it_m,
                "ci": {
                    "exact": ex_ci,
                    "semantic_cosine": wc_ci,
                    "phrase_cosine": pc_ci,
                    "intent_accuracy": it_ci,
                },
                "evm_rms": float(np.sqrt(np.mean(np.square(ev_flat)))) if ev_flat.size else 0.0,
                "evm_median": float(np.median(ev_flat)) if ev_flat.size else 0.0,
                "evm_p95": float(np.percentile(ev_flat, 95)) if ev_flat.size else 0.0,
                "mean_latency_ms_per_phrase": float(np.mean(lat_flat)),
                "median_latency_ms_per_phrase": float(np.median(lat_flat)),
                "p95_latency_ms_per_phrase": float(np.percentile(lat_flat, 95)),
                "effective_bpcu_with_pilot_overhead": float(payload_bits / avg_uses),
                "pilot_overhead_fraction": float(N_PILOT / (avg_uses * 4.0)),
            }
        )
    return {"rows": rows, "trials": int(trials), "impaired": bool(impaired)}


__all__ = [
    "N_PILOT",
    "evaluate_rf_loopback",
    "real8_to_symbols",
    "rf_loopback_transmit_receive",
    "symbols_to_real8",
]
