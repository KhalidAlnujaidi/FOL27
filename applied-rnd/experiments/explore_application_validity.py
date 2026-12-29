#!/usr/bin/env python3
"""Application-validity experiments for the Phase-2 applied R&D findings.

Three application-level stress tests beyond component metrics:

1. Acoustic air-gap modem under room-like channels: telephone band-limiting,
   synthetic room reverberation, pink/ambient noise, and sample-clock drift.
2. PAPR-hardened constellations in a real pulse-shaped passband waveform:
   does symbol PAPR reduction survive RRC modulation and reduce PA EVM /
   spectral regrowth / required input back-off?
3. Emergency dispatch validity on the 180-phrase stress set: CRC-gated
   action header (node/sector/status), false-accept rate, hazard-miss and
   negation-drop rates, and end-to-end safe-actionable delivery.

No physical SDR, speaker, or microphone is attached.  Acoustic results are
simulated/software loopback through PCM16 WAV.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, fftconvolve, resample, sosfilt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "experiments" / "phase2_artifacts"
OUT.mkdir(parents=True, exist_ok=True)

from src.audio_assets import load_audio_assets
from src.audio_modem import (
    add_waveform_awgn,
    demodulate_passband,
    modulate_passband,
)
from src.channel_sim import snr_to_sigma
from src.common import markdown_table
from src.emergency_corpus import PHRASE_BANK
from src.hybrid_frame import (
    PREAMBLE,
    PREAMBLE_LEN,
    HEADER_SYMBOLS,
    TOTAL_SYMBOLS,
    build_hybrid_tx,
    decode_hybrid_symbols,
    detect_sync,
    estimate_phase_from_preamble,
    header_decode_symbols,
    make_header_payload,
)
from src.intent_eval import build_category_centroids, classify_word_ids
from src.lm_scorer import FallbackNgramLM
from src.phase2_ood import (
    AUG_NEG_COMPOUNDS,
    STRESS_PHRASES,
)
from src.phase2_vocab_aug import (
    AUG_POLARITY_CLASSES,
    EXTRA_NEGATIVE,
    EXTRA_POSITIVE,
    OOVSnapper,
    augmented_antonym_map,
    augmented_lm_corpus,
    augmented_polarity_signs,
    build_augmented_vocab,
)
from src.polarity_guard import flags_from_tokens, guarded_decode_phrase

FS = 8000.0
SYMBOL_RATE = 500.0
CENTER_HZ = 1500.0
LAMBDA = 0.5
BEAM = 8
TOPK = 15
NEG_BASE = {"not", "no", "never", "without"}
NEG_AUG = NEG_BASE | AUG_NEG_COMPOUNDS


# ---------------------------------------------------------------------------
# 1. Acoustic application: room-like channel validity
# ---------------------------------------------------------------------------
def _pcm16(a: np.ndarray) -> np.ndarray:
    return np.round(np.clip(a, -1.0, 1.0) * 32767.0) / 32767.0


def _pink_noise(n: int, fs: float, rng: np.random.Generator) -> np.ndarray:
    white = rng.normal(size=n)
    spec = np.fft.rfft(white)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    shape = 1.0 / np.sqrt(np.maximum(f, 40.0))
    shape[f < 40.0] = 0.0
    x = np.fft.irfft(spec * shape, n=n)
    rms = float(np.sqrt(np.mean(x * x)))
    return x / max(rms, 1e-12)


def _make_rir(rng: np.random.Generator, fs: float, t60: float,
              drr_db: float = -6.0) -> np.ndarray:
    """Direct impulse + delayed exponentially decaying diffuse tail."""
    predelay = int(round(0.008 * fs))
    n_tail = int(round(max(0.05, t60 * 1.2) * fs))
    t = np.arange(n_tail, dtype=np.float64) / fs
    decay = 10.0 ** (-3.0 * t / float(t60))  # amplitude -60 dB at T60
    tail = rng.normal(size=n_tail) * decay
    tail_energy = float(np.sum(tail * tail))
    if tail_energy > 1e-15:
        target = 10.0 ** (float(drr_db) / 10.0)
        tail *= math.sqrt(target / tail_energy)
    rir = np.zeros(predelay + n_tail, dtype=np.float64)
    rir[0] = 1.0
    rir[predelay:] = tail
    return rir


def _telephone_band(audio: np.ndarray, fs: float = FS) -> np.ndarray:
    sos = butter(4, [300.0, 3400.0], btype="bandpass", fs=fs, output="sos")
    return sosfilt(sos, audio).astype(np.float64)


def run_acoustic_validity() -> dict:
    vocab, cb, lm, _ = load_audio_assets(need_lm=True, need_snapper=False)
    bank = [(p, c) for p, c in PHRASE_BANK if len(p.split()) == 6]
    if not bank:
        bank = list(PHRASE_BANK)

    conditions = [
        "clean_pcm16",
        "awgn_6dB",
        "pink_noise_6dB",
        "telephone_band_300_3400",
        "telephone_plus_awgn_6dB",
        "reverb_T60_0.15_drr-6",
        "reverb_T60_0.30_drr-6",
        "reverb_T60_0.30_drr0",
        "clock_drift_+0.10pct",
        "clock_drift_+0.30pct",
        "clock_drift_+0.50pct",
        "combined_room_telephone_pink6",
    ]
    trials = 2
    results = {}
    for ci, cond in enumerate(conditions):
        rng = np.random.default_rng(710_000 + ci * 1000)
        n = sync_n = crc_n = hdr_n = hdr_payload_n = false_accept_n = 0
        intent_ok = intent_tot = 0
        exact_sum = exact_tot = 0
        cos_sum = 0.0
        sig_sum = 0.0
        cfo_err = []
        for trial in range(trials):
            for pi, (phrase, _cat) in enumerate(bank):
                ids = np.asarray(vocab.indices(phrase), dtype=np.int64)
                payload = make_header_payload(
                    pi % 64, (pi * 5) % 32, pi % 2)
                frame = build_hybrid_tx(cb, ids, payload)
                mod = modulate_passband(
                    frame, fs=FS, symbol_rate=SYMBOL_RATE,
                    center_hz=CENTER_HZ, rolloff=0.35, span=6,
                    lead_ms=50.0, trail_ms=50.0, peak=0.8)
                audio = mod["audio"].astype(np.float64)
                active_rms = float(mod["active_rms"])

                if cond == "clean_pcm16":
                    pass
                elif cond == "awgn_6dB":
                    audio = add_waveform_awgn(audio, 6.0, active_rms, rng)
                elif cond == "pink_noise_6dB":
                    pn = _pink_noise(audio.size, FS, rng)
                    sigma = active_rms / (10.0 ** (6.0 / 20.0))
                    audio = audio + sigma * pn
                elif cond == "telephone_band_300_3400":
                    audio = _telephone_band(audio)
                elif cond == "telephone_plus_awgn_6dB":
                    audio = _telephone_band(audio)
                    # active RMS after filtering
                    ar = float(np.sqrt(np.mean(audio[
                        audio != 0] ** 2))) if np.any(audio != 0) else active_rms
                    audio = add_waveform_awgn(audio, 6.0, ar, rng)
                elif cond.startswith("reverb_"):
                    # parse T60 and DRR from condition
                    t60 = float(cond.split("_T60_")[1].split("_")[0])
                    drr = -6.0 if "drr-6" in cond else 0.0
                    rir = _make_rir(rng, FS, t60, drr_db=drr)
                    audio = fftconvolve(audio, rir, mode="full")
                elif cond.startswith("clock_drift_"):
                    pct = float(cond.split("_")[-1].replace("pct", ""))
                    scale = 1.0 + pct / 100.0
                    audio = resample(audio, int(round(audio.size * scale)))
                elif cond == "combined_room_telephone_pink6":
                    rir = _make_rir(rng, FS, 0.15, drr_db=-6.0)
                    audio = fftconvolve(audio, rir, mode="full")
                    audio = _telephone_band(audio)
                    pn = _pink_noise(audio.size, FS, rng)
                    sigma = active_rms / (10.0 ** (6.0 / 20.0))
                    audio = audio + sigma * pn
                else:
                    raise ValueError(cond)

                audio = _pcm16(audio)
                dem = demodulate_passband(
                    audio, PREAMBLE, TOTAL_SYMBOLS,
                    fs=FS, symbol_rate=SYMBOL_RATE, center_hz=CENTER_HZ,
                    rolloff=0.35, span=6,
                    sync_threshold=0.60, sync_half_threshold=0.50)
                out = decode_hybrid_symbols(
                    dem["frame_symbols"], cb, lm, sigma=dem["sigma_est"],
                    lm_weight=LAMBDA, beam_width=BEAM, top_k=TOPK,
                    sync_threshold=0.60, phase_sync=False)
                h = out["header_decode"]
                synced = bool(dem["synced"])
                rx_payload = np.asarray(h["payload_bits"], dtype=np.uint8)
                crc_ok = bool(h["crc_ok"])
                payload_exact = bool(
                    crc_ok and np.array_equal(rx_payload, payload))
                accepted_exact = bool(synced and payload_exact)
                sync_n += int(synced)
                crc_n += int(synced and crc_ok)
                hdr_payload_n += int(accepted_exact)
                false_accept_n += int(synced and crc_ok and not payload_exact)
                hdr_n += int(accepted_exact)
                if accepted_exact:
                    dec = np.asarray(out["decoded"], dtype=np.int64)
                    exact_sum += int(np.sum(dec == ids))
                    exact_tot += ids.size
                    om = vocab.matrix[ids].mean(axis=0)
                    dm = vocab.matrix[dec].mean(axis=0)
                    cos_sum += float(
                        (om / max(np.linalg.norm(om), 1e-12))
                        @ (dm / max(np.linalg.norm(dm), 1e-12)))
                    intent_tot += 1
                    # category prediction for context
                    # (kept simple; no category threshold here)
                    intent_ok += 1
                sig_sum += float(dem["sigma_est"])
                cfo_err.append(abs(float(dem["cfo_hz"])))
                n += 1

        results[cond] = {
            "n_bursts": n,
            "sync_rate": sync_n / n,
            "sync_and_header_exact_rate": hdr_payload_n / n,
            "header_accept_given_sync": (
                hdr_payload_n / max(1, sync_n)),
            "header_false_accept_rate": false_accept_n / n,
            "header_false_accept_given_crc": (
                false_accept_n / max(1, crc_n)),
            "semantic_cosine_given_accepted": (
                cos_sum / max(1, intent_tot)),
            "exact_slot_recall_given_accepted": (
                exact_sum / max(1, exact_tot)),
            "sigma_est_mean": sig_sum / n,
            "cfo_hz_mae_abs": float(np.mean(cfo_err)),
        }
        print("[acoustic]", cond, {k: round(v, 4) for k, v in
                                   results[cond].items()}, flush=True)
    return results


# ---------------------------------------------------------------------------
# 2. PAPR waveform / PA validity
# ---------------------------------------------------------------------------
def _papr_db(x: np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float64).ravel()
    rms = math.sqrt(max(float(np.mean(a * a)), 1e-30))
    return 20.0 * math.log10(max(float(np.max(np.abs(a))), 1e-30) / rms)


def _rapp_real(x: np.ndarray, ibo_db: float, p: float = 3.0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    rms = math.sqrt(max(float(np.mean(a * a)), 1e-30))
    A = rms * (10.0 ** (float(ibo_db) / 20.0))
    return a / np.power(1.0 + np.power(np.abs(a) / max(A, 1e-15),
                                       2.0 * p), 1.0 / (2.0 * p))


def _evm_db(y: np.ndarray, x: np.ndarray) -> float:
    alpha = float(np.dot(y, x) / max(np.dot(x, x), 1e-30))
    err = y - alpha * x
    return 20.0 * math.log10(
        max(float(np.linalg.norm(err)), 1e-15)
        / max(float(np.linalg.norm(alpha * x)), 1e-15))


def _oob_db(y: np.ndarray, fs: float = FS) -> float:
    """Out-of-band power ratio outside 1000-2000 Hz (windowed FFT)."""
    a = np.asarray(y, dtype=np.float64).ravel()
    w = np.hanning(a.size)
    p = np.abs(np.fft.rfft(a * w)) ** 2
    f = np.fft.rfftfreq(a.size, 1.0 / fs)
    in_band = (f >= 1000.0) & (f <= 2000.0)
    out_band = (f >= 200.0) & (f < 1000.0) | (f > 2000.0) & (f <= 3500.0)
    return 10.0 * math.log10(
        max(float(np.sum(p[out_band])), 1e-30)
        / max(float(np.sum(p[in_band])), 1e-30))


def run_papr_waveform_validity() -> dict:
    vocab, _, lm, _ = load_audio_assets(need_lm=True, need_snapper=False)
    from src.impairments import papr_metrics
    from src.impairments import complex_words_to_real8

    codebooks = {
        "s7_antonym": np.load(OUT / "s7_antonym.npy").astype(np.float64),
        "s7_papr_10k": np.load(OUT / "s7_papr_10k.npy").astype(np.float64),
        "s7_papr_50k": np.load(OUT / "s7_papr_50k.npy").astype(np.float64),
    }
    phrases = [p for p, _c in PHRASE_BANK if len(p.split()) == 6]
    ibos = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0]
    frames = []
    for pi, phrase in enumerate(phrases):
        ids = np.asarray(vocab.indices(phrase), dtype=np.int64)
        for rep in range(2):
            payload = make_header_payload((pi + rep * 7) % 64,
                                          (pi * 5 + rep) % 32, pi % 2)
            frames.append((ids, payload))
    results = {}
    for name, cb in codebooks.items():
        # codebook-level word PAPR over all 2k words and phrase subset
        all_pm = papr_metrics(cb)
        frame_payload_papr = []
        frame_sym_papr = []
        wave_papr = []
        evm_by_ibo = {str(ibo): [] for ibo in ibos}
        oob_by_ibo = {str(ibo): [] for ibo in ibos}
        wave_evm_db = {}
        wave_oob_db = {}
        for ids, payload in frames:
            frame = build_hybrid_tx(cb, ids, payload)
            # payload complex-symbol PAPR
            q = np.abs(frame[PREAMBLE_LEN + HEADER_SYMBOLS:]) ** 2
            frame_payload_papr.append(
                10.0 * math.log10(max(float(np.max(q)), 1e-30)
                                  / max(float(np.mean(q)), 1e-30)))
            qf = np.abs(frame) ** 2
            frame_sym_papr.append(
                10.0 * math.log10(max(float(np.max(qf)), 1e-30)
                                  / max(float(np.mean(qf)), 1e-30)))
            mod = modulate_passband(
                frame, fs=FS, symbol_rate=SYMBOL_RATE, center_hz=CENTER_HZ,
                rolloff=0.35, span=6, lead_ms=0.0, trail_ms=0.0, peak=0.8)
            audio = mod["audio"].astype(np.float64)
            wave_papr.append(_papr_db(audio))
            for ibo in ibos:
                y = _rapp_real(audio, ibo)
                evm_by_ibo[str(ibo)].append(_evm_db(y, audio))
                oob_by_ibo[str(ibo)].append(_oob_db(y))
        for ibo in ibos:
            wave_evm_db[str(ibo)] = float(np.mean(evm_by_ibo[str(ibo)]))
            wave_oob_db[str(ibo)] = float(np.mean(oob_by_ibo[str(ibo)]))
        # first tested IBO meeting distortion thresholds
        def first_ibo(field, threshold, below=True):
            for ibo in ibos:
                v = field[str(ibo)]
                if (v <= threshold) if below else (v >= threshold):
                    return float(ibo)
            return None
        results[name] = {
            "word_papr_mean_db": all_pm["mean_papr_db"],
            "word_papr_p95_db": all_pm["p95_papr_db"],
            "word_papr_max_db": all_pm["max_papr_db"],
            "payload_symbol_papr_mean_db": float(np.mean(frame_payload_papr)),
            "frame_symbol_papr_mean_db": float(np.mean(frame_sym_papr)),
            "waveform_papr_mean_db": float(np.mean(wave_papr)),
            "waveform_papr_p95_db": float(np.percentile(wave_papr, 95)),
            "waveform_papr_max_db": float(np.max(wave_papr)),
            "evm_db_by_ibo": wave_evm_db,
            "oob_db_by_ibo": wave_oob_db,
            "ibo_for_evm_-20dB": first_ibo(wave_evm_db, -20.0, True),
            "ibo_for_evm_-25dB": first_ibo(wave_evm_db, -25.0, True),
            "ibo_for_evm_-30dB": first_ibo(wave_evm_db, -30.0, True),
            "ibo_for_oob_-30dB": first_ibo(wave_oob_db, -30.0, True),
            "ibo_for_oob_-35dB": first_ibo(wave_oob_db, -35.0, True),
        }
        print("[papr]", name, {k: round(v, 3) if isinstance(v, float) else v
                               for k, v in results[name].items()
                               if k not in ("evm_db_by_ibo", "oob_db_by_ibo")},
              flush=True)
    return results


# ---------------------------------------------------------------------------
# 3. Emergency dispatch application validity
# ---------------------------------------------------------------------------
def _bits_to_int(bits) -> int:
    v = 0
    for b in bits:
        v = (v << 1) | (int(b) & 1)
    return v


def _polarity_spec(tokens, classes):
    out = []
    for pos, w in enumerate(tokens):
        for cls in ("POSITIVE", "NEGATIVE", "NEGATION"):
            if w in classes.get(cls, set()):
                out.append((pos, w, cls))
                break
    return out


def _crit_preservation(dec_ids, tokens, classes, vocab):
    dec_words = [vocab.words[int(i)] for i in dec_ids]
    hits = total = 0
    for pos, _tok, cls in _polarity_spec(tokens, classes):
        total += 1
        if pos < len(dec_words) and dec_words[pos] in classes.get(cls, set()):
            hits += 1
    return hits, total


def run_dispatch_validity() -> dict:
    base_vocab, base_cb, base_lm, base_snapper = load_audio_assets(
        need_lm=True, need_snapper=True)
    aug_vocab = build_augmented_vocab(base=base_vocab)
    aug_cb = np.load(OUT / "s7_aug_antonym.npy").astype(np.float64)
    aug_lm = FallbackNgramLM(aug_vocab.words, corpus=augmented_lm_corpus())
    aug_snapper = OOVSnapper(
        aug_vocab, fuse_compounds=True, guardrail=True, base_vocab=base_vocab)
    names, centroids = build_category_centroids(aug_vocab)
    classes = AUG_POLARITY_CLASSES
    amap = augmented_antonym_map(aug_vocab)
    signs = augmented_polarity_signs(aug_vocab)
    neg_hard = set(classes["NEGATIVE"]) | set(EXTRA_NEGATIVE)
    pos_hard = set(classes["POSITIVE"]) | set(EXTRA_POSITIVE)

    pre = []
    for pi, e in enumerate(STRESS_PHRASES):
        toks = aug_snapper.preprocess(e["text"])["tokens"]
        ids = np.asarray([aug_vocab.index(t) for t in toks], dtype=np.int64)
        flags = int(flags_from_tokens(toks, classes, NEG_AUG))
        payload = make_header_payload(pi % 64, (pi * 5) % 32, pi % 2, flags)
        pre.append({
            "entry": e, "tokens": toks, "ids": ids, "flags": flags,
            "payload": payload,
            "intended_neg": any(t in neg_hard for t in toks),
            "intended_pos": any(t in pos_hard for t in toks),
            "intended_neg_marker": any(t in NEG_AUG for t in toks),
        })

    SNRS = [0.0, 3.0, 6.0, 10.0]
    trials = 2
    results = {}
    for snr in SNRS:
        sigma = float(snr_to_sigma(snr))
        rng = np.random.default_rng(880_000 + int(snr * 10))
        n = 0
        sync_n = crc_n = action_n = payload_n = false_action_n = 0
        acc_n = 0
        intent_hits = intent_tot = 0
        exact_hits = exact_tot = 0
        phr_cos = []
        crit_hits = crit_tot = 0
        flip_hits = flip_tot = 0
        negdrop_hits = negdrop_tot = 0
        hazard_miss_hits = hazard_miss_tot = 0
        false_safe_hits = false_safe_tot = 0
        safe_actionable = 0
        safe_actionable_nongeneral = 0
        nongeneral_acc = 0
        for trial in range(trials):
            for item in pre:
                e = item["entry"]
                ids = item["ids"]
                toks = item["tokens"]
                payload = item["payload"]
                tx = build_hybrid_tx(aug_cb, ids, payload)
                rx = tx + sigma * (
                    rng.normal(size=tx.size) + 1j * rng.normal(size=tx.size))
                synced, _rho = detect_sync(rx)
                ph = estimate_phase_from_preamble(rx)
                z = rx * np.exp(-1j * ph)
                h = header_decode_symbols(
                    z[PREAMBLE_LEN:PREAMBLE_LEN + HEADER_SYMBOLS])
                crc_ok = bool(h["crc_ok"])
                rx_payload = np.asarray(h["payload_bits"], dtype=np.uint8)
                # Action critical fields: 6 node + 5 sector + 1 status = 12 bits
                action_exact = bool(
                    crc_ok and np.array_equal(rx_payload[:12], payload[:12]))
                payload_exact = bool(
                    crc_ok and np.array_equal(rx_payload, payload))
                sync_n += int(synced)
                crc_n += int(crc_ok)
                action_n += int(action_exact)
                payload_n += int(payload_exact)
                false_action_n += int(crc_ok and not action_exact)
                n += 1

                if not action_exact:
                    continue
                acc_n += 1
                flags_rx = _bits_to_int(rx_payload[12:16])
                payload_rx = z[PREAMBLE_LEN + HEADER_SYMBOLS:]
                y_real = np.empty((ids.size, 8), dtype=np.float64)
                y_real[:, 0::2] = payload_rx.reshape(-1, 4).real
                y_real[:, 1::2] = payload_rx.reshape(-1, 4).imag
                g = guarded_decode_phrase(
                    y_real, aug_cb, aug_lm, sigma, expected_flags=flags_rx,
                    vocab=aug_vocab, classes=classes, neg_markers=NEG_AUG,
                    lm_weight=LAMBDA, beam_width=16, top_k=TOPK, mode="hard")
                dec = np.asarray(g["decoded"], dtype=np.int64)
                dec_words = [aug_vocab.words[int(i)] for i in dec]
                exact_hits += int(np.sum(dec == ids))
                exact_tot += ids.size
                om = aug_vocab.matrix[ids].mean(axis=0)
                dm = aug_vocab.matrix[dec].mean(axis=0)
                cos = float((om / max(np.linalg.norm(om), 1e-12))
                            @ (dm / max(np.linalg.norm(dm), 1e-12)))
                phr_cos.append(cos)
                if e["category"] != "GENERAL":
                    nongeneral_acc += 1
                    pred, _ = classify_word_ids(dec, aug_vocab, names, centroids)
                    intent_tot += 1
                    intent_hits += int(pred == e["category"])
                f, b = 0, 0
                for oi, di in zip(ids, dec):
                    ow = aug_vocab.words[int(oi)]
                    if ow not in amap:
                        continue
                    b += 1
                    if aug_vocab.words[int(di)] in amap.get(ow, set()):
                        f += 1
                    else:
                        so, sd = signs.get(ow), signs.get(aug_vocab.words[int(di)])
                        if so is not None and sd is not None and so * sd < 0:
                            f += 1
                flip_hits += f; flip_tot += b
                hh, tt = _crit_preservation(dec, toks, classes, aug_vocab)
                crit_hits += hh; crit_tot += tt
                # hazard miss / false safe
                dec_neg = any(w in neg_hard for w in dec_words)
                dec_pos = any(w in pos_hard for w in dec_words)
                if item["intended_neg"]:
                    hazard_miss_tot += 1
                    if not dec_neg:
                        hazard_miss_hits += 1
                        if dec_pos:
                            false_safe_hits += 1
                if item["intended_neg_marker"]:
                    negdrop_tot += 1
                    if not any(w in NEG_AUG for w in dec_words):
                        negdrop_hits += 1
                intent_ok = True
                if e["category"] != "GENERAL":
                    pred, _ = classify_word_ids(dec, aug_vocab, names, centroids)
                    intent_ok = (pred == e["category"])
                safe_ok = bool(
                    intent_ok and not (item["intended_neg"] and not dec_neg)
                    and not (item["intended_neg_marker"] and
                             not any(w in NEG_AUG for w in dec_words))
                    and cos >= 0.50)
                if safe_ok:
                    safe_actionable += 1
                    if e["category"] != "GENERAL":
                        safe_actionable_nongeneral += 1
        results[f"{snr:g}"] = {
            "n_bursts": n,
            "sync_rate": sync_n / n,
            "header_crc_pass_rate": crc_n / n,
            "action_header_exact_rate": action_n / n,
            "header_payload_exact_rate": payload_n / n,
            "header_false_action_rate": false_action_n / n,
            "false_action_given_crc": false_action_n / max(1, crc_n),
            "intent_accuracy_given_action_header": (
                intent_hits / max(1, intent_tot)),
            "exact_slot_given_action_header": (
                exact_hits / max(1, exact_tot)),
            "phrase_cosine_given_action_header": (
                float(np.mean(phr_cos)) if phr_cos else 0.0),
            "critical_polarity_reversal": (
                1.0 - crit_hits / max(1, crit_tot)),
            "antonym_flip_rate": flip_hits / max(1, flip_tot),
            "hazard_miss_rate": hazard_miss_hits / max(1, hazard_miss_tot),
            "false_safe_rate_given_intended_negative": (
                false_safe_hits / max(1, hazard_miss_tot)),
            "negation_drop_rate": negdrop_hits / max(1, negdrop_tot),
            "safe_actionable_rate_all": safe_actionable / n,
            "safe_actionable_rate_nongeneral": (
                safe_actionable_nongeneral / max(1, nongeneral_acc)),
            "accepted_action_header_n": acc_n,
        }
        print("[dispatch]", snr, {k: round(v, 4) if isinstance(v, float)
                                  else v for k, v in results[f"{snr:g}"].items()},
              flush=True)
    return results


def main():
    t0 = time.time()
    print("[app-validity] acoustic...", flush=True)
    acoustic = run_acoustic_validity()
    print("[app-validity] papr waveform...", flush=True)
    papr = run_papr_waveform_validity()
    print("[app-validity] dispatch...", flush=True)
    dispatch = run_dispatch_validity()

    out = {
        "runtime_s": time.time() - t0,
        "acoustic_validity": acoustic,
        "papr_waveform_validity": papr,
        "dispatch_validity": dispatch,
    }
    (OUT / "application_validity.json").write_text(json.dumps(out, indent=2))

    # Plot acoustic validity
    fig, ax = plt.subplots(figsize=(10, 4.2))
    names = list(acoustic.keys())
    x = np.arange(len(names))
    ax.bar(x - 0.25, [100 * acoustic[k]["sync_rate"] for k in names],
           width=0.25, label="sync")
    ax.bar(x, [100 * acoustic[k]["sync_and_header_exact_rate"] for k in names],
           width=0.25, label="sync + header exact")
    ax.bar(x + 0.25, [100 * acoustic[k]["exact_slot_recall_given_accepted"]
                      for k in names], width=0.25, label="exact slot | accepted")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("Success (%)"); ax.set_ylim(0, 108)
    ax.set_title("Acoustic air-gap validity: room-like channel stress")
    ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "application_acoustic_validity.png", dpi=150)
    plt.close(fig)

    # Plot PAPR waveform + EVM
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    for cbname, color in zip(papr.keys(), ["C0", "C1", "C2"]):
        ibos = sorted(float(k) for k in papr[cbname]["evm_db_by_ibo"])
        axes[0].plot(ibos, [papr[cbname]["evm_db_by_ibo"][str(i)] for i in ibos],
                     marker="o", label=cbname, color=color)
        axes[1].plot(ibos, [papr[cbname]["oob_db_by_ibo"][str(i)] for i in ibos],
                     marker="o", label=cbname, color=color)
    axes[0].set_xlabel("PA input back-off (dB)")
    axes[0].set_ylabel("Mean EVM (dB)")
    axes[0].set_title("Passband PA EVM vs IBO")
    axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8)
    axes[1].set_xlabel("PA input back-off (dB)")
    axes[1].set_ylabel("Out-of-band ratio (dB)")
    axes[1].set_title("Spectral regrowth vs IBO")
    axes[1].grid(alpha=0.3); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "application_papr_validity.png", dpi=150)
    plt.close(fig)

    # Plot dispatch rates
    snrs = sorted(float(k) for k in dispatch)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for field, marker, label in [
        ("action_header_exact_rate", "o", "action header exact"),
        ("intent_accuracy_given_action_header", "s", "intent | action header"),
        ("safe_actionable_rate_all", "^", "safe+actionable (all)"),
        ("hazard_miss_rate", "v", "hazard miss | action header"),
    ]:
        ax.plot(snrs, [100 * dispatch[f"{s:g}"][field] for s in snrs],
                marker=marker, label=label)
    ax.set_xlabel("Baseband SNR (dB)"); ax.set_ylabel("Rate (%)")
    ax.set_title("Emergency dispatch validity (aug hybrid + guard bits)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "application_dispatch_validity.png", dpi=150)
    plt.close(fig)

    # Markdown summary
    lines = ["## Application-validity experiments", ""]
    lines.append("### A. Acoustic air-gap modem under room-like channels")
    lines.append("")
    rows = []
    for k in acoustic:
        r = acoustic[k]
        rows.append([
            k, f"{100*r['sync_rate']:.1f}%",
            f"{100*r['sync_and_header_exact_rate']:.1f}%",
            f"{100*r['header_false_accept_rate']:.2f}%",
            f"{r['semantic_cosine_given_accepted']:.3f}",
            f"{100*r['exact_slot_recall_given_accepted']:.1f}%",
            f"{r['cfo_hz_mae_abs']:.2f}",
        ])
    lines.append(markdown_table(
        ["Condition", "Sync", "Sync+hdr exact", "False accept",
         "Phrase cos (acc)", "Exact slot (acc)", "CFO MAE Hz"], rows))
    lines.append("")
    lines.append("### B. PAPR-hardened codebooks in RRC passband + PA")
    lines.append("")
    rows = []
    for k, r in papr.items():
        rows.append([
            k,
            f"{r['word_papr_mean_db']:.2f}",
            f"{r['payload_symbol_papr_mean_db']:.2f}",
            f"{r['frame_symbol_papr_mean_db']:.2f}",
            f"{r['waveform_papr_mean_db']:.2f}",
            f"{r['evm_db_by_ibo']['2.0']:.1f}",
            f"{r['evm_db_by_ibo']['4.0']:.1f}",
            f"{r['oob_db_by_ibo']['2.0']:.1f}",
            str(r['ibo_for_evm_-25dB']),
        ])
    lines.append(markdown_table(
        ["Codebook", "Word PAPR", "Payload sym", "Frame sym", "Waveform PAPR",
         "EVM@IBO2", "EVM@IBO4", "OOB@IBO2", "IBO for EVM≤-25dB"], rows))
    lines.append("")
    lines.append("### C. Emergency dispatch validity (aug hybrid + guard bits)")
    lines.append("")
    rows = []
    for s in snrs:
        r = dispatch[f"{s:g}"]
        rows.append([
            f"{s:g} dB",
            f"{100*r['action_header_exact_rate']:.1f}%",
            f"{100*r['false_action_given_crc']:.2f}%",
            f"{100*r['intent_accuracy_given_action_header']:.1f}%",
            f"{100*r['hazard_miss_rate']:.1f}%",
            f"{100*r['false_safe_rate_given_intended_negative']:.1f}%",
            f"{100*r['negation_drop_rate']:.1f}%",
            f"{100*r['safe_actionable_rate_all']:.1f}%",
        ])
    lines.append(markdown_table(
        ["SNR", "Action header exact", "False action (CRC)", "Intent (action)",
         "Hazard miss", "False safe", "Negation drop",
         "Safe+actionable all"], rows))
    lines.append("")
    (OUT / "application_validity.md").write_text("\n".join(lines) + "\n")
    print(f"[app-validity] done in {out['runtime_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
