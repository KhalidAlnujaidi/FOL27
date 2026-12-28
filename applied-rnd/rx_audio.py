#!/usr/bin/env python3
"""Standalone receiver: WAV/live acoustic audio -> header + semantic message."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from src.audio_assets import load_audio_assets
from src.audio_modem import (
    DEFAULT_CENTER_HZ,
    DEFAULT_FS,
    DEFAULT_ROLLOFF,
    DEFAULT_SPAN,
    DEFAULT_SYMBOL_RATE,
    demodulate_passband,
)
from src.hybrid_frame import (
    PREAMBLE,
    TOTAL_SYMBOLS,
    decode_hybrid_symbols,
)


def _bits_to_int(bits) -> int:
    v = 0
    for b in bits:
        v = (v << 1) | (int(b) & 1)
    return v


def _load_wav(path: str) -> tuple[np.ndarray, float]:
    fs, data = wavfile.read(path)
    a = np.asarray(data)
    if a.ndim > 1:
        a = a.mean(axis=1)
    if np.issubdtype(a.dtype, np.integer):
        info = np.iinfo(a.dtype)
        a = a.astype(np.float64) / float(max(abs(info.min), info.max))
    else:
        a = a.astype(np.float64)
    return a, float(fs)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=False)
    g.add_argument("--wav", default=None, help="input WAV file")
    g.add_argument("--live", action="store_true", help="record from microphone")
    ap.add_argument("--seconds", type=float, default=1.5, help="live record duration")
    ap.add_argument("--device", default=None, help="sounddevice input device")
    ap.add_argument("--fs", type=float, default=DEFAULT_FS)
    ap.add_argument("--symbol-rate", type=float, default=DEFAULT_SYMBOL_RATE)
    ap.add_argument("--center-hz", type=float, default=DEFAULT_CENTER_HZ)
    ap.add_argument("--rolloff", type=float, default=DEFAULT_ROLLOFF)
    ap.add_argument("--span", type=int, default=DEFAULT_SPAN)
    ap.add_argument("--sync-threshold", type=float, default=0.60)
    ap.add_argument("--sync-half-threshold", type=float, default=0.50)
    ap.add_argument("--lm-weight", type=float, default=0.5)
    ap.add_argument("--beam-width", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=15)
    ap.add_argument("--json", default=None, help="write result JSON to this path")
    args = ap.parse_args(argv)

    if args.wav is None and not args.live:
        ap.error("provide --wav FILE or --live")

    if args.wav is not None:
        audio, wav_fs = _load_wav(args.wav)
        if abs(wav_fs - args.fs) > 1e-6:
            print(f"[rx_audio] WAV sample rate {wav_fs} != --fs {args.fs}",
                  file=sys.stderr)
            return 2
    else:
        try:
            import sounddevice as sd
        except Exception as exc:
            print(f"[rx_audio] live capture requires sounddevice: {exc}", file=sys.stderr)
            return 2
        rec = sd.rec(
            int(round(args.seconds * args.fs)), samplerate=int(round(args.fs)),
            channels=1, dtype="float32", device=args.device,
        )
        sd.wait()
        audio = np.asarray(rec[:, 0], dtype=np.float64)

    t0 = time.perf_counter()
    vocab, cb, lm, _snapper = load_audio_assets(need_lm=True, need_snapper=False)
    dem = demodulate_passband(
        audio, PREAMBLE, TOTAL_SYMBOLS,
        fs=args.fs, symbol_rate=args.symbol_rate, center_hz=args.center_hz,
        rolloff=args.rolloff, span=args.span,
        sync_threshold=args.sync_threshold,
        sync_half_threshold=args.sync_half_threshold,
    )
    out = decode_hybrid_symbols(
        dem["frame_symbols"], cb, lm, sigma=dem["sigma_est"],
        lm_weight=args.lm_weight, beam_width=args.beam_width, top_k=args.top_k,
        sync_threshold=args.sync_threshold, phase_sync=False,
    )
    payload = np.asarray(out["header_decode"]["payload_bits"], dtype=np.uint8)
    node_id = _bits_to_int(payload[0:6])
    sector = _bits_to_int(payload[6:11])
    status = int(payload[11]) if payload.size > 11 else 0
    dec_ids = np.asarray(out["decoded"], dtype=np.int64)
    decoded_words = [vocab.words[int(i)] for i in dec_ids]
    result = {
        "source": args.wav if args.wav is not None else "live",
        "sync_detected": bool(dem["synced"]),
        "sync_primary": bool(dem.get("sync_primary", out["synced"])),
        "sync_metric": float(out["sync_metric"]),
        "sync_rho": float(dem["sync_rho"]),
        "sync_half1": float(dem.get("sync_half1", 0.0)),
        "sync_half2": float(dem.get("sync_half2", 0.0)),
        "timing_start_sample": float(dem["timing_start_sample"]),
        "timing_phase_samples": float(dem["timing_phase_samples"]),
        "cfo_hz_est": float(dem["cfo_hz"]),
        "cfo_cycles_per_symbol_est": float(dem["cfo_cycles_per_symbol"]),
        "phase_est_rad": float(dem["phase_est_rad"]),
        "gain_abs": float(dem["gain_abs"]),
        "sigma_est": float(dem["sigma_est"]),
        "header_crc_ok": bool(out["header_ok"]),
        "header": {
            "node_id": int(node_id),
            "sector": int(sector),
            "status": int(status),
            "payload_bits": payload.tolist(),
        },
        "semantic_word_ids": dec_ids.tolist(),
        "semantic_text": " ".join(decoded_words),
        "decode_latency_ms": (time.perf_counter() - t0) * 1000.0,
    }
    print(json.dumps(result, indent=2))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
