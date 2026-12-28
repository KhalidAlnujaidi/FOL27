#!/usr/bin/env python3
"""Standalone transmitter: hybrid semantic burst -> audible WAV or live audio."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from src.audio_assets import load_audio_assets, message_to_six_ids
from src.audio_modem import (
    DEFAULT_CENTER_HZ,
    DEFAULT_FS,
    DEFAULT_ROLLOFF,
    DEFAULT_SPAN,
    DEFAULT_SYMBOL_RATE,
    add_waveform_awgn,
    modulate_passband,
)
from src.hybrid_frame import (
    PREAMBLE_LEN,
    SEMANTIC_SYMBOLS,
    TOTAL_SYMBOLS,
    build_hybrid_tx,
    make_header_payload,
)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--message", default="medical help needed north ridge now",
                    help="unrestricted English; snapped to exactly 6 codebook words")
    ap.add_argument("--out", default="burst.wav")
    ap.add_argument("--node", type=int, default=3, help="6-bit node ID (0..63)")
    ap.add_argument("--sector", type=int, default=12, help="5-bit grid sector (0..31)")
    ap.add_argument("--status", type=int, default=0, help="1-bit emergency status")
    ap.add_argument("--fs", type=float, default=DEFAULT_FS)
    ap.add_argument("--symbol-rate", type=float, default=DEFAULT_SYMBOL_RATE)
    ap.add_argument("--center-hz", type=float, default=DEFAULT_CENTER_HZ)
    ap.add_argument("--rolloff", type=float, default=DEFAULT_ROLLOFF)
    ap.add_argument("--span", type=int, default=DEFAULT_SPAN)
    ap.add_argument("--cfo-hz", type=float, default=0.0,
                    help="simulated TX carrier frequency offset (Hz)")
    ap.add_argument("--lead-ms", type=float, default=50.0)
    ap.add_argument("--trail-ms", type=float, default=50.0)
    ap.add_argument("--peak", type=float, default=0.8)
    ap.add_argument("--simulate-snr-db", type=float, default=None,
                    help="optional real-waveform AWGN SNR for offline loopback tests")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--live", action="store_true", help="play through speaker")
    args = ap.parse_args(argv)

    vocab, cb, _lm, snapper = load_audio_assets(need_lm=False, need_snapper=True)
    tokens, ids = message_to_six_ids(snapper, vocab, args.message)
    payload = make_header_payload(args.node, args.sector, args.status)
    frame = build_hybrid_tx(cb, ids, payload)
    mod = modulate_passband(
        frame,
        fs=args.fs, symbol_rate=args.symbol_rate, center_hz=args.center_hz,
        rolloff=args.rolloff, span=args.span, cfo_hz=args.cfo_hz,
        lead_ms=args.lead_ms, trail_ms=args.trail_ms, peak=args.peak,
    )
    audio = mod["audio"]
    if args.simulate_snr_db is not None:
        rng = np.random.default_rng(args.seed)
        audio = add_waveform_awgn(audio, args.simulate_snr_db, mod["active_rms"], rng)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # PCM16 WAV for maximum player/audio-tool compatibility.
    pcm = np.clip(audio, -1.0, 1.0)
    wavfile.write(out_path, int(round(args.fs)), np.round(pcm * 32767.0).astype(np.int16))

    summary = {
        "out": str(out_path),
        "fs": args.fs,
        "symbol_rate": args.symbol_rate,
        "center_hz": args.center_hz,
        "cfo_hz": args.cfo_hz,
        "frame_symbols": TOTAL_SYMBOLS,
        "preamble_symbols": PREAMBLE_LEN,
        "payload_symbols": SEMANTIC_SYMBOLS,
        "message_tokens": tokens,
        "word_ids": ids.tolist(),
        "header": {"node_id": args.node % 64, "sector": args.sector % 32,
                   "status": args.status & 1},
        "duration_s": len(audio) / args.fs,
        "simulate_snr_db": args.simulate_snr_db,
        "audio_peak": float(np.max(np.abs(audio))),
    }
    print(json.dumps(summary, indent=2))
    if args.live:
        try:
            import sounddevice as sd
        except Exception as exc:
            print(f"[tx_audio] live playback requires sounddevice: {exc}", file=sys.stderr)
            return 2
        sd.play(audio.astype(np.float32), int(round(args.fs)))
        sd.wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
