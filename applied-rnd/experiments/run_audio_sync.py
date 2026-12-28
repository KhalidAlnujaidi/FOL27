#!/usr/bin/env python3
"""Follow-up: two-stage acoustic sync confirmation false-alarm/detection test."""
from __future__ import annotations

import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "experiments" / "phase2_artifacts"

from src.audio_assets import load_audio_assets
from src.audio_modem import demodulate_passband, modulate_passband
from src.hybrid_frame import PREAMBLE, TOTAL_SYMBOLS, build_hybrid_tx, make_header_payload

FULL_THRESH = 0.60
HALF_THRESH = 0.50


def main():
    t0 = time.time()
    vocab, cb, lm, _ = load_audio_assets(need_lm=True, need_snapper=False)
    ids = np.asarray(vocab.indices("generator failing check fuel battery now"))
    tx = build_hybrid_tx(cb, ids, make_header_payload(5, 12, 1))
    mod = modulate_passband(tx)
    clean = mod["audio"]
    active = mod["active_rms"]

    # H0 noise-only false alarm, comparing legacy single threshold vs two-stage.
    n0 = 300
    rng = np.random.default_rng(997_000)
    sigma = active / (10.0 ** (6.0 / 20.0))
    fa_legacy = fa_primary = fa_two = 0
    min_half = []
    for _ in range(n0):
        audio = sigma * rng.normal(size=clean.size)
        dem = demodulate_passband(
            audio, PREAMBLE, TOTAL_SYMBOLS,
            sync_threshold=FULL_THRESH, sync_half_threshold=HALF_THRESH)
        # Legacy single-threshold detector operated at 0.30.
        fa_legacy += int(dem["sync_rho"] >= 0.30)
        fa_primary += int(dem["sync_primary"])
        fa_two += int(dem["synced"])
        min_half.append(min(dem["sync_half1"], dem["sync_half2"]))

    # H1 signal detection across waveform SNR.
    det = {}
    for snr_w in [6.0, 0.0, -6.0, -12.0]:
        rng = np.random.default_rng(997_500 + int(abs(snr_w) * 10))
        sig = active / (10.0 ** (snr_w / 20.0))
        d1 = d2 = 0
        n = 30
        for _ in range(n):
            audio = clean + sig * rng.normal(size=clean.size)
            dem = demodulate_passband(
                audio, PREAMBLE, TOTAL_SYMBOLS,
                sync_threshold=FULL_THRESH, sync_half_threshold=HALF_THRESH)
            d1 += int(dem["sync_primary"])
            d2 += int(dem["synced"])
        det[str(int(snr_w))] = {
            "primary_detection": d1 / n,
            "two_stage_detection": d2 / n,
        }
    out = {
        "thresholds": {"full": FULL_THRESH, "half": HALF_THRESH},
        "h0_noise_only_trials": n0,
        "h0_legacy_030_false_alarm": fa_legacy / n0,
        "h0_primary_060_false_alarm": fa_primary / n0,
        "h0_two_stage_false_alarm": fa_two / n0,
        "h0_mean_min_half_metric": float(np.mean(min_half)),
        "h1_detection_waveform_snr": det,
        "runtime_s": time.time() - t0,
    }
    (OUT / "audio_sync.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
