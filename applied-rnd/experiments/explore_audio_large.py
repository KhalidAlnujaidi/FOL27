#!/usr/bin/env python3
"""Deep-dive: larger acoustic WAV loopback benchmark across SNR and CFO."""
from __future__ import annotations

import json, sys, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "experiments" / "phase2_artifacts"

from src.audio_assets import load_audio_assets
from src.audio_modem import add_waveform_awgn, demodulate_passband, modulate_passband
from src.common import markdown_table
from src.emergency_corpus import PHRASE_BANK
from src.hybrid_frame import (
    PREAMBLE, TOTAL_SYMBOLS, build_hybrid_tx, decode_hybrid_symbols,
    make_header_payload,
)
from src.intent_eval import build_category_centroids, classify_word_ids

FS = 8000.0
LAMBDA = 0.5
BEAM = 8
TOPK = 15


def main():
    t0 = time.time()
    vocab, cb, lm, _ = load_audio_assets(need_lm=True, need_snapper=False)
    names, centroids = build_category_centroids(vocab)
    bank = [(p, c) for p, c in PHRASE_BANK if len(p.split()) == 6]
    all_phrases = [(p, c) for p, c in PHRASE_BANK]

    def run_cond(name, snr_w, cfo_hz, trials, seed):
        rng = np.random.default_rng(seed)
        sync_n = hdr_n = int_n = 0
        exact_sum = phr_sum = 0.0
        cfo_est = []
        sig_est = []
        lat_ms = []
        n = 0
        for trial in range(trials):
            for pi, (phrase, cat) in enumerate(bank):
                ids = np.asarray(vocab.indices(phrase), dtype=np.int64)
                payload = make_header_payload(pi % 64, (pi * 5) % 32, pi % 2)
                frame = build_hybrid_tx(cb, ids, payload)
                mod = modulate_passband(
                    frame, fs=FS, symbol_rate=500.0, center_hz=1500.0,
                    rolloff=0.35, span=6, cfo_hz=cfo_hz,
                    lead_ms=50.0, trail_ms=50.0, peak=0.8)
                audio = mod["audio"]
                if snr_w is not None:
                    audio = add_waveform_awgn(audio, snr_w, mod["active_rms"], rng)
                # PCM16 WAV quantize/dequantize
                pcm = np.round(np.clip(audio, -1, 1) * 32767.0) / 32767.0
                t = time.perf_counter()
                dem = demodulate_passband(
                    pcm, PREAMBLE, TOTAL_SYMBOLS,
                    fs=FS, symbol_rate=500.0, center_hz=1500.0,
                    rolloff=0.35, span=6, sync_threshold=0.60,
                    sync_half_threshold=0.50,
                )
                out = decode_hybrid_symbols(
                    dem["frame_symbols"], cb, lm, sigma=dem["sigma_est"],
                    lm_weight=LAMBDA, beam_width=BEAM, top_k=TOPK,
                    sync_threshold=0.60, phase_sync=False)
                lat_ms.append((time.perf_counter() - t) * 1000.0)
                dec = np.asarray(out["decoded"], dtype=np.int64)
                hdr_ok = bool(
                    out["header_decode"]["crc_ok"]
                    and np.array_equal(out["header_decode"]["payload_bits"], payload))
                pred, _ = classify_word_ids(dec, vocab, names, centroids)
                sync_n += int(dem["synced"])
                hdr_n += int(dem["synced"] and hdr_ok)
                int_n += int(pred == cat)
                exact_sum += int(np.sum(dec == ids))
                om = vocab.matrix[ids].mean(axis=0)
                dm = vocab.matrix[dec].mean(axis=0)
                phr_sum += float(
                    (om / max(np.linalg.norm(om), 1e-12))
                    @ (dm / max(np.linalg.norm(dm), 1e-12)))
                cfo_est.append(dem["cfo_hz"])
                sig_est.append(dem["sigma_est"])
                n += 1
        return {
            "snr_db": snr_w, "cfo_hz_input": cfo_hz, "n_bursts": n,
            "sync_rate": sync_n / n,
            "header_exact_rate_given_sync": hdr_n / max(1, sync_n),
            "sync_and_header_exact_rate": hdr_n / n,
            "intent_accuracy": int_n / n,
            "phrase_cosine": phr_sum / n,
            "exact_slot_recall": exact_sum / (6 * n),
            "cfo_hz_est_mean": float(np.mean(cfo_est)),
            "cfo_hz_mae": float(np.mean(np.abs(np.array(cfo_est) - cfo_hz))),
            "sigma_est_mean": float(np.mean(sig_est)),
            "demod_decode_latency_ms_mean": float(np.mean(lat_ms)),
        }

    conditions = []
    for snr_w in [20.0, 12.0, 6.0, 0.0, -6.0]:
        conditions.append({
            "name": f"snr_{int(snr_w)}dB",
            "snr_w": snr_w, "cfo": 0.0, "trials": 2,
        })
    for cfo in [-10.0, -5.0, 5.0, 10.0]:
        conditions.append({
            "name": f"cfo_{int(cfo)}Hz_12dB",
            "snr_w": 12.0, "cfo": cfo, "trials": 1,
        })
    results = {}
    for ci, cond in enumerate(conditions):
        r = run_cond(cond["name"], cond["snr_w"], cond["cfo"], cond["trials"],
                     seed=1_030_000 + ci * 100)
        results[cond["name"]] = r
        print(cond["name"], {k: round(v, 3) if isinstance(v, float) else v
                             for k, v in r.items()}, flush=True)

    out = {
        "n_phrases": len(bank),
        "audio_params": {
            "fs": FS, "symbol_rate": 500.0, "center_hz": 1500.0,
            "rolloff": 0.35, "sps": 16, "pcm_bits": 16,
            "sync_threshold": 0.60, "sync_half_threshold": 0.50,
        },
        "results": results,
        "runtime_s": time.time() - t0,
    }
    (OUT / "audio_large.json").write_text(json.dumps(out, indent=2))

    fig, ax = plt.subplots(figsize=(8, 4.4))
    snr_keys = [f"snr_{int(s)}dB" for s in [20, 12, 6, 0, -6]]
    xs = [20, 12, 6, 0, -6]
    ax.plot(xs, [100 * results[k]["sync_rate"] for k in snr_keys],
            marker="^", label="sync")
    ax.plot(xs, [100 * results[k]["sync_and_header_exact_rate"] for k in snr_keys],
            marker="o", label="sync + header exact")
    ax.plot(xs, [100 * results[k]["intent_accuracy"] for k in snr_keys],
            marker="s", label="semantic intent")
    ax.plot(xs, [100 * results[k]["exact_slot_recall"] for k in snr_keys],
            marker="v", linestyle="--", label="exact slot")
    ax.invert_xaxis()
    ax.set_xlabel("Waveform RMS SNR (dB)"); ax.set_ylabel("Success (%)")
    ax.set_title("Larger acoustic WAV loopback (20 phrases × 2 trials/point)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "audio_large.png", dpi=150)
    plt.close(fig)

    lines = ["## Deep-dive — Larger acoustic WAV loopback", ""]
    lines.append(f"- 20 six-word phrases × 2 trials = 40 bursts per SNR point; "
                 f"CFO points 20 bursts each at waveform SNR 12 dB; PCM16 WAV quantization; "
                 f"two-stage sync .60/.50; λ=0.5.")
    lines.append("")
    rows = []
    for cond in conditions:
        r = results[cond["name"]]
        rows.append([
            cond["name"], r["n_bursts"],
            f"{100*r['sync_rate']:.1f}%",
            f"{100*r['sync_and_header_exact_rate']:.1f}%",
            f"{100*r['intent_accuracy']:.1f}%",
            f"{r['phrase_cosine']:.3f}",
            f"{100*r['exact_slot_recall']:.1f}%",
            f"{r['cfo_hz_mae']:.2f}",
            f"{r['demod_decode_latency_ms_mean']:.1f}",
        ])
    lines.append(markdown_table(
        ["Condition", "N", "Sync", "Sync+header", "Intent", "Phrase cos",
         "Exact slot", "CFO MAE Hz", "Latency ms"], rows))
    lines.append("")
    (OUT / "audio_large.md").write_text("\n".join(lines))
    print(f"[audio-large] done in {out['runtime_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
