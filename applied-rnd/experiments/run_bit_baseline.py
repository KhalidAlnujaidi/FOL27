#!/usr/bin/env python3
"""Follow-up: bit-level Polar+CRC8 digital baseline at matched 152-symbol budget."""
from __future__ import annotations

import json, math, sys, time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "experiments" / "phase2_artifacts"
OUT.mkdir(parents=True, exist_ok=True)

from src.audio_assets import load_audio_assets
from src.channel_sim import snr_to_sigma
from src.common import markdown_table
from src.emergency_corpus import PHRASE_BANK
from src.hybrid_frame import (
    HEADER_SYMBOLS,
    PREAMBLE_LEN,
    TOTAL_SYMBOLS,
    build_hybrid_tx,
    decode_hybrid_rx,
    make_header_payload,
)
from src.intent_eval import build_category_centroids, classify_word_ids
from src.polar_code import (
    N_CODED_TX,
    TOTAL_TX_SYMBOLS,
    build_polar_packet_tx,
    decode_polar_packet_rx,
)

SNRS = [-2.0, 0.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0]


def key(s):
    return str(int(s)) if float(s).is_integer() else str(s)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt(max(p * (1 - p) / n + z * z / (4.0 * n * n), 0.0)) / den
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def main():
    t0 = time.time()
    print("[bit-baseline] loading assets...", flush=True)
    vocab, cb, lm, _ = load_audio_assets(need_lm=True, need_snapper=False)
    names, centroids = build_category_centroids(vocab)
    bank = [(p, c) for p, c in PHRASE_BANK if len(p.split()) == 6]
    trials = 10  # 20 phrases x 10 trials = 200 bursts per SNR
    results = {}
    for snr in SNRS:
        rng = np.random.default_rng(980_000 + int(snr * 10))
        sigma = float(snr_to_sigma(snr))
        dig_ok = dig_crc = dig_words_ok = dig_word_terms = 0
        hyb_sync = hyb_hdr = hyb_intent = hyb_both = 0
        hyb_n = hyb_phrase_terms = hyb_exact_terms = 0
        n_bursts = 0
        for trial in range(trials):
            for pi, (phrase, cat) in enumerate(bank):
                ids = np.asarray(vocab.indices(phrase), dtype=np.int64)
                payload = make_header_payload(pi % 64, (pi * 5) % 32, pi % 2)
                tx_h = build_hybrid_tx(cb, ids, payload)
                tx_d = build_polar_packet_tx(ids.tolist())
                assert len(tx_h) == len(tx_d) == TOTAL_TX_SYMBOLS == TOTAL_SYMBOLS
                noise = sigma * (rng.normal(size=TOTAL_SYMBOLS)
                                 + 1j * rng.normal(size=TOTAL_SYMBOLS))
                rx_h = tx_h + noise
                rx_d = tx_d + noise
                out_d = decode_polar_packet_rx(
                    rx_d, sigma, list_size=8, sync_threshold=0.30,
                    phase_sync=True)
                dec_d = np.asarray(out_d["words"], dtype=np.int64)
                exact_d = bool(out_d["crc_ok"] and np.array_equal(dec_d, ids))
                dig_ok += int(exact_d)
                dig_crc += int(out_d["crc_ok"])
                dig_words_ok += int(np.array_equal(dec_d, ids))
                dig_word_terms += int(np.sum(dec_d == ids))
                out_h = decode_hybrid_rx(
                    rx_h, cb, lm, snr, lm_weight=0.5, beam_width=8, top_k=15,
                    sync_threshold=0.30, phase_sync=True)
                dec_h = np.asarray(out_h["decoded"], dtype=np.int64)
                hdr_exact = bool(
                    out_h["header_decode"]["crc_ok"]
                    and np.array_equal(out_h["header_decode"]["payload_bits"], payload))
                pred_h, _ = classify_word_ids(dec_h, vocab, names, centroids)
                intent_ok = bool(pred_h == cat)
                hyb_sync += int(out_h["synced"])
                hyb_hdr += int(hdr_exact)
                hyb_intent += int(intent_ok)
                hyb_both += int(hdr_exact and intent_ok)
                hyb_phrase_terms += int(np.sum(dec_h == ids))
                om = vocab.matrix[ids].mean(axis=0)
                dm = vocab.matrix[dec_h].mean(axis=0)
                hyb_exact_terms += float(
                    (om / max(np.linalg.norm(om), 1e-12))
                    @ (dm / max(np.linalg.norm(dm), 1e-12)))
                n_bursts += 1
        lo, hi = wilson_ci(dig_ok, n_bursts)
        results[key(snr)] = {
            "n_bursts": n_bursts,
            "digital_exact_packet_rate": dig_ok / n_bursts,
            "digital_exact_packet_ci95": [lo, hi],
            "digital_crc_pass_rate": dig_crc / n_bursts,
            "digital_word_exact_rate": dig_word_terms / (6 * n_bursts),
            "digital_all_words_match_without_crc": dig_words_ok / n_bursts,
            "hybrid_sync_rate": hyb_sync / n_bursts,
            "hybrid_header_exact_rate": hyb_hdr / n_bursts,
            "hybrid_intent_accuracy": hyb_intent / n_bursts,
            "hybrid_both_header_intent_rate": hyb_both / n_bursts,
            "hybrid_exact_slot_recall": hyb_phrase_terms / (6 * n_bursts),
            "hybrid_phrase_cosine": hyb_exact_terms / n_bursts,
        }
        print("snr", snr, results[key(snr)], flush=True)

    out = {
        "n_phrases": len(bank),
        "trials": trials,
        "bursts_per_snr": len(bank) * trials,
        "frame_symbols": TOTAL_SYMBOLS,
        "burst_energy": 38.0,
        "digital_code": "Polar N=256 K=74 (66 payload bits + CRC8), 240 coded bits punctured-16 → 120 QPSK symbols; SCL list=8",
        "results": results,
        "runtime_s": time.time() - t0,
    }
    (OUT / "bit_baseline.json").write_text(json.dumps(out, indent=2))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(SNRS, [100 * results[key(s)]["hybrid_header_exact_rate"] for s in SNRS],
            marker="o", label="Hybrid: exact header")
    ax.plot(SNRS, [100 * results[key(s)]["hybrid_intent_accuracy"] for s in SNRS],
            marker="s", label="Hybrid: semantic intent")
    ax.plot(SNRS, [100 * results[key(s)]["digital_exact_packet_rate"] for s in SNRS],
            marker="^", label="Polar+CRC8 bit-level: exact packet")
    hi = np.array([100 * results[key(s)]["digital_exact_packet_ci95"][1] for s in SNRS])
    lo = np.array([100 * results[key(s)]["digital_exact_packet_ci95"][0] for s in SNRS])
    ax.fill_between(SNRS, lo, hi, alpha=0.12)
    ax.set_xlabel("SNR (dB)"); ax.set_ylabel("Success rate (%)")
    ax.set_title("Stronger bit-level Polar+CRC8 baseline vs hybrid frame")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "bit_baseline_crossover.png", dpi=150)
    plt.close(fig)

    lines = ["## Follow-up — Stronger bit-level Polar+CRC8 digital baseline", ""]
    lines.append(
        f"- Same **{TOTAL_SYMBOLS} symbols / energy **38.0** as hybrid; "
        f"{len(bank)} six-word phrases × {trials} trials = **{len(bank)*trials} bursts/SNR**; "
        f"95% Wilson CI on exact packet rate."
    )
    lines.append(
        "- Polar code: N=256, K=74 (66 payload bits + CRC8), 240 coded bits punctured-16 "
        "over 120 QPSK symbols; shared 32-symbol preamble; SCL list=8, CRC8 path selection. "
        "Carries no header overhead (favorable to digital)."
    )
    lines.append("")
    rows = []
    for snr in SNRS:
        r = results[key(snr)]
        lo, hi = r["digital_exact_packet_ci95"]
        rows.append([
            f"{snr:.0f} dB",
            f"{100*r['hybrid_header_exact_rate']:.1f}%",
            f"{100*r['hybrid_intent_accuracy']:.1f}% / {r['hybrid_phrase_cosine']:.3f}",
            f"{100*r['digital_exact_packet_rate']:.1f}% [{100*lo:.1f}, {100*hi:.1f}]",
            f"{100*r['digital_word_exact_rate']:.1f}%",
        ])
    lines.append(markdown_table(
        ["SNR", "Hybrid header exact", "Hybrid intent / phrase cos",
         "Bit-level digital exact packet (95% CI)", "Digital word exact"], rows))
    lines.append("")
    lines.append(
        "- Negative/updated finding: the stronger bit-level Polar+CRC8 baseline recovers "
        "earlier than the earlier word-level 5x-repetition baseline; it still collapses "
        "at low SNR where the hybrid exact header + semantic fallback remains available."
    )
    lines.append("")
    (OUT / "bit_baseline.md").write_text("\n".join(lines))
    print(f"[bit-baseline] done in {out['runtime_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
