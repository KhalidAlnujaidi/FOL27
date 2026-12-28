#!/usr/bin/env python3
"""Sprint 3: hybrid split-brain burst frame evaluation (-2 to +10 dB)."""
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

from run_letters_prep import prepare_letters_assets
from src.channel_sim import snr_to_sigma
from src.common import markdown_table
from src.emergency_corpus import PHRASE_BANK
from src.hybrid_frame import (
    HEADER_CODED_BITS,
    HEADER_INFO_BITS,
    HEADER_PAYLOAD_BITS,
    HEADER_SYMBOLS,
    PREAMBLE_LEN,
    SEMANTIC_SYMBOLS,
    SEMANTIC_WORDS,
    TOTAL_SYMBOLS,
    add_awgn_frame,
    build_digital_tx,
    build_hybrid_tx,
    decode_digital_rx,
    decode_hybrid_rx,
    detect_sync,
    estimate_phase_from_preamble,
    header_decode_symbols,
    header_encode_symbols,
    make_header_payload,
)
from src.intent_eval import classify_word_ids
from src.ldpc_polar import build_polar16_codebook
from src.ood_corpus import ADVERSARIAL_SPECS, POLARITY_CLASSES
from src.polarity_metrics import antonym_flip_counts
from src.semantic_receiver import soft_beam_decode_phrase

SNRS = [-2.0, 0.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0]
SYNC_THRESHOLD = 0.30
LAMBDA = 0.5
BEAM = 8
TOPK = 15


def key(s):
    return str(int(s)) if float(s).is_integer() else str(s)


def polarity_specs(tokens):
    specs = []
    for pos, w in enumerate(tokens):
        for cls in ("POSITIVE", "NEGATIVE", "NEGATION"):
            if w in POLARITY_CLASSES.get(cls, set()):
                specs.append((pos, w, cls))
                break
    return specs


def crit_preservation(dec_ids, intended_tokens, vocab):
    dec_words = [vocab.words[int(i)] for i in dec_ids]
    hits = total = 0
    for pos, _tok, cls in polarity_specs(intended_tokens):
        total += 1
        if pos < len(dec_words) and dec_words[pos] in POLARITY_CLASSES[cls]:
            hits += 1
    return hits, total


def make_six_word_adversarial():
    out = []
    for spec in ADVERSARIAL_SPECS:
        words = spec["phrase"].split()
        if len(words) > 6:
            continue
        while len(words) < 6:
            words.append("now")
        out.append({
            "phrase": " ".join(words),
            "critical": spec["critical"],
            "has_neg": any(w in ("not", "no", "never", "without") for w in words),
        })
    return out


def simulate_header_sync(payload, snr_db, rng, *, phase_sync=True,
                         threshold=SYNC_THRESHOLD):
    p12 = make_header_payload(
        int(payload[0]) % 64, int(payload[1]) % 32, int(payload[2]) % 2
    )
    tx = np.concatenate([
        __import__("src.hybrid_frame", fromlist=["PREAMBLE"]).PREAMBLE,
        header_encode_symbols(p12),
    ])
    rx = add_awgn_frame(tx, snr_db, rng)
    synced, rho = detect_sync(rx, threshold=threshold)
    z = rx.copy()
    if phase_sync:
        z = z * np.exp(-1j * estimate_phase_from_preamble(z))
    h = header_decode_symbols(z[PREAMBLE_LEN:])
    exact = bool(h["crc_ok"] and np.array_equal(h["payload_bits"], p12))
    return {
        "synced": bool(synced),
        "rho": rho,
        "crc_ok": bool(h["crc_ok"]),
        "exact": exact,
        "ok_with_sync": bool(synced and exact),
        "bit_errors": int(np.sum(h["info_bits"] != np.concatenate([
            p12, __import__("src.hybrid_frame", fromlist=["crc4_bits"]).crc4_bits(p12)
        ]))),
    }


def main():
    t0 = time.time()
    print("[sprint3] preparing assets...", flush=True)
    assets = prepare_letters_assets()
    vocab = assets["vocab"]
    lm = assets["lm"]
    cb = assets["codebooks"]["antonym"].astype(np.float64)
    names, centroids = assets["intent_names"], assets["intent_centroids"]
    amap, signs = assets["antonym_map"], assets["polarity_signs"]

    # 6-word phrase subset from PHRASE_BANK
    bank = [(p, c) for p, c in PHRASE_BANK if len(p.split()) == 6]
    # Ensure exactly the intended 6-word phrases; all are in vocab.
    print(f"[sprint3] 6-word bank phrases: {len(bank)}", flush=True)

    digital_cb = build_polar16_codebook(vocab.size).astype(np.float64)
    repeats = (TOTAL_SYMBOLS - PREAMBLE_LEN) // (SEMANTIC_WORDS * 4)
    assert repeats * SEMANTIC_WORDS * 4 == TOTAL_SYMBOLS - PREAMBLE_LEN, (
        TOTAL_SYMBOLS, PREAMBLE_LEN, repeats
    )
    print(f"[sprint3] frame symbols={TOTAL_SYMBOLS} preamble={PREAMBLE_LEN} "
          f"header={HEADER_SYMBOLS} payload={SEMANTIC_SYMBOLS}; digital repeats={repeats}",
          flush=True)

    # ---- Header/sync sweep over many random payloads ----
    print("[sprint3] header + sync sweep...", flush=True)
    n_header = 300
    header_rows = {}
    for snr in SNRS:
        rng = np.random.default_rng(810_000 + int(snr * 10))
        recs = []
        for i in range(n_header):
            payload = (i % 64, (i * 7) % 32, i % 2)
            recs.append(simulate_header_sync(payload, snr, rng))
        header_rows[key(snr)] = {
            "sync_detection_rate": float(np.mean([r["synced"] for r in recs])),
            "header_crc_pass_rate": float(np.mean([r["crc_ok"] for r in recs])),
            "header_exact_rate": float(np.mean([r["exact"] for r in recs])),
            "header_ok_with_sync_rate": float(np.mean([r["ok_with_sync"] for r in recs])),
            "header_per": float(1.0 - np.mean([r["ok_with_sync"] for r in recs])),
            "mean_bit_errors": float(np.mean([r["bit_errors"] for r in recs])),
            "mean_sync_metric": float(np.mean([r["rho"] for r in recs])),
        }
        # Noise-only false-alarm rate for the same threshold (500 trials).
        fa = []
        for _ in range(500):
            noise = add_awgn_frame(np.zeros(TOTAL_SYMBOLS, dtype=complex), snr, rng)
            synced, _rho = detect_sync(noise, threshold=SYNC_THRESHOLD)
            fa.append(synced)
        header_rows[key(snr)]["sync_false_alarm_rate"] = float(np.mean(fa))
        print(" header", snr, header_rows[key(snr)], flush=True)

    # ---- Hybrid semantic + digital full-message baseline sweep ----
    print("[sprint3] hybrid semantic + digital full-message sweep...", flush=True)
    hybrid_rows = {}
    digital_rows = {}
    adv = make_six_word_adversarial()
    phrase_rows = {}
    for snr in SNRS:
        rng = np.random.default_rng(820_000 + int(snr * 10))
        n_trials = 3
        hyb = {"sync": [], "header_ok": [], "exact": [], "sem": [], "phr": [],
               "intent": [], "lat": []}
        dig = {"sync": [], "packet_ok": [], "exact": [], "sem": [], "phr": [],
               "intent": [], "lat": []}
        for trial in range(n_trials):
            for pi, (phrase, cat) in enumerate(bank):
                ids = np.asarray(vocab.indices(phrase), dtype=np.int64)
                payload = (pi % 64, (pi * 5) % 32, pi % 2)
                payload12 = make_header_payload(*payload)
                tx_h = build_hybrid_tx(cb, ids, payload12)
                tx_d = build_digital_tx(digital_cb, ids, repeats=repeats)
                # Share the same complex AWGN realization across both frames.
                sigma = float(snr_to_sigma(snr))
                nvec = sigma * (rng.normal(size=TOTAL_SYMBOLS)
                                + 1j * rng.normal(size=TOTAL_SYMBOLS))
                rx_h = tx_h + nvec
                rx_d = tx_d + nvec
                t0h = time.perf_counter()
                out_h = decode_hybrid_rx(
                    rx_h, cb, lm, snr, lm_weight=LAMBDA,
                    beam_width=BEAM, top_k=TOPK,
                    sync_threshold=SYNC_THRESHOLD, phase_sync=True,
                )
                hyb["lat"].append((time.perf_counter() - t0h) * 1000.0)
                dec_h = np.asarray(out_h["decoded"], dtype=np.int64)
                hyb["sync"].append(out_h["synced"])
                hyb["header_ok"].append(bool(
                    out_h["header_decode"]["crc_ok"]
                    and np.array_equal(out_h["header_decode"]["payload_bits"], payload12)
                ))
                hyb["exact"].append(float(np.mean(dec_h == ids)))
                hyb["sem"].append(float(np.mean(
                    np.sum(vocab.matrix[ids] * vocab.matrix[dec_h], axis=1))))
                om = vocab.matrix[ids].mean(axis=0)
                dm = vocab.matrix[dec_h].mean(axis=0)
                hyb["phr"].append(float(
                    (om / max(np.linalg.norm(om), 1e-12))
                    @ (dm / max(np.linalg.norm(dm), 1e-12))))
                pred_h, _ = classify_word_ids(dec_h, vocab, names, centroids)
                hyb["intent"].append(float(pred_h == cat))

                t0d = time.perf_counter()
                out_d = decode_digital_rx(
                    rx_d, digital_cb, lm, snr, repeats=repeats,
                    lm_weight=LAMBDA, beam_width=BEAM, top_k=TOPK,
                    sync_threshold=SYNC_THRESHOLD, phase_sync=True,
                )
                dig["lat"].append((time.perf_counter() - t0d) * 1000.0)
                dec_d = np.asarray(out_d["decoded"], dtype=np.int64)
                dig["sync"].append(out_d["synced"])
                dig["packet_ok"].append(float(np.array_equal(dec_d, ids)))
                dig["exact"].append(float(np.mean(dec_d == ids)))
                dig["sem"].append(float(np.mean(
                    np.sum(vocab.matrix[ids] * vocab.matrix[dec_d], axis=1))))
                om = vocab.matrix[ids].mean(axis=0)
                dm = vocab.matrix[dec_d].mean(axis=0)
                dig["phr"].append(float(
                    (om / max(np.linalg.norm(om), 1e-12))
                    @ (dm / max(np.linalg.norm(dm), 1e-12))))
                pred_d, _ = classify_word_ids(dec_d, vocab, names, centroids)
                dig["intent"].append(float(pred_d == cat))

        hybrid_rows[key(snr)] = {
            "sync_detection_rate": float(np.mean(hyb["sync"])),
            "header_exact_rate": float(np.mean(hyb["header_ok"])),
            "header_per": float(1.0 - np.mean(hyb["header_ok"])),
            "intent_accuracy": float(np.mean(hyb["intent"])),
            "semantic_cosine": float(np.mean(hyb["sem"])),
            "phrase_cosine": float(np.mean(hyb["phr"])),
            "exact_slot_recall": float(np.mean(hyb["exact"])),
            "both_header_and_intent_rate": float(np.mean([
                h and i > 0.5 for h, i in zip(hyb["header_ok"], hyb["intent"])
            ])),
            "mean_latency_ms": float(np.mean(hyb["lat"])),
        }
        digital_rows[key(snr)] = {
            "sync_detection_rate": float(np.mean(dig["sync"])),
            "full_packet_exact_rate": float(np.mean(dig["packet_ok"])),
            "full_packet_per": float(1.0 - np.mean(dig["packet_ok"])),
            "word_exact_rate": float(np.mean(dig["exact"])),
            "semantic_cosine": float(np.mean(dig["sem"])),
            "phrase_cosine": float(np.mean(dig["phr"])),
            "intent_accuracy": float(np.mean(dig["intent"])),
            "mean_latency_ms": float(np.mean(dig["lat"])),
        }
        print(" hybrid", snr, hybrid_rows[key(snr)], flush=True)
        print(" digital", snr, digital_rows[key(snr)], flush=True)

        # Hybrid polarity on 6-word adversarial phrases
        pol_records = []
        for trial in range(2):
            for pi, item in enumerate(adv):
                toks = item["phrase"].split()
                ids = np.asarray([vocab.index(t) for t in toks], dtype=np.int64)
                tx_h = build_hybrid_tx(cb, ids, make_header_payload(pi, pi, 0))
                rx_h = add_awgn_frame(tx_h, snr, rng)
                out_h = decode_hybrid_rx(
                    rx_h, cb, lm, snr, lm_weight=LAMBDA,
                    beam_width=BEAM, top_k=TOPK,
                    sync_threshold=SYNC_THRESHOLD, phase_sync=True,
                )
                dec = np.asarray(out_h["decoded"], dtype=np.int64)
                f, b = antonym_flip_counts(ids, dec, vocab, amap, signs)
                h, tt = crit_preservation(dec, toks, vocab)
                dec_words = [vocab.words[int(x)] for x in dec]
                neg_keep = (any(w in ("not", "no", "never", "without") for w in dec_words)
                            if item["has_neg"] else True)
                pol_records.append({
                    "flip": f, "bearing": b,
                    "crit_hit": h, "crit_tot": tt,
                    "neg_keep": neg_keep,
                })
        phrase_rows[key(snr)] = {
            "antonym_flip_rate": float(sum(r["flip"] for r in pol_records) /
                                      max(1, sum(r["bearing"] for r in pol_records))),
            "critical_polarity_reversal_rate": float(1.0 - sum(r["crit_hit"] for r in pol_records) /
                                                     max(1, sum(r["crit_tot"] for r in pol_records))),
            "negation_drop_rate": float(1.0 - np.mean([r["neg_keep"] for r in pol_records
                                                       if r["neg_keep"] is not None])),
            "n_phrases": len(adv),
        }

    # Crossover summary
    crossover = []
    for snr in SNRS:
        k = key(snr)
        crossover.append({
            "snr_db": snr,
            "hybrid_header_exact": hybrid_rows[k]["header_exact_rate"],
            "hybrid_intent": hybrid_rows[k]["intent_accuracy"],
            "digital_packet_exact": digital_rows[k]["full_packet_exact_rate"],
        })

    results = {
        "frame": {
            "total_symbols": TOTAL_SYMBOLS,
            "preamble_symbols": PREAMBLE_LEN,
            "header_symbols": HEADER_SYMBOLS,
            "payload_symbols": SEMANTIC_SYMBOLS,
            "header_payload_bits": HEADER_PAYLOAD_BITS,
            "header_info_bits": HEADER_INFO_BITS,
            "header_coded_bits": HEADER_CODED_BITS,
            "digital_repeats": repeats,
            "burst_energy": 38.0,
            "sync_threshold": SYNC_THRESHOLD,
            "n_semantic_phrases": len(bank),
            "n_adversarial_phrases": len(adv),
        },
        "header_sync": header_rows,
        "hybrid": hybrid_rows,
        "digital": digital_rows,
        "hybrid_polarity": phrase_rows,
        "crossover": crossover,
        "runtime_s": time.time() - t0,
    }
    (OUT / "sprint3.json").write_text(json.dumps(results, indent=2))

    # Plot crossover
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(SNRS, [100 * hybrid_rows[key(s)]["header_exact_rate"] for s in SNRS],
            marker="o", label="Hybrid: exact header")
    ax.plot(SNRS, [100 * hybrid_rows[key(s)]["intent_accuracy"] for s in SNRS],
            marker="s", label="Hybrid: semantic intent")
    ax.plot(SNRS, [100 * digital_rows[key(s)]["full_packet_exact_rate"] for s in SNRS],
            marker="^", label="Digital: exact full packet")
    ax.plot(SNRS, [100 * digital_rows[key(s)]["word_exact_rate"] for s in SNRS],
            marker="v", linestyle="--", label="Digital: word exact")
    ax.axvline(0.0, color="gray", linestyle=":", linewidth=0.8)
    ax.set_xlabel("SNR (dB)"); ax.set_ylabel("Success rate (%)")
    ax.set_title("Split-brain crossover: exact header + graceful semantics")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "sprint3_crossover.png", dpi=150)
    plt.close(fig)

    # Markdown
    lines = ["## Sprint 3 — Hybrid split-brain burst framing", ""]
    fr = results["frame"]
    lines.append(
        f"- Frame budget: **{fr['total_symbols']} complex symbols** "
        f"(preamble {fr['preamble_symbols']} + hard header {fr['header_symbols']} "
        f"+ semantic payload {fr['payload_symbols']} = {fr['total_symbols']}); "
        f"total burst energy {fr['burst_energy']:.1f} at uniform 0.25/symbol."
    )
    lines.append(
        f"- Hard header: {fr['header_payload_bits']} payload bits (6 node + 5 sector + 1 status "
        f"+ 4 polarity/negation guard bits) + 4-bit CRC = {fr['header_info_bits']} info bits, "
        f"coded to {fr['header_coded_bits']} bits with three length-64 biorthogonal Hadamard "
        f"blocks (7,7,6), soft-correlation ML decode."
    )
    lines.append(
        f"- Matched digital baseline: same {fr['total_symbols']} symbols / energy "
        f"(same {fr['preamble_symbols']}-symbol preamble + {fr['digital_repeats']}x "
        f"repetition of 6x Polar[16,11]/16-QAM words)."
    )
    lines.append("")
    lines.append("### 1. Hard header, sync detection & false alarm")
    rows = []
    for snr in SNRS:
        r = header_rows[key(snr)]
        rows.append([
            f"{snr:.0f} dB",
            f"{100*r['sync_detection_rate']:.1f}%",
            f"{100*r['sync_false_alarm_rate']:.1f}%",
            f"{100*r['header_exact_rate']:.1f}%",
            f"{100*r['header_per']:.1f}%",
            f"{r['mean_bit_errors']:.3f}",
        ])
    lines.append(markdown_table(
        ["SNR", "Sync detect", "Sync false alarm", "Header exact", "Header PER", "Mean info bit errors"],
        rows))
    lines.append("")
    lines.append("### 2. Hybrid frame vs matched full-message digital packet")
    rows = []
    for snr in SNRS:
        k = key(snr)
        h = hybrid_rows[k]
        d = digital_rows[k]
        rows.append([
            f"{snr:.0f} dB",
            f"{100*h['header_exact_rate']:.1f}%",
            f"{100*h['intent_accuracy']:.1f}% / {h['phrase_cosine']:.3f} / {100*h['exact_slot_recall']:.1f}%",
            f"{100*d['full_packet_exact_rate']:.1f}%",
            f"{100*d['word_exact_rate']:.1f}% / {d['phrase_cosine']:.3f}",
        ])
    lines.append(markdown_table(
        ["SNR", "Hybrid header exact", "Hybrid semantic intent / phrase cos / exact",
         "Digital exact packet", "Digital word exact / phrase cos"], rows))
    lines.append("")
    lines.append("### 3. Hybrid adversarial polarity / negation (6-word phrases)")
    rows = []
    for snr in SNRS:
        r = phrase_rows[key(snr)]
        rows.append([
            f"{snr:.0f} dB",
            f"{100*r['antonym_flip_rate']:.2f}%",
            f"{100*r['critical_polarity_reversal_rate']:.1f}%",
            f"{100*r['negation_drop_rate']:.1f}%",
        ])
    lines.append(markdown_table(
        ["SNR", "Antonym flip", "Critical polarity reversal", "Negation drop"], rows))
    lines.append("")
    (OUT / "sprint3.md").write_text("\n".join(lines))
    print(f"[sprint3] done in {results['runtime_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
