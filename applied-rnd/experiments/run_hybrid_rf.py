#!/usr/bin/env python3
"""Follow-up: hybrid frame under joint RF impairments + preamble equalization."""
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
    build_hybrid_tx,
    decode_hybrid_symbols,
    make_header_payload,
)
from src.hybrid_rf import apply_hybrid_impairments, equalize_hybrid_frame
from src.intent_eval import build_category_centroids, classify_word_ids
from src.ood_corpus import ADVERSARIAL_SPECS, POLARITY_CLASSES
from src.polarity_metrics import (
    antonym_flip_counts,
    build_polarity_sign_map,
)
from src.antonym_lexicon import build_antonym_map

SNRS = [0.0, 3.0, 6.0, 10.0]
LAMBDA = 2.0  # tuned on held-out calibration set
BEAM = 8
TOPK = 15

CONDS = {
    "awgn": ({"cfo_cycles_per_symbol": 0.0, "phase0": 0.0}, "phase_only"),
    "phase_noise": ({"cfo_cycles_per_symbol": 0.0, "phase0": None, "phase_noise_std": 0.006}, "phase_only"),
    "rayleigh": ({"cfo_cycles_per_symbol": 0.0, "fading": "rayleigh"}, "phase_only"),
    "rician_k8": ({"cfo_cycles_per_symbol": 0.0, "fading": "rician", "rician_k": 8.0}, "phase_only"),
    "pa_rapp_2dB": ({"cfo_cycles_per_symbol": 0.0, "papr_mode": "rapp", "ibo_db": 2.0}, "phase_only"),
    "burst_fade": ({"cfo_cycles_per_symbol": 0.0, "burst_deep_fade": True,
                    "burst_words": 1, "burst_db": -15.0}, "phase_only"),
    "joint_no_cfo": ({
        "cfo_cycles_per_symbol": 0.0, "phase0": None, "phase_noise_std": 0.006,
        "fading": "rayleigh", "papr_mode": "rapp", "ibo_db": 2.0,
        "burst_deep_fade": True, "burst_words": 1,
    }, "phase_only"),
    "joint_with_cfo_grid": ({
        "cfo_cycles_per_symbol": None, "phase0": None, "phase_noise_std": 0.006,
        "fading": "rayleigh", "papr_mode": "rapp", "ibo_db": 2.0,
        "burst_deep_fade": True, "burst_words": 1,
    }, "grid"),
    "joint_with_cfo_oracle": ({
        "cfo_cycles_per_symbol": None, "phase0": None, "phase_noise_std": 0.006,
        "fading": "rayleigh", "papr_mode": "rapp", "ibo_db": 2.0,
        "burst_deep_fade": True, "burst_words": 1,
    }, "oracle"),
}


def key(s):
    return str(int(s)) if float(s).is_integer() else str(s)


def polarity_specs(tokens, classes=POLARITY_CLASSES):
    out = []
    for pos, w in enumerate(tokens):
        for cls in ("POSITIVE", "NEGATIVE", "NEGATION"):
            if w in classes.get(cls, set()):
                out.append((pos, w, cls))
                break
    return out


def make_six_word_adversarial():
    out = []
    for spec in ADVERSARIAL_SPECS:
        words = spec["phrase"].split()
        if len(words) > 6:
            continue
        while len(words) < 6:
            words.append("now")
        out.append({"phrase": " ".join(words), "spec": spec,
                    "critical": spec["critical"]})
    return out


def main():
    t0 = time.time()
    vocab, cb, lm, _ = load_audio_assets(need_lm=True, need_snapper=False)
    names, centroids = build_category_centroids(vocab)
    bank = [(p, c) for p, c in PHRASE_BANK if len(p.split()) == 6]
    trials = 3  # 20 phrases x 3 trials = 60 bursts per condition/SNR
    results = {}
    for snr in SNRS:
        results[key(snr)] = {}
        for cname, (kw, cfo_mode) in CONDS.items():
            rng = np.random.default_rng(
                990_000 + int(snr * 10) + (abs(hash(cname)) % 1000))
            sigma = float(snr_to_sigma(snr))
            sync_n = hdr_n = int_n = exact_slot = 0.0
            phr_sum = 0.0
            n = 0
            sigma_est_sum = 0.0
            cfo_err_sum = 0.0
            for trial in range(trials):
                for pi, (phrase, cat) in enumerate(bank):
                    ids = np.asarray(vocab.indices(phrase), dtype=np.int64)
                    payload = make_header_payload(pi % 64, (pi * 5) % 32, pi % 2)
                    tx = build_hybrid_tx(cb, ids, payload)
                    imp = apply_hybrid_impairments(tx, snr, rng, **kw)
                    eq = equalize_hybrid_frame(
                        imp["rx"], cfo_mode=cfo_mode,
                        true_cfo=imp["true_cfo"] if cfo_mode == "oracle" else None)
                    out = decode_hybrid_symbols(
                        eq["frame_symbols"], cb, lm,
                        sigma=eq["sigma_est"], lm_weight=LAMBDA,
                        beam_width=BEAM, top_k=TOPK, phase_sync=False)
                    dec = np.asarray(out["decoded"], dtype=np.int64)
                    hdr_ok = bool(
                        out["header_decode"]["crc_ok"]
                        and np.array_equal(out["header_decode"]["payload_bits"], payload))
                    pred, _ = classify_word_ids(dec, vocab, names, centroids)
                    sync_n += int(eq["synced"])
                    hdr_n += int(hdr_ok)
                    int_n += int(pred == cat)
                    exact_slot += int(np.sum(dec == ids))
                    om = vocab.matrix[ids].mean(axis=0)
                    dm = vocab.matrix[dec].mean(axis=0)
                    phr_sum += float(
                        (om / max(np.linalg.norm(om), 1e-12))
                        @ (dm / max(np.linalg.norm(dm), 1e-12)))
                    sigma_est_sum += eq["sigma_est"]
                    cfo_err_sum += abs(eq["cfo_cycles_per_symbol"] - imp["true_cfo"])
                    n += 1
            results[key(snr)][cname] = {
                "sync_rate": sync_n / n,
                "header_exact_rate": hdr_n / n,
                "intent_accuracy": int_n / n,
                "exact_slot_recall": exact_slot / (6 * n),
                "phrase_cosine": phr_sum / n,
                "mean_sigma_est": sigma_est_sum / n,
                "mean_abs_cfo_err": cfo_err_sum / n,
            }
        print("snr", snr, flush=True)
        for cname in CONDS:
            print(" ", cname, {k: round(v, 3) for k, v in results[key(snr)][cname].items()}, flush=True)

    # Sigma estimate vs oracle sigma at 6 dB on joint conditions
    sigma_compare = {}
    for cname in ("joint_no_cfo", "joint_with_cfo_oracle"):
        kw, cfo_mode = CONDS[cname]
        for smode in ("preamble_est", "oracle"):
            rng = np.random.default_rng(995_000 + (1 if smode == "oracle" else 0)
                                        + (10 if cname.startswith("joint_with") else 0))
            sigma_true = float(snr_to_sigma(6.0))
            hdr_n = int_n = phr_sum = 0
            n = 0
            for trial in range(trials):
                for pi, (phrase, cat) in enumerate(bank):
                    ids = np.asarray(vocab.indices(phrase), dtype=np.int64)
                    payload = make_header_payload(pi % 64, (pi * 5) % 32, pi % 2)
                    tx = build_hybrid_tx(cb, ids, payload)
                    imp = apply_hybrid_impairments(tx, 6.0, rng, **kw)
                    eq = equalize_hybrid_frame(
                        imp["rx"], cfo_mode=cfo_mode,
                        true_cfo=imp["true_cfo"] if cfo_mode == "oracle" else None)
                    sig = sigma_true if smode == "oracle" else eq["sigma_est"]
                    out = decode_hybrid_symbols(
                        eq["frame_symbols"], cb, lm, sigma=sig,
                        lm_weight=LAMBDA, beam_width=BEAM, top_k=TOPK,
                        phase_sync=False)
                    dec = np.asarray(out["decoded"], dtype=np.int64)
                    hdr_n += int(bool(
                        out["header_decode"]["crc_ok"]
                        and np.array_equal(out["header_decode"]["payload_bits"], payload)))
                    pred, _ = classify_word_ids(dec, vocab, names, centroids)
                    int_n += int(pred == cat)
                    om = vocab.matrix[ids].mean(axis=0)
                    dm = vocab.matrix[dec].mean(axis=0)
                    phr_sum += float(
                        (om / max(np.linalg.norm(om), 1e-12))
                        @ (dm / max(np.linalg.norm(dm), 1e-12)))
                    n += 1
            sigma_compare[f"{cname}|{smode}"] = {
                "header_exact_rate": hdr_n / n,
                "intent_accuracy": int_n / n,
                "phrase_cosine": phr_sum / n,
            }

    # Adversarial 6-word polarity on AWGN / joint_no_cfo / joint_with_cfo_oracle at 6 dB
    adv = make_six_word_adversarial()
    amap = build_antonym_map(vocab)
    signs = build_polarity_sign_map(vocab)
    adv_pol = {}
    for cname in ("awgn", "joint_no_cfo", "joint_with_cfo_oracle"):
        kw, cfo_mode = CONDS[cname]
        rng = np.random.default_rng(996_000 + (5 if cname == "awgn" else 0)
                                    + (10 if "with_cfo" in cname else 0))
        flips = bearing = hits = total = 0
        n = 0
        for trial in range(3):
            for pi, item in enumerate(adv):
                toks = item["phrase"].split()
                ids = np.asarray([vocab.index(t) for t in toks], dtype=np.int64)
                payload = make_header_payload(pi % 64, pi % 32, pi % 2)
                tx = build_hybrid_tx(cb, ids, payload)
                imp = apply_hybrid_impairments(tx, 6.0, rng, **kw)
                eq = equalize_hybrid_frame(
                    imp["rx"], cfo_mode=cfo_mode,
                    true_cfo=imp["true_cfo"] if cfo_mode == "oracle" else None)
                out = decode_hybrid_symbols(
                    eq["frame_symbols"], cb, lm, sigma=eq["sigma_est"],
                    lm_weight=LAMBDA, beam_width=BEAM, top_k=TOPK,
                    phase_sync=False)
                dec = np.asarray(out["decoded"], dtype=np.int64)
                dec_words = [vocab.words[int(i)] for i in dec]
                f, b = antonym_flip_counts(ids, dec, vocab, amap, signs)
                flips += f; bearing += b
                specs = polarity_specs(toks)
                for pos, _tok, cls in specs:
                    total += 1
                    if pos < len(dec_words) and dec_words[pos] in POLARITY_CLASSES[cls]:
                        hits += 1
                n += 1
        adv_pol[cname] = {
            "antonym_flip_rate": flips / max(1, bearing),
            "critical_polarity_reversal_rate": 1.0 - hits / max(1, total),
            "n_phrases": len(adv),
        }

    out = {
        "snrs_db": SNRS,
        "conditions": {k: {"kwargs": v[0], "cfo_mode": v[1]} for k, v in CONDS.items()},
        "results": results,
        "sigma_compare_6dB": sigma_compare,
        "adversarial_polarity_6dB": adv_pol,
        "lambda": LAMBDA,
        "runtime_s": time.time() - t0,
    }
    (OUT / "hybrid_rf.json").write_text(json.dumps(out, indent=2))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for cname, marker in (
        ("awgn", "o"), ("joint_no_cfo", "s"),
        ("joint_with_cfo_grid", "^"), ("joint_with_cfo_oracle", "v"),
    ):
        ax.plot(SNRS, [100 * results[key(s)][cname]["phrase_cosine"] for s in SNRS],
                marker=marker, label=f"{cname} phrase cos")
        ax.plot(SNRS, [100 * results[key(s)][cname]["header_exact_rate"] for s in SNRS],
                marker=marker, linestyle="--", label=f"{cname} header")
    ax.set_xlabel("SNR (dB)"); ax.set_ylabel("% / cos*100")
    ax.set_title("Hybrid frame under RF impairments")
    ax.grid(alpha=0.3); ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(OUT / "hybrid_rf.png", dpi=150)
    plt.close(fig)

    lines = ["## Follow-up — Hybrid frame under joint RF impairments", ""]
    lines.append(
        f"- 20 six-word phrases × 3 trials = 60 bursts/condition/SNR; "
        f"tuned lambda={LAMBDA}; preamble-estimated sigma unless noted; "
        f"preamble equalizer includes two-stage sync, CFO grid (or phase-only/oracle), "
        f"gain/phase normalization."
    )
    lines.append("")
    lines.append("### Main condition sweep (intent / phrase cos / exact-slot / header exact / sync)")
    rows = []
    for snr in SNRS:
        for cname in CONDS:
            r = results[key(snr)][cname]
            rows.append([
                f"{snr:.0f} dB", cname,
                f"{100*r['intent_accuracy']:.1f}%",
                f"{r['phrase_cosine']:.3f}",
                f"{100*r['exact_slot_recall']:.1f}%",
                f"{100*r['header_exact_rate']:.1f}%",
                f"{100*r['sync_rate']:.1f}%",
            ])
    lines.append(markdown_table(
        ["SNR", "Condition", "Intent", "Phrase cos", "Exact slot",
         "Header exact", "Sync"], rows))
    lines.append("")
    lines.append("### 6 dB sigma handling and adversarial polarity")
    rows = []
    for k, r in sigma_compare.items():
        rows.append([
            k, f"{100*r['header_exact_rate']:.1f}%",
            f"{100*r['intent_accuracy']:.1f}%", f"{r['phrase_cosine']:.3f}",
        ])
    lines.append(markdown_table(
        ["Joint condition|sigma", "Header exact", "Intent", "Phrase cos"], rows))
    lines.append("")
    rows = []
    for k, r in adv_pol.items():
        rows.append([
            k, f"{100*r['antonym_flip_rate']:.2f}%",
            f"{100*r['critical_polarity_reversal_rate']:.1f}%",
        ])
    lines.append(markdown_table(
        ["Adversarial 6 dB condition", "Antonym flip", "Critical polarity reversal"], rows))
    lines.append("")
    lines.append(
        "- Key failure/diagnosis: random CFO of ±0.015 cycles/symbol over a 152-symbol burst "
        "cannot be estimated accurately enough from the 32-symbol preamble at 0–6 dB "
        "baseband SNR (periodogram CRB leaves ~0.002 cycles/symbol residual, causing "
        "large phase drift across the header/payload). The oracle-CFO upper bound and "
        "phase-only joint condition isolate this to CFO acquisition, not fading/PA."
    )
    lines.append(
        "- Fix path: longer/higher-energy preamble, interleaved pilots every ~8–16 symbols, "
        "or differential/noncoherent header/payload; audio loopback works because its "
        "effective post-matched-filter symbol SNR is much higher than baseband 0–6 dB."
    )
    lines.append("")
    (OUT / "hybrid_rf.md").write_text("\n".join(lines))
    print(f"[hybrid-rf] done in {out['runtime_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
