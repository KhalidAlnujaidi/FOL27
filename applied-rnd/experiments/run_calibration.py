#!/usr/bin/env python3
"""Follow-up: held-out receiver lambda/sigma calibration and sigma estimation test."""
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

from src.antonym_lexicon import build_antonym_map
from src.audio_assets import load_audio_assets
from src.channel_sim import snr_to_sigma
from src.common import markdown_table
from src.emergency_corpus import PHRASE_BANK
from src.fast_decoder import fast_decode_phrase
from src.hybrid_frame import (
    HEADER_SYMBOLS,
    PREAMBLE_LEN,
    build_hybrid_tx,
    decode_hybrid_symbols,
    estimate_phase_from_preamble,
    estimate_sigma_from_frame_preamble,
    make_header_payload,
)
from src.impairments import complex_words_to_real8, estimate_sigma_blind
from src.intent_eval import build_category_centroids, classify_word_ids
from src.ood_corpus import (
    ADVERSARIAL_PHRASES,
    ADVERSARIAL_SPECS,
    OOD_PHRASES,
    POLARITY_CLASSES,
)
from src.polarity_metrics import (
    antonym_flip_counts,
    build_polarity_sign_map,
    refined_polarity_preservation_counts,
)

LAMBDA_DEFAULT = 0.5
BEAM = 8
TOPK = 15


def key(s):
    return str(int(s)) if float(s).is_integer() else str(s)


def metrics(decoded_list, items, vocab, names, centroids, amap, signs):
    exact, sem, phr, intent = [], [], [], []
    flips = bearing = 0
    pol_hits = pol_tot = 0
    for dec, item in zip(decoded_list, items):
        ids = np.asarray(item["ids"], dtype=np.int64)
        dec = np.asarray(dec, dtype=np.int64)
        exact.append(float(np.mean(dec == ids)))
        sem.append(float(np.mean(np.sum(vocab.matrix[ids] * vocab.matrix[dec], axis=1))))
        om = vocab.matrix[ids].mean(axis=0)
        dm = vocab.matrix[dec].mean(axis=0)
        phr.append(float((om / max(np.linalg.norm(om), 1e-12))
                         @ (dm / max(np.linalg.norm(dm), 1e-12))))
        if item["category"] is not None:
            pred, _ = classify_word_ids(dec, vocab, names, centroids)
            intent.append(float(pred == item["category"]))
        f, b = antonym_flip_counts(ids, dec, vocab, amap, signs)
        flips += f; bearing += b
        if item["spec"] is not None:
            h, t = refined_polarity_preservation_counts(
                dec, vocab, item["spec"], amap)
            pol_hits += h; pol_tot += t
    return {
        "intent_accuracy": float(np.mean(intent)) if intent else 0.0,
        "semantic_cosine": float(np.mean(sem)),
        "phrase_cosine": float(np.mean(phr)),
        "exact_slot_recall": float(np.mean(exact)),
        "antonym_flip_rate": flips / max(1, bearing),
        "critical_polarity_preservation": pol_hits / max(1, pol_tot) if pol_tot else 0.0,
    }


def main():
    t0 = time.time()
    print("[calibration] loading assets...", flush=True)
    vocab, cb, lm, _snapper = load_audio_assets(need_lm=True, need_snapper=False)
    names, centroids = build_category_centroids(vocab)
    amap = build_antonym_map(vocab)
    signs = build_polarity_sign_map(vocab)

    items = []
    # In-domain 30 phrases (category labeled).
    for p, cat in PHRASE_BANK:
        items.append({
            "text": p, "source": "in_domain", "category": cat, "spec": None,
            "ids": np.asarray(vocab.indices(p), dtype=np.int64),
        })
    # Adversarial 18 phrases (spec labeled, no category).
    for spec in ADVERSARIAL_SPECS:
        items.append({
            "text": spec["phrase"], "source": "adversarial", "category": None,
            "spec": spec, "ids": np.asarray(vocab.indices(spec["phrase"]), dtype=np.int64),
        })
    # OOD 16 phrases.
    for p in OOD_PHRASES:
        items.append({
            "text": p, "source": "ood", "category": None, "spec": None,
            "ids": np.asarray(vocab.indices(p), dtype=np.int64),
        })
    # Deterministic split: even calibration, odd held-out test within each corpus.
    cal_items, test_items = [], []
    counters = {"in_domain": 0, "adversarial": 0, "ood": 0}
    for it in items:
        s = it["source"]
        if counters[s] % 2 == 0:
            cal_items.append(it)
        else:
            test_items.append(it)
        counters[s] += 1
    print(f"[calibration] calibration={len(cal_items)} heldout={len(test_items)}", flush=True)

    def make_received(item_list, snr, trials, seed):
        rng = np.random.default_rng(seed)
        sigma = float(snr_to_sigma(snr))
        batches = []
        for _ in range(trials):
            bat = []
            for it in item_list:
                x = cb[it["ids"]]
                bat.append(x + sigma * rng.normal(size=x.shape))
            batches.append(bat)
        return batches

    # Fixed received calibration batches at 3 and 6 dB.
    cal_snr = [3.0, 6.0]
    cal_rx = {
        key(snr): make_received(cal_items, snr, trials=2,
                                seed=940_000 + int(snr * 10))
        for snr in cal_snr
    }
    lambdas = [0.1, 0.25, 0.5, 1.0, 2.0]
    sigma_scales = [0.75, 1.0, 1.25, 1.5]
    grid = []
    best = None
    for lam in lambdas:
        for ss in sigma_scales:
            obj_terms = []
            for snr in cal_snr:
                sigma_eff = float(snr_to_sigma(snr)) * ss
                for bat in cal_rx[key(snr)]:
                    decs = [
                        fast_decode_phrase(
                            y, cb, lm, sigma_eff, lm_weight=lam,
                            beam_width=BEAM, top_k=TOPK)
                        for y in bat
                    ]
                    m = metrics(decs, cal_items, vocab, names, centroids, amap, signs)
                    # Calibration objective: semantic quality + intent, penalize
                    # antonym flips.  (All terms are 0-1 except flip rate weight.)
                    obj = (0.4 * m["intent_accuracy"] + 0.4 * m["phrase_cosine"]
                           + 0.2 * m["exact_slot_recall"]
                           - 0.5 * m["antonym_flip_rate"])
                    obj_terms.append(obj)
            score = float(np.mean(obj_terms))
            rec = {"lambda": lam, "sigma_scale": ss, "calibration_objective": score}
            grid.append(rec)
            if best is None or score > best["calibration_objective"] + 1e-9:
                best = rec
    # Tie-break toward sigma_scale=1.0 when within 0.003 objective.
    near = [g for g in grid if g["calibration_objective"] >= best["calibration_objective"] - 0.003]
    near_unity = [g for g in near if abs(g["sigma_scale"] - 1.0) < 1e-9]
    chosen = max(near_unity, key=lambda g: g["calibration_objective"]) if near_unity else best
    print("[calibration] best raw", best, "chosen", chosen, flush=True)

    # Held-out evaluation: default vs chosen.
    test_snrs = [0.0, 3.0, 6.0, 10.0]
    heldout = {}
    for label, lam, ss in (
        ("default_l0.5_s1.0", LAMBDA_DEFAULT, 1.0),
        ("tuned", chosen["lambda"], chosen["sigma_scale"]),
    ):
        heldout[label] = {}
        for snr in test_snrs:
            sigma_eff = float(snr_to_sigma(snr)) * ss
            bats = make_received(test_items, snr, trials=3,
                                 seed=950_000 + int(snr * 10))
            decs = [
                fast_decode_phrase(y, cb, lm, sigma_eff, lm_weight=lam,
                                   beam_width=BEAM, top_k=TOPK)
                for bat in bats for y in bat
            ]
            reps = [it for _ in range(3) for it in test_items]
            m = metrics(decs, reps, vocab, names, centroids, amap, signs)
            heldout[label][key(snr)] = m
        print("heldout", label, heldout[label], flush=True)

    # Diagnostic: sigma_scale sweep at fixed default lambda on held-out 6 dB.
    sigma_sweep = {}
    for ss in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
        sigma_eff = float(snr_to_sigma(6.0)) * ss
        bats = make_received(test_items, 6.0, trials=3, seed=965_000)
        decs = [
            fast_decode_phrase(y, cb, lm, sigma_eff, lm_weight=LAMBDA_DEFAULT,
                               beam_width=BEAM, top_k=TOPK)
            for bat in bats for y in bat
        ]
        reps = [it for _ in range(3) for it in test_items]
        sigma_sweep[str(ss)] = metrics(
            decs, reps, vocab, names, centroids, amap, signs)

    # Hybrid 6-word sigma estimation: oracle vs preamble residual vs blind moment.
    six_bank = [(p, c) for p, c in PHRASE_BANK if len(p.split()) == 6]
    sigma_modes = {}
    lam_h = chosen["lambda"]
    for mode in ("oracle", "preamble_est", "blind_moment"):
        sigma_modes[mode] = {}
        for snr in [0.0, 3.0, 6.0, 10.0]:
            decs_all = []
            items_all = []
            header_exact = []
            sigma_ests = []
            rng = np.random.default_rng(970_000 + int(snr * 10))
            sigma_true = float(snr_to_sigma(snr))
            for trial in range(2):
                for pi, (phrase, cat) in enumerate(six_bank):
                    ids = np.asarray(vocab.indices(phrase), dtype=np.int64)
                    payload = make_header_payload(pi % 64, (pi * 5) % 32, pi % 2)
                    tx = build_hybrid_tx(cb, ids, payload)
                    rx = tx + sigma_true * (rng.normal(size=tx.size)
                                            + 1j * rng.normal(size=tx.size))
                    ph = estimate_phase_from_preamble(rx)
                    z = rx * np.exp(-1j * ph)
                    if mode == "oracle":
                        sig = sigma_true
                    elif mode == "preamble_est":
                        sig = estimate_sigma_from_frame_preamble(rx)
                    else:
                        payload_z = z[PREAMBLE_LEN + HEADER_SYMBOLS:]
                        y_real = complex_words_to_real8(payload_z.reshape(-1, 4))
                        sig = estimate_sigma_blind(y_real, mode="moments")
                    sigma_ests.append(float(sig))
                    out = decode_hybrid_symbols(
                        z, cb, lm, sigma=sig, lm_weight=lam_h,
                        beam_width=BEAM, top_k=TOPK, phase_sync=False)
                    header_exact.append(bool(
                        out["header_decode"]["crc_ok"]
                        and np.array_equal(out["header_decode"]["payload_bits"], payload)))
                    decs_all.append(np.asarray(out["decoded"], dtype=np.int64))
                    items_all.append({
                        "ids": ids, "category": cat, "spec": None,
                    })
            m = metrics(decs_all, items_all, vocab, names, centroids, amap, signs)
            m["header_exact_rate"] = float(np.mean(header_exact))
            m["mean_sigma_est"] = float(np.mean(sigma_ests))
            m["sigma_true"] = sigma_true
            sigma_modes[mode][key(snr)] = m
    print("sigma modes done", flush=True)

    results = {
        "calibration_set_size": len(cal_items),
        "heldout_set_size": len(test_items),
        "grid": grid,
        "best_raw": best,
        "chosen": chosen,
        "heldout": heldout,
        "sigma_scale_sweep_6dB": sigma_sweep,
        "hybrid_sigma_modes": sigma_modes,
        "lambda_used_for_hybrid": lam_h,
        "runtime_s": time.time() - t0,
    }
    (OUT / "calibration.json").write_text(json.dumps(results, indent=2))

    # Plot heldout default vs tuned and sigma naming modes
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for label, marker in (("default_l0.5_s1.0", "o"), ("tuned", "s")):
        d = heldout[label]
        axes[0].plot(test_snrs, [100 * d[key(s)]["phrase_cosine"] for s in test_snrs],
                     marker=marker, label=f"{label} phrase cos")
        axes[0].plot(test_snrs, [100 * d[key(s)]["intent_accuracy"] for s in test_snrs],
                     marker=marker, linestyle="--", label=f"{label} intent")
    axes[0].set_xlabel("SNR (dB)"); axes[0].set_ylabel("% / cos*100")
    axes[0].set_title("Held-out calibration result"); axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=6)
    for mode, marker in (("oracle", "o"), ("preamble_est", "s"), ("blind_moment", "^")):
        d = sigma_modes[mode]
        axes[1].plot(test_snrs, [d[key(s)]["phrase_cosine"] for s in test_snrs],
                     marker=marker, label=mode)
    axes[1].set_xlabel("SNR (dB)"); axes[1].set_ylabel("Hybrid phrase cosine")
    axes[1].set_title("Hybrid sigma estimation modes"); axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "calibration_sigma.png", dpi=150)
    plt.close(fig)

    lines = ["## Follow-up — Receiver calibration & sigma estimation", ""]
    lines.append(
        f"- Calibration/held-out split across in-domain/adversarial/OOD: "
        f"{len(cal_items)} calibration phrases, {len(test_items)} held-out phrases."
    )
    lines.append(
        f"- Best raw grid point: λ={best['lambda']}, sigma_scale={best['sigma_scale']} "
        f"(objective {best['calibration_objective']:.4f}); "
        f"chosen (tie-break toward unity sigma scale): λ={chosen['lambda']}, "
        f"sigma_scale={chosen['sigma_scale']} "
        f"(objective {chosen['calibration_objective']:.4f})."
    )
    lines.append("")
    lines.append("### Held-out test at 0 / 3 / 6 / 10 dB (intent / phrase cos / exact / flip)")
    rows = []
    for label in ("default_l0.5_s1.0", "tuned"):
        for snr in test_snrs:
            r = heldout[label][key(snr)]
            rows.append([
                label, f"{snr:.0f} dB",
                f"{100*r['intent_accuracy']:.1f}%",
                f"{r['phrase_cosine']:.3f}",
                f"{100*r['exact_slot_recall']:.1f}%",
                f"{100*r['antonym_flip_rate']:.2f}%",
            ])
    lines.append(markdown_table(
        ["Config", "SNR", "Intent", "Phrase cos", "Exact", "Antonym flip"], rows))
    lines.append("")
    lines.append("### Held-out 6 dB sigma-scale sweep (lambda=0.5)")
    rows = []
    for ss, r in sigma_sweep.items():
        rows.append([
            ss, f"{100*r['intent_accuracy']:.1f}%", f"{r['phrase_cosine']:.3f}",
            f"{100*r['exact_slot_recall']:.1f}%", f"{100*r['antonym_flip_rate']:.2f}%",
        ])
    lines.append(markdown_table(
        ["sigma_scale", "Intent", "Phrase cos", "Exact", "Antonym flip"], rows))
    lines.append("")
    lines.append(f"### Hybrid frame sigma handling (6-word bank, lambda={lam_h})")
    rows = []
    for mode in ("oracle", "preamble_est", "blind_moment"):
        for snr in [0.0, 3.0, 6.0, 10.0]:
            r = sigma_modes[mode][key(snr)]
            rows.append([
                mode, f"{snr:.0f} dB",
                f"{100*r['header_exact_rate']:.1f}%",
                f"{100*r['intent_accuracy']:.1f}%",
                f"{r['phrase_cosine']:.3f}",
                f"{100*r['exact_slot_recall']:.1f}%",
                f"{r['mean_sigma_est']:.3f} / {r['sigma_true']:.3f}",
                f"{100*r['antonym_flip_rate']:.2f}%",
            ])
    lines.append(markdown_table(
        ["Sigma mode", "SNR", "Header exact", "Intent", "Phrase cos",
         "Exact", "Mean est / true", "Antonym flip"], rows))
    lines.append("")
    (OUT / "calibration.md").write_text("\n".join(lines))
    print(f"[calibration] done in {results['runtime_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
