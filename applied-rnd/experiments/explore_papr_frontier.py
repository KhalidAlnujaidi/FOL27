#!/usr/bin/env python3
"""Deep-dive: PAPR regularization Pareto frontier + PA clipping sweep."""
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
from src.common import markdown_table
from src.constellation_hardening import optimize_antonym_papr_sphere, papr_tradeoff_report
from src.constellations_v2 import critical_mask_for_vocab, nearest_neighbor_angles
from src.constellations_v3 import antonym_separation_stats, non_antonym_topk_neighbor_cosine
from src.antonym_lexicon import pair_indices
from src.phase2_vocab_aug import (
    AUG_POLARITY_CLASSES, COMPOUND_INFO, augmented_antonym_pairs,
    augmented_antonym_map, augmented_polarity_signs, build_augmented_vocab,
)
from src.constellations_v2 import optimize_weighted_sphere
from src.constellations import pca_sphere_init
from src.constellations_v3 import optimize_antonym_sphere
from src.channel_sim import snr_to_sigma
from src.fast_decoder import fast_decode_phrase
from src.impairments import apply_impairments, complex_words_to_real8, papr_metrics
from src.intent_eval import build_category_centroids, classify_word_ids
from src.emergency_corpus import PHRASE_BANK
from src.ood_corpus import ADVERSARIAL_PHRASES, ADVERSARIAL_SPECS
from src.polarity_metrics import antonym_flip_counts, refined_polarity_preservation_counts
from src.semantic_receiver import decode_phrase_raw

LAMBDA = 0.5
BEAM = 8
TOPK = 15
WEIGHTS = [0.0, 1000.0, 2000.0, 5000.0, 10000.0, 20000.0, 50000.0, 100000.0]


def eval_pa(cb, vocab, lm, names, centroids, ids_list, cats, snr, conds,
            rng=None, trials=3):
    out = {}
    sigma = float(snr_to_sigma(snr))
    for cname, kw in conds.items():
        decs = []
        orig = []
        cat_v = []
        rng = np.random.default_rng(4321)  # paired noise across codebooks
        for trial in range(trials):
            for pi, ids in enumerate(ids_list):
                x = cb[ids]
                if cname == "awgn":
                    y = x + sigma * rng.normal(size=x.shape)
                else:
                    imp = apply_impairments(
                        x, snr, rng, cfo_cycles_per_symbol=0.0, phase0=0.0,
                        phase_noise_std=0.0, **kw)
                    y = complex_words_to_real8(imp["rx"])
                decs.append(fast_decode_phrase(
                    y, cb, lm, sigma, lm_weight=LAMBDA,
                    beam_width=BEAM, top_k=TOPK))
                orig.append(ids)
                cat_v.append(cats[pi])
        exact, phr, intent = [], [], []
        for dec, ids, cat in zip(decs, orig, cat_v):
            ids = np.asarray(ids, dtype=np.int64)
            dec = np.asarray(dec, dtype=np.int64)
            exact.append(float(np.mean(dec == ids)))
            om = vocab.matrix[ids].mean(axis=0)
            dm = vocab.matrix[dec].mean(axis=0)
            phr.append(float((om / max(np.linalg.norm(om), 1e-12))
                             @ (dm / max(np.linalg.norm(dm), 1e-12))))
            pred, _ = classify_word_ids(dec, vocab, names, centroids)
            intent.append(float(pred == cat))
        out[cname] = {
            "intent": float(np.mean(intent)),
            "phrase_cosine": float(np.mean(phr)),
            "exact": float(np.mean(exact)),
        }
    return out


def main():
    t0 = time.time()
    print("[papr-frontier] loading base assets...", flush=True)
    vocab, base_cb, lm, _ = load_audio_assets(need_lm=True, need_snapper=False)
    base_cb = base_cb.astype(np.float64)
    names, centroids = build_category_centroids(vocab)
    pairs = pair_indices(vocab)
    crit = critical_mask_for_vocab(vocab.words)
    bank = [(p, c) for p, c in PHRASE_BANK]
    ids_list = [np.asarray(vocab.indices(p), dtype=np.int64) for p, _ in bank]
    cats = [c for _, c in bank]
    conds = {
        "awgn": {},
        "rapp_ibo_0": {"papr_mode": "rapp", "ibo_db": 0.0},
        "rapp_ibo_2": {"papr_mode": "rapp", "ibo_db": 2.0},
        "rapp_ibo_4": {"papr_mode": "rapp", "ibo_db": 4.0},
        "clip_3dB": {"papr_mode": "clip", "clip_papr_db": 3.0},
    }
    frontier = {}
    cbs = {}
    for w in WEIGHTS:
        print("base train weight", w, flush=True)
        cb = optimize_antonym_papr_sphere(
            vocab.matrix, pair_indices=pairs, critical_mask=crit,
            papr_weight=w, steps=60, lr=0.01, init=base_cb,
            lambda_attr=2.0, lambda_rep=20.0, lambda_ant=2.0,
        ).astype(np.float64)
        name = f"base_w{int(w)}"
        cbs[name] = cb
        rep = papr_tradeoff_report(cb, pairs)
        rep["non_antonym_top6_cos"] = non_antonym_topk_neighbor_cosine(
            cb, vocab.matrix, pairs, k=6)
        # PA evaluation at 6 dB (shared noise seed per condition/cb)
        ev = eval_pa(cb, vocab, lm, names, centroids, ids_list, cats, 6.0,
                     conds, trials=3)
        # adversarial polarity at 6 dB AWGN
        rng = np.random.default_rng(5678 + int(w))
        sigma = float(snr_to_sigma(6.0))
        flips = bearing = hits = total = 0
        adv_ids = [np.asarray(vocab.indices(p), dtype=np.int64)
                   for p in ADVERSARIAL_PHRASES[:8]]
        for ids in adv_ids:
            y = cb[ids] + sigma * rng.normal(size=(len(ids), 8))
            dec = fast_decode_phrase(y, cb, lm, sigma, lm_weight=LAMBDA,
                                     beam_width=BEAM, top_k=TOPK)
            f, b = antonym_flip_counts(
                ids, dec, vocab, build_antonym_map_cached(vocab),
                build_polarity_signs_cached(vocab))
            flips += f; bearing += b
        frontier[name] = {
            "weight": w,
            "papr": rep,
            "pa_6dB": ev,
            "antonym_flip_rate_adv8": flips / max(1, bearing),
        }
        print(" ", {k: round(rep[k], 3) for k in (
            "mean_papr_db", "p95_papr_db", "max_papr_db", "antonym_mean_deg",
            "antonym_min_deg", "nearest_neighbor_min_deg",
            "non_antonym_top6_cos")}, flush=True)
        print("   pa6", {c: round(ev[c]["intent"], 3) for c in ev}, flush=True)

    # Augmented codebook PAPR frontier (geometry only; 3 points + baseline).
    print("[papr-frontier] augmented codebook...", flush=True)
    aug_vocab = build_augmented_vocab(base=vocab)
    aug_cb0 = np.load(OUT / "s7_aug_antonym.npy").astype(np.float64)
    aug_pairs = []
    for a, b in augmented_antonym_pairs(aug_vocab):
        ia, ib = aug_vocab.index(a), aug_vocab.index(b)
        if ia is not None and ib is not None:
            aug_pairs.append((ia, ib))
    aug_pairs = np.asarray(aug_pairs, dtype=np.int64)
    aug_crit = critical_mask_for_vocab(aug_vocab.words) | np.asarray(
        [w in COMPOUND_INFO for w in aug_vocab.words], dtype=bool)
    aug_frontier = {}
    for w in [0.0, 10000.0, 50000.0]:
        cb = optimize_antonym_papr_sphere(
            aug_vocab.matrix, pair_indices=aug_pairs, critical_mask=aug_crit,
            papr_weight=w, steps=60, lr=0.01, init=aug_cb0,
            lambda_attr=1.0, lambda_rep=20.0, lambda_ant=5.0,
        ).astype(np.float64)
        rep = papr_tradeoff_report(cb, aug_pairs)
        comp_ids = np.asarray([
            (aug_vocab.index(c), aug_vocab.index(opp))
            for c, info in COMPOUND_INFO.items() for opp in info["opposes"]
            if aug_vocab.index(c) is not None and aug_vocab.index(opp) is not None
        ], dtype=np.int64)
        comp = antonym_separation_stats(cb, comp_ids)
        aug_frontier[f"aug_w{int(w)}"] = {
            "weight": w, "papr": rep,
            "compound_mean_deg": comp["mean_deg"],
            "compound_min_deg": comp["min_deg"],
        }
        print(" aug", w, {k: round(rep[k], 2) for k in (
            "mean_papr_db", "max_papr_db", "antonym_mean_deg",
            "nearest_neighbor_min_deg")}, "comp_min", round(comp["min_deg"], 1),
            flush=True)

    out = {
        "base_frontier": frontier,
        "augmented_frontier": aug_frontier,
        "weight_grid": WEIGHTS,
        "runtime_s": time.time() - t0,
    }
    (OUT / "papr_frontier.json").write_text(json.dumps(out, indent=2))

    # Plot PAPR vs PA intent and PAPR vs min NN
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ws = WEIGHTS
    papr_means = [frontier[f"base_w{int(w)}"]["papr"]["mean_papr_db"] for w in ws]
    nn = [frontier[f"base_w{int(w)}"]["papr"]["nearest_neighbor_min_deg"] for w in ws]
    for cond, marker in (("awgn", "o"), ("rapp_ibo_2", "s"), ("rapp_ibo_0", "^")):
        axes[0].plot(papr_means,
                     [100 * frontier[f"base_w{int(w)}"]["pa_6dB"][cond]["intent"] for w in ws],
                     marker=marker, label=cond)
    axes[0].set_xlabel("Mean PAPR (dB)"); axes[0].set_ylabel("Intent at 6 dB (%)")
    axes[0].invert_xaxis(); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8)
    axes[0].set_title("PAPR vs PA-clipped semantic intent")
    axes[1].plot(papr_means, nn, marker="o")
    for w, x, y in zip(ws, papr_means, nn):
        axes[1].annotate(f"{int(w/1000)}k", (x, y), fontsize=7)
    axes[1].set_xlabel("Mean PAPR (dB)"); axes[1].set_ylabel("Min NN angle (deg)")
    axes[1].invert_xaxis(); axes[1].grid(alpha=0.3)
    axes[1].set_title("PAPR vs geometric guard margin")
    fig.tight_layout(); fig.savefig(OUT / "papr_frontier.png", dpi=150)
    plt.close(fig)

    lines = ["## Deep-dive — PAPR regularization Pareto frontier", ""]
    lines.append("### Base S7_antonym frontier (initialized from S7_antonym, 60 steps; 6 dB PA eval)")
    rows = []
    for w in ws:
        r = frontier[f"base_w{int(w)}"]
        p = r["papr"]; e = r["pa_6dB"]
        rows.append([
            f"{int(w/1000)}k",
            f"{p['mean_papr_db']:.2f}/{p['p95_papr_db']:.2f}/{p['max_papr_db']:.2f}",
            f"{p['antonym_mean_deg']:.1f}/{p['antonym_min_deg']:.1f}",
            f"{p['nearest_neighbor_min_deg']:.1f}",
            f"{p['non_antonym_top6_cos']:.3f}",
            f"{100*e['awgn']['intent']:.1f}%",
            f"{100*e['rapp_ibo_2']['intent']:.1f}%",
            f"{100*e['rapp_ibo_0']['intent']:.1f}%",
            f"{e['rapp_ibo_2']['phrase_cosine']:.3f}",
        ])
    lines.append(markdown_table(
        ["w", "PAPR mean/p95/max dB", "Antonym mean/min",
         "Min NN", "Non-ant top6", "AWGN 6dB", "Rapp IBO2", "Rapp IBO0", "IBO2 phrase cos"],
        rows))
    lines.append("")
    lines.append("### Augmented S7_antonym PAPR frontier (geometry only)")
    rows = []
    for k, r in aug_frontier.items():
        p = r["papr"]
        rows.append([
            k, f"{p['mean_papr_db']:.2f}/{p['max_papr_db']:.2f}",
            f"{p['antonym_mean_deg']:.1f}/{p['antonym_min_deg']:.1f}",
            f"{r['compound_mean_deg']:.1f}/{r['compound_min_deg']:.1f}",
            f"{p['nearest_neighbor_min_deg']:.1f}",
        ])
    lines.append(markdown_table(
        ["Codebook", "PAPR mean/max", "All antonym mean/min",
         "Compound mean/min", "Min NN"], rows))
    lines.append("")
    (OUT / "papr_frontier.md").write_text("\n".join(lines))
    print(f"[papr-frontier] done in {out['runtime_s']:.1f}s", flush=True)


# small caches for base polarity maps
_AMAP = None
_SIGNS = None

def build_antonym_map_cached(vocab):
    global _AMAP
    if _AMAP is None:
        from src.antonym_lexicon import build_antonym_map
        _AMAP = build_antonym_map(vocab)
    return _AMAP

def build_polarity_signs_cached(vocab):
    global _SIGNS
    if _SIGNS is None:
        from src.polarity_metrics import build_polarity_sign_map
        _SIGNS = build_polarity_sign_map(vocab)
    return _SIGNS


if __name__ == "__main__":
    main()
