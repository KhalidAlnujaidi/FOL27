#!/usr/bin/env python3
"""Follow-up integration: Sprint-2 augmented vocabulary + hybrid frame +
polarity/negation guard bits and polarity-aware top-path rescoring.
Evaluated on the full 180-phrase stress set.
"""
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
from src.antonym_lexicon import build_antonym_map
from src.channel_sim import snr_to_sigma
from src.common import markdown_table
from src.hybrid_frame import (
    HEADER_PAYLOAD_BITS,
    HEADER_SYMBOLS,
    PREAMBLE_LEN,
    build_hybrid_tx,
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
    stress_summary,
)
from src.phase2_vocab_aug import (
    AUG_POLARITY_CLASSES,
    OOVSnapper,
    augmented_antonym_map,
    augmented_lm_corpus,
    augmented_polarity_signs,
    build_augmented_vocab,
)
from src.polarity_guard import flags_from_tokens, guarded_decode_phrase
from src.polarity_metrics import antonym_flip_counts
from src.ood_corpus import POLARITY_CLASSES
from src.semantic_receiver import soft_beam_decode_phrase
from src.constellations import pca_sphere_init
from src.constellations_v2 import critical_mask_for_vocab, optimize_weighted_sphere
from src.constellations_v3 import optimize_antonym_sphere

LAMBDA = 0.5
BEAM = 8
TOPK = 15
SNRS = [0.0, 3.0, 6.0, 10.0]
NEG_BASE = {"not", "no", "never", "without"}
NEG_AUG = NEG_BASE | AUG_NEG_COMPOUNDS


def key(s):
    return str(int(s)) if float(s).is_integer() else str(s)


def bits_to_int(bits):
    v = 0
    for b in bits:
        v = (v << 1) | (int(b) & 1)
    return v


def polarity_spec(tokens, classes):
    out = []
    for pos, w in enumerate(tokens):
        for cls in ("POSITIVE", "NEGATIVE", "NEGATION"):
            if w in classes.get(cls, set()):
                out.append((pos, w, cls))
                break
    return out


def crit_preservation(dec_ids, tokens, classes, vocab):
    dec_words = [vocab.words[int(i)] for i in dec_ids]
    hits = total = 0
    for pos, _tok, cls in polarity_spec(tokens, classes):
        total += 1
        if pos < len(dec_words) and dec_words[pos] in classes.get(cls, set()):
            hits += 1
    return hits, total


def main():
    t0 = time.time()
    print("[integration] loading base + augmented assets...", flush=True)
    base_vocab, base_cb, base_lm, base_snapper = load_audio_assets(
        need_lm=True, need_snapper=True)
    aug_vocab = build_augmented_vocab(base=base_vocab)
    aug_cb_path = OUT / "s7_aug_antonym.npy"
    if aug_cb_path.exists():
        aug_cb = np.load(aug_cb_path).astype(np.float64)
        if aug_cb.shape != (aug_vocab.size, 8):
            aug_cb = None
    else:
        aug_cb = None
    if aug_cb is None:
        pairs = []
        from src.phase2_vocab_aug import augmented_antonym_pairs
        for a, b in augmented_antonym_pairs(aug_vocab):
            ia, ib = aug_vocab.index(a), aug_vocab.index(b)
            if ia is not None and ib is not None:
                pairs.append((ia, ib))
        pairs_idx = np.asarray(pairs, dtype=np.int64)
        crit = critical_mask_for_vocab(aug_vocab.words) | np.asarray(
            [w in __import__("src.phase2_vocab_aug", fromlist=["COMPOUND_INFO"]).COMPOUND_INFO
             for w in aug_vocab.words], dtype=bool)
        init = pca_sphere_init(aug_vocab.matrix, 8)
        w = optimize_weighted_sphere(
            aug_vocab.matrix, dim=8, critical_mask=crit, critical_weight=2.5,
            steps=80, lr=0.015, top_k=8, lambda_attr=1.0, lambda_rep=20.0,
            seed=2, init=init)
        aug_cb = np.asarray(optimize_antonym_sphere(
            aug_vocab.matrix, pair_indices=pairs_idx, dim=8, critical_mask=crit,
            critical_weight=2.5, delta=1.9, lambda_ant=5.0, steps=80, lr=0.015,
            top_k=8, lambda_attr=1.0, lambda_rep=20.0, seed=2, init=w,
        ), dtype=np.float64)
    aug_lm = FallbackNgramLM(aug_vocab.words, corpus=augmented_lm_corpus())
    aug_snapper = OOVSnapper(
        aug_vocab, fuse_compounds=True, guardrail=True, base_vocab=base_vocab)

    base_names, base_centroids = build_category_centroids(base_vocab)
    aug_names, aug_centroids = build_category_centroids(aug_vocab)
    base_amap = build_antonym_map(base_vocab)
    base_signs = {w: (1 if w in POLARITY_CLASSES["POSITIVE"] else -1)
                  for w in base_vocab.words
                  if w in POLARITY_CLASSES["POSITIVE"]
                  or w in POLARITY_CLASSES["NEGATIVE"]}
    for w in ("yes", "true"):
        if base_vocab.index(w) is not None:
            base_signs[w] = 1
    for w in NEG_BASE:
        if base_vocab.index(w) is not None:
            base_signs[w] = -1
    aug_amap = augmented_antonym_map(aug_vocab)
    aug_signs = augmented_polarity_signs(aug_vocab)

    systems = {
        "base_hybrid": {
            "vocab": base_vocab, "cb": base_cb, "lm": base_lm,
            "snapper": base_snapper, "classes": POLARITY_CLASSES,
            "neg": NEG_BASE, "amap": base_amap, "signs": base_signs,
            "names": base_names, "centroids": base_centroids,
            "pre": [],
        },
        "aug_hybrid": {
            "vocab": aug_vocab, "cb": aug_cb, "lm": aug_lm,
            "snapper": aug_snapper, "classes": AUG_POLARITY_CLASSES,
            "neg": NEG_AUG, "amap": aug_amap, "signs": aug_signs,
            "names": aug_names, "centroids": aug_centroids,
            "pre": [],
        },
    }

    # Preprocess all 180 stress phrases; pad shorter sequence to shared L with
    # a neutral in-vocabulary word so base/aug bursts have identical air-time.
    entries = STRESS_PHRASES
    lengths = []
    for e in entries:
        bp = base_snapper.preprocess(e["text"])["tokens"]
        ap = aug_snapper.preprocess(e["text"])["tokens"]
        L = max(len(bp), len(ap))
        bp_pad = bp + ["now"] * (L - len(bp))
        ap_pad = ap + ["now"] * (L - len(ap))
        lengths.append(L)
        for name, toks in (("base_hybrid", bp_pad), ("aug_hybrid", ap_pad)):
            sys_ = systems[name]
            ids = np.asarray([sys_["vocab"].index(t) for t in toks], dtype=np.int64)
            flags = flags_from_tokens(toks, sys_["classes"], sys_["neg"])
            sys_["pre"].append({
                "tokens": toks,
                "ids": ids,
                "flags": int(flags),
                "L": int(L),
            })
        # sanity: all ids resolved
        assert all(i is not None for i in systems["base_hybrid"]["pre"][-1]["ids"])
        assert all(i is not None for i in systems["aug_hybrid"]["pre"][-1]["ids"])
    avg_L = float(np.mean(lengths))
    print(f"[integration] phrases={len(entries)} avg_words={avg_L:.2f} "
          f"frame_symbols={PREAMBLE_LEN+HEADER_SYMBOLS+4*avg_L:.1f}", flush=True)

    def run_system(name, snr, *, guard=True):
        sys_ = systems[name]
        vocab, cb, lm = sys_["vocab"], sys_["cb"], sys_["lm"]
        classes, neg, amap, signs = sys_["classes"], sys_["neg"], sys_["amap"], sys_["signs"]
        names, centroids = sys_["names"], sys_["centroids"]
        sigma = float(snr_to_sigma(snr))
        # Same noise realization for base/aug and guard-off/guard-on (paired).
        rng = np.random.default_rng(930_000 + int(snr * 10))
        exact, sem, phr, intent, rev, negdrop, flagmis = [], [], [], [], [], [], []
        flip_hits = flip_tot = crit_hits = crit_tot = 0
        hdr_exact = hdr_crc = sync = 0
        changed = 0
        for pi, (e, pre) in enumerate(zip(entries, sys_["pre"])):
            toks, ids = pre["tokens"], pre["ids"]
            payload = make_header_payload(
                pi % 64, (pi * 5) % 32, pi % 2, pre["flags"])
            tx = build_hybrid_tx(cb, ids, payload)
            rx = tx + sigma * (rng.normal(size=tx.size) + 1j * rng.normal(size=tx.size))
            synced, _rho = detect_sync(rx)
            ph = estimate_phase_from_preamble(rx)
            z = rx * np.exp(-1j * ph)
            h = header_decode_symbols(z[PREAMBLE_LEN:PREAMBLE_LEN + HEADER_SYMBOLS])
            header_exact = bool(h["crc_ok"] and np.array_equal(h["payload_bits"], payload))
            hdr_crc += int(h["crc_ok"])
            hdr_exact += int(header_exact)
            sync += int(synced)
            flags_rx = bits_to_int(h["payload_bits"][12:16]) if h["crc_ok"] else None
            payload_rx = z[PREAMBLE_LEN + HEADER_SYMBOLS:]
            y_real = np.empty((len(ids), 8), dtype=np.float64)
            y_real[:, 0::2] = payload_rx.reshape(-1, 4).real
            y_real[:, 1::2] = payload_rx.reshape(-1, 4).imag
            if guard and flags_rx is not None:
                g = guarded_decode_phrase(
                    y_real, cb, lm, sigma, expected_flags=flags_rx,
                    vocab=vocab, classes=classes, neg_markers=neg,
                    lm_weight=LAMBDA, beam_width=16, top_k=TOPK, mode="hard")
                dec = g["decoded"]
                changed += int(g.get("guard_changed", False))
            else:
                dec = soft_beam_decode_phrase(
                    y_real, cb, lm, sigma, lm_weight=LAMBDA,
                    beam_width=BEAM, top_k=TOPK)
            dec = np.asarray(dec, dtype=np.int64)
            exact.append(float(np.mean(dec == ids)))
            sem.append(float(np.mean(np.sum(vocab.matrix[ids] * vocab.matrix[dec], axis=1))))
            om = vocab.matrix[ids].mean(axis=0)
            dm = vocab.matrix[dec].mean(axis=0)
            phr.append(float((om / max(np.linalg.norm(om), 1e-12))
                             @ (dm / max(np.linalg.norm(dm), 1e-12))))
            if e["category"] != "GENERAL":
                pred, _ = classify_word_ids(dec, vocab, names, centroids)
                intent.append(float(pred == e["category"]))
            f, b = antonym_flip_counts(ids, dec, vocab, amap, signs)
            flip_hits += f; flip_tot += b
            hh, tt = crit_preservation(dec, toks, classes, vocab)
            crit_hits += hh; crit_tot += tt
            dec_words = [vocab.words[int(i)] for i in dec]
            flagmis.append(float(flags_from_tokens(dec_words, classes, neg) != pre["flags"]))
            if e["has_multiword_negation"]:
                exp_neg = any(w in neg for w in toks)
                if exp_neg:
                    got_neg = any(w in neg for w in dec_words)
                    negdrop.append(float(not got_neg))
        return {
            "sync_detection_rate": sync / len(entries),
            "header_crc_pass_rate": hdr_crc / len(entries),
            "header_exact_rate": hdr_exact / len(entries),
            "intent_accuracy": float(np.mean(intent)),
            "semantic_cosine": float(np.mean(sem)),
            "phrase_cosine": float(np.mean(phr)),
            "exact_slot_recall": float(np.mean(exact)),
            "antonym_flip_rate": flip_hits / max(1, flip_tot),
            "critical_polarity_reversal_rate": 1.0 - crit_hits / max(1, crit_tot),
            "multiword_negation_drop_rate": float(np.mean(negdrop)) if negdrop else 0.0,
            "flag_mismatch_rate": float(np.mean(flagmis)),
            "guard_changed_fraction": changed / len(entries),
        }

    results = {}
    for snr in SNRS:
        results[key(snr)] = {}
        for name in ("base_hybrid", "aug_hybrid"):
            results[key(snr)][name] = {"guard_off": run_system(name, snr, guard=False),
                                       "guard_on": run_system(name, snr, guard=True)}
        print("snr", snr, results[key(snr)], flush=True)

    out = {
        "stress_summary": stress_summary(),
        "avg_words": avg_L,
        "avg_frame_symbols": PREAMBLE_LEN + HEADER_SYMBOLS + 4 * avg_L,
        "header_payload_bits": HEADER_PAYLOAD_BITS,
        "results": results,
        "runtime_s": time.time() - t0,
    }
    (OUT / "integration.json").write_text(json.dumps(out, indent=2))

    # Plot 6 dB guard comparison
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    systems_list = ["base_hybrid", "aug_hybrid"]
    x = np.arange(len(systems_list)); w = 0.36
    for j, guard in enumerate(("guard_off", "guard_on")):
        axes[0].bar(x + (j - 0.5) * w,
                    [100 * results["6"][s][guard]["critical_polarity_reversal_rate"]
                     for s in systems_list], width=w, label=guard)
        axes[1].bar(x + (j - 0.5) * w,
                    [100 * results["6"][s][guard]["multiword_negation_drop_rate"]
                     for s in systems_list], width=w, label=guard)
    for ax, title in zip(axes, ("Critical polarity reversal", "Negation drop")):
        ax.set_xticks(x); ax.set_xticklabels(systems_list)
        ax.set_ylabel("Rate at 6 dB (%)"); ax.set_title(title)
        ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "integration_polarity_guard.png", dpi=150)
    plt.close(fig)

    lines = ["## Follow-up Integration — Sprint-2 vocabulary + hybrid frame + polarity guard", ""]
    lines.append(f"- Evaluated on all **{len(entries)}** stress phrases (padded to shared "
                 f"word length per phrase; average {avg_L:.2f} words, "
                 f"{PREAMBLE_LEN+HEADER_SYMBOLS+4*avg_L:.1f} frame symbols).")
    lines.append(f"- Header carries 16 payload bits (12 node/sector/status + 4 guard bits) "
                 f"+ 4-bit CRC; guard bits encode negation/positive/negative/hazard presence.")
    lines.append("")
    lines.append("### 6 dB guard ablation (base vs augmented hybrid)")
    rows = []
    for s in systems_list:
        for guard in ("guard_off", "guard_on"):
            r = results["6"][s][guard]
            rows.append([
                s, guard,
                f"{100*r['header_exact_rate']:.1f}%",
                f"{100*r['intent_accuracy']:.1f}%",
                f"{r['phrase_cosine']:.3f}",
                f"{100*r['exact_slot_recall']:.1f}%",
                f"{100*r['critical_polarity_reversal_rate']:.1f}%",
                f"{100*r['multiword_negation_drop_rate']:.1f}%",
                f"{100*r['flag_mismatch_rate']:.1f}%",
            ])
    lines.append(markdown_table(
        ["System", "Guard", "Header exact", "Intent", "Phrase cos",
         "Exact slot", "Polarity rev.", "Negation drop", "Flag mismatch"], rows))
    lines.append("")
    lines.append("### Full stress-set hybrid sweep (guard on, intent / phrase cos / exact / polarity rev.)")
    rows = []
    for snr in SNRS:
        for s in systems_list:
            r = results[key(snr)][s]["guard_on"]
            rows.append([
                f"{snr:.0f} dB", s,
                f"{100*r['intent_accuracy']:.1f}%",
                f"{r['phrase_cosine']:.3f}",
                f"{100*r['exact_slot_recall']:.1f}%",
                f"{100*r['critical_polarity_reversal_rate']:.1f}%",
                f"{100*r['multiword_negation_drop_rate']:.1f}%",
            ])
    lines.append(markdown_table(
        ["SNR", "System", "Intent", "Phrase cos", "Exact slot",
         "Polarity rev.", "Negation drop"], rows))
    lines.append("")
    (OUT / "integration.md").write_text("\n".join(lines))
    print(f"[integration] done in {out['runtime_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
