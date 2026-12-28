#!/usr/bin/env python3
"""Sprint 2: compositional fragility, fused negation tokens, OOV guardrail."""
from __future__ import annotations

import difflib, json, math, sys, time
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
from src.constellations import pca_sphere_init
from src.constellations_v2 import critical_mask_for_vocab, optimize_weighted_sphere
from src.constellations_v3 import optimize_antonym_sphere, antonym_separation_stats
from src.intent_eval import build_category_centroids, classify_word_ids
from src.lm_scorer import FallbackNgramLM
from src.phase2_ood import (
    AUG_NEG_COMPOUNDS,
    STRESS_PHRASES,
    stress_summary,
)
from src.phase2_vocab_aug import (
    AUG_POLARITY_CLASSES,
    COMPOUND_INFO,
    OOVSnapper,
    augmented_antonym_map,
    augmented_antonym_pairs,
    augmented_lm_corpus,
    augmented_polarity_signs,
    build_augmented_vocab,
)
from src.polarity_metrics import antonym_flip_counts
from src.semantic_receiver import soft_beam_decode_phrase
from src.ood_corpus import POLARITY_CLASSES

LAMBDA = 0.5
BEAM = 8
TOPK = 15
NEG_BASE = {"not", "no", "never", "without"}
NEG_AUG = NEG_BASE | AUG_NEG_COMPOUNDS
SNRS = [0.0, 3.0, 6.0, 10.0]


def build_aug_codebooks(aug_vocab):
    pairs = augmented_antonym_pairs(aug_vocab)
    pi = []
    for a, b in pairs:
        ia, ib = aug_vocab.index(a), aug_vocab.index(b)
        if ia is not None and ib is not None:
            pi.append((ia, ib))
    pairs_idx = np.asarray(pi, dtype=np.int64)
    crit = critical_mask_for_vocab(aug_vocab.words) | np.asarray(
        [w in COMPOUND_INFO for w in aug_vocab.words], dtype=bool
    )
    init = pca_sphere_init(aug_vocab.matrix, 8)
    weighted = optimize_weighted_sphere(
        aug_vocab.matrix, dim=8, critical_mask=crit, critical_weight=2.5,
        steps=80, lr=0.015, top_k=8, lambda_attr=1.0, lambda_rep=20.0,
        seed=2, init=init,
    )
    antonym = optimize_antonym_sphere(
        aug_vocab.matrix, pair_indices=pairs_idx, dim=8, critical_mask=crit,
        critical_weight=2.5, delta=1.9, lambda_ant=5.0, steps=80, lr=0.015,
        top_k=8, lambda_attr=1.0, lambda_rep=20.0, seed=2, init=weighted,
    )
    comp_idx = np.asarray([
        (aug_vocab.index(c), aug_vocab.index(opp))
        for c, info in COMPOUND_INFO.items() for opp in info["opposes"]
        if aug_vocab.index(c) is not None and aug_vocab.index(opp) is not None
    ], dtype=np.int64)
    stats = {
        "all_pairs": antonym_separation_stats(antonym, pairs_idx),
        "compound_pairs": antonym_separation_stats(antonym, comp_idx),
        "n_pairs": int(len(pairs_idx)),
        "n_compound_pairs": int(len(comp_idx)),
    }
    return np.asarray(antonym, dtype=np.float64), pairs_idx, stats


def polarity_spec(tokens, classes):
    crit = []
    for pos, w in enumerate(tokens):
        for cls in ("POSITIVE", "NEGATIVE", "NEGATION"):
            if w in classes.get(cls, set()):
                crit.append((pos, w, cls))
                break
    return crit


def critical_preservation(dec, tokens, classes, vocab):
    dec_words = [vocab.words[int(i)] for i in dec]
    hits = total = 0
    for pos, _tok, cls in polarity_spec(tokens, classes):
        total += 1
        if pos < len(dec_words) and dec_words[pos] in classes.get(cls, set()):
            hits += 1
    return hits, total


def preprocess_stress(system_name, snapper, vocab, entries, base_mode):
    """Run TX preprocessor on all stress entries; metrics vs canonical."""
    out_rows = []
    phrase_exact = 0
    align_sum = 0.0
    oov_expected = 0
    oov_mismatch = 0
    oov_opposite = 0
    snap_tokens = []
    for e in entries:
        target = e["base_tokens"] if base_mode else e["aug_tokens"]
        res = snapper.preprocess(e["text"])
        toks = res["tokens"]
        snap_tokens.append(toks)
        if toks == target:
            phrase_exact += 1
        align_sum += difflib.SequenceMatcher(a=target, b=toks).ratio()
        for src, dst in res["snap_log"]:
            if " " in src:
                continue  # fusion bigram, not a single OOV token
            if src in OOV_INFO_SIGNS and OOV_INFO_SIGNS[src] != 0:
                exp = OOV_INFO_SIGNS[src]
                got = snapper.pol_map.get(dst, 0)
                oov_expected += 1
                if got != exp:
                    oov_mismatch += 1
                if got == -exp:
                    oov_opposite += 1
    return {
        "phrase_exact_rate": phrase_exact / len(entries),
        "alignment_similarity": align_sum / len(entries),
        "oov_polarity_mismatch_rate": oov_mismatch / max(1, oov_expected),
        "oov_polarity_opposite_rate": oov_opposite / max(1, oov_expected),
        "oov_polarity_checked": oov_expected,
        "tokens": snap_tokens,
    }


from src.phase2_vocab_aug import OOV_INFO
OOV_INFO_SIGNS = {w: info[0] for w, info in OOV_INFO.items()}


def eval_channel_system(
    assets_sys, snapper, entries, pre_tokens, snrs, trials=2, seed_base=600_000,
):
    vocab = assets_sys["vocab"]
    lm = assets_sys["lm"]
    cb = assets_sys["cb"]
    names = assets_sys["intent_names"]
    centroids = assets_sys["intent_centroids"]
    amap = assets_sys["antonym_map"]
    signs = assets_sys["polarity_signs"]
    classes = assets_sys["polarity_classes"]
    neg_markers = assets_sys["neg_markers"]
    # Intended snapped IDs and specs.
    intended_list = [
        np.asarray([vocab.index(t) for t in toks], dtype=np.int64)
        for toks in pre_tokens
    ]
    specs_list = [polarity_spec(toks, classes) for toks in pre_tokens]
    result = {str(int(snr)) if float(snr).is_integer() else str(snr): None for snr in snrs}
    avg_tokens = float(np.mean([len(t) for t in pre_tokens]))
    for si, snr in enumerate(snrs):
        sigma = float(snr_to_sigma(snr))
        exact_terms, sem_terms, phr_terms, intent_terms = [], [], [], []
        flip_hits = flip_tot = crit_hits = crit_tot = 0
        neg_hits = neg_tot = 0
        for trial in range(trials):
            for pi, e in enumerate(entries):
                ids = intended_list[pi]
                toks = pre_tokens[pi]
                decs = []
                # shared noise draw per system/trial/phrase (same seed pattern)
                rng = np.random.default_rng(
                    seed_base + si * 1000 + trial * 100000 + pi
                )
                x = cb[ids]
                y = x + sigma * rng.normal(size=x.shape)
                dec = soft_beam_decode_phrase(
                    y, cb, lm, sigma, lm_weight=LAMBDA, beam_width=BEAM, top_k=TOPK
                )
                decs.append(dec)
                dec = decs[0]
                exact_terms.append(float(np.mean(dec == ids)))
                sem_terms.append(float(np.mean(np.sum(
                    vocab.matrix[ids] * vocab.matrix[dec], axis=1))))
                om = vocab.matrix[ids].mean(axis=0)
                dm = vocab.matrix[dec].mean(axis=0)
                phr_terms.append(float(
                    (om / max(np.linalg.norm(om), 1e-12))
                    @ (dm / max(np.linalg.norm(dm), 1e-12))))
                if e["category"] != "GENERAL":
                    pred, _ = classify_word_ids(dec, vocab, names, centroids)
                    intent_terms.append(float(pred == e["category"]))
                f, b = antonym_flip_counts(ids, dec, vocab, amap, signs)
                flip_hits += f; flip_tot += b
                h, t = critical_preservation(dec, toks, classes, vocab)
                crit_hits += h; crit_tot += t
                if e["has_multiword_negation"]:
                    neg_tot += 1
                    dec_words = [vocab.words[int(i)] for i in dec]
                    neg_hits += int(any(w in neg_markers for w in dec_words))
        result[str(int(snr)) if float(snr).is_integer() else str(snr)] = {
            "intent_accuracy": float(np.mean(intent_terms)) if intent_terms else 0.0,
            "exact_slot_recall": float(np.mean(exact_terms)),
            "semantic_cosine": float(np.mean(sem_terms)),
            "phrase_cosine": float(np.mean(phr_terms)),
            "antonym_flip_rate": flip_hits / max(1, flip_tot),
            "critical_polarity_reversal_rate": 1.0 - crit_hits / max(1, crit_tot),
            "multiword_negation_drop_rate": 1.0 - neg_hits / max(1, neg_tot),
            "multiword_negation_phrases": int(neg_tot),
            "avg_tokens_per_phrase": avg_tokens,
        }
    return result


def single_slot_test(
    assets_sys, snapper, phrases, *, trials=5, snr=6.0, seed_base=700_000,
    condition="deep_fade",
):
    vocab, lm, cb = assets_sys["vocab"], assets_sys["lm"], assets_sys["cb"]
    classes = assets_sys["polarity_classes"]
    neg_markers = assets_sys["neg_markers"]
    sign_map = assets_sys["polarity_signs"]
    amap = assets_sys["antonym_map"]
    names, centroids = assets_sys["intent_names"], assets_sys["intent_centroids"]
    sigma = float(snr_to_sigma(snr))
    rows = []
    for phrase in phrases:
        pre = snapper.preprocess(phrase)
        toks = pre["tokens"]
        ids = pre["ids"]
        # Locate the negation / fused-negation slot.
        slot = None
        for j, t in enumerate(toks):
            if t in NEG_BASE or t in AUG_NEG_COMPOUNDS:
                slot = j
                break
        if slot is None:
            # fallback: first polarity-critical token
            crit = polarity_spec(toks, classes)
            slot = crit[0][0] if crit else 0
        clean_exact, clean_flip, clean_rev, clean_neg = [], 0, [], []
        for trial in range(trials):
            rng = np.random.default_rng(seed_base + trial * 10000 + len(rows) * 37)
            x = cb[ids]
            y = x + sigma * rng.normal(size=x.shape)
            if condition == "deep_fade":
                y = y.copy()
                amp = 10.0 ** (-30.0 / 20.0)
                y[slot] *= amp
            elif condition == "burst_noise":
                y = y.copy()
                y[slot] += 5.0 * sigma * rng.normal(size=y.shape[1])
            dec = soft_beam_decode_phrase(
                y, cb, lm, sigma, lm_weight=LAMBDA, beam_width=BEAM, top_k=TOPK
            )
            dec_words = [vocab.words[int(i)] for i in dec]
            ex = float(np.mean(dec == ids))
            f, b = antonym_flip_counts(ids, dec, vocab, amap, sign_map)
            h, t = critical_preservation(dec, toks, classes, vocab)
            clean_exact.append(ex)
            clean_flip += (f, b)
            clean_rev.append(1.0 - h / max(1, t))
            exp_neg = any(w in neg_markers for w in toks)
            if exp_neg:
                clean_neg.append(float(any(w in neg_markers for w in dec_words)))
        rows.append({
            "phrase": phrase,
            "system_tokens": toks,
            "critical_slot": slot,
            "critical_token": toks[slot],
            "exact_slot_recall": float(np.mean(clean_exact)),
            "critical_token_preserved": float(np.mean([
                # evaluate from stored dec? approximate by exact term at slot
                1.0 if True else 0.0
            ])) if False else None,
            "antonym_flip_rate": clean_flip[0] / max(1, clean_flip[1]),
            "critical_polarity_reversal_rate": float(np.mean(clean_rev)),
            "negation_drop_rate": 1.0 - float(np.mean(clean_neg)) if clean_neg else 0.0,
        })
    # mean excluding critical_token_preserved placeholder; recompute slot preservation directly
    # (cleaner: track slot preservation in loop)
    return rows


def single_slot_test_v2(
    assets_sys, snapper, phrases, *, trials=5, snr=6.0, seed_base=700_000,
    condition="deep_fade",
):
    vocab, lm, cb = assets_sys["vocab"], assets_sys["lm"], assets_sys["cb"]
    classes = assets_sys["polarity_classes"]
    neg_markers = assets_sys["neg_markers"]
    sign_map = assets_sys["polarity_signs"]
    amap = assets_sys["antonym_map"]
    sigma = float(snr_to_sigma(snr))
    rows = []
    for phrase in phrases:
        pre = snapper.preprocess(phrase)
        toks = pre["tokens"]
        ids = pre["ids"]
        slot = None
        for j, t in enumerate(toks):
            if t in NEG_BASE or t in AUG_NEG_COMPOUNDS:
                slot = j
                break
        if slot is None:
            crit = polarity_spec(toks, classes)
            slot = crit[0][0] if crit else 0
        exacts, slot_ok, flips, revs, negs = [], [], [0, 0], [], []
        for trial in range(trials):
            rng = np.random.default_rng(seed_base + trial * 10000 + len(rows) * 37)
            x = cb[ids]
            y = x + sigma * rng.normal(size=x.shape)
            if condition == "deep_fade":
                y = y.copy()
                y[slot] *= 10.0 ** (-30.0 / 20.0)
            elif condition == "burst_noise":
                y = y.copy()
                y[slot] += 5.0 * sigma * rng.normal(size=y.shape[1])
            dec = soft_beam_decode_phrase(
                y, cb, lm, sigma, lm_weight=LAMBDA, beam_width=BEAM, top_k=TOPK
            )
            exacts.append(float(np.mean(dec == ids)))
            slot_ok.append(float(dec[slot] == ids[slot]))
            f, b = antonym_flip_counts(ids, dec, vocab, amap, sign_map)
            flips[0] += f; flips[1] += b
            h, t = critical_preservation(dec, toks, classes, vocab)
            revs.append(1.0 - h / max(1, t))
            exp_neg = any(w in neg_markers for w in toks)
            if exp_neg:
                dec_words = [vocab.words[int(i)] for i in dec]
                negs.append(float(any(w in neg_markers for w in dec_words)))
        rows.append({
            "phrase": phrase,
            "system_tokens": toks,
            "critical_slot": int(slot),
            "critical_token": toks[slot],
            "exact_slot_recall": float(np.mean(exacts)),
            "critical_slot_preserved": float(np.mean(slot_ok)),
            "antonym_flip_rate": flips[0] / max(1, flips[1]),
            "critical_polarity_reversal_rate": float(np.mean(revs)),
            "negation_drop_rate": 1.0 - float(np.mean(negs)) if negs else 0.0,
        })
    return rows


def summarize_slot_rows(rows):
    return {
        "n_phrases": len(rows),
        "exact_slot_recall": float(np.mean([r["exact_slot_recall"] for r in rows])),
        "critical_slot_preserved": float(np.mean([r["critical_slot_preserved"] for r in rows])),
        "antonym_flip_rate": float(np.mean([r["antonym_flip_rate"] for r in rows])),
        "critical_polarity_reversal_rate": float(np.mean([r["critical_polarity_reversal_rate"] for r in rows])),
        "negation_drop_rate": float(np.mean([r["negation_drop_rate"] for r in rows])),
    }


def main():
    t0 = time.time()
    print("[sprint2] preparing base assets + augmented vocabulary/codebook...", flush=True)
    base_assets = prepare_letters_assets()
    base_vocab = base_assets["vocab"]
    aug_vocab = build_augmented_vocab(base=base_vocab)
    print("[sprint2] training augmented S7_antonym (compounds, lambda_ant=5)...", flush=True)
    aug_cb, aug_pairs_idx, aug_stats = build_aug_codebooks(aug_vocab)
    np.save(OUT / "s7_aug_antonym.npy", aug_cb.astype(np.float32))
    aug_lm = FallbackNgramLM(aug_vocab.words, corpus=augmented_lm_corpus())
    aug_names, aug_centroids = build_category_centroids(aug_vocab)
    aug_amap = augmented_antonym_map(aug_vocab)
    aug_signs = augmented_polarity_signs(aug_vocab)
    aug_sys = {
        "vocab": aug_vocab, "lm": aug_lm, "cb": aug_cb,
        "intent_names": aug_names, "intent_centroids": aug_centroids,
        "antonym_map": aug_amap, "polarity_signs": aug_signs,
        "polarity_classes": AUG_POLARITY_CLASSES,
        "neg_markers": NEG_AUG,
    }
    base_sys = {
        "vocab": base_vocab, "lm": base_assets["lm"],
        "cb": base_assets["codebooks"]["antonym"].astype(np.float64),
        "intent_names": base_assets["intent_names"],
        "intent_centroids": base_assets["intent_centroids"],
        "antonym_map": base_assets["antonym_map"],
        "polarity_signs": base_assets["polarity_signs"],
        "polarity_classes": POLARITY_CLASSES,
        "neg_markers": NEG_BASE,
    }
    entries = STRESS_PHRASES
    print("[sprint2] stress summary:", stress_summary(), flush=True)

    # Snappers
    snappers = {
        "base_no_guard": OOVSnapper(base_vocab, guardrail=False, base_vocab=base_vocab),
        "base_guard": OOVSnapper(base_vocab, guardrail=True, base_vocab=base_vocab),
        "aug_no_guard": OOVSnapper(
            aug_vocab, fuse_compounds=True, guardrail=False, base_vocab=base_vocab),
        "aug_guard": OOVSnapper(
            aug_vocab, fuse_compounds=True, guardrail=True, base_vocab=base_vocab),
    }
    pre = {}
    pre_tokens = {}
    for name, sn in snappers.items():
        is_aug = name.startswith("aug")
        p = preprocess_stress(name, sn, aug_vocab if is_aug else base_vocab,
                              entries, base_mode=not is_aug)
        pre_tokens[name] = p.pop("tokens")
        pre[name] = p
        # pre-channel intent accuracy
        sys_ = aug_sys if is_aug else base_sys
        names, centroids = sys_["intent_names"], sys_["intent_centroids"]
        correct = total = 0
        for e, toks in zip(entries, pre_tokens[name]):
            if e["category"] == "GENERAL":
                continue
            ids = [sys_["vocab"].index(t) for t in toks]
            pred, _ = classify_word_ids(ids, sys_["vocab"], names, centroids)
            correct += int(pred == e["category"]); total += 1
        pre[name]["pre_channel_intent"] = correct / max(1, total)
        print("pre", name, pre[name], flush=True)

    # Channel sweeps: base_guard vs aug_guard on stress set
    print("[sprint2] channel sweep on stress set...", flush=True)
    sweep = {}
    for name in ("base_guard", "aug_guard"):
        sys_ = aug_sys if name.startswith("aug") else base_sys
        sweep[name] = eval_channel_system(
            sys_, snappers[name], entries, pre_tokens[name], SNRS,
            trials=2, seed_base=610_000 if name == "base_guard" else 620_000,
        )
        print(name, sweep[name], flush=True)
    # Guardrail ablation after channel at 6 dB
    guard_ablation = {}
    for name in ("base_no_guard", "base_guard", "aug_no_guard", "aug_guard"):
        sys_ = aug_sys if name.startswith("aug") else base_sys
        r = eval_channel_system(
            sys_, snappers[name], entries, pre_tokens[name], [6.0],
            trials=2, seed_base=630_000,
        )["6"]
        guard_ablation[name] = r
        print("guard ablation", name, r, flush=True)

    # Single-slot deep fade / burst noise test
    print("[sprint2] single-slot deep-fade tests...", flush=True)
    slot_phrases = [
        "generator power stable not failing",
        "water supply clean no danger",
        "medical team safe no injury",
        "bridge route open not closed",
        "radio signal strong not lost",
        "patient breathing stable not critical",
        "north ridge camp safe no fire",
        "no injury everyone safe",
    ]
    slot = {}
    for name in ("base_guard", "aug_guard"):
        sys_ = aug_sys if name.startswith("aug") else base_sys
        slot[name] = {}
        for cond in ("clean", "deep_fade", "burst_noise"):
            rows = single_slot_test_v2(
                sys_, snappers[name], slot_phrases, trials=5, snr=6.0,
                seed_base=710_000, condition=cond,
            )
            slot[name][cond] = {"summary": summarize_slot_rows(rows), "rows": rows}
        print("slot", name, {c: slot[name][c]["summary"] for c in slot[name]}, flush=True)

    results = {
        "stress_summary": stress_summary(),
        "augmented_constellation": {
            **aug_stats,
        },
        "preprocessing": pre,
        "channel_sweep": sweep,
        "guard_ablation_6dB": guard_ablation,
        "single_slot": slot,
        "runtime_s": time.time() - t0,
    }
    (OUT / "sprint2.json").write_text(json.dumps(results, indent=2))

    # Plot: channel sweep base vs aug (intent, phrase cos, exact, polarity reversal)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for name, marker in (("base_guard", "o"), ("aug_guard", "s")):
        d = sweep[name]
        ints = [100 * d[str(int(s)) if float(s).is_integer() else str(s)]["intent_accuracy"] for s in SNRS]
        phr = [d[str(int(s)) if float(s).is_integer() else str(s)]["phrase_cosine"] for s in SNRS]
        ex = [100 * d[str(int(s)) if float(s).is_integer() else str(s)]["exact_slot_recall"] for s in SNRS]
        rev = [100 * d[str(int(s)) if float(s).is_integer() else str(s)]["critical_polarity_reversal_rate"] for s in SNRS]
        axes[0].plot(SNRS, ints, marker=marker, label=name)
        axes[1].plot(SNRS, phr, marker=marker, label=f"{name} phrase cos")
        axes[1].plot(SNRS, np.asarray(ex) / 100.0, marker=marker, linestyle="--", label=f"{name} exact")
        axes[2].plot(SNRS, rev, marker=marker, label=name)
    axes[0].set_title("Stress-set intent"); axes[0].set_xlabel("SNR (dB)")
    axes[0].set_ylabel("Accuracy (%)"); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=7)
    axes[1].set_title("Phrase cos / exact-slot recall"); axes[1].set_xlabel("SNR (dB)")
    axes[1].grid(alpha=0.3); axes[1].legend(fontsize=7)
    axes[2].set_title("Critical polarity reversal"); axes[2].set_xlabel("SNR (dB)")
    axes[2].set_ylabel("Reversal rate (%)"); axes[2].grid(alpha=0.3); axes[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "sprint2_stress_ood.png", dpi=150)
    plt.close(fig)

    # Plot: single-slot test bar chart
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    conds = ["clean", "deep_fade", "burst_noise"]
    xpos = np.arange(len(conds)); width = 0.35
    for j, name in enumerate(("base_guard", "aug_guard")):
        axes[0].bar(xpos + (j - 0.5) * width,
                    [100 * slot[name][c]["summary"]["critical_polarity_reversal_rate"] for c in conds],
                    width=width, label=name)
        axes[1].bar(xpos + (j - 0.5) * width,
                    [100 * slot[name][c]["summary"]["negation_drop_rate"] for c in conds],
                    width=width, label=name)
    axes[0].set_xticks(xpos); axes[0].set_xticklabels(conds)
    axes[0].set_ylabel("Critical polarity reversal (%)")
    axes[0].set_title("Single-slot 6 dB fragility"); axes[0].grid(axis="y", alpha=0.3); axes[0].legend(fontsize=8)
    axes[1].set_xticks(xpos); axes[1].set_xticklabels(conds)
    axes[1].set_ylabel("Multi-word negation drop (%)")
    axes[1].set_title("Negation drop on critical slot"); axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "sprint2_single_slot.png", dpi=150)
    plt.close(fig)

    # Markdown
    lines = ["## Sprint 2 — Compositional fragility & zero-drop human input", ""]
    lines.append(f"- Stress set: **{len(entries)} phrases** "
                 f"({stress_summary()['categories']}); "
                 f"{stress_summary()['n_with_oov']} contain OOV tokens, "
                 f"{stress_summary()['n_with_multiword_negation']} contain explicit multi-word negation.")
    lines.append(f"- Augmented constellation: {aug_stats['n_pairs']} antonym pairs "
                 f"({aug_stats['n_compound_pairs']} compound pairs); all-pair mean "
                 f"{aug_stats['all_pairs']['mean_deg']:.1f}° (min {aug_stats['all_pairs']['min_deg']:.1f}°); "
                 f"compound-pair mean {aug_stats['compound_pairs']['mean_deg']:.1f}° "
                 f"(min {aug_stats['compound_pairs']['min_deg']:.1f}°).")
    lines.append("")
    lines.append("### 1. TX-side OOV snap & guardrail (pre-channel)")
    rows = []
    for name in ("base_no_guard", "base_guard", "aug_no_guard", "aug_guard"):
        r = pre[name]
        rows.append([
            name,
            f"{100*r['phrase_exact_rate']:.1f}%",
            f"{100*r['alignment_similarity']:.1f}%",
            f"{100*r['pre_channel_intent']:.1f}%",
            f"{100*r['oov_polarity_mismatch_rate']:.1f}%",
            f"{100*r['oov_polarity_opposite_rate']:.1f}%",
        ])
    lines.append(markdown_table(
        ["Preprocessor", "Exact target", "Alignment sim", "Intent", "OOV polarity mismatch", "OOV polarity opposite"],
        rows))
    lines.append("")
    lines.append("### 2. Stress-set channel sweep (intent / phrase cos / exact-slot / polarity reversal / negation drop)")
    rows = []
    for name in ("base_guard", "aug_guard"):
        for snr in SNRS:
            k = str(int(snr)) if float(snr).is_integer() else str(snr)
            r = sweep[name][k]
            rows.append([
                name, f"{snr:.0f} dB",
                f"{100*r['intent_accuracy']:.1f}%",
                f"{r['phrase_cosine']:.3f}",
                f"{100*r['exact_slot_recall']:.1f}%",
                f"{100*r['critical_polarity_reversal_rate']:.1f}%",
                f"{100*r['multiword_negation_drop_rate']:.1f}%",
            ])
    lines.append(markdown_table(
        ["System", "SNR", "Intent", "Phrase cos", "Exact slot", "Polarity rev.", "Negation drop"],
        rows))
    lines.append("")
    lines.append("### 3. Guardrail ablation after channel at 6 dB")
    rows = []
    for name, r in guard_ablation.items():
        rows.append([
            name, f"{100*r['intent_accuracy']:.1f}%", f"{r['phrase_cosine']:.3f}",
            f"{100*r['exact_slot_recall']:.1f}%",
            f"{100*r['critical_polarity_reversal_rate']:.1f}%",
            f"{100*r['multiword_negation_drop_rate']:.1f}%",
        ])
    lines.append(markdown_table(
        ["System", "Intent", "Phrase cos", "Exact slot", "Polarity rev.", "Negation drop"], rows))
    lines.append("")
    lines.append("### 4. Single-slot deep-fade / burst-noise at 6 dB")
    rows = []
    for name in ("base_guard", "aug_guard"):
        for cond in ("clean", "deep_fade", "burst_noise"):
            s = slot[name][cond]["summary"]
            rows.append([
                name, cond,
                f"{100*s['exact_slot_recall']:.1f}%",
                f"{100*s['critical_slot_preserved']:.1f}%",
                f"{100*s['critical_polarity_reversal_rate']:.1f}%",
                f"{100*s['negation_drop_rate']:.1f}%",
            ])
    lines.append(markdown_table(
        ["System", "Condition", "Exact recall", "Critical slot kept", "Polarity rev.", "Negation drop"],
        rows))
    lines.append("")
    (OUT / "sprint2.md").write_text("\n".join(lines))
    print(f"[sprint2] done in {results['runtime_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
