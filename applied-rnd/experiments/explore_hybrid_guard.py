#!/usr/bin/env python3
"""Deep-dive: hybrid polarity-guard design beyond presence flags.

Compares guard payloads derived from intended tokens on the full 180-phrase
stress set at 6 and 10 dB:
  * presence4  : current 4 guard bits (neg, pos, negv, hazard)
  * pres3+scope: 4 bits replacing hazard with scope-aware polarity sign
  * checksum4  : 4-bit order-sensitive polarity checksum mod 16
  * presence4+scope5 / checksum5 : 5-bit hypothetical stronger header guards
Also quantifies scope/order residual errors among presence-matching paths.
"""
from __future__ import annotations

import json, sys, time
from pathlib import Path
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "experiments" / "phase2_artifacts"

from src.audio_assets import load_audio_assets
from src.channel_sim import snr_to_sigma
from src.common import markdown_table
from src.phase2_ood import STRESS_PHRASES, AUG_NEG_COMPOUNDS
from src.phase2_vocab_aug import (
    AUG_POLARITY_CLASSES, OOVSnapper, augmented_antonym_map,
    augmented_lm_corpus, augmented_polarity_signs, build_augmented_vocab,
)
from src.polarity_guard import (
    HAZARD_WORDS, beam_paths_from_candidates, flags_from_tokens,
)
from src.polarity_metrics import antonym_flip_counts
from src.semantic_receiver import channel_candidates_batch
from src.hybrid_frame import decode_hybrid_symbols, build_hybrid_tx, make_header_payload
from src.lm_scorer import FallbackNgramLM
from src.phase2_vocab_aug import COMPOUND_INFO

SIMPLE_NEG = {"not", "no", "never", "without"}
NEG = SIMPLE_NEG | AUG_NEG_COMPOUNDS


def token_class(w, classes):
    for cls in ("POSITIVE", "NEGATIVE", "NEGATION"):
        if w in classes.get(cls, set()):
            return cls
    return None


def scope_polarity(tokens, classes):
    pending = False
    total = 0
    for w in tokens:
        if w in SIMPLE_NEG:
            pending = True
            continue
        cls = token_class(w, classes)
        if cls in ("POSITIVE", "NEGATIVE"):
            sign = 1 if cls == "POSITIVE" else -1
            if pending:
                sign = -sign
            total += sign
            pending = False
    return total


def flags_presence(tokens):
    return flags_from_tokens(tokens, AUG_POLARITY_CLASSES, NEG)


def flags_pres3_scope(tokens):
    neg = any(w in NEG for w in tokens)
    pos = any(w in AUG_POLARITY_CLASSES["POSITIVE"] for w in tokens)
    negv = any(w in AUG_POLARITY_CLASSES["NEGATIVE"] for w in tokens)
    scope_pos = 1 if scope_polarity(tokens, AUG_POLARITY_CLASSES) > 0 else 0
    return (int(neg) << 3) | (int(pos) << 2) | (int(negv) << 1) | scope_pos


def flags_pres4_scope5(tokens):
    return (flags_presence(tokens) << 1) | (
        1 if scope_polarity(tokens, AUG_POLARITY_CLASSES) > 0 else 0)


def _polar_contrib(w, classes):
    cls = token_class(w, classes)
    if cls == "POSITIVE":
        return 1
    if cls == "NEGATIVE":
        return -1
    if cls == "NEGATION":
        return 2
    if w in NEG:
        return 1  # negated compound: order-sensitive hash still distinguishes
    return 0


def polarity_checksum(tokens, mod=16):
    val = 0
    for i, w in enumerate(tokens):
        c = _polar_contrib(w, AUG_POLARITY_CLASSES)
        if c:
            val += (i + 1) * c
    return int(val % mod)


def checksum4(tokens):
    return polarity_checksum(tokens, 16)


def checksum5(tokens):
    return polarity_checksum(tokens, 32)


def critical_preservation(dec_ids, tokens, vocab):
    dec_words = [vocab.words[int(i)] for i in dec_ids]
    hits = total = 0
    for pos, w in enumerate(tokens):
        for cls in ("POSITIVE", "NEGATIVE", "NEGATION"):
            if w in AUG_POLARITY_CLASSES.get(cls, set()):
                total += 1
                if pos < len(dec_words) and dec_words[pos] in AUG_POLARITY_CLASSES[cls]:
                    hits += 1
                break
    return hits, total


def mismatch_bits(a, b, bits):
    mask = (1 << bits) - 1
    return bin((int(a) ^ int(b)) & mask).count("1")


def select_path(paths, scores, expected, flag_fn, bits):
    if expected is None:
        return paths[0], 0
    mism = np.asarray([
        mismatch_bits(flag_fn([paths_vocab.words[int(i)] for i in seq]),
                      expected, bits)
        for seq in paths
    ], dtype=np.int64)
    order = np.lexsort((-scores, mism))
    best = int(order[0])
    return paths[best], int(mism[best])


paths_vocab = None


def main():
    global paths_vocab
    t0 = time.time()
    base, _, _, _ = load_audio_assets(need_lm=False, need_snapper=False)
    aug = build_augmented_vocab(base=base)
    paths_vocab = aug
    cb = np.load(OUT / "s7_aug_antonym.npy").astype(np.float64)
    lm = FallbackNgramLM(aug.words, corpus=augmented_lm_corpus())
    snap = OOVSnapper(aug, fuse_compounds=True, guardrail=True, base_vocab=base)
    amap = augmented_antonym_map(aug)
    signs = augmented_polarity_signs(aug)
    entries = STRESS_PHRASES
    prepared = []
    for e in entries:
        toks = snap.preprocess(e["text"])["tokens"]
        ids = np.asarray([aug.index(t) for t in toks], dtype=np.int64)
        prepared.append({
            "tokens": toks, "ids": ids, "category": e["category"],
            "has_neg": e["has_multiword_negation"],
        })

    guard_defs = {
        "presence4": (flags_presence, 4),
        "pres3_scope1": (flags_pres3_scope, 4),
        "checksum4": (checksum4, 4),
        "presence4_scope5": (flags_pres4_scope5, 5),
        "checksum5": (checksum5, 5),
    }
    SNRS = [6.0, 10.0]
    results = {}
    for snr in SNRS:
        sigma = float(snr_to_sigma(snr))
        rng = np.random.default_rng(1_010_000 + int(snr * 10))
        # Precompute candidate paths once per phrase for fair guard comparison.
        frame_paths = []
        for pre in prepared:
            ids = pre["ids"]
            y = cb[ids] + sigma * rng.normal(size=(len(ids), 8))
            cand_ids, cand_ll = channel_candidates_batch(
                y, cb, sigma, top_k=15)
            paths, scores = beam_paths_from_candidates(
                cand_ids, cand_ll, lm, lm_weight=2.0, beam_width=16)
            frame_paths.append((paths, scores))

        res = {}
        for gname, (flag_fn, bits) in guard_defs.items():
            exact, phr, rev, negdrop, flips = [], [], [], [], [0, 0]
            flag_mis = 0
            pres_match_rev = [0, 0]
            intended_flags = []
            for pre in prepared:
                intended_flags.append(flag_fn(pre["tokens"]))
            for pi, ((paths, scores), pre) in enumerate(zip(frame_paths, prepared)):
                want = intended_flags[pi]
                best, mism = select_path(paths, scores, want, flag_fn, bits)
                dec = np.asarray(best, dtype=np.int64)
                ids = pre["ids"]
                toks = pre["tokens"]
                exact.append(float(np.mean(dec == ids)))
                om = aug.matrix[ids].mean(axis=0)
                dm = aug.matrix[dec].mean(axis=0)
                phr.append(float((om / max(np.linalg.norm(om), 1e-12))
                                 @ (dm / max(np.linalg.norm(dm), 1e-12))))
                h, t = critical_preservation(dec, toks, aug)
                rev.append(1.0 - h / max(1, t))
                dec_words = [aug.words[int(i)] for i in dec]
                if pre["has_neg"] and any(w in NEG for w in toks):
                    negdrop.append(float(not any(w in NEG for w in dec_words)))
                f, b = antonym_flip_counts(ids, dec, aug, amap, signs)
                flips[0] += f; flips[1] += b
                dec_flags = flag_fn(dec_words)
                flag_mis += int(dec_flags != want)
                # among paths whose presence4 flags match intended, measure reversal
                if flags_presence(dec_words) == flags_presence(toks):
                    pres_match_rev[1] += 1
                    if rev[-1] > 0:
                        pres_match_rev[0] += 1
            res[gname] = {
                "intent": None,
                "exact_slot_recall": float(np.mean(exact)),
                "phrase_cosine": float(np.mean(phr)),
                "critical_polarity_reversal_rate": float(np.mean(rev)),
                "multiword_negation_drop_rate": float(np.mean(negdrop)) if negdrop else 0.0,
                "antonym_flip_rate": flips[0] / max(1, flips[1]),
                "guard_flag_mismatch_rate": flag_mis / len(prepared),
                "presence_match_but_reversal_fraction": (
                    pres_match_rev[0] / max(1, pres_match_rev[1])),
                "presence_match_fraction": pres_match_rev[1] / len(prepared),
            }
            print(snr, gname, {k: round(v, 3) if isinstance(v, float) else v
                               for k, v in res[gname].items()}, flush=True)
        results[str(int(snr))] = res

    # Beam width / guard presence4 ablation at 6 dB on subset? reuse frame paths
    # with different beam widths would require regenerating; do a quick subset.
    beam_res = {}
    sigma = float(snr_to_sigma(6.0))
    for bw in [8, 16, 32]:
        rng = np.random.default_rng(1_020_000)  # paired noise across beam widths
        exact, phr, rev, negdrop = [], [], [], []
        for pre in prepared[:90]:
            ids = pre["ids"]
            y = cb[ids] + sigma * rng.normal(size=(len(ids), 8))
            cand_ids, cand_ll = channel_candidates_batch(y, cb, sigma, top_k=15)
            paths, scores = beam_paths_from_candidates(
                cand_ids, cand_ll, lm, lm_weight=2.0, beam_width=bw)
            want = flags_presence(pre["tokens"])
            best, _ = select_path(paths, scores, want, flags_presence, 4)
            dec = np.asarray(best, dtype=np.int64)
            exact.append(float(np.mean(dec == ids)))
            om = aug.matrix[ids].mean(axis=0)
            dm = aug.matrix[dec].mean(axis=0)
            phr.append(float((om / max(np.linalg.norm(om), 1e-12))
                             @ (dm / max(np.linalg.norm(dm), 1e-12))))
            h, t = critical_preservation(dec, pre["tokens"], aug)
            rev.append(1.0 - h / max(1, t))
            dec_words = [aug.words[int(i)] for i in dec]
            if pre["has_neg"] and any(w in NEG for w in pre["tokens"]):
                negdrop.append(float(not any(w in NEG for w in dec_words)))
        beam_res[str(bw)] = {
            "exact_slot_recall": float(np.mean(exact)),
            "phrase_cosine": float(np.mean(phr)),
            "critical_polarity_reversal_rate": float(np.mean(rev)),
            "multiword_negation_drop_rate": float(np.mean(negdrop)) if negdrop else 0.0,
        }
        print("beam", bw, beam_res[str(bw)], flush=True)

    out = {
        "snrs_db": SNRS,
        "guard_results": results,
        "beam_ablation_6dB_first90": beam_res,
        "runtime_s": time.time() - t0,
    }
    (OUT / "hybrid_guard_deep.json").write_text(json.dumps(out, indent=2))

    lines = ["## Deep-dive — Hybrid polarity guard design", ""]
    lines.append("- Same 180-phrase stress set, augmented vocabulary, beam=16, "
                 "candidate paths computed once per phrase for paired guard comparison. "
                 "Guard bits are derived from intended tokens (oracle guard header) to "
                 "compare guard designs; received payload still AWGN noisy.")
    lines.append("")
    for snr in SNRS:
        lines.append(f"### {snr:.0f} dB guard design comparison")
        rows = []
        for gname, r in results[str(int(snr))].items():
            rows.append([
                gname,
                f"{r['critical_polarity_reversal_rate']*100:.1f}%",
                f"{r['multiword_negation_drop_rate']*100:.1f}%",
                f"{r['phrase_cosine']:.3f}",
                f"{r['exact_slot_recall']*100:.1f}%",
                f"{r['guard_flag_mismatch_rate']*100:.1f}%",
                f"{r['presence_match_but_reversal_fraction']*100:.1f}%",
                f"{r['presence_match_fraction']*100:.1f}%",
            ])
        lines.append(markdown_table(
            ["Guard", "Polarity rev.", "Negation drop", "Phrase cos",
             "Exact slot", "Guard flag mismatch", "Presence-match but reversal",
             "Presence match fraction"], rows))
        lines.append("")
    lines.append("### Beam width ablation at 6 dB (presence4 guard, first 90 phrases)")
    rows = []
    for bw, r in beam_res.items():
        rows.append([
            bw, f"{r['critical_polarity_reversal_rate']*100:.1f}%",
            f"{r['multiword_negation_drop_rate']*100:.1f}%",
            f"{r['phrase_cosine']:.3f}", f"{r['exact_slot_recall']*100:.1f}%",
        ])
    lines.append(markdown_table(
        ["Beam width", "Polarity rev.", "Negation drop", "Phrase cos", "Exact"], rows))
    lines.append("")
    (OUT / "hybrid_guard_deep.md").write_text("\n".join(lines))
    print(f"[guard-deep] done in {out['runtime_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
