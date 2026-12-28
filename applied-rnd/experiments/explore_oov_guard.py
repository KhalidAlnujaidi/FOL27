#!/usr/bin/env python3
"""Deep-dive: systematic OOV guardrail generalization benchmark."""
from __future__ import annotations

import json, sys, time
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "experiments" / "phase2_artifacts"

from src.audio_assets import load_audio_assets
from src.common import markdown_table, normalize_rows
from src.embeddings import _parse_glove_for_words, load_embeddings
from src.phase2_vocab_aug import (
    COMPOUND_INFO, EXTRA_NEGATIVE, EXTRA_POSITIVE, OOVSnapper,
    build_augmented_vocab, preload_oov_embeddings, _oov_embedding,
)
from src.ood_corpus import POLARITY_CLASSES
from src.phase2_vocab_aug import AUG_POLARITY_CLASSES
from src.common import CACHE_DIR


def main():
    t0 = time.time()
    print("[oov-guard] loading assets...", flush=True)
    base, base_cb, lm, _ = load_audio_assets(need_lm=False, need_snapper=False)
    aug = build_augmented_vocab(base=base)
    base_set = set(base.words)
    # Build vocabulary polarity signs (positive/negative only; negation not a sign here).
    pos = set(POLARITY_CLASSES["POSITIVE"]) | set(EXTRA_POSITIVE)
    neg = set(POLARITY_CLASSES["NEGATIVE"]) | set(EXTRA_NEGATIVE)
    signs = {}
    for w in base.words:
        if w in pos and w in neg:
            continue
        if w in pos:
            signs[w] = 1
        elif w in neg:
            signs[w] = -1
    # expand with augmented polarity compounds only for aug snapper test.
    # 1) Prefix-negation OOV set: un-/non-/in-/im-/dis- + positive/negative base word.
    from wordfreq import top_n_list, zipf_frequency
    prefixes = ["un", "non", "in", "im", "dis", "anti"]
    prefix_rows = []
    for stem, sgn in sorted(signs.items()):
        if len(stem) < 3:
            continue
        cands = [(pref + stem, pref) for pref in prefixes]
        if len(stem) >= 4:
            cands.append((stem + "less", stem + "less"))
        for w, affix in cands:
            if w in base_set or len(w) < 5:
                continue
            if zipf_frequency(w, "en") < 1.5:
                continue
            prefix_rows.append({"word": w, "stem": stem, "affix": affix,
                                "expected_sign": -sgn})
    # Deduplicate words, cap deterministic spread
    seen = {}
    for r in prefix_rows:
        seen.setdefault(r["word"], r)
    prefix_words = sorted(seen.values(), key=lambda r: r["word"])[:180]

    # 2) Synonym OOV set: common English words not in base with a clear GloVe
    # nearest polarity seed.  Expected polarity = seed polarity.
    cand_words = [
        w.lower() for w in top_n_list("en", 9000)
        if w.isalpha() and w.lower() not in base_set
    ]
    cand_words = list(dict.fromkeys(cand_words))[:7000]
    print(f"[oov-guard] building synonym set from {len(cand_words)} candidates...", flush=True)
    preload_weights = list(dict.fromkeys(
        [r["word"] for r in prefix_words] + cand_words))
    # Batch parse vectors once (same transformation as _oov_embedding).
    raw_store = load_embeddings(base.words)
    base_raw = normalize_rows(raw_store.matrix)
    mean_vec = base_raw.mean(axis=0)
    gz = CACHE_DIR / "glove-wiki-gigaword-50.gz"
    mat, found = _parse_glove_for_words(gz, preload_weights)
    found_set = set(found)
    vecs = {}
    for w, raw in zip(preload_weights, mat):
        if w not in found_set:
            continue
        v = np.asarray(raw, dtype=np.float32)
        if np.linalg.norm(v) <= 1e-9:
            continue
        v = v - mean_vec
        v = v / max(float(np.linalg.norm(v)), 1e-12)
        vecs[w] = v.astype(np.float32)
    # Populate snapper OOV cache from batch vectors.
    from src.phase2_vocab_aug import _OOV_EMB_CACHE
    _OOV_EMB_CACHE.update(vecs)

    # Find nearest base polarity seed for each OOV candidate.
    polar_words = [w for w in base.words if w in signs]
    polar_ids = np.asarray([base.index(w) for w in polar_words], dtype=np.int64)
    polar_signs = np.asarray([signs[w] for w in polar_words], dtype=np.int64)
    P = np.asarray(base.matrix[polar_ids], dtype=np.float32)
    syn_by_sign = {1: [], -1: []}
    for w in cand_words:
        if w not in vecs or w in base_set:
            continue
        if any(w.startswith(p) for p in prefixes) or w.endswith("less"):
            continue
        sims = P @ vecs[w]
        j = int(np.argmax(sims))
        if sims[j] >= 0.62:
            sgn = int(polar_signs[j])
            syn_by_sign[sgn].append({
                "word": w, "seed": polar_words[j],
                "seed_similarity": float(sims[j]),
                "expected_sign": sgn,
            })
    # top 60 per polarity, sorted by similarity then word
    syn_rows = []
    for sgn in (1, -1):
        arr = sorted(syn_by_sign[sgn],
                     key=lambda r: (-r["seed_similarity"], r["word"]))[:60]
        syn_rows.extend(arr)
    print(f"[oov-guard] prefix={len(prefix_words)} synonyms={len(syn_rows)} "
          f"(+{len([r for r in syn_rows if r['expected_sign']==1])}/-"
          f"{len([r for r in syn_rows if r['expected_sign']==-1])})", flush=True)

    snappers = {
        "base_no_guard": OOVSnapper(base, guardrail=False, base_vocab=base),
        "base_guard": OOVSnapper(base, guardrail=True, base_vocab=base),
        "aug_no_guard": OOVSnapper(aug, fuse_compounds=True, guardrail=False, base_vocab=base),
        "aug_guard": OOVSnapper(aug, fuse_compounds=True, guardrail=True, base_vocab=base),
    }

    def eval_set(rows, name):
        out = {"n": len(rows), "snappers": {}}
        for sname, snap in snappers.items():
            pol_ok = pol_mis = pol_opp = 0
            cos_to_snap = []
            stagnant = 0
            snapped_tokens = []
            for r in rows:
                w = r["word"]
                tok = snap._snap_oov(w)
                snapped_tokens.append(tok)
                got = snap.pol_map.get(tok, 0)
                exp = r["expected_sign"]
                if got == exp:
                    pol_ok += 1
                else:
                    pol_mis += 1
                    if got == -exp:
                        pol_opp += 1
                vec = vecs.get(w)
                idx = snap.vocab.index(tok)
                if vec is not None and idx is not None:
                    cos_to_snap.append(float(snap._cand_matrix[idx] @ vec))
            # compare to no-guard top-1 for changed rate
            out["snappers"][sname] = {
                "polarity_match_rate": pol_ok / len(rows),
                "polarity_mismatch_rate": pol_mis / len(rows),
                "polarity_opposite_rate": pol_opp / len(rows),
                "mean_embedding_cos_to_snap": float(np.mean(cos_to_snap)) if cos_to_snap else 0.0,
                "n": len(rows),
            }
        # changed fraction relative to base_no_guard
        base_top = [
            snappers["base_no_guard"]._snap_oov(r["word"]) for r in rows
        ]
        for sname, snap in snappers.items():
            changed = sum(
                1 for r, bt in zip(rows, base_top)
                if snap._snap_oov(r["word"]) != bt
            ) / len(rows)
            out["snappers"][sname]["changed_vs_base_noguard"] = float(changed)
        return out

    res_prefix = eval_set(prefix_words, "prefix")
    res_syn = eval_set(syn_rows, "synonym")
    out = {
        "prefix_set_n": len(prefix_words),
        "prefix_by_affix": dict(Counter(r["affix"] for r in prefix_words)),
        "synonym_set_n": len(syn_rows),
        "prefix": res_prefix,
        "synonym": res_syn,
        "runtime_s": time.time() - t0,
    }
    (OUT / "oov_guard_generalization.json").write_text(json.dumps(out, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    labels = ["base_no_guard", "base_guard", "aug_no_guard", "aug_guard"]
    for ax, key, title in ((axes[0], "prefix", "Prefix-negation OOV"),
                           (axes[1], "synonym", "GloVe synonym OOV")):
        d = out[key]["snappers"]
        ax.bar(labels, [100 * d[l]["polarity_opposite_rate"] for l in labels])
        ax.set_title(title + ": opposite-polarity snaps")
        ax.set_ylabel("Rate (%)"); ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "oov_guard_generalization.png", dpi=150)
    plt.close(fig)

    lines = ["## Deep-dive — OOV guardrail generalization", ""]
    lines.append(f"- Prefix-negation OOV set: **{len(prefix_words)}** generated words "
                 f"(un-/non-/in-/im-/dis- + base polarity word; wordfreq≥1.5; "
                 f"distribution {out['prefix_by_affix']}). Expected polarity is "
                 f"the flipped stem polarity.")
    lines.append(f"- GloVe synonym OOV set: **{len(syn_rows)}** common English OOV words "
                 f"with nearest base polarity seed cosine ≥0.62 (60 positive + 60 negative); "
                 f"expected polarity is the seed polarity.")
    lines.append("")
    for key in ("prefix", "synonym"):
        lines.append(f"### {key.title()} set")
        rows = []
        for sname in labels:
            r = out[key]["snappers"][sname]
            rows.append([
                sname, f"{100*r['polarity_match_rate']:.1f}%",
                f"{100*r['polarity_mismatch_rate']:.1f}%",
                f"{100*r['polarity_opposite_rate']:.1f}%",
                f"{r['mean_embedding_cos_to_snap']:.3f}",
                f"{100*r['changed_vs_base_noguard']:.1f}%",
            ])
        lines.append(markdown_table(
            ["Snapper", "Polarity match", "Mismatch", "Opposite",
             "Mean cos to snap", "Changed vs base no-guard"], rows))
        lines.append("")
    (OUT / "oov_guard_generalization.md").write_text("\n".join(lines))
    print(json.dumps(out, indent=2), flush=True)
    print(f"[oov-guard] done in {out['runtime_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
