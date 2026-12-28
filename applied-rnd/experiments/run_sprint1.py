#!/usr/bin/env python3
"""Sprint 1: realistic channel impairments + physical-layer hardening."""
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
from src.constellation_hardening import (
    optimize_antonym_papr_sphere,
    papr_tradeoff_report,
)
from src.impairments import (
    apply_impairments,
    complex_words_to_real8,
    estimate_sigma_blind,
    papr_metrics,
    pilot_equalize_burst,
    projective_angles_deg,
    soft_beam_decode_projective,
)
from src.intent_eval import classify_word_ids
from src.polarity_metrics import (
    antonym_flip_counts,
    refined_polarity_preservation_counts,
)
from src.semantic_receiver import soft_beam_decode_phrase

SNRS = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
LAMBDA = 0.5
BEAM = 8
TOPK = 15


def evaluate_decodes(
    decoded_list, ids_list, vocab, cats, names, centroids,
    specs=None, amap=None, psigns=None,
):
    exact_terms, sem_terms, phr_terms, int_terms = [], [], [], []
    for k, (dec, ids) in enumerate(zip(decoded_list, ids_list)):
        ids = np.asarray(ids, dtype=np.int64)
        dec = np.asarray(dec, dtype=np.int64)
        exact_terms.append(float(np.mean(dec == ids)))
        sem_terms.append(float(np.mean(np.sum(vocab.matrix[ids] * vocab.matrix[dec], axis=1))))
        om = vocab.matrix[ids].mean(axis=0)
        dm = vocab.matrix[dec].mean(axis=0)
        on, dn = np.linalg.norm(om), np.linalg.norm(dm)
        phr_terms.append(float((om / max(on, 1e-12)) @ (dm / max(dn, 1e-12))))
        if cats is not None and names is not None and centroids is not None:
            pred, _ = classify_word_ids(dec, vocab, names, centroids)
            int_terms.append(float(pred == cats[k]))
    out = {
        "exact": float(np.mean(exact_terms)),
        "semantic_cosine": float(np.mean(sem_terms)),
        "phrase_cosine": float(np.mean(phr_terms)),
        "intent_accuracy": float(np.mean(int_terms)) if int_terms else 0.0,
    }
    if specs is not None:
        flips = bearing = hits = total = 0
        for dec, ids, spec in zip(decoded_list, ids_list, specs):
            f, b = antonym_flip_counts(ids, dec, vocab, amap, psigns)
            flips += f; bearing += b
            h, t = refined_polarity_preservation_counts(dec, vocab, spec, amap)
            hits += h; total += t
        out["antonym_flip_rate"] = flips / max(1, bearing)
        out["polarity_reversal_rate"] = 1.0 - hits / max(1, total)
        out["polarity_preserved"] = hits / max(1, total)
    return out


def run_condition(
    assets, cb, ids_list, *, condition, snr, trials, seed_base,
    categories=None, specs=None, papr_w_override=None,
):
    vocab, lm = assets["vocab"], assets["lm"]
    names, centroids = assets["intent_names"], assets["intent_centroids"]
    amap, psigns = assets["antonym_map"], assets["polarity_signs"]
    decoded_list, orig_list, cat_list, spec_list = [], [], [], []
    sigma_true = float(snr_to_sigma(snr))
    for trial in range(trials):
        for pi, ids in enumerate(ids_list):
            ids = np.asarray(ids, dtype=np.int64)
            x = np.asarray(cb, dtype=np.float64)[ids]
            rng = np.random.default_rng(
                int(seed_base) + trial * 100000 + pi * 100 + int(round(snr * 10))
            )
            if condition == "awgn":
                y = x + sigma_true * rng.normal(size=x.shape)
                dec = soft_beam_decode_phrase(
                    y, cb, lm, sigma_true, lm_weight=LAMBDA,
                    beam_width=BEAM, top_k=TOPK,
                )
            elif condition == "blind_snr":
                y = x + sigma_true * rng.normal(size=x.shape)
                s_hat = estimate_sigma_blind(y, mode="moments")
                dec = soft_beam_decode_phrase(
                    y, cb, lm, s_hat, lm_weight=LAMBDA,
                    beam_width=BEAM, top_k=TOPK,
                )
            elif condition.startswith("mismatch_"):
                factor = float(condition.split("_")[1])
                y = x + sigma_true * rng.normal(size=x.shape)
                dec = soft_beam_decode_phrase(
                    y, cb, lm, sigma_true * factor, lm_weight=LAMBDA,
                    beam_width=BEAM, top_k=TOPK,
                )
            elif condition == "cfo_phase_raw":
                imp = apply_impairments(x, snr, rng, cfo_cycles_per_symbol=None,
                                        phase0=None, phase_noise_std=0.01)
                y = complex_words_to_real8(imp["rx"])
                dec = soft_beam_decode_phrase(
                    y, cb, lm, sigma_true, lm_weight=LAMBDA,
                    beam_width=BEAM, top_k=TOPK,
                )
            elif condition in ("cfo_phase_pilot", "cfo_phase_pilot8", "cfo_phase_pilot16", "cfo_phase_pilot24"):
                P = 8
                if condition.endswith("16"):
                    P = 16
                elif condition.endswith("24"):
                    P = 24
                out = pilot_equalize_burst(
                    x, snr, rng, n_pilot=P, cfo_cycles_per_symbol=None,
                    phase0=None, phase_noise_std=0.01,
                )
                y = complex_words_to_real8(out["data_eq"])
                gains = np.full(len(ids), out["effective_gain"], dtype=np.float64)
                dec = soft_beam_decode_phrase(
                    y, cb, lm, sigma_true, lm_weight=LAMBDA,
                    beam_width=BEAM, top_k=TOPK, fading_gains=gains,
                )
            elif condition == "cfo_phase_projective":
                imp = apply_impairments(x, snr, rng, cfo_cycles_per_symbol=None,
                                        phase0=None, phase_noise_std=0.01)
                dec = soft_beam_decode_projective(
                    imp["rx"], cb, lm, sigma_true, lm_weight=LAMBDA,
                    beam_width=BEAM, top_k=TOPK, normalize_burst=True,
                )
            elif condition in ("rayleigh_block", "rician_block", "rayleigh_drifting"):
                kw = {"fading": condition}
                if condition == "rician_block":
                    kw["rician_k"] = 8.0
                if condition == "rayleigh_drifting":
                    kw["drift_rho"] = 0.95
                # pilot
                out = pilot_equalize_burst(
                    x, snr, rng, n_pilot=8,
                    cfo_cycles_per_symbol=None, phase0=None, phase_noise_std=0.01,
                    **kw,
                )
                y = complex_words_to_real8(out["data_eq"])
                gains = np.full(len(ids), out["effective_gain"], dtype=np.float64)
                dec = soft_beam_decode_phrase(
                    y, cb, lm, sigma_true, lm_weight=LAMBDA,
                    beam_width=BEAM, top_k=TOPK, fading_gains=gains,
                )
            elif condition == "burst_fade":
                imp = apply_impairments(x, snr, rng, burst=True, burst_db=-15.0,
                                        burst_erasure=False,
                                        cfo_cycles_per_symbol=0.0, phase0=0.0,
                                        phase_noise_std=0.0)
                y = complex_words_to_real8(imp["rx"])
                dec = soft_beam_decode_phrase(
                    y, cb, lm, sigma_true, lm_weight=LAMBDA,
                    beam_width=BEAM, top_k=TOPK,
                )
            elif condition in ("joint_pilot", "joint_pilot16"):
                P = 16 if condition.endswith("16") else 8
                out = pilot_equalize_burst(
                    x, snr, rng, n_pilot=P, fading="rayleigh_block",
                    cfo_cycles_per_symbol=None, phase0=None, phase_noise_std=0.01,
                    burst=True, burst_db=-15.0,
                )
                y = complex_words_to_real8(out["data_eq"])
                gains = np.full(len(ids), out["effective_gain"], dtype=np.float64)
                dec = soft_beam_decode_phrase(
                    y, cb, lm, sigma_true, lm_weight=LAMBDA,
                    beam_width=BEAM, top_k=TOPK, fading_gains=gains,
                )
            elif condition == "joint_projective":
                imp = apply_impairments(
                    x, snr, rng, fading="rayleigh_block",
                    cfo_cycles_per_symbol=None, phase0=None, phase_noise_std=0.01,
                    burst=True, burst_db=-15.0,
                )
                dec = soft_beam_decode_projective(
                    imp["rx"], cb, lm, sigma_true, lm_weight=LAMBDA,
                    beam_width=BEAM, top_k=TOPK, normalize_burst=True,
                )
            elif condition == "rapp_2dB":
                imp = apply_impairments(
                    x, snr, rng, cfo_cycles_per_symbol=0.0, phase0=0.0,
                    phase_noise_std=0.0, papr_mode="rapp", ibo_db=2.0,
                )
                y = complex_words_to_real8(imp["rx"])
                dec = soft_beam_decode_phrase(
                    y, cb, lm, sigma_true, lm_weight=LAMBDA,
                    beam_width=BEAM, top_k=TOPK,
                )
            elif condition == "clip_3dB":
                imp = apply_impairments(
                    x, snr, rng, cfo_cycles_per_symbol=0.0, phase0=0.0,
                    phase_noise_std=0.0, papr_mode="clip", clip_papr_db=3.0,
                )
                y = complex_words_to_real8(imp["rx"])
                dec = soft_beam_decode_phrase(
                    y, cb, lm, sigma_true, lm_weight=LAMBDA,
                    beam_width=BEAM, top_k=TOPK,
                )
            else:
                raise ValueError(condition)
            decoded_list.append(dec)
            orig_list.append(ids)
            cat_list.append(categories[pi] if categories is not None else None)
            spec_list.append(specs[pi] if specs is not None else None)
    return evaluate_decodes(
        decoded_list, orig_list, vocab, cat_list, names, centroids,
        specs=spec_list if specs is not None else None, amap=amap, psigns=psigns,
    )


def main():
    t0 = time.time()
    print("[sprint1] preparing assets...", flush=True)
    assets = prepare_letters_assets()
    vocab, lm = assets["vocab"], assets["lm"]
    pairs = assets["pairs"]
    cbs = assets["codebooks"]

    # Build PAPR-regularized variants from the S7_antonym init.
    print("[sprint1] training PAPR-regularized constellations...", flush=True)
    papr_variants = {}
    for label, w in (("papr_10k", 10000.0), ("papr_50k", 50000.0)):
        cb = optimize_antonym_papr_sphere(
            vocab.matrix, pair_indices=pairs,
            critical_mask=assets["critical_mask"], papr_weight=w,
            steps=60, lr=0.01, init=cbs["antonym"], lambda_attr=2.0,
            lambda_rep=20.0, lambda_ant=2.0,
        )
        papr_variants[label] = cb.astype(np.float64)
        np.save(OUT / f"s7_{label}.npy", cb.astype(np.float32))
    np.save(OUT / "s7_antonym.npy", cbs["antonym"].astype(np.float32))

    # PAPR / geometry trade-off report.
    tradeoff = {}
    papr_items = [("S7_weighted", cbs["weighted"]), ("S7_antonym", cbs["antonym"])]
    papr_items.extend(papr_variants.items())
    for label, cb in papr_items:
        tradeoff[label] = papr_tradeoff_report(cb, pairs)
        print(label, {k: round(tradeoff[label][k], 3) for k in (
            "mean_papr_db", "max_papr_db", "antonym_mean_deg",
            "antonym_min_deg", "nearest_neighbor_min_deg")}, flush=True)

    # In-domain and adversarial lists.
    in_ids = assets["in_domain"]["ids"]
    in_cats = assets["in_domain"]["categories"]
    adv_ids = assets["adversarial"]["ids"]
    adv_cats = [c for _, c in __import__("src.emergency_corpus", fromlist=["PHRASE_BANK"]).PHRASE_BANK][:len(adv_ids)]
    # adversarial phrases don't carry category labels; use None for intent.
    adv_specs = assets["adversarial"]["specs"]

    cb_ant = cbs["antonym"].astype(np.float64)
    cb_pap = papr_variants["papr_10k"]
    cb_pap50 = papr_variants["papr_50k"]
    cb_w = cbs["weighted"].astype(np.float64)

    # ---- A. Impairment suite sweep (0-10 dB) on S7_antonym with fixes ----
    print("[sprint1] impairment suite sweep...", flush=True)
    suite_conditions = [
        "awgn", "blind_snr", "cfo_phase_pilot", "cfo_phase_projective",
        "rayleigh_block", "rician_block", "rayleigh_drifting",
        "burst_fade", "joint_pilot", "joint_projective",
    ]
    suite = {}
    for cond in suite_conditions:
        suite[cond] = []
        for snr in SNRS:
            m = run_condition(
                assets, cb_ant, in_ids, condition=cond, snr=snr, trials=2,
                seed_base=100_000, categories=in_cats,
            )
            suite[cond].append({"snr_db": snr, **m})
        print(cond, "done", flush=True)

    # ---- B. Sync strategies at 3 and 6 dB (weighted vs antonym) ----
    print("[sprint1] sync strategy comparison...", flush=True)
    sync = {}
    for cb_name, cb in (("weighted", cb_w), ("antonym", cb_ant)):
        for cond in ("cfo_phase_raw", "cfo_phase_pilot", "cfo_phase_pilot16",
                     "cfo_phase_pilot24", "cfo_phase_projective",
                     "joint_pilot", "joint_pilot16", "joint_projective"):
            sync[f"{cb_name}|{cond}"] = {}
            for snr in (3.0, 6.0):
                m = run_condition(
                    assets, cb, in_ids, condition=cond, snr=snr, trials=2,
                    seed_base=200_000, categories=in_cats,
                )
                # polarity on adversarial set for same strategy
                mp = run_condition(
                    assets, cb, adv_ids, condition=cond, snr=snr, trials=1,
                    seed_base=210_000, categories=None, specs=adv_specs,
                )
                sync[f"{cb_name}|{cond}"][str(snr)] = {**m, **{
                    "adv_antonym_flip_rate": mp.get("antonym_flip_rate", 0.0),
                    "adv_polarity_reversal_rate": mp.get("polarity_reversal_rate", 0.0),
                }}
        print("sync", cb_name, "done", flush=True)

    # Projective CP^3 geometric ambiguity.
    proj_metrics = {
        "weighted": projective_angles_deg(cb_w, pairs),
        "antonym": projective_angles_deg(cb_ant, pairs),
        "papr_10k": projective_angles_deg(cb_pap, pairs),
    }

    # ---- C. PAPR / PA clipping at 6 dB ----
    print("[sprint1] PA / PAPR clipping evaluation...", flush=True)
    pa_eval = {}
    for label, cb in (("S7_weighted", cb_w), ("S7_antonym", cb_ant),
                      ("papr_10k", cb_pap), ("papr_50k", cb_pap50)):
        pa_eval[label] = {}
        for cond in ("awgn", "rapp_2dB", "clip_3dB"):
            m = run_condition(
                assets, cb, in_ids, condition=cond, snr=6.0, trials=2,
                seed_base=300_000, categories=in_cats,
            )
            mp = run_condition(
                assets, cb, adv_ids, condition=cond, snr=6.0, trials=1,
                seed_base=310_000, categories=None, specs=adv_specs,
            )
            pa_eval[label][cond] = {
                **m,
                "adv_antonym_flip_rate": mp.get("antonym_flip_rate", 0.0),
                "adv_polarity_reversal_rate": mp.get("polarity_reversal_rate", 0.0),
            }
        print(label, pa_eval[label], flush=True)

    # ---- D. Blind SNR and variance mismatch at 3/6 dB ----
    print("[sprint1] blind SNR / variance mismatch...", flush=True)
    blind_eval = {}
    for cond in ("awgn", "blind_snr", "mismatch_0.5", "mismatch_2.0"):
        blind_eval[cond] = {}
        for snr in (3.0, 6.0, 10.0):
            if cond == "awgn":
                m = run_condition(assets, cb_ant, in_ids, condition="awgn", snr=snr,
                                  trials=2, seed_base=400_000, categories=in_cats)
            elif cond == "blind_snr":
                m = run_condition(assets, cb_ant, in_ids, condition="blind_snr", snr=snr,
                                  trials=2, seed_base=400_000, categories=in_cats)
            else:
                m = run_condition(assets, cb_ant, in_ids, condition=cond, snr=snr,
                                  trials=2, seed_base=400_000, categories=in_cats)
            blind_eval[cond][str(snr)] = m
        print(cond, "done", flush=True)

    # Also quantify blind estimator error on sample bursts.
    est_rows = []
    for snr in (0.0, 3.0, 6.0, 10.0):
        errs_m = []
        for pi, ids in enumerate(in_ids):
            rng = np.random.default_rng(450_000 + pi + int(snr * 10))
            x = cb_ant[np.asarray(ids, dtype=np.int64)]
            y = x + float(snr_to_sigma(snr)) * rng.normal(size=x.shape)
            s_true = float(snr_to_sigma(snr))
            s_hat = estimate_sigma_blind(y, mode="moments")
            errs_m.append(abs(s_hat - s_true) / s_true)
        est_rows.append({"snr_db": snr, "sigma_true": float(snr_to_sigma(snr)),
                         "mean_rel_err": float(np.mean(errs_m)),
                         "median_rel_err": float(np.median(errs_m))})

    results = {
        "snrs_db": SNRS,
        "papr_tradeoff": tradeoff,
        "suite": suite,
        "sync": sync,
        "projective_geometry": proj_metrics,
        "pa_eval": pa_eval,
        "blind_eval": blind_eval,
        "blind_sigma_estimate": est_rows,
        "runtime_s": time.time() - t0,
    }
    (OUT / "sprint1.json").write_text(json.dumps(results, indent=2))

    # ---- Plots ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for cond in ("awgn", "cfo_phase_pilot", "rayleigh_block", "joint_pilot", "joint_projective"):
        vals = [r["intent_accuracy"] * 100 for r in suite[cond]]
        axes[0].plot(SNRS, vals, marker="o", label=cond)
        axes[1].plot(SNRS, [r["phrase_cosine"] for r in suite[cond]], marker="o", label=cond)
    axes[0].set_xlabel("SNR (dB)"); axes[0].set_ylabel("Intent accuracy (%)")
    axes[0].set_title("Impairment suite — intent"); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=7)
    axes[1].set_xlabel("SNR (dB)"); axes[1].set_ylabel("Phrase cosine")
    axes[1].set_title("Impairment suite — phrase fidelity"); axes[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "sprint1_impairments.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    labels = list(pa_eval.keys())
    xpos = np.arange(len(labels)); width = 0.26
    for j, cond in enumerate(("awgn", "rapp_2dB", "clip_3dB")):
        ax.bar(xpos + (j - 1) * width,
               [pa_eval[l][cond]["intent_accuracy"] * 100 for l in labels],
               width=width, label=cond)
    ax.set_xticks(xpos); ax.set_xticklabels(labels)
    ax.set_ylabel("Intent accuracy at 6 dB (%)")
    ax.set_title("PAPR regularization vs PA clipping")
    ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "sprint1_papr_tradeoff.png", dpi=150)
    plt.close(fig)

    # Markdown fragment
    lines = ["## Sprint 1 — Realistic channel physics & constellation hardening", ""]
    lines.append("### 1. PAPR / geometry trade-off")
    rows = []
    for l, r in tradeoff.items():
        rows.append([
            l, f"{r['mean_papr_db']:.2f} dB", f"{r['max_papr_db']:.2f} dB",
            f"{r['mean_symbol_power_dev']:.3f}",
            f"{r['antonym_mean_deg']:.1f}°", f"{r['antonym_min_deg']:.1f}°",
            f"{r['nearest_neighbor_min_deg']:.1f}°",
        ])
    lines.append(markdown_table(
        ["Constellation", "Mean PAPR", "Max PAPR", "Mean |p-1/4|",
         "Antonym mean", "Antonym min", "Min NN angle"], rows))
    lines.append("")
    lines.append("### 2. Sync strategies at 3 dB / 6 dB (intent / phrase cos / exact)")
    rows = []
    for key, vals in sync.items():
        r3, r6 = vals["3.0"], vals["6.0"]
        rows.append([
            key,
            f"{100*r3['intent_accuracy']:.1f}% / {r3['phrase_cosine']:.3f} / {100*r3['exact']:.1f}%",
            f"{100*r6['intent_accuracy']:.1f}% / {r6['phrase_cosine']:.3f} / {100*r6['exact']:.1f}%",
            f"{100*r6['adv_antonym_flip_rate']:.2f}% / {100*r6['adv_polarity_reversal_rate']:.1f}%",
        ])
    lines.append(markdown_table(
        ["Strategy", "3 dB", "6 dB", "6 dB adv flip / polarity reversal"], rows))
    lines.append("")
    lines.append("Projective CP^3 ambiguity on antonym pairs:")
    for k, v in proj_metrics.items():
        lines.append(
            f"- {k}: real mean {v['mean_real_angle_deg']:.1f}° -> projective mean "
            f"{v['mean_deg']:.1f}° (min {v['min_deg']:.1f}°; "
            f"{100*v['fraction_lt_30_deg']:.1f}% < 30°; "
            f"{100*v['fraction_lt_15_deg']:.1f}% < 15°)."
        )
    lines.append("")
    lines.append("### 3. PA / PAPR clipping at 6 dB (intent / phrase cos / exact / adv flip)")
    rows = []
    for l, d in pa_eval.items():
        row = [l]
        for cond in ("awgn", "rapp_2dB", "clip_3dB"):
            r = d[cond]
            row.append(f"{100*r['intent_accuracy']:.1f}% / {r['phrase_cosine']:.3f} / "
                       f"{100*r['exact']:.1f}% / {100*r['adv_antonym_flip_rate']:.2f}%")
        rows.append(row)
    lines.append(markdown_table(
        ["Constellation", "AWGN", "Rapp IBO 2 dB", "Hard clip 3 dB"], rows))
    lines.append("")
    lines.append("### 4. Blind SNR / variance mismatch (S7_antonym, intent / phrase cos / exact)")
    rows = []
    for cond, d in blind_eval.items():
        row = [cond]
        for snr in ("3.0", "6.0", "10.0"):
            r = d[snr]
            row.append(f"{100*r['intent_accuracy']:.1f}% / {r['phrase_cosine']:.3f} / "
                       f"{100*r['exact']:.1f}%")
        rows.append(row)
    lines.append(markdown_table(
        ["Sigma handling", "3 dB", "6 dB", "10 dB"], rows))
    lines.append("")
    lines.append("Blind moment sigma estimator relative error:")
    rows = [[f"{r['snr_db']:.0f} dB", f"{r['sigma_true']:.4f}",
             f"{100*r['mean_rel_err']:.1f}%", f"{100*r['median_rel_err']:.1f}%"]
            for r in est_rows]
    lines.append(markdown_table(["SNR", "True sigma", "Mean rel err", "Median rel err"], rows))
    lines.append("")
    lines.append("### 5. Impairment suite sweep (intent % / phrase cos / exact %)")
    rows = []
    for cond in suite_conditions:
        row = [cond]
        for r in suite[cond]:
            row.append(f"{100*r['intent_accuracy']:.0f}/{r['phrase_cosine']:.2f}/{100*r['exact']:.0f}")
        rows.append(row)
    lines.append(markdown_table(
        ["Condition", "0 dB", "2 dB", "4 dB", "6 dB", "8 dB", "10 dB"], rows))
    lines.append("")
    (OUT / "sprint1.md").write_text("\n".join(lines))
    print(f"[sprint1] done in {results['runtime_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
