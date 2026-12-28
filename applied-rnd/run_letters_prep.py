#!/usr/bin/env python3
"""Run reviewer-proofing experiments and generate IEEE Letters figures."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from src.common import ROOT, jsonable, markdown_table
from src.letters_eval import (
    ABLATION_LABELS,
    ABLATION_SCHEMES,
    FEC_MAIN_SCHEMES,
    LETTERS_SNRS,
    antonym_angle_arrays,
    build_6dB_transcripts,
    fec_metadata,
    prepare_letters_assets,
    run_antonym_flip_sweep,
    run_edge_profile,
    run_four_row_ablation,
    run_stronger_fec_benchmark,
)
from src.letters_figures import generate_all_figures

OUT_DIR = ROOT / "results_letters_prep"
FIG_DIR = ROOT / "paper_letters" / "figures"


def _build_report(results: dict, runtime_s: float) -> str:
    fec = results["fec_baseline"]
    abl = results["ablation"]
    edge = results["edge_profile"]
    geo = results["antonym_geometry"]
    flips = results["antonym_flip_sweep"]
    label = {
        "digital_raw": "Digital Raw (uncoded 12-bit BPSK)",
        "digital_soft_lm": "Digital + Soft LM",
        "digital_hamming_soft_lm": "Digital Hamming(7,4) + Soft LM",
        "digital_strong_fec_soft_lm": "Digital Stronger FEC (BCH16/16-QAM, 4 IQ uses) + Soft LM",
        "digital_rs53_soft_lm": "Digital RS(5,3)/32-QAM (4 IQ uses) + Soft LM",
        "s7_raw": "S7_antonym Raw",
        "s7_antonym_soft_lm": "S7_antonym + Soft LM",
    }
    lines = ["# IEEE Communications Letters — Reviewer-Proofing Prep", ""]
    lines.append(f"- **Runtime:** {runtime_s:.1f} s")
    lines.append(
        "- **Convention:** unit word energy Es=1; SNR=Es/N0; sigma^2=N0/2=1/(2*SNR_lin) "
        "per real dimension; Rayleigh h_t ~ Rayleigh with E[|h_t|^2]=1 and known CSI."
    )
    lines.append("")
    lines.append("## 1. Stronger FEC baseline (matched energy & channel uses)")
    lines.append("")
    lines.append("### FEC metadata")
    lines.append("")
    meta_rows = []
    for key, m in fec["metadata"]["fec_baselines"].items():
        meta_rows.append([
            m["name"], str(m["real_dims"]), f"{m['complex_channel_uses']:.1f}",
            f"{m['energy_per_word']:.1f}", m["modulation"],
        ])
    lines.append(markdown_table(
        ["Scheme", "Real dims", "Complex IQ uses", "Es/word", "Modulation"],
        meta_rows,
    ))
    lines.append("")
    idx = {float(s): i for i, s in enumerate(fec["snrs_db"])}
    for channel in ("awgn", "rayleigh"):
        lines.append(f"### {channel.upper()} (intent accuracy % / phrase cosine / exact %)" )
        lines.append("")
        rows = []
        for scheme in FEC_MAIN_SCHEMES + ["digital_hamming_soft_lm", "digital_soft_lm", "digital_rs53_soft_lm"]:
            if scheme not in fec[channel]:
                continue
            d = fec[channel][scheme]
            row = [label.get(scheme, scheme)]
            for snr in (6.0, 8.0, 10.0, 12.0):
                i = idx[snr]
                row.append(
                    f"{100*d['intent_accuracy'][i]:.1f}% / "
                    f"{d['phrase_cosine'][i]:.3f} / "
                    f"{100*d['exact'][i]:.1f}%"
                )
            rows.append(row)
        lines.append(markdown_table(
            ["Scheme"] + [f"{s:.0f} dB" for s in (6.0, 8.0, 10.0, 12.0)],
            rows,
        ))
        lines.append("")
    lines.append("### 6 dB burst deep-fade (-15 dB burst)")
    lines.append("")
    rows = []
    for scheme in fec["main_schemes"]:
        b = fec["burst_6dB"][scheme]
        rows.append([
            label.get(scheme, scheme),
            f"{100*b['intent_accuracy']:.1f}%",
            f"{b['phrase_cosine']:.3f}",
            f"{100*b['exact']:.1f}%",
        ])
    lines.append(markdown_table(["Scheme", "Intent", "Phrase cos", "Exact"], rows))
    lines.append("")
    lines.append("## 2. Four-row constellation loss ablation")
    lines.append("")
    rows = []
    for row in abl["rows"]:
        rows.append([
            row["label"],
            f"{row['top6_neighbor_cosine']:.3f}",
            f"{row['critical_margin_deg']:.1f}°",
            f"{row['antonym_separation_deg']:.1f}°",
            f"{100*row['intent_6dB']:.1f}%",
            f"{100*row['antonym_flip_8dB']:.1f}%",
        ])
    lines.append(markdown_table(
        ["Constellation", "Top-6 cos", "Critical margin", "Antonym sep", "6 dB intent", "8 dB antonym flip"],
        rows,
    ))
    lines.append("")
    lines.append("## 3. Edge-deployability & spectral efficiency")
    lines.append("")
    lines.append(f"- Effective bits per complex channel use (bpcu): **{edge['effective_bpcu']:.3f}**")
    lines.append(f"- Effective bits per word: **{edge['bits_per_word_log2_vocab']:.3f}** over {edge['real_dimensions_per_word']} real dims / {edge['complex_channel_uses_per_word']:.0f} complex IQ uses")
    lines.append(f"- Total energy per word: **{edge['total_energy_per_word']:.1f}** (per real dim {edge['energy_per_real_dimension']:.3f})")
    lines.append(f"- Constellation memory footprint (float32): **{edge['constellation_memory_footprint_kb']:.1f} KB**")
    lines.append(f"- Mean CPU decoding latency: **{edge['mean_cpu_decoding_latency_ms_per_phrase']:.2f} ms/phrase** (median {edge['median_cpu_decoding_latency_ms_per_phrase']:.2f}, p95 {edge['p95_cpu_decoding_latency_ms_per_phrase']:.2f})")
    lines.append(f"- LM backend: `{edge['lm_backend']}`; beam={edge['beam_width']}, top-K={edge['top_k']}, lambda={edge['lambda']}")
    lines.append("")
    lines.append("## Antonym geometry & flips")
    lines.append("")
    lines.append(
        f"- GloVe mean angle {geo['glove_mean_deg']:.1f}°, "
        f"S7_weighted {geo['weighted_mean_deg']:.1f}°, "
        f"S7_antonym {geo['antonym_mean_deg']:.1f}° ({geo['n_pairs']} pairs)."
    )
    for snr in (6.0, 8.0):
        i = int(np.argmin(np.abs(np.asarray(flips["snrs_db"]) - snr)))
        lines.append(
            f"- {snr:.0f} dB AWGN flip rate: S7_weighted "
            f"{100*flips['s7_weighted_soft_lm'][i]:.2f}% -> S7_antonym "
            f"{100*flips['s7_antonym_soft_lm'][i]:.2f}%"
        )
    lines.append("")
    lines.append("## 6 dB adversarial transcripts")
    lines.append("")
    rows = []
    for item in results["transcripts_6dB"]:
        rows.append([
            item["ground_truth"], item["s7_weighted_soft_lm"],
            item["s7_antonym_soft_lm"], item["digital_strong_fec_soft_lm"],
        ])
    lines.append(markdown_table(
        ["Ground truth", "S7_weighted + LM", "S7_antonym + LM", "Strong FEC + LM"],
        rows,
    ))
    lines.append("")
    lines.append("## Figures")
    for name in ("fig1_system_model.pdf", "fig2_subcliff_and_fading.pdf", "fig3_antonym_trap.pdf"):
        lines.append(f"- `paper_letters/figures/{name}`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[letters] preparing assets and 4 S^7 constellations ...", file=sys.stderr, flush=True)
    assets = prepare_letters_assets()
    print(
        f"[letters] vocab={assets['vocab'].size}; LM={assets['lm'].backend_name}",
        file=sys.stderr, flush=True,
    )

    print("[letters] running stronger-FEC benchmark (AWGN + Rayleigh + burst) ...", file=sys.stderr, flush=True)
    fec_res = run_stronger_fec_benchmark(assets, trials=2)
    print("[letters] running 4-row constellation loss ablation ...", file=sys.stderr, flush=True)
    abl_res = run_four_row_ablation(assets, trials=3)
    print("[letters] running antonym flip SNR sweep ...", file=sys.stderr, flush=True)
    flip_res = run_antonym_flip_sweep(assets, trials=3)
    print("[letters] profiling edge deployability / CPU latency ...", file=sys.stderr, flush=True)
    edge_res = run_edge_profile(assets, repeats=4)
    geo_res = antonym_angle_arrays(assets)
    transcripts = build_6dB_transcripts(assets)

    results = {
        "prep": "IEEE Communications Letters reviewer-proofing",
        "vocab_size": assets["vocab"].size,
        "lm_backend": assets["lm"].backend_name,
        "lambda": 0.5,
        "beam_width": 8,
        "top_k": 15,
        "fec_baseline": fec_res,
        "ablation": abl_res,
        "antonym_geometry": geo_res,
        "antonym_flip_sweep": flip_res,
        "edge_profile": edge_res,
        "transcripts_6dB": transcripts,
    }
    runtime_s = time.time() - t0
    results["runtime_s"] = runtime_s

    print("[letters] generating vector PDF figures ...", file=sys.stderr, flush=True)
    fig_paths = generate_all_figures(FIG_DIR, results)
    results["figures"] = fig_paths

    report = _build_report(results, runtime_s)
    (OUT_DIR / "summary.md").write_text(report, encoding="utf-8")
    (OUT_DIR / "results.json").write_text(
        json.dumps(jsonable(results), indent=2), encoding="utf-8"
    )
    print(report)
    print(f"\n[letters] done in {runtime_s:.1f}s -> {OUT_DIR}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
