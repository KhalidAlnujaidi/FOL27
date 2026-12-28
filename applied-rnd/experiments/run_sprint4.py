#!/usr/bin/env python3
"""Sprint 4: fast decoder benchmark + acoustic air-gap WAV loopback."""
from __future__ import annotations

import json, math, sys, time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "experiments" / "phase2_artifacts"
OUT.mkdir(parents=True, exist_ok=True)

from src.audio_assets import load_audio_assets
from src.audio_modem import (
    add_waveform_awgn,
    demodulate_passband,
    modulate_passband,
)
from src.channel_sim import snr_to_sigma
from src.common import markdown_table
from src.emergency_corpus import PHRASE_BANK
from src.fast_decoder import (
    fast_decode_phrase,
    model_memory_report,
)
from src.hybrid_frame import (
    PREAMBLE,
    SEMANTIC_WORDS,
    TOTAL_SYMBOLS,
    build_digital_tx,
    build_hybrid_tx,
    decode_hybrid_symbols,
    make_header_payload,
)
from src.intent_eval import build_category_centroids, classify_word_ids
from src.lm_scorer import FallbackNgramLM
from src.semantic_receiver import (
    channel_candidates_batch,
    decode_phrase_raw,
    soft_beam_decode_phrase,
)

LAMBDA = 0.5
BEAM = 8
TOPK = 15


def eval_decoded(dec_list, ids_list, cats, vocab, names, centroids):
    exact, sem, phr, intent = [], [], [], []
    for dec, ids, cat in zip(dec_list, ids_list, cats):
        ids = np.asarray(ids, dtype=np.int64)
        dec = np.asarray(dec, dtype=np.int64)
        exact.append(float(np.mean(dec == ids)))
        sem.append(float(np.mean(np.sum(vocab.matrix[ids] * vocab.matrix[dec], axis=1))))
        om = vocab.matrix[ids].mean(axis=0)
        dm = vocab.matrix[dec].mean(axis=0)
        phr.append(float(
            (om / max(np.linalg.norm(om), 1e-12))
            @ (dm / max(np.linalg.norm(dm), 1e-12))))
        pred, _ = classify_word_ids(dec, vocab, names, centroids)
        intent.append(float(pred == cat))
    return {
        "intent_accuracy": float(np.mean(intent)),
        "exact_slot_recall": float(np.mean(exact)),
        "semantic_cosine": float(np.mean(sem)),
        "phrase_cosine": float(np.mean(phr)),
    }


def main():
    t0 = time.time()
    print("[sprint4] loading assets...", flush=True)
    vocab, cb, lm, snapper = load_audio_assets(need_lm=True, need_snapper=True)
    names, centroids = build_category_centroids(vocab)
    phrases = [p for p, _ in PHRASE_BANK]
    cats = [c for _, c in PHRASE_BANK]
    ids_list = [np.asarray(vocab.indices(p), dtype=np.int64) for p in phrases]

    # ---- 1. Decoder latency / memory benchmark at 6 dB ----
    print("[sprint4] decoder latency benchmark...", flush=True)
    sigma = float(snr_to_sigma(6.0))
    rng = np.random.default_rng(910_000)
    received = [
        np.asarray(cb[ids], dtype=np.float64) + sigma * rng.normal(size=(len(ids), 8))
        for ids in ids_list
    ]
    # Warm-up + equality check.
    eq = 0
    for y, ids in zip(received, ids_list):
        a = soft_beam_decode_phrase(
            y, cb, lm, sigma, lm_weight=LAMBDA, beam_width=BEAM, top_k=TOPK)
        b = fast_decode_phrase(
            y, cb, lm, sigma, lm_weight=LAMBDA, beam_width=BEAM, top_k=TOPK)
        eq += int(np.array_equal(a, b))
    repeats = 12

    def _time(fn):
        ts = []
        for _ in range(repeats):
            for y in received:
                t = time.perf_counter()
                fn(y)
                ts.append((time.perf_counter() - t) * 1000.0)
        a = np.asarray(ts)
        return {
            "mean_ms": float(np.mean(a)),
            "median_ms": float(np.median(a)),
            "p95_ms": float(np.percentile(a, 95)),
            "n": int(a.size),
        }

    slow_lat = _time(lambda y: soft_beam_decode_phrase(
        y, cb, lm, sigma, lm_weight=LAMBDA, beam_width=BEAM, top_k=TOPK))
    fast_lat = _time(lambda y: fast_decode_phrase(
        y, cb, lm, sigma, lm_weight=LAMBDA, beam_width=BEAM, top_k=TOPK))
    raw_lat = _time(lambda y: decode_phrase_raw(y, cb))
    chan_lat = _time(lambda y: channel_candidates_batch(
        y, cb, sigma, top_k=TOPK))

    cand_cache = [
        channel_candidates_batch(y, cb, sigma, top_k=TOPK) for y in received
    ]
    from src.fast_decoder import fast_beam_decode_from_candidates
    beam_lat = []
    for _ in range(repeats):
        for cid, cll in cand_cache:
            t = time.perf_counter()
            fast_beam_decode_from_candidates(
                cid, cll, lm, lm_weight=LAMBDA, beam_width=BEAM)
            beam_lat.append((time.perf_counter() - t) * 1000.0)
    beam_lat = np.asarray(beam_lat)
    memory = model_memory_report(lm, cb)
    memory["candidate_lattice_actual_mean_kb"] = float(
        np.mean([(cid.nbytes + cll.nbytes) for cid, cll in cand_cache]) / 1024.0
    )
    decoder_bench = {
        "n_phrases": len(phrases),
        "snr_db": 6.0,
        "repeats": repeats,
        "slow_current_soft_beam": slow_lat,
        "fast_vectorized_beam": fast_lat,
        "raw_top1": raw_lat,
        "channel_candidates_only": chan_lat,
        "fast_beam_only_on_cached_lattice": {
            "mean_ms": float(np.mean(beam_lat)),
            "median_ms": float(np.median(beam_lat)),
            "p95_ms": float(np.percentile(beam_lat, 95)),
        },
        "speedup_slow_over_fast": float(slow_lat["mean_ms"] / max(fast_lat["mean_ms"], 1e-9)),
        "exact_output_match": f"{eq}/{len(phrases)}",
        "fixed_latency_note": "CPU single-thread warm cache; excludes asset loading",
        "memory": memory,
        "prompt_slm_note": (
            "No PyTorch/Transformers pretrained SLM available in this offline "
            "environment; scored with FallbackNgramLM by default and compact "
            "NumPy neural LM in earlier post-letters work. OpenAI-style prompt "
            "rescoring would require one forward pass per candidate path and "
            "is architecturally much slower than cached causal lattice DP."
        ),
    }
    print("latency", decoder_bench, flush=True)

    # Weighting ablation: exact acoustic LL vs flat unweighted Top-K vs raw.
    abl = {}
    dec_lists = {
        "raw_top1": [], "flat_unweighted_topk": [],
        "weighted_slow": [], "weighted_fast": [],
    }
    for y in received:
        dec_lists["raw_top1"].append(decode_phrase_raw(y, cb))
        dec_lists["flat_unweighted_topk"].append(fast_decode_phrase(
            y, cb, lm, sigma, lm_weight=LAMBDA, beam_width=BEAM, top_k=TOPK,
            flat_unweighted=True))
        dec_lists["weighted_slow"].append(soft_beam_decode_phrase(
            y, cb, lm, sigma, lm_weight=LAMBDA, beam_width=BEAM, top_k=TOPK))
        dec_lists["weighted_fast"].append(fast_decode_phrase(
            y, cb, lm, sigma, lm_weight=LAMBDA, beam_width=BEAM, top_k=TOPK))
    for k, dl in dec_lists.items():
        abl[k] = eval_decoded(dl, ids_list, cats, vocab, names, centroids)
    # Adversarial / OOD safety ablation for acoustic-LL weighting.
    from src.antonym_lexicon import build_antonym_map
    from src.ood_corpus import ADVERSARIAL_PHRASES, OOD_PHRASES
    from src.polarity_metrics import (
        antonym_flip_counts, build_polarity_sign_map,
    )
    amap = build_antonym_map(vocab)
    signs = build_polarity_sign_map(vocab)

    def _ablate_set(phrase_list):
        rng_a = np.random.default_rng(915_000)
        recv_a = [
            np.asarray(cb[np.asarray(vocab.indices(p), dtype=np.int64)], dtype=np.float64)
            + sigma * rng_a.normal(size=(len(vocab.indices(p)), 8))
            for p in phrase_list
        ]
        out = {}
        for key, fn in (
            ("raw_top1", lambda y: decode_phrase_raw(y, cb)),
            ("flat_unweighted_topk", lambda y: fast_decode_phrase(
                y, cb, lm, sigma, lm_weight=LAMBDA, beam_width=BEAM, top_k=TOPK,
                flat_unweighted=True)),
            ("weighted_fast", lambda y: fast_decode_phrase(
                y, cb, lm, sigma, lm_weight=LAMBDA, beam_width=BEAM, top_k=TOPK)),
        ):
            ex, phr, fl = [], [], [0, 0]
            for p, y in zip(phrase_list, recv_a):
                ids = np.asarray(vocab.indices(p), dtype=np.int64)
                dec = fn(y)
                ex.append(float(np.mean(dec == ids)))
                om = vocab.matrix[ids].mean(axis=0)
                dm = vocab.matrix[dec].mean(axis=0)
                phr.append(float((om / max(np.linalg.norm(om), 1e-12))
                                 @ (dm / max(np.linalg.norm(dm), 1e-12))))
                f, b = antonym_flip_counts(ids, dec, vocab, amap, signs)
                fl[0] += f; fl[1] += b
            out[key] = {
                "exact_slot_recall": float(np.mean(ex)),
                "phrase_cosine": float(np.mean(phr)),
                "antonym_flip_rate": fl[0] / max(1, fl[1]),
            }
        return out

    weighting_safety = {
        "adversarial": _ablate_set(list(ADVERSARIAL_PHRASES)),
        "ood": _ablate_set(list(OOD_PHRASES)),
    }
    print("weighting", abl, "safety", weighting_safety, flush=True)

    # ---- 2. Acoustic WAV loopback ----
    print("[sprint4] acoustic WAV loopback...", flush=True)
    demo_messages = [
        ("generator failing check fuel battery now", "POWER_COMMS"),
        ("medical help needed north ridge now", "MEDICAL"),
        ("storm approaching east valley shelter now", "HAZARD"),
    ]
    conditions = [
        {"name": "clean", "snr_db": None, "cfo_hz": 0.0, "trials": 1},
        {"name": "cfo_5Hz", "snr_db": None, "cfo_hz": 5.0, "trials": 1},
        {"name": "snr_12dB", "snr_db": 12.0, "cfo_hz": 0.0, "trials": 2},
        {"name": "snr_8dB", "snr_db": 8.0, "cfo_hz": 0.0, "trials": 2},
        {"name": "snr_6dB", "snr_db": 6.0, "cfo_hz": 0.0, "trials": 2},
    ]
    audio_results = {}
    fs = 8000.0
    for ci, cond in enumerate(conditions):
        rec = {
            "sync": [], "header_ok": [], "header_crc": [],
            "exact": [], "sem": [], "phr": [], "intent": [],
            "cfo_hz_est": [], "sigma_est": [], "timing_start": [],
            "demod_lat_ms": [], "decode_lat_ms": [], "header_payloads_ok": [],
        }
        for trial in range(cond["trials"]):
            for mi, (text, cat) in enumerate(demo_messages):
                res = snapper.preprocess(text)
                ids = np.asarray(res["ids"], dtype=np.int64)
                assert len(ids) == SEMANTIC_WORDS, (text, res["tokens"])
                payload = make_header_payload(2 + mi, 7 + mi, mi % 2)
                frame = build_hybrid_tx(cb, ids, payload)
                mod = modulate_passband(
                    frame, fs=fs, symbol_rate=500.0, center_hz=1500.0,
                    rolloff=0.35, span=6, cfo_hz=cond["cfo_hz"],
                    lead_ms=50.0, trail_ms=50.0, peak=0.8,
                )
                audio = mod["audio"]
                if cond["snr_db"] is not None:
                    rng = np.random.default_rng(
                        920_000 + ci * 1000 + trial * 100 + mi)
                    audio = add_waveform_awgn(
                        audio, cond["snr_db"], mod["active_rms"], rng)
                # Real WAV PCM16 write/read loopback.
                wav_path = OUT / f"audio_{cond['name']}_{trial}_{mi}.wav"
                wavfile.write(
                    wav_path, int(fs),
                    np.round(np.clip(audio, -1, 1) * 32767.0).astype(np.int16),
                )
                wfs, wdata = wavfile.read(wav_path)
                audio_rx = np.asarray(wdata, dtype=np.float64) / 32767.0
                t_d = time.perf_counter()
                dem = demodulate_passband(
                    audio_rx, PREAMBLE, TOTAL_SYMBOLS,
                    fs=fs, symbol_rate=500.0, center_hz=1500.0,
                    rolloff=0.35, span=6, sync_threshold=0.60,
                    sync_half_threshold=0.50,
                )
                t_dec = time.perf_counter()
                out = decode_hybrid_symbols(
                    dem["frame_symbols"], cb, lm, sigma=dem["sigma_est"],
                    lm_weight=LAMBDA, beam_width=BEAM, top_k=TOPK,
                    sync_threshold=0.30, phase_sync=False,
                )
                dec = np.asarray(out["decoded"], dtype=np.int64)
                rec["sync"].append(dem["synced"])
                rec["header_ok"].append(out["header_ok"])
                rec["header_payloads_ok"].append(
                    bool(np.array_equal(out["header_decode"]["payload_bits"], payload)))
                rec["exact"].append(float(np.mean(dec == ids)))
                rec["sem"].append(float(np.mean(
                    np.sum(vocab.matrix[ids] * vocab.matrix[dec], axis=1))))
                om = vocab.matrix[ids].mean(axis=0)
                dm = vocab.matrix[dec].mean(axis=0)
                rec["phr"].append(float(
                    (om / max(np.linalg.norm(om), 1e-12))
                    @ (dm / max(np.linalg.norm(dm), 1e-12))))
                pred, _ = classify_word_ids(dec, vocab, names, centroids)
                rec["intent"].append(float(pred == cat))
                rec["cfo_hz_est"].append(float(dem["cfo_hz"]))
                rec["sigma_est"].append(float(dem["sigma_est"]))
                rec["timing_start"].append(float(dem["timing_start_sample"]))
                rec["demod_lat_ms"].append((t_dec - t_d) * 1000.0)
                rec["decode_lat_ms"].append((time.perf_counter() - t_dec) * 1000.0)
                # Remove temporary noisy wavs except keep clean + cfo5 demos.
                if cond["name"] not in ("clean", "cfo_5Hz"):
                    wav_path.unlink(missing_ok=True)
        audio_results[cond["name"]] = {
            "snr_db": cond["snr_db"],
            "cfo_hz_input": cond["cfo_hz"],
            "sync_detection_rate": float(np.mean(rec["sync"])),
            "header_exact_rate": float(np.mean([
                a and b for a, b in zip(rec["header_ok"], rec["header_payloads_ok"])
            ])),
            "header_crc_pass_rate": float(np.mean(rec["header_ok"])),
            "semantic_intent_accuracy": float(np.mean(rec["intent"])),
            "semantic_phrase_cosine": float(np.mean(rec["phr"])),
            "semantic_exact_slot_recall": float(np.mean(rec["exact"])),
            "cfo_hz_est_mean": float(np.mean(rec["cfo_hz_est"])),
            "sigma_est_mean": float(np.mean(rec["sigma_est"])),
            "timing_start_samples_mean": float(np.mean(rec["timing_start"])),
            "demod_latency_ms_mean": float(np.mean(rec["demod_lat_ms"])),
            "decode_latency_ms_mean": float(np.mean(rec["decode_lat_ms"])),
        }
        print(" audio", cond["name"], audio_results[cond["name"]], flush=True)

    results = {
        "decoder": decoder_bench,
        "weighting_ablation": abl,
        "weighting_safety_ablation": weighting_safety,
        "audio_loopback": audio_results,
        "audio_params": {
            "fs": fs, "symbol_rate": 500.0, "center_hz": 1500.0,
            "rolloff": 0.35, "span_symbols": 6, "sps": 16,
            "waveform_snr_definition": "RMS active waveform SNR (dB)",
            "burst_duration_s": float(0.426125),
            "wav_pcm": "16-bit mono",
            "hardware_note": (
                "WAV loopback is a true sample-level acoustic modem test through "
                "RRC pulse shaping, passband up/downconversion, matched filtering, "
                "fine correlation timing recovery, CFO grid search, phase/gain "
                "equalization, and PCM16 WAV roundtrip; no physical microphone/"
                "speaker hardware was attached. Live device paths require sounddevice."
            ),
        },
        "runtime_s": time.time() - t0,
    }
    (OUT / "sprint4.json").write_text(json.dumps(results, indent=2))

    # Plot latency + audio metrics
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    labels = ["raw top1", "channel topK", "fast lattice", "current beam"]
    vals = [raw_lat["mean_ms"], chan_lat["mean_ms"],
            fast_lat["mean_ms"], slow_lat["mean_ms"]]
    axes[0].bar(labels, vals)
    axes[0].set_ylabel("Mean latency (ms/phrase)")
    axes[0].set_title("Decoder latency (warm CPU, 6 dB)")
    axes[0].grid(axis="y", alpha=0.3)
    for i, v in enumerate(vals):
        axes[0].text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    names_a = list(audio_results.keys())
    axes[1].plot(names_a, [100 * audio_results[k]["header_exact_rate"] for k in names_a],
                 marker="o", label="header exact")
    axes[1].plot(names_a, [100 * audio_results[k]["semantic_intent_accuracy"] for k in names_a],
                 marker="s", label="semantic intent")
    axes[1].plot(names_a, [100 * audio_results[k]["sync_detection_rate"] for k in names_a],
                 marker="^", linestyle="--", label="sync")
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("Success (%)")
    axes[1].set_title("Acoustic WAV loopback")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].grid(alpha=0.3); axes[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "sprint4_latency_audio.png", dpi=150)
    plt.close(fig)

    # Markdown
    lines = ["## Sprint 4 — Fast decoding & acoustic air-gap loopback", ""]
    lines.append("### 1. CPU decoder latency and memory (30 phrases, 6 dB, warm cache)")
    rows = []
    for label, r in (
        ("Current Python beam (beam=8, top-K=15)", slow_lat),
        ("Fast vectorized lattice beam", fast_lat),
        ("Raw top-1 nearest neighbor", raw_lat),
        ("Channel Top-K only (no LM)", chan_lat),
    ):
        rows.append([
            label, f"{r['mean_ms']:.3f}", f"{r['median_ms']:.3f}",
            f"{r['p95_ms']:.3f}",
        ])
    rows.append([
        "Fast beam only on cached 6x15 lattice",
        f"{np.mean(beam_lat):.3f}", f"{np.median(beam_lat):.3f}",
        f"{np.percentile(beam_lat, 95):.3f}",
    ])
    lines.append(markdown_table(["Stage", "Mean ms", "Median ms", "p95 ms"], rows))
    lines.append("")
    lines.append(
        f"- Outputs exactly identical on {eq}/{len(phrases)} phrases; "
        f"speedup current/fast = **{decoder_bench['speedup_slow_over_fast']:.2f}x**."
    )
    lines.append(
        f"- Memory: codebook f32 {memory['codebook_float32_kb']:.1f} KB; "
        f"6x15 candidate lattice ~{memory['candidate_lattice_actual_mean_kb']:.2f} KB; "
        f"fallback LM dense bigram matrix {memory.get('lm_bigram_matrix_kb', 0):.1f} KB; "
        f"estimated total working set ~{memory['estimated_total_kb']:.1f} KB."
    )
    lines.append("- Prompt-based SLM note: " + decoder_bench["prompt_slm_note"])
    lines.append("")
    lines.append("### 2. Acoustic LL weighting ablation at 6 dB (30 phrases)")
    rows = []
    for k in ("raw_top1", "flat_unweighted_topk", "weighted_slow", "weighted_fast"):
        r = abl[k]
        rows.append([
            k, f"{100*r['intent_accuracy']:.1f}%", f"{r['phrase_cosine']:.3f}",
            f"{100*r['exact_slot_recall']:.1f}%",
        ])
    lines.append(markdown_table(
        ["Decoder", "Intent", "Phrase cosine", "Exact-slot recall"], rows))
    lines.append("")
    rows_s = []
    for set_name, d in weighting_safety.items():
        for key in ("raw_top1", "flat_unweighted_topk", "weighted_fast"):
            r = d[key]
            rows_s.append([
                set_name, key,
                f"{100*r['exact_slot_recall']:.1f}%",
                f"{r['phrase_cosine']:.3f}",
                f"{100*r['antonym_flip_rate']:.2f}%",
            ])
    lines.append(markdown_table(
        ["Set", "Decoder", "Exact-slot", "Phrase cos", "Antonym flip"], rows_s))
    lines.append("")
    lines.append("### 3. Acoustic WAV loopback (500 baud, 1.5 kHz carrier, 8 kHz PCM16)")
    lines.append(
        "- Active burst symbols: 152 (32 preamble + 96 header + 24 semantic payload); "
        "RRC rolloff 0.35, 16 samples/symbol, 6-symbol span; 0.426 s WAV including silence."
    )
    rows = []
    for name, r in audio_results.items():
        rows.append([
            name,
            f"{100*r['sync_detection_rate']:.0f}%",
            f"{100*r['header_exact_rate']:.0f}%",
            f"{100*r['semantic_intent_accuracy']:.1f}%",
            f"{r['semantic_phrase_cosine']:.3f}",
            f"{100*r['semantic_exact_slot_recall']:.1f}%",
            f"{r['cfo_hz_est_mean']:.2f}",
            f"{r['sigma_est_mean']:.3f}",
        ])
    lines.append(markdown_table(
        ["Condition", "Sync", "Header exact", "Semantic intent", "Phrase cos",
         "Exact slot", "CFO est Hz", "Sigma est"], rows))
    lines.append(
        "- Signal chain verified: RRC pulse shaping -> real passband carrier -> "
        "PCM16 WAV -> downconversion -> RRC matched filter -> fine timing/correlation "
        "recovery -> CFO periodogram + phase/gain equalization -> hard header CRC + "
        "8D soft lattice/LM decode."
    )
    lines.append(
        "- Baseband interface is complex64 (`modulate_baseband` / `demodulate_matched`); "
        "for SDR replace only the passband up/downconversion wrapper."
    )
    lines.append("")
    (OUT / "sprint4.md").write_text("\n".join(lines))
    print(f"[sprint4] done in {results['runtime_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
