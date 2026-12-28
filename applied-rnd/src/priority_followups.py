"""Priority follow-up analyses: E1 scaling diagnostics + int8/ANN retrieval,
E4 improved emulation, harder-corpus and rate-adaptive checks."""
from __future__ import annotations

import math
import sys
import time
from typing import Sequence

import numpy as np

from .channel_sim import snr_to_sigma
from .common import normalize_rows
from .fading_channel import rayleigh_gains
from .intent_eval import classify_word_ids
from .lm_scorer import FallbackNgramLM
from .post_letters_eval import (
    CACHE_DIR,
    LETTERS_LAMBDA,
    OUT_DIR,
    SNRS,
    _get_or_build_exp1_positions,
    _phrase_mean,
    build_nested_vocab,
)
from .scalable_constellations import scaled_geometry_metrics
from .scaling_laws import load_master_assets
from .semantic_receiver import (
    DEFAULT_BEAM_WIDTH,
    DEFAULT_TOP_K,
    channel_candidates_batch,
    soft_beam_decode_from_candidates,
    soft_beam_decode_phrase,
)
from .vocab_embeddings import load_phase2_vocab


def _quantize_int8_codebook(positions: np.ndarray) -> tuple[np.ndarray, dict]:
    p = np.asarray(positions, dtype=np.float32)
    absmax = np.maximum(np.max(np.abs(p), axis=1, keepdims=True), 1e-12)
    scale = (absmax / 127.0).astype(np.float32)
    q = np.clip(np.round(p / scale), -127, 127).astype(np.int8)
    deq = (q.astype(np.float32) * scale).astype(np.float32)
    deq = normalize_rows(deq)
    raw_norm = np.linalg.norm(q.astype(np.float32) * scale, axis=1)
    meta = {
        "int8_codebook_bytes": int(q.nbytes),
        "scale_bytes": int(scale.size * 4),
        "total_int8_bytes": int(q.nbytes + scale.size * 4),
        "float32_bytes": int(p.size * 4),
        "compression_ratio": float((p.size * 4) / (q.nbytes + scale.size * 4)),
        "raw_norm_mean": float(np.mean(raw_norm)),
        "raw_norm_max_abs_err": float(np.max(np.abs(raw_norm - 1.0))),
    }
    return deq.astype(np.float64), meta


def _decode_with_cluster_shortlist(
    y: np.ndarray,
    codebook: np.ndarray,
    lm,
    sigma: float,
    centroids: np.ndarray,
    members: list[np.ndarray],
    *,
    n_probe: int = 2,
    top_k: int = DEFAULT_TOP_K,
    beam_width: int = DEFAULT_BEAM_WIDTH,
    lm_weight: float = LETTERS_LAMBDA,
    norms2: np.ndarray | None = None,
    return_candidates: bool = False,
):
    y = np.asarray(y, dtype=np.float64)
    cb = np.asarray(codebook, dtype=np.float64)
    T, d = y.shape
    if norms2 is None:
        norms2 = np.sum(cb * cb, axis=1)
    cen = np.asarray(centroids, dtype=np.float64)
    cen_norm2 = np.sum(cen * cen, axis=1)
    # Because codewords/centroids are unit norm (or near), maximizing y.c is
    # equivalent to minimizing distance up to -0.5||c||^2; use full distance.
    cs = y @ cen.T - 0.5 * cen_norm2[None, :]
    top_clusters = np.argsort(-cs, axis=1)[:, : int(n_probe)]
    cand_ids = np.empty((T, min(top_k, cb.shape[0])), dtype=np.int64)
    cand_ll = np.empty((T, cand_ids.shape[1]), dtype=np.float64)
    constants = -0.5 * d * math.log(2.0 * math.pi * sigma * sigma)
    n_cand = []
    raw_topk = np.empty_like(cand_ids)
    for t in range(T):
        idx = np.concatenate([members[int(c)] for c in top_clusters[t]])
        # deduplicate (clusters are disjoint so no duplicate, but safe)
        dots = y[t] @ cb[idx].T
        pre = 2.0 * dots - norms2[idx]
        k = min(int(top_k), idx.size)
        sel_pos = np.argpartition(-pre, k - 1)[:k]
        order = np.argsort(-pre[sel_pos], kind="stable")
        sel = idx[sel_pos[order]]
        diff = y[t][None, :] - cb[sel]
        ll = constants - np.sum(diff * diff, axis=1) / (2.0 * sigma * sigma)
        cand_ids[t, :k] = sel
        cand_ll[t, :k] = ll
        n_cand.append(int(idx.size))
        # full exact top-k for recall measurement only if requested
        if return_candidates:
            dots_all = y[t] @ cb.T
            pre_all = 2.0 * dots_all - norms2
            sel_all = np.argpartition(-pre_all, int(top_k) - 1)[: int(top_k)]
            raw_topk[t] = sel_all
    decode = soft_beam_decode_from_candidates(
        cand_ids, cand_ll, lm, lm_weight=lm_weight, beam_width=beam_width
    )
    if return_candidates:
        recall = float(
            np.mean([
                len(set(cand_ids[t].tolist()) & set(raw_topk[t].tolist()))
                / float(cand_ids.shape[1])
                for t in range(T)
            ])
        )
        return decode, recall, float(np.mean(n_cand))
    return decode, float(np.mean(n_cand))


def run_exp1b_scaling_diagnostics(
    *, trials: int = 3, shortlist_trials: int = 2
) -> dict:
    """Separate dimension vs vocabulary effects at 2k/10k/50k, plus int8/ANN."""
    print("[E1b] loading master/phase2 assets ...", file=sys.stderr, flush=True)
    master = load_master_assets()
    phase2 = load_phase2_vocab()
    configs = [
        (2000, 7), (10000, 7), (50000, 7),
        (2000, 15), (10000, 15), (50000, 15),
        (2000, 31), (10000, 31), (50000, 31),
        (50000, 63),
    ]
    from .emergency_corpus import PHRASE_BANK
    from .ood_corpus import ADVERSARIAL_PHRASES, OOD_PHRASES
    from .antonym_lexicon import pair_indices
    from .constellations_v2 import critical_mask_for_vocab
    from .intent_eval import build_category_centroids

    cache_vocab: dict[int, object] = {}
    rows = []
    diag_snrs = [6.0, 8.0, 12.0]
    for n, d in configs:
        t0 = time.time()
        print(f"[E1b] N={n:,} S^{d} ...", file=sys.stderr, flush=True)
        if n not in cache_vocab:
            cache_vocab[n] = build_nested_vocab(n, master, phase2)
        vocab = cache_vocab[n]
        pairs = pair_indices(vocab)
        crit_mask = critical_mask_for_vocab(vocab.words)
        pos, opt_info = _get_or_build_exp1_positions(
            vocab, n, d, pair_idx=pairs, crit_mask=crit_mask
        )
        geom = scaled_geometry_metrics(
            pos, vocab.matrix, pairs, k=6,
            query_size=400 if n >= 10000 else 600, seed=7,
        )
        lm = FallbackNgramLM(vocab.words)
        names, cents = build_category_centroids(vocab)
        in_phrases = [p for p, _ in PHRASE_BANK]
        in_cats = [c for _, c in PHRASE_BANK]
        in_ids = [np.asarray(vocab.indices(p), dtype=np.int64) for p in in_phrases]
        in_means = np.vstack([_phrase_mean(vocab, ids) for ids in in_ids])
        ood_ids = [np.asarray(vocab.indices(p), dtype=np.int64) for p in OOD_PHRASES]
        ood_means = np.vstack([_phrase_mean(vocab, ids) for ids in ood_ids])
        metrics_by_snr = {}
        lat_by_snr = {}
        for snr in diag_snrs:
            si = int(snr)
            sigma = float(snr_to_sigma(snr))
            hits = total = intent_hits = n_phr = 0
            wc = pc = 0.0
            lats = []
            for trial in range(trials):
                for pi, ids in enumerate(in_ids):
                    rng = np.random.default_rng(910_000 + si * 1000 + trial * 10000 + pi)
                    y = pos[ids] + sigma * rng.normal(size=pos[ids].shape)
                    tt = time.perf_counter()
                    dec = soft_beam_decode_phrase(
                        y, pos, lm, sigma,
                        lm_weight=LETTERS_LAMBDA,
                        beam_width=DEFAULT_BEAM_WIDTH,
                        top_k=DEFAULT_TOP_K,
                    )
                    lats.append((time.perf_counter() - tt) * 1000.0)
                    hits += int(np.sum(dec == ids))
                    total += len(ids)
                    wc += float(np.sum(vocab.matrix[ids] * vocab.matrix[dec]))
                    dm = vocab.matrix[dec].mean(axis=0)
                    dn = float(np.linalg.norm(dm))
                    pc += float(in_means[pi] @ (dm / max(dn, 1e-12)))
                    pred, _ = classify_word_ids(dec, vocab, names, cents)
                    intent_hits += int(pred == in_cats[pi])
                    n_phr += 1
            lat = np.asarray(lats)
            metrics_by_snr[f"{snr:.0f}"] = {
                "exact": hits / max(1, total),
                "semantic_cosine": wc / max(1, total),
                "phrase_cosine": pc / max(1, n_phr),
                "intent_accuracy": intent_hits / max(1, n_phr),
                "latency_mean_ms": float(np.mean(lat)),
                "latency_p95_ms": float(np.percentile(lat, 95)),
            }
        # OOD cosine at 6 dB (1 trial)
        sigma6 = float(snr_to_sigma(6.0))
        ood_pc = 0.0
        for pi, ids in enumerate(ood_ids):
            rng = np.random.default_rng(990_000 + pi)
            y = pos[ids] + sigma6 * rng.normal(size=pos[ids].shape)
            dec = soft_beam_decode_phrase(
                y, pos, lm, sigma6,
                lm_weight=LETTERS_LAMBDA,
                beam_width=DEFAULT_BEAM_WIDTH,
                top_k=DEFAULT_TOP_K,
            )
            dm = vocab.matrix[dec].mean(axis=0)
            dn = float(np.linalg.norm(dm))
            ood_pc += float(ood_means[pi] @ (dm / max(dn, 1e-12)))
        ood_pc /= max(1, len(ood_ids))
        bits_word = math.log2(n)
        complex_uses = (d + 1) / 2.0
        rows.append(
            {
                "N": n,
                "sphere_dim": d,
                "real_dim": d + 1,
                "complex_uses": complex_uses,
                "bits_per_word": bits_word,
                "effective_bpcu": bits_word / complex_uses,
                "optimization": opt_info,
                "geometry": geom,
                "awgn": metrics_by_snr,
                "ood_phrase_cosine_6dB": ood_pc,
                "runtime_s": time.time() - t0,
            }
        )
        print(
            f"[E1b] N={n:,} S^{d}: 6dB pc={metrics_by_snr['6']['phrase_cosine']:.3f} "
            f"int={metrics_by_snr['6']['intent_accuracy']:.2f} "
            f"lat={metrics_by_snr['6']['latency_mean_ms']:.2f}ms",
            file=sys.stderr, flush=True,
        )

    # int8 + coarse-to-fine shortlist on N=50k S^31
    print("[E1b] N=50k S^31 int8 + coarse-to-fine shortlist ...", file=sys.stderr, flush=True)
    vocab = cache_vocab[50000]
    pairs = pair_indices(vocab)
    crit_mask = critical_mask_for_vocab(vocab.words)
    pos50, _ = _get_or_build_exp1_positions(
        vocab, 50000, 31, pair_idx=pairs, crit_mask=crit_mask
    )
    lm50 = FallbackNgramLM(vocab.words)
    names, cents = build_category_centroids(vocab)
    in_phrases = [p for p, _ in PHRASE_BANK]
    in_cats = [c for _, c in PHRASE_BANK]
    in_ids = [np.asarray(vocab.indices(p), dtype=np.int64) for p in in_phrases]
    in_means = np.vstack([_phrase_mean(vocab, ids) for ids in in_ids])

    def eval_cb(cb: np.ndarray, *, snrs=(6.0, 8.0, 12.0), ntrial=trials):
        out = {}
        for snr in snrs:
            sigma = float(snr_to_sigma(snr))
            hits = tot = intent = nphr = 0
            wc = pc = 0.0
            lat = []
            for trial in range(ntrial):
                for pi, ids in enumerate(in_ids):
                    rng = np.random.default_rng(
                        930_000 + int(snr) * 1000 + trial * 10000 + pi
                    )
                    y = cb[ids] + sigma * rng.normal(size=cb[ids].shape)
                    tt = time.perf_counter()
                    dec = soft_beam_decode_phrase(
                        y, cb, lm50, sigma,
                        lm_weight=LETTERS_LAMBDA,
                        beam_width=DEFAULT_BEAM_WIDTH,
                        top_k=DEFAULT_TOP_K,
                    )
                    lat.append((time.perf_counter() - tt) * 1000.0)
                    hits += int(np.sum(dec == ids))
                    tot += len(ids)
                    wc += float(np.sum(vocab.matrix[ids] * vocab.matrix[dec]))
                    dm = vocab.matrix[dec].mean(axis=0)
                    dn = float(np.linalg.norm(dm))
                    pc += float(in_means[pi] @ (dm / max(dn, 1e-12)))
                    pred, _ = classify_word_ids(dec, vocab, names, cents)
                    intent += int(pred == in_cats[pi])
                    nphr += 1
            lat = np.asarray(lat)
            out[f"{snr:.0f}"] = {
                "exact": hits / max(1, tot),
                "semantic_cosine": wc / max(1, tot),
                "phrase_cosine": pc / max(1, nphr),
                "intent_accuracy": intent / max(1, nphr),
                "latency_mean_ms": float(np.mean(lat)),
                "latency_p95_ms": float(np.percentile(lat, 95)),
            }
        return out

    float_metrics = eval_cb(pos50)
    deq50, int8_meta = _quantize_int8_codebook(pos50)
    int8_metrics = eval_cb(deq50)

    # Coarse-to-fine retrieval
    from sklearn.cluster import MiniBatchKMeans

    t_cluster = time.perf_counter()
    n_clusters = 128
    km = MiniBatchKMeans(
        n_clusters=n_clusters, random_state=0, batch_size=4096, n_init=3,
        max_iter=100,
    )
    labels = km.fit_predict(pos50.astype(np.float32))
    centroids = normalize_rows(km.cluster_centers_.astype(np.float64))
    members = [np.flatnonzero(labels == c).astype(np.int64) for c in range(n_clusters)]
    norms2 = np.sum(pos50 * pos50, axis=1)
    cluster_time = time.perf_counter() - t_cluster
    shortlist_results = {}
    for n_probe in (1, 2, 4):
        out = {}
        for snr in (6.0, 8.0, 12.0):
            sigma = float(snr_to_sigma(snr))
            hits = tot = intent = nphr = 0
            wc = pc = 0.0
            lat = []
            recalls = []
            ncands = []
            for trial in range(shortlist_trials):
                for pi, ids in enumerate(in_ids):
                    rng = np.random.default_rng(
                        940_000 + int(snr) * 1000 + trial * 10000 + pi
                    )
                    y = pos50[ids] + sigma * rng.normal(size=pos50[ids].shape)
                    tt = time.perf_counter()
                    dec, recall, navg = _decode_with_cluster_shortlist(
                        y, pos50, lm50, sigma, centroids, members,
                        n_probe=n_probe,
                        return_candidates=True,
                    )
                    lat.append((time.perf_counter() - tt) * 1000.0)
                    recalls.append(recall)
                    ncands.append(navg)
                    hits += int(np.sum(dec == ids))
                    tot += len(ids)
                    wc += float(np.sum(vocab.matrix[ids] * vocab.matrix[dec]))
                    dm = vocab.matrix[dec].mean(axis=0)
                    dn = float(np.linalg.norm(dm))
                    pc += float(in_means[pi] @ (dm / max(dn, 1e-12)))
                    pred, _ = classify_word_ids(dec, vocab, names, cents)
                    intent += int(pred == in_cats[pi])
                    nphr += 1
            lat = np.asarray(lat)
            out[f"{snr:.0f}"] = {
                "exact": hits / max(1, tot),
                "semantic_cosine": wc / max(1, tot),
                "phrase_cosine": pc / max(1, nphr),
                "intent_accuracy": intent / max(1, nphr),
                "latency_mean_ms": float(np.mean(lat)),
                "latency_p95_ms": float(np.percentile(lat, 95)),
                "topk_candidate_recall": float(np.mean(recalls)),
                "avg_candidates_per_word": float(np.mean(ncands)),
            }
        shortlist_results[f"probe_{n_probe}"] = out
        print(
            f"[E1b] shortlist probe={n_probe}: 6dB pc={out['6']['phrase_cosine']:.3f} "
            f"lat={out['6']['latency_mean_ms']:.2f}ms "
            f"recall={out['6']['topk_candidate_recall']:.3f}",
            file=sys.stderr, flush=True,
        )
    return {
        "scaling_configs": rows,
        "int8_codebook_N50k_S31": {"meta": int8_meta, "metrics": int8_metrics, "float_metrics": float_metrics},
        "coarse_to_fine_N50k_S31": {
            "n_clusters": n_clusters,
            "cluster_fit_seconds": cluster_time,
            "members_per_cluster_mean": float(np.mean([len(m) for m in members])),
            "results": shortlist_results,
        },
    }


# ---------------------------------------------------------------------------
# Independent held-out corpora (avoid exact overlap with LM corpus / phrase bank)
# ---------------------------------------------------------------------------
def build_independent_emergency_phrases() -> list[tuple[str, str]]:
    from .vocab_embeddings import load_phase2_vocab
    from .emergency_corpus import BUILTIN_CORPUS, PHRASE_BANK

    v = load_phase2_vocab()
    wset = set(v.words)
    cand = [
        ("MEDICAL", "urgent doctor needed injured patient"),
        ("MEDICAL", "stretcher team reached critical patient"),
        ("MEDICAL", "oxygen medicine send clinic now"),
        ("MEDICAL", "bleeding victim need ambulance rescue"),
        ("MEDICAL", "nurse check critical patient fever"),
        ("MEDICAL", "bandage treatment use on wound"),
        ("NAVIGATION", "convoy takes east trail toward harbor"),
        ("NAVIGATION", "bearing north from ridge base camp"),
        ("NAVIGATION", "route alternate through valley bridge open"),
        ("NAVIGATION", "patrol moving toward south sector zone"),
        ("NAVIGATION", "map coordinates show camp near creek"),
        ("NAVIGATION", "returning convoy approach west coast road"),
        ("SUPPLY", "clean water ration send to camp"),
        ("SUPPLY", "food package airdrop near base tent"),
        ("SUPPLY", "spare battery tools request delivery"),
        ("SUPPLY", "fuel generator supplies low need repair"),
        ("SUPPLY", "blanket clothing kit sent to shelter"),
        ("SUPPLY", "medical supplies contaminated need clean"),
        ("POWER_COMMS", "antenna link offline check generator"),
        ("POWER_COMMS", "radio channel signal lost weak"),
        ("POWER_COMMS", "solar charging battery backup online"),
        ("POWER_COMMS", "transmission failed antenna damaged repair"),
        ("POWER_COMMS", "telemetry sensor update status online"),
        ("POWER_COMMS", "generator voltage low check fuel"),
        ("HAZARD", "cyclone approaching coast port evacuate"),
        ("HAZARD", "wildfire smoke rising ridge valley"),
        ("HAZARD", "flood water rising road bridge"),
        ("HAZARD", "tornado danger camp shelter now"),
        ("HAZARD", "snow ice damage north route"),
        ("HAZARD", "storm wind damaged camp shelter"),
    ]
    corpus_set = set(BUILTIN_CORPUS)
    bank_set = {p for p, _ in PHRASE_BANK}
    out = []
    for cat, p in cand:
        toks = p.split()
        missing = [t for t in toks if t not in wset]
        if missing:
            raise RuntimeError(f"Independent phrase missing tokens {missing}: {p}")
        if p in corpus_set or p in bank_set:
            raise RuntimeError(f"Independent phrase overlaps existing corpus: {p}")
        out.append((p, cat))
    return out


def build_independent_ood_phrases(vocab, *, n_phrases: int = 18) -> list[str]:
    """Independent everyday-prose phrases using the Phase-2 vocabulary."""
    candidates = [
        "the family had dinner at home",
        "children play games in the garden",
        "she read a book after dinner",
        "we walk to the market on sunday",
        "friends met at the coffee shop",
        "the teacher read a story to students",
        "they listen to music at home",
        "the dog ran around the garden",
        "he has coffee with friends",
        "we watch a movie on the weekend",
        "the train arrived at the station early",
        "she has dinner with her family",
        "the sun is hot over the lake",
        "children ran near the beach",
        "the student wrote a letter to a friend",
        "we walk along the road to the shop",
        "the man opened the door and went out",
        "she put the book on the table",
        "the car stopped near the bridge",
        "the boy played with the dog",
    ]
    out = []
    for p in candidates:
        toks = p.split()
        if all(t in vocab.word_to_index for t in toks):
            out.append(p)
        if len(out) >= n_phrases:
            break
    if len(out) < n_phrases:
        raise RuntimeError(f"Only built {len(out)} independent OOD phrases")
    return out


def run_harder_corpus_eval(assets: dict, *, trials: int = 3) -> dict:
    print("[P1] independent held-out corpus evaluation ...", file=sys.stderr, flush=True)
    vocab = assets["vocab"]
    lm = assets["lm"]
    cb = assets["codebooks"]["antonym"].astype(np.float64)
    names, cents = assets["intent_names"], assets["intent_centroids"]
    indep = build_independent_emergency_phrases()
    phrases = [p for p, _ in indep]
    cats = [c for _, c in indep]
    ids = [np.asarray(vocab.indices(p), dtype=np.int64) for p in phrases]
    means = np.vstack([_phrase_mean(vocab, x) for x in ids])
    ood_phrases = build_independent_ood_phrases(vocab, n_phrases=20)
    ood_ids = [np.asarray(vocab.indices(p), dtype=np.int64) for p in ood_phrases]
    ood_means = np.vstack([_phrase_mean(vocab, x) for x in ood_ids])
    rows = []
    for si, snr in enumerate([6.0, 8.0, 12.0]):
        sigma = float(snr_to_sigma(snr))
        hits = tot = intent = nphr = 0
        wc = pc = 0.0
        ood_pc = 0.0
        ood_n = 0
        for trial in range(trials):
            for pi, pid in enumerate(ids):
                rng = np.random.default_rng(801_000 + si * 1000 + trial * 10000 + pi)
                y = cb[pid] + sigma * rng.normal(size=cb[pid].shape)
                dec = soft_beam_decode_phrase(
                    y, cb, lm, sigma,
                    lm_weight=LETTERS_LAMBDA,
                    beam_width=DEFAULT_BEAM_WIDTH,
                    top_k=DEFAULT_TOP_K,
                )
                hits += int(np.sum(dec == pid))
                tot += len(pid)
                wc += float(np.sum(vocab.matrix[pid] * vocab.matrix[dec]))
                dm = vocab.matrix[dec].mean(axis=0)
                dn = float(np.linalg.norm(dm))
                pc += float(means[pi] @ (dm / max(dn, 1e-12)))
                pred, _ = classify_word_ids(dec, vocab, names, cents)
                intent += int(pred == cats[pi])
                nphr += 1
            # independent OOD at same SNR, 1 pass per trial
            for pi, pid in enumerate(ood_ids):
                rng = np.random.default_rng(802_000 + si * 1000 + trial * 10000 + pi)
                y = cb[pid] + sigma * rng.normal(size=cb[pid].shape)
                dec = soft_beam_decode_phrase(
                    y, cb, lm, sigma,
                    lm_weight=LETTERS_LAMBDA,
                    beam_width=DEFAULT_BEAM_WIDTH,
                    top_k=DEFAULT_TOP_K,
                )
                dm = vocab.matrix[dec].mean(axis=0)
                dn = float(np.linalg.norm(dm))
                ood_pc += float(ood_means[pi] @ (dm / max(dn, 1e-12)))
                ood_n += 1
        rows.append(
            {
                "snr_db": float(snr),
                "intent_accuracy": intent / max(1, nphr),
                "phrase_cosine": pc / max(1, nphr),
                "exact": hits / max(1, tot),
                "semantic_cosine": wc / max(1, tot),
                "independent_ood_phrase_cosine": ood_pc / max(1, ood_n),
            }
        )
    return {
        "n_phrases": len(phrases),
        "phrases": phrases,
        "categories": cats,
        "n_ood": len(ood_phrases),
        "ood_phrases": ood_phrases,
        "trials": trials,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Leave-out antonym generalization
# ---------------------------------------------------------------------------
def run_leaveout_antonym(assets: dict, *, holdout_every: int = 5) -> dict:
    print("[P2] leave-out antonym generalization ...", file=sys.stderr, flush=True)
    from .antonym_lexicon import ANTONYM_PAIRS
    from .constellations_v2 import critical_mask_for_vocab
    from .constellations_v3 import optimize_antonym_sphere
    from .constellations import neighbor_metrics

    vocab = assets["vocab"]
    pairs_all = list(ANTONYM_PAIRS)
    # deterministic holdout of every 5th pair (18 pairs)
    test_pairs = [p for i, p in enumerate(pairs_all) if i % holdout_every == 0]
    train_pairs = [p for i, p in enumerate(pairs_all) if i % holdout_every != 0]
    def idx_pairs(ps):
        out = []
        for a, b in ps:
            ia, ib = vocab.index(a), vocab.index(b)
            if ia is not None and ib is not None:
                out.append((ia, ib))
        return np.asarray(out, dtype=np.int64)
    train_idx = idx_pairs(train_pairs)
    test_idx = idx_pairs(test_pairs)
    weighted = assets["codebooks"]["weighted"].astype(np.float64)
    crit = critical_mask_for_vocab(vocab.words)
    t0 = time.time()
    pos = optimize_antonym_sphere(
        vocab.matrix,
        pair_indices=train_idx,
        dim=8,
        critical_mask=crit,
        critical_weight=2.5,
        delta=1.9,
        lambda_ant=2.0,
        steps=80,
        lr=0.015,
        top_k=8,
        lambda_attr=2.0,
        lambda_rep=20.0,
        seed=2,
        init=weighted.astype(np.float32),
    )
    pos = np.asarray(pos, dtype=np.float64)
    def ang(cb, idx):
        d = np.sum(cb[idx[:, 0]] * cb[idx[:, 1]], axis=1)
        return np.degrees(np.arccos(np.clip(d, -1, 1)))
    def stats(a):
        return {
            "n_pairs": int(len(a)),
            "mean_deg": float(np.mean(a)),
            "median_deg": float(np.median(a)),
            "min_deg": float(np.min(a)),
            "max_deg": float(np.max(a)),
            "frac_gt_90": float(np.mean(a > 90.0)),
            "frac_gt_120": float(np.mean(a > 120.0)),
        }
    glove = np.vstack([vocab.matrix])
    return {
        "holdout_every": int(holdout_every),
        "n_train_pairs": int(len(train_idx)),
        "n_test_pairs": int(len(test_idx)),
        "train_seconds": float(time.time() - t0),
        "train_pairs": train_pairs,
        "test_pairs": test_pairs,
        "geometry": {
            "weighted_train": stats(ang(weighted, train_idx)),
            "weighted_test_heldout": stats(ang(weighted, test_idx)),
            "antonym_train_pairs": stats(ang(pos, train_idx)),
            "antonym_test_heldout": stats(ang(pos, test_idx)),
            "all88_reference": stats(
                ang(assets["codebooks"]["antonym"].astype(np.float64), idx_pairs(pairs_all))
            ),
        },
        "pos_top6_cos": float(neighbor_metrics(pos, vocab.matrix, k=6)["top6_neighbor_cosine"]),
    }


# ---------------------------------------------------------------------------
# Rate-adaptive variable-dimension experiment at N=2k
# ---------------------------------------------------------------------------
def run_rate_adaptive_n2k(*, trials: int = 3) -> dict:
    print("[P2] rate-adaptive variable-dimension (N=2k S7/S15/S31) ...", file=sys.stderr, flush=True)
    master = load_master_assets()
    phase2 = load_phase2_vocab()
    vocab = build_nested_vocab(2000, master, phase2)
    from .emergency_corpus import PHRASE_BANK
    from .antonym_lexicon import pair_indices
    from .constellations_v2 import critical_mask_for_vocab
    from .intent_eval import build_category_centroids, classify_word_ids

    pairs = pair_indices(vocab)
    crit = critical_mask_for_vocab(vocab.words)
    lm = FallbackNgramLM(vocab.words)
    names, cents = build_category_centroids(vocab)
    in_phrases = [p for p, _ in PHRASE_BANK]
    cats = [c for _, c in PHRASE_BANK]
    ids_list = [np.asarray(vocab.indices(p), dtype=np.int64) for p in in_phrases]
    means = np.vstack([_phrase_mean(vocab, x) for x in ids_list])
    dims = [7, 15, 31]
    pos = {}
    geom = {}
    for d in dims:
        p, _info = _get_or_build_exp1_positions(vocab, 2000, d, pair_idx=pairs, crit_mask=crit)
        pos[d] = p
        geom[d] = scaled_geometry_metrics(p, vocab.matrix, pairs, k=6, query_size=2000, seed=7)
    snrs = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    rows = []
    for si, snr in enumerate(snrs):
        sigma = float(snr_to_sigma(snr))
        per_d = {}
        for d in dims:
            hits = tot = intent = nphr = 0
            wc = pc = 0.0
            lats = []
            for trial in range(trials):
                for pi, pid in enumerate(ids_list):
                    rng = np.random.default_rng(830_000 + si * 1000 + trial * 10000 + pi)
                    y = pos[d][pid] + sigma * rng.normal(size=pid.shape and pos[d][pid].shape)
                    t0 = time.perf_counter()
                    dec = soft_beam_decode_phrase(
                        y, pos[d], lm, sigma,
                        lm_weight=LETTERS_LAMBDA,
                        beam_width=DEFAULT_BEAM_WIDTH,
                        top_k=DEFAULT_TOP_K,
                    )
                    lats.append((time.perf_counter() - t0) * 1000.0)
                    hits += int(np.sum(dec == pid))
                    tot += len(pid)
                    wc += float(np.sum(vocab.matrix[pid] * vocab.matrix[dec]))
                    dm = vocab.matrix[dec].mean(axis=0)
                    dn = float(np.linalg.norm(dm))
                    pc += float(means[pi] @ (dm / max(dn, 1e-12)))
                    pred, _ = classify_word_ids(dec, vocab, names, cents)
                    intent += int(pred == cats[pi])
                    nphr += 1
            lat = np.asarray(lats)
            per_d[str(d)] = {
                "sphere_dim": d,
                "real_dim": d + 1,
                "complex_uses": (d + 1) / 2.0,
                "effective_bpcu": math.log2(2000) / ((d + 1) / 2.0),
                "intent_accuracy": intent / max(1, nphr),
                "phrase_cosine": pc / max(1, nphr),
                "exact": hits / max(1, tot),
                "semantic_cosine": wc / max(1, tot),
                "latency_mean_ms": float(np.mean(lat)),
            }
        # simple utility policy: choose minimum d whose phrase cosine is within
        # 0.02 of the best d at this SNR (bandwidth/latency-aware), unless
        # intent target is missed.
        best_pc = max(per_d[str(d)]["phrase_cosine"] for d in dims)
        adaptive_d = min(
            [d for d in dims if best_pc - per_d[str(d)]["phrase_cosine"] <= 0.02]
        )
        rows.append(
            {
                "snr_db": float(snr),
                "by_dim": per_d,
                "adaptive_policy_dim": int(adaptive_d),
                "adaptive_policy_metrics": per_d[str(adaptive_d)],
            }
        )
    return {
        "N": 2000,
        "trials": trials,
        "geometry": {str(d): geom[d] for d in dims},
        "rows": rows,
        "policy": "smallest d in {7,15,31} with phrase_cosine within 0.02 of best at that SNR",
    }


# ---------------------------------------------------------------------------
# Improved E4 software RF loopback (per-word fading, CI, pilot overhead, median EVM)
# ---------------------------------------------------------------------------
def run_exp4_v2(assets: dict, *, trials: int = 8) -> dict:
    print("[P1] improved software RF loopback ...", file=sys.stderr, flush=True)
    from .rf_loopback import evaluate_rf_loopback
    from .emergency_corpus import PHRASE_BANK

    vocab = assets["vocab"]
    cb = assets["codebooks"]["antonym"].astype(np.float64)
    lm = assets["lm"]
    phrases = [p for p, _ in PHRASE_BANK]
    cats = [c for _, c in PHRASE_BANK]
    ids = [np.asarray(vocab.indices(p), dtype=np.int64) for p in phrases]
    means = np.vstack([_phrase_mean(vocab, x) for x in ids])
    names, cents = assets["intent_names"], assets["intent_centroids"]
    out = {
        "trials": int(trials),
        "hardware_note": (
            "Software CPU waveform/impairment loopback only; no physical SDR attached. "
            "Rectangular pulse, 8 samples/symbol, pilot preamble (8 QPSK symbols), CFO, "
            "fractional timing, phase noise, Rayleigh flat fading (quasi-static and per-word), "
            "burst deep fade, AGC, 8-bit ADC, pilot-based timing/CFO/CSI estimation."
        ),
    }
    out["ideal"] = evaluate_rf_loopback(
        vocab, cb, lm, ids, means, categories=cats,
        intent_names=names, intent_centroids=cents,
        snrs=[4.0, 6.0, 8.0, 10.0, 12.0], trials=trials,
        impaired=False, rayleigh=False, per_word_fading=False,
        seed_base=860_000, n_boot=1000,
    )
    out["impaired_flat"] = evaluate_rf_loopback(
        vocab, cb, lm, ids, means, categories=cats,
        intent_names=names, intent_centroids=cents,
        snrs=[4.0, 6.0, 8.0, 10.0, 12.0], trials=trials,
        impaired=True, rayleigh=True, per_word_fading=False,
        seed_base=870_000, n_boot=1000,
    )
    out["impaired_per_word_fading"] = evaluate_rf_loopback(
        vocab, cb, lm, ids, means, categories=cats,
        intent_names=names, intent_centroids=cents,
        snrs=[4.0, 6.0, 8.0, 10.0, 12.0], trials=trials,
        impaired=True, rayleigh=True, per_word_fading=True,
        seed_base=875_000, n_boot=1000,
    )
    out["burst_6dB_per_word"] = evaluate_rf_loopback(
        vocab, cb, lm, ids, means, categories=cats,
        intent_names=names, intent_centroids=cents,
        snrs=[6.0], trials=trials,
        impaired=True, rayleigh=True, per_word_fading=True, burst=True,
        seed_base=878_000, n_boot=1000,
    )
    # Component ablation at 6 dB with same seed/protocol.
    import src.rf_loopback as rfl
    variants = {
        "no_sync_impairments": dict(
            cfo_cycles_per_symbol=0.0, timing_offset_samples=0.0,
            phase_noise_std_per_symbol=0.0, rayleigh=False, adc_bits=None,
        ),
        "sync_only": dict(rayleigh=False, adc_bits=None),
        "rayleigh_only": dict(
            cfo_cycles_per_symbol=0.0, timing_offset_samples=0.0,
            phase_noise_std_per_symbol=0.0, rayleigh=True, adc_bits=None,
        ),
        "adc_and_phase_only": dict(
            cfo_cycles_per_symbol=0.0, timing_offset_samples=0.0,
            phase_noise_std_per_symbol=0.006, rayleigh=False, adc_bits=8,
        ),
    }
    comp = []
    for name, kw in variants.items():
        exact_a = np.zeros((3, len(ids)))
        pc_a = np.zeros_like(exact_a)
        int_a = np.zeros_like(exact_a)
        evm_a = np.zeros_like(exact_a)
        for trial in range(3):
            for pi, pid in enumerate(ids):
                rng = np.random.default_rng(862_000 + trial * 10000 + pi)
                res = rfl.rf_loopback_transmit_receive(
                    cb, pid, lm, 6.0, rng,
                    impaired=True, rayleigh=kw.get("rayleigh", True),
                    per_word_fading=kw.get("per_word_fading", False),
                    burst=False, lm_weight=LETTERS_LAMBDA,
                    **{k: v for k, v in kw.items() if k not in ("rayleigh", "per_word_fading")},
                )
                dec = np.asarray(res["decoded"], dtype=np.int64)
                exact_a[trial, pi] = np.sum(dec == pid) / max(1, len(pid))
                dm = vocab.matrix[dec].mean(axis=0)
                dn = float(np.linalg.norm(dm))
                pc_a[trial, pi] = float(means[pi] @ (dm / max(dn, 1e-12)))
                pred, _ = classify_word_ids(dec, vocab, names, cents)
                int_a[trial, pi] = float(pred == cats[pi])
                evm_a[trial, pi] = res["evm"]
        comp.append(
            {
                "variant": name,
                "snr_db": 6.0,
                "exact": float(np.mean(exact_a)),
                "phrase_cosine": float(np.mean(pc_a)),
                "intent_accuracy": float(np.mean(int_a)),
                "evm_median": float(np.median(evm_a)),
                "evm_rms": float(np.sqrt(np.mean(np.square(evm_a)))),
            }
        )
    out["component_ablation_6dB"] = comp
    return out


# ---------------------------------------------------------------------------
# Pretrained small causal LM (distilgpt2) evaluation
# ---------------------------------------------------------------------------
def run_pretrained_lm_eval(assets: dict, *, model_name: str = "distilgpt2") -> dict:
    print(f"[P1] pretrained LM evaluation ({model_name}) ...", file=sys.stderr, flush=True)
    from .compact_neural_lm import CompactNeuralLM, load_prose_text
    from .lm_scorer import GPT2LMScorer
    from .post_letters_eval import _eval_lm_on_phrases
    from .semantic_receiver import soft_beam_decode_phrase
    from .emergency_corpus import PHRASE_BANK
    from .ood_corpus import ADVERSARIAL_PHRASES, ADVERSARIAL_SPECS

    vocab = assets["vocab"]
    cb = assets["codebooks"]["antonym"].astype(np.float64)
    in_phrases = [p for p, _ in PHRASE_BANK]
    in_cats = [c for _, c in PHRASE_BANK]
    in_ids = [np.asarray(vocab.indices(p), dtype=np.int64) for p in in_phrases]
    in_means = np.vstack([_phrase_mean(vocab, x) for x in in_ids])
    adv_ids = [np.asarray(vocab.indices(p), dtype=np.int64) for p in ADVERSARIAL_PHRASES]
    adv_means = np.vstack([_phrase_mean(vocab, x) for x in adv_ids])
    amap, signs = assets["antonym_map"], assets["polarity_signs"]
    names, cents = assets["intent_names"], assets["intent_centroids"]

    t0 = time.perf_counter()
    gpt = GPT2LMScorer(vocab.words, model_name=model_name, quantize=False)
    load_s = time.perf_counter() - t0
    # Quantized latency on a tiny subset (dynamic int8 in this torch build is
    # slower than fp32 on CPU, so measure it separately rather than running the
    # full sweep).
    qinfo = {}
    try:
        t1 = time.perf_counter()
        gpt_q = GPT2LMScorer(vocab.words, model_name=model_name, quantize=True)
        q_load = time.perf_counter() - t1
        sigma6 = float(snr_to_sigma(6.0))
        rng = np.random.default_rng(660_001)
        y = cb[in_ids[0]] + sigma6 * rng.normal(size=cb[in_ids[0]].shape)
        t2 = time.perf_counter()
        soft_beam_decode_phrase(
            y, cb, gpt_q, sigma6, lm_weight=LETTERS_LAMBDA,
            beam_width=DEFAULT_BEAM_WIDTH, top_k=DEFAULT_TOP_K,
        )
        q_lat = (time.perf_counter() - t2) * 1000.0
        qinfo = {"load_seconds": q_load, "one_phrase_latency_ms": q_lat, "backend": gpt_q.backend_name}
        del gpt_q
    except Exception as exc:
        qinfo = {"error": f"{type(exc).__name__}: {exc}"}

    compact = CompactNeuralLM(
        vocab.words, vocab.matrix,
        context_len=3, hidden_dim=64, unigram_mix=0.08,
        prose_text=load_prose_text(), emergency_repeat=12,
        prose_token_cap=6000, epochs=8, batch_size=256,
        lr=3e-3, weight_decay=2e-4, seed=42, train=True,
    )
    models = {
        "fallback_ngram": assets["lm"],
        "compact_neural_f32": compact,
        "distilgpt2_fp32": gpt,
    }
    sweeps = {}
    for key, lm in models.items():
        snrs = [6.0, 8.0, 12.0] if key == "distilgpt2_fp32" else SNRS
        sweeps[key] = _eval_lm_on_phrases(
            vocab, lm, cb, in_ids, in_cats, in_means,
            adv_ids, adv_means, ADVERSARIAL_SPECS, amap, signs,
            names, cents,
            snrs=snrs,
            trials=1 if key == "distilgpt2_fp32" else 3,
            seed_base=605_000,
            lam=LETTERS_LAMBDA,
            include_adv=True,
        )
        print(f"[P1] pretrained suite {key} done", file=sys.stderr, flush=True)

    # Lambda calibration for distilgpt2 at 6 dB on 8 phrases (1 trial)
    from .semantic_receiver import soft_beam_decode_phrase
    lam_rows = []
    for lam in (0.25, 0.5, 1.0, 2.0):
        hits = tot = intent = nphr = 0
        pc = 0.0
        for pi in range(8):
            ids = in_ids[pi]
            rng = np.random.default_rng(670_500 + pi)
            sigma = float(snr_to_sigma(6.0))
            y = cb[ids] + sigma * rng.normal(size=cb[ids].shape)
            dec = soft_beam_decode_phrase(
                y, cb, gpt, sigma, lm_weight=lam,
                beam_width=DEFAULT_BEAM_WIDTH, top_k=DEFAULT_TOP_K,
            )
            hits += int(np.sum(dec == ids))
            tot += len(ids)
            dm = vocab.matrix[dec].mean(axis=0)
            dn = float(np.linalg.norm(dm))
            pc += float(in_means[pi] @ (dm / max(dn, 1e-12)))
            pred, _ = classify_word_ids(dec, vocab, names, cents)
            intent += int(pred == in_cats[pi])
            nphr += 1
        lam_rows.append(
            {
                "lm": "distilgpt2_fp32",
                "lambda": lam,
                "intent_accuracy": intent / max(1, nphr),
                "phrase_cosine": pc / max(1, nphr),
                "exact": hits / max(1, tot),
            }
        )

    # High-SNR 20 dB guard on 10 phrases (1 trial)
    guard = {}
    for key in ("fallback_ngram", "compact_neural_f32", "distilgpt2_fp32"):
        lm = models[key]
        n_phr = 10 if key == "distilgpt2_fp32" else len(in_ids)
        rows = []
        sigma = float(snr_to_sigma(20.0))
        hits = tot = intent = 0
        pc = 0.0
        for pi in range(n_phr):
            ids = in_ids[pi]
            rng = np.random.default_rng(680_000 + pi)
            y = cb[ids] + sigma * rng.normal(size=cb[ids].shape)
            dec = soft_beam_decode_phrase(
                y, cb, lm, sigma, lm_weight=LETTERS_LAMBDA,
                beam_width=DEFAULT_BEAM_WIDTH, top_k=DEFAULT_TOP_K,
            )
            hits += int(np.sum(dec == ids))
            tot += len(ids)
            dm = vocab.matrix[dec].mean(axis=0)
            dn = float(np.linalg.norm(dm))
            pc += float(in_means[pi] @ (dm / max(dn, 1e-12)))
            pred, _ = classify_word_ids(dec, vocab, names, cents)
            intent += int(pred == in_cats[pi])
        guard[key] = {
            "n_phrases": n_phr,
            "intent_accuracy": intent / max(1, n_phr),
            "phrase_cosine": pc / max(1, n_phr),
            "exact": hits / max(1, tot),
        }

    # Independent 10 emergency phrases at 6 dB for pretrained (1 trial)
    from .priority_followups import build_independent_emergency_phrases
    indep = build_independent_emergency_phrases()[:10]
    ind_ids = [np.asarray(vocab.indices(p), dtype=np.int64) for p, _ in indep]
    ind_means = np.vstack([_phrase_mean(vocab, x) for x in ind_ids])
    ind_cats = [c for _, c in indep]
    ind_rows = []
    for key in ("fallback_ngram", "compact_neural_f32", "distilgpt2_fp32"):
        lm = models[key]
        hits = tot = intent = 0
        pc = 0.0
        sigma = float(snr_to_sigma(6.0))
        for pi, ids in enumerate(ind_ids):
            rng = np.random.default_rng(690_000 + pi)
            y = cb[ids] + sigma * rng.normal(size=cb[ids].shape)
            dec = soft_beam_decode_phrase(
                y, cb, lm, sigma, lm_weight=LETTERS_LAMBDA,
                beam_width=DEFAULT_BEAM_WIDTH, top_k=DEFAULT_TOP_K,
            )
            hits += int(np.sum(dec == ids))
            tot += len(ids)
            dm = vocab.matrix[dec].mean(axis=0)
            dn = float(np.linalg.norm(dm))
            pc += float(ind_means[pi] @ (dm / max(dn, 1e-12)))
            pred, _ = classify_word_ids(dec, vocab, names, cents)
            intent += int(pred == ind_cats[pi])
        ind_rows.append(
            {
                "lm": key,
                "n_phrases": len(ind_ids),
                "intent_accuracy": intent / max(1, len(ind_ids)),
                "phrase_cosine": pc / max(1, len(ind_ids)),
                "exact": hits / max(1, tot),
            }
        )
    return {
        "model_name": model_name,
        "load_seconds": load_s,
        "n_parameters": gpt.n_parameters,
        "state_dict_bytes": gpt.state_bytes,
        "quantized_probe": qinfo,
        "models": list(models.keys()),
        "sweeps": sweeps,
        "lambda_calibration_6dB_8phrases": lam_rows,
        "high_snr_20dB_guard": guard,
        "independent_emergency_6dB_10phrases": ind_rows,
    }


# ---------------------------------------------------------------------------
# P2: full 50k OOD / independent-corpus evaluation
# ---------------------------------------------------------------------------
def run_exp1_ood_full(*, trials: int = 2) -> dict:
    print("[P2] full 50k OOD & independent corpus ...", file=sys.stderr, flush=True)
    from .emergency_corpus import PHRASE_BANK
    from .ood_corpus import OOD_PHRASES
    from .antonym_lexicon import pair_indices
    from .constellations_v2 import critical_mask_for_vocab
    from .intent_eval import build_category_centroids, classify_word_ids

    master = load_master_assets()
    phase2 = load_phase2_vocab()
    configs = [(2000, 15), (10000, 15), (50000, 31)]
    out = {}
    for n, d in configs:
        vocab = build_nested_vocab(n, master, phase2)
        pairs = pair_indices(vocab)
        crit = critical_mask_for_vocab(vocab.words)
        pos, _ = _get_or_build_exp1_positions(vocab, n, d, pair_idx=pairs, crit_mask=crit)
        lm = FallbackNgramLM(vocab.words)
        names, cents = build_category_centroids(vocab)
        ood_ids = [np.asarray(vocab.indices(p), dtype=np.int64) for p in OOD_PHRASES]
        ood_means = np.vstack([_phrase_mean(vocab, x) for x in ood_ids])
        indep = build_independent_emergency_phrases()
        ind_phrases = [p for p, _ in indep]
        ind_cats = [c for _, c in indep]
        ind_ids = [np.asarray(vocab.indices(p), dtype=np.int64) for p in ind_phrases]
        ind_means = np.vstack([_phrase_mean(vocab, x) for x in ind_ids])
        rows = []
        for si, snr in enumerate([6.0, 8.0, 12.0]):
            sigma = float(snr_to_sigma(snr))
            ood_pc = 0.0
            ood_n = 0
            ind_hits = ind_tot = ind_intent = ind_n = 0
            ind_wc = ind_pc = 0.0
            for trial in range(trials):
                for pi, pid in enumerate(ood_ids):
                    rng = np.random.default_rng(950_000 + si * 1000 + trial * 10000 + pi)
                    y = pos[pid] + sigma * rng.normal(size=pos[pid].shape)
                    dec = soft_beam_decode_phrase(
                        y, pos, lm, sigma,
                        lm_weight=LETTERS_LAMBDA,
                        beam_width=DEFAULT_BEAM_WIDTH,
                        top_k=DEFAULT_TOP_K,
                    )
                    dm = vocab.matrix[dec].mean(axis=0)
                    dn = float(np.linalg.norm(dm))
                    ood_pc += float(ood_means[pi] @ (dm / max(dn, 1e-12)))
                    ood_n += 1
                for pi, pid in enumerate(ind_ids):
                    rng = np.random.default_rng(960_000 + si * 1000 + trial * 10000 + pi)
                    y = pos[pid] + sigma * rng.normal(size=pos[pid].shape)
                    dec = soft_beam_decode_phrase(
                        y, pos, lm, sigma,
                        lm_weight=LETTERS_LAMBDA,
                        beam_width=DEFAULT_BEAM_WIDTH,
                        top_k=DEFAULT_TOP_K,
                    )
                    ind_hits += int(np.sum(dec == pid))
                    ind_tot += len(pid)
                    ind_wc += float(np.sum(vocab.matrix[pid] * vocab.matrix[dec]))
                    dm = vocab.matrix[dec].mean(axis=0)
                    dn = float(np.linalg.norm(dm))
                    ind_pc += float(ind_means[pi] @ (dm / max(dn, 1e-12)))
                    pred, _ = classify_word_ids(dec, vocab, names, cents)
                    ind_intent += int(pred == ind_cats[pi])
                    ind_n += 1
            rows.append(
                {
                    "snr_db": float(snr),
                    "existing_ood_phrase_cosine": ood_pc / max(1, ood_n),
                    "independent_emergency_intent": ind_intent / max(1, ind_n),
                    "independent_emergency_phrase_cosine": ind_pc / max(1, ind_n),
                    "independent_emergency_exact": ind_hits / max(1, ind_tot),
                    "independent_emergency_semantic_cosine": ind_wc / max(1, ind_tot),
                }
            )
        out[str(n)] = {"sphere_dim": d, "rows": rows}
    return {"trials": trials, "results": out}
