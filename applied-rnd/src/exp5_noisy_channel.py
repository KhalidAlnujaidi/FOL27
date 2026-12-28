"""Experiment 5: PSK / Gaussian phase-noise channel benchmark.

Two levels of phase-noise evaluation are reported:

1. Word-level circle constellations (spacing 2*pi/N): noise is added to the
   word's phase angle and decoded to the nearest word phase.  This reveals how
   ordering (alphabetical vs semantic) affects meaning decay when exact word
   recovery breaks down.  ASCII is compared at equivalent AWGN SNR, where
   SNR = Es/N0 ~= 1/(2*sigma^2) and BPSK bit error probability is Q(1/sigma).

2. Faithful 64-bit packed triplet ticks: a 64-bit angle has ~3.4e-19 rad
   spacing.  Applying sigma in [1e-6, 1e-1] rad to the raw packed tick destroys
   all 64 bits at the very first probe.  We measure it explicitly to expose
   that the ~12 guard bits protect arithmetic drift, not analog channel noise.
"""
from __future__ import annotations

import math

import numpy as np

from .baseline import EqualArcCircleCodec
from .common import FULL_TICKS, TWO_PI, VOCAB_SIZE, load_prose, load_vocab, tokenize_words
from .embeddings import get_semantic_context
from .exp4_sphere_encoding import circle_decode

SIGMAS = np.logspace(-6, -1, 11)


def bit_error_probability(sigma: float) -> float:
    """BPSK/QPSK bit error probability at equivalent SNR = 1/(2*sigma^2)."""
    if sigma <= 0:
        return 0.0
    return 0.5 * math.erfc(1.0 / (sigma * math.sqrt(2.0)))


def _circle_channel(
    positions: np.ndarray,
    order_emb: np.ndarray,
    sigmas: np.ndarray,
    rng: np.random.Generator,
    *,
    n: int,
    reps: int,
) -> tuple[list[float], list[float]]:
    exact, semantic = [], []
    base_pos = np.tile(positions, reps)
    base_emb = np.tile(order_emb[positions], (reps, 1))
    angles = TWO_PI * base_pos / n
    for sigma in sigmas:
        noise = rng.normal(size=base_pos.shape[0]) * sigma
        dec = circle_decode(angles + noise, n)
        exact.append(float(np.mean(dec == base_pos)))
        dec_emb = order_emb[dec]
        semantic.append(float(np.mean(np.sum(base_emb * dec_emb, axis=1))))
    return exact, semantic


def _ascii_channel(
    words: list[str],
    emb,
    sigmas: np.ndarray,
    rng: np.random.Generator,
    *,
    reps: int,
) -> dict:
    exact_curve, semantic_curve, ber_curve = [], [], []
    orig_vecs = [emb.vector(w) for w in words]
    for sigma in sigmas:
        p = bit_error_probability(float(sigma))
        ber_curve.append(float(p))
        if p <= 0.0:
            exact_curve.append(1.0)
            semantic_curve.append(1.0)
            continue
        total_bits = 0
        flipped_bits = 0
        exact_words = 0
        total_words = 0
        cos_sum = 0.0
        for _ in range(reps):
            for word, orig_vec in zip(words, orig_vecs):
                bs = bytearray(word.encode("utf-8"))
                changed = False
                for bi in range(len(bs)):
                    b = bs[bi]
                    for bit in range(8):
                        total_bits += 1
                        if rng.random() < p:
                            b ^= 1 << bit
                            flipped_bits += 1
                            changed = True
                    bs[bi] = b
                total_words += 1
                if not changed:
                    exact_words += 1
                    cos_sum += 1.0
                    continue
                try:
                    corrupted = bytes(bs).decode("utf-8")
                except UnicodeDecodeError:
                    corrupted = bytes(bs).decode("latin-1")
                j = emb.index(corrupted)
                if j is not None:
                    cos_sum += float(np.dot(orig_vec, emb.matrix[j]))
        exact_curve.append(exact_words / max(1, total_words))
        semantic_curve.append(cos_sum / max(1, total_words))
        ber_curve[-1] = flipped_bits / max(1, total_bits)
    return {
        "exact": exact_curve,
        "semantic_cosine": semantic_curve,
        "bit_error_rate": ber_curve,
    }


def _packed_tick_collapse(sigmas: np.ndarray, num_triplets: int = 128) -> dict:
    words = load_vocab(VOCAB_SIZE)
    common_set = set(words[:50000])
    tokens = [w for w in tokenize_words(load_prose()) if w in common_set]
    rng = np.random.default_rng(123)
    starts = rng.integers(0, max(1, len(tokens) - 2), size=num_triplets)
    word_to_idx = {w: i for i, w in enumerate(words)}
    triplets = [
        [word_to_idx[tokens[int(s)]], word_to_idx[tokens[int(s) + 1]], word_to_idx[tokens[int(s) + 2]]]
        for s in starts
    ]
    codec = EqualArcCircleCodec(VOCAB_SIZE, 3)
    ticks = [codec.encode_triplet(t) for t in triplets]
    ticks_arr = np.asarray(ticks, dtype=np.float64)
    angles = TWO_PI * ticks_arr / FULL_TICKS
    exact_curve = []
    for sigma in sigmas:
        noise = rng.normal(size=len(ticks)) * sigma
        noisy_angles = (angles + noise) % TWO_PI
        noisy_ticks = np.rint(noisy_angles / TWO_PI * FULL_TICKS).astype(object)
        exact = 0
        for orig, nt in zip(triplets, noisy_ticks):
            tick_i = int(nt) % FULL_TICKS
            if codec.decode_triplet(tick_i) == orig:
                exact += 1
        exact_curve.append(exact / len(triplets))
    return {
        "exact": exact_curve,
        "num_triplets": num_triplets,
        "guard_phase_rad": TWO_PI * codec.guard_ticks / FULL_TICKS,
        "word_slot_phase_rad": TWO_PI / VOCAB_SIZE,
    }


def run(
    n_semantic: int = 25_000,
    num_words: int = 400,
    reps: int = 3,
    seed: int = 11,
) -> dict:
    ctx = get_semantic_context(n_semantic)
    rng = np.random.default_rng(seed)
    base_idx = rng.choice(n_semantic, size=num_words, replace=False)
    sampled_words = [ctx["base_words"][int(i)] for i in base_idx]

    positions = {
        "baseline_equal_arc": np.asarray(
            [ctx["word_to_alpha"][w] for w in sampled_words], dtype=np.int64
        ),
        "semantic_circle": np.asarray(
            [ctx["word_to_sem"][w] for w in sampled_words], dtype=np.int64
        ),
    }
    order_embs = {
        "baseline_equal_arc": ctx["emb_alpha"],
        "semantic_circle": ctx["emb_sem"],
    }
    emb_base = ctx["embeddings"]

    sigmas = SIGMAS
    results = {
        "n_semantic": n_semantic,
        "num_words": num_words,
        "reps": reps,
        "sigmas": [float(s) for s in sigmas],
        "baseline_equal_arc": {},
        "semantic_circle": {},
        "ascii": {},
        "packed_64bit_baseline": {},
    }
    for label in ("baseline_equal_arc", "semantic_circle"):
        exact, sem = _circle_channel(
            positions[label],
            order_embs[label],
            sigmas,
            rng,
            n=n_semantic,
            reps=reps,
        )
        results[label] = {"exact": exact, "semantic_cosine": sem}

    # Use the semantic ordering's base word order irrelevant for ASCII: same
    # sampled words are corrupted byte-wise.
    results["ascii"] = _ascii_channel(
        sampled_words, emb_base, sigmas, rng, reps=reps
    )
    results["packed_64bit_baseline"] = _packed_tick_collapse(sigmas)

    # Quick summary indices for plotting/reporting.
    results["metadata"] = {
        "word_spacing_rad": TWO_PI / n_semantic,
        "ascii_snr_db_at_sigma_1e-3": 10.0
        * math.log10(1.0 / (2.0 * (1e-3) ** 2)),
        "ascii_bit_error_at_sigma_1e-1": bit_error_probability(1e-1),
        "packed_64bit_guard_phase_rad": results["packed_64bit_baseline"][
            "guard_phase_rad"
        ],
    }
    return results


def print_report(res: dict) -> str:
    sig = res["sigmas"]

    def idx(target):
        return min(range(len(sig)), key=lambda i: abs(sig[i] - target))

    i1 = idx(3e-4)
    i2 = idx(1e-2)
    b = res["baseline_equal_arc"]
    s = res["semantic_circle"]
    a = res["ascii"]
    p = res["packed_64bit_baseline"]
    return "\n".join(
        [
            "## Experiment 5 — Noisy PSK Channel",
            "",
            f"- At σ={sig[i1]:.1e} rad (around word-spacing transition): exact "
            f"baseline {100*b['exact'][i1]:.1f}%, semantic {100*s['exact'][i1]:.1f}%, "
            f"ASCII {100*a['exact'][i1]:.1f}%; semantic cosine "
            f"{b['semantic_cosine'][i1]:.3f} / {s['semantic_cosine'][i1]:.3f} / "
            f"{a['semantic_cosine'][i1]:.3f}",
            f"- At σ={sig[i2]:.1e} rad: exact baseline {100*b['exact'][i2]:.1f}%, "
            f"semantic {100*s['exact'][i2]:.1f}%, ASCII {100*a['exact'][i2]:.1f}%; "
            f"semantic cosine {b['semantic_cosine'][i2]:.3f} / "
            f"{s['semantic_cosine'][i2]:.3f} / {a['semantic_cosine'][i2]:.3f}",
            f"- Packed 64-bit triplet tick exact recovery: "
            f"{100*max(p['exact']):.1f}% across the entire sweep "
            f"(guard phase width ≈ {p['guard_phase_rad']:.2e} rad).",
        ]
    )


if __name__ == "__main__":
    import json

    from .common import jsonable

    print(json.dumps(jsonable(run()), indent=2))
