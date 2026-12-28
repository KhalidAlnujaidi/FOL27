"""Experiment 1: semantic ordering on the equal-arc 64-bit circle."""
from __future__ import annotations

import numpy as np

from .baseline import EqualArcCircleCodec
from .common import load_prose, tokenize_words
from .embeddings import get_semantic_context, neighbor_cosine

SAMPLE_PHRASES = [
    "circle of life",
    "deep learning geometry",
    "the king and queen ruled the kingdom",
]
DRIFT_SLOTS = [1, 2, 3, 5, 10, 20, 50, 100]


def _sample_triplets(ctx: dict, words: set[str], num_triplets: int = 800, seed: int = 42):
    tokens = [w for w in tokenize_words(load_prose()) if w in words]
    rng = np.random.default_rng(seed)
    if len(tokens) >= 3:
        starts = rng.integers(0, len(tokens) - 2, size=num_triplets)
        triplets = [tuple(tokens[int(i) : int(i) + 3]) for i in starts]
    else:
        triplets = []
    for phrase in SAMPLE_PHRASES:
        toks = tokenize_words(phrase)
        for start in range(0, len(toks) - 2, 3):
            triplets.append(tuple(toks[start : start + 3]))
    return triplets


def _eval_drift(
    codec: EqualArcCircleCodec,
    emb_pos: np.ndarray,
    triplets: list[tuple[str, str, str]],
    word_to_pos: dict[str, int],
    drift_ticks: int,
) -> dict:
    orig = np.asarray(
        [[word_to_pos[w] for w in tri] for tri in triplets], dtype=np.int64
    )
    decoded = np.empty_like(orig)
    for i, tri in enumerate(orig):
        tick = codec.encode_triplet(tri)
        decoded[i] = codec.decode_triplet(codec.perturb(tick, drift_ticks))

    orig_vec = emb_pos[orig]
    dec_vec = emb_pos[decoded]
    word_cos = np.sum(orig_vec * dec_vec, axis=2)
    matches = decoded == orig
    return {
        "drift_ticks": int(drift_ticks),
        "exact_triplet_rate": float(np.mean(np.all(matches, axis=1))),
        "exact_word_rate": float(np.mean(matches)),
        "mean_cosine": float(np.mean(word_cos)),
        "w3_cosine": float(np.mean(word_cos[:, 2])),
        "w1_cosine": float(np.mean(word_cos[:, 0])),
    }


def _phrase_examples(
    ctx: dict, codecs: dict, emb_pos: dict, word_to_pos: dict
) -> list[dict]:
    examples = []
    for phrase in SAMPLE_PHRASES:
        toks = tokenize_words(phrase)
        if not all(t in ctx["word_to_sem"] for t in toks):
            continue
        item = {"phrase": phrase, "results": {}}
        for label in ("alphabetical", "semantic"):
            codec = codecs[label]
            w2p = word_to_pos[label]
            emb = ctx["embeddings"]
            pos = [w2p[t] for t in toks]
            ticks = codec.encode_phrase_indices(pos)
            item["results"][label] = {}
            for scen_name, drift in (
                ("guard", codec.guard_ticks),
                ("+1_slot", codec.step),
            ):
                drifted_ticks = [codec.perturb(t, drift) for t in ticks]
                dec_pos = codec.decode_phrase_indices(drifted_ticks)
                dec_words = [codec.words[i] for i in dec_pos]
                n = min(len(toks), len(dec_words))
                sims = [
                    emb.cosine_words(toks[i], dec_words[i]) for i in range(n)
                ]
                changed = [
                    f"{toks[i]}->{dec_words[i]}"
                    for i in range(n)
                    if toks[i] != dec_words[i]
                ]
                item["results"][label][scen_name] = {
                    "exact": toks == dec_words,
                    "decoded": " ".join(dec_words),
                    "mean_cosine": float(np.mean(sims)) if sims else 0.0,
                    "changed": changed,
                }
        examples.append(item)
    return examples


def run(n_semantic: int = 25_000, num_triplets: int = 800) -> dict:
    ctx = get_semantic_context(n_semantic)
    emb = ctx["embeddings"]
    word_set = set(ctx["base_words"])
    triplets = _sample_triplets(ctx, word_set, num_triplets=num_triplets)

    codecs = {
        "alphabetical": EqualArcCircleCodec(
            n_semantic, 3, words=ctx["alpha_words"]
        ),
        "semantic": EqualArcCircleCodec(n_semantic, 3, words=ctx["sem_words"]),
    }
    emb_pos = {"alphabetical": ctx["emb_alpha"], "semantic": ctx["emb_sem"]}
    word_to_pos = {
        "alphabetical": ctx["word_to_alpha"],
        "semantic": ctx["word_to_sem"],
    }

    step = codecs["semantic"].step
    radix = codecs["semantic"].radix
    guard = codecs["semantic"].guard_ticks
    scenarios = [
        ("guard_boundary", guard),
        ("plus_1_slot", step),
        ("minus_1_slot", -step),
        ("plus_2_slots", 2 * step),
        ("minus_2_slots", -2 * step),
        ("plus_5_slots", 5 * step),
        ("w2_plus_1", radix * step),
    ]

    results = {
        "n_semantic": n_semantic,
        "num_triplets": len(triplets),
        "ordering_method": ctx["method"],
        "guard_ticks": guard,
        "step_ticks": step,
        "radix": radix,
        "orders": {},
        "drift_sweep": [],
        "phrase_examples": [],
    }

    for label in ("alphabetical", "semantic"):
        codec = codecs[label]
        scen_out = {}
        for name, drift in scenarios:
            scen_out[name] = _eval_drift(
                codec, emb_pos[label], triplets, word_to_pos[label], drift
            )
        results["orders"][label] = {
            "neighbor_cosine": neighbor_cosine(emb_pos[label][:n_semantic]),
            "guard_ticks": codec.guard_ticks,
            "scenarios": scen_out,
        }

    # Smooth sweep over integer word-slot drifts (w3 changes by k slots).
    results["drift_sweep"].append(
        {
            "label": "guard",
            "drift_slots": 0.5,
            "drift_ticks": guard,
            "alphabetical": _eval_drift(
                codecs["alphabetical"],
                emb_pos["alphabetical"],
                triplets,
                word_to_pos["alphabetical"],
                guard,
            ),
            "semantic": _eval_drift(
                codecs["semantic"],
                emb_pos["semantic"],
                triplets,
                word_to_pos["semantic"],
                guard,
            ),
        }
    )
    for k in DRIFT_SLOTS:
        drift = k * step
        results["drift_sweep"].append(
            {
                "label": f"+{k}",
                "drift_slots": k,
                "drift_ticks": drift,
                "alphabetical": _eval_drift(
                    codecs["alphabetical"],
                    emb_pos["alphabetical"],
                    triplets,
                    word_to_pos["alphabetical"],
                    drift,
                ),
                "semantic": _eval_drift(
                    codecs["semantic"],
                    emb_pos["semantic"],
                    triplets,
                    word_to_pos["semantic"],
                    drift,
                ),
            }
        )

    results["phrase_examples"] = _phrase_examples(
        ctx, codecs, emb_pos, word_to_pos
    )
    return results


def print_report(res: dict) -> str:
    from .common import markdown_table

    lines = ["## Experiment 1 — Semantic Circle", ""]
    rows = []
    for label in ("alphabetical", "semantic"):
        o = res["orders"][label]
        rows.append(
            [
                label,
                f"{o['neighbor_cosine']:.4f}",
                f"{100*o['scenarios']['guard_boundary']['exact_triplet_rate']:.1f}%",
                f"{100*o['scenarios']['plus_1_slot']['exact_triplet_rate']:.1f}%",
                f"{o['scenarios']['plus_1_slot']['w3_cosine']:.4f}",
                f"{o['scenarios']['plus_5_slots']['w3_cosine']:.4f}",
            ]
        )
    lines.append(
        markdown_table(
            [
                "Ordering",
                "1-hop cosine",
                "Guard exact",
                "+1 slot exact",
                "+1 slot w3 cosine",
                "+5 slot w3 cosine",
            ],
            rows,
        )
    )
    lines.append("")
    lines.append("Sample phrases:")
    for item in res["phrase_examples"]:
        sem = item["results"]["semantic"]["+1_slot"]
        alpha = item["results"]["alphabetical"]["+1_slot"]
        lines.append(
            f"- `{item['phrase']}`: +1 slot exact alpha={alpha['exact']} "
            f"sem={sem['exact']}; cosine alpha={alpha['mean_cosine']:.3f} "
            f"sem={sem['mean_cosine']:.3f}; semantic drift example: "
            f"{', '.join(sem['changed'][:3]) or 'none'}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    import json

    from .common import jsonable

    print(json.dumps(jsonable(run()), indent=2))
