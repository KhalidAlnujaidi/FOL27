"""FOL27 step 2b: does placing words by meaning make errors land on related words?

Same 31-word lexicon (royal, family, everyday words), two layouts on a sphere:

  A. Alphabetical: words in A-Z order along a Fibonacci spiral (like the full globe).
  B. By meaning:   positions learned from a small synthetic corpus (each word appears
                   with context words for gender, royalty, age, family role, everyday use),
                   then snapped onto the same Fibonacci slots, so both layouts have exactly
                   the same spacing and the same error margin.

An error past the guard zone lands on a word's nearest neighbour on the sphere. We score
how related that neighbour is: same group (royal / family / everyday), and how many
meaning features they share. Averaged over 20 random seeds.

Run (from the repo root):  pip install numpy scipy && python sphere/semantic_sphere.py
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

GROUPS = {
    "royal": ["king", "queen", "prince", "princess", "monarch", "crown", "throne"],
    "family": ["man", "woman", "boy", "girl", "father", "mother", "son", "daughter",
               "husband", "wife", "brother", "sister", "uncle", "aunt"],
    "everyday": ["apple", "bread", "water", "car", "bus", "house", "chair", "dog", "cat", "city"],
}
SEM = {
    "king": "male royal rules adult", "queen": "female royal rules adult",
    "prince": "male royal child", "princess": "female royal child",
    "monarch": "royal rules adult", "crown": "royal wear", "throne": "royal seat",
    "man": "male adult", "woman": "female adult", "boy": "male child", "girl": "female child",
    "father": "male adult parent family", "mother": "female adult parent family",
    "son": "male child family", "daughter": "female child family",
    "husband": "male adult spouse family", "wife": "female adult spouse family",
    "brother": "male sibling family", "sister": "female sibling family",
    "uncle": "male adult relative family", "aunt": "female adult relative family",
    "apple": "food", "bread": "food", "water": "drink", "car": "vehicle", "bus": "vehicle urban",
    "house": "building family", "chair": "furniture", "dog": "animal", "cat": "animal",
    "city": "building urban",
}
CONTEXTS = {
    "male": ["he", "his", "him"], "female": ["she", "her", "hers"],
    "royal": ["palace", "kingdom", "court"], "rules": ["rules", "reigns"],
    "adult": ["grown", "works"], "child": ["young", "plays", "school"],
    "family": ["home", "family", "loves"], "parent": ["raises", "children"],
    "spouse": ["married", "wedding"], "sibling": ["siblings", "shares"],
    "relative": ["visits", "relatives"], "food": ["eats", "kitchen"], "drink": ["drinks", "glass"],
    "vehicle": ["drives", "road"], "building": ["lives", "street"], "animal": ["pet", "feeds"],
    "furniture": ["sits", "room"], "urban": ["streets", "crowded"], "wear": ["wears", "gold"],
    "seat": ["sits", "gold"],
}
WORDS = [w for g in GROUPS.values() for w in g]
GROUP = {w: g for g, ws in GROUPS.items() for w in ws}
CTX = sorted({c for v in CONTEXTS.values() for c in v})
CI = {c: i for i, c in enumerate(CTX)}
WCTX = [[CI[c] for a in SEM[w].split() for c in CONTEXTS[a]] for w in WORDS]
FEAT = {w: set(SEM[w].split()) for w in WORDS}


def fib_slots(n):
    i = np.arange(n)
    z = 1 - (2 * i + 1) / n
    lon = i * np.pi * (3 - np.sqrt(5))
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(lon), r * np.sin(lon), z], -1)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def learn_sphere(seed, steps=3000, k=3.0, b=0.0, lr=0.05, neg=5):
    """Word2vec-style negative sampling with word and context vectors kept on the unit sphere."""
    rng = np.random.default_rng(seed)
    W, C = unit(rng.normal(size=(len(WORDS), 3))), unit(rng.normal(size=(len(CTX), 3)))
    sig = lambda x: 1 / (1 + np.exp(-x))
    for _ in range(steps):
        wi = rng.integers(0, len(WORDS), 64)
        ci = np.array([rng.choice(WCTX[w]) for w in wi])
        ni = rng.integers(0, len(CTX), (64, neg))
        gW, gC = np.zeros_like(W), np.zeros_like(C)
        u, v = W[wi], C[ci]
        g = (1 - sig(k * (u * v).sum(1) - b))[:, None] * k  # push positives together
        np.add.at(gW, wi, g * v); np.add.at(gC, ci, g * u)
        un, vn = np.repeat(wi, neg), ni.ravel()
        g = -sig(k * (W[un] * C[vn]).sum(1) - b)[:, None] * k  # push negatives apart
        np.add.at(gW, un, g * C[vn]); np.add.at(gC, vn, g * W[un])
        W, C = unit(W + lr * gW), unit(C + lr * gC)
    return W


def snap(P, slots):
    """Move learned points onto the evenly spaced slots, keeping them as close as possible."""
    cost = -P @ slots.T  # minimise total angular distance (maximise cosine)
    r, c = linear_sum_assignment(cost)
    out = np.empty_like(slots)
    out[r] = slots[c]
    return out


def nearest(P):
    S = P @ P.T
    np.fill_diagonal(S, -2)
    return S.argmax(1)


def score(P):
    nb = nearest(P)
    same = np.mean([GROUP[WORDS[i]] == GROUP[WORDS[j]] for i, j in enumerate(nb)])
    shared = np.mean([len(FEAT[WORDS[i]] & FEAT[WORDS[j]]) for i, j in enumerate(nb)])
    return same, shared, {WORDS[i]: WORDS[j] for i, j in enumerate(nb)}


def main():
    n = len(WORDS)
    slots = fib_slots(n)
    alpha = np.empty_like(slots)
    for rank, i in enumerate(np.argsort(WORDS)):
        alpha[i] = slots[rank]
    a_same, a_shared, a_nb = score(alpha)

    runs, raw = [], []
    for seed in range(20):
        P = learn_sphere(seed)
        raw.append(score(P)[:2])
        runs.append(score(snap(P, slots)))
    m_same = np.mean([r[0] for r in runs]); m_shared = np.mean([r[1] for r in runs])
    med = int(np.argsort([r[0] for r in runs])[len(runs) // 2])  # a typical seed, not the best
    m_nb = runs[med][2]

    print(f"{n} words, both layouts on the same {n} evenly spaced Fibonacci slots\n")
    print("Where an error lands (the nearest other word):")
    print(f"  {'':24}{'same group':>12}{'shared meaning features':>26}")
    print(f"  {'A. alphabetical':24}{a_same:>11.0%}{a_shared:>26.2f}")
    print(f"  {'B. by meaning, snapped':24}{m_same:>11.0%}{m_shared:>26.2f}")
    print(f"  {'   before snapping':24}{np.mean([r[0] for r in raw]):>11.0%}{np.mean([r[1] for r in raw]):>26.2f}"
          "   (clustered, uneven spacing)")
    chance = np.mean([np.mean([GROUP[w] == GROUP[v] for v in WORDS if v != w]) for w in WORDS])
    print(f"  {'random neighbour':24}{chance:>11.0%}\n")
    print(f"Examples (alphabetical -> by meaning, snapped; median seed {med}):")
    for w in ["king", "queen", "prince", "mother", "husband", "apple", "car", "dog", "crown"]:
        print(f"  {w:<9} {a_nb[w]:<10} -> {m_nb[w]}")


if __name__ == "__main__":
    main()
