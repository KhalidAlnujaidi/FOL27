"""FOL27 step 2c: all 171,476 words on the sphere, placed by meaning (clustered, uneven).

1. Meaning vectors: GloVe (Wikipedia + Gigaword, 50 dimensions). 97,963 of the words have one.
2. Flatten to 2D with UMAP (cosine, 8 neighbours), then wrap the plane onto the sphere with an
   inverse Lambert azimuthal equal-area projection, which keeps neighbourhoods and areas.
   (UMAP's built-in spherical output scored worse: similarity 0.26 vs 0.40.)
3. Words with no vector go beside their root word (kinged -> king); failing that, beside the
   word with the longest matching spelling start. Both are marked in the output.
4. Score where an error lands: the nearest other word on the sphere, against the alphabetical
   Fibonacci spiral and a random word, on the 97,963 words with vectors.
5. Export viz/words_meaning.csv (lat, lon, cluster, how placed) for the globe.

Run (from the repo root; about 2 minutes):
  pip install numpy scipy umap-learn scikit-learn
  curl -L -o glove50.gz https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-50/glove-wiki-gigaword-50.gz
  python sphere/meaning_layout.py glove50.gz
"""
import bisect
import gzip
import math
import os
import sys

import numpy as np
import umap
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans

SUFFIXES = [("ies", "y"), ("ied", "y"), ("ier", "y"), ("iest", "y"), ("ily", "y"), ("iness", "y"),
            ("s", ""), ("es", ""), ("ed", ""), ("ed", "e"), ("d", ""), ("ing", ""), ("ing", "e"),
            ("ly", ""), ("ness", ""), ("er", ""), ("er", "e"), ("ers", ""), ("est", ""), ("ism", ""),
            ("ist", ""), ("ists", ""), ("less", ""), ("ful", ""), ("able", ""), ("ment", ""),
            ("ments", ""), ("ity", ""), ("ize", ""), ("ized", ""), ("ise", ""), ("al", ""), ("ally", ""),
            ("ic", ""), ("ical", ""), ("ish", ""), ("like", ""), ("ion", ""), ("ions", ""), ("ive", ""),
            ("ous", ""), ("ship", ""), ("hood", ""), ("wise", ""), ("dom", "")]
PREFIXES = ("un", "re", "non", "over", "under", "pre", "dis", "mis", "out", "sub", "super", "anti",
            "inter", "semi")
EXAMPLES = ["king", "queen", "life", "mother", "car", "apple", "dog", "city", "music", "water",
            "doctor", "happy", "seven", "paris", "computer"]


def load_vectors(path, wanted):
    vec = {}
    with gzip.open(path, "rt", encoding="utf8") as f:
        next(f)  # header: count dims
        for line in f:
            p = line.rstrip().split(" ")
            if p[0] in wanted:
                vec[p[0]] = np.array(p[1:], dtype=np.float32)
    return vec


def plane_to_sphere(E):
    c = E - np.median(E, 0)
    r = np.linalg.norm(c, axis=1)
    rho = r / (r.max() * 1.0001) * 2  # disk of radius 2 covers the whole sphere
    z = 1 - rho ** 2 / 2
    k = np.sqrt(np.clip(1 - z * z, 0, 1)) / np.maximum(r, 1e-9)
    return np.stack([c[:, 0] * k, c[:, 1] * k, z], 1)


def main(glove):
    rng = np.random.default_rng(0)
    words = [w.strip() for w in open("data/words.txt") if w.strip()]
    N = len(words)
    vec = load_vectors(glove, set(words))
    cov = [w for w in words if w in vec]
    ci = {w: i for i, w in enumerate(cov)}
    X = np.stack([vec[w] for w in cov])
    X /= np.linalg.norm(X, axis=1, keepdims=True)

    E = umap.UMAP(n_neighbors=8, min_dist=0.0, metric="cosine", random_state=42,
                  low_memory=True).fit_transform(X)
    P = plane_to_sphere(E)

    def root(w, depth=0):
        if w in ci:
            return w
        if depth > 3:
            return None
        for s, r in SUFFIXES:
            if w.endswith(s) and len(w) - len(s) >= 3:
                x = root(w[:-len(s)] + r, depth + 1)
                if x:
                    return x
        for p in PREFIXES:
            if w.startswith(p) and len(w) - len(p) >= 4:
                x = root(w[len(p):], depth + 1)
                if x:
                    return x
        return None

    def beside(p, deg):
        t = rng.normal(size=3)
        t -= t.dot(p) * p
        t /= np.linalg.norm(t)
        a = math.radians(deg) * rng.uniform(0.3, 1)
        return p * math.cos(a) + t * math.sin(a)

    srt = sorted(cov)
    pos, how = np.zeros((N, 3)), np.zeros(N, np.int8)  # how: 0 vector, 1 root word, 2 spelling
    for i, w in enumerate(words):
        if w in ci:
            pos[i] = P[ci[w]]
            continue
        r = root(w)
        if r:
            pos[i], how[i] = beside(P[ci[r]], 0.15), 1
            continue
        k = bisect.bisect_left(srt, w)
        best = max((srt[j] for j in (k - 1, k) if 0 <= j < len(srt)),
                   key=lambda c: len(os.path.commonprefix([c, w])))
        pos[i], how[i] = beside(P[ci[best]], 0.3), 2

    # where an error lands, on words with vectors
    widx = {w: i for i, w in enumerate(words)}
    ii = np.array([widx[w] for w in cov])
    z = 1 - (2 * ii + 1) / N
    lon = ii * math.pi * (3 - math.sqrt(5))
    rr = np.sqrt(1 - z * z)
    A = np.stack([rr * np.cos(lon), rr * np.sin(lon), z], 1)
    nn = lambda Q: cKDTree(Q).query(Q, k=2)[1][:, 1]
    nnA, nnM = nn(A), nn(P)
    simA, simM = (X * X[nnA]).sum(1), (X * X[nnM]).sum(1)
    simR = (X * X[rng.permutation(len(cov))]).sum(1)
    top = np.zeros((len(cov), 10), np.int64)
    for s in range(0, len(cov), 800):
        S = X[s:s + 800] @ X.T
        S[np.arange(S.shape[0]), np.arange(s, s + S.shape[0])] = -9
        top[s:s + 800] = np.argpartition(-S, 10, axis=1)[:, :10]
    inA = np.mean([nnA[i] in top[i] for i in range(len(cov))])
    inM = np.mean([nnM[i] in top[i] for i in range(len(cov))])
    d = cKDTree(P).query(P, k=2)[0][:, 1]
    deg = np.degrees(2 * np.arcsin(d / 2))

    out = [
        f"Words with a GloVe vector: {len(cov):,} of {N:,}",
        f"  placed by vector {int((how == 0).sum()):,} | beside root word {int((how == 1).sum()):,} | "
        f"by spelling {int((how == 2).sum()):,}\n",
        f"Where an error lands (nearest other word on the sphere), on the {len(cov):,} words with vectors:",
        f"  {'':28}{'meaning similarity':>20}{'in its 10 closest meanings':>30}",
        f"  {'Alphabetical spiral':28}{simA.mean():>20.3f}{inA:>29.1%}",
        f"  {'By meaning (clustered)':28}{simM.mean():>20.3f}{inM:>29.1%}",
        f"  {'Random word':28}{simR.mean():>20.3f}{10 / len(cov):>29.3%}",
        "  (meaning similarity = cosine of GloVe vectors, 1 = identical meaning)\n",
        f"Spacing in the meaning layout: median {np.median(deg):.3f} deg, 10% of words closer than "
        f"{np.percentile(deg, 10):.4f}, 10% farther than {np.percentile(deg, 90):.3f}",
        "  (evenly spaced spiral: 0.477 deg for every word)\n",
        "Examples, nearest word on the sphere (alphabetical -> by meaning):",
    ]
    for w in EXAMPLES:
        if w in ci:
            i = ci[w]
            out.append(f"  {w:<10}{cov[nnA[i]]:<16}-> {cov[nnM[i]]}")
    text = "\n".join(out)
    print(text)
    open("sphere/meaning_results.txt", "w").write(text + "\n")

    # export for the globe
    lab = MiniBatchKMeans(12, random_state=0, n_init=3).fit(X).labels_
    tree = cKDTree(P)
    cl = np.array([lab[ci[w]] if w in ci else lab[tree.query(pos[i])[1]] for i, w in enumerate(words)])
    lat = np.degrees(np.arcsin(np.clip(pos[:, 2], -1, 1)))
    lon = np.degrees(np.arctan2(pos[:, 1], pos[:, 0])) % 360
    with open("viz/words_meaning.csv", "w") as f:
        f.write("lat,lon,cluster,placed\n")
        for i in range(N):
            f.write(f"{lat[i]:.3f},{lon[i]:.3f},{cl[i]},{how[i]}\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "glove50.gz")
