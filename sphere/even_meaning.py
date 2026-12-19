"""FOL27 step 2d: spread the meaning layout evenly over the sphere.

The clustered meaning layout (meaning_layout.py) puts related words together but crowds
them: the error margin ranges from 0.04 deg to 0.28 deg. Here every word moves to one of the
171,476 evenly spaced Fibonacci slots, keeping neighbours together as far as possible:

  1. Unfold both the words and the slots onto a flat disk with the Lambert equal-area
     projection (an even spread on the sphere is an even spread on the disk).
  2. Recursive balanced bisection: split words and slots by the same rank along the wider
     axis, again and again, so each half of the words lands on the matching half of the slots.
  3. In each final group of up to 48, solve the exact best assignment (Hungarian algorithm).

Every word then sits exactly 0.477 deg (on average) from its neighbours, as on the A-Z spiral,
and the circle encoder works unchanged: a word is stored as its slot number. Only the
order of the codebook changes, from alphabetical to by meaning.

Scores, on the 97,963 words with meaning vectors:
  - the nearest word on the sphere (where an error first lands), and
  - real drift: every word pushed 0.35 deg in a random direction (past the ~0.24 deg margin),
    decoded to the nearest word, and compared in meaning with the original.

Run (from the repo root, after meaning_layout.py):  python sphere/even_meaning.py glove50.gz
"""
import gzip
import math
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

LEAF = 48
EXAMPLES = ["king", "queen", "life", "mother", "car", "apple", "dog", "city", "music", "water",
            "doctor", "happy", "seven", "paris", "computer"]


def fib(n):
    i = np.arange(n)
    z = 1 - (2 * i + 1) / n
    lon = i * math.pi * (3 - math.sqrt(5))
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(lon), r * np.sin(lon), z], 1)


def to_disk(P):  # Lambert azimuthal equal-area, centred on the north pole
    rho = np.sqrt(np.clip(2 * (1 - P[:, 2]), 0, None))
    h = np.hypot(P[:, 0], P[:, 1])
    s = np.where(h > 1e-12, rho / np.maximum(h, 1e-12), 0)
    return np.stack([P[:, 0] * s, P[:, 1] * s], 1)


def assign(A, B):
    """Match points A to slots B (same count), keeping neighbourhoods. Returns slot per point."""
    out = np.empty(len(A), np.int64)
    stack = [(np.arange(len(A)), np.arange(len(B)))]
    while stack:
        ia, ib = stack.pop()
        if len(ia) <= LEAF:
            d = ((A[ia, None, :] - B[None, ib, :]) ** 2).sum(-1)
            r, c = linear_sum_assignment(d)
            out[ia[r]] = ib[c]
            continue
        ext = B[ib].max(0) - B[ib].min(0)
        ax = int(ext[1] > ext[0])
        h = len(ia) // 2
        oa, ob = np.argsort(A[ia, ax], kind="stable"), np.argsort(B[ib, ax], kind="stable")
        stack += [(ia[oa[:h]], ib[ob[:h]]), (ia[oa[h:]], ib[ob[h:]])]
    return out


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def drift(P, deg, rng):
    t = rng.normal(size=P.shape)
    t -= (t * P).sum(1, keepdims=True) * P
    t = unit(t)
    a = math.radians(deg)
    return P * math.cos(a) + t * math.sin(a)


def main(glove):
    rng = np.random.default_rng(0)
    words = [w.strip() for w in open("data/words.txt") if w.strip()]
    N = len(words)
    rows = open("viz/words_meaning.csv").read().split("\n")[1:N + 1]
    lat = np.radians([float(r.split(",")[0]) for r in rows])
    lon = np.radians([float(r.split(",")[1]) for r in rows])
    clustered = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1)
    extra = [r.split(",")[2:] for r in rows]

    slots = fib(N)
    slot_of = assign(to_disk(clustered), to_disk(slots))
    assert len(set(slot_of.tolist())) == N
    even = slots[slot_of]
    alpha = slots  # word i in A-Z order sits on slot i

    # meaning vectors for scoring
    want = set(words)
    vec = {}
    with gzip.open(glove, "rt", encoding="utf8") as f:
        next(f)
        for line in f:
            p = line.rstrip().split(" ")
            if p[0] in want:
                vec[p[0]] = np.array(p[1:], dtype=np.float32)
    has = np.array([w in vec for w in words])
    V = np.zeros((N, 50), np.float32)
    V[has] = np.stack([vec[w] for w in np.array(words)[has]])
    V[has] /= np.linalg.norm(V[has], axis=1, keepdims=True)
    cov = np.where(has)[0]

    def nearest_cov(Q):  # nearest other word with a vector
        t = cKDTree(Q[cov])
        return cov[t.query(Q[cov], k=2)[1][:, 1]]

    def drift_score(Q, deg):  # decode after drift among all words; score only real errors
        t = cKDTree(Q)
        got = t.query(drift(Q[cov], deg, np.random.default_rng(1)))[1]
        wrong = got != cov
        ok = wrong & has[got]
        return wrong.mean(), (V[cov[ok]] * V[got[ok]]).sum(1).mean()

    def spacing(Q):
        d = cKDTree(Q).query(Q, k=2)[0][:, 1]
        return np.degrees(2 * np.arcsin(d / 2))

    layouts = [("A-Z spiral", alpha), ("By meaning, clustered", clustered), ("By meaning, even", even)]
    out = [f"{N:,} words; scores on the {len(cov):,} with meaning vectors\n",
           f"  {'':24}{'spacing (10%-90%)':>20}{'nearest word similarity':>25}"
           f"{'drift 0.35deg: errors':>23}{'error similarity':>18}"]
    nbs = {}
    for name, Q in layouts:
        sp = spacing(Q)
        nb = nearest_cov(Q)
        nbs[name] = nb
        sim = (V[cov] * V[nb]).sum(1).mean()
        err, esim = drift_score(Q, 0.35)
        out.append(f"  {name:24}{np.percentile(sp, 10):>9.3f}-{np.percentile(sp, 90):.3f} deg"
                   f"{sim:>21.3f}{err:>20.0%}{esim:>20.3f}")
    rnd = (V[cov] * V[rng.permutation(cov)]).sum(1).mean()
    out.append(f"  {'Random word':24}{'':>20}{rnd:>25.3f}")
    moved = np.degrees(np.arccos(np.clip((clustered * even).sum(1), -1, 1)))
    out.append(f"\nHow far words moved to even out: median {np.median(moved):.2f} deg, "
               f"90% under {np.percentile(moved, 90):.2f} deg")
    out.append("\nExamples, nearest word (A-Z -> clustered -> even):")
    pos = {int(c): k for k, c in enumerate(cov)}
    idx = {w: i for i, w in enumerate(words)}
    for w in EXAMPLES:
        if w in vec:
            k = pos[idx[w]]
            out.append(f"  {w:<10}" + " -> ".join(f"{words[nbs[n][k]]:<14}" for n, _ in layouts))
    text = "\n".join(out)
    print(text)
    open("sphere/even_meaning_results.txt", "w").write(text + "\n")

    la = np.degrees(np.arcsin(np.clip(even[:, 2], -1, 1)))
    lo = np.degrees(np.arctan2(even[:, 1], even[:, 0])) % 360
    with open("viz/words_meaning_even.csv", "w") as f:
        f.write("lat,lon,cluster,placed,slot\n")
        for i in range(N):
            f.write(f"{la[i]:.3f},{lo[i]:.3f},{extra[i][0]},{extra[i][1]},{slot_of[i]}\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "glove50.gz")
