"""FOL27 step 3b: WordNet's "is a kind of" hierarchy in three 2D geometries.

Nodes: the first noun sense of every word in the list that WordNet knows (61,054 words ->
34,766 concepts once their ancestors are added). Training pairs: every (concept, ancestor),
e.g. (dog, canine), (dog, mammal), (dog, animal): 304,375 pairs.

The same model is trained in three geometries, all two-dimensional:
  flat plane, sphere surface, Poincare disk (hyperbolic), and the hyperboloid (Lorentz)
  model of the same hyperbolic plane, which avoids the Poincare disk's precision limit.
Loss (Nickel & Kiela 2017): each concept should be closer to its ancestors than to 10
random non-ancestors (softmax over negative distances). Same epochs, batches and negatives,
and every geometry gets the same learning-rate search (0.03, 0.1, 0.3), keeping its best.

Scores:
  1. Reconstruction: rank every true ancestor among all non-ancestors (mean rank, MAP).
  2. Where an error lands: a word's nearest other word with a different meaning. Is it
     related in WordNet (ancestor, descendant or sibling)? Compared also with the step-2
     sphere layouts: A-Z spiral and even-by-meaning (GloVe).

Run (from the repo root; about 30 minutes on 2 cores):
  pip install numpy scipy nltk
  NLTK_DATA=PATH_TO/nltk_data python hyperbolic/hierarchy_geometries.py
"""
import math
import sys
import time
from multiprocessing import Pool

import numpy as np
from nltk.corpus import wordnet as wn

EPS = 1e-5
EPOCHS, BATCH, NEG = 40, 512, 10


# ---------------- geometries: dist(u, v) and d dist / d u ----------------
class Flat:
    name = "Flat plane"

    def __init__(self, n, rng):
        self.X = rng.normal(0, 1e-2, (n, 2))

    def dist(self, u, v):
        return np.sqrt(((u - v) ** 2).sum(-1) + 1e-12)

    def grad_u(self, u, v):
        d = self.dist(u, v)[..., None]
        return (u - v) / d

    def update(self, idx, g, lr):
        np.add.at(self.X, idx, -lr * g)


class Sphere:
    def __init__(self, n, rng, radius):
        self.R = radius
        self.name = f"Sphere (radius {radius:g})"
        x = rng.normal(size=(n, 3))
        self.X = x / np.linalg.norm(x, axis=1, keepdims=True)

    def dist(self, u, v):
        return self.R * np.arccos(np.clip((u * v).sum(-1), -1 + 1e-7, 1 - 1e-7))

    def grad_u(self, u, v):
        c = np.clip((u * v).sum(-1, keepdims=True), -1 + 1e-7, 1 - 1e-7)
        g = -self.R / np.sqrt(1 - c * c) * v
        return g - (g * u).sum(-1, keepdims=True) * u  # tangent part

    def update(self, idx, g, lr):
        np.add.at(self.X, idx, -lr * g)
        self.X /= np.linalg.norm(self.X, axis=1, keepdims=True)


class Poincare:
    name = "Poincare disk"

    def __init__(self, n, rng):
        self.X = rng.uniform(-1e-3, 1e-3, (n, 2))

    def dist(self, u, v):
        uu = np.clip((u * u).sum(-1), 0, 1 - EPS)
        vv = np.clip((v * v).sum(-1), 0, 1 - EPS)
        return np.arccosh(1 + 2 * ((u - v) ** 2).sum(-1) / ((1 - uu) * (1 - vv)) + 1e-12)

    def grad_u(self, u, v):
        uu, vv = (u * u).sum(-1, keepdims=True), (v * v).sum(-1, keepdims=True)
        uv = (u * v).sum(-1, keepdims=True)
        a, b = 1 - uu, 1 - vv
        g = 1 + 2 * ((u - v) ** 2).sum(-1, keepdims=True) / (a * b)
        s = np.sqrt(np.maximum(g * g - 1, 1e-12))
        return 4 / (b * s) * ((vv - 2 * uv + 1) / a ** 2 * u - v / a)

    def update(self, idx, g, lr):
        scale = ((1 - (self.X[idx] ** 2).sum(-1, keepdims=True)) ** 2) / 4  # Riemannian SGD
        np.add.at(self.X, idx, -lr * scale * g)
        n = np.linalg.norm(self.X, axis=1, keepdims=True)
        self.X *= np.where(n >= 1 - EPS, (1 - EPS) / n, 1)


class Lorentz:
    """The same hyperbolic plane as the Poincare disk, stored on the hyperboloid
    -x0^2 + x1^2 + x2^2 = -1 (Nickel & Kiela 2018). Points far from the origin keep full
    precision, where Poincare coordinates pile up against the edge of the disk."""
    name = "Hyperbolic (Lorentz)"
    RMAX = 30.0  # hyperbolic distance from the origin; the Poincare disk's edge limit is about 12

    def __init__(self, n, rng):
        v = rng.uniform(-1e-3, 1e-3, (n, 2))
        self.X = np.concatenate([np.sqrt(1 + (v * v).sum(1, keepdims=True)), v], 1)

    @staticmethod
    def inner(u, v):
        return -u[..., 0] * v[..., 0] + (u[..., 1:] * v[..., 1:]).sum(-1)

    def dist(self, u, v):
        return np.arccosh(np.maximum(-self.inner(u, v), 1 + 1e-12))

    def grad_u(self, u, v):
        a = np.maximum(-self.inner(u, v), 1 + 1e-12)[..., None]
        g = v / np.sqrt(a * a - 1)  # Euclidean gradient of arccosh(-<u,v>_L): (v0, -v1, -v2) / sqrt(a^2 - 1)
        g = g.copy()
        g[..., 1:] = -g[..., 1:]
        return g

    def update(self, idx, g, lr):
        G = np.zeros_like(self.X)
        np.add.at(G, idx, g)
        rows = np.unique(idx)
        x, h = self.X[rows], G[rows].copy()
        h[:, 0] = -h[:, 0]  # raise the index with the Minkowski metric
        h = h + self.inner(x, h)[:, None] * x  # project onto the tangent space
        h = -lr * h
        nt = np.sqrt(np.maximum(self.inner(h, h), 1e-15))[:, None]
        scale = np.minimum(1.0, 1.0 / nt)  # cap a single step at hyperbolic length 1
        h, nv = h * scale, nt * scale
        y = np.cosh(nv) * x + np.sinh(nv) * h / nv  # exponential map
        sp = np.linalg.norm(y[:, 1:], axis=1, keepdims=True)
        y[:, 1:] *= np.minimum(1.0, math.sinh(self.RMAX) / np.maximum(sp, 1e-300))  # radius cap
        y[:, 0] = np.sqrt(1 + (y[:, 1:] ** 2).sum(1))  # stay exactly on the hyperboloid
        self.X[rows] = y


# ---------------- data ----------------
def build():
    words = [w.strip() for w in open("data/words.txt") if w.strip()]
    first = {}
    for w in words:
        s = wn.synsets(w, pos="n")
        if s:
            first[w] = s[0]
    anc = {}

    def ancestors(s):
        if s not in anc:
            a = set()
            for h in s.hypernyms() + s.instance_hypernyms():
                a.add(h)
                a |= ancestors(h)
            anc[s] = a
        return anc[s]

    nodes = set(first.values())
    for s in list(nodes):
        nodes |= ancestors(s)
    nodes = sorted(nodes, key=lambda s: s.name())
    ix = {s: i for i, s in enumerate(nodes)}
    pairs = np.array([(ix[s], ix[a]) for s in nodes for a in ancestors(s)])
    parents = [{ix[h] for h in s.hypernyms() + s.instance_hypernyms()} for s in nodes]
    ancs = [{ix[a] for a in ancestors(s)} for s in nodes]
    return words, first, nodes, ix, pairs, parents, ancs


def train(geo, pairs, n, closure, rng, lr0):
    for ep in range(EPOCHS):
        lr = lr0 / 10 if ep < 5 else lr0  # burn-in, as in Nickel & Kiela
        order = rng.permutation(len(pairs))
        for s in range(0, len(order), BATCH):
            b = pairs[order[s:s + BATCH]]
            u, v = b[:, 0], b[:, 1]
            neg = rng.integers(0, n, (len(b), NEG))
            ok = ~np.isin(u[:, None] * n + neg, closure) & (neg != u[:, None])
            cand = np.concatenate([v[:, None], neg], 1)  # column 0 = the true ancestor
            U = geo.X[u][:, None, :]
            V = geo.X[cand]
            d = geo.dist(U, V)
            logits = np.where(np.concatenate([np.ones((len(b), 1), bool), ok], 1), -d, -np.inf)
            p = np.exp(logits - logits.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            coef = p.copy()
            coef[:, 0] -= 1  # dL/dd: (1 - p0) for the positive, -p for negatives -> sign below
            coef = -coef
            gu = (coef[..., None] * geo.grad_u(np.broadcast_to(U, V.shape), V)).sum(1)
            gv = coef[..., None] * geo.grad_u(V, np.broadcast_to(U, V.shape))
            geo.update(np.concatenate([u, cand.ravel()]),
                       np.concatenate([gu, gv.reshape(-1, gv.shape[-1])]), lr)
    return geo


def reconstruction(geo, ancs, rng, n):
    sample = rng.choice([i for i in range(n) if ancs[i]], 1500, replace=False)
    ranks, aps = [], []
    for i in sample:
        d = geo.dist(geo.X[i][None, :], geo.X)
        d[i] = np.inf
        a = np.array(sorted(ancs[i]))
        others = np.ones(n, bool)
        others[a] = False
        others[i] = False
        od = np.sort(d[others])
        r = np.searchsorted(od, d[a]) + 1  # rank of each ancestor among non-ancestors
        ranks += r.tolist()
        ra = np.sort(r + np.arange(len(r)))  # ranks in the full list
        aps.append(np.mean((np.arange(len(ra)) + 1) / ra))
    return np.mean(ranks), np.mean(aps)


KINDS = ["flat", "sphere1", "sphere3", "poincare", "lorentz"]
LRS = [0.03, 0.1, 0.3]
out_log = []


def make(kind, n, rng=None):
    rng = rng or np.random.default_rng(1)
    return {"flat": lambda: Flat(n, rng), "sphere1": lambda: Sphere(n, rng, 1),
            "sphere3": lambda: Sphere(n, rng, 3), "poincare": lambda: Poincare(n, rng),
            "lorentz": lambda: Lorentz(n, rng)}[kind]()


def run_one(kind, lr, pairs, n, closure, ancs):
    g = train(make(kind, n), pairs, n, closure, np.random.default_rng(2), lr)
    mr, mp = reconstruction(g, ancs, np.random.default_rng(3), n)
    print(f"  {g.name} lr {lr}: mean rank {mr:.1f}, MAP {mp:.3f}", flush=True)
    return g.X, mr, mp


def main():
    rng = np.random.default_rng(0)
    words, first, nodes, ix, pairs, parents, ancs = build()
    n = len(nodes)
    desc = [set() for _ in range(n)]
    for i, a in enumerate(ancs):
        for j in a:
            desc[j].add(i)
    closure = np.sort(pairs[:, 0] * n + pairs[:, 1])
    out = [f"WordNet nouns: {len(first):,} words -> {n:,} concepts, {len(pairs):,} ancestor pairs",
           f"All layouts 2D; {EPOCHS} epochs, batch {BATCH}, {NEG} negatives\n"]

    # every geometry gets the same learning-rate search; the best (by MAP) is kept
    jobs = [(kind, lr) for kind in KINDS for lr in LRS]
    with Pool(2) as pool:
        res = pool.starmap(run_one, [(kind, lr, pairs, n, closure, ancs) for kind, lr in jobs])
    geos = []
    for kind in KINDS:
        mine = [(r, lr) for (k, lr), r in zip(jobs, res) if k == kind]
        for (X, mr, mp), lr in mine:
            out_log.append(f"  {make(kind, n).name:24} lr {lr:<5} mean rank {mr:8.1f}  MAP {mp:.3f}")
        (X, mr, mp), lr = max(mine, key=lambda t: t[0][2])
        g = make(kind, n)
        g.X = X
        g.name += f" [lr {lr}]"
        geos.append((g, mr, mp))

    out.append("Learning-rate search (each geometry keeps its best MAP):")
    out += out_log
    out.append("")
    out.append("1. Reconstruction: how well each 2D layout keeps the hierarchy (lower rank, higher MAP is better)")
    out.append(f"  {'':24}{'mean rank of ancestors':>24}{'MAP':>8}")
    for g, mr, mp in geos:
        out.append(f"  {g.name:24}{mr:>24.1f}{mp:>8.3f}")
    rand_rank = (n - 1) / 2
    out.append(f"  {'Random placement':24}{rand_rank:>24.0f}{'~0.000':>8}\n")

    # 2. where an error lands, word level, on a common sample of words
    wl = [w for w in words if w in first]
    widx = {w: i for i, w in enumerate(words)}
    node_of = np.array([ix[first[w]] for w in wl])
    srng = np.random.default_rng(4)
    sample = srng.choice(len(wl), 2000, replace=False)

    def related(a, b):
        return b in ancs[a] or a in ancs[b] or bool(parents[a] & parents[b])

    def score_nodes(dist_to_all):
        rel, sim = [], []
        for k in sample:
            d = dist_to_all(k)
            d[node_of == node_of[k]] = np.inf  # skip words with the same meaning (e.g. plurals)
            j = int(np.argmin(d))
            a, b = node_of[k], node_of[j]
            rel.append(related(a, b))
            sim.append(nodes[a].path_similarity(nodes[b]) or 0)
        return np.mean(rel), np.mean(sim)

    rows = []
    for g, _, _ in geos:
        P = g.X[node_of]
        rows.append((g.name, *score_nodes(lambda k, P=P, g=g: g.dist(P[k][None, :], P))))

    # step-2 sphere layouts, on the same words
    def load_sphere(path):
        r = open(path).read().split("\n")[1:len(words) + 1]
        la = np.radians([float(x.split(",")[0]) for x in r])
        lo = np.radians([float(x.split(",")[1]) for x in r])
        return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], 1)

    N = len(words)
    i = np.arange(N)
    z = 1 - (2 * i + 1) / N
    lon = i * math.pi * (3 - math.sqrt(5))
    AZ = np.stack([np.sqrt(1 - z * z) * np.cos(lon), np.sqrt(1 - z * z) * np.sin(lon), z], 1)
    EV = load_sphere("viz/words_meaning_even.csv")
    wi = np.array([widx[w] for w in wl])
    for name, Q in [("Sphere, A-Z spiral (step 2)", AZ[wi]), ("Sphere, even by GloVe meaning", EV[wi])]:
        rows.append((name, *score_nodes(lambda k, Q=Q: -(Q @ Q[k]))))
    rr = srng.choice(len(wl), 2000)
    rand_rel = np.mean([related(node_of[a], node_of[b]) for a, b in zip(sample, rr)])
    rand_sim = np.mean([nodes[node_of[a]].path_similarity(nodes[node_of[b]]) or 0 for a, b in zip(sample, rr)])
    rows.append(("Random word", rand_rel, rand_sim))

    out.append("2. Where an error lands: nearest word with a different meaning, 2,000 sample words")
    out.append(f"  {'':32}{'related in WordNet':>20}{'WordNet path similarity':>26}")
    for name, rel, sim in rows:
        out.append(f"  {name:32}{rel:>19.1%}{sim:>26.3f}")
    out.append("  (related = ancestor, descendant or sibling; path similarity: 1 = same concept)\n")

    pg = next(g for g, _, _ in geos if isinstance(g, Poincare))
    lg = next(g for g, _, _ in geos if isinstance(g, Lorentz))
    np.save("hyperbolic/lorentz_wordnet_2d.npy", lg.X)
    with open("hyperbolic/poincare_wordnet_nodes.txt", "w") as f:
        f.write("\n".join(s.name() for s in nodes) + "\n")
    r = np.linalg.norm(pg.X, axis=1)
    out.append(f"Poincare disk: {np.mean(r >= 1 - 1.1e-5):.0%} of concepts pinned at the edge of the disk "
               f"(64-bit limit, about {2 * math.atanh(1 - 1e-5):.1f} hyperbolic units from the centre)")
    lr_ = np.arccosh(lg.X[:, 0])
    out.append(f"Lorentz model: farthest concept {lr_.max():.1f} units from the centre, no pile-up\n")
    out.append("Hyperbolic (Lorentz): distance from the centre (general concepts near the middle)")
    for w in ["entity", "animal", "mammal", "dog", "poodle", "person", "king", "artifact", "car", "computer"]:
        s = wn.synsets(w, pos="n")
        if s and s[0] in ix:
            out.append(f"  {w:<10} depth {s[0].min_depth():>2} in WordNet, "
                       f"{np.arccosh(lg.X[ix[s[0]], 0]):5.2f} units from the centre")
    text = "\n".join(out)
    print(text)
    open("hyperbolic/hierarchy_results.txt", "w").write(text + "\n")


if __name__ == "__main__":
    main()
