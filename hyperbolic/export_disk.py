"""Export both Poincare-disk layouts for the viewer (hyperbolic/disk/).

Positions are stored as hyperboloid coordinates (x1, x2), with x0 = sqrt(1 + x1^2 + x2^2), so
points far from the centre keep full precision; the viewer projects them into the disk.

codebook.csv: every word of the Poincare codebook, placed by its code: ring = code length
              (hyperbolic radius = length * TAU), angle = the code read as a binary fraction.
wordnet.csv:  the trained 2D hyperbolic (Lorentz) embedding of WordNet nouns.

Run (from the repo root, after the two experiments):
  NLTK_DATA=PATH_TO/nltk_data python hyperbolic/export_disk.py
"""
import math
import sys

import numpy as np

sys.path.insert(0, "hyperbolic")
from poincare_codebook import ESC, ESC_P, TAU, huffman  # noqa: E402
from wordfreq import word_frequency  # noqa: E402


def codebook():
    words = [w.strip() for w in open("data/words.txt") if w.strip()]
    f = {w: word_frequency(w, "en") for w in words}
    floor = min(v for v in f.values() if v > 0) / 2
    tot = sum(max(v, floor) for v in f.values())
    probs = {w: (1 - ESC_P) * max(v, floor) / tot for w, v in f.items()}
    probs[ESC] = ESC_P
    codes = huffman(probs)
    with open("hyperbolic/disk/codebook.csv", "w") as out:
        out.write("word,x,y,bits\n")
        for w in words:
            c = codes[w]
            ang = (int(c, 2) + 0.5) / 2 ** len(c) * 2 * math.pi
            r = math.sinh(len(c) * TAU)
            out.write(f"{w},{r * math.cos(ang):.10g},{r * math.sin(ang):.10g},{len(c)}\n")


def wordnet():
    from nltk.corpus import wordnet as wn
    X = np.load("hyperbolic/lorentz_wordnet_2d.npy")[:, 1:]
    names = open("hyperbolic/poincare_wordnet_nodes.txt").read().split()
    top = {}
    for nm in names:
        s = wn.synset(nm)
        path = s.hypernym_paths()[0]
        top[nm] = path[2].lemma_names()[0] if len(path) > 2 else path[-1].lemma_names()[0]
    cats = sorted(set(top.values()), key=lambda c: -list(top.values()).count(c))[:11]
    with open("hyperbolic/disk/wordnet.csv", "w") as out:
        out.write("word,x,y,depth,cat\n")
        for nm, (x, y) in zip(names, X):
            s = wn.synset(nm)
            c = cats.index(top[nm]) if top[nm] in cats else 11
            out.write(f"{s.lemma_names()[0].replace(',', ' ')},{x:.9g},{y:.9g},{s.min_depth()},{c}\n")
    with open("hyperbolic/disk/wordnet_cats.txt", "w") as out:
        out.write("\n".join(c.replace("_", " ") for c in cats) + "\nother\n")


if __name__ == "__main__":
    codebook()
    wordnet()
