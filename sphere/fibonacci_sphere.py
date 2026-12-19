"""FOL27 step 2: the 171,476 words on a sphere instead of a circle.

Equal spacing is impossible on a sphere for this many points, so the words go on a
Fibonacci (golden-angle) spiral, which is close to even: word i (alphabetical order) sits at

    z_i   = 1 - (2i + 1) / N           height, pole to pole
    lon_i = i * 137.5077...deg         golden angle around the axis

A word is stored as two angles (latitude, longitude), each quantized to b bits, and
decoded as the nearest word on the sphere. This script measures:
  1. how evenly the spiral spaces the words,
  2. the fewest bits per angle that still decode every word,
  3. what a word's neighbours are, and where 2D drift sends it.

Run (from the repo root):  pip install numpy scipy && python sphere/fibonacci_sphere.py
"""
import math
import sys

import numpy as np
from scipy.spatial import cKDTree

GOLDEN = math.pi * (3 - math.sqrt(5))  # 137.507...deg in radians


def load(path="data/words.txt"):
    return [w.strip() for w in open(path) if w.strip()]


def fibonacci_sphere(n):
    i = np.arange(n)
    z = 1 - (2 * i + 1) / n
    lon = (i * GOLDEN) % (2 * np.pi)
    lat = np.arcsin(z)
    return lat, lon


def xyz(lat, lon):
    c = np.cos(lat)
    return np.stack([c * np.cos(lon), c * np.sin(lon), np.sin(lat)], -1)


class SphereCodec:
    """Word <-> (latitude, longitude), each angle stored in `bits` bits."""

    def __init__(self, words, bits):
        self.words, self.bits = words, bits
        self.lat, self.lon = fibonacci_sphere(len(words))
        self.tree = cKDTree(xyz(self.lat, self.lon))
        self.q = 2 ** bits

    def quantize(self, lat, lon):
        a = np.round((lat + np.pi / 2) / np.pi * (self.q - 1)).astype(np.int64)
        b = np.round(lon / (2 * np.pi) * self.q).astype(np.int64) % self.q
        return a, b

    def dequantize(self, a, b):
        return a / (self.q - 1) * np.pi - np.pi / 2, b / self.q * 2 * np.pi

    def nearest(self, lat, lon):
        return self.tree.query(xyz(lat, lon))[1]

    def roundtrip_errors(self):
        lat, lon = self.dequantize(*self.quantize(self.lat, self.lon))
        return int((self.nearest(lat, lon) != np.arange(len(self.words))).sum())


def main(path):
    words = load(path)
    n = len(words)
    idx = {w: i for i, w in enumerate(words)}
    lat, lon = fibonacci_sphere(n)
    P = xyz(lat, lon)
    tree = cKDTree(P)

    # 1. spacing
    d, nb = tree.query(P, k=7)
    nn = np.degrees(2 * np.arcsin(d[:, 1] / 2))  # nearest neighbour, great-circle degrees
    ideal = math.degrees(math.sqrt(8 * math.pi / (math.sqrt(3) * n)))  # perfect hexagonal packing
    print(f"Words on the sphere: {n:,}")
    print(f"Circle spacing:  {360 / (n + 1):.5f} deg between neighbours (2 neighbours each)")
    print(f"Sphere spacing:  nearest neighbour {nn.mean():.4f} deg on average "
          f"(min {nn.min():.4f}, max {nn.max():.4f}); perfect hexagons would give {ideal:.4f}")
    print(f"                 that is {nn.mean() / (360 / (n + 1)):.0f}x more room than the circle")
    six = np.degrees(2 * np.arcsin(d[:, 1:] / 2))
    print(f"Neighbours within 1.2x the nearest distance: {np.mean((six <= nn[:, None] * 1.2).sum(1)):.1f} on average")
    earth = 510_072_000 / n
    print(f"On Earth: {earth:,.0f} km^2 per word, neighbours about "
          f"{math.radians(nn.mean()) * 6371:.0f} km apart\n")

    # 2. bits per angle
    print("Fewest bits per angle that decode every word:")
    best = None
    for b in range(8, 17):
        errs = SphereCodec(words, b).roundtrip_errors()
        print(f"  {b:2d} bits/angle = {2 * b} bits/word: {errs:,} words decode wrong")
        if errs == 0 and best is None:
            best = b
    print(f"  -> {2 * best} bits per word on the sphere vs {math.log2(n + 1):.1f} on the circle "
          f"(ideal) and 21.3 in the 64-bit circle encoder (3 words per 64 bits)")
    print(f"     64-bit number: {64 // (2 * best)} words on the sphere, 3 on the circle\n")

    # 3. neighbours and drift
    for w in ["life", "king", "queen"]:
        i = idx[w]
        ns = [(words[j], j - i) for j in nb[i, 1:]]
        print(f"Sphere neighbours of '{w}' (alphabetical distance in words):")
        print("   " + ", ".join(f"{x} ({o:+d})" for x, o in ns))
    print()
    codec = SphereCodec(words, best)
    i = idx["life"]
    rng = np.random.default_rng(0)
    print(f"2D drift on 'life' ({best}-bit angles), 12 random directions per distance:")
    for dist in [0.10, 0.20, 0.25, 0.30, 0.40]:
        out = []
        for ang in rng.uniform(0, 2 * np.pi, 12):
            # move dist degrees along a random bearing
            la, lo, r, t = lat[i], lon[i], math.radians(dist), ang
            la2 = math.asin(math.sin(la) * math.cos(r) + math.cos(la) * math.sin(r) * math.cos(t))
            lo2 = lo + math.atan2(math.sin(t) * math.sin(r) * math.cos(la),
                                  math.cos(r) - math.sin(la) * math.sin(la2))
            a, b = codec.quantize(np.array([la2]), np.array([lo2 % (2 * np.pi)]))
            out.append(words[codec.nearest(*codec.dequantize(a, b))[0]])
        wrong = [x for x in out if x != "life"]
        print(f"  {dist:.2f} deg: {12 - len(wrong):2d}/12 recovered"
              + (f"; errors -> {', '.join(sorted(set(wrong)))}" if wrong else ""))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/words.txt")
