"""FOL27 step 3a: a Poincare-disk codebook. Common words near the centre, rare words at the edge.

Every word gets a code whose length depends on how common it is (a Huffman code built from
present-day word frequencies, wordfreq). Drawn in the Poincare disk, the code tree has every
word at a hyperbolic radius proportional to its code length: the disk's room grows
exponentially outward, exactly like the number of possible codes of each length. A word's
code is its path from the centre (0 = left branch, 1 = right).

The codebook is built from wordfreq only; the test texts are never used to build it.
Words not in the 171,476-word list are sent as an escape code followed by 5 bits per letter.

Compared on the same normalised text (lowercase words, no punctuation, as in the circle encoder):
  ASCII, the fixed 18-bit slot code (circle/sphere), this codebook, and general compressors
  (gzip, bzip2, xz) applied to the ASCII text.

Run (from the repo root):
  pip install wordfreq nltk
  python hyperbolic/poincare_codebook.py PATH_TO/nltk_data/corpora/gutenberg
"""
import bz2
import glob
import gzip
import heapq
import lzma
import math
import os
import re
import sys

from wordfreq import word_frequency

ESC = "<esc>"
ESC_P = 0.01   # share of tokens assumed to be outside the list (a guess, not fitted to the texts)
TAU = 0.35     # hyperbolic length of one tree edge, for the drawing


def huffman(probs):
    heap = [(p, i, s) for i, (s, p) in enumerate(probs.items())]
    heapq.heapify(heap)
    nxt = len(heap)
    kids = {}
    while len(heap) > 1:
        p1, i1, a = heapq.heappop(heap)
        p2, i2, b = heapq.heappop(heap)
        node = ("node", nxt)
        kids[node] = (a, b)
        heapq.heappush(heap, (p1 + p2, nxt, node))
        nxt += 1
    root = heap[0][2]
    codes, stack = {}, [(root, "")]
    while stack:
        n, c = stack.pop()
        if n in kids:
            stack += [(kids[n][0], c + "0"), (kids[n][1], c + "1")]
        else:
            codes[n] = c or "0"
    return codes


def letters(w):
    return "".join(format(ord(ch) - 97, "05b") for ch in w) + "11111"


def encode(tokens, codes):
    out = []
    for t in tokens:
        if t in codes:
            out.append(codes[t])
        else:
            out.append(codes[ESC] + letters(t))
    return "".join(out)


def decode(bits, codes):
    inv = {c: w for w, c in codes.items()}
    out, cur, i = [], "", 0
    while i < len(bits):
        cur += bits[i]
        i += 1
        if cur in inv:
            w = inv[cur]
            cur = ""
            if w == ESC:
                s = ""
                while bits[i:i + 5] != "11111":
                    s += chr(int(bits[i:i + 5], 2) + 97)
                    i += 5
                i += 5
                w = s
            out.append(w)
    return out


def poincare_radius(depth):
    return math.tanh(depth * TAU / 2)  # Euclidean radius in the disk for hyperbolic distance depth*TAU


def main(corpus):
    words = [w.strip() for w in open("data/words.txt") if w.strip()]
    f = {w: word_frequency(w, "en") for w in words}
    floor = min(v for v in f.values() if v > 0) / 2
    tot = sum(max(v, floor) for v in f.values())
    probs = {w: (1 - ESC_P) * max(v, floor) / tot for w, v in f.items()}
    probs[ESC] = ESC_P
    codes = huffman(probs)
    fixed = math.ceil(math.log2(len(codes)))  # 18 bits: 171,477 slots incl. escape

    lens = {w: len(c) for w, c in codes.items()}
    print(f"Codebook: {len(codes):,} entries (171,476 words + escape)")
    print(f"Code length: shortest {min(lens.values())} bits, longest {max(lens.values())} bits; "
          f"fixed-slot code: {fixed} bits")
    print("Where words sit in the Poincare disk (code length = rings out from the centre):")
    for w in ["the", "of", "and", "king", "queen", "computer", "circle", "serendipity", "kenosises"]:
        d = lens[w]
        print(f"  {w:<12} {codes[w] if d <= 8 else codes[w][:8] + '...':<12} {d:>2} bits  "
              f"ring {d:>2}, disk radius {poincare_radius(d):.6f}")
    print()

    files = sorted(glob.glob(os.path.join(corpus, "*.txt")))
    rows, all_tokens = [], []
    for p in files:
        text = open(p, encoding="latin-1").read()
        toks = re.findall(r"[a-z]+", text.lower())
        all_tokens += toks
        rows.append((os.path.basename(p)[:-4], toks))
    rows.append(("ALL 18 BOOKS", all_tokens))

    head = (f"{'text':<26}{'words':>10}{'not in list':>12}{'ASCII':>9}{'fixed 18b':>11}"
            f"{'Poincare':>10}{'gzip':>8}{'bzip2':>8}{'xz':>8}")
    print("Bits per word on the same normalised text (lower is better):")
    print(head)
    results = []
    for name, toks in rows:
        n = len(toks)
        ascii_bytes = " ".join(toks).encode()
        bits = encode(toks, codes)
        oov = sum(t not in codes for t in toks)
        fixed_bits = sum(fixed + (5 * len(t) + 5 if t not in codes else 0) for t in toks)
        r = {
            "ascii": len(ascii_bytes) * 8 / n,
            "fixed": fixed_bits / n,
            "poincare": len(bits) / n,
            "gzip": len(gzip.compress(ascii_bytes, 9)) * 8 / n,
            "bzip2": len(bz2.compress(ascii_bytes, 9)) * 8 / n,
            "xz": len(lzma.compress(ascii_bytes, preset=9)) * 8 / n,
        }
        results.append((name, n, oov, r))
        print(f"{name:<26}{n:>10,}{oov / n:>11.1%}{r['ascii']:>9.1f}{r['fixed']:>11.1f}"
              f"{r['poincare']:>10.1f}{r['gzip']:>8.1f}{r['bzip2']:>8.1f}{r['xz']:>8.1f}")

    # exact round trip on the full corpus
    bits = encode(all_tokens, codes)
    assert decode(bits, codes) == all_tokens
    print(f"\nRound trip: all {len(all_tokens):,} words decoded exactly from {len(bits) / 8 / 1e6:.2f} MB")
    _, n, _, r = results[-1]
    print(f"Words per 64 bits: ASCII {64 / r['ascii']:.1f}, fixed slots {64 / r['fixed']:.1f}, "
          f"Poincare codebook {64 / r['poincare']:.1f}, xz {64 / r['xz']:.1f}")

    # short messages: every 12-word chunk compressed on its own, as a chat message or tweet would be
    print("\nShort messages (each chunk encoded on its own), bits per word:")
    for size in (12, 50):
        chunks = [all_tokens[i:i + size] for i in range(0, len(all_tokens) - size, size * 37)]
        m = sum(len(c) for c in chunks)
        asc = sum(len(" ".join(c)) * 8 for c in chunks) / m
        poi = sum(len(encode(c, codes)) for c in chunks) / m
        gz = sum(len(gzip.compress(" ".join(c).encode(), 9)) * 8 for c in chunks) / m
        bz = sum(len(bz2.compress(" ".join(c).encode(), 9)) * 8 for c in chunks) / m
        xz = sum(len(lzma.compress(" ".join(c).encode(), preset=9)) * 8 for c in chunks) / m
        print(f"  {size:>2}-word messages ({len(chunks):,} samples): ASCII {asc:.1f}, Poincare {poi:.1f}, "
              f"gzip {gz:.1f}, bzip2 {bz:.1f}, xz {xz:.1f}")


if __name__ == "__main__":
    main(sys.argv[1])
