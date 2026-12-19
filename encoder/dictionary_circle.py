"""My Dictionary Circle, on the 171,476-word circle.

Every word sits at its own evenly spaced angle on one circle (slot 0 is an empty
padding word, so there are 171,477 slots). A phrase is packed into angles stored as
unsigned integers ("ticks"):

  64-bit mode: 3 words per angle (8 bytes)
  32-bit mode: 1 word per angle (4 bytes)

Packing is mixed-radix, not bit fields. 171,477 is not a power of two, so giving each
word 18 bits would waste about 1.8 bits per word. Instead:

    slot  = (w1 * R + w2) * R + w3          (R = 171,477)
    tick  = slot * G + G // 2               (G = guard ticks per slot)

Word 1 therefore lands exactly on its own angle on the circle, word 2 slices that
word's arc into R pieces, word 3 slices again, and the pointer sits in the middle of a
G-tick guard zone so small angular drift still decodes correctly.

Run (from the repo root):  python encoder/dictionary_circle.py data/words.txt
words.txt: one word per line, sorted (the 171,476-word list).
"""
import re
import struct
import sys


class DictionaryCircle:
    def __init__(self, words, bits, words_per_angle):
        self.vocab = [""] + list(words)  # slot 0 = padding for short chunks
        self.index = {w: i for i, w in enumerate(self.vocab)}
        self.R = len(self.vocab)
        self.bits, self.k = bits, words_per_angle
        self.ticks = 2 ** bits
        self.slots = self.R ** self.k
        self.G = self.ticks // self.slots  # guard ticks per slot
        if self.G < 1:
            raise ValueError(f"{self.k} words do not fit in {bits} bits")
        self.fmt = ">Q" if bits == 64 else ">I"

    # one angle
    def pack(self, chunk):
        slot = 0
        for w in chunk:
            slot = slot * self.R + self.index[w]
        return slot * self.G + self.G // 2

    def unpack(self, tick):
        slot = (tick % self.ticks) // self.G
        ids = []
        for _ in range(self.k):
            slot, i = divmod(slot, self.R)
            ids.append(i)
        return [self.vocab[i] for i in reversed(ids) if i]

    def degrees(self, tick):
        return tick / self.ticks * 360

    # whole phrases
    def tokens(self, phrase):
        words = re.findall(r"[a-z]+", phrase.lower())
        missing = [w for w in words if w not in self.index]
        if missing:
            raise KeyError(f"not on the circle: {', '.join(missing)}")
        return words

    def encode(self, phrase):
        words = self.tokens(phrase)
        ticks = [self.pack((words[i:i + self.k] + [""] * self.k)[:self.k])
                 for i in range(0, len(words), self.k)]
        return b"".join(struct.pack(self.fmt, t) for t in ticks), ticks

    def decode(self, data):
        size = self.bits // 8
        out = []
        for o in range(0, len(data), size):
            (t,) = struct.unpack(self.fmt, data[o:o + size])
            out += self.unpack(t)
        return " ".join(out)


def main(path):
    words = [w.strip() for w in open(path) if w.strip()]
    assert words == sorted(words), "word list must be sorted"
    c64 = DictionaryCircle(words, 64, 3)
    c32 = DictionaryCircle(words, 32, 1)

    print(f"Words on the circle: {len(words):,} (+1 padding slot = {c64.R:,} slots)")
    print(f"Angle between words: {360 / c64.R:.6f} degrees")
    print(f"64-bit mode: 3 words/angle, {c64.slots:,} combinations, "
          f"guard zone {c64.G:,} ticks (+/-{c64.G // 2:,})")
    print(f"32-bit mode: 1 word/angle,  guard zone {c32.G:,} ticks (+/-{c32.G // 2:,})")
    half = c64.vocab[(c64.R + 1) // 2]
    print(f"180-degree line (first half / second half): '{half}'\n")

    phrases = [
        "circle of life",
        "infinite information inside",
        "deep learning geometry",
        "the king and queen ruled the kingdom",
        "meditate on infinity and binary circle compression",
    ]
    for p in phrases:
        ascii_len = len(p.encode("ascii"))
        print(f'"{p}"  ASCII {ascii_len} bytes')
        for c in (c64, c32):
            data, ticks = c.encode(p)
            assert c.decode(data) == " ".join(c.tokens(p))
            saved = (1 - len(data) / ascii_len) * 100
            print(f"  {c.bits}-bit: {len(data)} bytes, {len(ticks)} angle(s), {saved:.1f}% smaller than ASCII")
            if c is c64:
                for t in ticks:
                    print(f"      {' '.join(c.unpack(t)):<30} {c.degrees(t):.12f} deg  tick {t:,}")
        print()

    print("Drift test on 'circle of life' (64-bit):")
    _, (t,) = c64.encode("circle of life")
    g = c64.G // 2
    for drift in (-g, -1000, 0, 1000, g - 1, g, g + 1):
        got = " ".join(c64.unpack(t + drift))
        ok = "recovered" if got == "circle of life" else f"CORRUPTED -> '{got}'"
        print(f"  {drift:+6d} ticks: {ok}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/words.txt")
