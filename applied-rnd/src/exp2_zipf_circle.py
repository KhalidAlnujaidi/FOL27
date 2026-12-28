"""Experiment 2: Zipfian variable-width arcs + 64-bit arithmetic coder.

Instead of equal 1/R slices, the circle is subdivided into probability
intervals proportional to wordfreq probabilities (with a floor for rare words
and a small end-of-chunk symbol).  A chunk of words is encoded by nested
interval subdivision; the decoder follows the same intervals until it hits the
end-of-chunk symbol.  Greedy chunking stops just before the next word + EOS
would no longer fit in 64 bits.
"""
from __future__ import annotations

import math

import numpy as np

from .common import (
    CACHE_DIR,
    FULL_TICKS,
    ensure_dirs,
    load_prose,
    load_vocab,
    tokenize_words,
    VOCAB_SIZE,
)


class ZipfArithmeticCodec:
    """Finite-precision 64-bit arithmetic coder over a word probability model."""

    def __init__(
        self,
        words,
        weights,
        *,
        p_eos: float = 1e-6,
        total_precision: int = 1 << 48,
    ):
        self.words = list(words)
        self.n_words = len(self.words)
        self.word_to_index = {w: i for i, w in enumerate(self.words)}
        self.p_eos = float(p_eos)
        self.total = int(total_precision)

        w = np.asarray(weights, dtype=np.float64)
        if w.ndim != 1 or w.shape[0] != self.n_words:
            raise ValueError("weights must match words length")
        if not np.all(np.isfinite(w)) or np.any(w <= 0):
            raise ValueError("weights must be finite and positive")
        w = w / w.sum()

        eos_freq = max(1, int(round(self.p_eos * self.total)))
        target = self.total - eos_freq
        if target <= self.n_words:
            raise ValueError("total_precision too small for vocabulary")
        freq = np.maximum(1, np.rint(w * target).astype(np.int64))
        diff = target - int(freq.sum())
        if diff != 0:
            j = int(np.argmax(freq))
            freq[j] += diff
            if freq[j] < 1:
                raise ValueError("could not normalize integer frequencies")

        self.eos_index = self.n_words
        self.freqs = np.concatenate([freq, [eos_freq]]).astype(np.int64)
        self.cum = np.concatenate(
            [[0], np.cumsum(self.freqs, dtype=np.int64)]
        ).astype(np.int64)
        self.cum_list = [int(x) for x in self.cum]
        self.eos_lo = int(self.cum[self.eos_index])
        self.eos_hi = int(self.cum[self.eos_index + 1])
        self.p_eos_actual = eos_freq / self.total

    # ---- core integer interval arithmetic ---------------------------------
    def _encode_chunk(self, indices: list[int], start: int) -> tuple[int, int]:
        low, high = 0, FULL_TICKS
        total = self.total
        cum = self.cum_list
        eos_lo, eos_hi = self.eos_lo, self.eos_hi
        n = 0
        length = len(indices)
        while start + n < length:
            idx = int(indices[start + n])
            width = high - low
            cl = low + (width * cum[idx]) // total
            ch = low + (width * cum[idx + 1]) // total
            if ch <= cl:
                break
            w2 = ch - cl
            el = cl + (w2 * eos_lo) // total
            eh = cl + (w2 * eos_hi) // total
            if eh <= el:
                break
            low, high = cl, ch
            n += 1
        if n == 0:
            idx = int(indices[start])
            p = self.freqs[idx] / self.total
            raise ValueError(
                f"single symbol (p={p:.3e}) plus EOS does not fit in 64 bits"
            )
        width = high - low
        el = low + (width * eos_lo) // total
        eh = low + (width * eos_hi) // total
        if eh <= el:
            raise RuntimeError("EOS interval collapsed")
        tick = el + (eh - el) // 2
        return int(tick), n

    def decode_chunk(self, tick: int) -> list[int]:
        tick = int(tick) % FULL_TICKS
        low, high = 0, FULL_TICKS
        total = self.total
        out: list[int] = []
        while True:
            width = high - low
            if width <= 0:
                raise ValueError("invalid empty interval")
            target = (total * (tick - low + 1) - 1) // width
            target = max(0, min(total - 1, int(target)))
            idx = int(np.searchsorted(self.cum, target, side="right") - 1)
            if idx < 0:
                idx = 0
            if idx > self.eos_index:
                idx = self.eos_index
            if idx == self.eos_index:
                break
            new_low = low + (width * int(self.cum[idx])) // total
            new_high = low + (width * int(self.cum[idx + 1])) // total
            if new_high <= new_low:
                raise ValueError("tick falls outside a valid symbol interval")
            low, high = new_low, new_high
            out.append(idx)
            if len(out) > 10_000:
                raise ValueError("decoder did not terminate")
        return out

    # ---- sequence / text API ----------------------------------------------
    def encode_indices(self, indices):
        indices = [int(i) for i in indices]
        if not indices:
            return [], []
        ticks: list[int] = []
        chunks: list[list[int]] = []
        pos = 0
        while pos < len(indices):
            tick, n = self._encode_chunk(indices, pos)
            ticks.append(tick)
            chunks.append(indices[pos : pos + n])
            pos += n
        return ticks, chunks

    def decode_ticks(self, ticks) -> list[int]:
        out: list[int] = []
        for tick in ticks:
            out.extend(self.decode_chunk(tick))
        return out

    def encode_words(self, words):
        indices = [self.word_to_index[w.lower()] for w in words]
        return self.encode_indices(indices)

    def decode_to_words(self, ticks) -> list[str]:
        return [self.words[i] for i in self.decode_ticks(ticks)]


def build_zipf_codec(
    n: int = VOCAB_SIZE,
    *,
    floor_prob: float = 1e-7,
    p_eos: float = 1e-6,
    use_cache: bool = True,
) -> ZipfArithmeticCodec:
    ensure_dirs()
    words = load_vocab(n)
    cache = CACHE_DIR / f"zipf_probs_en_{n}_{floor_prob:.0e}.npy"
    if use_cache and cache.exists():
        weights = np.load(cache, allow_pickle=False)
        if weights.shape == (n,):
            return ZipfArithmeticCodec(words, weights, p_eos=p_eos)
    from wordfreq import zipf_frequency

    raw = np.asarray(
        [10.0 ** zipf_frequency(w, "en") for w in words], dtype=np.float64
    )
    p = raw / raw.sum()
    p = np.maximum(p, floor_prob)
    p = p / p.sum()
    if use_cache:
        np.save(cache, p)
    return ZipfArithmeticCodec(words, p, p_eos=p_eos)


def run(n: int = VOCAB_SIZE, max_prose_words: int | None = None) -> dict:
    codec = build_zipf_codec(n)
    text = load_prose(max_words=max_prose_words)
    tokens = tokenize_words(text)
    known = [w for w in tokens if w in codec.word_to_index]
    oov = len(tokens) - len(known)
    indices = [codec.word_to_index[w] for w in known]

    ticks, chunks = codec.encode_indices(indices)
    decoded = codec.decode_ticks(ticks)
    lossless = decoded == indices
    words_per_tick = len(indices) / max(1, len(ticks))
    # ASCII pays for spaces/punctuation too: use raw UTF-8 chars per word.
    raw_chars = len(text.encode("utf-8"))
    avg_chars = raw_chars / max(1, len(tokens))
    ascii_words_per_64bit = 8.0 / avg_chars if avg_chars > 0 else 0.0
    chunk_lens = [len(c) for c in chunks]

    return {
        "vocab_size": n,
        "floor_prob": 1e-7,
        "p_eos": codec.p_eos_actual,
        "prose_tokens_total": len(tokens),
        "prose_tokens_encoded": len(indices),
        "oov_tokens": oov,
        "oov_rate": oov / max(1, len(tokens)),
        "ticks": len(ticks),
        "avg_words_per_64bit": float(words_per_tick),
        "bits_per_word": 64.0 / words_per_tick if words_per_tick else None,
        "chunk_len_min": int(min(chunk_lens)) if chunk_lens else 0,
        "chunk_len_mean": float(np.mean(chunk_lens)) if chunk_lens else 0.0,
        "chunk_len_max": int(max(chunk_lens)) if chunk_lens else 0,
        "lossless_roundtrip": bool(lossless),
        "baseline_words_per_64bit": 3.0,
        "ascii_words_per_64bit": float(ascii_words_per_64bit),
        "ascii_avg_word_chars": avg_chars,
        "gain_vs_baseline": float(words_per_tick / 3.0),
        "gain_vs_ascii": float(words_per_tick / ascii_words_per_64bit)
        if ascii_words_per_64bit
        else None,
    }


def print_report(res: dict) -> str:
    return "\n".join(
        [
            "## Experiment 2 — Zipfian Arithmetic Circle",
            "",
            f"- Prose tokens: {res['prose_tokens_encoded']} encoded "
            f"({100*res['oov_rate']:.2f}% OOV skipped)",
            f"- Words per 64-bit angle: **{res['avg_words_per_64bit']:.2f}** "
            f"(baseline 3.00, ASCII ~{res['ascii_words_per_64bit']:.2f})",
            f"- Bits per word: {res['bits_per_word']:.2f}; chunk length "
            f"{res['chunk_len_min']}–{res['chunk_len_max']} "
            f"(mean {res['chunk_len_mean']:.2f})",
            f"- Lossless round-trip: {res['lossless_roundtrip']}",
        ]
    )


if __name__ == "__main__":
    import json

    from .common import jsonable

    print(json.dumps(jsonable(run()), indent=2))
