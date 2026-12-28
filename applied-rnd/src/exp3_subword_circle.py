"""Experiment 3: 65,536-token BPE/subword 64-bit circle.

Vocabulary layout (exactly 65,536 tokens = 2**16):
  0 .. 65,278       : cl100k_base BPE tokens (first 65,279 ids)
  65,279 .. 65,534  : raw byte tokens (256 values) for lossless fallback
  65,535            : PAD token (never emitted by the encoder)

Any cl100k token id >= 65,279 is decomposed into its raw bytes, so arbitrary
text — punctuation, casing, numbers, emoji, URLs, and OOV strings — round-trips
losslessly.

Two 64-bit packing modes:
  pack4      : 4 tokens per 64-bit tick (16 bits/token, zero guard, zero waste)
  pack3_guard: 3 tokens per 64-bit tick + 16 guard bits (step = 65,536 ticks)
"""
from __future__ import annotations

import math

from .common import FULL_TICKS, load_prose, tokenize_alpha_words, tokenize_words

VOCAB_SIZE = 65536
N_BPE = 65279
BYTE_OFFSET = N_BPE
N_BYTES = 256
PAD_TOKEN = 65535  # 65279 + 256 = 65535

MESSY_TEXT = (
    "Hello, WORLD! 2025: naïve café — tokenization@example.com "
    "https://example.org/a?b=1&c=2 #hashtag @user\n"
    "OOV gibberish: xyzzyplugh qzxjkv 0123456789 3.14159 "
    "don't can't I've ALLCAPS mixedCase\n"
    "Emoji 🚀👩‍💻 and CJK 你好世界, plus dangling bytes: \x00\x01."
)


class BPE65536Tokenizer:
    """Lossless 65,536-token byte-fallback BPE tokenizer."""

    def __init__(self):
        import tiktoken

        self.enc = tiktoken.get_encoding("cl100k_base")
        if self.enc.n_vocab < N_BPE:
            raise RuntimeError("cl100k_base vocabulary is unexpectedly small")

    @property
    def vocab_size(self) -> int:
        return VOCAB_SIZE

    def encode(self, text: str) -> list[int]:
        ids = self.enc.encode(text, allowed_special=set())
        out: list[int] = []
        n_bpe = N_BPE
        byte_offset = BYTE_OFFSET
        for tid in ids:
            if tid < n_bpe:
                out.append(int(tid))
            else:
                raw = self.enc.decode_single_token_bytes(int(tid))
                out.extend(byte_offset + b for b in raw)
        return out

    def decode(self, token_ids) -> str:
        buf = bytearray()
        for tid in token_ids:
            tid = int(tid)
            if tid == PAD_TOKEN:
                continue
            if tid < N_BPE:
                buf.extend(self.enc.decode_single_token_bytes(tid))
            elif tid < BYTE_OFFSET + N_BYTES:
                buf.append(tid - BYTE_OFFSET)
            else:
                raise ValueError(f"invalid token id {tid}")
        return buf.decode("utf-8")


class SubwordCircleCodec:
    """Pack 65,536-token subwords into 64-bit angles."""

    def __init__(self, tokenizer: BPE65536Tokenizer, mode: str = "pack4"):
        self.tokenizer = tokenizer
        self.mode = mode
        self.radix = VOCAB_SIZE
        if mode == "pack4":
            self.tokens_per_tick = 4
            self.slots = self.radix ** 4  # = 2**64
            self.step = 1
            self.half_step = 0
            self.guard_ticks = 0
        elif mode == "pack3_guard":
            self.tokens_per_tick = 3
            self.slots = self.radix ** 3  # = 2**48
            self.step = FULL_TICKS // self.slots  # = 65536
            self.half_step = self.step // 2  # 32768
            self.guard_ticks = self.half_step - 1  # 32767
        else:
            raise ValueError(f"unknown mode {mode}")

    def _pad(self, token_ids: list[int]) -> list[int]:
        k = self.tokens_per_tick
        rem = len(token_ids) % k
        if rem:
            token_ids = token_ids + [PAD_TOKEN] * (k - rem)
        return token_ids

    def encode_tokens(self, token_ids) -> list[int]:
        ids = self._pad([int(t) for t in token_ids])
        ticks: list[int] = []
        k = self.tokens_per_tick
        if self.mode == "pack4":
            for i in range(0, len(ids), 4):
                a, b, c, d = ids[i : i + 4]
                ticks.append((a << 48) | (b << 32) | (c << 16) | d)
        else:
            for i in range(0, len(ids), 3):
                a, b, c = ids[i : i + 3]
                slot = (a * self.radix + b) * self.radix + c
                ticks.append(slot * self.step + self.half_step)
        return ticks

    def decode_tokens(self, ticks) -> list[int]:
        out: list[int] = []
        for tick in ticks:
            t = int(tick) % FULL_TICKS
            if self.mode == "pack4":
                out.extend(
                    [
                        (t >> 48) & 0xFFFF,
                        (t >> 32) & 0xFFFF,
                        (t >> 16) & 0xFFFF,
                        t & 0xFFFF,
                    ]
                )
            else:
                slot = t // self.step
                if slot >= self.slots:
                    slot = self.slots - 1
                slot, c = divmod(slot, self.radix)
                slot, b = divmod(slot, self.radix)
                a = slot
                out.extend([int(a), int(b), int(c)])
        # PAD is only ever appended at the end of the final chunk.
        while out and out[-1] == PAD_TOKEN:
            out.pop()
        return out

    def encode_text(self, text: str) -> tuple[list[int], list[int]]:
        token_ids = self.tokenizer.encode(text)
        return token_ids, self.encode_tokens(token_ids)

    def decode_text(self, ticks) -> str:
        return self.tokenizer.decode(self.decode_tokens(ticks))

    def roundtrip(self, text: str) -> bool:
        token_ids, ticks = self.encode_text(text)
        return self.decode_tokens(ticks) == token_ids

    def perturb_ticks(self, ticks, drift_ticks: int):
        return [(int(t) + int(drift_ticks)) % FULL_TICKS for t in ticks]


def _compression_metrics(codec: SubwordCircleCodec, text: str) -> dict:
    token_ids, ticks = codec.encode_text(text)
    decoded_tokens = codec.decode_tokens(ticks)
    decoded_text = codec.tokenizer.decode(decoded_tokens)
    chars = len(text)
    words = len(tokenize_words(text)) or len(tokenize_alpha_words(text))
    chunks = len(ticks)
    return {
        "mode": codec.mode,
        "tokens_per_tick_nominal": codec.tokens_per_tick,
        "guard_ticks": codec.guard_ticks,
        "text_chars": chars,
        "tokens": len(token_ids),
        "chunks": chunks,
        "tokens_per_word": len(token_ids) / max(1, words),
        "words": words,
        "words_per_64bit": words / max(1, chunks),
        "bits_per_char": 64.0 * chunks / max(1, chars),
        "bits_per_token": 64.0 * chunks / max(1, len(token_ids)),
        "lossless_text_roundtrip": decoded_text == text,
        "lossless_token_roundtrip": decoded_tokens == token_ids,
    }


def run(prose_chars: int | None = None) -> dict:
    tok = BPE65536Tokenizer()
    prose = load_prose()
    if prose_chars is not None:
        prose = prose[:prose_chars]
    results = {
        "vocab_size": tok.vocab_size,
        "bpe_tokens": N_BPE,
        "byte_tokens": N_BYTES,
        "pad_token": PAD_TOKEN,
        "prose": {},
        "messy": {},
        "guard_test": {},
        "empty_roundtrip": True,
    }
    for mode in ("pack4", "pack3_guard"):
        codec = SubwordCircleCodec(tok, mode)
        results["prose"][mode] = _compression_metrics(codec, prose)
        results["messy"][mode] = _compression_metrics(codec, MESSY_TEXT)
        results["empty_roundtrip"] &= codec.roundtrip("") is True

        # Guard-band / drift check on a short messy slice.
        sample = MESSY_TEXT + " " + prose[:400]
        token_ids, ticks = codec.encode_text(sample)
        if codec.guard_ticks:
            drifted = codec.perturb_ticks(ticks, codec.guard_ticks)
            guard_exact = codec.decode_tokens(drifted) == token_ids
            drifted_neg = codec.perturb_ticks(ticks, -codec.guard_ticks)
            guard_exact_neg = codec.decode_tokens(drifted_neg) == token_ids
        else:
            guard_exact = guard_exact_neg = None
        drift1 = codec.decode_tokens(codec.perturb_ticks(ticks, 1)) == token_ids
        slot1 = codec.decode_tokens(codec.perturb_ticks(ticks, codec.step)) == token_ids
        results["guard_test"][mode] = {
            "guard_plus_exact": guard_exact,
            "guard_minus_exact": guard_exact_neg,
            "plus_1_tick_exact": drift1,
            "plus_1_slot_exact": slot1,
        }

    # Baseline / ASCII reference points on the same prose.
    words = len(tokenize_words(prose))
    avg_chars = len(prose.encode("utf-8")) / max(1, words)
    results["reference"] = {
        "baseline_words_per_64bit": 3.0,
        "ascii_words_per_64bit": 8.0 / max(1e-9, avg_chars),
        "ascii_avg_word_chars": avg_chars,
    }
    return results


def print_report(res: dict) -> str:
    p4 = res["prose"]["pack4"]
    p3 = res["prose"]["pack3_guard"]
    m4 = res["messy"]["pack4"]
    m3 = res["messy"]["pack3_guard"]
    g4 = res["guard_test"]["pack4"]
    g3 = res["guard_test"]["pack3_guard"]
    return "\n".join(
        [
            "## Experiment 3 — Subword / BPE Circle (65,536 tokens)",
            "",
            "| Mode | Tokens/tick | Guard ticks | Words/64-bit | Bits/char | Messy lossless | Guard exact | +1 tick exact | +1 slot exact |",
            "|---|---:|---:|---:|---:|---|---|---|---|",
            f"| pack4 | 4 | {p4['guard_ticks']} | {p4['words_per_64bit']:.2f} | "
            f"{p4['bits_per_char']:.2f} | {m4['lossless_text_roundtrip']} | "
            f"{g4['guard_plus_exact']} | {g4['plus_1_tick_exact']} | "
            f"{g4['plus_1_slot_exact']} |",
            f"| pack3_guard | 3 | {p3['guard_ticks']} | {p3['words_per_64bit']:.2f} | "
            f"{p3['bits_per_char']:.2f} | {m3['lossless_text_roundtrip']} | "
            f"{g3['guard_plus_exact']} | {g3['plus_1_tick_exact']} | "
            f"{g3['plus_1_slot_exact']} |",
            "",
            f"- Reference: baseline {res['reference']['baseline_words_per_64bit']:.2f} "
            f"words/64-bit, ASCII ~{res['reference']['ascii_words_per_64bit']:.2f}.",
        ]
    )


if __name__ == "__main__":
    import json

    from .common import jsonable

    print(json.dumps(jsonable(run()), indent=2))
