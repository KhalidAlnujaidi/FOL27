"""Baseline: equal-arc 64-bit circular encoder packing 3 words per angle.

slot = (w1 * R + w2) * R + w3,  R = N + 1  (last index N is <EMPTY>)
tick = slot * step + floor(step / 2),  step = floor(2**64 / R**3)

All tick arithmetic uses Python arbitrary-precision integers; float64 only has
53 bits of significand and cannot represent the 64-bit angle exactly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from .common import FULL_TICKS, RADIX, VOCAB_SIZE, load_vocab, tokenize_words


@dataclass
class EqualArcCircleCodec:
    """Generic equal-arc circle encoder over an arbitrary radix and words-per-tick."""

    vocab_size: int = VOCAB_SIZE
    words_per_tick: int = 3
    words: Sequence[str] | None = None

    def __post_init__(self) -> None:
        self.radix = self.vocab_size + 1  # sentinel <EMPTY> = vocab_size
        self.slots = self.radix ** self.words_per_tick
        self.step = FULL_TICKS // self.slots
        self.half_step = self.step // 2
        self.guard_ticks = max(0, self.half_step - 1)
        self.empty_index = self.vocab_size
        self.word_to_index: dict[str, int] = {}
        if self.words is not None:
            if len(self.words) != self.vocab_size:
                raise ValueError(
                    f"expected {self.vocab_size} words, got {len(self.words)}"
                )
            self.word_to_index = {w: i for i, w in enumerate(self.words)}

    # ---- slot / word-index arithmetic -------------------------------------
    def pack_indices(self, indices: Sequence[int]) -> int:
        if len(indices) != self.words_per_tick:
            raise ValueError(f"need exactly {self.words_per_tick} indices")
        slot = 0
        for idx in indices:
            idx = int(idx)
            if idx < 0 or idx >= self.radix:
                raise ValueError(f"index {idx} outside radix {self.radix}")
            slot = slot * self.radix + idx
        return slot

    def pack_words(self, words: Sequence[str]) -> int:
        if not self.word_to_index:
            raise ValueError("codec was created without a word list")
        pad = [self.empty_index] * self.words_per_tick
        for i, word in enumerate(words[: self.words_per_tick]):
            pad[i] = self.word_to_index[word.lower()]
        return self.pack_indices(pad)

    def unpack_indices(self, slot: int) -> list[int]:
        out = [0] * self.words_per_tick
        for i in range(self.words_per_tick - 1, -1, -1):
            slot, out[i] = divmod(int(slot), self.radix)
        return out

    # ---- 64-bit tick arithmetic -------------------------------------------
    def encode_slot(self, slot: int) -> int:
        if slot < 0 or slot >= self.slots:
            raise ValueError(f"slot {slot} outside [0, {self.slots})")
        tick = slot * self.step + self.half_step
        return int(tick % FULL_TICKS)

    def decode_tick(self, tick: int) -> int:
        tick = int(tick) % FULL_TICKS
        # floor division by step maps the center and its +/-guard zone to slot.
        slot = tick // self.step
        if slot >= self.slots:
            slot = self.slots - 1
        return int(slot)

    def encode_triplet(self, indices: Sequence[int]) -> int:
        return self.encode_slot(self.pack_indices(indices))

    def decode_triplet(self, tick: int) -> list[int]:
        return self.unpack_indices(self.decode_tick(tick))

    def perturb(self, tick: int, drift_ticks: int) -> int:
        return int((int(tick) + int(drift_ticks)) % FULL_TICKS)

    # ---- convenience phrase API -------------------------------------------
    def encode_phrase_indices(self, indices: Sequence[int]) -> list[int]:
        ticks = []
        k = self.words_per_tick
        for start in range(0, len(indices), k):
            chunk = list(indices[start : start + k])
            chunk += [self.empty_index] * (k - len(chunk))
            ticks.append(self.encode_triplet(chunk))
        return ticks

    def decode_phrase_indices(self, ticks: Sequence[int]) -> list[int]:
        out: list[int] = []
        for tick in ticks:
            for idx in self.decode_triplet(tick):
                if idx != self.empty_index:
                    out.append(idx)
        return out

    def angle_of_tick(self, tick: int) -> float:
        from .common import TWO_PI

        return TWO_PI * (int(tick) % FULL_TICKS) / FULL_TICKS

    def tick_of_angle(self, angle: float) -> int:
        from .common import TWO_PI

        return int(round((angle % TWO_PI) / TWO_PI * FULL_TICKS)) % FULL_TICKS


def run() -> dict:
    """Return baseline codec parameters and a quick self-check."""
    from .common import ensure_dirs

    ensure_dirs()
    words = load_vocab(VOCAB_SIZE)
    codec = EqualArcCircleCodec(VOCAB_SIZE, 3, words=words)

    sample_indices = [
        [0, 1, 2],
        [codec.empty_index, 10, 12],
        [codec.radix - 2, codec.radix - 2, codec.radix - 2],
    ]
    ok = True
    for triple in sample_indices:
        tick = codec.encode_triplet(triple)
        ok &= codec.decode_triplet(tick) == triple
        if codec.guard_ticks:
            ok &= codec.decode_triplet(codec.perturb(tick, codec.guard_ticks)) == triple
            ok &= codec.decode_triplet(codec.perturb(tick, -codec.guard_ticks)) == triple

    return {
        "vocab_size": VOCAB_SIZE,
        "radix": codec.radix,
        "words_per_tick": 3,
        "slots": codec.slots,
        "step_ticks": codec.step,
        "half_step_ticks": codec.half_step,
        "guard_ticks": codec.guard_ticks,
        "guard_bits": float(np.log2(codec.step)),
        "words_per_64bit": 3.0,
        "ascii_words_per_64bit": None,
        "self_check_ok": bool(ok),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2))
