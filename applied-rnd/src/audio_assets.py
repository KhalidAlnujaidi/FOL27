"""Shared asset loading + message snapping for standalone audio CLI tools."""
from __future__ import annotations

import numpy as np

from .common import ROOT
from .hybrid_frame import SEMANTIC_WORDS
from .lm_scorer import FallbackNgramLM
from .phase2_vocab_aug import OOVSnapper
from .vocab_embeddings import load_phase2_vocab

ARTIFACT_DIR = ROOT / "experiments" / "phase2_artifacts"
CODEBOOK_PATH = ARTIFACT_DIR / "s7_antonym.npy"


def load_audio_assets(*, need_lm: bool = True, need_snapper: bool = False):
    vocab = load_phase2_vocab()
    if CODEBOOK_PATH.exists():
        cb = np.load(CODEBOOK_PATH).astype(np.float64)
        if cb.shape != (vocab.size, 8):
            cb = None
    else:
        cb = None
    if cb is None:
        # Fallback: build the Phase-5 S7_antonym codebook from scratch.
        from run_letters_prep import prepare_letters_assets
        assets = prepare_letters_assets()
        cb = assets["codebooks"]["antonym"].astype(np.float64)
    lm = FallbackNgramLM(vocab.words) if need_lm else None
    snapper = (
        OOVSnapper(vocab, guardrail=True, base_vocab=vocab)
        if need_snapper else None
    )
    return vocab, cb, lm, snapper


def message_to_six_ids(snapper: OOVSnapper, vocab, text: str) -> tuple[list[str], np.ndarray]:
    """Snap arbitrary human input to exactly SEMANTIC_WORDS codebook words."""
    res = snapper.preprocess(text)
    toks = list(res["tokens"])
    if not toks:
        toks = ["medical"]
    if len(toks) > SEMANTIC_WORDS:
        toks = toks[:SEMANTIC_WORDS]
    while len(toks) < SEMANTIC_WORDS:
        toks.append("now")
    ids = np.asarray([vocab.index(t) for t in toks], dtype=np.int64)
    return toks, ids


__all__ = [
    "ARTIFACT_DIR",
    "CODEBOOK_PATH",
    "load_audio_assets",
    "message_to_six_ids",
]
