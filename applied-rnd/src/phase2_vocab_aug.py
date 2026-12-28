"""Sprint 2: fused high-stakes compound tokens, augmented vocabulary, OOV snapper.

The baseline 2,000-word Phase-2 vocabulary receives 24 fused negation/state
tokens (e.g. ``not_safe``, ``not_failing``, ``no_fire``, ``power_down``) by
pruning the lowest-utility general tail words, keeping vocabulary size at 2,000.
Compound embeddings use curated semantic seed words because GloVe has no fused
underscore token; every compound is explicitly antonym-repelled from its
affirmative opposite(s) (>130 deg target) in the augmented S^7 optimizer.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .antonym_lexicon import ANTONYM_PAIRS, build_antonym_map
from .common import normalize_rows, tokenize_words
from .embeddings import _parse_glove_for_words, load_embeddings
from .vocab_embeddings import (
    EMERGENCY_CATEGORIES,
    PHRASES,
    Phase2Vocab,
    load_phase2_vocab,
)
from .emergency_corpus import (
    BUILTIN_CORPUS,
    CATEGORY_PROTOTYPE_PHRASES,
    CATEGORY_PROTOTYPES,
    PHRASE_BANK,
)
from .ood_corpus import ADVERSARIAL_PHRASES, OOD_PHRASES, POLARITY_CLASSES
from .constellations_v2 import CRITICAL_WORDS

COMPOUND_INFO: dict[str, dict] = {
    "not_safe": {"seed": "dangerous", "opposes": ["safe"], "sign": -1, "expansion": "not safe"},
    "no_fire": {"seed": "safe", "opposes": ["fire"], "sign": 1, "expansion": "no fire"},
    "not_failing": {"seed": "stable", "opposes": ["failing"], "sign": 1, "expansion": "not failing"},
    "no_injuries": {"seed": "safe", "opposes": ["injured", "injury", "bleeding"], "sign": 1, "expansion": "no injuries"},
    "power_down": {"seed": "offline", "opposes": ["powered", "online"], "sign": -1, "expansion": "power down"},
    "no_injury": {"seed": "safe", "opposes": ["injured", "injury"], "sign": 1, "expansion": "no injury"},
    "not_clean": {"seed": "contaminated", "opposes": ["clean"], "sign": -1, "expansion": "not clean"},
    "not_closed": {"seed": "open", "opposes": ["closed"], "sign": 1, "expansion": "not closed"},
    "not_critical": {"seed": "stable", "opposes": ["critical"], "sign": 1, "expansion": "not critical"},
    "no_danger": {"seed": "safe", "opposes": ["danger", "dangerous"], "sign": 1, "expansion": "no danger"},
    "not_lost": {"seed": "strong", "opposes": ["lost"], "sign": 1, "expansion": "not lost"},
    "not_damaged": {"seed": "stable", "opposes": ["damaged"], "sign": 1, "expansion": "not damaged"},
    "not_contaminated": {"seed": "clean", "opposes": ["contaminated"], "sign": 1, "expansion": "not contaminated"},
    "no_smoke": {"seed": "clear", "opposes": ["smoke"], "sign": 1, "expansion": "no smoke"},
    "no_flood": {"seed": "dry", "opposes": ["flood"], "sign": 1, "expansion": "no flood"},
    "not_bleeding": {"seed": "stable", "opposes": ["bleeding"], "sign": 1, "expansion": "not bleeding"},
    "not_stable": {"seed": "critical", "opposes": ["stable"], "sign": -1, "expansion": "not stable"},
    "not_offline": {"seed": "online", "opposes": ["offline"], "sign": 1, "expansion": "not offline"},
    "not_injured": {"seed": "safe", "opposes": ["injured", "injury"], "sign": 1, "expansion": "not injured"},
    "no_bleeding": {"seed": "safe", "opposes": ["bleeding"], "sign": 1, "expansion": "no bleeding"},
    "power_out": {"seed": "offline", "opposes": ["powered", "online"], "sign": -1, "expansion": "power out"},
    "no_power": {"seed": "offline", "opposes": ["power", "powered"], "sign": -1, "expansion": "no power"},
    "no_water": {"seed": "dry", "opposes": ["water"], "sign": -1, "expansion": "no water"},
    "not_strong": {"seed": "weak", "opposes": ["strong"], "sign": -1, "expansion": "not strong"},
}
COMPOUNDS: list[str] = list(COMPOUND_INFO.keys())
PAIR_TO_COMPOUND: dict[tuple[str, str], str] = {}
for _c, _info in COMPOUND_INFO.items():
    _parts = _c.split("_", 1)
    if len(_parts) == 2:
        PAIR_TO_COMPOUND[(_parts[0], _parts[1])] = _c

OOV_INFO: dict[str, tuple[int, str, str | None]] = {
    "hazardous": (-1, "dangerous", None),
    "perilous": (-1, "dangerous", None),
    "unsafe": (-1, "dangerous", "not_safe"),
    "toxic": (-1, "contaminated", None),
    "polluted": (-1, "contaminated", None),
    "tainted": (-1, "contaminated", None),
    "secure": (1, "safe", None),
    "protected": (1, "safe", None),
    "inoperable": (-1, "failing", None),
    "malfunctioning": (-1, "failing", None),
    "nonfunctional": (-1, "failing", None),
    "unstable": (-1, "critical", "not_stable"),
    "uninjured": (1, "safe", "not_injured"),
    "uncontaminated": (1, "clean", "not_contaminated"),
    "physician": (0, "doctor", None),
    "paramedic": (0, "ambulance", None),
    "medic": (0, "nurse", None),
    "casualties": (-1, "injured", None),
    "wounded": (-1, "injured", None),
    "hemorrhaging": (-1, "bleeding", None),
    "fractured": (-1, "damaged", None),
    "northbound": (0, "north", None),
    "southbound": (0, "south", None),
    "eastward": (0, "east", None),
    "westward": (0, "west", None),
    "pathway": (0, "path", None),
    "trailhead": (0, "trail", None),
    "crossing": (0, "bridge", None),
    "junction": (0, "road", None),
    "campsite": (0, "camp", None),
    "potable": (1, "clean", None),
    "purified": (1, "clean", None),
    "edibles": (0, "food", None),
    "provisions": (0, "supplies", None),
    "blankets": (0, "blanket", None),
    "parcels": (0, "package", None),
    "containers": (0, "package", None),
    "rationed": (-1, "low", None),
    "undersupplied": (-1, "low", None),
    "blackout": (-1, "offline", None),
    "transmitter": (0, "antenna", None),
    "receiver": (0, "receive", None),
    "aerial": (0, "antenna", None),
    "rechargeable": (0, "battery", None),
    "grid": (0, "power", None),
    "outage": (-1, "offline", None),
    "unresponsive": (-1, "offline", None),
    "blaze": (-1, "wildfire", None),
    "inferno": (-1, "wildfire", None),
    "tempest": (-1, "storm", None),
    "hurricane": (-1, "cyclone", None),
    "floodwaters": (-1, "flood", None),
    "landslide": (-1, "mudslide", None),
    "frigid": (-1, "cold", None),
    "scorching": (-1, "hot", None),
    "foggy": (-1, "fog", None),
    "smoky": (-1, "smoke", None),
    "submerged": (-1, "flood", None),
    "thirsty": (-1, "water", None),
    "starving": (-1, "food", None),
    "injuries": (-1, "injured", None),
}

AUG_POLARITY_CLASSES: dict[str, set[str]] = {
    k: set(v) for k, v in POLARITY_CLASSES.items()
}
for _c, _info in COMPOUND_INFO.items():
    if _info["sign"] > 0:
        AUG_POLARITY_CLASSES["POSITIVE"].add(_c)
    else:
        AUG_POLARITY_CLASSES["NEGATIVE"].add(_c)

EXTRA_POSITIVE = {
    "safe", "clean", "stable", "open", "strong", "clear", "online", "healthy",
    "good", "better", "best", "help", "rescue", "found", "win", "save",
    "protect", "protection", "powered", "dry", "light", "normal", "alive",
    "correct", "right", "available", "ready", "active",
}
EXTRA_NEGATIVE = {
    "danger", "dangerous", "contaminated", "fire", "flood", "bleeding",
    "injured", "injury", "critical", "failing", "weak", "lost", "offline",
    "closed", "damaged", "low", "dead", "broken", "sick", "wrong", "bad",
    "worse", "worst", "hurt", "dirty", "wet", "cold", "hot", "smoke",
    "storm", "cyclone", "tornado", "wildfire", "mudslide", "ice", "snow",
    "unconscious", "trapped", "empty", "dark", "stop", "missing",
}
EXTRA_NEGATION = set(POLARITY_CLASSES["NEGATION"])

AUG_LM_CORPUS_EXTRA: list[str] = [
    "generator power stable not_failing",
    "generator power not_failing check battery",
    "water supply clean no_danger",
    "water supply not_contaminated drink safe",
    "bridge route open not_closed",
    "bridge route not_closed convoy move",
    "north ridge camp safe no_fire",
    "north ridge camp no_fire medical team",
    "medical team safe no_injuries",
    "medical team not_injured everyone safe",
    "patient breathing stable not_critical",
    "patient not_bleeding breathing stable",
    "radio signal strong not_lost",
    "radio link online not_offline",
    "power_down generator offline request fuel",
    "power_out base camp check backup",
    "no_power battery low solar charging",
    "no_water supply dry request water",
    "bridge route not_damaged use road",
    "water not_clean send filter",
    "camp no_smoke visibility clear",
    "flood water dry no_flood shelter safe",
    "patient not_strong needs oxygen",
    "medical kit no_bleeding doctor nurse",
    "battery power not_strong charge backup",
    "shelter no_danger team safe",
    "radio not_offline antenna strong",
    "generator not_damaged power stable",
    "no_injury rescue team safe",
    "supply no_water camp dry",
    "convoy route not_closed north road",
    "power_down solar battery offline",
]


def build_augmented_vocab(
    target_size: int = 2000,
    *,
    base: Phase2Vocab | None = None,
) -> Phase2Vocab:
    """Build 2,000-word augmented vocab: prune low-utility tail, add compounds."""
    if base is None:
        base = load_phase2_vocab()
    protected: set[str] = set()
    for vals in EMERGENCY_CATEGORIES.values():
        protected.update(vals)
    for p in PHRASES:
        protected.update(tokenize_words(p))
    for s in BUILTIN_CORPUS:
        protected.update(tokenize_words(s))
    protected.update(w for p, _ in PHRASE_BANK for w in tokenize_words(p))
    protected.update(w for p in OOD_PHRASES for w in tokenize_words(p))
    protected.update(w for p in ADVERSARIAL_PHRASES for w in tokenize_words(p))
    protected.update(CRITICAL_WORDS)
    for a, b in ANTONYM_PAIRS:
        protected.update((a, b))
    for vals in POLARITY_CLASSES.values():
        protected.update(vals)
    protected.update(EXTRA_POSITIVE)
    protected.update(EXTRA_NEGATIVE)
    for c, info in COMPOUND_INFO.items():
        protected.add(info["seed"])
        protected.update(info["opposes"])
        protected.update(c.split("_", 1))
    for _sign, target, aug in OOV_INFO.values():
        protected.add(target)
        if aug:
            protected.add(aug)
    for vals in CATEGORY_PROTOTYPES.values():
        protected.update(vals)
    for vals in CATEGORY_PROTOTYPE_PHRASES.values():
        for p in vals:
            protected.update(tokenize_words(p))

    n_remove = len(COMPOUNDS)
    removable = [w for w in base.words if w not in protected]
    if len(removable) < n_remove:
        raise RuntimeError("not enough removable tail words to stay at 2,000")
    remove_set = set(removable[-n_remove:])
    keep_idx = [i for i, w in enumerate(base.words) if w not in remove_set]
    kept_words = [base.words[i] for i in keep_idx]
    kept_matrix = base.matrix[keep_idx].astype(np.float32)
    kept_set = set(kept_words)
    for c, info in COMPOUND_INFO.items():
        for w in [info["seed"], *info["opposes"]]:
            if w not in kept_set:
                raise RuntimeError(f"compound dependency {w!r} pruned for {c}")
    comp_rows = []
    for c in COMPOUNDS:
        seed = COMPOUND_INFO[c]["seed"]
        idx = kept_words.index(seed)
        comp_rows.append(kept_matrix[idx])
    comp_matrix = normalize_rows(np.vstack(comp_rows))
    words = kept_words + list(COMPOUNDS)
    matrix = normalize_rows(np.vstack([kept_matrix, comp_matrix]))
    if len(words) != target_size:
        raise RuntimeError(f"augmented vocab size {len(words)} != {target_size}")
    aug = Phase2Vocab(
        words=words,
        matrix=matrix.astype(np.float32),
        embedding_name=base.embedding_name + "+compound-seeds",
        word_to_index={w: i for i, w in enumerate(words)},
        categories={k: list(v) for k, v in EMERGENCY_CATEGORIES.items()},
        phrases=list(PHRASES),
    )
    aug.compounds = list(COMPOUNDS)  # type: ignore[attr-defined]
    aug.compound_info = COMPOUND_INFO  # type: ignore[attr-defined]
    return aug


def augmented_antonym_pairs(vocab: Phase2Vocab) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for a, b in ANTONYM_PAIRS:
        if vocab.index(a) is None or vocab.index(b) is None:
            continue
        key = tuple(sorted((a, b)))
        if key not in seen:
            seen.add(key)
            pairs.append((a, b))
    for c, info in COMPOUND_INFO.items():
        if vocab.index(c) is None:
            continue
        for opp in info["opposes"]:
            if vocab.index(opp) is None:
                continue
            key = tuple(sorted((c, opp)))
            if key not in seen:
                seen.add(key)
                pairs.append((c, opp))
    return pairs


def augmented_antonym_map(vocab: Phase2Vocab) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for a, b in augmented_antonym_pairs(vocab):
        out.setdefault(a, set()).add(b)
        out.setdefault(b, set()).add(a)
    return out


def augmented_polarity_signs(vocab: Phase2Vocab) -> dict[str, int]:
    signs: dict[str, int] = {}
    for k, cls in AUG_POLARITY_CLASSES.items():
        sign = 1 if k == "POSITIVE" else -1
        for w in cls:
            if vocab.index(w) is not None:
                signs[w] = sign
    for w in ("yes", "true"):
        if vocab.index(w) is not None:
            signs[w] = 1
    for w in POLARITY_CLASSES["NEGATION"]:
        if vocab.index(w) is not None:
            signs[w] = -1
    return signs


def augmented_lm_corpus() -> list[str]:
    corpus = list(BUILTIN_CORPUS)
    for sentence in BUILTIN_CORPUS:
        toks = tokenize_words(sentence)
        out: list[str] = []
        i = 0
        while i < len(toks):
            if i + 1 < len(toks):
                comp = PAIR_TO_COMPOUND.get((toks[i], toks[i + 1]))
                if comp:
                    out.append(comp)
                    i += 2
                    continue
            out.append(toks[i])
            i += 1
        if out:
            corpus.append(" ".join(out))
    corpus.extend(AUG_LM_CORPUS_EXTRA)
    return corpus


# ---------------------------------------------------------------------------
# OOV snapper with lexical polarity / antonym guardrail
# ---------------------------------------------------------------------------
_VOCAB_POLARITY_CACHE: dict[int, dict[str, int]] = {}
_OOV_EMB_CACHE: dict[str, np.ndarray] = {}
_BASE_RAW_MEAN_CACHE: dict[int, np.ndarray] = {}


def _vocab_polarity_map(vocab: Phase2Vocab) -> dict[str, int]:
    key = id(vocab)
    if key in _VOCAB_POLARITY_CACHE:
        return _VOCAB_POLARITY_CACHE[key]
    out: dict[str, int] = {}
    for w in vocab.words:
        if w in EXTRA_POSITIVE:
            out[w] = 1
        elif w in EXTRA_NEGATIVE or w in EXTRA_NEGATION:
            out[w] = -1
    for k, cls in AUG_POLARITY_CLASSES.items():
        sign = 1 if k == "POSITIVE" else -1
        for w in cls:
            if vocab.index(w) is not None:
                out[w] = sign
    _VOCAB_POLARITY_CACHE[key] = out
    return out


def _char_hash_vector(word: str, dim: int = 50) -> np.ndarray:
    """Deterministic character-trigram fallback when GloVe gz is unavailable."""
    import zlib
    vec = np.zeros(dim, dtype=np.float32)
    w = f"^{word.lower()}$"
    for i in range(max(0, len(w) - 2)):
        gram = w[i:i + 3].encode("utf-8", errors="ignore")
        h = zlib.crc32(gram)
        idx = int(h % dim)
        sign = 1.0 if (h >> 16) & 1 else -1.0
        vec[idx] += sign
    n = float(np.linalg.norm(vec))
    return (vec / n) if n > 1e-9 else vec


def _oov_embedding(word: str, base: Phase2Vocab) -> np.ndarray:
    """Centered GloVe vector for an OOV word (cached; deterministic)."""
    if word in _OOV_EMB_CACHE:
        return _OOV_EMB_CACHE[word]
    from .common import CACHE_DIR
    gz = CACHE_DIR / "glove-wiki-gigaword-50.gz"
    base_store = load_embeddings(base.words)
    base_raw = normalize_rows(base_store.matrix)
    mean_vec = _BASE_RAW_MEAN_CACHE.get(id(base))
    if mean_vec is None:
        mean_vec = base_raw.mean(axis=0)
        _BASE_RAW_MEAN_CACHE[id(base)] = mean_vec
    if gz.exists():
        mat, _found = _parse_glove_for_words(gz, [word])
        vec = mat[0].astype(np.float32)
        if np.linalg.norm(vec) > 1e-9:
            vec = vec - mean_vec
            vec = vec / max(float(np.linalg.norm(vec)), 1e-12)
        else:
            vec = _char_hash_vector(word, base_raw.shape[1])
    else:
        # Deterministic fallback so OOV snapping never silently collapses to a
        # single zero-vector winner; full synonym quality needs the GloVe gz.
        vec = _char_hash_vector(word, base_raw.shape[1])
    _OOV_EMB_CACHE[word] = vec.astype(np.float32)
    return _OOV_EMB_CACHE[word]


def preload_oov_embeddings(words: Sequence[str], base: Phase2Vocab) -> None:
    """Batch-load centered GloVe vectors for OOV words in one gzip pass."""
    need = [w for w in dict.fromkeys(words) if w not in _OOV_EMB_CACHE]
    if not need:
        return
    from .common import CACHE_DIR
    gz = CACHE_DIR / "glove-wiki-gigaword-50.gz"
    base_store = load_embeddings(base.words)
    base_raw = normalize_rows(base_store.matrix)
    mean_vec = _BASE_RAW_MEAN_CACHE.get(id(base))
    if mean_vec is None:
        mean_vec = base_raw.mean(axis=0)
        _BASE_RAW_MEAN_CACHE[id(base)] = mean_vec
    if gz.exists():
        mat, _found = _parse_glove_for_words(gz, need)
        for w, raw in zip(need, mat):
            vec = np.asarray(raw, dtype=np.float32)
            if np.linalg.norm(vec) > 1e-9:
                vec = vec - mean_vec
                vec = vec / max(float(np.linalg.norm(vec)), 1e-12)
            else:
                vec = _char_hash_vector(w, base_raw.shape[1])
            _OOV_EMB_CACHE[w] = vec.astype(np.float32)
    else:
        for w in need:
            _OOV_EMB_CACHE[w] = _char_hash_vector(w, base_raw.shape[1])


def infer_oov_polarity(word: str, vocab: Phase2Vocab) -> int:
    if word in OOV_INFO:
        return int(OOV_INFO[word][0])
    neg_prefixes = ("un", "non", "in", "im", "dis", "anti")
    neg_suffixes = ("less",)
    for pref in neg_prefixes:
        if word.startswith(pref) and len(word) > len(pref) + 2:
            stem = word[len(pref):]
            if vocab.index(stem) is not None:
                base_sign = _vocab_polarity_map(vocab).get(stem, 0)
                if base_sign:
                    return -base_sign
    for suf in neg_suffixes:
        if word.endswith(suf) and len(word) > len(suf) + 2:
            stem = word[:-len(suf)]
            if vocab.index(stem) is not None:
                base_sign = _vocab_polarity_map(vocab).get(stem, 0)
                if base_sign:
                    return -base_sign
    return 0


class OOVSnapper:
    """Transmitter-side unrestricted-English preprocessor for the codebook."""

    def __init__(self, vocab: Phase2Vocab, *, fuse_compounds: bool = False,
                 guardrail: bool = True, base_vocab: Phase2Vocab | None = None):
        self.vocab = vocab
        self.base_vocab = base_vocab if base_vocab is not None else vocab
        self.fuse_compounds = bool(fuse_compounds)
        self.guardrail = bool(guardrail)
        self.pol_map = _vocab_polarity_map(vocab)
        self.antonym_map = augmented_antonym_map(vocab) if fuse_compounds else build_antonym_map(vocab)
        self.compound_set = set(COMPOUNDS) if fuse_compounds else set()
        self._cand_matrix = np.asarray(vocab.matrix, dtype=np.float32)
        self._is_compound = np.asarray(
            [w in COMPOUND_INFO for w in vocab.words], dtype=bool
        )

    def _nearest_all(self, word: str) -> str:
        vec = _oov_embedding(word, self.base_vocab)
        sims = self._cand_matrix @ vec
        return self.vocab.words[int(np.argmax(sims))]

    def _snap_oov(self, word: str, context_words: Sequence[str] | None = None) -> str:
        if self.vocab.index(word) is not None:
            return word
        if self.fuse_compounds:
            for pref in ("un", "non", "in", "im", "dis"):
                if word.startswith(pref) and len(word) > len(pref) + 2:
                    stem = word[len(pref):]
                    comp = f"not_{stem}"
                    if self.vocab.index(comp) is not None:
                        return comp
        vec = _oov_embedding(word, self.base_vocab)
        sims = self._cand_matrix @ vec
        if not self.guardrail:
            return self._nearest_all(word)
        ctx_bonus = np.zeros(self.vocab.size, dtype=np.float32)
        if context_words:
            ctx_vecs = []
            for cw in context_words:
                ci = self.vocab.index(cw)
                if ci is not None and not COMPOUND_INFO.get(cw):
                    ctx_vecs.append(self._cand_matrix[ci])
            if ctx_vecs:
                cv = np.mean(np.vstack(ctx_vecs), axis=0)
                cn = float(np.linalg.norm(cv))
                if cn > 1e-9:
                    cv = cv / cn
                    ctx_bonus = 0.10 * (self._cand_matrix @ cv)
        score = sims + ctx_bonus
        pol = infer_oov_polarity(word, self.vocab)
        stem_opposites: list[int] = []
        for pref in ("un", "non", "in", "im", "dis"):
            if word.startswith(pref) and len(word) > len(pref) + 2:
                stem = word[len(pref):]
                if self.vocab.index(stem) is not None:
                    for opp in self.antonym_map.get(stem, set()):
                        if self.vocab.index(opp) is not None:
                            stem_opposites.append(self.vocab.index(opp))
        if stem_opposites:
            sub = np.asarray(stem_opposites, dtype=np.int64)
            return self.vocab.words[int(sub[np.argmax(score[sub])])]
        base_mask = ~self._is_compound
        if pol != 0:
            signs = np.asarray(
                [self.pol_map.get(w, 0) for w in self.vocab.words], dtype=np.int8
            )
            mask = base_mask & (signs == pol)
            if mask.any():
                masked = np.where(mask, score, -np.inf)
                return self.vocab.words[int(np.argmax(masked))]
        if base_mask.any():
            masked = np.where(base_mask, score, -np.inf)
            return self.vocab.words[int(np.argmax(masked))]
        return self.vocab.words[int(np.argmax(score))]

    def preprocess(self, text: str) -> dict:
        raw = tokenize_words(text)
        tokens: list[str] = []
        i = 0
        snap_log: list[tuple[str, str]] = []
        while i < len(raw):
            w = raw[i]
            if self.fuse_compounds and i + 1 < len(raw):
                comp = PAIR_TO_COMPOUND.get((w, raw[i + 1]))
                if comp and self.vocab.index(comp) is not None:
                    tokens.append(comp)
                    snap_log.append((f"{w} {raw[i+1]}", comp))
                    i += 2
                    continue
            if self.vocab.index(w) is not None:
                tokens.append(w)
            else:
                ctx = [raw[j] for j in range(max(0, i - 2), min(len(raw), i + 3))
                       if j != i and raw[j] in self.vocab.word_to_index]
                snapped = self._snap_oov(w, context_words=ctx)
                tokens.append(snapped)
                snap_log.append((w, snapped))
            i += 1
        ids = np.asarray([self.vocab.index(t) for t in tokens], dtype=np.int64)
        return {
            "raw_tokens": raw,
            "tokens": tokens,
            "ids": ids,
            "snap_log": snap_log,
        }


__all__ = [
    "AUG_LM_CORPUS_EXTRA",
    "AUG_POLARITY_CLASSES",
    "COMPOUNDS",
    "COMPOUND_INFO",
    "OOVSnapper",
    "OOV_INFO",
    "PAIR_TO_COMPOUND",
    "augmented_antonym_map",
    "augmented_antonym_pairs",
    "augmented_lm_corpus",
    "augmented_polarity_signs",
    "build_augmented_vocab",
    "preload_oov_embeddings",
    "infer_oov_polarity",
]
