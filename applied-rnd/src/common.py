"""Shared constants, vocabulary loading, tokenization, and small helpers."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
RESULTS_DIR = ROOT / "results"

FULL_TICKS = 1 << 64
TWO_PI = 2.0 * math.pi

# The baseline vocabulary: 171,476 English words plus one <EMPTY> sentinel.
VOCAB_SIZE = 171_476
RADIX = VOCAB_SIZE + 1  # 171,477

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+(?:'[A-Za-z]+)?")
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def short_hash(text: str, n: int = 12) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:n]


def load_vocab(n: int = VOCAB_SIZE, use_cache: bool = True) -> list[str]:
    """Return the top-``n`` English words by wordfreq frequency (deterministic)."""
    ensure_dirs()
    cache = CACHE_DIR / f"vocab_en_{n}.json"
    if use_cache and cache.exists():
        words = json.loads(cache.read_text(encoding="utf-8"))
        if len(words) == n:
            return words
    from wordfreq import top_n_list

    words = list(top_n_list("en", n))
    if len(words) < n:
        raise RuntimeError(f"wordfreq returned only {len(words)} words for n={n}")
    words = words[:n]
    if use_cache:
        cache.write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
    return words


def tokenize_words(text: str) -> list[str]:
    """Lowercase word/number tokenizer used for prose benchmarks."""
    return [m.group(0).lower() for m in TOKEN_RE.finditer(text)]


def tokenize_alpha_words(text: str) -> list[str]:
    return [m.group(0).lower() for m in WORD_RE.finditer(text)]


def load_prose(max_words: int | None = None) -> str:
    """Load the bundled public-domain prose sample (Alice in Wonderland, Gutenberg #11)."""
    path = DATA_DIR / "prose.txt"
    if not path.exists():
        return (
            "Alice was beginning to get very tired of sitting by her sister on the bank, "
            "and of having nothing to do. Once or twice she had peeped into the book her "
            "sister was reading, but it had no pictures or conversations in it, and what "
            "is the use of a book thought Alice without pictures or conversations."
        )
    text = path.read_text(encoding="utf-8", errors="ignore")
    if max_words is None:
        return text
    matches = list(TOKEN_RE.finditer(text))
    if len(matches) <= max_words:
        return text
    end = matches[max_words - 1].end()
    return text[:end]


def normalize_rows(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize rows (safe for zero rows)."""
    x = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-15:
        return 0.0
    return float(np.dot(a, b) / denom)


def jsonable(obj):
    """Recursively convert numpy scalars/arrays to plain JSON-friendly objects."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    return obj


def markdown_table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    rows = [[str(c) for c in row] for row in rows]
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)
