"""Unified language-model scoring interface for Phase 3.

Primary backend: ``distilgpt2`` (or ``gpt2``) through ``transformers`` on CPU,
with batched candidate scoring and an in-memory cache.  If ``transformers`` /
``torch`` or the pretrained weights are unavailable offline, automatically
falls back to a smoothed interpolated trigram/bigram/unigram emergency-domain
LM trained on the built-in corpus in ``emergency_corpus.py``.
"""
from __future__ import annotations

import os
import sys
from typing import Sequence

import numpy as np

from .common import tokenize_words
from .emergency_corpus import BUILTIN_CORPUS, GENERAL_PRIOR_WORDS


class BaseLMScorer:
    backend_name = "base"
    backend_detail = ""

    def __init__(self, words: Sequence[str]):
        self.words = list(words)
        self.word_to_id = {w: i for i, w in enumerate(self.words)}
        self.vocab_size = len(self.words)

    def log_prob_next_ids(
        self, context_ids: Sequence[int], candidate_ids: Sequence[int]
    ) -> np.ndarray:
        ctx_words = [self.words[int(i)] for i in context_ids]
        cand_words = [self.words[int(j)] for j in candidate_ids]
        return self.log_prob_next_words(ctx_words, cand_words)

    def log_prob_next_words(
        self, context_words: Sequence[str], candidate_words: Sequence[str]
    ) -> np.ndarray:
        ctx_ids = [self.word_to_id.get(w, 0) for w in context_words]
        cand_ids = [self.word_to_id.get(w, 0) for w in candidate_words]
        # Subclasses implement ID path for speed; base converts and recurses.
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(backend={self.backend_name})"


class FallbackNgramLM(BaseLMScorer):
    """Smoothed interpolated trigram + bigram + unigram emergency-domain LM."""

    backend_name = "fallback_bigram_trigram"
    backend_detail = (
        "Smoothed interpolated trigram/bigram/unigram LM trained on built-in "
        "emergency/telemetry corpus (no PyTorch/transformers required)"
    )

    def __init__(
        self,
        words: Sequence[str],
        corpus: Sequence[str] = BUILTIN_CORPUS,
        *,
        alpha_uni: float = 0.5,
        alpha_bi: float = 3.0,
        alpha_tri: float = 2.0,
        w_tri: float = 0.55,
        w_bi: float = 0.30,
        w_uni: float = 0.15,
    ):
        super().__init__(words)
        V = self.vocab_size
        self.w_tri, self.w_bi, self.w_uni = w_tri, w_bi, w_uni
        self.alpha_uni, self.alpha_bi, self.alpha_tri = alpha_uni, alpha_bi, alpha_tri
        # Dense bigram rows are fine for Phase 3-5 (V<=2000) but V=50k would
        # require 10 GB; use sparse count dictionaries for large Phase 6 vocab.
        self.sparse = V > 4000

        uni_counts = np.zeros(V, dtype=np.float64)
        if not self.sparse:
            bi_counts = np.zeros((V, V), dtype=np.float32)
        else:
            self.bi_sparse: dict[tuple[int, int], float] = {}
            self.bi_totals = np.zeros(V, dtype=np.float64)
        tri_counts: dict[tuple[int, int], dict[int, float]] = {}

        n_used = 0
        for sentence in corpus:
            ids = [
                self.word_to_id[w]
                for w in tokenize_words(sentence)
                if w in self.word_to_id
            ]
            if not ids:
                continue
            n_used += 1
            uni_counts[ids] += 1.0
            for a, b in zip(ids[:-1], ids[1:]):
                if self.sparse:
                    key = (a, b)
                    self.bi_sparse[key] = self.bi_sparse.get(key, 0.0) + 1.0
                    self.bi_totals[a] += 1.0
                else:
                    bi_counts[a, b] += 1.0
            for a, b, c in zip(ids[:-2], ids[1:-1], ids[2:]):
                ctx = (a, b)
                if ctx not in tri_counts:
                    tri_counts[ctx] = {}
                tri_counts[ctx][c] = tri_counts[ctx].get(c, 0.0) + 1.0

        # Weak general-English prior words get a small unigram pseudo-count so
        # unseen function words are not buried under the smoothing floor.
        for w in GENERAL_PRIOR_WORDS:
            idx = self.word_to_id.get(w)
            if idx is not None:
                uni_counts[idx] += 0.25
        if self.sparse:
            # For large Phase 6 vocabularies a tiny domain corpus cannot give
            # meaningful uniform-over-50k unigram smoothing; mix in a weak
            # general-English wordfreq prior so OOD prose remains decodable.
            from wordfreq import zipf_frequency

            z = np.asarray([zipf_frequency(w, "en") for w in self.words])
            pw = np.power(10.0, z)
            s_pw = float(pw.sum())
            if s_pw > 0:
                uni_counts += 1500.0 * (pw / s_pw)

        total_uni = float(uni_counts.sum())
        self.uni = ((uni_counts + alpha_uni) / (total_uni + alpha_uni * V)).astype(
            np.float32
        )
        self.log_uni = np.log(self.uni + 1e-12).astype(np.float32)
        self.corpus_sentences = n_used
        self._tri_counts = tri_counts
        if self.sparse:
            self.bi = None
            self.tri = None
            self._tri_totals = {
                ctx: float(sum(vals.values())) for ctx, vals in tri_counts.items()
            }
            return

        bi_denom = bi_counts.sum(axis=1) + alpha_bi
        bi_probs = (bi_counts + alpha_bi * self.uni[None, :]) / bi_denom[:, None]
        self.bi = bi_probs.astype(np.float32)

        # Dense rows only for contexts observed as trigrams (~few hundred).
        self.tri = {}
        for ctx, counts in tri_counts.items():
            prev = ctx[1]
            vec = np.zeros(V, dtype=np.float32)
            for c, cnt in counts.items():
                vec[c] = cnt
            total = float(vec.sum())
            self.tri[ctx] = (
                (vec + alpha_tri * self.bi[prev]) / (total + alpha_tri)
            ).astype(np.float32)

    def log_prob_next_ids(
        self, context_ids: Sequence[int], candidate_ids: Sequence[int]
    ) -> np.ndarray:
        cand = np.asarray(candidate_ids, dtype=np.int64)
        if cand.size == 0:
            return np.empty(0, dtype=np.float32)
        ctx = [int(i) for i in context_ids]
        if self.sparse:
            p_uni = self.uni[cand]
            if len(ctx) == 0:
                p = p_uni
            else:
                prev = ctx[-1]
                if 0 <= prev < self.vocab_size:
                    total_prev = self.bi_totals[prev]
                    counts = np.asarray(
                        [self.bi_sparse.get((prev, int(c)), 0.0) for c in cand],
                        dtype=np.float32,
                    )
                    p_bi = (
                        counts + self.alpha_bi * p_uni
                    ) / (total_prev + self.alpha_bi)
                else:
                    p_bi = p_uni
                if len(ctx) >= 2:
                    ctx_pair = (ctx[-2], prev)
                    tdict = self._tri_counts.get(ctx_pair)
                    if tdict:
                        total_tri = self._tri_totals.get(ctx_pair, 0.0)
                        tcounts = np.asarray(
                            [tdict.get(int(c), 0.0) for c in cand], dtype=np.float32
                        )
                        p_tri = (
                            tcounts + self.alpha_tri * p_bi
                        ) / (total_tri + self.alpha_tri)
                        p = (
                            self.w_tri * p_tri
                            + self.w_bi * p_bi
                            + self.w_uni * p_uni
                        )
                    else:
                        p = 0.7 * p_bi + 0.3 * p_uni
                else:
                    p = p_bi
            return np.log(np.maximum(p, 1e-12)).astype(np.float32)

        if len(ctx) == 0:
            p = self.uni[cand]
        elif len(ctx) == 1:
            prev = ctx[-1]
            if 0 <= prev < self.vocab_size:
                p = self.bi[prev, cand]
            else:
                p = self.uni[cand]
        else:
            a, b = ctx[-2], ctx[-1]
            p_bi = self.bi[b, cand]
            tri_row = self.tri.get((a, b))
            if tri_row is not None:
                p = (
                    self.w_tri * tri_row[cand]
                    + self.w_bi * p_bi
                    + self.w_uni * self.uni[cand]
                )
            else:
                p = 0.7 * p_bi + 0.3 * self.uni[cand]
        return np.log(np.maximum(p, 1e-12)).astype(np.float32)

    def batch_log_prob_next_ids(
        self,
        context_ids_batch: Sequence[Sequence[int]],
        candidate_ids: Sequence[int],
    ) -> np.ndarray:
        """Vectorized next-word log-probs for a batch of beam contexts.

        Returns shape (n_beams, n_candidates), matching
        ``log_prob_next_ids`` per row; dense path avoids Python per-beam
        scoring overhead in the fast lattice decoder.
        """
        cand = np.asarray(candidate_ids, dtype=np.int64)
        K = int(cand.size)
        B = len(context_ids_batch)
        if K == 0:
            return np.empty((B, 0), dtype=np.float32)
        if self.sparse:
            rows = [
                self.log_prob_next_ids(ctx, candidate_ids)
                for ctx in context_ids_batch
            ]
            return np.vstack(rows).astype(np.float32) if rows else np.empty((0, K), dtype=np.float32)
        out = np.empty((B, K), dtype=np.float32)
        p_uni = self.uni[cand]
        for i, ctx in enumerate(context_ids_batch):
            ctx = [int(x) for x in ctx]
            if len(ctx) == 0:
                p = p_uni
            elif len(ctx) == 1:
                prev = ctx[-1]
                p = self.bi[prev, cand] if 0 <= prev < self.vocab_size else p_uni
            else:
                a, b = ctx[-2], ctx[-1]
                if 0 <= b < self.vocab_size:
                    p_bi = self.bi[b, cand]
                    tri_row = self.tri.get((a, b))
                    if tri_row is not None:
                        p = (
                            self.w_tri * tri_row[cand]
                            + self.w_bi * p_bi
                            + self.w_uni * p_uni
                        )
                    else:
                        p = 0.7 * p_bi + 0.3 * p_uni
                else:
                    p = p_uni
            out[i] = np.log(np.maximum(p, 1e-12)).astype(np.float32)
        return out

    def log_prob_next_words(
        self, context_words: Sequence[str], candidate_words: Sequence[str]
    ) -> np.ndarray:
        ctx_ids = [self.word_to_id.get(w, 0) for w in context_words]
        cand_ids = [self.word_to_id.get(w, 0) for w in candidate_words]
        return self.log_prob_next_ids(ctx_ids, cand_ids)


class GPT2LMScorer(BaseLMScorer):
    """Pretrained causal LM candidate scorer (distilgpt2) via transformers."""

    backend_name = "gpt2"

    def __init__(
        self,
        words: Sequence[str],
        model_name: str | None = None,
        *,
        quantize: bool = False,
    ):
        super().__init__(words)
        self.model_name = model_name or os.environ.get("PHASE3_LM_MODEL", "distilgpt2")
        self.quantize = bool(quantize)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name)
        self.model.to("cpu")
        self.model.eval()
        if self.quantize:
            try:
                self.model = torch.ao.quantization.quantize_dynamic(
                    self.model, {torch.nn.Linear}, dtype=torch.qint8
                )
            except Exception:
                # transformers v5/alternative torch builds sometimes expose
                # quantize_dynamic at torch.quantization
                self.model = torch.quantization.quantize_dynamic(
                    self.model, {torch.nn.Linear}, dtype=torch.qint8
                )
        self.bos_id = (
            self.tokenizer.bos_token_id
            if self.tokenizer.bos_token_id is not None
            else self.tokenizer.eos_token_id
        )
        self.pad_id = self.tokenizer.pad_token_id
        self._cache: dict[tuple, np.ndarray] = {}
        suffix = "_dynamic_int8" if self.quantize else ""
        self.backend_detail = f"transformers CPU {self.model_name}{suffix}"
        self.backend_name = os.path.basename(self.model_name) + suffix
        try:
            self.state_bytes = int(
                sum(t.numel() * t.element_size() for t in self.model.state_dict().values())
            )
        except Exception:
            self.state_bytes = None
        self.n_parameters = int(sum(p.numel() for p in self.model.parameters()))

    def _candidate_token_ids(self, word: str) -> list[int]:
        ids = self.tokenizer.encode(" " + word, add_special_tokens=False)
        if not ids:
            ids = self.tokenizer.encode(word, add_special_tokens=False)
        return list(ids)

    def log_prob_next_ids(
        self, context_ids: Sequence[int], candidate_ids: Sequence[int]
    ) -> np.ndarray:
        key = (tuple(int(i) for i in context_ids), tuple(int(i) for i in candidate_ids))
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        torch = self._torch
        ctx_words = [self.words[int(i)] for i in context_ids]
        prefix = [self.bos_id]
        if ctx_words:
            prefix += self.tokenizer.encode(" ".join(ctx_words), add_special_tokens=False)
        candidates = [
            self._candidate_token_ids(self.words[int(j)]) for j in candidate_ids
        ]
        max_cand = max(1, max(len(c) for c in candidates))
        seq_len = len(prefix) + max_cand
        input_ids = torch.full(
            (len(candidates), seq_len), self.pad_id, dtype=torch.long
        )
        attn = torch.zeros((len(candidates), seq_len), dtype=torch.long)
        for row, cand in enumerate(candidates):
            seq = prefix + cand
            input_ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attn[row, : len(seq)] = 1
        with torch.no_grad():
            logits = self.model(input_ids=input_ids, attention_mask=attn).logits
            logprobs = torch.log_softmax(logits, dim=-1)
        out = np.empty(len(candidates), dtype=np.float32)
        start = len(prefix) - 1
        for row, cand in enumerate(candidates):
            if not cand:
                out[row] = -30.0
                continue
            total = 0.0
            for m, tok in enumerate(cand):
                pos = start + m
                if pos >= logprobs.shape[1]:
                    total += -30.0
                else:
                    total += float(logprobs[row, pos, int(tok)].item())
            out[row] = total
        if len(self._cache) > 50000:
            self._cache.clear()
        self._cache[key] = out
        return out

    def log_prob_next_words(
        self, context_words: Sequence[str], candidate_words: Sequence[str]
    ) -> np.ndarray:
        ctx_ids = [self.word_to_id.get(w, 0) for w in context_words]
        cand_ids = [self.word_to_id.get(w, 0) for w in candidate_words]
        return self.log_prob_next_ids(ctx_ids, cand_ids)


def load_lm_scorer(
    words: Sequence[str],
    *,
    prefer_gpt2: bool = True,
    force_fallback: bool | None = None,
) -> BaseLMScorer:
    """Load GPT2 scorer if available, otherwise fall back cleanly."""
    if force_fallback is None:
        env = os.environ.get("PHASE3_LM", "").strip().lower()
        if env in {"fallback", "ngram", "offline"}:
            force_fallback = True
        elif env in {"gpt2", "distilgpt2"} and env != "fallback":
            prefer_gpt2 = True
            force_fallback = False
    if force_fallback:
        lm = FallbackNgramLM(words)
        print(f"[lm_scorer] using {lm.backend_name}: {lm.backend_detail}", file=sys.stderr, flush=True)
        return lm
    if prefer_gpt2:
        try:
            lm = GPT2LMScorer(words)
            print(
                f"[lm_scorer] using {lm.backend_name}: {lm.backend_detail}",
                file=sys.stderr,
                flush=True,
            )
            return lm
        except Exception as exc:  # pragma: no cover - depends on offline env
            print(
                f"[lm_scorer] GPT2 backend unavailable ({type(exc).__name__}: {exc}); "
                "falling back to built-in n-gram LM",
                file=sys.stderr,
                flush=True,
            )
    lm = FallbackNgramLM(words)
    print(f"[lm_scorer] using {lm.backend_name}: {lm.backend_detail}", file=sys.stderr, flush=True)
    return lm


__all__ = [
    "BaseLMScorer",
    "FallbackNgramLM",
    "GPT2LMScorer",
    "load_lm_scorer",
]
