"""Compact on-device neural language model (NumPy, int8-quantizable).

A deterministic feed-forward neural LM trained from the built-in emergency
corpus (plus optional general-prose text) using fixed centered GloVe word
embeddings as context features:

    x_t   = [e(w_{t-3}), e(w_{t-2}), e(w_{t-1})]  (zero-padded at BOS)
    h_t   = tanh(W1 x_t + b1)
    p_t   = softmax(W2 h_t + b2) mixed with unigram smoothing

No PyTorch/Transformers dependency is required.  The scorer implements the same
``BaseLMScorer.log_prob_next_ids`` interface as the n-gram and GPT-2 backends,
so it plugs directly into the existing soft beam receiver.
"""
from __future__ import annotations

import math
import re
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from .common import ROOT, tokenize_words
from .emergency_corpus import BUILTIN_CORPUS
from .lm_scorer import BaseLMScorer


class CompactNeuralLM(BaseLMScorer):
    backend_name = "compact_neural_ff"
    backend_detail = "NumPy feed-forward neural LM (int8-quantizable)"

    def __init__(
        self,
        words: Sequence[str],
        embedding_matrix: np.ndarray,
        *,
        context_len: int = 3,
        hidden_dim: int = 64,
        unigram_mix: float = 0.08,
        corpus: Sequence[str] = BUILTIN_CORPUS,
        prose_text: str | None = None,
        emergency_repeat: int = 8,
        prose_token_cap: int = 8000,
        epochs: int = 6,
        batch_size: int = 256,
        lr: float = 3e-3,
        weight_decay: float = 2e-4,
        seed: int = 42,
        train: bool = True,
    ):
        super().__init__(words)
        self.context_len = int(context_len)
        self.embed_dim = int(embedding_matrix.shape[1])
        self.hidden_dim = int(hidden_dim)
        self.unigram_mix = float(unigram_mix)
        self._emb = np.asarray(embedding_matrix, dtype=np.float32)
        self._emb = self._emb / np.maximum(
            np.linalg.norm(self._emb, axis=1, keepdims=True), 1e-12
        )
        self.input_dim = self.context_len * self.embed_dim
        self.seed = int(seed)
        self.training_history: list[dict] = []
        self.train_seconds = 0.0
        self.n_train_windows = 0
        self.train_corpus_info: dict = {}

        # Unigram distribution: emergency corpus counts + wordfreq prior.
        uni = np.ones(self.vocab_size, dtype=np.float64) * 0.1
        bio = {w: i for i, w in enumerate(self.words)}
        for sent in corpus:
            for tok in tokenize_words(sent):
                idx = bio.get(tok)
                if idx is not None:
                    uni[idx] += 1.0
        try:
            from wordfreq import zipf_frequency

            z = np.asarray([zipf_frequency(w, "en") for w in self.words])
            pw = np.power(10.0, z)
            if pw.sum() > 0:
                uni += 120.0 * (pw / pw.sum())
        except Exception:
            pass
        uni /= max(float(uni.sum()), 1e-30)
        self.uni_probs = uni.astype(np.float32)
        self.log_uni = np.log(np.maximum(self.uni_probs, 1e-12)).astype(np.float32)

        rng = np.random.default_rng(self.seed)
        scale1 = 1.0 / math.sqrt(self.input_dim)
        scale2 = 1.0 / math.sqrt(self.hidden_dim)
        self.W1 = (rng.normal(0.0, scale1, size=(self.input_dim, self.hidden_dim))).astype(
            np.float32
        )
        self.b1 = np.zeros(self.hidden_dim, dtype=np.float32)
        self.W2 = (rng.normal(0.0, scale2, size=(self.hidden_dim, self.vocab_size))).astype(
            np.float32
        )
        self.b2 = np.log(np.maximum(self.uni_probs, 1e-12)).astype(np.float32)
        self.quantized = False
        self.int8_bytes = None

        if train:
            contexts, targets, info = self._build_training_windows(
                corpus=corpus,
                prose_text=prose_text,
                emergency_repeat=emergency_repeat,
                prose_token_cap=prose_token_cap,
            )
            self.train_corpus_info = info
            self.n_train_windows = int(len(targets))
            t0 = time.perf_counter()
            self._train(contexts, targets, epochs=epochs, batch_size=batch_size, lr=lr, weight_decay=weight_decay, seed=seed)
            self.train_seconds = time.perf_counter() - t0

        # Fast context->distribution cache (bounded).
        self._dist_cache: dict[tuple[int, ...], np.ndarray] = {}
        self._cache_limit = 60000

    # ------------------------------------------------------------------
    # Data construction
    # ------------------------------------------------------------------
    def _build_training_windows(
        self,
        *,
        corpus: Sequence[str],
        prose_text: str | None,
        emergency_repeat: int,
        prose_token_cap: int,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        bio = self.word_to_id
        # Collect token sequences: list of lists of vocab ids.
        seqs: list[list[int]] = []
        n_domain_tokens = 0
        for _ in range(max(1, int(emergency_repeat))):
            for sent in corpus:
                ids = [bio[w] for w in tokenize_words(sent) if w in bio]
                if len(ids) >= 2:
                    seqs.append(ids)
                    n_domain_tokens += len(ids)
        n_prose_tokens = 0
        if prose_text:
            # Split lines/sentences, keep only tokens in vocabulary.
            pieces = re.split(r"[.!?\n]+", prose_text)
            for piece in pieces:
                toks = [w.lower() for w in re.findall(r"[a-zA-Z]+", piece)]
                ids = [bio[w] for w in toks if w in bio]
                if len(ids) >= 2:
                    take = min(len(ids), max(2, prose_token_cap - n_prose_tokens))
                    seqs.append(ids[:take])
                    n_prose_tokens += take
                    if n_prose_tokens >= prose_token_cap:
                        break
        ctxs: list[np.ndarray] = []
        tgts: list[int] = []
        zero = np.zeros(self.embed_dim, dtype=np.float32)
        for ids in seqs:
            L = len(ids)
            for t in range(1, L):
                parts = []
                for lag in range(self.context_len, 0, -1):
                    pos = t - lag
                    if pos >= 0:
                        parts.append(self._emb[ids[pos]])
                    else:
                        parts.append(zero)
                ctxs.append(np.concatenate(parts))
                tgts.append(int(ids[t]))
        if not ctxs:
            raise RuntimeError("No training windows for CompactNeuralLM")
        X = np.asarray(ctxs, dtype=np.float32)
        y = np.asarray(tgts, dtype=np.int64)
        info = {
            "n_sequences": len(seqs),
            "n_domain_tokens": int(n_domain_tokens),
            "n_prose_tokens": int(n_prose_tokens),
            "n_windows": int(len(y)),
            "emergency_repeat": int(emergency_repeat),
            "prose_token_cap": int(prose_token_cap),
        }
        return X, y, info

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def _train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        epochs: int,
        batch_size: int,
        lr: float,
        weight_decay: float,
        seed: int,
    ) -> None:
        rng = np.random.default_rng(seed)
        n = X.shape[0]
        B = min(int(batch_size), n)
        V = self.vocab_size
        # Adam moments
        mW1 = np.zeros_like(self.W1); vW1 = np.zeros_like(self.W1)
        mb1 = np.zeros_like(self.b1); vb1 = np.zeros_like(self.b1)
        mW2 = np.zeros_like(self.W2); vW2 = np.zeros_like(self.W2)
        mb2 = np.zeros_like(self.b2); vb2 = np.zeros_like(self.b2)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        label_smooth = 0.02
        for ep in range(int(epochs)):
            perm = rng.permutation(n)
            total_loss = 0.0
            total_correct = 0
            for start in range(0, n, B):
                idx = perm[start : start + B]
                xb = X[idx]
                yb = y[idx]
                bs = len(yb)
                h = np.tanh(xb @ self.W1 + self.b1)
                logits = h @ self.W2 + self.b2
                # stable log-softmax
                logits -= logits.max(axis=1, keepdims=True)
                expz = np.exp(logits)
                probs = expz / np.maximum(expz.sum(axis=1, keepdims=True), 1e-30)
                # mix with unigram for smoothing
                mixed = (1.0 - self.unigram_mix) * probs + self.unigram_mix * self.uni_probs[None, :]
                # cross-entropy on mixed distribution
                p_true = mixed[np.arange(bs), yb]
                total_loss += float(-np.sum(np.log(np.maximum(p_true, 1e-12))))
                total_correct += int(np.sum(np.argmax(mixed, axis=1) == yb))
                # gradient of CE wrt logits for mixed distribution:
                # dL/dz = (p - onehot) * (1-mix) * (p_true_mixed? wait)
                # L = -log((1-a)*softmax(z)_y + a*uni_y)
                # dL/dz_j = -(1-a)*softmax_j/p_true * (1_{j=y} - softmax_j)
                # Better compute directly using score-weighted gradient:
                grad_mixed = np.zeros_like(mixed)
                grad_mixed[np.arange(bs), yb] = -1.0 / np.maximum(p_true, 1e-12)
                dlogits = self.unigram_mix * grad_mixed * self.uni_probs[None, :]
                dlogits += (1.0 - self.unigram_mix) * grad_mixed * probs
                # This is equivalent to (mixed - onehot) * (1-a)*p / mixed? Let's verify:
                # dL/dz_j = dL/dm * dm/dz; dm_j/dz_j = (1-a) p_j(1_{j=y}? no)
                # Actually dm_j/dz_k = (1-a) p_j (delta_jk - p_k)
                # Then sum_j grad_mixed_j * (1-a)*p_j*(delta_jk - p_k)
                # = (1-a)[grad_mixed_k p_k - p_k * sum_j grad_mixed_j p_j]
                # But our formula above omitted second term.  Use explicit correct form:
                # Let g_j = grad_mixed_j. dL/dz_k = (1-a)*p_k*(g_k - sum_j g_j p_j)
                g = grad_mixed
                gp = np.sum(g * probs, axis=1, keepdims=True)
                dlogits = (1.0 - self.unigram_mix) * probs * (g - gp)
                dlogits /= float(bs)
                gW2 = h.T @ dlogits + weight_decay * self.W2
                gb2 = dlogits.sum(axis=0)
                dh = dlogits @ self.W2.T
                dpre = dh * (1.0 - h * h)
                gW1 = xb.T @ dpre + weight_decay * self.W1
                gb1 = dpre.sum(axis=0)
                step += 1
                # Adam updates
                for param, grad, m, v in (
                    (self.W1, gW1, mW1, vW1),
                    (self.b1, gb1, mb1, vb1),
                    (self.W2, gW2, mW2, vW2),
                    (self.b2, gb2, mb2, vb2),
                ):
                    m *= beta1
                    m += (1.0 - beta1) * grad
                    v *= beta2
                    v += (1.0 - beta2) * (grad * grad)
                    mhat = m / (1.0 - beta1**step)
                    vhat = v / (1.0 - beta2**step)
                    param -= lr * mhat / (np.sqrt(vhat) + eps)
            self.training_history.append(
                {
                    "epoch": ep + 1,
                    "loss": total_loss / max(1, n),
                    "perplexity": float(math.exp(min(20.0, total_loss / max(1, n)))),
                    "accuracy": total_correct / max(1, n),
                }
            )

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def _context_features(self, context_ids: Sequence[int]) -> np.ndarray:
        ctx = [int(i) for i in context_ids[-(self.context_len) :]]
        pad = self.context_len - len(ctx)
        parts = [np.zeros(self.embed_dim, dtype=np.float32) for _ in range(pad)]
        for idx in ctx:
            if 0 <= idx < self.vocab_size:
                parts.append(self._emb[idx])
            else:
                parts.append(np.zeros(self.embed_dim, dtype=np.float32))
        return np.concatenate(parts)

    def full_log_probs(self, context_ids: Sequence[int]) -> np.ndarray:
        key = tuple(int(i) for i in context_ids[-(self.context_len) :])
        cached = self._dist_cache.get(key)
        if cached is not None:
            return cached
        x = self._context_features(context_ids)
        h = np.tanh(self.W1.T @ x + self.b1)
        logits = h @ self.W2 + self.b2
        logits = logits - float(np.max(logits))
        p = np.exp(logits)
        p /= max(float(p.sum()), 1e-30)
        p = (1.0 - self.unigram_mix) * p + self.unigram_mix * self.uni_probs
        out = np.log(np.maximum(p, 1e-12)).astype(np.float32)
        if len(self._dist_cache) >= self._cache_limit:
            self._dist_cache.clear()
        self._dist_cache[key] = out
        return out

    def log_prob_next_ids(
        self, context_ids: Sequence[int], candidate_ids: Sequence[int]
    ) -> np.ndarray:
        cand = np.asarray(candidate_ids, dtype=np.int64)
        if cand.size == 0:
            return np.empty(0, dtype=np.float32)
        lp = self.full_log_probs(context_ids)
        return lp[cand]

    def log_prob_next_words(
        self, context_words: Sequence[str], candidate_words: Sequence[str]
    ) -> np.ndarray:
        ctx_ids = [self.word_to_id.get(w, 0) for w in context_words]
        cand_ids = [self.word_to_id.get(w, 0) for w in candidate_words]
        return self.log_prob_next_ids(ctx_ids, cand_ids)

    # ------------------------------------------------------------------
    # Quantization / footprint
    # ------------------------------------------------------------------
    @staticmethod
    def _quantize_matrix(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Symmetric per-row int8 quantization; returns (dequantized, scales)."""
        arr = np.asarray(mat, dtype=np.float32)
        absmax = np.maximum(np.max(np.abs(arr), axis=1, keepdims=True), 1e-12)
        scales = (absmax / 127.0).astype(np.float32)
        q = np.clip(np.round(arr / scales), -127, 127).astype(np.int8)
        deq = (q.astype(np.float32) * scales).astype(np.float32)
        return deq, scales

    def quantized_copy(self) -> "CompactNeuralLM":
        """Return an int8-quantized copy (weights stored as int8 scales; inference
        dequantizes on the fly into float32 buffers)."""
        qlm = CompactNeuralLM(
            self.words,
            self._emb,
            context_len=self.context_len,
            hidden_dim=self.hidden_dim,
            unigram_mix=self.unigram_mix,
            train=False,
            seed=self.seed,
        )
        qlm.W1, sc1 = self._quantize_matrix(self.W1)
        qlm.W2, sc2 = self._quantize_matrix(self.W2)
        qlm.b1 = self.b1.astype(np.float32).copy()
        qlm.b2 = self.b2.astype(np.float32).copy()
        qlm.uni_probs = self.uni_probs.copy()
        qlm.log_uni = self.log_uni.copy()
        qlm.quantized = True
        # report exact int8 footprint of quantized matrices + scales + biases
        qbytes = (
            self.W1.size * 1
            + self.W2.size * 1
            + sc1.size * 4
            + sc2.size * 4
            + self.b1.size * 4
            + self.b2.size * 4
        )
        qlm.int8_bytes = int(qbytes)
        qlm.float32_bytes = int(
            self.W1.size * 4 + self.W2.size * 4 + self.b1.size * 4 + self.b2.size * 4
        )
        qlm._scales = (sc1, sc2)
        return qlm

    def parameter_summary(self) -> dict:
        n_params = int(self.W1.size + self.b1.size + self.W2.size + self.b2.size)
        return {
            "backend": self.backend_name,
            "n_parameters_trainable": n_params,
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "vocab_size": self.vocab_size,
            "context_len": self.context_len,
            "embedding_dim_used": self.embed_dim,
            "unigram_mix": self.unigram_mix,
            "float32_weight_bytes": int(n_params * 4),
            "int8_weight_bytes": int(n_params) if self.quantized else None,
            "n_train_windows": self.n_train_windows,
            "train_corpus": self.train_corpus_info,
            "training_history": self.training_history,
            "train_seconds": self.train_seconds,
            "quantized": self.quantized,
        }


def load_prose_text(path: Path | None = None) -> str:
    p = path or (ROOT / "data" / "prose.txt")
    if p.exists():
        return p.read_text(encoding="utf-8", errors="ignore")
    return ""


__all__ = ["CompactNeuralLM", "load_prose_text"]
