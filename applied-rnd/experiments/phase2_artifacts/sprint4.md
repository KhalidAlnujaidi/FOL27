## Sprint 4 — Fast decoding & acoustic air-gap loopback

### 1. CPU decoder latency and memory (30 phrases, 6 dB, warm cache)
| Stage | Mean ms | Median ms | p95 ms |
|---|---|---|---|
| Current Python beam (beam=8, top-K=15) | 0.558 | 0.561 | 0.671 |
| Fast vectorized lattice beam | 0.369 | 0.369 | 0.438 |
| Raw top-1 nearest neighbor | 0.014 | 0.014 | 0.016 |
| Channel Top-K only (no LM) | 0.156 | 0.156 | 0.177 |
| Fast beam only on cached 6x15 lattice | 0.207 | 0.206 | 0.253 |

- Outputs exactly identical on 30/30 phrases; speedup current/fast = **1.51x**.
- Memory: codebook f32 62.5 KB; 6x15 candidate lattice ~1.39 KB; fallback LM dense bigram matrix 15625.0 KB; estimated total working set ~18023.4 KB.
- Prompt-based SLM note: No PyTorch/Transformers pretrained SLM available in this offline environment; scored with FallbackNgramLM by default and compact NumPy neural LM in earlier post-letters work. OpenAI-style prompt rescoring would require one forward pass per candidate path and is architecturally much slower than cached causal lattice DP.

### 2. Acoustic LL weighting ablation at 6 dB (30 phrases)
| Decoder | Intent | Phrase cosine | Exact-slot recall |
|---|---|---|---|
| raw_top1 | 76.7% | 0.428 | 7.7% |
| flat_unweighted_topk | 70.0% | 0.677 | 35.0% |
| weighted_slow | 53.3% | 0.634 | 31.1% |
| weighted_fast | 53.3% | 0.634 | 31.1% |

| Set | Decoder | Exact-slot | Phrase cos | Antonym flip |
|---|---|---|---|---|
| adversarial | raw_top1 | 8.8% | 0.370 | 0.00% |
| adversarial | flat_unweighted_topk | 17.1% | 0.524 | 2.00% |
| adversarial | weighted_fast | 23.7% | 0.511 | 2.00% |
| ood | raw_top1 | 6.5% | 0.438 | 0.00% |
| ood | flat_unweighted_topk | 7.0% | 0.380 | 0.00% |
| ood | weighted_fast | 6.5% | 0.427 | 0.00% |

### 3. Acoustic WAV loopback (500 baud, 1.5 kHz carrier, 8 kHz PCM16)
- Active burst symbols: 152 (32 preamble + 96 header + 24 semantic payload); RRC rolloff 0.35, 16 samples/symbol, 6-symbol span; 0.426 s WAV including silence.
| Condition | Sync | Header exact | Semantic intent | Phrase cos | Exact slot | CFO est Hz | Sigma est |
|---|---|---|---|---|---|---|---|
| clean | 100% | 100% | 100.0% | 1.000 | 100.0% | 0.00 | 0.001 |
| cfo_5Hz | 100% | 100% | 100.0% | 1.000 | 100.0% | 5.00 | 0.001 |
| snr_12dB | 100% | 100% | 100.0% | 0.965 | 94.4% | -0.04 | 0.031 |
| snr_8dB | 100% | 100% | 83.3% | 0.926 | 80.6% | 0.13 | 0.044 |
| snr_6dB | 100% | 100% | 100.0% | 0.869 | 72.2% | -0.08 | 0.057 |
- Signal chain verified: RRC pulse shaping -> real passband carrier -> PCM16 WAV -> downconversion -> RRC matched filter -> fine timing/correlation recovery -> CFO periodogram + phase/gain equalization -> hard header CRC + 8D soft lattice/LM decode.
- Baseband interface is complex64 (`modulate_baseband` / `demodulate_matched`); for SDR replace only the passband up/downconversion wrapper.
