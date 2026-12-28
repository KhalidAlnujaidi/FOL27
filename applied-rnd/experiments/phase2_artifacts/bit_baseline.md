## Follow-up — Stronger bit-level Polar+CRC8 digital baseline

- Same **152 symbols / energy **38.0** as hybrid; 20 six-word phrases × 10 trials = **200 bursts/SNR**; 95% Wilson CI on exact packet rate.
- Polar code: N=256, K=74 (66 payload bits + CRC8), 240 coded bits punctured-16 over 120 QPSK symbols; shared 32-symbol preamble; SCL list=8, CRC8 path selection. Carries no header overhead (favorable to digital).

| SNR | Hybrid header exact | Hybrid intent / phrase cos | Bit-level digital exact packet (95% CI) | Digital word exact |
|---|---|---|---|---|
| -2 dB | 29.0% | 34.5% / 0.262 | 0.0% [0.0, 1.9] | 0.5% |
| 0 dB | 70.5% | 40.5% / 0.328 | 0.5% [0.1, 2.8] | 1.6% |
| 2 dB | 94.5% | 45.0% / 0.387 | 7.5% [4.6, 12.0] | 13.8% |
| 3 dB | 99.5% | 51.0% / 0.469 | 31.5% [25.5, 38.2] | 39.5% |
| 4 dB | 99.5% | 53.5% / 0.474 | 68.5% [61.8, 74.5] | 74.2% |
| 6 dB | 100.0% | 66.0% / 0.597 | 100.0% [98.1, 100.0] | 100.0% |
| 8 dB | 100.0% | 75.0% / 0.726 | 100.0% [98.1, 100.0] | 100.0% |
| 10 dB | 100.0% | 90.0% / 0.874 | 100.0% [98.1, 100.0] | 100.0% |

- Negative/updated finding: the stronger bit-level Polar+CRC8 baseline recovers earlier than the earlier word-level 5x-repetition baseline; it still collapses at low SNR where the hybrid exact header + semantic fallback remains available.
