## Sprint 3 — Hybrid split-brain burst framing

- Frame budget: **152 complex symbols** (preamble 32 + hard header 96 + semantic payload 24 = 152); total burst energy 38.0 at uniform 0.25/symbol.
- Hard header: 16 payload bits (6 node + 5 sector + 1 status + 4 polarity/negation guard bits) + 4-bit CRC = 20 info bits, coded to 192 bits with three length-64 biorthogonal Hadamard blocks (7,7,6), soft-correlation ML decode.
- Matched digital baseline: same 152 symbols / energy (same 32-symbol preamble + 5x repetition of 6x Polar[16,11]/16-QAM words).

### 1. Hard header, sync detection & false alarm
| SNR | Sync detect | Sync false alarm | Header exact | Header PER | Mean info bit errors |
|---|---|---|---|---|---|
| -2 dB | 85.0% | 4.6% | 26.3% | 76.0% | 3.423 |
| 0 dB | 95.7% | 4.2% | 68.0% | 34.0% | 1.203 |
| 2 dB | 99.7% | 3.8% | 93.0% | 7.3% | 0.220 |
| 3 dB | 100.0% | 4.0% | 99.7% | 0.3% | 0.007 |
| 4 dB | 100.0% | 5.2% | 99.3% | 0.7% | 0.013 |
| 6 dB | 100.0% | 5.2% | 100.0% | 0.0% | 0.000 |
| 8 dB | 100.0% | 4.8% | 100.0% | 0.0% | 0.000 |
| 10 dB | 100.0% | 6.0% | 100.0% | 0.0% | 0.000 |

### 2. Hybrid frame vs matched full-message digital packet
| SNR | Hybrid header exact | Hybrid semantic intent / phrase cos / exact | Digital exact packet | Digital word exact / phrase cos |
|---|---|---|---|---|
| -2 dB | 43.3% | 26.7% / 0.247 / 2.2% | 0.0% | 16.1% / 0.305 |
| 0 dB | 75.0% | 36.7% / 0.344 / 6.4% | 0.0% | 28.1% / 0.449 |
| 2 dB | 100.0% | 45.0% / 0.414 / 10.0% | 8.3% | 47.2% / 0.573 |
| 3 dB | 98.3% | 50.0% / 0.428 / 10.0% | 16.7% | 60.8% / 0.744 |
| 4 dB | 100.0% | 56.7% / 0.459 / 15.3% | 28.3% | 69.2% / 0.774 |
| 6 dB | 100.0% | 60.0% / 0.576 / 23.1% | 33.3% | 79.4% / 0.881 |
| 8 dB | 100.0% | 75.0% / 0.726 / 44.2% | 56.7% | 90.3% / 0.945 |
| 10 dB | 100.0% | 90.0% / 0.818 / 60.6% | 75.0% | 95.3% / 0.972 |

### 3. Hybrid adversarial polarity / negation (6-word phrases)
| SNR | Antonym flip | Critical polarity reversal | Negation drop |
|---|---|---|---|
| -2 dB | 3.00% | 92.6% | 63.9% |
| 0 dB | 1.00% | 91.5% | 58.3% |
| 2 dB | 1.00% | 85.1% | 63.9% |
| 3 dB | 2.00% | 84.0% | 61.1% |
| 4 dB | 0.00% | 90.4% | 61.1% |
| 6 dB | 1.00% | 78.7% | 55.6% |
| 8 dB | 0.00% | 73.4% | 52.8% |
| 10 dB | 0.00% | 53.2% | 36.1% |
