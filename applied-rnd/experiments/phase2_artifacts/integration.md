## Follow-up Integration — Sprint-2 vocabulary + hybrid frame + polarity guard

- Evaluated on all **180** stress phrases (padded to shared word length per phrase; average 8.16 words, 160.6 frame symbols).
- Header carries 16 payload bits (12 node/sector/status + 4 guard bits) + 4-bit CRC; guard bits encode negation/positive/negative/hazard presence.

### 6 dB guard ablation (base vs augmented hybrid)
| System | Guard | Header exact | Intent | Phrase cos | Exact slot | Polarity rev. | Negation drop | Flag mismatch |
|---|---|---|---|---|---|---|---|---|
| base_hybrid | guard_off | 100.0% | 51.9% | 0.566 | 21.6% | 75.0% | 84.3% | 60.6% |
| base_hybrid | guard_on | 100.0% | 50.6% | 0.571 | 22.2% | 71.5% | 84.3% | 51.7% |
| aug_hybrid | guard_off | 100.0% | 46.2% | 0.590 | 24.3% | 60.9% | 52.9% | 60.6% |
| aug_hybrid | guard_on | 100.0% | 45.6% | 0.597 | 25.1% | 56.7% | 45.1% | 48.9% |

### Full stress-set hybrid sweep (guard on, intent / phrase cos / exact / polarity rev.)
| SNR | System | Intent | Phrase cos | Exact slot | Polarity rev. | Negation drop |
|---|---|---|---|---|---|---|
| 0 dB | base_hybrid | 28.1% | 0.354 | 4.5% | 91.9% | 88.2% |
| 0 dB | aug_hybrid | 35.0% | 0.387 | 5.1% | 82.3% | 54.9% |
| 3 dB | base_hybrid | 36.2% | 0.457 | 11.0% | 81.9% | 84.3% |
| 3 dB | aug_hybrid | 40.6% | 0.456 | 12.4% | 80.0% | 58.8% |
| 6 dB | base_hybrid | 50.6% | 0.571 | 22.2% | 71.5% | 84.3% |
| 6 dB | aug_hybrid | 45.6% | 0.597 | 25.1% | 56.7% | 45.1% |
| 10 dB | base_hybrid | 58.1% | 0.826 | 56.3% | 40.4% | 45.1% |
| 10 dB | aug_hybrid | 55.6% | 0.853 | 61.4% | 27.0% | 27.5% |
