## Sprint 2 — Compositional fragility & zero-drop human input

- Stress set: **180 phrases** ({'MEDICAL': 32, 'NAVIGATION': 32, 'SUPPLY': 32, 'POWER_COMMS': 32, 'HAZARD': 32, 'GENERAL': 20}); 94 contain OOV tokens, 51 contain explicit multi-word negation.
- Augmented constellation: 120 antonym pairs (32 compound pairs); all-pair mean 147.3° (min 137.5°); compound-pair mean 150.9° (min 143.9°).

### 1. TX-side OOV snap & guardrail (pre-channel)
| Preprocessor | Exact target | Alignment sim | Intent | OOV polarity mismatch | OOV polarity opposite |
|---|---|---|---|---|---|
| base_no_guard | 55.0% | 93.3% | 68.1% | 73.5% | 4.1% |
| base_guard | 60.0% | 94.2% | 68.1% | 0.0% | 0.0% |
| aug_no_guard | 55.6% | 93.4% | 65.6% | 69.4% | 0.0% |
| aug_guard | 60.0% | 94.2% | 65.6% | 0.0% | 0.0% |

### 2. Stress-set channel sweep (intent / phrase cos / exact-slot / polarity reversal / negation drop)
| System | SNR | Intent | Phrase cos | Exact slot | Polarity rev. | Negation drop |
|---|---|---|---|---|---|---|
| base_guard | 0 dB | 25.6% | 0.376 | 5.7% | 88.5% | 95.1% |
| base_guard | 3 dB | 33.8% | 0.468 | 11.8% | 82.5% | 86.3% |
| base_guard | 6 dB | 45.9% | 0.588 | 22.7% | 75.0% | 81.4% |
| base_guard | 10 dB | 55.6% | 0.811 | 54.1% | 48.3% | 65.7% |
| aug_guard | 0 dB | 25.0% | 0.389 | 6.5% | 79.8% | 65.7% |
| aug_guard | 3 dB | 37.5% | 0.491 | 13.7% | 74.7% | 62.7% |
| aug_guard | 6 dB | 47.2% | 0.596 | 25.5% | 64.4% | 66.7% |
| aug_guard | 10 dB | 55.6% | 0.837 | 59.6% | 30.0% | 37.3% |

### 3. Guardrail ablation after channel at 6 dB
| System | Intent | Phrase cos | Exact slot | Polarity rev. | Negation drop |
|---|---|---|---|---|---|
| base_no_guard | 47.5% | 0.585 | 23.7% | 70.3% | 82.4% |
| base_guard | 47.5% | 0.585 | 24.1% | 69.0% | 82.4% |
| aug_no_guard | 49.1% | 0.606 | 26.4% | 56.4% | 57.8% |
| aug_guard | 48.8% | 0.606 | 26.8% | 55.8% | 58.8% |

### 4. Single-slot deep-fade / burst-noise at 6 dB
| System | Condition | Exact recall | Critical slot kept | Polarity rev. | Negation drop |
|---|---|---|---|---|---|
| base_guard | clean | 16.7% | 7.5% | 83.3% | 92.5% |
| base_guard | deep_fade | 19.1% | 20.0% | 78.3% | 77.5% |
| base_guard | burst_noise | 15.1% | 0.0% | 85.8% | 100.0% |
| aug_guard | clean | 24.5% | 15.0% | 60.0% | 55.0% |
| aug_guard | deep_fade | 23.9% | 12.5% | 60.0% | 57.5% |
| aug_guard | burst_noise | 21.3% | 0.0% | 77.5% | 85.0% |
