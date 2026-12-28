## Sprint 1 — Realistic channel physics & constellation hardening

### 1. PAPR / geometry trade-off
| Constellation | Mean PAPR | Max PAPR | Mean |p-1/4| | Antonym mean | Antonym min | Min NN angle |
|---|---|---|---|---|---|---|
| S7_weighted | 3.04 dB | 5.81 dB | 0.158 | 49.9° | 17.3° | 16.4° |
| S7_antonym | 3.08 dB | 5.91 dB | 0.159 | 131.1° | 116.3° | 13.7° |
| papr_10k | 0.90 dB | 3.09 dB | 0.047 | 131.3° | 115.3° | 12.7° |
| papr_50k | 0.28 dB | 1.39 dB | 0.013 | 132.2° | 116.7° | 10.7° |

### 2. Sync strategies at 3 dB / 6 dB (intent / phrase cos / exact)
| Strategy | 3 dB | 6 dB | 6 dB adv flip / polarity reversal |
|---|---|---|---|
| weighted|cfo_phase_raw | 25.0% / 0.091 / 2.6% | 26.7% / 0.184 / 6.2% | 0.00% / 93.6% |
| weighted|cfo_phase_pilot | 23.3% / 0.097 / 1.8% | 30.0% / 0.148 / 4.5% | 2.00% / 97.9% |
| weighted|cfo_phase_pilot16 | 26.7% / 0.164 / 5.1% | 35.0% / 0.291 / 4.8% | 2.00% / 97.9% |
| weighted|cfo_phase_pilot24 | 33.3% / 0.240 / 3.1% | 51.7% / 0.343 / 4.9% | 0.00% / 93.6% |
| weighted|cfo_phase_projective | 30.0% / 0.266 / 5.8% | 31.7% / 0.285 / 8.6% | 0.00% / 91.5% |
| weighted|joint_pilot | 16.7% / 0.100 / 1.1% | 23.3% / 0.114 / 2.0% | 12.00% / 93.6% |
| weighted|joint_pilot16 | 21.7% / 0.156 / 2.9% | 28.3% / 0.247 / 6.8% | 2.00% / 97.9% |
| weighted|joint_projective | 30.0% / 0.195 / 2.1% | 31.7% / 0.294 / 6.5% | 2.00% / 91.5% |
| antonym|cfo_phase_raw | 23.3% / 0.072 / 2.2% | 33.3% / 0.189 / 7.3% | 0.00% / 89.4% |
| antonym|cfo_phase_pilot | 16.7% / 0.107 / 2.1% | 28.3% / 0.175 / 4.8% | 6.00% / 93.6% |
| antonym|cfo_phase_pilot16 | 23.3% / 0.179 / 2.5% | 40.0% / 0.291 / 6.0% | 6.00% / 95.7% |
| antonym|cfo_phase_pilot24 | 31.7% / 0.191 / 3.3% | 38.3% / 0.276 / 3.4% | 0.00% / 93.6% |
| antonym|cfo_phase_projective | 21.7% / 0.194 / 4.9% | 36.7% / 0.308 / 9.6% | 2.00% / 93.6% |
| antonym|joint_pilot | 20.0% / 0.087 / 1.6% | 21.7% / 0.114 / 3.3% | 2.00% / 95.7% |
| antonym|joint_pilot16 | 23.3% / 0.189 / 1.9% | 31.7% / 0.268 / 7.4% | 0.00% / 100.0% |
| antonym|joint_projective | 31.7% / 0.214 / 4.9% | 28.3% / 0.231 / 6.8% | 0.00% / 91.5% |

Projective CP^3 ambiguity on antonym pairs:
- weighted: real mean 49.9° -> projective mean 48.6° (min 17.3°; 28.4% < 30°; 0.0% < 15°).
- antonym: real mean 131.1° -> projective mean 48.9° (min 32.8°; 0.0% < 30°; 0.0% < 15°).
- papr_10k: real mean 131.3° -> projective mean 48.7° (min 29.6°; 1.1% < 30°; 0.0% < 15°).

### 3. PA / PAPR clipping at 6 dB (intent / phrase cos / exact / adv flip)
| Constellation | AWGN | Rapp IBO 2 dB | Hard clip 3 dB |
|---|---|---|---|
| S7_weighted | 63.3% / 0.617 / 30.4% / 4.00% | 51.7% / 0.570 / 19.6% / 4.00% | 55.0% / 0.623 / 25.4% / 4.00% |
| S7_antonym | 68.3% / 0.625 / 32.3% / 2.00% | 53.3% / 0.543 / 20.9% / 0.00% | 65.0% / 0.626 / 28.5% / 0.00% |
| papr_10k | 66.7% / 0.581 / 30.9% / 2.00% | 58.3% / 0.563 / 23.0% / 0.00% | 58.3% / 0.597 / 27.0% / 0.00% |
| papr_50k | 55.0% / 0.588 / 34.1% / 2.00% | 60.0% / 0.563 / 25.4% / 0.00% | 58.3% / 0.594 / 28.9% / 0.00% |

### 4. Blind SNR / variance mismatch (S7_antonym, intent / phrase cos / exact)
| Sigma handling | 3 dB | 6 dB | 10 dB |
|---|---|---|---|
| awgn | 53.3% / 0.387 / 11.6% | 63.3% / 0.576 / 26.5% | 85.0% / 0.876 / 69.2% |
| blind_snr | 51.7% / 0.322 / 9.2% | 56.7% / 0.519 / 21.5% | 80.0% / 0.785 / 49.4% |
| mismatch_0.5 | 51.7% / 0.287 / 6.0% | 51.7% / 0.461 / 15.6% | 81.7% / 0.731 / 36.8% |
| mismatch_2.0 | 58.3% / 0.410 / 11.2% | 68.3% / 0.624 / 29.7% | 83.3% / 0.918 / 77.4% |

Blind moment sigma estimator relative error:
| SNR | True sigma | Mean rel err | Median rel err |
|---|---|---|---|
| 0 dB | 0.7071 | 35.4% | 30.1% |
| 3 dB | 0.5006 | 35.1% | 33.4% |
| 6 dB | 0.3544 | 31.2% | 31.7% |
| 10 dB | 0.2236 | 42.6% | 42.3% |

### 5. Impairment suite sweep (intent % / phrase cos / exact %)
| Condition | 0 dB | 2 dB | 4 dB | 6 dB | 8 dB | 10 dB |
|---|---|---|---|---|---|---|
| awgn | 28/0.29/7 | 42/0.43/10 | 47/0.42/15 | 55/0.62/31 | 83/0.70/43 | 80/0.83/66 |
| blind_snr | 27/0.23/3 | 30/0.32/6 | 52/0.36/10 | 57/0.50/17 | 77/0.63/30 | 78/0.74/49 |
| cfo_phase_pilot | 22/0.15/2 | 25/0.12/1 | 20/0.11/2 | 23/0.17/4 | 38/0.30/9 | 60/0.38/17 |
| cfo_phase_projective | 27/0.21/2 | 20/0.16/2 | 20/0.25/4 | 37/0.29/8 | 35/0.36/14 | 62/0.51/33 |
| rayleigh_block | 17/0.05/1 | 23/0.13/3 | 28/0.15/5 | 32/0.14/4 | 40/0.31/12 | 33/0.30/12 |
| rician_block | 23/0.11/1 | 28/0.16/3 | 18/0.09/1 | 33/0.20/5 | 38/0.26/7 | 47/0.33/18 |
| rayleigh_drifting | 23/0.12/2 | 22/0.16/1 | 27/0.13/3 | 33/0.21/5 | 20/0.23/8 | 43/0.28/15 |
| burst_fade | 25/0.27/4 | 32/0.36/5 | 47/0.33/10 | 55/0.52/24 | 63/0.59/33 | 70/0.69/48 |
| joint_pilot | 20/0.16/1 | 12/0.07/2 | 30/0.16/3 | 25/0.17/3 | 30/0.23/9 | 48/0.35/19 |
| joint_projective | 20/0.24/2 | 33/0.24/3 | 20/0.24/6 | 33/0.28/8 | 37/0.38/17 | 43/0.43/22 |
