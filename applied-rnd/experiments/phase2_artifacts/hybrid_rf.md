## Follow-up — Hybrid frame under joint RF impairments

- 20 six-word phrases × 3 trials = 60 bursts/condition/SNR; tuned lambda=2.0; preamble-estimated sigma unless noted; preamble equalizer includes two-stage sync, CFO grid (or phase-only/oracle), gain/phase normalization.

### Main condition sweep (intent / phrase cos / exact-slot / header exact / sync)
| SNR | Condition | Intent | Phrase cos | Exact slot | Header exact | Sync |
|---|---|---|---|---|---|---|
| 0 dB | awgn | 43.3% | 0.356 | 5.0% | 63.3% | 93.3% |
| 0 dB | phase_noise | 33.3% | 0.320 | 4.2% | 70.0% | 90.0% |
| 0 dB | rayleigh | 35.0% | 0.305 | 6.1% | 45.0% | 63.3% |
| 0 dB | rician_k8 | 36.7% | 0.309 | 3.9% | 53.3% | 83.3% |
| 0 dB | pa_rapp_2dB | 40.0% | 0.308 | 6.4% | 75.0% | 90.0% |
| 0 dB | burst_fade | 41.7% | 0.299 | 5.0% | 71.7% | 88.3% |
| 0 dB | joint_no_cfo | 30.0% | 0.263 | 3.3% | 41.7% | 63.3% |
| 0 dB | joint_with_cfo_grid | 21.7% | 0.153 | 1.4% | 13.3% | 56.7% |
| 0 dB | joint_with_cfo_oracle | 31.7% | 0.233 | 2.8% | 41.7% | 63.3% |
| 3 dB | awgn | 58.3% | 0.474 | 13.3% | 98.3% | 100.0% |
| 3 dB | phase_noise | 50.0% | 0.471 | 12.8% | 98.3% | 100.0% |
| 3 dB | rayleigh | 46.7% | 0.462 | 17.5% | 70.0% | 75.0% |
| 3 dB | rician_k8 | 60.0% | 0.440 | 15.6% | 83.3% | 93.3% |
| 3 dB | pa_rapp_2dB | 50.0% | 0.450 | 9.2% | 98.3% | 100.0% |
| 3 dB | burst_fade | 46.7% | 0.394 | 10.6% | 98.3% | 100.0% |
| 3 dB | joint_no_cfo | 38.3% | 0.357 | 9.2% | 56.7% | 78.3% |
| 3 dB | joint_with_cfo_grid | 28.3% | 0.159 | 1.7% | 18.3% | 71.7% |
| 3 dB | joint_with_cfo_oracle | 46.7% | 0.331 | 9.4% | 50.0% | 66.7% |
| 6 dB | awgn | 70.0% | 0.622 | 30.6% | 100.0% | 100.0% |
| 6 dB | phase_noise | 63.3% | 0.665 | 35.3% | 100.0% | 100.0% |
| 6 dB | rayleigh | 56.7% | 0.494 | 23.3% | 80.0% | 93.3% |
| 6 dB | rician_k8 | 63.3% | 0.544 | 23.1% | 96.7% | 100.0% |
| 6 dB | pa_rapp_2dB | 48.3% | 0.581 | 25.8% | 100.0% | 100.0% |
| 6 dB | burst_fade | 58.3% | 0.586 | 26.1% | 100.0% | 100.0% |
| 6 dB | joint_no_cfo | 45.0% | 0.445 | 16.7% | 71.7% | 91.7% |
| 6 dB | joint_with_cfo_grid | 28.3% | 0.206 | 6.4% | 33.3% | 83.3% |
| 6 dB | joint_with_cfo_oracle | 48.3% | 0.441 | 16.4% | 71.7% | 83.3% |
| 10 dB | awgn | 88.3% | 0.900 | 73.9% | 100.0% | 100.0% |
| 10 dB | phase_noise | 95.0% | 0.911 | 77.8% | 100.0% | 100.0% |
| 10 dB | rayleigh | 68.3% | 0.676 | 42.2% | 93.3% | 98.3% |
| 10 dB | rician_k8 | 85.0% | 0.860 | 66.9% | 100.0% | 100.0% |
| 10 dB | pa_rapp_2dB | 78.3% | 0.843 | 64.7% | 100.0% | 100.0% |
| 10 dB | burst_fade | 80.0% | 0.785 | 59.4% | 100.0% | 100.0% |
| 10 dB | joint_no_cfo | 71.7% | 0.689 | 41.9% | 96.7% | 100.0% |
| 10 dB | joint_with_cfo_grid | 36.7% | 0.274 | 12.8% | 50.0% | 95.0% |
| 10 dB | joint_with_cfo_oracle | 70.0% | 0.607 | 31.9% | 95.0% | 98.3% |

### 6 dB sigma handling and adversarial polarity
| Joint condition|sigma | Header exact | Intent | Phrase cos |
|---|---|---|---|
| joint_no_cfo|preamble_est | 76.7% | 45.0% | 0.455 |
| joint_no_cfo|oracle | 85.0% | 53.3% | 0.489 |
| joint_with_cfo_oracle|preamble_est | 75.0% | 51.7% | 0.364 |
| joint_with_cfo_oracle|oracle | 78.3% | 55.0% | 0.505 |

| Adversarial 6 dB condition | Antonym flip | Critical polarity reversal |
|---|---|---|
| awgn | 0.67% | 71.6% |
| joint_no_cfo | 0.00% | 85.1% |
| joint_with_cfo_oracle | 4.67% | 79.4% |

- Key failure/diagnosis: random CFO of ±0.015 cycles/symbol over a 152-symbol burst cannot be estimated accurately enough from the 32-symbol preamble at 0–6 dB baseband SNR (periodogram CRB leaves ~0.002 cycles/symbol residual, causing large phase drift across the header/payload). The oracle-CFO upper bound and phase-only joint condition isolate this to CFO acquisition, not fading/PA.
- Fix path: longer/higher-energy preamble, interleaved pilots every ~8–16 symbols, or differential/noncoherent header/payload; audio loopback works because its effective post-matched-filter symbol SNR is much higher than baseband 0–6 dB.
