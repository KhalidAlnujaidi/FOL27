## Application-validity experiments

### A. Acoustic air-gap modem under room-like channels

| Condition | Sync | Sync+hdr exact | False accept | Phrase cos (acc) | Exact slot (acc) | CFO MAE Hz |
|---|---|---|---|---|---|---|
| clean_pcm16 | 100.0% | 100.0% | 0.00% | 1.000 | 100.0% | 0.00 |
| awgn_6dB | 100.0% | 100.0% | 0.00% | 0.882 | 71.2% | 0.17 |
| pink_noise_6dB | 100.0% | 100.0% | 0.00% | 0.934 | 80.0% | 0.13 |
| telephone_band_300_3400 | 100.0% | 100.0% | 0.00% | 1.000 | 100.0% | 0.00 |
| telephone_plus_awgn_6dB | 100.0% | 97.5% | 0.00% | 0.936 | 83.8% | 0.16 |
| reverb_T60_0.15_drr-6 | 100.0% | 92.5% | 0.00% | 0.820 | 59.5% | 0.58 |
| reverb_T60_0.30_drr-6 | 100.0% | 97.5% | 0.00% | 0.756 | 49.1% | 0.56 |
| reverb_T60_0.30_drr0 | 100.0% | 50.0% | 2.50% | 0.500 | 23.3% | 3.42 |
| clock_drift_+0.10pct | 100.0% | 100.0% | 0.00% | 0.997 | 98.3% | 1.25 |
| clock_drift_+0.30pct | 100.0% | 100.0% | 0.00% | 0.584 | 18.3% | 4.41 |
| clock_drift_+0.50pct | 100.0% | 100.0% | 0.00% | 0.158 | 0.0% | 7.50 |
| combined_room_telephone_pink6 | 100.0% | 95.0% | 0.00% | 0.664 | 43.4% | 0.64 |

### B. PAPR-hardened codebooks in RRC passband + PA

| Codebook | Word PAPR | Payload sym | Frame sym | Waveform PAPR | EVM@IBO2 | EVM@IBO4 | OOB@IBO2 | IBO for EVM≤-25dB |
|---|---|---|---|---|---|---|---|---|
| s7_antonym | 3.08 | 4.59 | 4.59 | 8.55 | -16.2 | -20.6 | -20.9 | 6.0 |
| s7_papr_10k | 0.90 | 1.74 | 1.74 | 6.86 | -17.0 | -21.9 | -20.9 | 5.0 |
| s7_papr_50k | 0.28 | 0.55 | 0.55 | 6.80 | -17.1 | -22.0 | -20.9 | 5.0 |

### C. Emergency dispatch validity (aug hybrid + guard bits)

| SNR | Action header exact | False action (CRC) | Intent (action) | Hazard miss | False safe | Negation drop | Safe+actionable all |
|---|---|---|---|---|---|---|---|
| 0 dB | 68.1% | 1.61% | 27.2% | 26.5% | 9.4% | 55.3% | 7.8% |
| 3 dB | 98.3% | 0.00% | 34.6% | 32.3% | 10.8% | 63.2% | 17.2% |
| 6 dB | 100.0% | 0.00% | 46.2% | 20.0% | 7.1% | 54.4% | 34.4% |
| 10 dB | 100.0% | 0.00% | 61.3% | 13.5% | 2.4% | 19.3% | 58.3% |

