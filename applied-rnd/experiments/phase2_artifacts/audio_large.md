## Deep-dive — Larger acoustic WAV loopback

- 20 six-word phrases × 2 trials = 40 bursts per SNR point; CFO points 20 bursts each at waveform SNR 12 dB; PCM16 WAV quantization; two-stage sync .60/.50; λ=0.5.

| Condition | N | Sync | Sync+header | Intent | Phrase cos | Exact slot | CFO MAE Hz | Latency ms |
|---|---|---|---|---|---|---|---|---|
| snr_20dB | 40 | 100.0% | 100.0% | 95.0% | 1.000 | 100.0% | 0.00 | 9.2 |
| snr_12dB | 40 | 100.0% | 100.0% | 87.5% | 0.971 | 88.8% | 0.08 | 9.2 |
| snr_6dB | 40 | 100.0% | 100.0% | 95.0% | 0.880 | 74.2% | 0.18 | 9.2 |
| snr_0dB | 40 | 100.0% | 87.5% | 77.5% | 0.654 | 41.2% | 0.70 | 9.2 |
| snr_-6dB | 40 | 100.0% | 30.0% | 22.5% | 0.115 | 6.2% | 5.99 | 9.2 |
| cfo_-10Hz_12dB | 20 | 100.0% | 100.0% | 95.0% | 0.960 | 85.8% | 0.09 | 9.2 |
| cfo_-5Hz_12dB | 20 | 100.0% | 100.0% | 90.0% | 0.966 | 90.0% | 0.09 | 9.2 |
| cfo_5Hz_12dB | 20 | 100.0% | 100.0% | 95.0% | 0.981 | 93.3% | 0.05 | 9.3 |
| cfo_10Hz_12dB | 20 | 100.0% | 100.0% | 95.0% | 0.992 | 96.7% | 0.04 | 9.3 |
