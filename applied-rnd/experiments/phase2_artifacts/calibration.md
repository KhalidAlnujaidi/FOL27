## Follow-up — Receiver calibration & sigma estimation

- Calibration/held-out split across in-domain/adversarial/OOD: 32 calibration phrases, 32 held-out phrases.
- Best raw grid point: λ=2.0, sigma_scale=1.0 (objective 0.4243); chosen (tie-break toward unity sigma scale): λ=2.0, sigma_scale=1.0 (objective 0.4243).

### Held-out test at 0 / 3 / 6 / 10 dB (intent / phrase cos / exact / flip)
| Config | SNR | Intent | Phrase cos | Exact | Antonym flip |
|---|---|---|---|---|---|
| default_l0.5_s1.0 | 0 dB | 51.1% | 0.299 | 5.0% | 0.68% |
| default_l0.5_s1.0 | 3 dB | 42.2% | 0.378 | 8.6% | 0.68% |
| default_l0.5_s1.0 | 6 dB | 71.1% | 0.551 | 24.2% | 2.04% |
| default_l0.5_s1.0 | 10 dB | 93.3% | 0.793 | 53.5% | 0.00% |
| tuned | 0 dB | 53.3% | 0.298 | 5.6% | 0.68% |
| tuned | 3 dB | 51.1% | 0.410 | 10.4% | 0.68% |
| tuned | 6 dB | 73.3% | 0.561 | 25.2% | 3.40% |
| tuned | 10 dB | 93.3% | 0.807 | 57.5% | 0.00% |

### Held-out 6 dB sigma-scale sweep (lambda=0.5)
| sigma_scale | Intent | Phrase cos | Exact | Antonym flip |
|---|---|---|---|---|
| 0.5 | 57.8% | 0.443 | 10.9% | 0.00% |
| 0.75 | 60.0% | 0.487 | 14.9% | 0.00% |
| 1.0 | 53.3% | 0.527 | 20.5% | 0.00% |
| 1.25 | 57.8% | 0.547 | 22.3% | 0.00% |
| 1.5 | 60.0% | 0.550 | 23.5% | 0.00% |
| 2.0 | 64.4% | 0.561 | 23.6% | 0.68% |

### Hybrid frame sigma handling (6-word bank, lambda=2.0)
| Sigma mode | SNR | Header exact | Intent | Phrase cos | Exact | Mean est / true | Antonym flip |
|---|---|---|---|---|---|---|---|
| oracle | 0 dB | 82.5% | 45.0% | 0.364 | 6.2% | 0.707 / 0.707 | 1.85% |
| oracle | 3 dB | 95.0% | 52.5% | 0.451 | 10.4% | 0.501 / 0.501 | 0.00% |
| oracle | 6 dB | 100.0% | 70.0% | 0.629 | 30.0% | 0.354 / 0.354 | 0.00% |
| oracle | 10 dB | 100.0% | 90.0% | 0.882 | 69.6% | 0.224 / 0.224 | 0.00% |
| preamble_est | 0 dB | 82.5% | 45.0% | 0.368 | 6.2% | 0.724 / 0.707 | 1.85% |
| preamble_est | 3 dB | 95.0% | 52.5% | 0.446 | 10.0% | 0.487 / 0.501 | 0.00% |
| preamble_est | 6 dB | 100.0% | 72.5% | 0.627 | 30.0% | 0.343 / 0.354 | 0.00% |
| preamble_est | 10 dB | 100.0% | 82.5% | 0.877 | 69.6% | 0.216 / 0.224 | 0.00% |
| blind_moment | 0 dB | 82.5% | 47.5% | 0.358 | 5.8% | 0.404 / 0.707 | 1.85% |
| blind_moment | 3 dB | 95.0% | 50.0% | 0.428 | 10.0% | 0.316 / 0.501 | 0.00% |
| blind_moment | 6 dB | 100.0% | 70.0% | 0.589 | 26.2% | 0.235 / 0.354 | 0.00% |
| blind_moment | 10 dB | 100.0% | 85.0% | 0.833 | 61.7% | 0.173 / 0.224 | 0.00% |
