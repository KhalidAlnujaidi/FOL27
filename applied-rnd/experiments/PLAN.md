# Phase 2 Applied R&D Execution Plan (working copy)

1. Sprint 1 channel physics & constellation hardening
   - `src/impairments.py`: CFO/phase noise, Rayleigh/Rician block/drifting, burst erasure, Rapp PA/clipping, blind variance estimation, equalizers, pilots, projective metric.
   - `src/constellation_hardening.py`: PAPR metrics + PAPR-regularized antipodal S7 optimizer.
   - `experiments/run_sprint1.py`: diagnostics + 0-10 dB sweep tables/plots.
2. Sprint 2 compositional fragility & OOV
   - `src/phase2_vocab_aug.py`: compound negation tokens, augmented antonym pairs, OOV snapper with guardrail.
   - `src/phase2_ood.py`: 150+ unrestricted/OOD/negation stress phrases.
   - `experiments/run_sprint2.py`: ablation metrics + plots.
3. Sprint 3 hybrid split-brain frame
   - `src/hybrid_frame.py`: ZC/Barker preamble, coded 16-bit hard header (Hadamard/biorthogonal/CRC), semantic payload.
   - `experiments/run_sprint3.py`: -2..10 dB sweep, PER/sync/crossover.
4. Sprint 4 fast decode & acoustic loopback
   - `src/fast_decoder.py`: vectorized channel likelihood + lattice/Viterbi LM DP comparison.
   - `src/audio_modem.py` + root `tx_audio.py`/`rx_audio.py`: RRC passband audio modem, WAV loopback and optional live device.
   - `experiments/run_sprint4.py`: benchmarks + WAV loopback results.
5. Report: `experiments/phase2_report.md` + plots + JSON artifacts.
