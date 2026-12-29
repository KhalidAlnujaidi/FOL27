# Applied R&D — Deferred Collapse Hardening for Real Channels

This directory is the Phase-2 applied R&D extension of the FOL27 semantic
constellation work: physical-channel impairments, constellation hardening,
compositional/OOV language safety, a hybrid split-brain burst frame, fast
lattice decoding, and a sample-level acoustic modem.

**Full report:** [`experiments/phase2_report.md`](experiments/phase2_report.md)
**Letters paper PDF:** [`paper/deferred-collapse-letters.pdf`](paper/deferred-collapse-letters.pdf)
**Artifacts:** [`experiments/phase2_artifacts/`](experiments/phase2_artifacts/) — per-sprint Markdown/JSON,
plots, trained codebooks, and WAV loopback files.

## Headline findings

| Area | Result | Caveat |
|---|---|---|
| PAPR regularization | Mean PAPR **3.08 → 0.90 dB** at weight 10k with antonym mean/min preserved (~131°/115°) and min NN 13.7°→12.7°; augmented codebook **3.04 → 0.70 dB** | Non-antonym top-6 cosine drops 0.595→0.535; aggressive weights cost geometric margin |
| PA clipping | Reduced peaks give PA headroom; 6 dB Rapp IBO 2 dB intent around 60% with papr_10k | Fixed-SNR intent differences are noisy/non-monotonic; benefit is headroom |
| OOV guardrail | Opposite-polarity snaps on unseen prefix-negation OOVs **25.9% → 0.0%**; polarity match 3.7%→92.6% | Semantic cosine to snapped word 0.627→0.335; arbitrary OOV synonyms need NLI/context polarity |
| Atomic negation tokens | Stress-set 6 dB negation drop **81.4% → 66.7%**, polarity reversal 75.0%→64.4% | Strict critical-token reversal remains high |
| Hybrid split-brain frame | 152-symbol frame: exact header **68% at 0 dB, 99.7% at 3 dB, 100% ≥6 dB**; semantic graceful below digital cliff | Header 96 of 152 symbols; stronger bit-level Polar+CRC baseline overtakes above ~4–6 dB for exact text |
| Polar+CRC8 baseline | Bit-level N=256 K=74 + CRC8 SCL list=8: exact packet **31.5% at 3 dB, 68.5% at 4 dB, 100% at 6 dB** (200 bursts/SNR) | Favors digital (no header overhead); still collapses below ~3 dB |
| Guard bits + polarity rescoring | 6 dB stress-set polarity reversal **60.9%→56.7%**, negation drop **52.9%→45.1%**, phrase cos 0.590→0.597 | Phrase-level flags hit ceiling: 60.5% of presence-matching paths still reverse at 6 dB; slot/scope anchors needed |
| Calibration | Held-out λ=2.0 improves 3 dB intent 42.2%→51.1%, phrase cos 0.378→0.410; 6 dB critical polarity preservation 27.3%→39.4% | 6 dB direct antonym flips rise 2.04%→3.40% |
| Joint RF impairments | Phase/fading/PA/burst without CFO manageable; blind CFO from 32-symbol preamble fails at 0–6 dB baseband SNR (header 33.3% vs 71.7% oracle-CFO at 6 dB) | Needs interleaved pilots, longer/higher-energy preamble, or differential/noncoherent design |
| Acoustic air-gap loopback | 20 six-word phrases × 2 trials, PCM16 WAV: sync+header **100%** at waveform SNR 20/12/6 dB, **87.5%** at 0 dB; ±10 Hz CFO 100% header, CFO MAE <0.1 Hz | WAV software loopback only; waveform RMS SNR ≠ baseband nominal SNR; no speaker/mic hardware attached |
| Sync hardening | Noise-only false alarm **100% → 0/300** with two-stage full ≥0.60 + both preamble halves ≥0.50; **100%** detection down to −6 dB waveform SNR | Thresholds should be re-validated on live recordings |
| Application: acoustic room validity | Telephone band 300–3400 Hz **100%** header/cos 1.0; T60 0.15 s reverb **92.5%** header; combined room+telephone+pink6 **95%** header; ±0.1% clock drift 0.997 cos | Strong reverb (T60 0.3 s, DRR 0) drops header to 50%; +0.3% clock drift keeps header 100% but phrase cos 0.58; synthetic RIR, 40 bursts/condition |
| Application: passband PAPR/PA | Word PAPR 3.08→0.90 dB; RRC waveform PAPR **8.55→6.86 dB**; PA EVM@IBO2 −16.2→−17.0 dB; IBO for EVM≤−25 dB 6→5 dB | Symbol gain shrinks from 2.2 to 1.69 dB at the passband waveform; `papr_50k` adds no waveform/PA gain; memoryless PA model |
| Application: emergency dispatch | Action header exact **68% at 0 dB, 98% at 3 dB, 100% ≥6 dB**; false action given CRC 1.6% at 0 dB; safe+actionable 8/17/34/58% at 0/3/6/10 dB | Autonomous safety-critical semantics **not valid** yet: hazard miss 20% at 6 dB, negation drop 54%; CRC4 too weak for unattended dispatch |

## Layout

```
README.md                      this file
HANDOFF.md                     full handover: findings, validity verdicts, next experiments, cautions
requirements.txt               numpy, scipy, matplotlib, wordfreq, tiktoken, scikit-learn, pytest
tx_audio.py / rx_audio.py      standalone acoustic transmitter/receiver CLIs (WAV + optional live sounddevice)
run_letters_prep.py            Phase-5 S7_antonym assets helper
src/                           implementation modules (impairments, hybrid_frame, fast_decoder,
                               audio_modem, polarity_guard, polar_code, hybrid_rf, phase2_ood, ...)
experiments/                   reproducible runners + phase2_report.md + phase2_artifacts/
                               (incl. application_validity.md/json and acoustic/PAPR/dispatch plots)
tests/test_phase2_applied.py   smoke/regression tests for the applied modules
paper/                         IEEE Communications Letters PDF (Deferred Collapse)
data/                          prose sample + cached 2k vocab/GloVe subset for offline runs
```

## Reproduce

```bash
cd applied-rnd
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
# Optional live audio: pip install sounddevice

python experiments/run_sprint1.py
python experiments/run_sprint2.py
python experiments/run_sprint3.py
python experiments/run_sprint4.py
python experiments/run_integration.py
python experiments/run_calibration.py
python experiments/run_bit_baseline.py
python experiments/run_hybrid_rf.py
python experiments/run_audio_sync.py
python experiments/explore_papr_frontier.py
python experiments/explore_application_validity.py
python experiments/explore_oov_guard.py
python experiments/explore_hybrid_guard.py
python experiments/explore_audio_large.py
pytest -q
```

Acoustic WAV loopback:

```bash
python tx_audio.py --message "generator failing check fuel battery now" \
  --node 5 --sector 12 --status 1 --out /tmp/audio_loopback.wav
python rx_audio.py --wav /tmp/audio_loopback.wav
```

Note: some original FOL27 benchmark scripts outside `applied-rnd/` are not part
of this archive; all dependencies required by the Phase-2 applied runners,
audio CLIs, and tests are included here. No API keys, `.env`, `.venv`, or large
GloVe gzip archives are committed. The `explore_oov_guard.py` deep-dive reads
the full GloVe gzip (`data/cache/glove-wiki-gigaword-50.gz`); if absent, fetch
it with `from src.embeddings import _download_glove` / the usual embeddings
loader. The acoustic receiver now constrains coarse timing candidates to leave room
for the full frame (fixing a reverb-tail false-lag bug found by the
application-validity stress test; regression test included). The OOV snapper
falls back to deterministic character-trigram vectors
when the gzip is missing, so the guardrail/tests still run offline.
