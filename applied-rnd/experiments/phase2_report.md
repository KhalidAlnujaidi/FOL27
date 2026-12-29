# Phase 2 Applied R&D Report — Hardening "Deferred Collapse" for Real Physical Channels

**Status:** Sprint 1–4 executed and reproducible. **Environment:** CPU-only, NumPy/SciPy, no PyTorch/Transformers, no physical SDR, microphone, or speaker attached. Audio validation is a sample-level WAV/PCM16 acoustic-modem loopback, not an over-the-air recording.

**Conventions used throughout:** unit-energy codewords `||c_w||_2 = 1`; `Es=1`; per-real-dimension noise variance `sigma^2 = 1/(2*SNR_lin)`; LM beam `lambda=0.5`, beam width 8, Top-K 15 unless stated otherwise. All comparisons below are local measurements on the FOL27 Phase-2 assets; sample counts are stated per table. Detailed per-sprint artifacts live in `experiments/phase2_artifacts/`.

---

## 0. Executive scorecard (before -> after)

| Sprint | Main change | Before | After | Verdict |
|---|---|---|---|---|
| 1 | PAPR-regularized antipodal S7 | Mean PAPR 3.08 dB, max 5.91 dB; antonym mean 131.1°, min NN 13.7° | `papr_10k`: mean PAPR 0.90 dB, max 3.09 dB; antonym 131.3°, min NN 12.7° | Good tradeoff; `papr_50k` reduces PAPR to 0.28 dB but min NN drops to 10.7° and 6 dB AWGN intent drops. |
| 1 | Sync: pilot vs phase-invariant CP³ | Raw CFO/phase fails (6 dB intent 16.7–33.3%) | Phase-only at 6 dB: weighted pilot24 intent 51.7%, antonym projective 36.7% (phrase cos 0.308) | Pilot24 helps phase-coherent links but costs 50% symbol/energy overhead; CP³ removes pilot cost but collapses antonym mean from 131.1° to 48.9° and reintroduces collision risk. |
| 1 | PA clipping at 6 dB (Rapp IBO 2 dB) | S7_antonym intent 53.3% / exact 20.9% | `papr_10k` intent 58.3% / exact 23.0% | PAPR regularization recovers ~5 pp intent under hard PA clipping; no free lunch on AWGN fidelity. |
| 2 | Fused negation tokens + guardrail | Base vocabulary, no fusion: stress 6 dB critical polarity reversal 75.0%, negation drop 81.4% | Augmented vocabulary: reversal 64.4%, negation drop 66.7%, phrase cos 0.596 vs 0.588 | Clear compositional-safety gain at equal 2,000-word budget; strict critical-token reversal remains high. |
| 2 | OOV polarity guardrail | No guard: 73.5% OOV polarity mismatch (4.1% opposite) | Guard: 0.0% mismatch/opposite on 49 checked OOV tokens; exact target 60% vs 55% | Guardrail essential for unsafe/contaminated-style words; embedding synonymy still limits exact snapping (~60%). |
| 2 | Single critical-slot deep fade at 6 dB | Base: critical polarity reversal 78.3%, negation drop 77.5% | Augmented: reversal 60.0%, negation drop 57.5% | Atomic negation tokens materially reduce compositional fragility. |
| 3 | Split-brain frame vs full digital packet | At 0 dB: digital exact-packet failure 100%; hybrid header exact 78.3%, semantic intent 36.7% | At 3 dB: digital exact packet 16.7%, hybrid header exact 98.3%, semantic intent 50.0%; at 6 dB hybrid header 100%, semantic intent 60.0% vs digital exact packet 33.3% | Crossover demonstrated: the exact header survives 0–4 dB while full-message digital exact recovery collapses; semantic payload degrades gracefully. |
| 4 | Fast vectorized lattice beam | Current Python beam: 0.459 ms/phrase | Fast vectorized beam: 0.309 ms/phrase (1.49x), 30/30 exact output match | Edge-ready sub-ms decoding; channel Top-K is 0.133 ms, fast LM beam 0.171 ms. |
| 4 | Acoustic WAV loopback | No modem | Clean and 5 Hz CFO: 100% sync/header/semantic exact; 6 dB waveform SNR: 100% sync/header, phrase cos 0.869, exact slot 72.2% | Standalone TX/RX work through real PCM16 WAV roundtrip; baseband is complex64/SDR-swappable. |
| Follow-up | Augmented vocab + hybrid frame + header guard bits | Stress 6 dB: polarity reversal 60.9%, negation drop 52.9%, phrase cos 0.590, flag mismatch 60.6% (aug, no guard) | With header guard bits + polarity-aware rescoring: reversal 56.7%, negation drop 45.1%, phrase cos 0.597, flag mismatch 48.9%; at 10 dB reversal 35.8→27.0% | Guard bits/rescoring improve safety at negligible semantic cost; paired same-noise evaluation. |
| Follow-up | Held-out receiver calibration | Default λ=0.5, oracle σ: held-out 3 dB intent 42.2%, phrase cos 0.378; 6 dB exact 24.2% | Tuned λ=2.0, σ scale 1.0: 3 dB intent 51.1%, phrase cos 0.410; 6 dB exact 25.2%; but 6 dB antonym flip 2.04→3.40%, critical polarity preservation 27.3→39.4% | Tuning improves semantic metrics and polarity preservation but slightly increases direct flips at 6 dB; monitor safety objective. |
| Follow-up | Stronger bit-level Polar+CRC8 digital baseline | Previous word-repetition digital packet: 33.3% exact packet at 6 dB | Polar N=256 K=74 + CRC8, SCL list=8: 31.5% at 3 dB, 68.5% at 4 dB, 100% at 6 dB (200 bursts/SNR; 95% CI) | Stronger baseline narrows the digital cliff: hybrid still wins below ~3 dB via exact header + graceful semantics; above 3–4 dB digital exact packet is preferable when exact text is required. |
| Follow-up | Joint RF hybrid impairments | AWGN 6 dB header 100%, phrase cos 0.622 | Phase-only joint (phase noise+Rayleigh+PA+burst, no CFO): header 71.7%, phrase cos 0.445; with blind CFO grid: header 33.3%, phrase cos 0.206; with oracle CFO: header 71.7%, phrase cos 0.441 | Blind CFO from a 32-symbol preamble is insufficient at 0–6 dB baseband SNR; phase/fading/PA work, CFO acquisition is the dominant failure. |
| Follow-up | Acoustic sync hardening | Legacy single-threshold 0.30: 100% noise-only false alarm over search space | Two-stage full ≥0.60 + both preamble halves ≥0.50: 0/300 false alarms; 100% detection down to −6 dB waveform SNR | Two-stage confirmation removes false alarms without hurting loopback detection. |

---

## 1. Sprint 1 — Realistic channel physics & constellation hardening

**Code:** `src/impairments.py`, `src/constellation_hardening.py`, `experiments/run_sprint1.py`  
**Artifacts:** `experiments/phase2_artifacts/sprint1.md`, `sprint1.json`, `s7_antonym.npy`, `s7_papr_10k.npy`, `s7_papr_50k.npy`  
**Plots:** `phase2_artifacts/sprint1_impairments.png`, `phase2_artifacts/sprint1_papr_tradeoff.png`

### What was implemented
- **Impairment suite (`src/impairments.py`):** independent/joint CFO + random carrier phase + Wiener phase noise across the burst; Rayleigh/Rician block fading, Rayleigh drifting fading, and 1–2 word deep-fade burst erasure; Rapp soft-limiter and hard clipping; blind noise-variance moment estimator; pilot-assisted burst equalization (periodogram CFO grid + LS channel/gain/sigma); phase-invariant CP³/projective candidate scoring using `|<y,c>|` Hermitian profile likelihood; PAPR metrics.
- **PAPR regularization (`src/constellation_hardening.py`):** adds `lambda_papr * mean_i mean_m (|s_{i,m}|² - 1/4)²` to the antipodal S⁷ optimizer with tangent projection. Variants were initialized from the Phase-5 `S7_antonym` codebook.

### 1.1 PAPR / geometry trade-off

| Constellation | Mean PAPR | Max PAPR | Mean `|p-1/4|` | Antonym mean | Antonym min | Min NN angle |
|---|---|---|---|---|---|---|
| S7_weighted | 3.04 dB | 5.81 dB | 0.158 | 49.9° | 17.3° | 16.4° |
| S7_antonym | 3.08 dB | 5.91 dB | 0.159 | 131.1° | 116.3° | 13.7° |
| papr_10k | **0.90 dB** | 3.09 dB | 0.047 | **131.3°** | 115.3° | 12.7° |
| papr_50k | 0.28 dB | 1.39 dB | 0.013 | 132.2° | 116.7° | 10.7° |

**Decision:** keep `papr_10k` as the hardening tradeoff point. It cuts mean PAPR by 2.2 dB (~3.4x peak-power reduction), preserves the antipodal mean margin and keeps min NN above 12.6°. `papr_50k` is too aggressive for AWGN/OOD fidelity (6 dB AWGN intent dropped to 55.0% in the local 60-sample test).

### 1.2 PA clipping performance at 6 dB (30 in-domain phrases, 2 trials)

| Constellation | AWGN intent / phrase cos / exact / adv flip | Rapp IBO 2 dB | Hard clip 3 dB |
|---|---|---|---|
| S7_weighted | 63.3% / 0.617 / 30.4% / 4.00% | 51.7% / 0.570 / 19.6% / 4.00% | 55.0% / 0.623 / 25.4% / 4.00% |
| S7_antonym | 68.3% / 0.625 / 32.3% / 2.00% | 53.3% / 0.543 / 20.9% / 0.00% | 65.0% / 0.626 / 28.5% / 0.00% |
| papr_10k | 66.7% / 0.581 / 30.9% / 2.00% | **58.3% / 0.563 / 23.0% / 0.00%** | 58.3% / 0.597 / 27.0% / 0.00% |
| papr_50k | 55.0% / 0.588 / 34.1% / 2.00% | 60.0% / 0.563 / 25.4% / 0.00% | 58.3% / 0.594 / 28.9% / 0.00% |

Under the hardest PA condition (Rapp IBO 2 dB), `papr_10k` improves 6 dB intent by +5.0 pp over S7_antonym with no increase in direct antonym flips, at the cost of ~3 pp intent in the unclipped AWGN reference (within sampling noise).

### 1.3 Sync strategy comparison at 3 dB / 6 dB

Local evaluation: 30 in-domain phrases × 2 trials; adversarial 6 dB polarity from 18 adversarial phrases × 1 trial. Pilot lengths 8/16/24 use a known QPSK pilot with the **same total burst energy** as the unassisted baseline (longer pilot -> lower data energy).

| Strategy | 3 dB intent / phrase cos / exact | 6 dB intent / phrase cos / exact | 6 dB adv flip / polarity reversal |
|---|---|---|---|
| weighted, CFO+phase raw | 25.0% / 0.091 / 2.6% | 26.7% / 0.184 / 6.2% | 0.00% / 93.6% |
| weighted, pilot8 | 23.3% / 0.097 / 1.8% | 30.0% / 0.148 / 4.5% | 2.00% / 97.9% |
| weighted, pilot16 | 26.7% / 0.164 / 5.1% | 35.0% / 0.291 / 4.8% | 2.00% / 97.9% |
| weighted, pilot24 | 33.3% / 0.240 / 3.1% | **51.7% / 0.343 / 4.9%** | 0.00% / 93.6% |
| weighted, projective CP³ | 30.0% / 0.266 / 5.8% | 31.7% / 0.285 / 8.6% | 0.00% / 91.5% |
| antonym, CFO+phase raw | 23.3% / 0.072 / 2.2% | 33.3% / 0.189 / 7.3% | 0.00% / 89.4% |
| antonym, pilot8 | 16.7% / 0.107 / 2.1% | 28.3% / 0.175 / 4.8% | 6.00% / 93.6% |
| antonym, pilot24 | 31.7% / 0.191 / 3.3% | 38.3% / 0.276 / 3.4% | 0.00% / 93.6% |
| antonym, projective CP³ | 21.7% / 0.194 / 4.9% | 36.7% / 0.308 / 9.6% | 2.00% / 93.6% |
| weighted, joint pilot8 | 16.7% / 0.100 / 1.1% | 23.3% / 0.114 / 2.0% | 12.00% / 93.6% |
| weighted, joint pilot16 | 21.7% / 0.156 / 2.9% | 28.3% / 0.247 / 6.8% | 2.00% / 97.9% |
| weighted, joint projective | 30.0% / 0.195 / 2.1% | 31.7% / 0.294 / 6.5% | 2.00% / 91.5% |
| antonym, joint projective | 31.7% / 0.214 / 4.9% | 28.3% / 0.231 / 6.8% | 0.00% / 91.5% |

**CP³ antipodal collision check:**

| Codebook | Real antonym mean | CP³ mean angle `arccos(abs(dot))` | CP³ min | Fraction <30° | Fraction <15° |
|---|---:|---:|---:|---:|---:|
| S7_weighted | 49.9° | 48.6° | 17.3° | 28.4% | 0.0% |
| S7_antonym | 131.1° | **48.9°** | 32.8° | 0.0% (min 32.8°) | 0.0% |
| papr_10k | 131.3° | 48.7° | 29.6° | 1.1% | 0.0% |

**Finding / decision:**
- Compact 8-symbol pilots fail at 3–6 dB because noisy phase makes the CFO periodogram ambiguous; 16–24 pilots help, but 24 pilots consume 50% of symbols/data energy and still fail under drifting fading/deep burst fades.
- CP³ projective decoding avoids pilots entirely and is competitive/better in some low-SNR cases, **but it mathematically identifies `c` with `-c`**; the antipodal loss that gives S7_antonym its 131° safety margin collapses to ~49° projective separation, the same as S7_weighted. This can reintroduce antonym collisions under noise/model error. **Do not silently deploy CP³ on the antipodal codebook for safety-critical polarity.** For phase-coherent links, use pilot/preamble-assisted equalization with sufficient pilot energy (or the Sprint-3 header/preamble), and keep S7_antonym. If projective is required, redesign the codebook without exact/near antipodes.

### 1.4 Joint impairment suite (S7_antonym, 2 trials x 30 phrases; intent % / phrase cos / exact %)

| Condition | 0 dB | 2 dB | 4 dB | 6 dB | 8 dB | 10 dB |
|---|---|---|---|---|---|---|
| AWGN | 28 / 0.29 / 7 | 42 / 0.43 / 10 | 47 / 0.42 / 15 | 55 / 0.62 / 31 | 83 / 0.70 / 43 | 80 / 0.83 / 66 |
| Blind sigma | 27 / 0.23 / 3 | 30 / 0.32 / 6 | 52 / 0.36 / 10 | 57 / 0.50 / 17 | 77 / 0.63 / 30 | 78 / 0.74 / 49 |
| CFO+phase, pilot8 | 22 / 0.15 / 2 | 25 / 0.12 / 1 | 20 / 0.11 / 2 | 23 / 0.17 / 4 | 38 / 0.30 / 9 | 60 / 0.38 / 17 |
| CFO+phase, projective | 27 / 0.21 / 2 | 20 / 0.16 / 2 | 20 / 0.25 / 4 | 37 / 0.29 / 8 | 35 / 0.36 / 14 | 62 / 0.51 / 33 |
| Rayleigh block, pilot | 17 / 0.05 / 1 | 23 / 0.13 / 3 | 28 / 0.15 / 5 | 32 / 0.14 / 4 | 40 / 0.31 / 12 | 33 / 0.30 / 12 |
| Rician K=8 block, pilot | 23 / 0.11 / 1 | 28 / 0.16 / 3 | 18 / 0.09 / 1 | 33 / 0.20 / 5 | 38 / 0.26 / 7 | 47 / 0.33 / 18 |
| Rayleigh drifting, pilot | 23 / 0.12 / 2 | 22 / 0.16 / 1 | 27 / 0.13 / 3 | 33 / 0.21 / 5 | 20 / 0.23 / 8 | 43 / 0.28 / 15 |
| Burst deep fade (−15 dB) | 25 / 0.27 / 4 | 32 / 0.36 / 5 | 47 / 0.33 / 10 | 55 / 0.52 / 24 | 63 / 0.59 / 33 | 70 / 0.69 / 48 |
| Joint (CFO+Rayleigh+burst), pilot8 | 20 / 0.16 / 1 | 12 / 0.07 / 2 | 30 / 0.16 / 3 | 25 / 0.17 / 3 | 30 / 0.23 / 9 | 48 / 0.35 / 19 |
| Joint, projective | 20 / 0.24 / 2 | 33 / 0.24 / 3 | 20 / 0.24 / 6 | 33 / 0.28 / 8 | 37 / 0.38 / 17 | 43 / 0.43 / 22 |

### 1.5 Blind SNR / variance mismatch (S7_antonym, 30 phrases × 2 trials)

| Sigma handling | 3 dB intent / phrase cos / exact | 6 dB | 10 dB |
|---|---|---|---|
| Oracle sigma | 53.3% / 0.387 / 11.6% | **63.3% / 0.576 / 26.5%** | **85.0% / 0.876 / 69.2%** |
| Blind moment estimator | 51.7% / 0.322 / 9.2% | 56.7% / 0.519 / 21.5% | 80.0% / 0.785 / 49.4% |
| 0.5x sigma mismatch | 51.7% / 0.287 / 6.0% | 51.7% / 0.461 / 15.6% | 81.7% / 0.731 / 36.8% |
| 2.0x sigma mismatch | 58.3% / 0.410 / 11.2% | 68.3% / 0.624 / 29.7% | 83.3% / 0.918 / 77.4% |

Blind moment estimator relative error: 35.4% at 0 dB, 35.1% at 3 dB, 31.2% at 6 dB, 42.6% at 10 dB. Blind estimation degrades exact recovery (e.g., 26.5% -> 21.5% at 6 dB), though overestimating sigma (2x) generously boosts the LM prior at low SNR and improves intent. **Decision:** use pilot/preamble residual variance when available (implemented in Sprint 4 audio RX); keep moment estimator only as fallback and do not assume oracle sigma.

---

## 2. Sprint 2 — Compositional fragility & zero-drop human input

**Code:** `src/phase2_vocab_aug.py`, `src/phase2_ood.py`, `experiments/run_sprint2.py`  
**Artifacts:** `experiments/phase2_artifacts/sprint2.md`, `sprint2.json`, `s7_aug_antonym.npy`  
**Plots:** `phase2_artifacts/sprint2_stress_ood.png`, `phase2_artifacts/sprint2_single_slot.png`

### What was implemented
- **Augmented 2,000-word vocabulary:** pruned 24 low-utility general tail words, added 24 fused high-stakes tokens (`not_safe`, `no_fire`, `not_failing`, `no_injuries`, `power_down`, `not_clean`, `no_danger`, `power_out`, etc.). Compound embeddings use curated semantic seed embeddings; the augmented S7 optimizer uses 120 antonym pairs (32 compound pairs) with `lambda_ant=5`.
- **OOV transmitter preprocessor (`OOVSnapper`):** canonical tokenisation/fusion of `not X`, `no X`, `power X` bigrams; GloVe embedding nearest-neighbour snapping for arbitrary OOV English; lexical polarity/antonym guardrail (prefix negation `un-/non-/in-/im-/dis-`, curated polarity tags, antonym stems, context tie-breaker). Guardrail can be ablated (`guardrail=False`).
- **Stress set:** 180 deterministic generated phrases (32 each MEDICAL, NAVIGATION, SUPPLY, POWER_COMMS, HAZARD; 20 GENERAL OOD); 94 contain OOV tokens and 51 contain explicit multi-word negation.

### 2.1 Augmented constellation geometry
- 120 antonym pairs total, 32 compound pairs; all-pair mean separation **147.3°** (min **137.5°**); compound-pair mean **150.9°** (min **143.9°**, all >130° as required). Base-Phase-5 antonym mean was 131.1°.

### 2.2 TX-side OOV snap / guardrail (pre-channel)

| Preprocessor | Exact target phrase | Alignment sim | Pre-channel intent | OOV polarity mismatch | OOV polarity opposite |
|---|---:|---:|---:|---:|---:|
| base_no_guard | 55.0% | 93.3% | 68.1% | 73.5% | 4.1% |
| base_guard | 60.0% | 94.2% | 68.1% | **0.0%** | **0.0%** |
| aug_no_guard | 55.6% | 93.4% | 65.6% | 69.4% | 0.0% |
| aug_guard | 60.0% | 94.2% | 65.6% | **0.0%** | **0.0%** |

49 OOV tokens with non-zero polarity were checked. The guardrail completely removes polarity mismatches/opposites (e.g., `unsafe` no longer snaps to `safe`), and slightly improves exact target matching. Exact phrase matching remains ~60% because distributional embeddings confuse some synonyms (e.g., `fractured -> broken` instead of target `damaged`, `wounded -> dead`).

### 2.3 Stress-set channel sweep (2 trials x 180 phrases; intent excludes GENERAL)

| System | SNR | Intent | Phrase cos | Exact slot | Critical polarity reversal | Multi-word negation drop |
|---|---:|---:|---:|---:|---:|---:|
| base_guard | 0 dB | 25.6% | 0.376 | 5.7% | 88.5% | 95.1% |
| base_guard | 3 dB | 33.8% | 0.468 | 11.8% | 82.5% | 86.3% |
| base_guard | 6 dB | 45.9% | 0.588 | 22.7% | 75.0% | 81.4% |
| base_guard | 10 dB | 55.6% | 0.811 | 54.1% | 48.3% | 65.7% |
| aug_guard | 0 dB | 25.0% | 0.389 | 6.5% | 79.8% | **65.7%** |
| aug_guard | 3 dB | 37.5% | 0.491 | 13.7% | 74.7% | **62.7%** |
| aug_guard | 6 dB | **47.2%** | **0.596** | **25.5%** | **64.4%** | **66.7%** |
| aug_guard | 10 dB | 55.6% | **0.837** | **59.6%** | **30.0%** | **37.3%** |

**Decision:** the augmented vocabulary improves phrase fidelity, exact-slot recall, strict critical polarity preservation, and dramatically reduces negation drop across SNR, with the largest safety effect at high SNR (10 dB negation drop 37.3% vs 65.7%). The strict critical-token reversal rate is still high at low SNR because the 180-phrase stress set uses long 8-token sentences and a small LM; this is a conservative metric.

### 2.4 Guardrail ablation after channel at 6 dB

| System | Intent | Phrase cos | Exact slot | Polarity reversal | Negation drop |
|---|---:|---:|---:|---:|---:|
| base_no_guard | 47.5% | 0.585 | 23.7% | 70.3% | 82.4% |
| base_guard | 47.5% | 0.585 | 24.1% | 69.0% | 82.4% |
| aug_no_guard | 49.1% | 0.606 | 26.4% | 56.4% | 57.8% |
| aug_guard | 48.8% | 0.606 | 26.8% | **55.8%** | 58.8% |

The guardrail's largest measurable effect is pre-channel polarity safety; after channel the LM dominates many errors and averages over 180 phrases are close. This is reported plainly rather than overclaimed.

### 2.5 Single critical-slot deep-fade / burst-noise test (6 dB, 5 trials × 8 phrases)

| System | Condition | Exact recall | Critical slot kept | Critical polarity reversal | Negation drop |
|---|---|---:|---:|---:|---:|
| base_guard | clean | 16.7% | 7.5% | 83.3% | 92.5% |
| base_guard | deep fade (−30 dB on critical slot) | 19.1% | 20.0% | 78.3% | 77.5% |
| base_guard | burst noise (5x sigma on slot) | 15.1% | 0.0% | 85.8% | 100.0% |
| aug_guard | clean | 24.5% | 15.0% | **60.0%** | **55.0%** |
| aug_guard | deep fade | 23.9% | 12.5% | **60.0%** | **57.5%** |
| aug_guard | burst noise | 21.3% | 0.0% | **77.5%** | **85.0%** |

The phrases tested included `"generator power stable not failing"`, `"water supply clean no danger"`, `"medical team safe no injury"`, `"bridge route open not closed"`, `"radio signal strong not lost"`, `"patient breathing stable not critical"`, `"north ridge camp safe no fire"`, `"no injury everyone safe"`. In the base vocabulary, a single-slot fade on `not` can invert meaning; the fused compound token removes that specific split; burst-noise on the compound slot remains a failure mode (critical slot kept 0%).

---

## 3. Sprint 3 — Hybrid split-brain burst framing

**Code:** `src/hybrid_frame.py`, `experiments/run_sprint3.py`  
**Artifacts:** `experiments/phase2_artifacts/sprint3.md`, `sprint3.json`  
**Plot:** `phase2_artifacts/sprint3_crossover.png`

### 3.1 Frame architecture (matched budgets)
- **Total frame:** 152 complex symbols, total energy 38.0 at uniform 0.25/symbol.
  - **Preamble:** 32-symbol Zadoff-Chu (`root=1`, amplitude 0.5) for burst detection, fine timing, coarse CFO/phase/gain estimation.
  - **Hard header:** 96 QPSK complex symbols = 192 coded bits. 16 payload bits (6-bit node ID + 5-bit sector + 1-bit status + 4 polarity/negation guard bits) + 4-bit CRC (`x^4+x+1`) = 20 protected info bits, split into (7,7,6) blocks, each encoded by a length-64 biorthogonal Hadamard code (`d_min=32`), soft-correlation ML decoding.
  - **Semantic payload:** 6 words × 4 complex symbols = 24 complex symbols from the S7_antonym codebook, decoded by the 8D soft likelihood + LM beam receiver.
- **Matched full-message digital baseline:** same 152 symbols / energy 38.0: same 32-symbol preamble + **5× repetition** of 6 × Polar[16,11]/16-QAM collision-free word codebook (66 info bits total, no header — favorable to the digital baseline).

### 3.2 Hard header + sync sweep (300 random header bursts/SNR, 500 noise-only false-alarm trials)

| SNR | Sync detect | Sync false alarm | Header exact | Header PER | Mean info bit errors |
|---:|---:|---:|---:|---:|---:|
| −2 dB | 85.0% | 4.6% | 26.3% | 76.0% | 3.423 |
| 0 dB | 95.7% | 4.2% | 68.0% | 34.0% | 1.203 |
| 2 dB | 99.7% | 3.8% | 93.0% | 7.3% | 0.220 |
| 3 dB | 100.0% | 4.0% | **99.7%** | **0.3%** | 0.007 |
| 4 dB | 100.0% | 5.2% | 99.3% | 0.7% | 0.013 |
| 6 dB | 100.0% | 5.2% | 100.0% | 0.0% | 0.000 |
| 8 dB | 100.0% | 4.8% | 100.0% | 0.0% | 0.000 |
| 10 dB | 100.0% | 6.0% | 100.0% | 0.0% | 0.000 |

Header coding survives down to 0–4 dB (72% exact at 0 dB, 94% at 2 dB, 99.3% at 3–4 dB, 100% ≥6 dB). The fixed 0.30 normalized-correlation sync threshold gives a 4–6% noise-only false-alarm rate; a production receiver should add a two-stage confirmation/timing consistency check.

### 3.3 Hybrid vs matched full-message digital packet (20 six-word phrases × 3 trials = 60 bursts/SNR)

| SNR | Hybrid header exact | Hybrid semantic intent / phrase cos / exact-slot | Digital exact full packet | Digital word exact / phrase cos |
|---:|---:|---:|---:|---:|
| −2 dB | 43.3% | 26.7% / 0.247 / 2.2% | 0.0% | 16.1% / 0.305 |
| 0 dB | 75.0% | 36.7% / 0.344 / 6.4% | 0.0% | 28.1% / 0.449 |
| 2 dB | 100.0% | 45.0% / 0.414 / 10.0% | 8.3% | 47.2% / 0.573 |
| 3 dB | 98.3% | 50.0% / 0.428 / 10.0% | 16.7% | 60.8% / 0.744 |
| 4 dB | 100.0% | 56.7% / 0.459 / 15.3% | 28.3% | 69.2% / 0.774 |
| 6 dB | 100.0% | 60.0% / 0.576 / 23.1% | 33.3% | 79.4% / 0.881 |
| 8 dB | 100.0% | 75.0% / 0.726 / 44.2% | 56.7% | 90.3% / 0.945 |
| 10 dB | 100.0% | 90.0% / 0.818 / 60.6% | 75.0% | 95.3% / 0.972 |

**Crossover insight:** below ~4 dB, the full-message exact digital packet is essentially collapsed (0% at 0 dB, 8.3% at 2 dB, 16.7% at 3 dB), while the hybrid frame delivers an exact hard header (72–98%) plus actionable semantic intent (37–50%). Even at 6 dB where digital exact packet is still only 33.3%, the hybrid header is 100% exact and semantic intent is 60.0% with phrase cosine 0.576. At high SNR the digital packet catches up on exact words (75% at 10 dB) while the hybrid still provides exact location/node + high-quality semantic recovery.

### 3.4 Hybrid adversarial polarity / negation (9 six-word adversarial phrases; 2 trials)

| SNR | Direct antonym flip | Critical polarity reversal | Negation drop |
|---:|---:|---:|---:|
| −2 dB | 3.00% | 92.6% | 63.9% |
| 0 dB | 1.00% | 91.5% | 58.3% |
| 2 dB | 1.00% | 85.1% | 63.9% |
| 3 dB | 2.00% | 84.0% | 61.1% |
| 4 dB | 0.00% | 90.4% | 61.1% |
| 6 dB | 1.00% | 78.7% | 55.6% |
| 8 dB | 0.00% | 73.4% | 52.8% |
| 10 dB | 0.00% | 53.2% | 36.1% |

Direct single-word antonym flips stay ≤3% across the sweep, while strict critical-token polarity reversal and negation drop remain the harder metrics; these adversarial phrases are six words long and use the base S7_antonym vocabulary (not the Sprint-2 fused vocabulary).

---

## 4. Sprint 4 — Fast decoding & acoustic/SDR-ready air-gap loop

**Code:** `src/fast_decoder.py`, `src/audio_modem.py`, `src/audio_assets.py`, root `tx_audio.py`, root `rx_audio.py`, `experiments/run_sprint4.py`  
**Artifacts:** `experiments/phase2_artifacts/sprint4.md`, `sprint4.json`, `audio_loopback_clean.wav`, `audio_loopback_clean.json`, `audio_clean_*.wav`, `audio_cfo_5Hz_*.wav`  
**Plot:** `phase2_artifacts/sprint4_latency_audio.png`

### 4.1 Fast lattice decoder benchmark (30 phrases, 6 dB, warm CPU cache, 12 repeats)

| Stage | Mean ms | Median ms | p95 ms |
|---|---:|---:|---:|
| Current Python beam (beam=8, top-K=15) | 0.558 | 0.561 | 0.671 |
| Fast vectorized lattice beam | **0.369** | 0.369 | 0.438 |
| Raw top-1 nearest neighbour | 0.014 | 0.014 | 0.016 |
| Channel Top-K only (no LM) | 0.156 | 0.156 | 0.177 |
| Fast beam only on cached 6×15 lattice | 0.207 | 0.206 | 0.253 |

- Outputs are **exactly identical on 30/30 phrases**; speedup current/fast = **1.51x**.
- Memory: codebook float32 = **62.5 KB**; actual 6×15 candidate lattice avg = **1.39 KB**; FallbackNgramLM dense bigram matrix = 15,625 KB (16 MB), trigram rows 2,203 KB; estimated working set ~18.0 MB. The LM dominates memory; a quantized/sparse LM or small neural LM would cut this substantially.
- **Prompt-based SLM note:** no PyTorch/Transformers pretrained SLM is available in this offline environment. The current receiver uses `FallbackNgramLM`; earlier post-letters work used a compact NumPy neural LM. Prompt-style rescoring would require one model forward pass per candidate path/sequence; cached causal lattice DP over the exact 6×15 acoustic lattice is much cheaper and is the right edge architecture.
- **Acoustic LL weighting:** the fast decoder preserves exact channel Gaussian log-likelihoods (`cand_ll`) and adds `lambda * LM`; it does not discard channel scores into a flat unweighted Top-K set. Diagnostic ablation:

| Set/decoder | Intent / phrase cos / exact-slot / antonym flip |
|---|---|
| In-domain 6 dB, raw top1 | 76.7% / 0.428 / 7.7% / — |
| In-domain 6 dB, flat unweighted Top-K | 70.0% / 0.677 / 35.0% / — |
| In-domain 6 dB, weighted fast | 53.3% / 0.634 / 31.1% / — |
| Adversarial 6 dB, flat unweighted | — / 0.524 / 17.1% / 2.00% |
| Adversarial 6 dB, weighted fast | — / 0.511 / **23.7%** / 2.00% |
| OOD 6 dB, flat unweighted | — / 0.380 / 7.0% / 0.00% |
| OOD 6 dB, weighted fast | — / **0.427** / 6.5% / 0.00% |

The weighted exact-likelihood decoder improves adversarial exact-slot recovery (+6.6 pp) and OOD phrase fidelity (+0.047 cosine) and is the safer default, but on this small in-domain sample flat Top-K scoring happens to score higher because the fallback LM memorizes in-domain phrases. This is an honest negative/mixed result; lambda/LL calibration on held-out corpora should be re-tuned before deployment.

### 4.2 Acoustic modem architecture and WAV loopback

**Parameters:** 8 kHz sample rate, 500 baud symbol rate (16 samples/symbol), 1.5 kHz carrier, RRC roll-off 0.35, 6-symbol span (193 taps), PCM16 mono WAV, 50 ms lead/trail silence. Active burst symbols: 152 (32 preamble + 96 header + 24 payload); total WAV duration 0.426 s. Waveform SNR is defined relative to active waveform RMS; CFO tests add a TX oscillator offset (`--cfo-hz`).

**Receiver chain:** passband downconversion → RRC matched filter → two-stage timing recovery (coarse normalized preamble correlation over fractional timing phases + fine joint timing/CFO grid refinement) → CFO periodogram grid search → complex gain/phase equalization from preamble → noise variance estimate from preamble residual → hard-header soft Hadamard decode + CRC → 8D real conversion → soft lattice/LM semantic decode.

Three demo six-word messages × trials; each burst written to WAV PCM16 and read back before decoding:

| Condition | Sync | Header exact | Semantic intent | Phrase cos | Exact slot | CFO est Hz | Sigma est |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean | 100% | 100% | 100.0% | 1.000 | 100.0% | 0.00 | 0.001 |
| CFO 5 Hz | 100% | 100% | 100.0% | 1.000 | 100.0% | 5.00 | 0.001 |
| waveform SNR 12 dB | 100% | 100% | 100.0% | 0.965 | 94.4% | −0.04 | 0.031 |
| waveform SNR 8 dB | 100% | 100% | 83.3% | 0.926 | 80.6% | 0.13 | 0.044 |
| waveform SNR 6 dB | 100% | 100% | 100.0% | 0.869 | 72.2% | −0.08 | 0.057 |

- Demodulation latency ~7.5 ms/burst on CPU (including timing/CFO search); semantic decode ~0.53 ms/burst. Whole standalone CLI process including asset loading ~21 ms.
- Modularity: `modulate_baseband()` and `demodulate_matched()` operate on standard `complex64` sample streams; passband conversion is isolated in `baseband_to_passband()`/`passband_to_baseband()` and `modulate_passband()`/`demodulate_passband()`. Swapping in SoapySDR/UHD/IIO means replacing only the passband transport functions; the frame/header/semantic decoder is untouched.
- WAV loopback is a real sample-level modem test (PCM16 quantization, RRC, carrier, sync, equalization, header, semantic decode), **not** an over-the-air microphone/speaker test. `--live` playback/capture code is included and requires installing the optional `sounddevice` package; this host has no sounddevice and no audio hardware.

---

## 5. Architectural decisions (consolidated)

1. **Keep two parallel codebooks:** base 2,000-word S7_antonym for Sprint-1/3/4 comparisons and the augmented 2,000-word compound-token S7_antonym for Sprint-2 human-input safety. Both keep vocabulary size and 8D/4-complex-symbol word geometry identical.
2. **PAPR:** adopt `papr_10k` if the PA has low IBO; it gives 0.90 dB mean PAPR and preserves antipodal mean margin. Do not use `papr_50k` without checking NN margin/OOD fidelity.
3. **Phase recovery:** prefer preamble/pilot-assisted equalization with sufficient pilot energy (Sprint 3's 32-symbol ZC preamble + periodogram CFO works robustly in audio and at 0–4 dB). Avoid naive phase-invariant CP³ on the antipodal codebook: it collapses the 131° antonym margin to ~49° and can recreate antonym collisions.
4. **Human input:** always run the OOV snapper with polarity/antonym guardrail before modulation, and fuse high-stakes negation bigrams into atomic compound tokens whenever the augmented codebook is available.
5. **Burst framing:** use the hybrid frame for emergency links. Exact header gives node/sector/status at low SNR; semantic payload gives graceful recovery rather than the binary cliff of a full-message digital packet.
6. **Decoding:** use the fast vectorized exact-likelihood lattice beam; it matches the reference decoder exactly and is faster. Keep acoustic LL weighted against LM priors; retune `lambda`/variance handling on target hardware.
7. **Transport abstraction:** keep complex64 baseband symbols as the boundary between frame logic and PHY/transport. Audio passband is a wrapper; SDR drivers should attach to the same baseband API.

---

## 6. Failures, negative results and caveats

- **Compact pilots fail at low SNR:** 8-symbol QPSK pilots cannot estimate CFO reliably at 3–6 dB; 16–24 symbols help but cost 33–50% of symbols/energy and still fail under drifting fading/burst fades. This is a fundamental short-burst pilot-energy limitation, not a tuning bug.
- **CP³ ambiguity:** projective decoding is mathematically blind to the sign `c ↔ -c`; the antipodal safety margin is lost (~131° real -> ~49° projective). Any phase-invariant deployment needs a codebook redesigned to avoid antipodal/line-collinear pairs.
- **Blind variance estimation:** the moment estimator has 31–42% relative error on 6-word bursts; blind SNR degrades exact recovery. Pilot/preamble residual estimation is preferable. Overestimating sigma improves low-SNR intent via stronger LM regularization but is not calibrated probability.
- **PAPR vs separation:** aggressive PAPR regularization reduces min nearest-neighbour angle (13.7° -> 10.7° at weight 50k); there is a real tradeoff.
- **Strict polarity/negation metrics remain high:** even with compounds, single-slot burst noise on the compound token yields 0% critical-slot preservation; the LM can still pick a wrong-polarity neighbor. Critical-token reversal is a harder, more honest metric than direct antonym flip rate.
- **OOV snapper limits:** exact target matching is ~60%; distributional embeddings confuse near-synonyms (`fractured` -> `broken`, `wounded` -> `dead`); the guardrail uses curated polarity/antonym vocabularies and morphological prefixes, not a full NLI model.
- **Generated stress set:** 180 phrases are deterministic templates with OOV substitutions, not a natural human corpus; results may be optimistic/pessimistic in specific templates. The LM is trained on BUILTIN_CORPUS + extra compound sentences, not on the stress set itself.
- **Sample sizes:** many tables use 30 in-domain phrases × 2 trials (60 samples) or 20 six-word phrases × 3 trials (60 bursts); confidence intervals are several percentage points. Header tables use 300 bursts per SNR; audio loopback uses only 3 demo phrases × 1–2 trials.
- **Prompt-based SLM baseline absent:** no PyTorch/Transformers offline; prompt rescoring was not run. The fast decoder's generic LM fallback calls per-beam scoring if a backend lacks batch support.
- **Sync false alarm ~4–6%** at threshold 0.30; production needs a two-stage confirmation/energy check.
- **No physical hardware:** no SDR, speaker, or microphone was attached. Audio results are WAV PCM16 software loopback; SDR/OTA validation remains future work.
- **Sprint-2 augmented vocabulary** is a separate codebook; Sprint-3 hybrid evaluation still used the base S7_antonym vocabulary, not the augmented compound codebook. Combining hybrid framing with augmented vocabulary is a clear next step.

---

## 7. Reproduce every result (exact commands)

From `/Users/khalid/Desktop/repos/FOL27`:

```bash
# Sprint 1 — impairments, PAPR training, sync comparison, PA/blind sweeps
.venv/bin/python experiments/run_sprint1.py

# Sprint 2 — augmented vocabulary, OOV stress set, channel/single-slot evaluation
.venv/bin/python experiments/run_sprint2.py

# Sprint 3 — hybrid split-brain frame vs matched digital packet (-2..+10 dB)
.venv/bin/python experiments/run_sprint3.py

# Sprint 4 — fast decoder latency/memory + WAV acoustic loopback
.venv/bin/python experiments/run_sprint4.py

# Follow-up hardening pass
.venv/bin/python experiments/run_integration.py      # Sprint-2 vocab + hybrid + polarity guard bits
.venv/bin/python experiments/run_calibration.py      # held-out lambda/sigma calibration + sigma modes
.venv/bin/python experiments/run_bit_baseline.py     # stronger bit-level Polar+CRC8 baseline
.venv/bin/python experiments/run_hybrid_rf.py        # hybrid frame under joint RF impairments
.venv/bin/python experiments/run_audio_sync.py       # two-stage acoustic sync false-alarm test

# Application-validity experiments (acoustic room channels, PAPR waveform, dispatch)
.venv/bin/python experiments/explore_application_validity.py

# Deep-dives on the biggest wins
.venv/bin/python experiments/explore_papr_frontier.py
.venv/bin/python experiments/explore_oov_guard.py
.venv/bin/python experiments/explore_hybrid_guard.py
.venv/bin/python experiments/explore_audio_large.py

# Full test suite (includes new Phase-2 applied tests)
.venv/bin/pytest -q
```

Each runner rewrites its corresponding `experiments/phase2_artifacts/sprintN.json` / `.md` and plots. Expected runtimes are roughly 13 s, 30 s, 6 s, and 1 s on this host.

### Acoustic air-gap loopback CLI

```bash
# Clean WAV roundtrip
.venv/bin/python tx_audio.py \
  --message "generator failing check fuel battery now" \
  --node 5 --sector 12 --status 1 \
  --out experiments/phase2_artifacts/audio_loopback_clean.wav
.venv/bin/python rx_audio.py \
  --wav experiments/phase2_artifacts/audio_loopback_clean.wav \
  --json experiments/phase2_artifacts/audio_loopback_clean.json

# 5 Hz carrier offset demonstration
.venv/bin/python tx_audio.py \
  --message "generator failing check fuel battery now" \
  --node 5 --sector 12 --status 1 --cfo-hz 5 \
  --out /tmp/audio_cfo5.wav
.venv/bin/python rx_audio.py --wav /tmp/audio_cfo5.wav

# Noisy waveform loopback (e.g. 6 dB RMS SNR)
.venv/bin/python tx_audio.py \
  --message "medical help needed north ridge now" \
  --node 2 --sector 9 --status 0 --simulate-snr-db 6 \
  --out /tmp/audio_noisy6.wav
.venv/bin/python rx_audio.py --wav /tmp/audio_noisy6.wav

# Live speaker/microphone (optional; requires: .venv/bin/pip install sounddevice)
.venv/bin/python tx_audio.py --message "medical help needed north ridge now" --live
.venv/bin/python rx_audio.py --live --seconds 1.5
```

SDR drop-in boundary: `modulate_baseband(frame_symbols, ...) -> complex64` and `demodulate_matched(baseband, ...)` are independent of the passband audio wrapper. Replace `modulate_passband` / `demodulate_passband` with SoapySDR/UHD/IIO sample streaming and call the same `decode_hybrid_symbols()`.

---

## 8. Artifact index

| Path | Contents |
|---|---|
| `experiments/PLAN.md` | Initial concise execution plan |
| `experiments/phase2_report.md` | This consolidated report |
| `experiments/run_sprint1.py` … `run_sprint4.py` | Reproducible runners |
| `experiments/phase2_artifacts/sprint1.md/.json` | Full Sprint-1 tables, PAPR/PA/sync/blind metrics |
| `experiments/phase2_artifacts/sprint2.md/.json` | Full Sprint-2 OOV/stress/single-slot tables |
| `experiments/phase2_artifacts/sprint3.md/.json` | Header/sync/crossover/polarity tables |
| `experiments/phase2_artifacts/sprint4.md/.json` | Latency/memory/weighting/audio tables |
| `experiments/phase2_artifacts/sprint1_impairments.png` | Impairment sweep curves |
| `experiments/phase2_artifacts/sprint1_papr_tradeoff.png` | PAPR/PA clipping comparison |
| `experiments/phase2_artifacts/sprint2_stress_ood.png` | Stress-set channel curves base vs augmented |
| `experiments/phase2_artifacts/sprint2_single_slot.png` | Single-slot fragility bars |
| `experiments/phase2_artifacts/sprint3_crossover.png` | Hybrid vs digital exact-packet crossover |
| `experiments/phase2_artifacts/sprint4_latency_audio.png` | Decoder latency + acoustic loopback bars |
| `experiments/phase2_artifacts/s7_antonym.npy`, `s7_papr_10k.npy`, `s7_papr_50k.npy`, `s7_aug_antonym.npy` | Trained codebooks |
| `experiments/phase2_artifacts/audio_*.wav` | WAV loopback captures (clean/CFO demo files retained; noisy temp files removed except clean/cfo5) |
| `experiments/phase2_artifacts/audio_loopback_clean.json` | Standalone CLI RX output for clean loopback |
| `src/impairments.py`, `src/constellation_hardening.py`, `src/phase2_vocab_aug.py`, `src/phase2_ood.py`, `src/hybrid_frame.py`, `src/fast_decoder.py`, `src/audio_modem.py`, `src/audio_assets.py` | Sprint implementation modules |
| `tx_audio.py`, `rx_audio.py` | Standalone acoustic transmitter/receiver CLIs |
| `experiments/phase2_artifacts/integration.md/.json` | Follow-up: augmented vocab + hybrid frame + polarity guard on 180 stress phrases |
| `experiments/phase2_artifacts/integration_polarity_guard.png` | Follow-up: 6 dB guard on/off polarity plot |
| `experiments/phase2_artifacts/calibration.md/.json` | Follow-up: held-out lambda/sigma calibration + sigma-mode comparison |
| `experiments/phase2_artifacts/calibration_sigma.png` | Follow-up: held-out calibration and sigma-mode curves |
| `experiments/phase2_artifacts/bit_baseline.md/.json` | Follow-up: bit-level Polar+CRC8 SCL baseline (200 bursts/SNR, 95% CI) |
| `experiments/phase2_artifacts/bit_baseline_crossover.png` | Follow-up: strong digital baseline vs hybrid crossover |
| `experiments/phase2_artifacts/hybrid_rf.md/.json` | Follow-up: hybrid frame under joint RF impairments |
| `experiments/phase2_artifacts/hybrid_rf.png` | Follow-up: RF impairment curves |
| `experiments/phase2_artifacts/audio_sync.json` | Follow-up: two-stage acoustic sync false-alarm/detection |
| `experiments/run_integration.py`, `run_calibration.py`, `run_bit_baseline.py`, `run_hybrid_rf.py`, `run_audio_sync.py` | Follow-up runners |
| `src/polarity_guard.py`, `src/polar_code.py`, `src/hybrid_rf.py` | Follow-up modules |
| `experiments/phase2_artifacts/papr_frontier.*`, `papr_frontier.png` | Deep-dive: PAPR/PA Pareto frontier base + augmented |
| `experiments/phase2_artifacts/oov_guard_generalization.*`, `.png` | Deep-dive: prefix-negation + GloVe synonym OOV guardrail benchmark |
| `experiments/phase2_artifacts/hybrid_guard_deep.*` | Deep-dive: presence vs scope/checksum guard designs + beam ablation |
| `experiments/phase2_artifacts/audio_large.*`, `audio_large.png` | Deep-dive: larger 20-phrase WAV loopback SNR/CFO benchmark |
| `experiments/explore_papr_frontier.py`, `explore_oov_guard.py`, `explore_hybrid_guard.py`, `explore_audio_large.py` | Deep-dive runners |
| `experiments/explore_application_validity.py` | Application-validity runner: acoustic room stress, passband PAPR/PA, dispatch safety metrics |
| `experiments/phase2_artifacts/application_validity.md/.json` | Application-validity tables and detailed metrics |
| `experiments/phase2_artifacts/application_acoustic_validity.png`, `application_papr_validity.png`, `application_dispatch_validity.png` | Application-validity plots |
| `tests/test_phase2_applied.py` | Regression/smoke tests for new modules (full suite passes) |


---

## 9. Follow-up hardening pass (implemented after result review)

This section records the second iteration requested after reviewing the first results: integrate Sprint-2 into Sprint-3, calibrate receiver weighting, add a stronger bit-level digital baseline, test the hybrid frame under joint RF impairments, and harden acoustic sync.

### 9.1 Sprint-2 + Sprint-3 integration with header polarity guard bits

**Code:** `src/polarity_guard.py`; **Runner:** `experiments/run_integration.py`; **Artifacts:** `integration.md/.json`, `integration_polarity_guard.png`.

- Hybrid header extended from 12 payload bits to **16 payload bits** (6 node + 5 sector + 1 status + 4 guard bits) + 4 CRC = **20 info bits**, still three length-64 biorthogonal Hadamard blocks now `(7,7,6)` and still 96 QPSK header symbols.
- Guard bits encode negation present, positive polarity present, negative polarity present, and hazard/critical token present, computed identically from intended tokens (base or augmented vocab).
- Receiver performs **polarity-aware top-path rescoring** over beam paths (beam width 16): paths whose decoded polarity flags disagree with the header guard bits are deprioritized (hard preference; optional soft penalty available).
- Evaluated on all **180 stress phrases**; base and augmented sequences padded per phrase to a shared length (average 8.16 words, 160.6 frame symbols) so base/aug bursts have identical air-time and paired noise.

**6 dB paired guard ablation:**

| System | Guard | Header exact | Intent | Phrase cos | Exact slot | Polarity rev. | Negation drop | Flag mismatch |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| base_hybrid | off | 100.0% | 51.9% | 0.566 | 21.6% | 75.0% | 84.3% | 60.6% |
| base_hybrid | on | 100.0% | 50.6% | 0.571 | 22.2% | 71.5% | 84.3% | 51.7% |
| aug_hybrid | off | 100.0% | 46.2% | 0.590 | 24.3% | 60.9% | 52.9% | 60.6% |
| aug_hybrid | on | 100.0% | 45.6% | **0.597** | **25.1%** | **56.7%** | **45.1%** | **48.9%** |

At 10 dB with guard on: augmented hybrid gets **55.6% intent / 0.853 phrase cos / 61.4% exact slot / 27.0% polarity reversal / 27.5% negation drop** vs base hybrid 58.1% / 0.826 / 56.3% / 40.4% / 45.1%. Header exact is 99.4–100% from 3 dB upward. The guard bits + rescoring reduce polarity reversal and negation drop with negligible semantic cost (slight intent dip at 6 dB), validating the integrated architecture.

### 9.2 Held-out receiver calibration and sigma estimation

**Runner:** `experiments/run_calibration.py`; **Artifacts:** `calibration.md/.json`, `calibration_sigma.png`.

Held-out 50/50 split: 32 calibration / 32 test phrases across in-domain, adversarial and OOD. Grid search over `lambda ∈ {0.1,0.25,0.5,1,2}` and sigma scale `∈ {0.75,1,1.25,1.5}` selected **λ=2.0, sigma_scale=1.0** (objective 0.4243; no unity-sigma tie-break needed).

| Config | SNR | Intent | Phrase cos | Exact | Antonym flip |
|---|---:|---:|---:|---:|---:|
| default λ=0.5, σ=1 | 0 dB | 51.1% | 0.299 | 5.0% | 0.68% |
| tuned λ=2.0, σ=1 | 0 dB | 53.3% | 0.298 | 5.6% | 0.68% |
| default | 3 dB | 42.2% | 0.378 | 8.6% | 0.68% |
| tuned | 3 dB | **51.1%** | **0.410** | **10.4%** | 0.68% |
| default | 6 dB | 71.1% | 0.551 | 24.2% | 2.04% |
| tuned | 6 dB | **73.3%** | **0.561** | **25.2%** | **3.40%** |
| default | 10 dB | 93.3% | 0.793 | 53.5% | 0.00% |
| tuned | 10 dB | 93.3% | **0.807** | **57.5%** | 0.00% |

Tuned λ improves in-domain/held-out semantic metrics and critical polarity preservation (6 dB: 27.3% → 39.4%), **but 6 dB direct antonym flip rate rises 2.04% → 3.40%** — a real safety tradeoff that should be checked with a polarity-aware objective in production. Held-out sigma-scale sweep at 6 dB shows semantic score improving up to σ scale 2.0 (predictable LM-prior overconfidence effect).

Hybrid preamble-estimated sigma vs oracle / blind moment at λ=2.0:

| Sigma mode | 6 dB header exact | 6 dB intent | 6 dB phrase cos | 6 dB exact | Mean est / true at 6 dB |
|---|---:|---:|---:|---:|---:|
| Oracle | 100% | 70.0% | 0.629 | 30.0% | 0.354 / 0.354 |
| Preamble residual | 100% | **72.5%** | **0.627** | 30.0% | 0.343 / 0.354 |
| Blind moment | 100% | 70.0% | 0.589 | 26.2% | 0.235 / 0.354 |

Preamble residual estimation is close to oracle and clearly better than the blind moment estimator on the hybrid frame, because the known preamble provides a low-overhead reference. Audio `rx_audio.py` already uses preamble residual sigma.

### 9.3 Stronger bit-level Polar+CRC8 digital baseline

**Code:** `src/polar_code.py`; **Runner:** `experiments/run_bit_baseline.py`; **Artifacts:** `bit_baseline.md/.json`, `bit_baseline_crossover.png`.

To avoid overstating the crossover against the earlier word-level 5×-repetition baseline, we implemented a true bit-level packet at the **same 152-symbol / energy-38 budget** (including the same 32-symbol preamble, no header overhead — favorable to digital):
- Polar code **N=256, K=74** = 66 bits (6 × 11-bit word indices) + **CRC8**;
- 240 coded bits (16 punctured) over **120 QPSK symbols**; SCL decoder list=8 with CRC8 path selection;
- **200 bursts per SNR** (20 six-word phrases × 10 trials), Wilson 95% CI.

| SNR | Hybrid header exact | Hybrid intent / phrase cos | Bit-level digital exact packet (95% CI) | Digital word exact |
|---:|---:|---:|---:|---:|
| −2 dB | 29.0% | 34.5% / 0.262 | 0.0% [0.0, 1.9] | 0.5% |
| 0 dB | 70.5% | 40.5% / 0.328 | 0.5% [0.1, 2.8] | 1.6% |
| 2 dB | 94.5% | 45.0% / 0.387 | 7.5% [4.6, 12.0] | 13.8% |
| 3 dB | 99.5% | 51.0% / 0.469 | 31.5% [25.5, 38.2] | 39.5% |
| 4 dB | 99.5% | 53.5% / 0.474 | 68.5% [61.8, 74.5] | 74.2% |
| 6 dB | 100.0% | 66.0% / 0.597 | 100.0% [98.1, 100.0] | 100.0% |
| 8 dB | 100.0% | 75.0% / 0.726 | 100.0% [98.1, 100.0] | 100.0% |
| 10 dB | 100.0% | 90.0% / 0.874 | 100.0% [98.1, 100.0] | 100.0% |

**Updated finding:** the stronger bit-level baseline recovers much earlier than the earlier word-level repetition baseline (31.5% vs 16.7% at 3 dB; 100% vs 33.3% at 6 dB). The hybrid still wins below ~3 dB where exact digital packet recovery is <7.5% while the exact header is 70–95% and semantic intent is 40–45%. Above ~4–6 dB, the bit-level digital packet is the better choice if **exact text** is required; the hybrid remains relevant for low-SNR graceful context/header delivery and overhead resilience. This is exactly the kind of negative/updated result the strict-ablation standard asks for.

### 9.4 Hybrid frame under joint RF impairments

**Code:** `src/hybrid_rf.py`; **Runner:** `experiments/run_hybrid_rf.py`; **Artifacts:** `hybrid_rf.md/.json`, `hybrid_rf.png`.

20 six-word phrases × 3 trials = 60 bursts/condition/SNR; tuned λ=2.0; preamble-estimated sigma. Impairments applied at complex frame-symbol level: Rapp PA IBO 2 dB, CFO ±0.015 cycles/symbol + random carrier phase + Wiener phase noise (0.006 rad/symbol), Rayleigh/Rician K=8 block fading, 1-word −15 dB burst deep fade, AWGN. Receiver: two-stage preamble sync, preamble CFO grid/phase-only/oracle, LS gain/phase equalization, preamble sigma estimate.

| Condition (6 dB) | Intent | Phrase cos | Header exact | Sync |
|---|---:|---:|---:|---:|
| AWGN | 70.0% | 0.622 | 100.0% | 100.0% |
| Phase noise only | 63.3% | 0.665 | 100.0% | 100.0% |
| Rayleigh block | 56.7% | 0.494 | 80.0% | 93.3% |
| Rician K=8 block | 63.3% | 0.544 | 96.7% | 100.0% |
| PA Rapp IBO 2 dB | 48.3% | 0.581 | 100.0% | 100.0% |
| Burst deep fade −15 dB | 58.3% | 0.586 | 100.0% | 100.0% |
| Joint (phase noise + Rayleigh + PA + burst), **no CFO** | 45.0% | 0.445 | 71.7% | 91.7% |
| Joint all impairments + **blind CFO grid** | 28.3% | 0.206 | 33.3% | 83.3% |
| Joint all impairments + **oracle true CFO** | 48.3% | 0.441 | 71.7% | 83.3% |

At 10 dB: AWGN intent 88.3% / phrase cos 0.900 / header 100%; joint no-CFO 71.7% / 0.689 / 96.7%; joint blind-CFO 36.7% / 0.274 / 50.0%; joint oracle-CFO 70.0% / 0.607 / 95.0%.

**Diagnosis:** phase/fading/PA/burst are handled with substantial degradation; the dominant failure is **blind CFO acquisition**. Over a 152-symbol coherent frame at 0–6 dB baseband SNR, a 32-symbol preamble cannot estimate CFO tightly enough (periodogram CRB leaves ~0.002 cycles/symbol residual, causing ~1.7 rad phase drift across the frame). The oracle-CFO upper bound recovers header from 33.3% to 71.7% at 6 dB, confirming the diagnosis. Fix path: longer/higher-energy preamble, interleaved pilots every ~8–16 symbols, or differential/noncoherent header/payload. Audio loopback succeeds because post-matched-filter effective symbol SNR is much higher than baseband 0–6 dB (important: waveform RMS SNR is not the same as the baseband word-SNR convention).

Sigma comparison at 6 dB on joint conditions:

| Joint condition | σ source | Header exact | Intent | Phrase cos |
|---|---|---:|---:|---:|
| joint_no_cfo | preamble est | 76.7% | 45.0% | 0.455 |
| joint_no_cfo | oracle | 85.0% | 53.3% | 0.489 |
| joint_with_cfo_oracle | preamble est | 75.0% | 51.7% | 0.364 |
| joint_with_cfo_oracle | oracle | 78.3% | 55.0% | 0.505 |

Adversarial 6-word polarity under RF at 6 dB: AWGN 0.67% antonym flip / 71.6% critical reversal; joint no-CFO 0.00% / 85.1%; joint oracle-CFO 4.67% / 79.4%.

### 9.5 Two-stage acoustic sync confirmation

**Runner:** `experiments/run_audio_sync.py`; **Artifacts:** `audio_sync.json`; updated defaults in `src/audio_modem.py` and `rx_audio.py`.

- Legacy audio receiver selected the best timing/phase/CFO candidate first, which inflated the null distribution: with single threshold 0.30, **noise-only false alarm was 100% over 300 audio frames**, not 4–6% (the earlier 4–6% number was for a fixed timing symbol-level detector, not the full timing/CFO search).
- Harden: two-stage confirmation requires full preamble correlation ≥ **0.60** and **both** preamble halves ≥ **0.50** after equalization. Results over 300 noise-only frames at waveform SNR 6 dB: legacy 100% false alarm → **0/300 (0.0%)**; signal detection **100%** at waveform SNR 6, 0, −6 dB and **80%** at −12 dB.
- `run_sprint4.py` and `rx_audio.py` now use the two-stage defaults; loopback results remain 100% sync on clean/CFO/noisy tests.

### 9.6 Non-finite/updated caveats from the follow-up

- **Calibration safety tradeoff:** tuned λ=2.0 improves semantic/polarity-preservation but raises direct antonym flips at 6 dB (2.04%→3.40%); select λ with an explicit safety constraint if polarity flips are unacceptable.
- **Hybrid + guard bits complexity:** the header now consumes 16 payload bits + CRC4 =20 info bits in the same 96 QPSK header symbols; header exact at 0 dB dropped modestly (old 16-bit info: 72.3% → new 20-bit info: 68.0% in header-sync sweep; 2 dB 93.0% vs 93.7%; 3 dB 99.7% vs 99.3%; 6 dB 100%). This is a reasonable trade for carrying 4 polarity guard bits.
- **Audio SNR interpretation:** WAV `--simulate-snr-db` is RMS SNR of the real waveform; RRC/matched filtering and gain normalization make effective symbol SNR much higher than the nominal baseband SNR. Do not compare audio 6 dB directly to Sprint-1 baseband 6 dB.
- **Signal-level CFO at baseband is not solved by the current 32-symbol preamble**; the follow-up quantifies it and prescribes interleaved pilots/longer preamble/differential coding. Audio loopback CFO 5 Hz works because its effective symbol SNR is high.
- **No physical hardware** remains untested; all RF/audio results are software loopbacks.
- **Stress set remains synthetic**; guard bits use curated polarity flags; NLI/LLM guard would be the next step for unrestricted human language.


---

## 10. Deep-dive on the biggest wins

### 10.1 PAPR / PA Pareto frontier

**Runner:** `experiments/explore_papr_frontier.py`; **Artifacts:** `papr_frontier.md/.json`, `papr_frontier.png`.

Swept 8 PAPR weights from 0 to 100k on the base S7_antonym codebook (3 trials × 30 phrases at 6 dB, paired noise), plus 3 weights on the augmented codebook:

| Weight | Mean/p95/max PAPR | Antonym mean/min | Min NN | Non-antonym top-6 cos | AWGN 6 dB | Rapp IBO2 | Rapp IBO0 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | 3.08/4.91/5.85 | 132.1°/116.1° | 13.6° | 0.595 | 65.6% | 57.8% | 50.0% |
| 5k | 1.39/2.39/4.23 | 131.5°/115.5° | 12.9° | 0.562 | 65.6% | 54.4% | 46.7% |
| 10k | 0.90/1.70/3.09 | 131.3°/115.3° | 12.7° | 0.535 | 68.9% | 60.0% | 53.3% |
| 20k | 0.54/1.11/2.07 | 131.6°/115.9° | 11.9° | 0.506 | 65.6% | 62.2% | 56.7% |
| 50k | 0.28/0.58/1.39 | 132.2°/116.7° | 10.7° | 0.481 | 70.0% | 61.1% | 53.3% |
| 100k | 0.19/0.38/0.75 | 132.2°/116.4° | 10.1° | 0.466 | 66.7% | 56.7% | 55.6% |

- The geometric win is monotonic and clean: PAPR drops 3.08 → 0.19 dB while antonym mean/min stay intact, at the cost of non-antonym top-6 cosine (0.595 → 0.466) and min NN (13.6° → 10.1°).
- PA intent differences at fixed 6 dB are non-monotonic and mostly within sampling noise; the robust engineering benefit is PA headroom / lower peak-to-average, not a guaranteed extra 5 pp at every SNR.
- The **augmented codebook** behaves similarly: PAPR **3.04 → 0.70 dB** at w=10k while all-pair mean remains 147.3° and compound-pair min remains 143.3°; w=50k reaches 0.20 dB but min NN drops 16.7° → 12.1°. Keep **w=10k** as the default knee; w=20k is the more aggressive option if the PA is very tight.

### 10.2 OOV guardrail generalization benchmark

**Runner:** `experiments/explore_oov_guard.py`; **Artifacts:** `oov_guard_generalization.md/.json`, `.png`.

Built two OOV sets not drawn from the curated `OOV_INFO` stress list:
- **Prefix-negation OOV:** 27 generated words (`un-/non-/in-/im-/dis-/anti-` + base polarity word, plus `-less` forms; wordfreq ≥1.5). Expected polarity = flipped stem polarity.
- **GloVe synonym OOV:** 120 common English OOV words (60 positive/60 negative) whose nearest base polarity seed has cosine ≥0.62. Expected polarity = seed polarity.

| Set | Snapper | Polarity match | Opposite | Mean cos to snap | Changed vs no-guard |
|---|---|---:|---:|---:|---:|
| Prefix | base no-guard | 3.7% | 25.9% | 0.627 | 0% |
| Prefix | base guard | **92.6%** | **0.0%** | 0.335 | 96.3% |
| Prefix | aug no-guard | 40.7% | 14.8% | 0.482 | 40.7% |
| Prefix | aug guard | **92.6%** | **0.0%** | 0.321 | 96.3% |
| Synonym | base no-guard | 53.3% | 0.0% | 0.737 | 0% |
| Synonym | base guard | 54.2% | 0.0% | 0.737 | 0.8% |

**Findings:**
- The morphological guardrail generalizes: opposite-polarity snaps on unseen prefix negations drop to **0%**, and polarity match rises **3.7% → 92.6%**.
- New negative tradeoff: guarded prefix snapping sacrifices semantic embedding cosine (**0.627 → 0.335**) because the prefix branch prefers curated antonyms of the stem over embedding-nearest same-polarity candidates. This should be improved with a better OOV polarity/word-sense classifier.
- On arbitrary OOV synonyms, the conservative guardrail barely changes snaps (0.8%) because polarity inference cannot label unknown words not covered by prefix/lexicon; mismatch is mostly neutral snaps (opposite rate is already 0%). General unrestricted English needs an NLI/context polarity classifier, not just morphology.

### 10.3 Hybrid polarity-guard design beyond presence flags

**Runner:** `experiments/explore_hybrid_guard.py`; **Artifacts:** `hybrid_guard_deep.md/.json`.

At 6 dB/10 dB on all 180 stress phrases (augmented vocabulary, beam 16, oracle guard bits from intended tokens), compared presence4 vs scope/checksum variants:

| Guard design | 6 dB polarity rev. | 6 dB negation drop | 10 dB polarity rev. | 10 dB negation drop | 10 dB presence-match-but-reversal |
|---|---:|---:|---:|---:|---:|
| presence4 (current) | 62.7% | 52.9% | 40.9% | 13.7% | 40.1% |
| pres3 + scope1 | 62.7% | 51.0% | 40.6% | 13.7% | 39.9% |
| checksum4 (order-sensitive mod16) | 62.7% | 64.7% | 41.5% | 37.3% | 38.6% |
| presence4 + scope5 (hypothetical 5 bits) | 62.7% | 52.9% | 40.6% | 13.7% | 40.1% |
| checksum5 (mod32) | 62.4% | 64.7% | 41.2% | 37.3% | 38.6% |

**Key negative result:** phrase-level presence flags saturate early. Even when decoded presence4 flags match the intended flags, **60.5% at 6 dB / 40.1% at 10 dB still have critical polarity reversal** — these are scope/order/per-slot errors that a few phrase-level guard bits cannot resolve. Scope and checksum bits do not improve reversal and can hurt negation preservation. The next step needs **per-slot polarity anchors**, a stronger LM/polarity classifier, or joint source-channel polarity coding; more header flag bits alone are not the answer. Beam ablation (paired noise, first 90 phrases) at 6 dB: beam 8/16/32 reversal 61.9/58.0/59.1% — beam width helps modestly but does not fix the structural ceiling.

### 10.4 Larger acoustic WAV loopback benchmark

**Runner:** `experiments/explore_audio_large.py`; **Artifacts:** `audio_large.md/.json`, `audio_large.png`.

20 six-word phrases × 2 trials (40 bursts/SNR point), PCM16 WAV quantization, two-stage sync `.60/.50`:

| Condition | N | Sync | Sync+header | Intent | Phrase cos | Exact slot | CFO MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| waveform SNR 20 dB | 40 | 100% | 100% | 95.0% | 1.000 | 100.0% | 0.00 Hz |
| 12 dB | 40 | 100% | 100% | 87.5% | 0.971 | 88.8% | 0.08 Hz |
| 6 dB | 40 | 100% | 100% | 95.0% | 0.880 | 74.2% | 0.18 Hz |
| 0 dB | 40 | 100% | 87.5% | 77.5% | 0.654 | 41.2% | 0.70 Hz |
| −6 dB | 40 | 100% | 30.0% | 22.5% | 0.115 | 6.2% | 5.99 Hz |
| CFO ±5/±10 Hz at 12 dB | 20 each | 100% | 100% | 90–95% | 0.960–0.992 | 85.8–96.7% | 0.04–0.09 Hz |

The acoustic win holds over a larger phrase set and ±10 Hz oscillator offsets: 100% sync/header down to waveform SNR 0 dB (87.5% header at 0 dB), graceful semantic degradation at 6 dB (phrase cosine 0.88, exact 74%), and accurate CFO estimation. Note again waveform RMS SNR is not the baseband nominal SNR convention (matched filtering/processing gain makes effective symbol SNR much higher).

---

## 11. Bottom-line update after deep-dives

The biggest wins hold up: **PAPR regularization (~0.9 dB at w=10k)**, **morphological OOV polarity guardrail (0% opposite snaps on generated prefix negations)**, **two-stage acoustic sync (0 false alarms)**, and the **WAV acoustic modem (100% header down to waveform 0 dB, ±10 Hz CFO)**. The key limits are now sharper: guardrail semantic fidelity on prefix words, phrase-level guard bits cannot solve slot/scope polarity errors, and baseband CFO acquisition needs interleaved pilots/longer preamble. Recommended next build: improve prefix snapping with same-polarity embedding-nearest selection + context/NLI polarity classifier, and add per-slot polarity parity/anchor bits or polarity-aware beam constraints rather than more phrase-level flags.

---

## 12. Application brainstorm and validity experiments

**Runner:** `experiments/explore_application_validity.py`  
**Artifacts:** `experiments/phase2_artifacts/application_validity.md/.json` and three PNGs.  
These experiments test whether component gains survive application-level stress. All acoustic channels are synthetic/software-loopback (no speaker/mic hardware); room reverberation uses a synthetic diffuse-tail RIR, not a measured room impulse response.

### 12.1 Candidate applications and current validity verdicts

| Application | Finding leveraged | Validity evidence | Verdict / boundary |
|---|---|---|---|
| **Low-SNR emergency dispatch beacon** (exact node/sector/status header + semantic situation phrase) | Hybrid split-brain frame, guard bits, augmented vocabulary | New dispatch test (360 bursts/SNR, 180 stress phrases × 2): action header exact **68.1% at 0 dB, 98.3% at 3 dB, 100% at 6–10 dB**; action-header false-accept given CRC **1.61% at 0 dB, 0% ≥3 dB**. But autonomous semantic safety is weak: safe+actionable only **7.8% / 17.2% / 34.4% / 58.3%** at 0/3/6/10 dB; hazard miss **26.5% / 32.3% / 20.0% / 13.5%** | **Valid as a header/location beacon and human-in-the-loop triage cue; not valid as an autonomous safety-critical semantic command channel.** Needs stronger CRC, ARQ/retry, or per-slot polarity anchors. |
| **Air-gapped acoustic provisioning / telemetry / offline pairing** (speaker → microphone) | Acoustic modem, two-stage sync, preamble equalization | New acoustic test (40 bursts/condition, PCM16 loopback): telephone band 300–3400 Hz **100% sync+header, phrase cos 1.000**; 6 dB pink noise **100%, 0.934**; T60 0.15 s / DRR −6 dB **92.5% header, 0.820**; T60 0.30 s / DRR −6 dB **97.5%, 0.756**; combined room+telephone+pink6 **95.0% header, 0.664**. Strong reverb (T60 0.30 s, DRR 0 dB): header **50%**, false accept **2.50%**, phrase cos 0.500. Clock drift ±0.10% okay (0.997); +0.30% header 100% but phrase cos 0.584; +0.50% phrase cos 0.158 | **Valid for quiet/line-of-sight or telephone-band air-gap links with mild reverb and ≤0.1% clock mismatch.** Not valid for strongly reverberant rooms or large clock mismatch without timing-drift tracking/equalization. |
| **Low-power / PA-constrained IoT semantic telemetry** | `papr_10k` PAPR regularization | New passband test (60 frames/codebook, RRC 500 baud/1.5 kHz carrier): word PAPR 3.08→0.90 dB, payload-symbol PAPR 4.59→1.74 dB, **RRC passband waveform PAPR 8.55→6.86 dB (−1.69 dB)**; PA EVM at IBO 2 dB −16.2→−17.0 dB; IBO needed for EVM ≤ −25 dB drops 6.0→5.0 dB. `papr_50k` gives no extra waveform/PA gain (6.80 dB, EVM −17.1 dB) | **Partially validated / practical win:** `papr_10k` buys ~1.7 dB waveform PAPR and ~0.5–1 dB PA backoff headroom. Do not claim the full 2.2 dB symbol PAPR gain reaches the antenna. Real PA hardware not tested. |
| **Safety-critical human-input preprocessor** (negation/OOV guard for emergency or industrial text) | OOVSnapper polarity guardrail + atomic negation compounds | Existing evidence: unseen prefix-negation OOV opposite snaps **25.9%→0%**, polarity match 3.7%→92.6%; atomic compounds reduce 6 dB stress-set negation drop 81.4%→66.7%. New note: prefix snapping sacrifices GloVe cosine (0.627→0.335), and arbitrary OOV synonyms are mostly neutral/uncaught | **Valid as an ingest guardrail with operator review for known morphology; not a general NLI safety filter.** Unrestricted English needs a context/polarity classifier. |
| **Offline/edge semantic decoder** | Fast exact-likelihood lattice beam | Existing benchmark: sub-ms decode, 1.51× over reference, 30/30 exact match, ~18 MB working set dominated by 16 MB bigram LM | **Valid for CPU edge devices**; not validated on MCU/quantized neural LM or real low-power hardware. |
| **Adaptive hybrid/digital mode switch** | Hybrid low-SNR crossover + Polar+CRC8 baseline | Derived from Sections 3.3 and 9.3: hybrid wins below ~3 dB; bit-level Polar exact packet reaches 100% by 6 dB and is preferable when exact text is required | **Plausible receiver policy** using SNR/sync/CRC confidence; not separately benchmarked as a switching controller yet. |

### 12.2 Acoustic validity detail and receiver timing bug found

During the room-channel validity test, a real receiver bug surfaced: `demodulate_passband()` searched course normalized preamble correlation over all lags without requiring space for the full frame after the candidate start. With synthetic reverb, a late tail/noise lag could win, after which stage-2 fine recovery could not recover the burst (sync collapsed to 0–2.5%). Adding pink noise accidentally hid the bug by lowering the late-lag correlation. Fix: restrict coarse lags to `lag + n_symbols <= seq.size`, and require room for the full frame in stage-2 offsets. The fix is in `src/audio_modem.py`, with regression test `test_audio_demod_coarse_timing_rejects_late_tail_lag`.

| Acoustic condition (40 bursts each) | Sync | Sync + header exact | False accept | Phrase cos (accepted) | Exact slot (accepted) |
|---|---:|---:|---:|---:|---:|
| clean PCM16 | 100% | 100% | 0% | 1.000 | 100.0% |
| AWGN 6 dB waveform | 100% | 100% | 0% | 0.882 | 71.2% |
| pink/ambient 6 dB | 100% | 100% | 0% | 0.934 | 80.0% |
| telephone band 300–3400 Hz | 100% | 100% | 0% | 1.000 | 100.0% |
| telephone + AWGN 6 dB | 100% | 97.5% | 0% | 0.936 | 83.8% |
| reverb T60 0.15 s, DRR −6 dB | 100% | 92.5% | 0% | 0.820 | 59.5% |
| reverb T60 0.30 s, DRR −6 dB | 100% | 97.5% | 0% | 0.756 | 49.1% |
| reverb T60 0.30 s, DRR 0 dB | 100% | 50.0% | 2.50% | 0.500 | 23.3% |
| clock drift +0.10% | 100% | 100% | 0% | 0.997 | 98.3% |
| clock drift +0.30% | 100% | 100% | 0% | 0.584 | 18.3% |
| clock drift +0.50% | 100% | 100% | 0% | 0.158 | 0.0% |
| combined room T60 0.15 s + telephone + pink 6 dB | 100% | 95.0% | 0% | 0.664 | 43.4% |

The header remains remarkably robust to clock drift (Hadamard/QPSK coding gain), but the uncoded semantic lattice degrades once timing drifts more than ~0.1% across the frame. Combined room/telephone/pink noise is still usable for header + coarse semantics; strong reverb requires channel equalization/RAKE-like processing.

### 12.3 PAPR waveform validity detail

| Codebook | Word PAPR (dB) | Payload-symbol PAPR (dB) | RRC passband waveform PAPR (dB) | EVM @ IBO 2 dB | EVM @ IBO 4 dB | IBO for EVM ≤ −25 dB |
|---|---:|---:|---:|---:|---:|---:|
| `s7_antonym` | 3.08 | 4.59 | 8.55 | −16.2 dB | −20.6 dB | 6.0 dB |
| `s7_papr_10k` | 0.90 | 1.74 | 6.86 | −17.0 dB | −21.9 dB | 5.0 dB |
| `s7_papr_50k` | 0.28 | 0.55 | 6.80 | −17.1 dB | −22.0 dB | 5.0 dB |

The symbol-level 2.2 dB improvement attenuates to **1.69 dB at the pulse-shaped passband waveform** because RRC pulse shaping and constant-modulus preamble/header establish a ~6.8 dB real-passband floor. `papr_10k` captures essentially all of the available waveform/PA benefit; `papr_50k` is not worth its tighter NN geometry for this waveform. Out-of-band power at IBO 2 dB was roughly unchanged (−20.9 dB for all three) under this memoryless real PA model.

### 12.4 Emergency dispatch validity detail

360 bursts per SNR = 180 stress phrases × 2 trials, augmented vocabulary, 20-bit header (12 action bits + 4 guard bits + CRC4), guard-bit rescoring. “Action header exact” requires CRC pass and exact node/sector/status; false action = CRC pass but wrong action bits. Semantic rates condition on an accepted action header.

| SNR | Action header exact | False action given CRC | Intent (accepted) | Hazard miss | False-safe rate | Negation drop | Safe+actionable (all bursts) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 dB | 68.1% | 1.61% | 27.2% | 26.5% | 9.4% | 55.3% | 7.8% |
| 3 dB | 98.3% | 0.00% | 34.6% | 32.3% | 10.8% | 63.2% | 17.2% |
| 6 dB | 100.0% | 0.00% | 46.2% | 20.0% | 7.1% | 54.4% | 34.4% |
| 10 dB | 100.0% | 0.00% | 61.3% | 13.5% | 2.4% | 19.3% | 58.3% |

Definitions: hazard miss = intended phrase contains a negative/hazard token but decoded phrase contains none; false-safe = a hazard miss whose decoded phrase contains a positive token; safe+actionable requires accepted action header + correct intent (non-GENERAL phrases) + no hazard miss + no negation drop + phrase cosine ≥ 0.50. The 4-bit CRC leaves ~1.6% wrong-action accepts among CRC-passing headers at 0 dB, which is too high for unattended dispatch. The honest application conclusion: the hybrid frame is a strong **header beacon** at 0–3 dB, but safety-critical semantic content still needs human review/ARQ or per-slot polarity protection.

### 12.5 Caveats for the application-validity study
- Acoustic room RIR is synthetic (direct path + exponentially decaying diffuse tail), not measured; 40 bursts/condition; no speaker/mic, acoustic echo cancellation, AGC, or hardware clock.
- PAPR/PA uses a memoryless real passband Rapp model with p=3; no measured PA, filter, or thermal/memory effects.
- Dispatch experiment uses the synthetic 180-phrase stress set and curated polarity/hazard lexicon; 360 bursts/SNR = 2 trials; confidence intervals are several percentage points. Generalization to real messages needs a natural-language corpus and NLI/context polarity labels.
- Application list is a brainstorm, not a claim of product readiness; most hardware-dependent paths remain untested.

