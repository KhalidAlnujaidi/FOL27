# FOL27 Phase-2 Applied R&D — Handover

**Status:** Sprints 1–4, follow-up hardening, deep-dives, and application-validity experiments are complete, reported, and pushed to the public repo.
**Repo:** https://github.com/KhalidAlnujaidi/FOL27/tree/main/applied-rnd
**Latest pushed commit:** `4863b4f` — “Add application-validity experiments and fix acoustic timing lag bug”
**Local workspace:** `/Users/khalid/Desktop/repos/FOL27` (this directory is **not** a git repository; the public `applied-rnd/` archive is the versioned copy)
**Environment:** CPU-only, NumPy/SciPy/matplotlib/pytest. No PyTorch/Transformers, no SDR, no speaker or microphone. Acoustic results are PCM16 WAV software loopback; RF results are software symbol-level channels.

**Secrets note:** `.env` is gitignored and must never be committed. No API keys are in the pushed archive.

---

## 1. What exists and where

| Path | Contents |
|---|---|
| `experiments/phase2_report.md` | Full 12-section report: sprints, follow-ups, deep-dives, application validity |
| `experiments/PLAN.md` | Initial execution plan |
| `experiments/run_sprint1.py` … `run_sprint4.py` | Core Phase-2 runners |
| `experiments/run_integration.py`, `run_calibration.py`, `run_bit_baseline.py`, `run_hybrid_rf.py`, `run_audio_sync.py` | Follow-up runners |
| `experiments/explore_papr_frontier.py`, `explore_oov_guard.py`, `explore_hybrid_guard.py`, `explore_audio_large.py` | Deep-dive runners |
| `experiments/explore_application_validity.py` | Application-validity experiments (acoustic room stress, passband PAPR/PA, dispatch safety) |
| `experiments/phase2_artifacts/` | JSON/Markdown tables, plots, trained codebooks, WAV loopback files |
| `src/impairments.py`, `constellation_hardening.py`, `phase2_vocab_aug.py`, `phase2_ood.py`, `hybrid_frame.py`, `hybrid_rf.py`, `fast_decoder.py`, `audio_modem.py`, `audio_assets.py`, `polarity_guard.py`, `polar_code.py` | Applied implementation modules |
| `tx_audio.py`, `rx_audio.py` | Standalone acoustic TX/RX CLIs |
| `tests/test_phase2_applied.py` | Regression/smoke tests for applied modules |
| `paper_letters_revised/main.pdf` | Letters paper PDF |
| `HANDOFF.md` | This handover file |

Pushed archive layout:
- https://github.com/KhalidAlnujaidi/FOL27/tree/main/applied-rnd
- Full report: `applied-rnd/experiments/phase2_report.md`
- Application validity: `applied-rnd/experiments/phase2_artifacts/application_validity.md`
- Reproduce command list: Section 7 of `phase2_report.md`; includes `explore_application_validity.py`.

---

## 2. Key findings, numbers, and caveats

### Constellation hardening / PAPR
- Base `S7_antonym`: mean word PAPR **3.08 dB**, antonym mean **131.1°**, min NN **13.7°**.
- `s7_papr_10k`: word PAPR **0.90 dB**, antonym mean **131.3°**, min NN **12.7°**.
- `s7_papr_50k`: word PAPR **0.28 dB**, min NN **10.7°** — too aggressive for fidelity.
- Passband waveform validity (`explore_application_validity.py`): RRC passband PAPR **8.55 → 6.86 → 6.80 dB**; payload-symbol PAPR **4.59 → 1.74 → 0.55 dB**; PA EVM at IBO 2 dB **−16.2 → −17.0 → −17.1 dB**; IBO for EVM ≤ −25 dB **6 → 5 → 5 dB**.
- Interpretation: symbol-level 2.2 dB gain becomes **1.69 dB at the waveform**; `papr_10k` captures practical PA benefit; `papr_50k` adds no waveform/PA gain. PA differences in earlier semantic tests were noisy; claim waveform PAPR/backoff headroom, not guaranteed intent gain.
- Countermeasure warning: CP³ phase-invariant decoding collapses antipodal separation 131° → ~49° and reintroduces antonym collision risk.

### Compositional fragility / OOV
- Augmented 2,000-word vocab adds 24 fused tokens (`not_safe`, `no_fire`, `not_failing`, `no_injuries`, `power_down`, …), 120 antonym pairs; compound min separation **143.9°**.
- Stress set: 180 deterministic phrases; 94 with OOV; 51 with multi-word negation; 32 each MEDICAL/NAVIGATION/SUPPLY/POWER_COMMS/HAZARD + 20 GENERAL.
- 6 dB stress: base guard intent 45.9%, phrase cos 0.588, negation drop 81.4%, critical reversal 75.0%; augmented guard 47.2% / 0.596 / 66.7% / 64.4%.
- OOV guardrail: generated prefix-negation OOV opposite snaps **25.9% → 0%**, polarity match **3.7% → 92.6%**, but GloVe cosine to snap drops **0.627 → 0.335**. Unrestricted OOV synonyms are mostly neutral/uncaught; needs same-polarity nearest selection + context/NLI classifier.

### Hybrid split-brain frame
- 152 complex symbols / energy 38: 32 ZC preamble + 96 header QPSK + 24 semantic payload.
- Header: 16 payload bits (6 node + 5 sector + 1 status + 4 guard bits) + CRC4 = 20 info bits, Hadamard length-64 blocks (7,7,6), 192 coded bits / 96 QPSK symbols.
- Header exact: **68.0% at 0 dB, 99.7% at 3 dB, 100% ≥6 dB**.
- Hybrid vs bit-level Polar N=256 K=74 + CRC8 SCL list=8 (same 152-symbol/energy budget, no header):
  - Hybrid wins below ~3 dB: at 0 dB header 70.5%, intent 40.5%, phrase cos 0.328 vs Polar exact packet 0.5%.
  - Polar reaches 31.5% at 3 dB, 68.5% at 4 dB, 100% at 6 dB — above ~4–6 dB Polar is better when exact text is required.
- Guard bits + polarity rescoring: 6 dB stress polarity reversal **60.9% → 56.7%**, negation drop **52.9% → 45.1%**, phrase cos 0.590 → 0.597.
- Structural ceiling: even with matching presence flags, **60.5% at 6 dB / 40.1% at 10 dB** still have critical polarity reversal; scope/checksum flags do not fix it. Need per-slot polarity anchors/parity or stronger polarity-aware decoding.

### Fast decoder / acoustic modem
- Fast vectorized exact-likelihood lattice beam: **0.558 → 0.369 ms/phrase**, 30/30 exact match with slow beam; ~18 MB working set dominated by 16 MB bigram LM.
- Acoustic WAV loopback (8 kHz, 500 baud, 1.5 kHz carrier, RRC 0.35, PCM16): clean and 5 Hz CFO 100% exact; larger 20-phrase benchmark: 100% sync/header at 20/12/6/0 dB waveform SNR (87.5% header at 0 dB), phrase cos 1.000/0.971/0.880/0.654/0.115 at 20/12/6/0/−6 dB. Waveform RMS SNR is **not** baseband nominal SNR.
- Two-stage sync (full ≥0.60 + both halves ≥0.50) drops noise-only false alarms **100% → 0/300**, 100% detection down to −6 dB waveform SNR.

### Follow-up joint RF
- Blind CFO from 32-symbol preamble is the dominant failure under joint impairments: at 6 dB header **33.3%** with blind CFO grid vs **71.7%** oracle-CFO / phase-only.
- Preamble-estimated sigma is close to oracle; blind moment estimator is worse.
- Audio receiver bug found during application validity: coarse timing search could pick a late reverb-tail lag without leaving room for the full frame. Fixed in `src/audio_modem.py`; regression test `test_audio_demod_coarse_timing_rejects_late_tail_lag` added. Before fix reverb sync collapsed to 0–2.5%.

### Application-validity results (`explore_application_validity.py`)
- **Acoustic room stress (40 bursts/condition, synthetic RIR):** telephone band 300–3400 Hz 100% sync+header, phrase cos 1.000; pink noise 6 dB 100%, 0.934; reverb T60 0.15 s / DRR −6 dB 92.5% header, cos 0.820; T60 0.30 s / DRR −6 dB 97.5%, 0.756; strong reverb T60 0.30 s / DRR 0 dB 50% header, false accept 2.5%, cos 0.500; clock drift +0.10% cos 0.997, +0.30% header 100% but cos 0.584, +0.50% cos 0.158; combined room+telephone+pink6 95% header, cos 0.664.
- **Emergency dispatch (360 bursts/SNR, 180 stress phrases × 2, augmented + guard bits):**
  - Action header exact: **68.1% / 98.3% / 100% / 100%** at 0/3/6/10 dB.
  - False action given CRC: **1.61% / 0% / 0% / 0%**.
  - Intent given accepted action header: 27.2% / 34.6% / 46.2% / 61.3%.
  - Hazard miss: 26.5% / 32.3% / 20.0% / 13.5%.
  - False-safe rate: 9.4% / 10.8% / 7.1% / 2.4%.
  - Negation drop: 55.3% / 63.2% / 54.4% / 19.3%.
  - Safe+actionable (all bursts): **7.8% / 17.2% / 34.4% / 58.3%**.
- Interpretation: hybrid is a strong **exact header/location beacon** at 0–3 dB, but autonomous safety-critical semantic delivery is not valid yet: hazard miss ~20% and negation drop ~54% at 6 dB; CRC4 leaves 1.6% wrong-action accepts at 0 dB.

### Caveats to preserve
- Synthetic 180-phrase stress set and trained n-gram LM (`FallbackNgramLM`), not natural human traffic or pretrained SLM.
- Small samples in some tables (30–60 bursts); dispatch 360 bursts/SNR; acoustic 40 bursts/condition.
- Synthetic diffuse-tail RIR, not measured room impulse; no speaker/mic/AGC/echo cancellation; no SDR/OTA.
- Polarity/hazard categories use curated lexicons, not NLI/context classifiers.
- PAPR/PA uses memoryless real passband Rapp model (p=3); no real PA/filter/thermal effects.
- Hybrid evaluation mostly base vocabulary in Sprint 3; integration/application use augmented vocab; calibration selected λ=2.0 on held-out but default scripts often use λ=0.5.

---

## 3. Brainstormed applications and validity verdicts

| Application | Idea | Current verdict |
|---|---|---|
| **Emergency SOS/location beacon** | Exact node/sector/status header + semantic phrase degrades gracefully | Valid as header/location beacon and human-in-loop triage; **not valid as autonomous safety-critical semantic command channel** |
| **Radio-over-radio acoustic relay** | Send frames through phone/walkie-talkie audio coupling; telephone band already works | Promising; untested against real voice codecs (μ-law/vocoder), AGC, squelch, clipping |
| **Air-gapped device provisioning** | Speaker→mic config/telemetry between isolated devices | Valid for quiet/line-of-sight/telephone band, mild reverb, ≤0.1% clock mismatch; needs timing-drift tracking/equalizer for harder rooms |
| **Low-power / PA-constrained IoT telemetry** | `papr_10k` reduces waveform peaks and PA backoff | Partially valid: ~1.69 dB waveform PAPR, ~1 dB PA backoff headroom; `papr_50k` not worth NN loss; real PA/battery model untested |
| **Field command intake guardrail** | OOV/negation preprocessor for emergency/industrial text | Valid as ingest guardrail with review for known morphology; not general NLI safety filter |
| **Offline/edge semantic decoder** | Fast exact-lattice beam on CPU | Valid on CPU edge from sub-ms benchmark; MCU/quantization untested |
| **Adaptive hybrid↔Polar link** | Use hybrid below ~3 dB, Polar+CRC8 above ~4–6 dB | Plausible policy; controller not yet benchmarked |
| **Multi-node emergency scenario** | 64-node beaconing/MAC with hybrid headers | Untested concept; collisions/capture/MAC scheduling needed |

---

## 4. Next experiments — details, hypotheses, success criteria

### Priority 1 — Emergency dispatch trust: confidence/abstention + CRC8
**Why:** biggest validity gap: action header is strong, safety semantics and CRC false accept are not. Reuse existing 180 stress set + 360 bursts/SNR.
**Methods:**
- Add receiver confidence features: header Hadamard correlation margin, CRC status, semantic beam score gap / posterior margin, hazard/critical-token ambiguity, guard-flag consistency.
- Sweep accept thresholds; plot risk–coverage: coverage (accepted fraction) vs hazard-miss, false-safe, false-action, intent accuracy. Define high-confidence abstention mode.
- Header redesign: 12 action bits (6 node + 5 sector + 1 status) + **CRC8** = 20 info bits, same 96 QPSK/3 Hadamard blocks; compare CRC8 vs current 12 action + 4 guard + CRC4. Optionally move guard bits into semantic side-info/stronger code.
- Simulate ARQ/retry: expected retries, time-to-safe-delivery, goodput per symbol/energy against Polar exact packet.
**Success criterion:** low-confidence abstention achieves `<1%` hazard miss at meaningful coverage, or quantify exact CRC/length tradeoff and show it is insufficient. Priority: run first; cheap.

### Priority 2 — Per-slot polarity anchors/parity
**Why:** phrase-level guard flags saturate; 60.5% reversal at 6 dB even when flags match. Need slot/scope protection.
**Methods:**
- Prototype per-critical-slot polarity anchor/parity embedded by codebook pairing, one extra semantic symbol, or interleaved header parity.
- Compare against polarity-aware beam constraints / constrained decoding.
- Evaluate on 180 stress phrases at 0–6 dB and single-slot deep-fade, measuring critical polarity reversal, hazard miss, negation drop, phrase cosine, exact slot recall.
**Success criterion:** material reduction in reversal/hazard-miss below current ~56% at 6 dB without collapsing phrase cosine or bypassing header budget.

### Priority 3 — Acoustic robustness upgrade + multi-frame provisioning
**Why:** current acoustic link works only mild reverb/≤0.1% drift; need real air-gap usefulness.
**Methods:**
- Add timing-drift/tracking loop: estimate residual timing/clock offset from preamble + mid-frame pilots or resample matched filter; test ±0.1–0.5% clock drift.
- Test voice-channel stress: μ-law/G.711 companding, AGC, soft clipping, telephone band, stronger synthetic RIR (T60 0.3–0.5 s, DRR 0 to −6 dB).
- Build simple multi-frame packet protocol: frame sequence number, CRC, ACK/retry; test 5–10 frame config/file transfer over noisy/room/phone channel.
**Success criterion:** semantics hold at ±0.5% clock drift and combined room/telephone stress, or define exact boundary; multi-frame transfer success demonstrates provisioning viability.
**Related:** radio-over-radio relay is a variant: add walkie-talkie/voice-codec simulation before real hardware.

### Priority 4 — Baseband CFO acquisition under joint RF
**Why:** dominant joint-RF failure: blind CFO 33% header vs oracle 72% at 6 dB.
**Methods:**
- Compare 64-symbol preamble, interleaved pilots every ~16 symbols, and differential/noncoherent header/payload coding under existing joint Rayleigh/Rician + PA + burst fade + CFO channel.
- Account for overhead/energy; measure header exact, intent, phrase cosine at 0–10 dB; compare to oracle-CFO upper bound.
**Success criterion:** close substantial fraction of blind-vs-oracle header gap within same 152-symbol/energy budget, or establish required pilot overhead.

### Priority 5 — Natural-language validity + adaptive mode controller
**Methods:**
- Build natural-language evaluation set from public-domain prose/command corpus + curated negation contrast pairs; compare OOV guard precision/recall/false polarity changes vs synthetic stress set.
- Prototype small context/polarity classifier or embedding-nearest same-polarity fallback for prefix OOVs; re-run `explore_oov_guard.py`.
- Implement adaptive hybrid/Polar switch based on pilot SNR/sync/CRC confidence; evaluate goodput, energy per delivered message, ARQ retries.
**Success criterion:** guard reduces reversed polarity without high false-positive rate on natural sentences; adaptive controller beats fixed mode on goodput across 0–10 dB.

### Priority 6 — Hardware validation (if available)
**Why:** largest credibility gap; no physical hardware currently attached.
- Acoustic: phone/laptop speaker→mic at 0.5–3 m, different gains/clocks/rooms; measure actual sync/header/semantic and repeat with μ-law/vocoder.
- RF: SDR cable loopback first, then OTA using `modulate_baseband()`/`demodulate_matched()` complex64 boundary; SDR driver attaches only at transport wrapper.
**Note:** needs physical SDR, speaker, microphone; document exact playback/record settings, sample rates, distances, and clocks.

### Priority 7 — Multi-node emergency beacons/MAC
- Simulate multiple nodes sharing channel with hybrid headers; test collision capture, scheduling, header detection probability, and throughput; evaluate beacon interval vs collision rate.
- Lower priority until single-link safety/abstention fixed.

---

## 5. Recommended next sprint order

1. **Confidence/abstention + CRC8 header tradeoff** (cheap, directly fixes safety gap).
2. **Per-slot polarity anchors/parity** (attacks structural reversal ceiling).
3. **Acoustic timing-drift tracking + multi-frame transfer** (turns demo into usable provisioning link).

Then:
4. Interleaved pilots / longer preamble for baseband CFO.
5. Natural-language OOV validation + adaptive hybrid/Polar controller.
6. Hardware/Ota validation when hardware available; multi-node MAC later.

---

## 6. Useful commands

From `/Users/khalid/Desktop/repos/FOL27`:

```bash
# Full test suite
.venv/bin/pytest -q

# Application validity
.venv/bin/python experiments/explore_application_validity.py

# Deep dives
.venv/bin/python experiments/explore_papr_frontier.py
.venv/bin/python experiments/explore_oov_guard.py
.venv/bin/python experiments/explore_hybrid_guard.py
.venv/bin/python experiments/explore_audio_large.py

# Follow-up hardening
.venv/bin/python experiments/run_integration.py
.venv/bin/python experiments/run_calibration.py
.venv/bin/python experiments/run_bit_baseline.py
.venv/bin/python experiments/run_hybrid_rf.py
.venv/bin/python experiments/run_audio_sync.py

# Acoustic CLI examples
.venv/bin/python tx_audio.py --message "generator failing check fuel battery now" \
  --node 5 --sector 12 --status 1 --out /tmp/audio.wav
.venv/bin/python rx_audio.py --wav /tmp/audio.wav
```

Artifacts land in `experiments/phase2_artifacts/`.

---

## 7. Working agreements / conventions

- Unit-energy codewords `||c_w||_2 = 1`, `Es=1`, per-real-dimension `sigma^2 = 1/(2*SNR_lin)`.
- Default LM beam `lambda=0.5`, beam=8, top-K=15 unless noted; held-out calibration found λ=2.0 better on semantic metrics but raises direct antonym flips, so monitor safety objective.
- Strict apples-to-apples energy/symbol budgets; report negative results and caveats plainly.
- Keep base and augmented S7 codebooks parallel; do not silently deploy CP³ on antipodal codebook.
- Preamble-residual sigma preferred over blind moment estimator.
- Never commit `.env`, API keys, `.venv`, caches/secrets; `.env` is gitignored.
- Public repo push target: `KhalidAlnujaidi/FOL27` (use `gh auth switch --user KhalidAlnujaidi` if active account is `khalid-beyod`; restore afterward). Pushed archive is `/tmp/FOL27-push` workflow or fresh clone; copy changed files into `applied-rnd/` preserving existing legacy FOL27 files.
