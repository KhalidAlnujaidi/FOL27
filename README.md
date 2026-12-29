# FOL27

[![Watch the explainer video (2:38)](docs/video/semantic-link-explainer.jpg)](https://cdn.jsdelivr.net/gh/KhalidAlnujaidi/FOL27@1fe0d23/docs/video/semantic-link-explainer.mp4)

**[Watch the explainer video (2:38)](https://cdn.jsdelivr.net/gh/KhalidAlnujaidi/FOL27@1fe0d23/docs/video/semantic-link-explainer.mp4)**: sending words over a weak radio link so that errors stay close in meaning, with a worked example, simulated results and limits. Full write-up: [Deferred Collapse: Semantic Constellations on the Hypersphere](https://khalidalnujaidi.github.io/essays/hyperspherical-constellations.html).

**FOL27** stands for the **Flower of Life** and the year **2027**: experiments in placing language on circles.

## Applied R&D — Deferred Collapse hardening

The Phase-2 applied R&D extension lives in [`applied-rnd/`](applied-rnd/): realistic channel impairments (CFO, Rayleigh/Rician fading, PA clipping, burst fades), PAPR-hardened constellations, OOV/negation guardrails, a hybrid split-brain burst frame (exact hard header + semantic payload), a bit-level Polar+CRC8 baseline, fast lattice decoding, and a PCM16 WAV acoustic modem loopback.

Highlights (details and caveats in [`applied-rnd/experiments/phase2_report.md`](applied-rnd/experiments/phase2_report.md)):

- **PAPR:** mean PAPR **3.08 → 0.90 dB** at weight 10k with antipodal margin preserved (~131°).
- **OOV guardrail:** opposite-polarity snaps on unseen prefix negations **25.9% → 0.0%**; atomic negation tokens cut stress-set negation drops **81.4% → 66.7%** at 6 dB.
- **Hybrid frame:** exact header **68% at 0 dB, 99.7% at 3 dB, 100% at ≥6 dB**; guard bits + polarity rescoring reduce 6 dB polarity reversal **60.9% → 56.7%**.
- **Stronger digital baseline:** bit-level Polar N=256 + CRC8 exact packet reaches **100% at 6 dB** (no header), while hybrid wins below ~3 dB via exact header + graceful semantics.
- **Acoustic WAV loopback:** 20 phrases × 2 trials, **100%** sync+header at waveform SNR 20/12/6 dB, **87.5%** at 0 dB, ±10 Hz CFO 100% header (CFO MAE <0.1 Hz); two-stage sync drops noise-only false alarms **100% → 0/300**.
- **Application validity:** acoustic air-gap works through telephone band and mild reverb (95% header in combined room/phone/noise), PAPR `10k` gives 1.69 dB passband waveform PAPR reduction and ~1 dB PA backoff, and emergency dispatch header is 98–100% exact at ≥3 dB; autonomous safety-critical semantics remain unreliable (hazard miss 20% at 6 dB). Full tables in `applied-rnd/experiments/phase2_artifacts/application_validity.md`.
- **Open limits:** baseband blind CFO from a 32-symbol preamble fails at 0–6 dB (needs interleaved pilots); phrase-level guard bits cannot catch slot/scope polarity errors (per-slot anchors needed); strong reverb/clock drift breaks acoustic semantics; no physical SDR/speaker/mic validation yet.

The starting point: put every English word at exactly equal spacing around one circle, then ask what that geometry can do. The first result is a text encoding that stores an angle instead of letters, and uses about half the space of ASCII for typical English.

**One-page summary:** [docs/ascii-vs-dictionary-circle.pdf](docs/ascii-vs-dictionary-circle.pdf)

## The circle

- **171,476 words**, the Oxford English Dictionary's count of words in current use, one every **0.0021°**.
- From far away it is a solid ring. Words only separate at about 1,500× zoom.
- `viz/index.html` is an interactive, zoomable version: drag to rotate, scroll to zoom, jump to any word.

## The Dictionary Circle encoder

Text is stored as positions on the circle. One 64-bit number holds **3 words**:

```
slot = (w1 * R + w2) * R + w3      R = 171,477 (171,476 words + 1 empty slot)
tick = slot * 3,658 + 1,829        3,658-tick guard zone, pointer in the middle
```

The first word lands exactly on its own angle on the circle, the second word divides that word's slice 171,477 ways, and the third divides again. The unused bits become a guard zone, so small angular drift still decodes correctly.

| Phrase | ASCII | 64-bit circle | 32-bit circle |
|---|---|---|---|
| circle of life | 14 B | 8 B (−43%) | 12 B (−14%) |
| deep learning geometry | 22 B | 8 B (−64%) | 12 B (−45%) |
| infinite information inside | 27 B | 8 B (−70%) | 12 B (−56%) |
| the king and queen ruled the kingdom | 36 B | 24 B (−33%) | 28 B (−22%) |
| meditate on infinity and binary circle compression | 50 B | 24 B (−52%) | 28 B (−44%) |

Why it scales: a word costs log₂(vocabulary) bits, about 17.4 bits here, whatever its length. Doubling the vocabulary adds 1 bit. ASCII spends about 43 bits on an average English word (4.4 letters plus a space).

Drift test: "circle of life" survives ±1,828 ticks. One tick further it decodes as "circle of **lifeblood**", the next word along the circle.

```
python encoder/dictionary_circle.py data/words.txt
```

No dependencies beyond standard Python. Output: `encoder/results.txt`.

## Step 2: the sphere

The same 171,476 words on a sphere, on a golden-angle (Fibonacci) spiral from pole to pole. Perfectly equal spacing is impossible on a sphere for this many points; the spiral comes within about 10% of perfect hexagonal packing.

| | Circle | Sphere |
|---|---|---|
| Spacing between neighbours | 0.0021° | 0.48° (227× more room) |
| Neighbours per word | 2 | about 6 |
| Bits per word | 17.4 ideal, 21.3 in the encoder | 20 (two 10-bit angles) |
| Words per 64-bit number | 3 | 3 |

**A second dimension doesn't store more.** The cost is set by how many slots you need to tell apart, not by the shape. What changes is the neighbourhood.

**Neighbours are Fibonacci numbers apart.** On the spiral, a word's nearest neighbours sit 233, 377, 610 or 987 words away alphabetically. "life" is surrounded by leverage (−377), linaria (+377), leones (−610), lipids (+610), leeching (−987) and lizard (+987). Alphabetical order on a sphere scatters related words, so drift of more than about 0.1–0.2° lands on an unrelated word.

**Placing words by meaning fixes that.** With 31 royal, family and everyday words on identical evenly spaced spots, an error lands on a word from the same group:

| Layout | Same group | Shared meaning features |
|---|---|---|
| Alphabetical | 35% | 0.45 |
| Random neighbour (chance) | 34% | |
| By meaning, evenly spaced | **69%** | **0.89** |
| By meaning, clustered (uneven spacing) | 90% | 1.22 |

Evenly spacing the meaning-based layout keeps the encoder's error margin the same everywhere, at the cost of some meaning.

**At full scale (171,476 words, clustered by meaning).** Meaning vectors come from GloVe (50 dimensions); 97,963 words have one. They are flattened with UMAP and wrapped onto the sphere with an equal-area projection. Words without a vector sit beside their root word (43,698, e.g. kinged → king) or, failing that, a word with the same spelling start (29,815).

| Where an error lands | Meaning similarity (GloVe cosine) | Among the word's 10 closest meanings |
|---|---|---|
| Alphabetical spiral | 0.075 | 0.0% |
| Random word | 0.065 | 0.01% |
| **By meaning** | **0.401** | **12.3%** |

Examples: king → prince, seven → eight, dog → dogs. The cost is uneven spacing: median 0.12°, with 10% of words closer than 0.04° and 10% farther than 0.28°, so the error margin now depends on the word.

**Evenly spaced by meaning.** `even_meaning.py` moves every word onto the 171,476 evenly spaced spiral spots while keeping neighbours together (recursive balanced bisection on an equal-area disk, then exact assignment in groups of 48). Every word gets the same 0.48° margin again, and the 64-bit encoder works unchanged: a word is stored as its slot number, with the codebook ordered by meaning instead of A–Z.

| Layout | Spacing (10%–90%) | Nearest word, meaning similarity | Errors after 0.35° drift, meaning similarity |
|---|---|---|---|
| A–Z spiral | 0.46–0.49° | 0.075 | 0.074 |
| By meaning, clustered | 0.03–0.18° | 0.401 | 0.383 |
| **By meaning, even** | **0.46–0.49°** | **0.368** | **0.368** |

Even spacing keeps 90% of the gain in meaning. A 0.35° drift is past every word's margin, so every word decodes wrongly, but in the even meaning layout the wrong word is about 5× closer in meaning than on the A–Z spiral. Around "computer": computing, computerlike, users, virtualism, hardware, networking.

```
pip install numpy scipy
python sphere/fibonacci_sphere.py     # spacing, bits per angle, neighbours, 2D drift
python sphere/semantic_sphere.py      # alphabetical vs meaning-based placement
# full-scale meaning layout: needs umap-learn scikit-learn and GloVe, see the script's header
python sphere/meaning_layout.py glove50.gz
python sphere/even_meaning.py glove50.gz     # spread evenly, score drift
```

`sphere/globe/index.html` is an interactive globe of all 171,476 words, switchable between the A–Z spiral and the clustered and even meaning layouts (serve the repo folder, e.g. `python -m http.server`, and open `/sphere/globe/`).

## Step 3: the Poincaré ball (hyperbolic space)

Hyperbolic space has exponentially more room with every step out from the centre, the shape of a tree. Two experiments.

**3a. A Poincaré codebook: common words in the middle, rare words at the edge.** Every word gets a code whose length depends on how common it is (a Huffman code from present-day word frequencies). Drawn in the Poincaré disk, a word's code is its path out from the centre and its ring is its code length: "the" is 4 bits, "king" 13, "kenosises" 27. The codebook never saw the test texts.

Bits per word on 2.1 million words from 18 public-domain books (same lowercase text for all):

| | Whole books | 12-word messages, each on its own |
|---|---|---|
| ASCII | 41.4 | 40.8 |
| Fixed slots (circle, sphere) | 18.8 | |
| gzip | 13.4 | 47.7 |
| **Poincaré codebook** | **11.2** | **11.2** |
| xz | 10.2 | 78.6 |
| bzip2 | 10.0 | 54.8 |

On whole books, bzip2 and xz edge ahead because they learn each book's repetition as they go. On short messages they have nothing to learn from and end up larger than ASCII, while the shared codebook stays at 11.2 bits per word: 5.7 words per 64 bits, against 3 for the fixed-slot encoder. All 2,136,080 words decode exactly. Shakespeare is the weak spot: 15–17% of its words are not in the list and fall back to spelling.

**3b. WordNet's hierarchy in five 2D geometries.** 34,766 noun concepts and 304,375 "is a kind of" pairs, trained with the same loss (Nickel & Kiela) in a flat plane, two spheres, the Poincaré disk and the hyperboloid (Lorentz) model of the same hyperbolic plane. Every geometry got the same learning-rate search; all gradients were checked numerically.

| 2D layout | Ancestor rank (lower is better) | Nearest word is related |
|---|---|---|
| Flat plane | 3,218 | **16.9%** |
| Sphere (radius 1) | 3,854 | 7.3% |
| Sphere (radius 3) | 3,690 | 2.5% |
| Poincaré disk | 344 | 0.9% |
| **Hyperbolic (Lorentz)** | **263** | 1.6% |
| Random | 17,382 | 0.1% |

- **Hyperbolic space keeps the hierarchy about 12× better** than flat or spherical space, and orders concepts by generality: entity 0.45 units from the centre, animal 2.8, mammal 5.2, dog 7.6, poodle 12.6.
- **The flat plane puts related words next to each other far more often.** In hyperbolic space "is a kind of" runs outward; near the edge there is so much room that words side by side are mostly unrelated. So for "where does an error land", hyperbolic geometry is the wrong tool.
- **The Poincaré disk hits a precision wall:** 67% of concepts end up pinned at its edge, the 64-bit limit about 12 hyperbolic units out. The Lorentz model stores the same geometry without that limit.
- All five are weak in absolute terms (best MAP 0.04): 2D is far too small for 34,766 concepts, and published results use 5–10 dimensions and much longer training.

```
pip install wordfreq nltk numpy scipy
# WordNet and the Gutenberg texts: nltk_data corpora (GitHub), see the scripts' headers
python hyperbolic/poincare_codebook.py PATH_TO/nltk_data/corpora/gutenberg
NLTK_DATA=PATH_TO/nltk_data python hyperbolic/hierarchy_geometries.py   # about 30 minutes
NLTK_DATA=PATH_TO/nltk_data python hyperbolic/export_disk.py             # data for the viewer
```

`hyperbolic/disk/index.html` is an interactive Poincaré disk of both: drag to travel through hyperbolic space (the view is recentred by an exact hyperbolic isometry), search any word.

## Caveats

- ASCII is a character standard built for interoperability, not compression. General compressors (gzip, zstd) and the tokenizers in language models already exploit word structure.
- The encoder needs a shared word list, drops capitals and punctuation, and cannot store words outside the list without a fallback.
- Every word costs the same 17.4 bits. Giving common words like "the" and "and" shorter codes would save more.

## Repository

| Path | What it is |
|---|---|
| `data/words.txt` | The 171,476-word list, sorted, one per line |
| `encoder/dictionary_circle.py` | The encoder (64-bit and 32-bit modes), ASCII comparison, drift test |
| `encoder/results.txt` | Output of the run above |
| `viz/index.html`, `viz/words.csv` | Interactive circle. Serve the folder, e.g. `python -m http.server -d viz` |
| `docs/ascii-vs-dictionary-circle.pdf` | One-page summary with charts |
| `sphere/fibonacci_sphere.py`, `sphere/fibonacci_results.txt` | Words on a Fibonacci sphere: spacing, encoding, drift |
| `sphere/semantic_sphere.py`, `sphere/semantic_results.txt` | Alphabetical vs meaning-based placement |
| `sphere/meaning_layout.py`, `sphere/meaning_results.txt` | All 171,476 words placed by meaning, scored |
| `sphere/even_meaning.py`, `sphere/even_meaning_results.txt` | Meaning layout spread evenly; neighbour and drift scores |
| `sphere/globe/index.html` | Interactive globe: A–Z spiral, clustered by meaning, or evenly by meaning (reads `viz/words*.csv`) |
| `hyperbolic/poincare_codebook.py`, `hyperbolic/codebook_results.txt` | Frequency codebook vs ASCII, fixed slots, gzip, bzip2, xz |
| `hyperbolic/hierarchy_geometries.py`, `hyperbolic/hierarchy_results.txt` | WordNet hierarchy in five 2D geometries |
| `hyperbolic/disk/` | Interactive Poincaré disk viewer and its data |
| `scripts/build_wordlist.py` | Rebuilds the word list |
| `scripts/build_onepager.py`, `scripts/render_pdf.py` | Rebuild the one-pager |

## Where the word list comes from

The OED does not publish its list of words in current use, so the 171,476 words are a stand-in: the most-used words in the open [dwyl/english-words](https://github.com/dwyl/english-words) list (370,105 entries), ranked by present-day frequency from [wordfreq](https://github.com/rspeer/wordfreq). 110,425 have measured frequency; the rest are ranked by the frequency of their root word. The source list is older, so recent words such as "selfie" and "emoji" are missing.
