# FOL27

**FOL27** stands for the **Flower of Life** and the year **2027**: experiments in placing language on circles.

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
| `scripts/build_wordlist.py` | Rebuilds the word list |
| `scripts/build_onepager.py`, `scripts/render_pdf.py` | Rebuild the one-pager |

## Where the word list comes from

The OED does not publish its list of words in current use, so the 171,476 words are a stand-in: the most-used words in the open [dwyl/english-words](https://github.com/dwyl/english-words) list (370,105 entries), ranked by present-day frequency from [wordfreq](https://github.com/rspeer/wordfreq). 110,425 have measured frequency; the rest are ranked by the frequency of their root word. The source list is older, so recent words such as "selfie" and "emoji" are missing.
