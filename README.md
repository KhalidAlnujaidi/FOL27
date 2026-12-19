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
| `scripts/build_wordlist.py` | Rebuilds the word list |
| `scripts/build_onepager.py`, `scripts/render_pdf.py` | Rebuild the one-pager |

## Where the word list comes from

The OED does not publish its list of words in current use, so the 171,476 words are a stand-in: the most-used words in the open [dwyl/english-words](https://github.com/dwyl/english-words) list (370,105 entries), ranked by present-day frequency from [wordfreq](https://github.com/rspeer/wordfreq). 110,425 have measured frequency; the rest are ranked by the frequency of their root word. The source list is older, so recent words such as "selfie" and "emoji" are missing.
