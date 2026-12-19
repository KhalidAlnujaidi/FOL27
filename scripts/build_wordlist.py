"""Rebuild data/words.txt: 171,476 English words, the OED's count of words in current use.

The OED does not publish that list, so this is a stand-in:
  1. Start from dwyl/english-words words_alpha.txt (370,105 letter-only words).
  2. Rank every word by present-day frequency from wordfreq (English, 'large' list).
     Words with no measured frequency are ranked by the frequency of their root
     (common suffix removed), then shorter first.
  3. Keep the top 171,476 and sort them alphabetically.

Run (from the repo root):
  pip install wordfreq
  curl -L -o words_alpha.txt https://raw.githubusercontent.com/dwyl/english-words/master/words_alpha.txt
  python scripts/build_wordlist.py words_alpha.txt
"""
import sys
from wordfreq import get_frequency_dict

N = 171476
SUFFIXES = ["s", "es", "ed", "d", "ing", "ly", "ness", "er", "ers", "est", "ism", "ist", "ists",
            "less", "ful", "able", "ment", "ments", "ity", "ize", "ized", "ise", "al", "ally",
            "ic", "ical", "ish", "like"]


def main(src):
    freq = get_frequency_dict("en", "large")
    words = sorted({w.strip() for w in open(src) if w.strip()})

    def score(w):
        f = freq.get(w, 0)
        if f > 0:
            return (2, f, -len(w))
        root = max((freq.get(w[:-len(s)], 0) for s in SUFFIXES
                    if w.endswith(s) and len(w) - len(s) >= 3), default=0)
        return (1 if root > 0 else 0, root, -len(w))

    keep = sorted(sorted(words, key=score, reverse=True)[:N])
    with open("data/words.txt", "w") as f:
        f.write("\n".join(keep) + "\n")
    with open("viz/words.csv", "w") as f:
        f.write("word\n" + "\n".join(keep) + "\n")
    print(f"wrote {len(keep):,} words")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "words_alpha.txt")
