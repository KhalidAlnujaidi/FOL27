import math, io, base64
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTE, GRID, ACC, GREY = "#1f2328", "#6b7280", "#e5e7eb", "#2457c5", "#b8bec8"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "svg.fonttype": "none",
})
R = 171477
BPW_ASCII = 5.4126 * 8  # 4.41 letters + 1 space, frequency-weighted English
BPW_CIRCLE = math.log2(R)


def svg(fig):
    b = io.StringIO()
    fig.tight_layout(pad=0.3); fig.savefig(b, format="svg", transparent=True)
    plt.close(fig)
    s = b.getvalue()
    return s[s.index("<svg"):]


# 1. bytes per phrase
ph = [("circle of life", 14, 8), ("deep learning geometry", 22, 8), ("infinite information inside", 27, 8),
      ("the king and queen ruled the kingdom", 36, 24), ("meditate on infinity and binary\ncircle compression", 50, 24)]
fig, ax = plt.subplots(figsize=(3.6, 2.05))
y = range(len(ph))
ax.barh([i + 0.2 for i in y], [p[1] for p in ph], 0.38, color=GREY, label="ASCII")
ax.barh([i - 0.2 for i in y], [p[2] for p in ph], 0.38, color=ACC, label="Circle (64-bit)")
for i, p in enumerate(ph):
    ax.text(p[1] + 0.8, i + 0.2, f"{p[1]}", va="center", fontsize=7.5, color=MUTE)
    ax.text(p[2] + 0.8, i - 0.2, f"{p[2]}  (−{round((1 - p[2] / p[1]) * 100)}%)", va="center", fontsize=7.5, color=ACC)
ax.set_yticks(list(y)); ax.set_yticklabels([p[0] for p in ph], fontsize=7.5)
ax.invert_yaxis(); ax.set_xlabel("bytes"); ax.set_xlim(0, 62); ax.grid(axis="y", visible=False)
c1 = svg(fig)

# 2. bits per word vs vocabulary size
fig, ax = plt.subplots(figsize=(3.6, 2.05))
V = [2 ** (k / 4) for k in range(4, 4 * 24)]
ax.plot(V, [math.log2(v) for v in V], color=ACC, lw=2)
ax.axhline(BPW_ASCII, color=GREY, lw=2)
ax.text(10, BPW_ASCII + 1.5, "ASCII, average English word: 43 bits", fontsize=7, color=MUTE)
ax.text(1.5e3, 33, "word on a circle = log₂(vocabulary)", fontsize=7, color=ACC)
for v, lab, off in [(1024, "1,024 words: 10 bits", (7, -12)), (R - 1, "171,476: 17.4 bits", (-6, 8)), (1e6, "1 million: 19.9", (6, -13))]:
    b = math.log2(v)
    ax.plot([v], [b], "o", color=ACC, ms=4)
    ax.annotate(lab, (v, b), xytext=off, textcoords="offset points", ha="right" if off[0] < 0 else "left", fontsize=7, color=INK)
ax.set_xscale("log"); ax.set_ylim(0, 50); ax.set_xlim(8, 2e7)
ax.set_xlabel("words in the vocabulary (log scale)"); ax.set_ylabel("bits per word")
c2 = svg(fig)

# 3. storage vs text length
fig, ax = plt.subplots(figsize=(3.6, 2.05))
n = [0, 250000, 500000, 750000, 1000000]
ax.plot(n, [x * BPW_ASCII / 8 / 1e6 for x in n], color=GREY, lw=2, label="ASCII  (5.4 bytes/word)")
ax.plot(n, [x * 8 / 3 / 1e6 for x in n], color=ACC, lw=2, label="Circle, 3 words per 8 bytes  (2.7)")
ax.plot(n, [x * BPW_CIRCLE / 8 / 1e6 for x in n], color=ACC, lw=1.2, ls="--", label="Circle, no guard bits  (2.2)")
ax.text(1e6, 5.41, " 5.4 MB", va="center", fontsize=7.5, color=MUTE)
ax.text(1e6, 2.67, " 2.7 MB", va="center", fontsize=7.5, color=ACC)
ax.set_xlim(0, 1.18e6); ax.set_ylim(0, 6.2)
ax.set_xticks(n); ax.set_xticklabels(["0", "250k", "500k", "750k", "1M"])
ax.set_xlabel("words of English text"); ax.set_ylabel("megabytes")
ax.legend(frameon=False, fontsize=7, loc="upper left")
c3 = svg(fig)

# 4. bit budget
fig, ax = plt.subplots(figsize=(3.6, 2.05))
rows = [("64-bit angle", [(52.16, "3 words · 52.2 bits", ACC), (11.84, "guard", GREY)]),
        ("32-bit angle", [(17.39, "1 word · 17.4", ACC), (14.61, "guard 14.6", GREY)]),
        ("ASCII, 8 bytes", [(64, "8 letters ≈ 1.5 words", GREY)])]
for i, (lab, segs) in enumerate(rows):
    x = 0
    for w, t, col in segs:
        ax.barh(i, w, 0.55, left=x, color=col, edgecolor="white", lw=1.5)
        ax.text(x + w / 2, i, t, ha="center", va="center", fontsize=7, color="white" if col == ACC else INK)
        x += w
ax.set_yticks(range(3)); ax.set_yticklabels([r[0] for r in rows], fontsize=7.5)
ax.invert_yaxis(); ax.set_xlim(0, 64); ax.set_xticks([0, 16, 32, 48, 64]); ax.set_xlabel("bits")
ax.grid(axis="y", visible=False)
c4 = svg(fig)

html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 0 }}
* {{ box-sizing: border-box }}
body {{ margin: 0; font-family: "DejaVu Sans", Arial, sans-serif; color: {INK}; font-size: 8.6pt; line-height: 1.42 }}
.pg {{ width: 210mm; height: 296mm; overflow: hidden; padding: 12mm 14mm 9mm; display: flex; flex-direction: column; gap: 3.6mm }}
.by {{ color: {MUTE}; font-size: 8pt }}
h1 {{ font-size: 20pt; line-height: 1.12; margin: 1mm 0 1.5mm; font-weight: 700; letter-spacing: -0.2px }}
.lede {{ font-size: 9.6pt; color: #374151; margin: 0; max-width: 168mm }}
.kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 3mm }}
.kpi {{ border-top: 2px solid {ACC}; padding-top: 2mm }}
.kpi b {{ display: block; font-size: 15pt; line-height: 1.1; color: {INK} }}
.kpi span {{ color: {MUTE}; font-size: 7.6pt }}
.grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 3.5mm 6mm }}
.ch h3 {{ font-size: 9pt; margin: 0 0 0.6mm }}
.ch p {{ margin: 0 0 1mm; color: {MUTE}; font-size: 7.6pt }}
.ch svg {{ width: 100%; height: auto; display: block }}
.ex {{ background: #f5f7fb; border-radius: 2mm; padding: 3mm 4mm; display: grid; grid-template-columns: 1.05fr 1fr; gap: 6mm }}
.ex h3 {{ font-size: 9pt; margin: 0 0 1mm }}
.ex p {{ margin: 0 }}
code {{ font-family: "DejaVu Sans Mono", monospace; font-size: 7.6pt }}
.bits code {{ display: block; margin-top: 1mm; line-height: 1.5 }}
.foot {{ color: {MUTE}; font-size: 7.2pt; border-top: 1px solid {GRID}; padding-top: 2mm; margin-top: auto }}
.foot b {{ color: {INK} }}
</style></head><body><div class="pg">
<div>
  <div class="by">Khalid Alnujaidi · Experiment notes · December 2026</div>
  <h1>Is ASCII too rigid? One circle of English words stores text in half the space</h1>
  <p class="lede">ASCII spends 8 bits on every letter, so the cost of a word grows with its spelling. I placed 171,476 English words (the OED's count of words in current use) at equal spacing around a circle and stored text as angles. A word then costs the same ~17.4 bits however long it is, and growing the vocabulary barely raises that cost.</p>
</div>
<div class="kpis">
  <div class="kpi"><b>3 words</b><span>fit in one 64-bit angle, with bits to spare</span></div>
  <div class="kpi"><b>2.0×</b><span>less storage than ASCII for typical English text</span></div>
  <div class="kpi"><b>+1 bit</b><span>is all it costs to double the vocabulary</span></div>
  <div class="kpi"><b>0.0021°</b><span>between neighbouring words on the circle</span></div>
</div>
<div class="grid">
  <div class="ch"><h3>Same phrases, fewer bytes</h3><p><span style="color:#2457c5;font-weight:700">Circle (64-bit)</span> vs <span style="color:#8a919c;font-weight:700">ASCII</span>. Every phrase decodes back exactly.</p>{c1}</div>
  <div class="ch"><h3>Cost per word grows with the log of the vocabulary</h3><p>170× more words costs 7.4 more bits. ASCII's cost is set by spelling instead.</p>{c2}</div>
  <div class="ch"><h3>Storage scales at half the slope</h3><p>Both grow linearly with text, but the circle's line is about half as steep.</p>{c3}</div>
  <div class="ch"><h3>Where the bits go</h3><p>Unused bits become a guard zone that absorbs small errors.</p>{c4}</div>
</div>
<div class="ex">
  <div><h3>Worked example</h3>
    <p><b>"infinite information inside"</b> is 27 bytes in ASCII. On the circle it is one number in 8 bytes, the angle <b>158.5712°</b>. The first word sets the slice of the circle, the second word subdivides that slice 171,477 ways, and the third subdivides again.</p></div>
  <div class="bits"><h3>Resilience</h3>
    <p>"circle of life" survives drift of ±1,828 ticks. One tick further it reads "circle of <b>lifeblood</b>", the next word along the circle, not random noise.</p>
    <code>slot = (w1·R + w2)·R + w3,  R = 171,477<br>tick = slot·3,658 + 1,829</code></div>
</div>
<div class="foot"><b>Caveats.</b> ASCII is a character standard built for interoperability, not compression; general compressors (gzip, zstd) and the tokenizers inside language models already exploit word structure. This scheme needs a shared word list, drops capitals and punctuation, and cannot store words outside the list without a fallback. The vocabulary is a frequency-ranked subset of the open dwyl/english-words list, ranked with wordfreq; the OED does not publish its own list. Average English word: 4.4 letters plus a space, weighted by frequency.</div>
</div></body></html>"""
open("docs/onepager.html", "w").write(html)
