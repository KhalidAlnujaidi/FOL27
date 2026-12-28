"""Vector-PDF publication figures for the IEEE Communications Letters paper."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

# Okabe-Ito colorblind-safe palette
OKABE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "black": "#111827",
    "gray": "#6B7280",
    "lightgray": "#E5E7EB",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.35,
        "lines.markersize": 4.0,
    }
)


def _style(ax):
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=2.5, pad=1.5)


def _save(fig, out_path: Path, preview: bool = False) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf", bbox_inches="tight", pad_inches=0.015)
    if preview:
        fig.savefig(
            Path("/tmp") / (out_path.stem + "_preview.png"),
            dpi=180,
            bbox_inches="tight",
            pad_inches=0.015,
        )
    plt.close(fig)


def _box(ax, x, y, w, h, text, *, fc="#FFFFFF", ec="#374151", lw=0.7,
         fontsize=7.2, color="#111827", weight="normal", rounding=1.0):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.25,rounding_size={rounding}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fontsize, color=color,
        fontweight=weight, linespacing=1.12, zorder=3,
    )
    return patch


def _arrow(ax, x1, y1, x2, y2, *, color="#374151", lw=0.9, style="-|>",
           connectionstyle="arc3,rad=0"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle=style, mutation_scale=8,
        linewidth=lw, color=color, zorder=4,
        connectionstyle=connectionstyle, shrinkA=0, shrinkB=0,
    )
    ax.add_patch(arr)


def plot_system_model(out_path: Path, results: dict | None = None, *, preview: bool = False) -> None:
    """Fig. 1: compact two-column system diagram with antonym-trap inset."""
    fig, ax = plt.subplots(figsize=(7.16, 2.72))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis("off")

    # Left lane: digital early collapse.
    _box(ax, 0.5, 1.0, 28.0, 44.0, "", fc="#FDF2F2", ec="#FCA5A5", lw=0.7, rounding=1.2)
    ax.text(14.5, 42.6, "Digital baseline: early collapse", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color="#991B1B", zorder=5)
    _box(ax, 1.3, 30.0, 11.6, 8.0, "Word index\n$w_t$ (12 bits)", fc="#FFFFFF", ec="#9CA3AF", fontsize=6.4)
    _box(ax, 14.8, 30.0, 12.6, 8.0, "FEC + modulation\nBPSK / QAM", fc="#FFFFFF", ec="#9CA3AF", fontsize=6.4)
    _arrow(ax, 12.9, 34.0, 14.8, 34.0)
    _box(ax, 14.8, 17.8, 12.6, 8.8, "Hard demapper\n$\\{0,1\\}$\nearly collapse",
         fc="#FEE2E2", ec="#DC2626", lw=0.9, fontsize=6.3, color="#991B1B")
    _arrow(ax, 21.1, 30.0, 21.1, 26.6, color="#DC2626")
    ax.plot([1.8, 11.6], [17.0, 17.0], color="#DC2626", linewidth=0.9)
    xs = np.linspace(2.0, 10.5, 60)
    ys = 19.5 - 10.0 / (1.0 + np.exp((xs - 6.0) * 4.0))
    ax.plot(xs, ys, color="#DC2626", linewidth=1.0)
    ax.text(6.0, 20.8, "cliff", ha="center", fontsize=6.3, color="#991B1B")
    ax.text(14.5, 6.2, "Soft channel evidence\nis discarded before decoding",
            ha="center", va="center", fontsize=6.1, color="#7F1D1D", style="italic")

    # Right lane: deferred context collapse on S^7_antonym.
    _box(ax, 29.3, 1.0, 70.2, 44.0, "", fc="#F0FDF4", ec="#86EFAC", lw=0.7, rounding=1.2)
    ax.text(64.4, 42.6,
            "Context Computing: deferred collapse on $S^7_{\\mathrm{antonym}}$",
            ha="center", va="center", fontsize=7.9, fontweight="bold", color="#166534", zorder=5)

    _box(ax, 30.6, 29.3, 14.8, 8.8,
         "Tx word\n$S^7_{\\mathrm{antonym}}$\n8 real dims", fc="#FFFFFF", ec="#16A34A", fontsize=6.1)
    _box(ax, 46.4, 29.6, 15.0, 8.2,
         "Channel\nAWGN / Rayleigh\n$-15$ dB burst", fc="#FFFFFF", ec="#16A34A", fontsize=6.5)
    _box(ax, 62.8, 29.6, 18.4, 8.2,
         "$c_{\\mathrm{byte}}$: top-$K$\nsoft likelihoods\n$P(y_t\\mid c_w)$",
         fc="#ECFDF5", ec="#059669", fontsize=6.7)
    _arrow(ax, 45.4, 33.7, 46.4, 33.7)
    _arrow(ax, 61.4, 33.7, 62.8, 33.7)
    _arrow(ax, 72.0, 29.6, 72.0, 23.0, color="#059669")
    _box(ax, 62.8, 12.6, 18.4, 9.4,
         "$c_{\\mathrm{gate}}$: LM beam\n$K{=}15$, $B{=}8$, $\\lambda{=}0.5$\nhallucination guard",
         fc="#ECFDF5", ec="#059669", fontsize=6.6)
    _box(ax, 82.6, 12.6, 15.4, 9.4,
         "$c_{\\mathrm{bit}}$: endpoint\nintent readout\n(emergency action)",
         fc="#FFFFFF", ec="#059669", fontsize=6.6)
    _arrow(ax, 81.2, 17.3, 82.6, 17.3, color="#059669")
    lat = None
    if results is not None:
        lat = results.get("edge_profile", {}).get("mean_cpu_decoding_latency_ms_per_phrase")
    lat_txt = f"{lat:.2f} ms/phrase" if lat is not None else "CPU decoder"
    _box(ax, 82.6, 28.2, 15.4, 10.0,
         "CPU-only\nNo GPU $\\cdot$ NumPy\n" + lat_txt + "\nSDR-ready",
         fc="#F9FAFB", ec="#9CA3AF", fontsize=6.3)

    # Inset: antonym trap fix.
    _box(ax, 30.8, 3.0, 30.6, 20.8, "", fc="#FFFFFF", ec="#A78BFA", lw=0.75, rounding=1.0)
    ax.text(46.1, 22.0, "Antonym Trap fix (88 pairs)", ha="center", va="center",
            fontsize=7.0, fontweight="bold", color="#5B21B6", zorder=5)
    ox, oy = 40.5, 9.7
    L = 7.2
    ang_safe = np.deg2rad(10.0)
    ang_before = np.deg2rad(10.0 + 49.9)
    ang_after = np.deg2rad(10.0 + 131.1)
    for ang, color, ls in (
        (ang_safe, "#059669", "-"),
        (ang_before, OKABE["orange"], "--"),
        (ang_after, "#7C3AED", "-"),
    ):
        ax.plot(
            [ox, ox + L * np.cos(ang)],
            [oy, oy + L * np.sin(ang)],
            color=color, linestyle=ls, linewidth=1.25, zorder=6,
        )
    ax.scatter([ox], [oy], s=8, color="#111827", zorder=7)
    ax.text(ox + 4.9 * np.cos(ang_safe), oy + 4.9 * np.sin(ang_safe) + 0.6, "safe",
            fontsize=6.3, color="#047857", ha="left")
    bx, by = ox + L * np.cos(ang_before), oy + L * np.sin(ang_before)
    ax_, ay_ = ox + L * np.cos(ang_after), oy + L * np.sin(ang_after)
    ax.text(bx + 0.3, by + 0.9, "49.9°", fontsize=6.2, color="#B45309", ha="left")
    ax.text(ax_ + 0.2, ay_ + 1.5, "131.1°", fontsize=6.2, color="#6D28D9", ha="left")
    ax.text(31.6, 12.2, "dangerous", fontsize=6.1, color="#6D28D9", ha="left")
    ax.text(46.1, 6.7, "safe $\\leftrightarrow$ dangerous", ha="center", va="center",
            fontsize=6.0, color="#4C1D95")
    ax.text(46.1, 4.3,
            "49.9° $\\rightarrow$ 131.1°  $\\cdot$  flips 8.7% $\\rightarrow$ 0.7%",
            ha="center", va="center", fontsize=5.9, color="#4C1D95")

    _save(fig, out_path, preview=preview)


def plot_subcliff_and_fading(out_path: Path, results: dict, *, preview: bool = False) -> None:
    """Fig. 2: two-column, Panel A sub-cliff intent curves; Panel B 6 dB phrase cosine."""
    fec = results["fec_baseline"]
    snrs = np.asarray(fec["snrs_db"], dtype=float)
    awgn = fec["awgn"]
    burst = fec["burst_6dB"]

    style = {
        "digital_raw": dict(label="Digital Raw (uncoded)", color=OKABE["gray"], ls="--", marker="s", mfc="white", ms=3.6),
        "digital_strong_fec_soft_lm": dict(label="Digital + Stronger FEC + Soft LM", color=OKABE["orange"], ls="-.", marker="^", ms=4.0),
        "s7_raw": dict(label="$S^7$ Raw (matched 4 IQ uses)", color=OKABE["sky"], ls="--", marker="o", mfc="white", ms=3.8),
        "s7_antonym_soft_lm": dict(label="$S^7_{\\mathrm{antonym}}$ + Soft LM", color=OKABE["blue"], ls="-", marker="D", ms=4.2),
    }
    scheme_order = ["digital_raw", "digital_strong_fec_soft_lm", "s7_raw", "s7_antonym_soft_lm"]

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.55), gridspec_kw={"width_ratios": [1.18, 1.0]})
    ax = axes[0]
    ax.axvspan(2.0, 8.0, color="#FEE2E2", alpha=0.55, zorder=0)
    ax.text(2.25, 5.0, "sub-cliff region", ha="left", va="bottom", fontsize=6.7, color="#991B1B")
    for key in scheme_order:
        y = 100.0 * np.asarray(awgn[key]["intent_accuracy"], dtype=float)
        ax.plot(snrs, y, **style[key])
    ax.set_xlim(2, 12)
    ax.set_ylim(0, 102)
    ax.set_xticks(np.arange(2, 13, 2))
    ax.set_xlabel("SNR $E_s/N_0$ (dB)")
    ax.set_ylabel("Emergency intent accuracy (%)")
    ax.set_title("(a) Sub-cliff emergency intent recovery", loc="left", fontweight="bold")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="none",
              fontsize=6.2, handlelength=1.8, labelspacing=0.20, borderpad=0.25)
    _style(ax)

    ax = axes[1]
    x = np.arange(len(scheme_order))
    width = 0.25
    channels = [("awgn", "AWGN"), ("rayleigh", "Rayleigh"), ("burst", "-15 dB burst")]
    colors = [OKABE["green"], OKABE["sky"], OKABE["vermillion"]]
    hatches = ["", "//", ".."]
    for ci, ((ch_key, ch_label), color, hatch) in enumerate(zip(channels, colors, hatches)):
        vals = []
        for key in scheme_order:
            if ch_key == "burst":
                vals.append(float(burst[key]["phrase_cosine"]))
            else:
                # 6 dB is index 2 of the 2..12 sweep.
                vals.append(float(fec[ch_key][key]["phrase_cosine"][2]))
        bars = ax.bar(
            x + (ci - 1) * width, vals, width=width,
            color=color, edgecolor="white", linewidth=0.35,
            hatch=hatch, label=ch_label, zorder=2,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(["Digital\nRaw", "Strong\nFEC+LM", "$S^7$\nRaw", "$S^7_{\\mathrm{ant}}$\n+Soft LM"], fontsize=6.8)
    ax.set_ylim(0.0, 0.8)
    ax.set_ylabel("6 dB phrase cosine")
    ax.set_title("(b) AWGN, Rayleigh, and deep-fade robustness", loc="left", fontweight="bold")
    ax.legend(loc="upper left", frameon=False, ncol=1, handlelength=1.3, labelspacing=0.2)
    _style(ax)
    fig.tight_layout(w_pad=1.0, pad=0.3)
    _save(fig, out_path, preview=preview)


def plot_antonym_trap(out_path: Path, results: dict, *, preview: bool = False) -> None:
    """Fig. 3: single-column, Panel A angular separation; Panel B flip-rate curves."""
    geo = results["antonym_geometry"]
    flip = results["antonym_flip_sweep"]
    snrs = np.asarray(flip["snrs_db"], dtype=float)

    fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.35), gridspec_kw={"height_ratios": [1.05, 1.0]})
    ax = axes[0]
    data = [
        np.asarray(geo["glove_angles_deg"], dtype=float),
        np.asarray(geo["weighted_angles_deg"], dtype=float),
        np.asarray(geo["antonym_angles_deg"], dtype=float),
    ]
    labels = ["GloVe\n(cosine)", "$S^7_{\\mathrm{weighted}}$", "$S^7_{\\mathrm{antonym}}$"]
    means = [geo["glove_mean_deg"], geo["weighted_mean_deg"], geo["antonym_mean_deg"]]
    colors = [OKABE["gray"], OKABE["orange"], OKABE["purple"]]
    bp = ax.boxplot(
        data, positions=[1, 2, 3], widths=0.52, patch_artist=True,
        showfliers=False, medianprops=dict(color="#111827", linewidth=0.9),
        whiskerprops=dict(linewidth=0.7), capprops=dict(linewidth=0.7),
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
        patch.set_edgecolor(color)
        patch.set_linewidth(0.8)
    rng = np.random.default_rng(0)
    for i, (arr, color) in enumerate(zip(data, colors), start=1):
        jitter = rng.uniform(-0.13, 0.13, size=len(arr))
        ax.scatter(i + jitter, arr, s=4.0, color=color, alpha=0.55, edgecolors="none", zorder=3)
        ax.plot([i - 0.30, i + 0.30], [means[i - 1], means[i - 1]], color=color, lw=1.3, zorder=4)
        ax.text(i, 163.5, f"{means[i-1]:.1f}°", ha="center", va="top", fontsize=6.6,
                color=color, fontweight="bold")
    ax.axhline(120.0, color="#9CA3AF", linestyle=":", linewidth=0.6)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(labels, fontsize=6.8)
    ax.set_ylim(0, 170)
    ax.set_yticks([0, 45, 90, 135])
    ax.set_ylabel("Antonym angle (°)")
    ax.set_title("(a) Pairwise antonym separation (88 pairs)", loc="left", fontweight="bold")
    _style(ax)

    ax = axes[1]
    yw = 100.0 * np.asarray(flip["s7_weighted_soft_lm"], dtype=float)
    ya = 100.0 * np.asarray(flip["s7_antonym_soft_lm"], dtype=float)
    ax.plot(snrs, yw, color=OKABE["orange"], marker="s", ls="--", ms=3.3,
            label="$S^7_{\\mathrm{weighted}}$ + Soft LM")
    ax.plot(snrs, ya, color=OKABE["purple"], marker="D", ls="-", ms=3.4,
            label="$S^7_{\\mathrm{antonym}}$ + Soft LM")
    ax.set_xlim(2, 12)
    ax.set_xticks(np.arange(2, 13, 2))
    ax.set_ylim(bottom=0)
    ax.set_xlabel("SNR $E_s/N_0$ (dB)")
    ax.set_ylabel("Antonym flip rate (%)")
    ax.set_title("(b) Adversarial antonym flips (AWGN)", loc="left", fontweight="bold")
    ax.legend(loc="upper left", frameon=False, handlelength=1.8, labelspacing=0.2)
    _style(ax)
    fig.tight_layout(h_pad=0.6, pad=0.25)
    _save(fig, out_path, preview=preview)


def generate_all_figures(out_dir: Path, results: dict | None = None, *, preview: bool = False) -> dict[str, str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if results is None:
        results_path = Path(__file__).resolve().parent.parent / "results_letters_prep" / "results.json"
        results = json.loads(results_path.read_text(encoding="utf-8"))
    paths = {
        "fig1": out_dir / "fig1_system_model.pdf",
        "fig2": out_dir / "fig2_subcliff_and_fading.pdf",
        "fig3": out_dir / "fig3_antonym_trap.pdf",
    }
    plot_system_model(paths["fig1"], results, preview=preview)
    plot_subcliff_and_fading(paths["fig2"], results, preview=preview)
    plot_antonym_trap(paths["fig3"], results, preview=preview)
    return {k: str(v) for k, v in paths.items()}


__all__ = ["generate_all_figures", "plot_antonym_trap", "plot_subcliff_and_fading", "plot_system_model"]


if __name__ == "__main__":
    _fig_dir = Path(__file__).resolve().parent.parent / "paper_letters" / "figures"
    generate_all_figures(_fig_dir)
