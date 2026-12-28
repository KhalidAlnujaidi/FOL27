"""Minimalist publication-ready matplotlib charts for the benchmark suite."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE = "#2563eb"
RED = "#dc2626"
GREEN = "#16a34a"
PURPLE = "#7c3aed"
ORANGE = "#ea580c"
GREY = "#6b7280"
INK = "#111827"


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#d1d5db",
            "axes.linewidth": 0.8,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "semibold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "xtick.color": "#374151",
            "ytick.color": "#374151",
            "legend.fontsize": 8.5,
            "legend.frameon": False,
            "grid.color": "#e5e7eb",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
        }
    )


def _clean_axes(ax, *, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, alpha=0.8, zorder=0)
    ax.set_axisbelow(True)


def save(fig, path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_compression(baseline: dict, exp2: dict, exp3: dict, path) -> None:
    _style()
    ascii_wpt = exp2.get("ascii_words_per_64bit") or 1.5
    zipf_wpt = exp2["avg_words_per_64bit"]
    bpe_wpt = exp3["prose"]["pack4"]["words_per_64bit"]
    bpe_guard_wpt = exp3["prose"]["pack3_guard"]["words_per_64bit"]
    labels = [
        "ASCII\n(8-bit chars)",
        "Baseline\n(equal-arc words)",
        "BPE 4-token\n(subword)",
        "BPE 3-token\n+guard",
        "Zipf\n(arithmetic)",
    ]
    values = [ascii_wpt, 3.0, bpe_wpt, bpe_guard_wpt, zipf_wpt]
    colors = [GREY, "#93c5fd", "#c4b5fd", "#ddd6fe", BLUE]

    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    bars = ax.bar(labels, values, color=colors, width=0.62, zorder=3)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.12,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
            color=INK,
        )
    ax.set_ylabel("English words per 64-bit angle")
    ax.set_title("Compression: words packed into one 64-bit circular angle")
    ax.set_ylim(0, max(values) * 1.18)
    _clean_axes(ax)
    save(fig, path)


def plot_drift(exp1: dict, path) -> None:
    _style()
    sweep = exp1["drift_sweep"]
    x = [s["drift_slots"] for s in sweep]
    alpha = [s["alphabetical"]["w3_cosine"] for s in sweep]
    sem = [s["semantic"]["w3_cosine"] for s in sweep]

    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.axvspan(min(x), 0.5, color="#dcfce7", alpha=0.6, zorder=0)
    ax.plot(x, alpha, marker="o", ms=4.5, lw=1.8, color=GREY, label="Alphabetical order")
    ax.plot(x, sem, marker="o", ms=4.5, lw=1.9, color=BLUE, label="Semantic order")
    ax.axvline(0.5, color=GREEN, lw=1.0, ls="--")
    ax.text(
        0.54,
        0.50,
        "guard edge\n(100% exact)",
        color=GREEN,
        fontsize=8,
        va="center",
    )
    ax.set_xscale("log")
    ax.set_xlabel("Angular drift (triplet slots; guard zone < 1 slot)")
    ax.set_ylabel("Semantic cosine of drifted slot (w3)")
    ax.set_title("Drift beyond the guard band: meaning preserved by ordering")
    ax.set_ylim(0, 1.04)
    _clean_axes(ax)
    ax.legend(loc="lower left")
    save(fig, path)


def plot_noisy(exp5: dict, path) -> None:
    _style()
    sig = exp5["sigmas"]
    b = exp5["baseline_equal_arc"]
    s = exp5["semantic_circle"]
    a = exp5["ascii"]
    packed = exp5["packed_64bit_baseline"]["exact"]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.1), sharex=True)
    ax = axes[0]
    ax.plot(sig, b["exact"], marker="o", ms=4, lw=1.8, color=GREY, label="Baseline equal-arc")
    ax.plot(sig, s["exact"], marker="o", ms=4, lw=1.9, color=BLUE, label="Semantic circle")
    ax.plot(sig, a["exact"], marker="o", ms=4, lw=1.8, color=GREEN, label="ASCII (BPSK/QPSK equiv.)")
    ax.plot(sig, packed, marker="x", ms=4, lw=1.4, ls="--", color=RED, label="Packed 64-bit ticks")
    ax.set_xscale("log")
    ax.set_xlabel("Phase-noise σ (radians)")
    ax.set_ylabel("Exact word recovery")
    ax.set_title("Exact recovery under analog phase noise")
    ax.set_ylim(-0.04, 1.05)
    _clean_axes(ax)
    ax.legend(loc="lower left")

    ax = axes[1]
    ax.plot(sig, b["semantic_cosine"], marker="o", ms=4, lw=1.8, color=GREY, label="Baseline equal-arc")
    ax.plot(sig, s["semantic_cosine"], marker="o", ms=4, lw=1.9, color=BLUE, label="Semantic circle")
    ax.plot(sig, a["semantic_cosine"], marker="o", ms=4, lw=1.8, color=GREEN, label="ASCII")
    ax.set_xscale("log")
    ax.set_xlabel("Phase-noise σ (radians)")
    ax.set_ylabel("Semantic cosine (original vs decoded)")
    ax.set_title("Graceful meaning decay")
    ax.set_ylim(0, 1.05)
    _clean_axes(ax)
    ax.legend(loc="lower left")
    save(fig, path)


def plot_sphere(exp4: dict, path) -> None:
    _style()
    sig = exp4["sigmas"]
    c = exp4["circle"]
    s = exp4["sphere"]

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9), sharex=True)
    ax = axes[0]
    ax.plot(sig, c["exact"], marker="o", ms=4, lw=1.8, color=BLUE, label="1D semantic circle")
    ax.plot(sig, s["exact"], marker="o", ms=4, lw=1.8, color=PURPLE, label="2D sphere (Fibonacci)")
    ax.set_xscale("log")
    ax.set_xlabel("Isotropic angular noise σ (radians)")
    ax.set_ylabel("Exact word recovery")
    ax.set_title("Exact recovery: circle vs sphere")
    ax.set_ylim(-0.04, 1.05)
    _clean_axes(ax)
    ax.legend(loc="lower left")

    ax = axes[1]
    ax.plot(sig, c["semantic_cosine"], marker="o", ms=4, lw=1.8, color=BLUE, label="1D semantic circle")
    ax.plot(sig, s["semantic_cosine"], marker="o", ms=4, lw=1.8, color=PURPLE, label="2D sphere (Fibonacci)")
    ax.set_xscale("log")
    ax.set_xlabel("Isotropic angular noise σ (radians)")
    ax.set_ylabel("Semantic cosine (original vs decoded)")
    ax.set_title("Neighbourhood meaning preservation")
    ax.set_ylim(0, 1.05)
    _clean_axes(ax)
    ax.legend(loc="lower left")
    save(fig, path)
