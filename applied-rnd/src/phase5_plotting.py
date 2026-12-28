"""Phase 5 plots: antonym geometry, polarity/flip curves, regression check."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCHEMES = [
    "digital_soft_lm",
    "s7_uniform_soft_lm",
    "s7_weighted_soft_lm",
    "s7_antonym_soft_lm",
]
SCHEME_LABELS = {
    "digital_soft_lm": "Digital + Soft LM",
    "s7_uniform_soft_lm": "S^7 Uniform + Soft LM",
    "s7_weighted_soft_lm": "S^7 Weighted + Soft LM",
    "s7_antonym_soft_lm": "S^7 Antonym + Soft LM",
}
SCHEME_COLORS = {
    "digital_soft_lm": "#DC2626",
    "s7_uniform_soft_lm": "#0EA5A4",
    "s7_weighted_soft_lm": "#EA580C",
    "s7_antonym_soft_lm": "#7C3AED",
}


def _style(ax):
    ax.grid(True, alpha=0.25, linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.xaxis.label.set_size(9)
    ax.yaxis.label.set_size(9)


def plot_antonym_geometry(
    glove_angles: np.ndarray,
    weighted_angles: np.ndarray,
    antonym_angles: np.ndarray,
    out_path: Path,
) -> None:
    data = [np.asarray(glove_angles), np.asarray(weighted_angles), np.asarray(antonym_angles)]
    labels = ["GloVe\n(cosine)", "S^7 Weighted", "S^7 Antonym"]
    colors = ["#64748B", SCHEME_COLORS["s7_weighted_soft_lm"], SCHEME_COLORS["s7_antonym_soft_lm"]]
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    parts = ax.violinplot(
        data,
        positions=[1, 2, 3],
        widths=0.68,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )
    for body, color in zip(parts["bodies"], colors):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.22)
    rng = np.random.default_rng(0)
    for i, (arr, color) in enumerate(zip(data, colors), start=1):
        jitter = rng.normal(0.0, 0.045, size=len(arr))
        ax.scatter(
            i + jitter,
            arr,
            s=12,
            color=color,
            alpha=0.72,
            edgecolor="white",
            linewidth=0.3,
            zorder=3,
        )
        mean = float(np.mean(arr))
        ax.plot([i - 0.28, i + 0.28], [mean, mean], color=color, linewidth=2.2, zorder=4)
        ax.text(i, min(178.0, mean + 5.0), f"mean {mean:.1f}°", ha="center", fontsize=8, color=color, fontweight="bold")
    ax.axhline(120.0, color="#6B7280", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.axhline(160.0, color="#6B7280", linestyle=":", linewidth=1.0, alpha=0.5)
    ax.text(0.52, 121.5, "120° target", fontsize=7, color="#6B7280")
    ax.text(0.52, 161.5, "160°", fontsize=7, color="#6B7280")
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 182)
    ax.set_ylabel("Pairwise angular separation (degrees)")
    ax.set_title(
        "Antonym geometry: GloVe similarity vs. S^7 angular separation",
        fontsize=11.5,
        fontweight="bold",
    )
    _style(ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_polarity_and_flip_curves(M: dict, snrs: np.ndarray, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0), sharex=True)
    panels = [
        ("antonym_flip_rate", "Antonym flip rate (%)", lambda v: 100.0 * np.asarray(v), "A · Antonym flip rate (lower is better)", "lower"),
        ("polarity_preservation", "Adversarial polarity preservation (%)", lambda v: 100.0 * np.asarray(v), "B · Adversarial polarity preservation (higher is better)", "higher"),
    ]
    for ax, (metric, ylabel, scale, title, direction) in zip(axes, panels):
        for scheme in SCHEMES:
            color = SCHEME_COLORS[scheme]
            y_awgn = scale(M["awgn"]["adversarial"][scheme][metric])
            ax.plot(
                snrs, y_awgn, color=color, linestyle="-", marker="o",
                markersize=4.0, linewidth=1.9,
                label=f"{SCHEME_LABELS[scheme]} — AWGN",
            )
            y_ray = scale(M["rayleigh"]["adversarial"][scheme][metric])
            ax.plot(
                snrs, y_ray, color=color, linestyle="--", marker="s",
                markersize=3.2, linewidth=1.4, alpha=0.75,
                label=f"{SCHEME_LABELS[scheme]} — Rayleigh",
            )
        ax.set_xlabel("SNR (dB)  [Es/N0 per word]")
        ax.set_ylabel(ylabel)
        ax.set_xticks(snrs)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        if metric == "polarity_preservation":
            ax.set_ylim(-2, 100)
        else:
            ax.set_ylim(bottom=-1)
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=4, fontsize=6.5,
        frameon=False, bbox_to_anchor=(0.5, -0.01),
    )
    fig.suptitle(
        "Adversarial polarity & antonym flips across SNR (AWGN solid, Rayleigh dashed)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0.18, 1, 0.93))
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_regression_check(M: dict, snrs: np.ndarray, out_path: Path) -> None:
    idx = {float(s): i for i, s in enumerate(snrs)}
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))
    panels = [
        ("in_domain", "intent_accuracy", "In-Domain intent accuracy (%)", True, "In-Domain intent accuracy"),
        ("ood", "phrase_cosine", "OOD phrase semantic cosine", False, "OOD phrase cosine"),
    ]
    width = 0.19
    for ax, (corpus, metric, ylabel, pct, title) in zip(axes, panels):
        x = np.arange(2)
        for j, scheme in enumerate(SCHEMES):
            vals = []
            for snr in (6.0, 8.0):
                v = float(M["awgn"][corpus][scheme][metric][idx[snr]])
                vals.append(100.0 * v if pct else v)
            bars = ax.bar(
                x + (j - 1.5) * width,
                vals,
                width=width,
                color=SCHEME_COLORS[scheme],
                label=SCHEME_LABELS[scheme],
                edgecolor="white",
                linewidth=0.5,
            )
            for b, val in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    val + (1.2 if pct else 0.012),
                    f"{val:.1f}" if pct else f"{val:.2f}",
                    ha="center", va="bottom", fontsize=6.3,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(["6 dB", "8 dB"])
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 106 if pct else 1.08)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=4, fontsize=7.6,
        frameon=False, bbox_to_anchor=(0.5, -0.01),
    )
    fig.suptitle(
        "Regression check: S^7 Antonym preserves in-domain intent & OOD phrase cosine",
        fontsize=11.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0.14, 1, 0.93))
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
