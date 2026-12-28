"""Phase 3 plots: sub-cliff recovery curves and lambda ablation."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {
    "digital_raw": "#6B7280",
    "digital_soft_lm": "#EF4444",
    "s7_raw": "#2563EB",
    "s7_soft_lm": "#00A6A6",
    "digital_fec_raw": "#9CA3AF",
    "digital_fec_soft_lm": "#B45309",
}
LINESTYLES = {
    "digital_raw": "--",
    "digital_soft_lm": "-",
    "s7_raw": "--",
    "s7_soft_lm": "-",
    "digital_fec_raw": ":",
    "digital_fec_soft_lm": "-.",
}
MARKERS = {
    "digital_raw": "o",
    "digital_soft_lm": "X",
    "s7_raw": "s",
    "s7_soft_lm": "D",
    "digital_fec_raw": "v",
    "digital_fec_soft_lm": "^",
}
LABELS = {
    "digital_raw": "Digital (Raw)",
    "digital_soft_lm": "Digital + Soft LM",
    "s7_raw": "S^7 (Raw)",
    "s7_soft_lm": "S^7 + Soft LM",
    "digital_fec_raw": "Digital FEC (Raw)",
    "digital_fec_soft_lm": "Digital FEC + Soft LM",
}


def _style(ax):
    ax.grid(True, alpha=0.25, linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.xaxis.label.set_size(9)
    ax.yaxis.label.set_size(9)


def plot_subcliff_recovery(metrics: dict, snrs: np.ndarray, out_path: Path) -> None:
    panels = [
        ("exact", "Exact word recovery (%)", lambda v: 100.0 * np.asarray(v)),
        ("phrase_cosine", "Phrase semantic cosine", lambda v: np.asarray(v)),
        ("intent_accuracy", "Emergency intent accuracy (%)", lambda v: 100.0 * np.asarray(v)),
    ]
    keys = ["digital_raw", "digital_soft_lm", "s7_raw", "s7_soft_lm"]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), sharex=True)
    for ax, (metric, ylabel, scale) in zip(axes, panels):
        for key in keys:
            y = scale(metrics[key][metric])
            ax.plot(
                snrs,
                y,
                color=COLORS[key],
                linestyle=LINESTYLES[key],
                marker=MARKERS[key],
                markersize=4.5,
                linewidth=2.0,
                label=LABELS[key],
            )
        ax.set_xlabel("SNR (dB)  [Es/N0 per word, same as Phase 2]")
        ax.set_ylabel(ylabel)
        ax.set_xticks(snrs)
        _style(ax)
        if metric == "phrase_cosine":
            ax.set_ylim(-0.02, 1.04)
        else:
            ax.set_ylim(-2, 104)
    axes[0].set_title("A · Exact word recovery", fontsize=10, fontweight="bold")
    axes[1].set_title("B · Phrase meaning preservation", fontsize=10, fontweight="bold")
    axes[2].set_title("C · Emergency intent recovery", fontsize=10, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        fontsize=8.5,
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.suptitle(
        "Sub-cliff semantic recovery: soft-decision S^7 + LM vs. digital baselines",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0.13, 1, 0.93))
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_lambda_ablation(
    ablation: dict,
    lambdas: list[float],
    best_lambda: float,
    out_path: Path,
) -> None:
    metrics = [
        ("phrase_cosine", "Phrase semantic cosine", lambda v: v),
        ("exact", "Exact recovery (%)", lambda v: 100.0 * v),
        ("intent_accuracy", "Intent accuracy (%)", lambda v: 100.0 * v),
    ]
    snrs = [k for k in sorted(ablation.keys(), key=float) if float(k) in (4.0, 6.0)]
    fig, axes = plt.subplots(len(snrs), len(metrics), figsize=(13.5, 6.4), sharex=True)
    if len(snrs) == 1:
        axes = np.asarray([axes])
    keys = ["s7_soft_lm", "digital_soft_lm"]
    for r, snr in enumerate(snrs):
        for c, (metric, ylabel, scale) in enumerate(metrics):
            ax = axes[r, c]
            for key in keys:
                y = [
                    scale(ablation[snr][str(lam)][key][metric])
                    for lam in lambdas
                ]
                ax.plot(
                    lambdas,
                    y,
                    color=COLORS[key],
                    marker=MARKERS[key],
                    linewidth=1.9,
                    markersize=4.5,
                    label=LABELS[key],
                )
            ax.axvline(best_lambda, color="#059669", linestyle=":", linewidth=1.2, alpha=0.8)
            ax.set_xticks(lambdas)
            ax.set_xticklabels([f"{lam:g}" for lam in lambdas])
            ax.tick_params(labelbottom=True)
            ax.set_xlabel("LM weight lambda")
            ax.set_ylabel(ylabel)
            _style(ax)
            if c == 0:
                ax.set_title(f"{float(snr):.0f} dB", fontsize=11, fontweight="bold", loc="left")
            if r == 0:
                ax.set_title(
                    (ax.get_title() + " — " if ax.get_title() else "") + ylabel,
                    fontsize=9.5,
                    loc="right",
                )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        fontsize=9,
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.suptitle(
        f"LM weight lambda ablation at 4 and 6 dB (green dotted = selected lambda={best_lambda:g})",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0.11, 1, 0.94))
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
