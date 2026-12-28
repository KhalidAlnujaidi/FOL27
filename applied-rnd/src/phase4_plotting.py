"""Phase 4 plots: fading vs AWGN, OOD/adversarial, weighted-S7 ablation."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCHEME_LABELS = {
    "digital_soft_lm": "Digital + Soft LM",
    "s7_uniform_soft_lm": "S^7 Uniform + Soft LM",
    "s7_weighted_soft_lm": "S^7 Weighted + Soft LM",
}
SCHEME_COLORS = {
    "digital_soft_lm": "#DC2626",
    "s7_uniform_soft_lm": "#0EA5A4",
    "s7_weighted_soft_lm": "#EA580C",
}


def _style(ax):
    ax.grid(True, alpha=0.25, linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.xaxis.label.set_size(9)
    ax.yaxis.label.set_size(9)


def plot_fading_vs_awgn(A: dict, B: dict, snrs: np.ndarray, out_path: Path) -> None:
    conditions = [
        ("awgn", "AWGN", "-", 2.0, 1.0),
        ("rayleigh", "Rayleigh", "--", 1.8, 0.9),
        ("rayleigh_burst", "Rayleigh + Burst", ":", 1.6, 0.65),
    ]
    schemes = ["digital_soft_lm", "s7_uniform_soft_lm", "s7_weighted_soft_lm"]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0), sharex=True)
    for ax, (metric, ylabel, scale) in zip(
        axes,
        [
            ("intent_accuracy", "Emergency intent accuracy (%)", lambda v: 100.0 * np.asarray(v)),
            ("phrase_cosine", "Phrase semantic cosine", lambda v: np.asarray(v)),
        ],
    ):
        for scheme in schemes:
            color = SCHEME_COLORS[scheme]
            for cond, cond_name, ls, lw, alpha in conditions:
                source = A["in_domain"] if cond == "awgn" else B[cond]
                y = scale(source[scheme][metric])
                ax.plot(
                    snrs,
                    y,
                    color=color,
                    linestyle=ls,
                    linewidth=lw,
                    alpha=alpha,
                    marker="o" if cond == "awgn" else None,
                    markersize=3.5,
                    label=f"{SCHEME_LABELS[scheme]} — {cond_name}",
                )
        ax.set_xlabel("SNR (dB) [Es/N0 per word]")
        ax.set_ylabel(ylabel)
        ax.set_xticks(snrs)
        _style(ax)
        if metric == "intent_accuracy":
            ax.set_ylim(-2, 102)
        else:
            ax.set_ylim(-0.02, 1.03)
    axes[0].set_title("Emergency intent recovery", fontsize=10.5, fontweight="bold")
    axes[1].set_title("Phrase meaning preservation", fontsize=10.5, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        fontsize=6.8,
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.suptitle(
        "AWGN vs. Rayleigh flat fading and burst deep-fade (known CSI receiver)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0.17, 1, 0.93))
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_ood_and_adversarial(A: dict, snrs: np.ndarray, out_path: Path) -> None:
    schemes = ["digital_soft_lm", "s7_uniform_soft_lm", "s7_weighted_soft_lm"]
    idx = {float(s): i for i, s in enumerate(snrs)}
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))

    # Left: In-Domain vs OOD phrase cosine at 6 and 8 dB.
    ax = axes[0]
    groups = [
        ("in_domain", 6.0, "In-domain 6 dB"),
        ("in_domain", 8.0, "In-domain 8 dB"),
        ("ood", 6.0, "OOD 6 dB"),
        ("ood", 8.0, "OOD 8 dB"),
    ]
    x = np.arange(len(groups))
    width = 0.24
    for j, scheme in enumerate(schemes):
        vals = [
            float(A[setname][scheme]["phrase_cosine"][idx[snr]])
            for setname, snr, _ in groups
        ]
        ax.bar(
            x + (j - 1) * width,
            vals,
            width=width,
            color=SCHEME_COLORS[scheme],
            label=SCHEME_LABELS[scheme],
            edgecolor="white",
            linewidth=0.6,
        )
        for xi, val in zip(x + (j - 1) * width, vals):
            ax.text(xi, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=6.3)
    ax.set_xticks(x)
    ax.set_xticklabels([g[2] for g in groups], fontsize=7.5)
    ax.set_ylim(0, 1.06)
    ax.set_ylabel("Phrase semantic cosine")
    ax.set_title("In-Domain vs. OOD generalization", fontsize=10.5, fontweight="bold")
    _style(ax)

    # Right: Adversarial polarity preservation at 6 and 8 dB.
    ax = axes[1]
    groups2 = [6.0, 8.0]
    x2 = np.arange(len(groups2))
    for j, scheme in enumerate(schemes):
        vals = [
            100.0 * float(A["adversarial"][scheme]["polarity_preservation"][idx[s]])
            for s in groups2
        ]
        ax.bar(
            x2 + (j - 1) * width,
            vals,
            width=width,
            color=SCHEME_COLORS[scheme],
            label=SCHEME_LABELS[scheme],
            edgecolor="white",
            linewidth=0.6,
        )
        for xi, val in zip(x2 + (j - 1) * width, vals):
            ax.text(xi, val + 1.5, f"{val:.1f}", ha="center", va="bottom", fontsize=6.3)
    ax.set_xticks(x2)
    ax.set_xticklabels([f"{s:.0f} dB" for s in groups2])
    ax.set_ylim(0, 106)
    ax.set_ylabel("Negation / polarity preservation (%)")
    ax.set_title("Adversarial polarity preservation", fontsize=10.5, fontweight="bold")
    _style(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        fontsize=8.2,
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.suptitle(
        "OOD & adversarial stress test with Phase 3 soft-decision LM receiver",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0.14, 1, 0.93))
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_weighted_s7_ablation(C: dict, snrs: np.ndarray, margin: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.8))
    ax = axes[0]
    styles = [
        ("s7_uniform_soft_lm", "critical_exact", "Uniform S^7 — critical", "#2563EB", "--", 1.8),
        ("s7_uniform_soft_lm", "noncritical_exact", "Uniform S^7 — non-critical", "#60A5FA", "--", 1.6),
        ("s7_weighted_soft_lm", "critical_exact", "Weighted S^7 — critical", "#EA580C", "-", 2.1),
        ("s7_weighted_soft_lm", "noncritical_exact", "Weighted S^7 — non-critical", "#F59E0B", ":", 1.7),
    ]
    for scheme, metric, label, color, ls, lw in styles:
        y = 100.0 * np.asarray(C[scheme][metric])
        ax.plot(snrs, y, color=color, linestyle=ls, linewidth=lw, marker="o", markersize=3.5, label=label)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Exact word recovery (%)")
    ax.set_xticks(snrs)
    ax.set_ylim(-2, 102)
    ax.set_title("Critical vs. non-critical word recovery", fontsize=10.5, fontweight="bold")
    _style(ax)

    ax = axes[1]
    for scheme, label, color in (
        ("s7_uniform_soft_lm", "Uniform S^7 phrase cosine", "#2563EB"),
        ("s7_weighted_soft_lm", "Weighted S^7 phrase cosine", "#EA580C"),
    ):
        y = np.asarray(C[scheme]["phrase_cosine"])
        ax.plot(snrs, y, color=color, linewidth=2.0, marker="o", markersize=4, label=label)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Phrase semantic cosine")
    ax.set_xticks(snrs)
    ax.set_ylim(-0.02, 1.04)
    ax.set_title("Overall phrase meaning (safety-vs-density trade-off)", fontsize=10.5, fontweight="bold")
    _style(ax)
    ax.text(
        0.03,
        0.95,
        f"Critical mean NN margin: "
        f"{margin['uniform']['critical']['mean_deg']:.1f}° → "
        f"{margin['weighted']['critical']['mean_deg']:.1f}° "
        f"(+{margin['critical_mean_margin_gain_deg']:.1f}°)",
        transform=ax.transAxes,
        fontsize=7.5,
        va="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF7ED", edgecolor="#FDBA74"),
    )
    handles, labels = axes[0].get_legend_handles_labels()
    handles2, labels2 = axes[1].get_legend_handles_labels()
    fig.legend(
        handles + handles2,
        labels + labels2,
        loc="lower center",
        ncol=3,
        fontsize=7.2,
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.suptitle(
        "Importance-weighted S^7 constellation: safety-vs-density ablation",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0.15, 1, 0.93))
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
