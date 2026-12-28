"""Publication-ready plots for the Phase 2 semantic communications benchmark."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    "circle_s1": "#6C757D",
    "rigid_s2": "#9B5DE5",
    "learned_s2": "#00A6A6",
    "learned_s3": "#F4A261",
    "learned_s7": "#2563EB",
    "digital_uncoded": "#EF4444",
    "digital_fec": "#111827",
    "ascii_uncoded": "#B45309",
}
LINESTYLES = {
    "digital_uncoded": "--",
    "digital_fec": "-.",
    "ascii_uncoded": ":",
}
MARKERS = {
    "circle_s1": "o",
    "rigid_s2": "s",
    "learned_s2": "D",
    "learned_s3": "^",
    "learned_s7": "P",
    "digital_uncoded": "x",
    "digital_fec": "+",
    "ascii_uncoded": "v",
}


def _style_axis(ax):
    ax.grid(True, alpha=0.25, linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.xaxis.label.set_size(9)
    ax.yaxis.label.set_size(9)


def _line_style(key: str) -> dict:
    return {
        "color": PALETTE.get(key, "#333333"),
        "linestyle": LINESTYLES.get(key, "-"),
        "marker": MARKERS.get(key, "o"),
        "markersize": 4,
        "linewidth": 1.8,
        "label": key,
    }


def _cliff_bounds(curves: dict, snr_db: np.ndarray) -> tuple[float, float]:
    exact = np.asarray(curves["digital_uncoded"]["exact"], dtype=float)
    idx_low = np.flatnonzero(exact < 0.10)
    idx_high = np.flatnonzero(exact >= 0.90)
    lo = float(snr_db[idx_low[-1] + 1]) if len(idx_low) and (idx_low[-1] + 1 < len(snr_db)) else float(snr_db[0])
    hi = float(snr_db[idx_high[0]]) if len(idx_high) else float(snr_db[-1])
    if hi <= lo:
        hi = min(float(snr_db[-1]), lo + 4.0)
    return lo, hi


def plot_cliff_effect(
    curves: dict,
    scheme_metadata: dict,
    snr_db: np.ndarray,
    key_snrs: dict,
    out_path: Path,
) -> None:
    cliff_lo, cliff_hi = _cliff_bounds(curves, snr_db)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), sharex=True, sharey=True)
    panels = [
        ("semantic_cosine", "Word-level semantic cosine"),
        ("phrase_cosine", "Phrase-level mean-pooled cosine"),
    ]
    for ax, (metric, ylabel) in zip(axes, panels):
        ax.axvspan(
            cliff_lo - 1.0,
            cliff_hi + 1.0,
            color="#FDE68A",
            alpha=0.35,
            zorder=0,
            label="Digital cliff zone",
        )
        ax.axvline(key_snrs["just_below"], color="#991B1B", linestyle=":", linewidth=1.0, alpha=0.7)
        for key, res in curves.items():
            style = _line_style(key)
            style["label"] = scheme_metadata[key]["name"]
            ax.plot(snr_db, res[metric], **style)
        ax.set_xlabel("SNR (dB)  [Es/N0 per word]")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel.split(" cosine")[0], fontsize=10, fontweight="bold")
        ax.set_ylim(-0.04, 1.04)
        ax.set_xlim(float(snr_db[0]), float(snr_db[-1]))
        _style_axis(ax)
        if metric == "semantic_cosine":
            ax.text(
                cliff_lo + 0.2,
                0.04,
                "Digital cliff zone",
                fontsize=8,
                color="#92400E",
                fontweight="bold",
            )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        fontsize=7.5,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(
        "Beating the digital cliff: semantic constellations vs. uncoded/FEC digital baselines",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0.14, 1, 0.93))
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def plot_exact_vs_semantic(
    curves: dict,
    scheme_metadata: dict,
    snr_db: np.ndarray,
    tradeoff_snr: float,
    out_path: Path,
) -> None:
    idx = int(np.argmin(np.abs(snr_db - tradeoff_snr)))
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    for key, res in curves.items():
        meta = scheme_metadata[key]
        top6 = float(meta.get("top6_neighbor_cosine", 0.0))
        exact = 100.0 * float(res["exact"][idx])
        # Digital baselines are semantic-blind: put them at x=0 with annotation.
        is_digital = meta.get("kind") == "digital"
        x = 0.0 if is_digital else top6
        style = _line_style(key)
        unfilled = style["marker"] in ("x", "+")
        scatter_kw = {}
        if not unfilled:
            scatter_kw = {"edgecolor": "white", "linewidth": 0.8}
        ax.scatter(
            x,
            exact,
            s=70 if not is_digital else 55,
            color=style["color"],
            marker=style["marker"],
            zorder=3,
            label=meta["name"],
            **scatter_kw,
        )
        # Manual small label offsets avoid overlap in the crowded lower-left.
        label = key.replace("learned_", "L-").replace("digital_", "D-").replace("_", " ")
        if key == "digital_fec":
            offset = (0.014, -4.5)
        elif key == "digital_uncoded":
            offset = (0.014, -12.0)
        elif key == "ascii_uncoded":
            offset = (0.012, -8.0)
        elif key == "learned_s7":
            offset = (0.012, 1.0)
        elif key == "learned_s3":
            offset = (0.012, 3.0)
        elif key == "rigid_s2":
            offset = (-0.012, 5.0)
        elif key == "learned_s2":
            offset = (0.012, 3.5)
        else:
            offset = (0.012, -6.0)
        ax.annotate(
            label,
            (x, exact),
            xytext=(x + offset[0], exact + offset[1]),
            fontsize=7.3,
            color=style["color"],
            ha="left" if offset[0] >= 0 else "right",
        )
    ax.set_xlabel("Top-6 geometric-neighbour embedding cosine (semantic quality)")
    ax.set_ylabel(f"Exact word recovery at {snr_db[idx]:.0f} dB (%)")
    ax.set_title(
        "Exact recovery vs. semantic neighbourhood quality (higher-right is better)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.set_xlim(-0.05, 0.70)
    ax.set_ylim(-5, 105)
    _style_axis(ax)
    ax.axvline(0.0, color="#9CA3AF", linewidth=0.6, alpha=0.5)
    ax.text(
        0.385,
        33,
        "Phase 1 trade-off: rigid Fibonacci sphere\n"
        "traded semantic neighbourhoods for spacing.\n"
        "Learned S3 / S7 move up and right, breaking it;\n"
        "digital baselines (x = 0) are semantic-blind.",
        fontsize=7.5,
        color="#374151",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F9FAFB", edgecolor="#D1D5DB", alpha=0.9),
    )
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        fontsize=6.9,
        frameon=False,
        bbox_to_anchor=(0.5, 0.0),
    )
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_constellation_viz(
    constellation,
    vocab,
    out_path: Path,
) -> dict:
    """Two-view 3D scatter of learned S^2 colored by semantic clusters."""
    labels, names = vocab.semantic_clusters(n_clusters=7, seed=0)
    pos = constellation.positions
    k = len(names)
    cmap = plt.get_cmap("tab10")
    fig = plt.figure(figsize=(12.0, 5.8))
    reps: dict[int, str] = {}
    for ci in range(k):
        ids = np.flatnonzero(labels == ci)
        if len(ids) == 0:
            continue
        base_name = names[ci].split("-")[0]
        candidates = [
            w
            for w in vocab.categories.get(base_name, [])
            if vocab.word_to_index.get(w) in set(ids.tolist())
        ]
        if candidates:
            reps[ci] = candidates[0]
        else:
            reps[ci] = vocab.words[ids[0]]

    for panel, (elev, azim, side) in enumerate([(22, 35, 1.0), (-22, 215, -1.0)]):
        ax = fig.add_subplot(1, 2, panel + 1, projection="3d")
        # Show the camera-facing hemisphere in each panel; together the two
        # opposite 3D views cover the full sphere without back-side overplot.
        elev_r, azim_r = np.deg2rad(elev), np.deg2rad(azim)
        view_dir = np.array(
            [
                np.cos(elev_r) * np.cos(azim_r),
                np.cos(elev_r) * np.sin(azim_r),
                np.sin(elev_r),
            ]
        )
        facing = side * (pos @ view_dir)
        for ci in range(k):
            ids = np.flatnonzero((labels == ci) & (facing >= -0.03))
            if len(ids) == 0:
                continue
            ax.scatter(
                pos[ids, 0],
                pos[ids, 1],
                pos[ids, 2],
                s=7.0,
                alpha=0.88,
                color=cmap(ci % 10),
                label=f"{names[ci]} (n={(labels == ci).sum()})",
                depthshade=True,
                linewidths=0,
            )
            all_ids = np.flatnonzero(labels == ci)
            center = pos[all_ids].mean(axis=0)
            if np.linalg.norm(center) > 1e-6:
                center = center / np.linalg.norm(center)
                if side * float(center @ view_dir) > 0.05:
                    center = center * 1.06
                    ax.text(
                        center[0],
                        center[1],
                        center[2],
                        reps[ci],
                        fontsize=7,
                        color=cmap(ci % 10),
                        ha="center",
                        fontweight="bold",
                    )
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(-1.05, 1.05)
        ax.set_zlim(-1.05, 1.05)
        ax.set_box_aspect((1, 1, 1))
        ax.set_xlabel("x", fontsize=8)
        ax.set_ylabel("y", fontsize=8)
        ax.set_zlabel("z", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.view_init(elev=elev, azim=azim)
        ax.set_title("front hemisphere" if panel == 0 else "back hemisphere", fontsize=9)
    fig.suptitle(
        "Learned semantic S^2 constellation colored by embedding cluster",
        fontsize=12,
        fontweight="bold",
        y=0.97,
    )
    handles, legend_labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        ncol=4,
        fontsize=7.5,
        frameon=False,
        bbox_to_anchor=(0.5, 0.0),
    )
    fig.tight_layout(rect=(0, 0.11, 1, 0.93))
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return {"cluster_names": names, "cluster_sizes": [int((labels == i).sum()) for i in range(k)]}


def save_all_plots(
    curves: dict,
    scheme_metadata: dict,
    constellations: dict,
    vocab,
    snr_db: np.ndarray,
    key_snrs: dict,
    tradeoff_snr: float,
    out_dir: Path,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_cliff_effect(curves, scheme_metadata, snr_db, key_snrs, out_dir / "cliff_effect_comparison.png")
    plot_exact_vs_semantic(
        curves, scheme_metadata, snr_db, tradeoff_snr, out_dir / "exact_vs_semantic_tradeoff.png"
    )
    viz_info = plot_constellation_viz(
        constellations["learned_s2"], vocab, out_dir / "constellation_viz.png"
    )
    return viz_info
