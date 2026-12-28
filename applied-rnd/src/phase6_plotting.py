"""Phase 6 plots: Zipf scaling, manifold phase transition, collapse dynamics."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

N_COLORS = ["#2563EB", "#EA580C", "#16A34A"]
SNR_COLORS = {"4": "#7C3AED", "6": "#EA580C", "8": "#0EA5A4"}


def _style(ax):
    ax.grid(True, alpha=0.25, linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.xaxis.label.set_size(9)
    ax.yaxis.label.set_size(9)


def plot_zipf_scaling_law(hypA: dict, out_path: Path) -> None:
    rows = hypA["results"]
    fits = hypA["fits"]
    ns = np.asarray([r["N"] for r in rows], dtype=np.float64)
    neff = np.asarray([r["participation_ratio"] for r in rows], dtype=np.float64)
    mass95 = np.asarray([r["mass95_vocab"] for r in rows], dtype=np.float64)
    err6 = np.asarray([r["semantic_error_6dB"] for r in rows], dtype=np.float64)
    err8 = np.asarray([r["semantic_error_8dB"] for r in rows], dtype=np.float64)
    grid = np.geomspace(ns.min(), ns.max(), 200)
    ln_grid = np.log(grid)

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.8))
    ax = axes[0]
    ax.plot(ns, neff, "o-", color="#2563EB", linewidth=2.0, label="Zipf participation N_eff")
    ax.plot(ns, mass95, "s--", color="#64748B", linewidth=1.7, label="95% probability-mass vocab")
    f_neff = fits["participation_ratio"]
    ax.plot(
        grid,
        f_neff["log_squared"]["a"] + f_neff["log_squared"]["b"] * ln_grid**2,
        "-", color="#16A34A", linewidth=1.8,
        label=f"(ln N)^2 fit (R²={f_neff['log_squared']['r2']:.3f})",
    )
    ax.plot(
        grid,
        f_neff["linear"]["c"] * grid,
        ":", color="#DC2626", linewidth=1.8,
        label=f"linear fit (R²={f_neff['linear']['r2']:.3f})",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Vocabulary size N (log scale)")
    ax.set_ylabel("Effective vocabulary size (log scale)")
    ax.set_title("Effective vocabulary scaling", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.2, frameon=False, loc="upper left")
    _style(ax)

    ax = axes[1]
    ax.plot(ns, 100 * err6, "o-", color="#2563EB", linewidth=2.0, label="Semantic error @ 6 dB")
    ax.plot(ns, 100 * err8, "s--", color="#0EA5A4", linewidth=1.7, label="Semantic error @ 8 dB")
    f_err = fits["semantic_error_6dB"]
    ax.plot(
        grid,
        100 * (f_err["log_squared"]["a"] + f_err["log_squared"]["b"] * ln_grid**2),
        "-", color="#16A34A", linewidth=1.8,
        label=f"(ln N)^2 fit 6 dB (R²={f_err['log_squared']['r2']:.3f})",
    )
    ax.plot(
        grid,
        100 * (f_err["linear"]["c"] * grid),
        ":", color="#DC2626", linewidth=1.8,
        label=f"linear fit 6 dB (R²={f_err['linear']['r2']:.3f})",
    )
    ax.set_xscale("log")
    ax.set_xlabel("Vocabulary size N (log scale)")
    ax.set_ylabel("Empirical semantic error rate (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Semantic error under fixed SNR", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.2, frameon=False, loc="lower right")
    _style(ax)

    fig.suptitle(
        "Hypothesis A — Zipf effective vocabulary and semantic error scaling",
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_manifold_phase_transition(hypB: dict, out_path: Path) -> None:
    res = hypB["results"]
    ns = sorted((int(k) for k in res.keys()))
    dims = sorted({int(r["sphere_dim"]) for rows in res.values() for r in rows})
    dim_labels = [f"S^{d}" for d in dims]
    panels = [
        ("top6_neighbor_cosine", "Top-6 semantic neighbour cosine"),
        ("mean_nearest_angle_deg", "Mean nearest-neighbour angle (deg)"),
        ("phrase_cosine_6dB", "6 dB phrase semantic cosine"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))
    for ax, (metric, ylabel) in zip(axes, panels):
        for ci, n in enumerate(ns):
            rows = sorted(res[str(n)], key=lambda r: r["sphere_dim"])
            xs = [r["sphere_dim"] for r in rows]
            ys = [float(r[metric]) for r in rows]
            color = N_COLORS[ci % len(N_COLORS)]
            ax.plot(xs, ys, marker="o", linewidth=1.9, markersize=5, color=color, label=f"N={n:,}")
            dstar = hypB["critical_dims"][str(n)]["d_star"]
            if dstar in xs:
                val = ys[xs.index(dstar)]
                ax.scatter([dstar], [val], marker="*", s=150, color=color, edgecolor="black", linewidth=0.5, zorder=5)
        ax.set_xscale("log", base=2)
        ax.set_xticks(dims)
        ax.set_xticklabels(dim_labels)
        ax.set_xlabel("Hypersphere S^d")
        ax.set_ylabel(ylabel)
        _style(ax)
    axes[0].set_title("Semantic fidelity", fontsize=10.3, fontweight="bold")
    axes[1].set_title("Geometric guard band", fontsize=10.3, fontweight="bold")
    axes[2].set_title("Sub-cliff phrase meaning", fontsize=10.3, fontweight="bold")
    axes[0].legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.suptitle(
        "Hypothesis B — (N, S^d) dimensional phase transition (stars = critical d*(N))",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_collapse_dynamics(collapse: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9))
    ax = axes[0]
    for snr_key, data in sorted(collapse["per_snr"].items(), key=lambda kv: float(kv[0])):
        color = SNR_COLORS.get(snr_key, "#333333")
        h_byte = data["entropy_byte_by_pos"]
        h_gate = data["entropy_gate_by_pos"]
        xs = np.arange(1, len(h_byte) + 1)
        yb = np.asarray([np.nan if v is None else v for v in h_byte], dtype=float)
        yg = np.asarray([np.nan if v is None else v for v in h_gate], dtype=float)
        ax.plot(xs, yb, linestyle="--", color=color, marker="o", markersize=3.5, linewidth=1.4, alpha=0.8, label=f"{snr_key} dB — c_byte")
        ax.plot(xs, yg, linestyle="-", color=color, marker="D", markersize=3.5, linewidth=2.0, label=f"{snr_key} dB — c_gate")
    ax.set_xlabel("Sentence position t (words)")
    ax.set_ylabel("Context entropy H(P_t) (bits)")
    ax.set_title("A · c_byte → c_gate entropy collapse trajectory", fontsize=10.3, fontweight="bold")
    ax.legend(fontsize=6.8, frameon=False, ncol=2)
    _style(ax)

    ax = axes[1]
    lengths = np.asarray(collapse["pooled_residences"], dtype=float)
    uniq = np.unique(lengths)
    ccdf = np.asarray([np.mean(lengths >= l) for l in uniq])
    ax.loglog(uniq, ccdf, "o-", color="#2563EB", linewidth=1.8, markersize=5, label="Observed CCDF (pooled)")
    fit = collapse["pooled_tail_fit"]
    grid = np.linspace(1.0, float(uniq.max()) if len(uniq) else 3.0, 100)
    if fit.get("power_law", {}).get("ccdf_exponent_beta") is not None:
        pl = fit["power_law"]
        y_pl = np.exp(pl["intercept"]) * np.power(grid, -pl["ccdf_exponent_beta"])
        ax.loglog(grid, y_pl, "--", color="#EA580C", linewidth=1.8,
                  label=f"power-law slope β={pl['ccdf_exponent_beta']:.2f} (R²={pl['r2_log_ccdf']:.2f})")
    if fit.get("exponential", {}).get("decay_lambda") is not None:
        ex = fit["exponential"]
        y_ex = np.exp(ex["intercept"] - ex["decay_lambda"] * grid)
        ax.loglog(grid, y_ex, ":", color="#16A34A", linewidth=1.8,
                  label=f"exponential λ={ex['decay_lambda']:.2f} (R²={ex['r2_semilog_ccdf']:.2f})")
    ax.set_xlabel("Attractor residence length (words, log scale)")
    ax.set_ylabel("CCDF P(L ≥ x) (log scale)")
    ax.set_title("B · Semantic attractor residence-time distribution", fontsize=10.3, fontweight="bold")
    if fit:
        ax.text(
            0.04, 0.06,
            f"n={fit.get('n_obs', 0)}, CV={fit.get('cv', 0):.2f}, preferred={fit.get('preferred_tail', '-')}",
            transform=ax.transAxes, fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#F9FAFB", edgecolor="#D1D5DB"),
        )
    ax.legend(fontsize=7.0, frameon=False, loc="upper right")
    _style(ax)
    fig.suptitle(
        "Hypothesis C — c_byte → c_gate → c_bit collapse dynamics",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
