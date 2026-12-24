"""Matplotlib figures rebuilt from the verified result objects.

The functions return figures and never write files unless a ``path`` is given.
Figures correspond to the final manuscript numbers: 7 theta panels (Fig. 5),
updated Borda overlay (Fig. 8), corrected cross-method matrices (Fig. 12), and
aggregation comparison with independent-threshold agreement (Fig. 13).
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from .aggregation import AggregationComparisonResult
from .comparison import ManuscriptComparison
from .pipeline import EvaluationResult
from .sensitivity import ThetaSensitivityResult

CLASS_COLORS = {1: "#4C78A8", 2: "#F58518", 3: "#54A24B", 4: "#E45756", 5: "#72B7B2", 6: "#B279A2", 7: "#EECA3B"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _save(fig, path: str | Path, dpi: int = 300):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    return path.with_suffix(".png")


def theta_classification(result: ThetaSensitivityResult, path: str | Path | None = None):
    """Seven-panel classification figure (Fig. 5), including theta=0.2."""
    plt = _plt()
    fig, axes = plt.subplots(2, 4, figsize=(24, 11.2), dpi=180)
    axes = axes.ravel()
    thetas = list(result.scores.columns)
    names = list(result.scores.index)
    y = np.arange(len(names))
    for ax, key in zip(axes[:len(thetas)], thetas):
        scores = result.scores[key].to_numpy(float)
        labels = result.labels[key].astype(str).tolist()
        levels = np.asarray([int(x.replace("KB", "")) for x in labels])
        for i in range(len(names)):
            color = CLASS_COLORS[int(levels[i])]
            ax.hlines(y[i], 0, scores[i], color=color, lw=1.7, zorder=1)
            ax.scatter([scores[i]], [y[i]], s=40, color=color, edgecolor="#333333", linewidth=.45, zorder=3)
            ax.text(scores[i] + .0018, y[i], labels[i], va="center", ha="left", fontsize=7.2)
        ax.axvline(0, color="#444444", lw=.8)
        bound = sorted(round((7 - k) / 7.0 * max(scores), 4) for k in range(1, 7)) + [max(scores)]
        for x in bound:
            ax.axvline(x, color="#888888", lw=.55, ls="--", alpha=.65)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=7.5)
        ax.set_ylim(-.8, len(names) - .2)
        lo = min(-.043, float(np.min(scores)) - .012)
        hi = max(.086, float(np.max(scores)) + .016)
        ax.set_xlim(lo, hi)
        ax.tick_params(axis="x", labelsize=7.5)
        ax.grid(axis="y", ls=":", color="#cccccc", alpha=.45)
        ax.set_title(f"θ = {key}\nPB = [{', '.join(f'{x:.4f}' for x in bound)}]", fontsize=9.2, fontweight="bold", pad=5)
        ax.set_xlabel("Score", fontsize=8.5)
    if len(thetas) < len(axes):
        legend_ax = axes[-1]
        legend_ax.axis("off")
        from matplotlib.patches import Patch
        legend_ax.legend(handles=[Patch(facecolor=CLASS_COLORS[k], label=f"KB{k}") for k in range(1, 8)], title="Class", loc="center", ncol=2, frameon=False, fontsize=10, title_fontsize=12)
    fig.tight_layout()
    if path is not None:
        _save(fig, path, dpi=220)
    return fig


def distance_closeness(comparison: ManuscriptComparison, main: EvaluationResult, path: str | Path | None = None):
    """Positive/negative ideal distances, closeness and current Borda overlay (Fig. 8)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 6), dpi=160)
    d = comparison.top_distances
    x = np.arange(1, len(d) + 1)
    ax.plot(x, d["PositiveIdealDistance"].to_numpy(float), "-o", label="Positive Ideal Distance", lw=1.5, ms=4)
    ax.plot(x, d["NegativeIdealDistance"].to_numpy(float), "--s", label="Negative Ideal Distance", lw=1.5, ms=4)
    ax.plot(x, d["Closeness"].to_numpy(float), "-.^", label="Closeness Coefficient", lw=1.5, ms=4)
    ax.plot(x, np.asarray(main.borda_values, float), ":*", label="TODIM_MULTIMOORA", lw=1.6, ms=5)
    ax.axhline(0, color="#555555", lw=.6)
    ax.set_xticks(x)
    ax.set_xlabel("Stud")
    ax.set_ylabel("Value")
    ax.grid(True, alpha=.3)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.16), ncol=2, fontsize=9, frameon=False)
    fig.tight_layout()
    if path is not None:
        _save(fig, path, dpi=220)
    return fig


def comparison_matrices(comparison: ManuscriptComparison, path: str | Path | None = None):
    """Corrected 2x2 Spearman/tau/reversal/Top-5 matrices (Fig. 12)."""
    plt = _plt()
    labels = list(comparison.matrices["spearman"].index)
    specs = [
        ("spearman", "(a) Spearman rank correlation", "{:.3f}"),
        ("kendall", "(b) Kendall tau-b", "{:.3f}"),
        ("reversal", "(c) Strict pairwise rank reversals (%)", "{:.1f}"),
        ("top5", "(d) Top-5 Jaccard similarity", "{:.3f}"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=180)
    for ax, (key, title, fmt) in zip(axes.ravel(), specs):
        data = comparison.matrices[key].to_numpy(float)
        if key == "reversal":
            image = ax.imshow(data, cmap="Blues_r", vmin=0, vmax=max(12, data.max()))
        else:
            image = ax.imshow(data, cmap="Blues", vmin=min(data.min(), .4), vmax=1.0)
        ax.set_xticks(range(len(labels)), labels, fontsize=11)
        ax.set_yticks(range(len(labels)), labels, fontsize=11)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
        for i in range(len(labels)):
            for j in range(len(labels)):
                value = data[i, j]
                color = "white" if ((key == "reversal" and value < 10.1) or (key != "reversal" and value > .86)) else "#102A43"
                ax.text(j, i, fmt.format(value), ha="center", va="center", fontsize=11, color=color, fontweight="bold")
        ax.set_xticks(np.arange(-.5, len(labels), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(labels), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2.5)
        ax.tick_params(which="minor", length=0)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.tight_layout()
    if path is not None:
        _save(fig, path, dpi=220)
    return fig


def aggregation_comparison(result: AggregationComparisonResult, path: str | Path | None = None):
    """Corrected three-panel aggregation figure (Fig. 13)."""
    plt = _plt()
    ranks = result.rankings
    metrics = result.metrics
    strategy = list(ranks.columns)
    rank_array = ranks.to_numpy(float)
    fig = plt.figure(figsize=(24, 10.5), dpi=150, facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.45, 1.45], wspace=.34, left=.045, right=.985, top=.94, bottom=.14)
    ax0 = fig.add_subplot(gs[0, 0])
    # Rank 1 is best: green; rank 20 worst: red. Keep the exact average ranks.
    image = ax0.imshow(rank_array, aspect="auto", cmap="RdYlGn_r", vmin=1, vmax=len(ranks))
    for i in range(rank_array.shape[0]):
        for j in range(rank_array.shape[1]):
            value = rank_array[i, j]
            text = f"{value:.1f}" if abs(value - round(value)) > .01 else str(int(round(value)))
            ax0.text(j, i, text, ha="center", va="center", fontsize=9.5, color="#111111")
    ax0.set_xticks(range(len(strategy)), strategy, fontsize=11)
    ax0.set_yticks(range(len(ranks)), ranks.index, fontsize=9)
    ax0.set_xlabel("Aggregation strategy", fontsize=11)
    ax0.set_ylabel("Learner", fontsize=11)
    ax0.set_title("(a) Learner average ranks by aggregation strategy", fontsize=13, fontweight="bold", pad=11)
    cb = fig.colorbar(image, ax=ax0, fraction=.046, pad=.035)
    cb.set_label("Rank (1 = best)", fontsize=10)
    cb.set_ticks([1, 5, 10, 15, 20])

    x = np.arange(len(strategy) - 1)
    ax1 = fig.add_subplot(gs[0, 1])
    rho = metrics["spearman_rho"].to_numpy(float)
    tau = metrics["kendall_tau"].to_numpy(float)
    b1 = ax1.bar(x - .18, rho, .36, label="Spearman ρ", color="#2A7FB8")
    b2 = ax1.bar(x + .18, tau, .36, label="Kendall τ-b", color="#E37923")
    for bars, values in ((b1, rho), (b2, tau)):
        for bar, value in zip(bars, values):
            ax1.text(bar.get_x() + bar.get_width() / 2, value + .004, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    ax1.set_ylim(.88, 1.015)
    ax1.set_xticks(x, metrics.index, fontsize=10)
    ax1.set_ylabel("Rank correlation with P0", fontsize=11)
    ax1.set_title("(b) Rank correlation vs. proposed aggregation", fontsize=13, fontweight="bold", pad=11)
    ax1.grid(axis="y", alpha=.25)
    ax1.legend(loc="lower left", fontsize=9, frameon=True)
    ax1.tick_params(labelsize=9)

    ax2 = fig.add_subplot(gs[0, 2])
    accuracy = metrics["own_threshold_exact_agreement"].to_numpy(float)
    weighted = metrics["own_threshold_quadratic_weighted_kappa"].to_numpy(float)
    b3 = ax2.bar(x - .18, accuracy, .36, label="Exact agreement", color="#2A7FB8")
    b4 = ax2.bar(x + .18, weighted, .36, label="Quadratic weighted κ", color="#E37923")
    for bars, values, is_accuracy in ((b3, accuracy, True), (b4, weighted, False)):
        for bar, value in zip(bars, values):
            label = f"{value * 100:.0f}%" if is_accuracy else f"{value:.3f}"
            ax2.text(bar.get_x() + bar.get_width() / 2, value + .015, label, ha="center", va="bottom", fontsize=8)
    ax2.set_ylim(0, 1.13)
    ax2.set_xticks(x, metrics.index, fontsize=10)
    ax2.set_ylabel("Agreement with P0", fontsize=11)
    ax2.set_title("(c) Classification agreement (independent thresholds)", fontsize=13, fontweight="bold", pad=11)
    ax2.grid(axis="y", alpha=.25)
    ax2.legend(loc="lower left", fontsize=9, frameon=True)
    ax2.tick_params(labelsize=9)
    if path is not None:
        _save(fig, path, dpi=200)
    return fig
