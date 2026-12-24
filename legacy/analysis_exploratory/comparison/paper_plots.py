"""Matplotlib views for the in-memory Section 6.2 calculation tables."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

NAVY, BLUE, TEAL, ORANGE = "#182f46", "#235785", "#097570", "#bf522c"
SCALE = ["#edf3f7", "#d0e6ec", "#9bcfd5", "#65b5bd", "#25858f", "#145e78", "#173953"]
SEA = LinearSegmentedColormap.from_list("sea", SCALE)
CLAY = LinearSegmentedColormap.from_list("clay", ["#fcf4e9", "#efb177", "#94371d"])
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#92a8b5", "axes.titleweight": "bold",
    "axes.titlecolor": NAVY, "axes.labelcolor": NAVY, "xtick.color": NAVY,
    "ytick.color": NAVY, "text.color": NAVY, "svg.fonttype": "none",
    "svg.hashsalt": "btmb", "savefig.facecolor": "white",
}


def _grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dde6eb", lw=.7)


def _heat(ax, frame, lo, hi, fmt="g", cmap=SEA, top=False, size=10):
    values = frame.to_numpy(dtype=float)
    im = ax.imshow(values, aspect="auto", cmap=cmap, vmin=lo, vmax=hi)
    ax.set_xticks(np.arange(len(frame.columns)), frame.columns)
    ax.set_yticks(np.arange(len(frame)), frame.index)
    if top:
        ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(len(frame.columns) + 1) - .5, minor=True)
    ax.set_yticks(np.arange(len(frame) + 1) - .5, minor=True)
    ax.tick_params(which="minor", length=0)
    ax.grid(which="minor", color="white", lw=1.4)
    for (i, j), value in np.ndenumerate(values):
        rgb = im.cmap(im.norm(value))[:3]
        color = "white" if np.dot(rgb, [.2126, .7152, .0722]) < .5 else "#102e45"
        ax.text(j, i, format(value, fmt), ha="center", va="center", color=color, fontsize=size)


def distances(data):
    scores = data["scores"]
    x = np.arange(1, len(scores) + 1)
    fig, axes = plt.subplots(3, 1, figsize=(9.2, 6.4), layout="constrained",
                             sharex=True, gridspec_kw={"height_ratios": [1.3, 1, 1]})
    for ax in axes:
        ax.set(xticks=x, xticklabels=scores.index.str.removeprefix("Stud"),
               xlim=(.5, len(x) + .5))
        _grid(ax)
    axes[0].plot(x, scores["TOP-DP"], "-o", color=BLUE, label="Positive ideal (D⁺)", ms=4.5)
    axes[0].plot(x, scores["TOP-DN"], "--s", color=ORANGE, label="Negative ideal (D⁻)", ms=4.5)
    axes[0].legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1), ncol=2)
    axes[0].set_ylabel("Distance")
    axes[0].set_ylim(bottom=0)
    axes[1].plot(x, scores["TOP-C"], "-o", color=TEAL, ms=4.5)
    axes[1].set(ylabel="Closeness", ylim=(0, 1), yticks=np.linspace(0, 1, 5))
    axes[2].axhline(0, color="#8095a1", lw=.8)
    axes[2].bar(x, scores.P0, color=np.where(scores.P0 > 0, BLUE, ORANGE), width=.56)
    axes[2].set(ylabel="P0 score", xlabel="Learner ID")
    return fig


def classifications(data):
    levels = data["levels"]
    count = data["distribution"].shape[1]
    x = np.arange(1, len(levels) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.3), layout="constrained", sharex=True, sharey=True)
    panels = [
        ("P0", "(a) BTMB-Sort"), ("TOP-C", "(b) Closeness"),
        ("TOP-DP", "(c) Positive-ideal distance"), ("TOP-DN", "(d) Negative-ideal distance"),
    ]
    for ax, (key, title) in zip(axes.flat, panels):
        _grid(ax)
        ax.scatter(x, levels[key], c=levels[key], cmap=ListedColormap(SCALE),
                   vmin=1, vmax=count, edgecolors="#194965", lw=.8, s=52, zorder=3)
        ax.set(xticks=x, xticklabels=levels.index.str.removeprefix("Stud"),
               yticks=np.arange(1, count + 1), ylim=(.45, count + .55), xlim=(.3, len(x) + .7))
        ax.tick_params(axis="x", labelsize=8.4, length=2)
        ax.set_title(title, loc="left", fontsize=11, pad=8)
        occupied = (data["distribution"].loc[key] > 0).sum()
        ax.text(.99, 1.04, f"{occupied} levels", transform=ax.transAxes, ha="right", color=TEAL, fontsize=9)
    fig.supxlabel("Learner ID", size=10)
    fig.supylabel(f"Assigned level ({count} = highest)", size=10)
    return fig


def todim(data):
    order = data["ranks"].TOD.sort_values(kind="stable").index
    levels = data["levels"].loc[order, "TOD"]
    scores = data["scores"].loc[order, "TOD"]
    count = data["distribution"].shape[1]
    x = np.arange(1, len(order) + 1)
    fig, ax = plt.subplots(figsize=(9.5, 4.35), layout="constrained")
    _grid(ax)
    ax.plot(x, scores, color="#7393a0", lw=1.3)
    ax.scatter(x, scores, c=levels, vmin=1, vmax=count, cmap=ListedColormap(SCALE),
               edgecolor="#537787", lw=.6, s=235, zorder=3)
    for i, score, level in zip(x, scores, levels):
        ax.text(i, score, str(level), ha="center", va="center", fontsize=9,
                color="white" if level > .6 * count else NAVY, zorder=4)
    ax.set(xticks=x, xticklabels=order.str.removeprefix("Stud"), ylim=(-.08, 1.08),
           xlim=(.3, len(order) + .7), xlabel="Learner ID, ordered by TODIMSort rank",
           ylabel="Scaled dominance")
    ax.set_title("TODIMSort scores and assigned levels", loc="left", fontsize=11)
    return fig


def multimoora(data):
    frame = data["MUL_components"].sort_values("Final", kind="stable")
    fig, ax = plt.subplots(figsize=(5.8, 7.3), layout="constrained")
    _heat(ax, frame, 1, len(frame), cmap=SEA.reversed(), top=True)
    ax.set_title(f"MULTIMOORASort ranks among {len(frame)} learners", loc="left", pad=13, fontsize=11)
    return fig


def pairwise(data):
    pairs = data["pairs"]
    methods = list(dict.fromkeys(k for pair in pairs.index for k in pair))
    fig, axes = plt.subplots(2, 2, figsize=(8.7, 7.1), layout="constrained")
    fields = [("rho", "(a) Spearman ρ"), ("tau_b", "(b) Kendall τ-b"),
              ("percent", "(c) Strict pairwise reversals (%)"), ("J5", "(d) Top-5 Jaccard similarity")]
    for ax, (key, title) in zip(axes.flat, fields):
        inverse = key == "percent"
        matrix = pd.DataFrame(np.nan, index=methods, columns=methods)
        for m in methods:
            matrix.loc[m, m] = 0 if inverse else 1
        for (a, b), value in pairs[key].items():
            matrix.loc[a, b] = matrix.loc[b, a] = value
        if matrix.isna().any().any():
            raise ValueError("Missing method pair")
        high = max(30, matrix.max().max()) if inverse else 1
        _heat(ax, matrix, min(0, matrix.min().min()), high,
              ".2f" if inverse else ".4f", CLAY if inverse else SEA)
        ax.set_title(title, loc="left", fontsize=11, pad=9)
    return fig


def aggregation(data):
    ranks, metrics = data["aggregation_ranks"], data["aggregation_metrics"]
    fig = plt.figure(figsize=(10.3, 6.7), layout="constrained")
    axes = fig.subplot_mosaic([["r", "s"], ["r", "l"]], width_ratios=[1.07, 1])
    _heat(axes["r"], ranks, 1, len(ranks), cmap=SEA.reversed(), top=True, size=8.7)
    axes["r"].set_title("(a) Learner ranks", loc="left", fontsize=11, pad=10)
    x = np.arange(len(metrics))
    axes["s"].plot(x, metrics.spearman_rho, "-o", lw=1.4, color=TEAL, label="Spearman ρ")
    axes["s"].plot(x, metrics.kendall_tau, "-s", lw=1.4, color=ORANGE, label="Kendall τ-b")
    axes["s"].margins(y=.13)
    axes["s"].set_ylabel("Correlation")
    axes["l"].bar(x - .185, metrics.own_threshold_exact_agreement * 100, width=.37,
                  color=TEAL, label="Own thresholds")
    axes["l"].bar(x + .185, metrics.fixed_threshold_exact_agreement * 100, width=.37,
                  color=ORANGE, label="Fixed thresholds")
    axes["l"].set(ylabel="Agreement (%)", ylim=(0, 108))
    for key, title in [("s", "(b) Rank agreement with P0"), ("l", "(c) Exact level agreement with P0")]:
        ax = axes[key]
        _grid(ax)
        ax.set_xticks(x, metrics.index)
        ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, 1), fontsize=8.8)
        ax.set_title(title, fontsize=11, loc="left", pad=31)
    return fig


def save_figures(data, folder):
    builders = [distances, classifications, todim, multimoora, pairwise, aggregation]
    with plt.rc_context(STYLE):
        for i, builder in enumerate(builders, 8):
            fig = builder(data)
            try:
                fig.savefig(folder / f"Fig{i:02d}.png", dpi=350, bbox_inches="tight", pad_inches=.14)
                fig.savefig(folder / f"Fig{i:02d}.svg", bbox_inches="tight", pad_inches=.14,
                            metadata={"Date": None})
            finally:
                plt.close(fig)
