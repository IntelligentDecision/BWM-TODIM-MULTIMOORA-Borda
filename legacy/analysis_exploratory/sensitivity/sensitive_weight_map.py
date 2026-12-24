#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从原始 Excel 复现四张敏感性分析图。

依赖：numpy、pandas、matplotlib、openpyxl。
用法：python plot_sensitivity.py --help

模型设置来源于配套分析代码：权重实验固定 theta=2，Monte Carlo
使用独立 U(0.8, 1.2) 乘数后归一化。脚本绘制已有实验结果，不重新模拟。
图4只在内存中核对 theta=2 的分类基准；不修改任何输入 Excel。
"""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # 无需图形界面，也可在服务器运行。
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator


# 可按需要修改以下默认路径、字体和配色。
DEFAULT_DATA_DIR = Path(
    r"D:\个人任务\论文1\journal of engineering research\返修\敏感性分析数据"
)
NAVY = "#22567C"
TEAL = "#168383"
ORANGE = "#C5742B"
INK = "#243747"
GRAY = "#8B99A4"
NOTE = "#5E6F7A"
WEIGHT_THETA = 2
BASELINE_THETA = 2.0
NUM_CLASSES = 7


def configure_style():
    """保持与已交付图表一致的论文插图风格。"""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.edgecolor": "#BCC5CD",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",  # SVG 保留可编辑文字。
        "savefig.facecolor": "white",
    })


def read_sheets(path, names):
    if not path.is_file():
        raise FileNotFoundError(f"找不到输入文件：{path}")
    return pd.read_excel(path, sheet_name=names, engine="openpyxl")


def require_columns(table, columns, sheet_name):
    missing = sorted(set(columns) - set(table.columns))
    if missing:
        raise ValueError(f"工作表 {sheet_name} 缺少列：{missing}")
    if table.empty:
        raise ValueError(f"工作表 {sheet_name} 没有数据。")
    if table[columns].isna().any().any():
        raise ValueError(f"工作表 {sheet_name} 的绘图数据存在缺失值。")


def read_weight_data(path):
    names = ["Baseline_results", "OAT_all_results", "Monte_Carlo_all", "MC_rank_summary"]
    data = read_sheets(path, names)
    require_columns(data["Baseline_results"],
                    ["Alternative", "Baseline_score", "Baseline_rank"], names[0])
    require_columns(data["OAT_all_results"], [
        "Criterion", "Perturbation_percent", "Spearman_rho",
        "Rank_reversal_frequency_percent", "Classification_agreement_percent",
        "Top1_Jaccard", "Top3_Jaccard", "Top5_Jaccard",
    ], names[1])
    require_columns(data["Monte_Carlo_all"], [
        "Spearman_rho", "Rank_reversal_number", "Classification_agreement",
        "Recommendation_margin",
    ], names[2])
    require_columns(data["MC_rank_summary"], [
        "Alternative", "Baseline_rank", "Minimum_rank", "Maximum_rank",
        "Rank_2.5_percentile", "Rank_97.5_percentile", "Classification_retention",
    ], names[3])
    if data["OAT_all_results"].duplicated(["Criterion", "Perturbation_percent"]).any():
        raise ValueError("OAT 表存在重复的准则与扰动组合。")
    if data["Baseline_results"]["Alternative"].duplicated().any():
        raise ValueError("基准表中的学习者编号不唯一。")
    return data


def add_y_grid(ax):
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)


def plot_oat(data):
    """图1：单因素扰动的四面板热图。"""
    oat = data["OAT_all_results"]
    criteria = sorted(oat["Criterion"].unique(), key=lambda s: int(s[1:]))
    levels = sorted(oat["Perturbation_percent"].unique())
    n_learners = len(data["Baseline_results"])
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.5))
    fig.subplots_adjust(left=0.075, right=0.97, top=0.86, bottom=0.15,
                        hspace=0.49, wspace=0.30)
    # fig.text(0.075, 0.957, "BWM weight sensitivity: one-at-a-time perturbations",
    #          fontsize=16, weight="bold")
    # fig.text(0.075, 0.918,
    #          f"{len(oat)} scenarios | {len(criteria)} criteria | fixed "
    #          + rf"$\theta={WEIGHT_THETA}$" + f" | {n_learners} learners",
    #          fontsize=11, color=NOTE)
    cmap = LinearSegmentedColormap.from_list(
        "sensitivity", ["#F0F6F9", "#C4D9E5", "#6C9DB6", NAVY])
    # 各面板分别编码敏感程度，色标不同；具体读数写在格内。
    panels = [
        ("Spearman_rho", "(a) Spearman rank correlation", 0.94, 1, ".3f", True),
        ("Rank_reversal_frequency_percent", "(b) Strict pairwise rank reversals (%)",
         0, 9, ".2f", False),
        ("Classification_agreement_percent", "(c) Exact classification agreement (%)",
         85, 100, ".0f", True),
        ("Top5_Jaccard", "(d) Top-5 Jaccard similarity", 2 / 3, 1, ".3f", True),
    ]
    for ax, (key, title, lower, upper, fmt, reverse) in zip(axes.flat, panels):
        table = oat.pivot(index="Criterion", columns="Perturbation_percent", values=key)
        values = table.reindex(index=criteria, columns=levels).to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"OAT 情景网格不完整或含非数值：{key}")
        # 保留原图范围；新数据超出时自动扩展，避免颜色截断。
        lower = min(lower, float(values.min()))
        upper = max(upper, float(values.max()))
        ax.imshow(values, cmap=cmap.reversed() if reverse else cmap,
                  vmin=lower, vmax=upper, aspect="auto")
        ax.set_xticks(range(len(levels)), [f"{p:+g}%" for p in levels])
        ax.set_yticks(range(len(criteria)), criteria)
        ax.set_title(title, loc="left", pad=13)
        ax.set_xlabel("Relative change in the selected weight", labelpad=7)
        ax.set_ylabel("Perturbed criterion")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for (i, j), value in np.ndenumerate(values):
            fraction = (value - lower) / (upper - lower)
            darkness = 1 - fraction if reverse else fraction
            ax.text(j, i, format(value, fmt), ha="center", va="center", fontsize=10,
                    color="white" if darkness > 0.57 else INK)
        ax.set_xticks(np.arange(-0.5, len(levels), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(criteria), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="minor", length=0)
    # fig.text(0.075, 0.055,
    #          "Darker cells indicate greater sensitivity within each panel; colour scales differ across panels.",
    #          fontsize=9, color=NOTE)
    if np.allclose(oat[["Top1_Jaccard", "Top3_Jaccard"]], 1):
        footer = f"Top-1 and Top-3 Jaccard = 1 in all {len(oat)} scenarios. "
    else:
        footer = (f"Minimum Top-1 Jaccard = {oat.Top1_Jaccard.min():.3f}; "
                  f"minimum Top-3 Jaccard = {oat.Top3_Jaccard.min():.3f}. ")
    fig.text(0.075, 0.028, footer + "Other weights are adjusted proportionally.",
             fontsize=9, color=NOTE)
    return fig


def plot_mc(data):
    """图2：联合扰动的经验分布，纵轴为模拟次数占比。"""
    mc = data["Monte_Carlo_all"]
    baseline = data["Baseline_results"]
    n = len(mc)
    n_pairs = len(baseline) * (len(baseline) - 1) // 2
    scores = np.sort(baseline["Baseline_score"].to_numpy())[::-1]
    baseline_margin = scores[0] - scores[1]
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.5))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.845, bottom=0.15,
                        hspace=0.43, wspace=0.28)

    ax = axes[0, 0]
    x = mc["Spearman_rho"].to_numpy()
    lower = min(0.87, np.floor(x.min() * 100) / 100)
    ax.hist(x, bins=np.linspace(lower, 1, 27), weights=np.full(n, 100 / n),
            color=NAVY, edgecolor="white", linewidth=0.7)
    ax.axvline(x.mean(), color=ORANGE, lw=1.8, ls="--")
    ax.set_xlim(lower, 1.002)
    ax.set_title("(a) Rank correlation", loc="left")
    ax.set_xlabel("Spearman correlation")
    ax.text(0.03, 0.95, f"Mean = {x.mean():.4f}\nMinimum = {x.min():.4f}",
            transform=ax.transAxes, va="top", fontsize=10)

    ax = axes[0, 1]
    x = mc["Rank_reversal_number"].to_numpy(dtype=float)
    if np.any(x < 0) or np.any(x > n_pairs) or not np.allclose(x, np.round(x)):
        raise ValueError("排序逆转对数必须为 0 到总对数之间的整数。")
    counts = np.bincount(x.astype(int), minlength=28)
    percent = counts / n * 100
    ax.bar(np.arange(len(counts)) / n_pairs * 100, percent,
           width=0.82 * 100 / n_pairs, color=NAVY)
    ax.set_title("(b) Strict pairwise rank reversals", loc="left")
    ax.set_xlabel(f"Reversed pairs / {n_pairs} pairs (%)")
    ax.text(0.97, 0.95,
            f"Mean = {x.mean() / n_pairs * 100:.2f}%\nMaximum = {x.max() / n_pairs * 100:.2f}%",
            transform=ax.transAxes, ha="right", va="top", fontsize=10)
    ax.set_xlim(-0.6, max(15, x.max() / n_pairs * 100 + 1))
    ax.set_ylim(0, percent.max() * 1.25)

    ax = axes[1, 0]
    x = mc["Classification_agreement"].to_numpy()
    values, counts = np.unique(x, return_counts=True)
    percent = counts / n * 100
    ax.bar(values * 100, percent, width=3.6, color=TEAL)
    for value, p in zip(values, percent):
        ax.text(value * 100, p + 0.6, f"{p:.2f}", ha="center", fontsize=9)
    ax.set_xticks(values * 100, [f"{v * 100:.0f}" for v in values])
    ax.set_ylim(0, max(34, percent.max() * 1.25))
    ax.set_title("(c) Exact classification agreement", loc="left")
    ax.set_xlabel("Learners retaining their baseline class (%)")
    ax.text(0.03, 0.95, f"Mean = {x.mean() * 100:.2f}%",
            transform=ax.transAxes, va="top", fontsize=10)

    ax = axes[1, 1]
    x = mc["Recommendation_margin"].to_numpy()
    lower, upper = min(0.004, x.min()), max(0.019, x.max())
    ax.hist(x, bins=np.linspace(lower, upper, 26), weights=np.full(n, 100 / n),
            color=NAVY, edgecolor="white", linewidth=0.7)
    ax.axvline(baseline_margin, color=ORANGE, lw=1.8, ls="--")
    ax.set_title("(d) Winner score margin", loc="left")
    ax.set_xlabel("Score of first place minus score of second place")
    ax.text(0.97, 0.95, f"Minimum = {x.min():.4f}\nBaseline = {baseline_margin:.4f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=10)
    ax.ticklabel_format(axis="x", style="plain")
    ax.set_xticks([0.005, 0.010, 0.015, 0.020])
    ax.set_xlim(min(0.003, lower - 0.001), max(0.0205, upper + 0.001))
    for ax in axes.flat:
        ax.set_ylabel("Share of simulations (%)")
        add_y_grid(ax)
    ranks = data["MC_rank_summary"].sort_values("Baseline_rank")
    top = ranks.head(3)
    if (len(top) == 3 and
            np.array_equal(top.Baseline_rank, [1, 2, 3]) and
            np.array_equal(top.Minimum_rank, top.Baseline_rank) and
            np.array_equal(top.Maximum_rank, top.Baseline_rank)):
        names = top.Alternative.tolist()
        footer = (f"{names[0]} ranked first in all {n:,} draws; "
                  f"{names[1]} and {names[2]} retained ranks 2 and 3.")
    else:
        footer = "Learner-level rank ranges are reported in Figure 3."
    fig.text(0.09, 0.055, footer, fontsize=10, color=INK)
    fig.text(0.09, 0.028,
             "These frequencies describe the specified perturbation experiment. Normalized weight changes can exceed ±20%.",
             fontsize=9, color=NOTE)
    return fig


def plot_learners(data):
    """图3：名次经验范围与原类别保留率。百分位范围不是置信区间。"""
    rows = data["MC_rank_summary"].sort_values("Baseline_rank").to_dict("records")
    n_mc = len(data["Monte_Carlo_all"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 9.2),
                                 gridspec_kw={"width_ratios": [1.3, 1]})
    fig.subplots_adjust(left=0.095, right=0.92, top=0.825, bottom=0.16, wspace=0.23)
    y = np.arange(len(rows))
    for ax in (ax1, ax2):
        for k in y[::2]:
            ax.axhspan(k - 0.5, k + 0.5, color="#F4F7F9", zorder=0)
        ax.set_ylim(len(rows) - 0.3, -0.7)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    for i, row in enumerate(rows):
        ax1.plot([row["Minimum_rank"], row["Maximum_rank"]], [i, i],
                 color="#AEBCC6", lw=1.3, zorder=1)
        ax1.plot([row["Rank_2.5_percentile"], row["Rank_97.5_percentile"]], [i, i],
                 color=NAVY, lw=5, solid_capstyle="round", zorder=2)
        ax1.scatter(row["Baseline_rank"], i, s=35, facecolor="white",
                    edgecolor=ORANGE, linewidth=1.5, zorder=3)
    ax1.set_yticks(y, [r["Alternative"] for r in rows])
    ax1.set_xticks(sorted(set([1, *range(5, len(rows) + 1, 5), len(rows)])))
    ax1.set_xlim(0.3, len(rows) + 0.7)
    ax1.xaxis.set_minor_locator(MultipleLocator(1))
    ax1.grid(axis="x", alpha=0.17)
    ax1.set_axisbelow(True)
    ax1.set_xlabel("Rank (1 = best)")
    ax1.set_title("(a) Empirical rank intervals", loc="left", pad=14)
    retention = np.array([r["Classification_retention"] * 100 for r in rows])
    ax2.barh(y, retention, height=0.56,
             color=[ORANGE if v < 80 else TEAL for v in retention])
    ax2.set_yticks(y, [])
    ax2.set_xlim(0, 108)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.grid(axis="x", alpha=0.17)
    ax2.set_axisbelow(True)
    for i, value in enumerate(retention):
        ax2.text(value + 1.6, i, f"{value:.2f}%", va="center", fontsize=9)
    ax2.set_xlabel("Baseline classification retained (%)")
    ax2.set_title("(b) Exact class retention", loc="left", pad=14)
    legend = [
        Line2D([0], [0], color="#AEBCC6", lw=1.3, label="Observed min-max"),
        Line2D([0], [0], color=NAVY, lw=5, label="2.5th-97.5th percentiles"),
        Line2D([0], [0], marker="o", markerfacecolor="white", markeredgecolor=ORANGE,
               linestyle="none", label="Baseline rank"),
    ]
    fig.legend(handles=legend, loc="lower left", bbox_to_anchor=(0.089, 0.073),
               ncol=3, frameon=False, fontsize=9)
    fig.text(0.095, 0.052,
             "Percentile ranges summarize simulated outcomes; they are not confidence intervals for mean ranks.",
             fontsize=9, color=NOTE)
    fig.text(0.095, 0.028,
             "Orange bars highlight retention below 80% for visibility; this is not a statistical decision threshold.",
             fontsize=9, color=NOTE)
    return fig


def theta_baseline_check(data):
    """仅更正内存中的基准分类，再计算相对于该基准的一致率。

    阈值公式取自用户原模型：round(max_score * k / 7, 4)，k=1,...,6。
    末端为 max_score；分数归入首个满足 score <= threshold 的类别。
    其他 theta 情景使用原表标签，不重新计算分数或分类阈值。
    """
    scores = data["IBM_scores"].set_index(data["IBM_scores"].columns[0])
    classes = data["Classifications"].set_index(data["Classifications"].columns[0])
    scores.columns = pd.to_numeric(scores.columns)
    classes.columns = pd.to_numeric(classes.columns)
    if not scores.index.is_unique or not classes.index.is_unique:
        raise ValueError("theta 数据中的学习者编号不唯一。")
    if set(scores.index) != set(classes.index):
        raise ValueError("theta 分数表与分类表中的学习者编号不一致。")
    if BASELINE_THETA not in scores or BASELINE_THETA not in classes:
        raise ValueError("theta 工作簿缺少 theta=2 基准列。")
    classes = classes.reindex(scores.index).copy()
    if scores.isna().any().any() or classes.isna().any().any():
        raise ValueError("theta 分数或分类表存在缺失值。")
    maximum = float(scores[BASELINE_THETA].max())
    if maximum <= 0:
        raise ValueError("原分类规则需要正的最大分数。")
    thresholds = [round(maximum * k / NUM_CLASSES, 4) for k in range(1, NUM_CLASSES)]
    thresholds.append(maximum)
    labels = np.searchsorted(thresholds, scores[BASELINE_THETA], side="left") + 1
    corrected = pd.Series([f"KB{k}" for k in labels], index=scores.index)
    changed = classes[BASELINE_THETA] != corrected
    changes = pd.DataFrame({
        "Alternative": scores.index,
        "Original_label": classes[BASELINE_THETA].values,
        "Threshold_consistent_label": corrected.values,
    }).loc[changed.to_numpy()]
    classes[BASELINE_THETA] = corrected
    agreement = {float(theta): float((classes[theta] == corrected).mean())
                 for theta in classes.columns}
    return agreement, changes


def plot_theta(path):
    """图4：theta 排序稳定性与显式区分的分类基准核对。"""
    data = read_sheets(path, ["IBM_scores", "Classifications",
                             "Ranking_stability", "Classification_stability"])
    rank = data["Ranking_stability"].sort_values("Theta").reset_index(drop=True)
    cls = data["Classification_stability"].set_index("Theta")
    require_columns(rank, ["Theta", "Spearman_rho", "Kendall_tau_b",
                           "Rank_reversal_frequency_percent"], "Ranking_stability")
    require_columns(cls, ["Classification_agreement_percent"], "Classification_stability")
    agreement, changes = theta_baseline_check(data)
    print("theta=2 分类基准核对（仅在内存中处理）：")
    print(changes.to_string(index=False) if not changes.empty else "未发现标签差异。")
    theta = rank["Theta"].to_numpy()
    xx = np.arange(len(theta))
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 5.1))
    fig.subplots_adjust(left=0.064, right=0.975, top=0.74, bottom=0.26, wspace=0.32)
    for ax in axes:
        ax.set_xticks(xx, [f"{v:g}" for v in theta])
        ax.set_xlabel(r"$\theta$" + " (discrete tested values)")
        add_y_grid(ax)
        if BASELINE_THETA in theta:
            ax.axvline(np.flatnonzero(theta == BASELINE_THETA)[0],
                       color="#ADB9C2", ls=":", lw=1)
    ax = axes[0]
    ax.plot(xx, rank.Spearman_rho, "-o", color=NAVY, label="Spearman", ms=5)
    ax.plot(xx, rank.Kendall_tau_b, "-s", color=TEAL, label="Kendall tau-b", ms=4)
    lower = min(0.75, rank[["Spearman_rho", "Kendall_tau_b"]].min().min() - 0.03)
    ax.set_ylim(lower, 1.02)
    ax.set_title("(a) Ranking agreement", loc="left")
    ax.set_ylabel("Correlation")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax = axes[1]
    ax.plot(xx, rank.Rank_reversal_frequency_percent, "-o", color=NAVY, ms=5)
    ax.set_ylim(-0.6, max(12, rank.Rank_reversal_frequency_percent.max() * 1.1))
    ax.set_title("(b) Rank reversals", loc="left")
    ax.set_ylabel("Strict reversed pairs (%)")
    ax = axes[2]
    original = cls.loc[theta, "Classification_agreement_percent"].to_numpy()
    checked = np.array([agreement[float(t)] * 100 for t in theta])
    ax.plot(xx, original, "-o", color=GRAY, label="As supplied", ms=5)
    ax.plot(xx, checked, "--s", color=ORANGE, label="Threshold-consistent check", ms=4)
    ax.set_ylim(min(50, original.min() - 5, checked.min() - 5), 104)
    ax.set_title("(c) Exact class agreement", loc="left")
    ax.set_ylabel("Agreement (%)")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    if len(changes) == 2 and set(changes.Alternative) == {"Stud15", "Stud19"}:
        first = ("Check: at baseline " + r"$\theta=2$"
                 + ", the model thresholds place Stud15 in KB3 and Stud19 in KB2.")
        second = ("Dashed results update the two baseline labels in memory and recompute agreement; "
                  "other scenario labels are unchanged.")
    else:
        first = f"At baseline theta=2, {len(changes)} classification label(s) differ from the model thresholds."
        second = "Dashed results update the baseline labels in memory and recompute agreement."
    fig.text(0.064, 0.127, first, fontsize=9.5)
    fig.text(0.064, 0.082, second, fontsize=9)
    fig.text(0.064, 0.037,
             "Scores and source workbooks are unchanged. This label check does not rerun the full theta model.",
             fontsize=9, color=NOTE)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weight-file", type=Path,
                        default="evaluation_results/BWM_weight_sensitivity_analysis.xlsx",
                        help="BWM 权重敏感性结果 Excel 的路径。")
    parser.add_argument("--theta-file", type=Path,
                        default="theta_sensitivity_analysis.xlsx",
                        help="theta 敏感性结果 Excel 的路径。")
    parser.add_argument("--outdir", type=Path, default=Path(__file__).resolve().parent / "figures",
                        help="图表输出文件夹，默认为脚本旁的 figures。")
    parser.add_argument("--dpi", type=int, default=400, help="PNG 分辨率，默认 400 dpi。")
    parser.add_argument("--weight-only", action="store_true",
                        help="只生成前三张权重图，不读取 theta 文件。")
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error("--dpi 必须为正整数。")
    configure_style()
    weight = read_weight_data(args.weight_file)
    figures = [
        ("Figure_1_OAT_heatmaps", plot_oat(weight)),
        ("Figure_2_MC_distributions", plot_mc(weight)),
        ("Figure_3_learner_robustness", plot_learners(weight)),
    ]
    if not args.weight_only:
        figures.append(("Figure_4_theta_check", plot_theta(args.theta_file)))
    args.outdir.mkdir(parents=True, exist_ok=True)
    pdf_path = args.outdir / "Sensitivity_figures.pdf"
    with PdfPages(pdf_path) as pdf:
        for name, fig in figures:
            fig.savefig(args.outdir / f"{name}.png", dpi=args.dpi)
            fig.savefig(args.outdir / f"{name}.svg")
            pdf.savefig(fig)
            plt.close(fig)
            print(f"已保存：{name}.png / {name}.svg")
    print(f"矢量 PDF：{pdf_path.resolve()}")


if __name__ == "__main__":
    main()