import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# ========== Global Settings ==========
DPI = 300
mpl.rcParams["font.family"] = "serif"
mpl.rcParams["font.serif"] = ["Times New Roman", "Times New Roman PS MT", "DejaVu Serif"]
mpl.rcParams["mathtext.fontset"] = "stix"
mpl.rcParams["axes.unicode_minus"] = False

INK, FAINT = "#243747", "#6b7a88"

# ========== Data ==========
data = {
    "Alt": list(range(1, 21)),
    "Class": [5, 4, 2, 5, 4, 6, 5, 1, 5, 5, 4, 3, 4, 5, 4, 4, 3, 5, 3, 7],
    "Dominance": [0.5527, 0.7169, 0.8915, 0.3816, 0.6046, 0.2451, 0.5171, 1.0000, 0.5399, 0.3897, 0.6019, 0.7326,
                  0.6646, 0.3898, 0.7004, 0.6129, 0.7407, 0.5373, 0.7428, 0.0000],
    "Rank": [12, 6, 2, 18, 10, 19, 15, 1, 13, 17, 11, 5, 8, 16, 7, 9, 4, 14, 3, 20]
}
df = pd.DataFrame(data)


# ========== Helpers ==========

def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    """Sort data by rank for plotting."""
    return df.sort_values("Rank").reset_index(drop=True)


def build_class_color_map(classes):
    """Refined color palette for classes."""
    palette = [
        "#4E79A7",  # blue
        "#F28E2B",  # orange
        "#59A14F",  # green
        "#E15759",  # red
        "#76B7B2",  # teal
        "#B07AA1",  # purple
        "#EDC948",  # yellow
    ]
    classes = sorted(classes)
    return {cls: palette[i % len(palette)] for i, cls in enumerate(classes)}


# ========== Main Plot ==========

def plot_refined_dominance_figure(df, figsize=(12.5, 7.6), save_path=None):
    df_plot = prepare_data(df)
    classes = sorted(df_plot["Class"].unique())
    color_map = build_class_color_map(classes)

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("white")

    # ---- 分区背景 ----
    ax.axvspan(0.5, 5.5,   color="#EDF5EE", zorder=0)
    ax.axvspan(5.5, 15.5,  color="#F7F8F8", zorder=0)
    ax.axvspan(15.5, 20.5, color="#F8EEEC", zorder=0)
    ax.text(3.0,  1.045, "TOP 5",    ha="center", va="center",
            fontsize=10.5, color="#4c7a57", fontweight="bold")
    ax.text(10.5, 1.045, "MIDDLE",   ha="center", va="center",
            fontsize=10.5, color="#8a949c", fontweight="bold")
    ax.text(18.0, 1.045, "BOTTOM 5", ha="center", va="center",
            fontsize=10.5, color="#a05a52", fontweight="bold")

    # ---- 连线 + 散点 ----
    ax.plot(df_plot["Rank"], df_plot["Dominance"],
            color="#B9C4CE", lw=1.5, alpha=0.9, zorder=1)
    for cls in classes:
        sub = df_plot[df_plot["Class"] == cls]
        ax.scatter(sub["Rank"], sub["Dominance"], s=150, color=color_map[cls],
                   edgecolor="white", linewidth=1.3, zorder=3)

    # ---- 智能标签：相邻点距离近时上下交替，避免重叠 ----
    halo = [pe.withStroke(linewidth=2.6, foreground="white")]
    doms = df_plot["Dominance"].values
    prev_side = 1
    for i, row in df_plot.iterrows():
        if i > 0 and abs(doms[i] - doms[i - 1]) < 0.09 and prev_side == 1:
            side = -1
        else:
            side = 1
        prev_side = side
        ax.annotate(f"Stu{int(row['Alt'])}",
                    (row["Rank"], row["Dominance"]),
                    xytext=(0, 11 * side), textcoords="offset points",
                    fontsize=9.5, ha="center",
                    va="bottom" if side == 1 else "top",
                    color=INK, path_effects=halo, zorder=4)

    # ---- 均值线 ----
    mean_dom = df_plot["Dominance"].mean()
    ax.axhline(mean_dom, color="#9aa5ad", ls=(0, (5, 4)), lw=1.2, zorder=2)
    ax.text(0.65, mean_dom + 0.015, f"Mean = {mean_dom:.3f}",
            fontsize=9.5, color=FAINT, va="bottom", ha="left")

    # ---- 坐标轴 ----
    ax.set_xlim(0.5, 20.5)
    ax.set_ylim(-0.05, 1.10)
    ax.set_xticks(np.arange(1, 21, 1))
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel("Rank (1 = Best)", fontsize=13, fontweight="bold", color=INK)
    ax.set_ylabel("Dominance Score", fontsize=13, fontweight="bold", color=INK)
    ax.tick_params(labelsize=11, length=0)
    ax.grid(axis="y", color="#e4e8eb", lw=0.9)
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#9aa5ad")

    # ---- 顶部一行统计信息 ----
    best_alt = int(df_plot.loc[df_plot["Dominance"].idxmax(), "Alt"])
    worst_alt = int(df_plot.loc[df_plot["Dominance"].idxmin(), "Alt"])
    ax.text(0.5, 1.095,
            f"Best: Stu{best_alt} ({df_plot['Dominance'].max():.4f})"
            f"   ·   Worst: Stu{worst_alt} ({df_plot['Dominance'].min():.4f})"
            f"   ·   Mean: {mean_dom:.4f}"
            f"   ·   Classes: {df_plot['Class'].min()}–{df_plot['Class'].max()}",
            fontsize=10.5, color=FAINT, ha="left", va="top")

    # ---- 内嵌图：右侧中部空白区 ----
    class_counts = df_plot["Class"].value_counts().sort_index()
    axins = inset_axes(ax, width="30%", height="27%", loc="center right",
                       bbox_to_anchor=(0.0, 0.24, 1, 1),
                       bbox_transform=ax.transAxes, borderpad=0.8)
    bars = axins.bar(class_counts.index.astype(str), class_counts.values,
                     color=[color_map[c] for c in class_counts.index],
                     edgecolor="white", linewidth=0.8, width=0.72)
    for rect, v in zip(bars, class_counts.values):
        axins.text(rect.get_x() + rect.get_width() / 2,
                   rect.get_height() + 0.12, str(v),
                   ha="center", va="bottom", fontsize=8.5, color=INK)
    axins.set_title("Class distribution", fontsize=10, pad=5, color=INK)
    axins.set_xlabel("Class", fontsize=9, color=FAINT)
    axins.set_ylabel("Count", fontsize=9, color=FAINT)
    axins.tick_params(labelsize=8.5, length=0)
    axins.set_ylim(0, class_counts.max() * 1.3)
    axins.grid(axis="y", color="#e4e8eb", lw=0.8)
    axins.set_axisbelow(True)
    for s in ["top", "right"]:
        axins.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        axins.spines[s].set_color("#c5ccd2")

    # ---- 图例：图下方横排 ----
    handles = [Line2D([0], [0], marker="o", color="none",
                      markerfacecolor=color_map[c], markeredgecolor="white",
                      markersize=10, label=f"Class {c}") for c in classes]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False,
               fontsize=11, bbox_to_anchor=(0.5, 0.015),
               columnspacing=1.6, handletextpad=0.4)

    plt.tight_layout(rect=[0.02, 0.075, 0.98, 0.98])

    if save_path:
        plt.savefig(save_path, dpi=DPI, bbox_inches="tight", facecolor="white")
        print(f"Saved: {save_path}")

    plt.show()
    plt.close()


def main():
    print("=" * 60)
    print("Generating refined dominance-ranking figure...")
    print("=" * 60)

    save_name = "refined_dominance_ranking.png"
    plot_refined_dominance_figure(df, save_path=save_name)

    print(f"Figure saved at {DPI} DPI: {save_name}")


if __name__ == "__main__":
    main()