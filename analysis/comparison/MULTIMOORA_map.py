import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap

# =========================
# 1. Data
# =========================

def create_ranking_data():
    data = {
        "Alt": ['Stu8', 'Stu3', 'Stu19', 'Stu12', 'Stu2', 'Stu17', 'Stu15', 'Stu11',
                'Stu16', 'Stu13', 'Stu5', 'Stu1', 'Stu18', 'Stu7', 'Stu9', 'Stu10',
                'Stu4', 'Stu14', 'Stu6', 'Stu20'],
        "RS": [1.699155, 1.612926, 1.408182, 1.266284, 1.382874, 1.374270, 1.364952,
               1.128174, 1.106220, 1.225788, 1.189008, 1.152830, 0.966158, 1.099826,
               1.057678, 0.856845, 0.775272, 0.828371, 0.691230, 0.313040],
        "RefS": [0.175903, 0.344946, 0.353011, 0.331607, 0.393784, 0.325526, 0.393784,
                 0.287550, 0.306391, 0.373554, 0.331841, 0.409726, 0.329216, 0.320037,
                 0.357563, 0.407335, 0.330810, 0.331267, 0.397769, 0.325752],
        "MulS": [4.663753e-04, 8.464370e-05, 2.308254e-05, 6.565573e-05, 3.443648e-05,
                 1.992433e-05, 3.034597e-05, 8.805250e-06, 1.595629e-05, 4.481252e-06,
                 4.296467e-06, 7.553968e-06, 6.261691e-06, 3.048691e-06, 1.872079e-06,
                 1.203283e-06, 7.786564e-07, 5.979754e-07, 3.666034e-07, 2.650002e-09],
        "RR":   [1, 2, 3, 7, 4, 5, 6, 11, 12, 8, 9, 10, 15, 13, 14, 16, 18, 17, 19, 20],
        "RefR": [1, 12, 13, 10, 16, 5, 16, 2, 3, 15, 11, 20, 7, 4, 14, 19, 8, 9, 18, 6],
        "MulR": [1, 2, 6, 3, 4, 7, 5, 9, 8, 12, 13, 10, 11, 14, 15, 16, 17, 18, 19, 20],
        "FR":   [1, 2, 3, 3, 5, 5, 7, 8, 9, 10, 11, 11, 11, 14, 15, 16, 17, 18, 19, 20],
        "Cl":   [7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 6],
    }
    df = pd.DataFrame(data)
    return df.sort_values(["FR", "RR", "RefR", "MulR", "Alt"]).reset_index(drop=True)


def normalize_column(values, higher_is_better=True, use_log=False):
    """Normalize a column to [0,1] for color mapping. 1 = better, 0 = worse."""
    arr = np.array(values, dtype=float)
    if use_log:
        arr = np.log10(np.clip(arr, 1e-300, None))
    vmin, vmax = arr.min(), arr.max()
    norm = np.full_like(arr, 0.5) if np.isclose(vmax, vmin) else (arr - vmin) / (vmax - vmin)
    return norm if higher_is_better else 1 - norm


# =========================
# 2. Global style
# =========================

INK, FAINT = "#243747", "#6b7a88"
cmap = LinearSegmentedColormap.from_list(
    "academic", ["#c0574f", "#ecd9d2", "#f6f3ec", "#cfe0d4", "#3f7d5d"], N=256)
medal = {1: "#d4af37", 2: "#a8a9ad", 3: "#b87333"}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "axes.unicode_minus": False,
})

higher_is_better = {"RS": True, "RefS": False, "MulS": True,
                    "RR": False, "RefR": False, "MulR": False, "FR": False, "Cl": True}
use_log = {c: (c == "MulS") for c in higher_is_better}

# =========================
# 3. Plot
# =========================

def draw_rank_flow_dot(df, save_path=None):
    n = len(df)
    ys = np.arange(n)
    score_cols = ["RS", "RefS", "MulS"]
    rank_cols = ["RR", "RefR", "MulR", "FR"]

    gn = {c: normalize_column(df[c].values, higher_is_better[c], use_log[c])
          for c in score_cols}
    gn["Cl"] = normalize_column(df["Cl"].values, True)

    fig = plt.figure(figsize=(14.5, 9.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.06,
                          left=0.075, right=0.96, top=0.86, bottom=0.12)
    axL = fig.add_subplot(gs[0, 0])
    axR = fig.add_subplot(gs[0, 1], sharey=axL)

    # ---------- (a) Rank flow ----------
    xr = np.arange(4)
    for i in range(n):
        fr = int(df.loc[i, "FR"])
        row = df.loc[i, rank_cols].values.astype(float)
        if fr <= 3:
            c, lw, z = medal[fr], 2.6, 6
        elif fr <= 8:
            c, lw, z = "#7fa8bf", 1.5, 4
        else:
            c, lw, z = "#d3d8dc", 1.1, 2
        axL.plot(xr, row, color=c, lw=lw, zorder=z, solid_capstyle="round")
        axL.scatter(xr, row, s=26 if fr <= 3 else 15, color=c, zorder=z + 1,
                    edgecolor="white", linewidth=0.6)

    axL.set_xticks(xr, rank_cols, fontsize=13, fontweight="bold")
    axL.set_ylim(n - 0.4, -0.6)          # rank 1 在顶部
    axL.set_yticks(ys)
    axL.set_yticklabels(df["Alt"], fontsize=12)
    axL.set_title("(a) Rank flow across ranking methods", loc="left",
                  fontsize=14, fontweight="bold", color=INK, pad=12)
    axL.grid(axis="x", color="#e4e8eb", lw=1.0, zorder=0)
    for s in ["top", "right", "left"]:
        axL.spines[s].set_visible(False)
    axL.tick_params(length=0)

    for i in range(3):                   # 前三名端点标注
        axL.annotate(df.loc[i, "Alt"], (3, df.loc[i, "FR"]),
                     xytext=(9, 0), textcoords="offset points",
                     fontsize=12, fontweight="bold", color=INK, va="center")

    # ---------- (b) Score dot matrix + class ----------
    for i in range(n):
        for j, cname in enumerate(score_cols):
            g = gn[cname][i]
            axR.scatter(j, i, s=40 + 620 * g, color=cmap(g), zorder=3,
                        edgecolor="white", linewidth=0.8)
        axR.scatter(3.35, i, s=430, color=cmap(gn["Cl"][i]), marker="s",
                    zorder=3, edgecolor="white", linewidth=0.8)

    axR.set_xticks([0, 1, 2, 3.35], score_cols + ["Cl"],
                   fontsize=13, fontweight="bold")
    axR.set_xlim(-0.5, 4.15)
    axR.set_title("(b) Scores $(dot area ∝ value)$ and class", loc="left",
                  fontsize=14, fontweight="bold", color=INK, pad=12)
    axR.grid(axis="x", color="#e4e8eb", lw=1.0, zorder=0)
    for s in ["top", "right", "left"]:
        axR.spines[s].set_visible(False)
    axR.tick_params(length=0)
    plt.setp(axR.get_yticklabels(), visible=False)

    # ---------- Legend ----------
    hs = [Line2D([0], [0], color=medal[1], lw=2.6, label="Final rank 1–3"),
          Line2D([0], [0], color="#7fa8bf", lw=1.5, label="Final rank 4–8"),
          Line2D([0], [0], color="#d3d8dc", lw=1.1, label="Final rank 9–20")]
    for v, lab in [(0.06, "Low score"), (0.5, "Medium"), (0.94, "High score")]:
        hs.append(plt.scatter([], [], s=40 + 620 * v, color=cmap(v),
                             edgecolor="#8a949c", linewidth=0.8, label=lab))
    fig.legend(handles=hs, loc="lower center", ncol=6, frameon=False,
               fontsize=11, bbox_to_anchor=(0.5, 0.005),
               columnspacing=1.8, handletextpad=0.6)

    # fig.text(0.075, 0.945, "MULTIMOORA ranking overview",
    #          fontsize=16, fontweight="bold", color=INK)
    # fig.text(0.075, 0.905,
    #          "Left: each student's rank trajectory across methods (lower = better). "
    #          "Right: dot area ∝ normalized score within each column; squares = class.",
    #          fontsize=11, color=FAINT)

    if save_path:
        plt.savefig(save_path, dpi=600, bbox_inches="tight", facecolor="white")
        print(f"Saved: {save_path}")
    plt.show()
    plt.close()


if __name__ == "__main__":
    df = create_ranking_data()
    draw_rank_flow_dot(df, save_path="ranking_flow_dot.png")