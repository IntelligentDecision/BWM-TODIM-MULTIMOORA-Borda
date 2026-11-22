import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from itertools import combinations
from scipy.stats import rankdata, spearmanr, kendalltau
from matplotlib.colors import LinearSegmentedColormap

# ============================================================
# 1. Original data
# ============================================================

MUL = np.array([12, 5, 2, 17, 11, 19, 14, 1, 15, 16, 8, 4, 10, 18, 7, 9, 6, 13, 3, 20], dtype=float)

TOD = np.array([
    0.5527, 0.7169, 0.8915, 0.3816, 0.6046,
    0.2451, 0.5171, 1.0000, 0.5399, 0.3897,
    0.6019, 0.7326, 0.6646, 0.3898, 0.7004,
    0.6129, 0.7407, 0.5373, 0.7428, 0.0000
])

TOP = np.array([
    0.665, 0.908, 0.878, 0.771, 0.668,
    0.797, 0.741, 0.947, 0.804, 0.824,
    0.829, 0.936, 0.671, 0.708, 0.886,
    0.821, 0.801, 0.856, 0.676, 0.511
])

Our = np.array([
    0.0102, 0.0151, 0.0566, -0.0014, -0.0183,
    0.0003, -0.0209, 0.0693, 0.0172, -0.0082,
    -0.0228, 0.0461, 0.0216, -0.0111, 0.0384,
    0.0264, 0.0171, 0.0185, 0.0317, -0.0343
])

N = len(MUL)

if not (len(TOD) == len(TOP) == len(Our) == N):
    raise ValueError("The four methods must contain the same number of samples.")

# ============================================================
# 2. Convert scores to rankings
#
# MUL itself is a ranking:
# smaller MUL value = better rank.
#
# TOD/TOP/Our are evaluation scores:
# here we assume larger score = better.
# ============================================================

# MUL contains absolute ranks such as 2, 3, ..., 23.
# Convert it to relative 1...20 ranks among these 20 samples.
MUL_rank = MUL


def score_to_rank(score, higher_is_better=True):
    """
    Convert evaluation scores into ranks.
    rank 1 = best.
    If larger score means better:
        rankdata(-score)
    If smaller score means better:
        rankdata(score)
    """
    score = np.asarray(score, dtype=float)

    if higher_is_better:
        return rankdata(-score, method="average")
    else:
        return rankdata(score, method="average")


TOD_rank = score_to_rank(TOD, higher_is_better=True)
TOP_rank = score_to_rank(TOP, higher_is_better=True)
Our_rank = score_to_rank(Our, higher_is_better=True)

rank_df = pd.DataFrame({
    "Sample": np.arange(1, N + 1),
    "MUL_original_rank": MUL,
    "MUL": MUL_rank,
    "TOD": TOD_rank,
    "TOP": TOP_rank,
    "Our": Our_rank,
})


# ============================================================
# 3. Strict pairwise rank reversal
# ============================================================

def rank_reversal(rank_a, rank_b):
    """
    Strict pairwise rank reversal.

    For every pair (i, j), check whether the ordering under A and B
    is opposite.

    Ties are not regarded as strict reversals.

    Returns:
        reversal_number
        total_pairs
        reversal_frequency_percent
    """
    a = np.asarray(rank_a, dtype=float)
    b = np.asarray(rank_b, dtype=float)

    if len(a) != len(b):
        raise ValueError("Ranking lengths differ.")
    reversal_number = 0
    n = len(a)
    total_pairs = n * (n - 1) // 2

    for i, j in combinations(range(n), 2):

        diff_a = a[i] - a[j]
        diff_b = b[i] - b[j]

        # Strict opposite ordering
        if diff_a * diff_b < 0:
            reversal_number += 1

    reversal_frequency = reversal_number / total_pairs * 100

    return reversal_number, total_pairs, reversal_frequency


# ============================================================
# 4. Top-k Jaccard
# ============================================================

def top_k_indices(rank, k):
    """
    Return the indices of the top-k alternatives.
    rank 1 = best.
    """
    rank = np.asarray(rank)
    return set(np.argsort(rank)[:k])


def top_k_jaccard(rank_a, rank_b, k):
    """
    Jaccard similarity between two Top-k sets.
    """
    A = top_k_indices(rank_a, k)
    B = top_k_indices(rank_b, k)

    return len(A & B) / len(A | B)


# ============================================================
# 5. Pairwise comparison function
# ============================================================

def compare_rankings(rank_a, rank_b):
    rho, rho_p = spearmanr(rank_a, rank_b)

    tau, tau_p = kendalltau(rank_a, rank_b, variant="b")

    reversal_n, total_pairs, reversal_pct = rank_reversal(rank_a, rank_b)

    rank_a = np.asarray(rank_a, dtype=float)
    rank_b = np.asarray(rank_b, dtype=float)

    mae = np.mean(np.abs(rank_a - rank_b))
    rmse = np.sqrt(np.mean((rank_a - rank_b) ** 2))

    return {
        "Spearman_rho": rho,
        "Spearman_p": rho_p,

        "Kendall_tau_b": tau,
        "Kendall_p": tau_p,

        "Rank_reversal_number": reversal_n,
        "Total_pairs": total_pairs,
        "Rank_reversal_frequency_percent": reversal_pct,

        "Mean_absolute_rank_difference": mae,
        "Rank_RMSE": rmse,

        "Top1_Jaccard": top_k_jaccard(rank_a, rank_b, 1),
        "Top3_Jaccard": top_k_jaccard(rank_a, rank_b, 3),
        "Top5_Jaccard": top_k_jaccard(rank_a, rank_b, 5),
    }


# ============================================================
# 6. Compare TOD/TOP/Our against MUL
# ============================================================

methods = {
    "MUL": MUL_rank,
    "TOD": TOD_rank,
    "TOP": TOP_rank,
    "Our": Our_rank,
}

mul_comparison = []

for name in ["TOD", "TOP", "Our"]:
    result = compare_rankings(MUL_rank, methods[name])

    result["Method"] = name

    mul_comparison.append(result)

mul_comparison = pd.DataFrame(mul_comparison)

columns = [
    "Method",
    "Spearman_rho",
    "Spearman_p",
    "Kendall_tau_b",
    "Kendall_p",
    "Rank_reversal_number",
    "Total_pairs",
    "Rank_reversal_frequency_percent",
    "Mean_absolute_rank_difference",
    "Rank_RMSE",
    "Top1_Jaccard",
    "Top3_Jaccard",
    "Top5_Jaccard",
]

mul_comparison = mul_comparison[columns]

print("\n==============================")
print("Ranks")
print("==============================")
print(rank_df.to_string(index=False))

print("\n==============================")
print("Comparison against MUL")
print("==============================")
print(mul_comparison.round(4).to_string(index=False))

# ============================================================
# 7. All pairwise matrices
# ============================================================

method_names = list(methods.keys())

spearman_matrix = pd.DataFrame(index=method_names, columns=method_names, dtype=float)

kendall_matrix = spearman_matrix.copy()
reversal_matrix = spearman_matrix.copy()
top1_matrix = spearman_matrix.copy()
top3_matrix = spearman_matrix.copy()
top5_matrix = spearman_matrix.copy()

for method_a in method_names:

    for method_b in method_names:
        result = compare_rankings(methods[method_a], methods[method_b])

        spearman_matrix.loc[method_a, method_b] = \
            result["Spearman_rho"]

        kendall_matrix.loc[method_a, method_b] = \
            result["Kendall_tau_b"]

        reversal_matrix.loc[method_a, method_b] = \
            result["Rank_reversal_frequency_percent"]

        top1_matrix.loc[method_a, method_b] = \
            result["Top1_Jaccard"]

        top3_matrix.loc[method_a, method_b] = \
            result["Top3_Jaccard"]

        top5_matrix.loc[method_a, method_b] = \
            result["Top5_Jaccard"]

print("\nSpearman correlation")
print(spearman_matrix.round(3))

print("\nKendall tau-b")
print(kendall_matrix.round(3))

print("\nStrict pairwise rank reversal (%)")
print(reversal_matrix.round(2))

print("\nTop-1 Jaccard")
print(top1_matrix.round(3))

print("\nTop-3 Jaccard")
print(top3_matrix.round(3))

print("\nTop-5 Jaccard")
print(top5_matrix.round(3))


# ============================================================
# 8. Display Top-k alternatives
# ============================================================

def get_top_k(rank, k):
    """
    Return 1-based sample IDs.
    """
    return (np.argsort(rank)[:k] + 1).tolist()


print("\n==============================")
print("Top-k alternatives")
print("==============================")

for name in method_names:
    print(
        f"{name:4s}: "
        f"Top-1={get_top_k(methods[name], 1)}, "
        f"Top-3={get_top_k(methods[name], 3)}, "
        f"Top-5={get_top_k(methods[name], 5)}"
    )

# ============================================================
# 9. Plot settings
#    Similar to the style used in the supplied script
# ============================================================

NAVY = "#22567C"
INK = "#243747"

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

# ============================================================
# 10. 2 x 2 heatmap
# ============================================================

cmap = LinearSegmentedColormap.from_list("comparison", ["#F0F6F9", "#C4D9E5", "#6C9DB6", NAVY])

# 关键：用 constrained_layout 自动管理间距，替代手动 subplots_adjust
fig, axes = plt.subplots(2, 2, figsize=(16, 13), constrained_layout=True)

panels = [
    (spearman_matrix, "(a) Spearman rank correlation", -1, 1, False, ".3f"),
    (kendall_matrix, "(b) Kendall tau-b", -1, 1, False, ".3f"),
    (reversal_matrix, "(c) Strict pairwise rank reversals (%)", 0, 100, True, ".1f"),
    (top5_matrix, "(d) Top-5 Jaccard similarity", 0, 1, False, ".3f"),
]

for ax, (table, title, vmin, vmax, lower_is_better, fmt) in zip(axes.flat, panels):
    values = table.to_numpy(dtype=float)
    plot_cmap = cmap.reversed() if lower_is_better else cmap
    im = ax.imshow(values, cmap=plot_cmap, vmin=vmin, vmax=vmax, aspect="equal")
    ax.set_xticks(range(4), method_names, fontsize=15)
    ax.set_yticks(range(4), method_names, fontsize=15)
    ax.set_title(title, loc="center", pad=14, fontsize=16)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for i in range(4):
        for j in range(4):
            # 深色格子上用白字，避免对角线 1.000 看不清
            txt_color = "white" if abs(values[i, j]) > 0.55 * max(abs(vmin), abs(vmax)) else INK
            ax.text(j, i, format(values[i, j], fmt), ha="center", va="center",
                    fontsize=16, color=txt_color)

    ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.5)
    ax.tick_params(which="minor", length=0)

    # 每个子图配独立 colorbar
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.ax.tick_params(labelsize=12)
    cb.outline.set_visible(False)

plt.savefig("method_ranking_comparison.png", dpi=600)
plt.savefig("method_ranking_comparison.svg")
plt.show()
# ============================================================
# 11. Save numerical results
# ============================================================

with pd.ExcelWriter("method_comparison_results.xlsx", engine="openpyxl") as writer:
    rank_df.to_excel(writer, sheet_name="Ranks", index=False)
    mul_comparison.to_excel(writer, sheet_name="Against_MUL", index=False)
    spearman_matrix.to_excel(writer, sheet_name="Spearman")
    kendall_matrix.to_excel(writer, sheet_name="Kendall")
    reversal_matrix.to_excel(writer, sheet_name="Rank_reversal")
    top1_matrix.to_excel(writer, sheet_name="Top1_Jaccard")
    top3_matrix.to_excel(writer, sheet_name="Top3_Jaccard")
    top5_matrix.to_excel(writer, sheet_name="Top5_Jaccard")

print("\nSaved: method_comparison_results.xlsx")
print("Saved: method_ranking_comparison.png")
print("Saved: method_ranking_comparison.svg")
