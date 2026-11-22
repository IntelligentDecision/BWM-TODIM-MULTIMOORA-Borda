import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau
from itertools import combinations

# =========================================================
# 1. Rank data from Table 10
# =========================================================
# 说明：下表由 TODIM-MULTIMOORA 管线实算重新生成（scripts/run_evaluation 同款逻辑），
# 每个 theta 的名次均为 1..20 的严格排列（旧表系手工誊抄，存在并列/缺号错误）。
rank_df = pd.DataFrame(
    {
        0.1: [11, 7, 2, 15, 17, 13, 18, 1, 9, 14, 19, 3, 12, 16, 4, 5, 10, 8, 6, 20],
        0.2: [10, 7, 2, 15, 17, 13, 18, 1, 9, 14, 19, 3, 12, 16, 4, 5, 11, 8, 6, 20],
        0.5: [11, 7, 2, 15, 17, 13, 18, 1, 9, 14, 19, 3, 12, 16, 4, 6, 10, 8, 5, 20],
        1.0: [12, 9, 2, 14, 17, 13, 18, 1, 11, 15, 19, 3, 8, 16, 4, 6, 10, 7, 5, 20],
        2.0: [12, 11, 2, 14, 17, 13, 18, 1, 9, 15, 19, 3, 7, 16, 4, 6, 10, 8, 5, 20],
        5.0: [12, 11, 2, 14, 17, 13, 18, 1, 8, 16, 19, 3, 6, 15, 4, 7, 10, 9, 5, 20],
        10.0: [12, 11, 2, 14, 17, 13, 18, 1, 8, 16, 19, 3, 6, 15, 5, 7, 9, 10, 4, 20],
    }, index=[f"stud{i}" for i in range(1, 21)]
)

# Default/reference value of theta
BASELINE = 2
baseline_rank = rank_df[BASELINE]


# =========================================================
# 2. Rank reversal frequency
# =========================================================
def rank_reversal_frequency(rank_ref, rank_test):
    """
    Count strict pairwise rank reversals.
    If A is ranked above B in the reference scenario
    but below B in the tested scenario, one reversal occurs.
    Ties are not regarded as strict reversals.
    """
    rank_ref = np.asarray(rank_ref, dtype=float)
    rank_test = np.asarray(rank_test, dtype=float)
    n = len(rank_ref)
    reversals = 0
    for i, j in combinations(range(n), 2):
        sign_ref = np.sign(rank_ref[i] - rank_ref[j])
        sign_test = np.sign(rank_test[i] - rank_test[j])

        # opposite signs = strict rank reversal
        if sign_ref * sign_test < 0:
            reversals += 1

    total_pairs = n * (n - 1) / 2

    return reversals, reversals / total_pairs


# =========================================================
# 3. Top-k Jaccard stability
# =========================================================
def top_k_set(rank_series, k):
    """
    Alternatives whose rank <= k.
    This naturally keeps tied alternatives.
    """
    return set(rank_series.index[rank_series <= k])


def jaccard_similarity(set_a, set_b):
    if len(set_a | set_b) == 0:
        return 1.0

    return len(set_a & set_b) / len(set_a | set_b)


# =========================================================
# 4. Calculate all metrics
# =========================================================
results = []

for theta in rank_df.columns:
    current_rank = rank_df[theta]

    # Spearman correlation
    rho, _ = spearmanr(baseline_rank, current_rank)

    # Kendall tau-b
    tau, _ = kendalltau(baseline_rank, current_rank, variant="b")

    # rank reversal
    reversal_number, reversal_frequency = rank_reversal_frequency(baseline_rank, current_rank)

    # absolute rank displacement
    absolute_change = np.abs(current_rank - baseline_rank)

    mean_absolute_change = absolute_change.mean()
    max_rank_change = absolute_change.max()

    # exact rank retention
    exact_rank_stability = (current_rank == baseline_rank).mean()

    # Top-1 stability
    top1_ref = top_k_set(baseline_rank, 1)
    top1_test = top_k_set(current_rank, 1)

    top1_jaccard = jaccard_similarity(top1_ref, top1_test)

    # Top-3 stability
    top3_ref = top_k_set(baseline_rank, 3)
    top3_test = top_k_set(current_rank, 3)

    top3_jaccard = jaccard_similarity(top3_ref, top3_test)

    # Top-5 stability
    top5_ref = top_k_set(baseline_rank, 5)
    top5_test = top_k_set(current_rank, 5)

    top5_jaccard = jaccard_similarity(top5_ref, top5_test)

    results.append(
        [
            theta,
            rho,
            tau,
            reversal_number,
            reversal_frequency,
            mean_absolute_change,
            max_rank_change,
            exact_rank_stability,
            top1_jaccard,
            top3_jaccard,
            top5_jaccard
        ]
    )

results_df = pd.DataFrame(
    results,
    columns=[
        "Theta",
        "Spearman_rho",
        "Kendall_tau_b",
        "Reversal_number",
        "Reversal_frequency",
        "Mean_absolute_rank_change",
        "Maximum_rank_change",
        "Exact_rank_stability",
        "Top1_Jaccard",
        "Top3_Jaccard",
        "Top5_Jaccard"
    ]
)
# Convert frequencies to percentage
results_df["Reversal_frequency_percent"] = (results_df["Reversal_frequency"] * 100)
results_df["Exact_rank_stability_percent"] = (results_df["Exact_rank_stability"] * 100)
print(results_df.round(4).to_string(index=False))
# Optional export
results_df.to_excel("theta_ranking_stability.xlsx", index=False)
