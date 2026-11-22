import numpy as np
import pandas as pd

from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    rand_score,
    cohen_kappa_score
)
from itertools import combinations

# =========================
# 定义数据
# =========================

data_01 = {
    "KB7": [('Stud8', 0.0705)],
    "KB6": [('Stud3', 0.0548), ('Stud12', 0.0529)],
    "KB5": [('Stud15', 0.0410)],
    "KB4": [],
    "KB3": [('Stud2', 0.0216), ('Stud16', 0.0269), ('Stud19', 0.0258)],
    "KB2": [('Stud1', 0.0133), ('Stud9', 0.0159), ('Stud17', 0.0148), ('Stud18', 0.0194)],
    "KB1": [('Stud4', -0.0036), ('Stud5', -0.0174), ('Stud6', 0.0011), ('Stud7', -0.0193), ('Stud10', -0.0025), ('Stud11', -0.0233), ('Stud13', 0.0101), ('Stud14', -0.0136), ('Stud20', -0.0345)],
}

data_2 = {
    "KB7": [('Stud8', 0.0693)],
    "KB6": [('Stud3', 0.0566)],
    "KB5": [('Stud12', 0.0461)],
    "KB4": [('Stud15', 0.0384), ('Stud19', 0.0317)],
    "KB3": [('Stud13', 0.0216), ('Stud16', 0.0264)],
    "KB2": [('Stud1', 0.0102), ('Stud2', 0.0151), ('Stud9', 0.0172), ('Stud17', 0.0171), ('Stud18', 0.0185)],
    "KB1": [('Stud4', -0.0014), ('Stud5', -0.0183), ('Stud6', 0.0003), ('Stud7', -0.0209), ('Stud10', -0.0082), ('Stud11', -0.0228), ('Stud14', -0.0111), ('Stud20', -0.0343)],
}

data_05 = {
    "KB7": [('Stud8', 0.0698)],
    "KB6": [('Stud3', 0.0546), ('Stud12', 0.0519)],
    "KB5": [('Stud15', 0.0404)],
    "KB4": [],
    "KB3": [('Stud16', 0.0267), ('Stud19', 0.0282)],
    "KB2": [('Stud1', 0.0148), ('Stud2', 0.0195), ('Stud9', 0.0152), ('Stud13', 0.0129), ('Stud17', 0.0151), ('Stud18', 0.0191)],
    "KB1": [('Stud4', -0.0041), ('Stud5', -0.0176), ('Stud6', 0.0010), ('Stud7', -0.0202), ('Stud10', -0.0040), ('Stud11', -0.0234), ('Stud14', -0.0122), ('Stud20', -0.0345)],
}

data_1 = {
    "KB7": [('Stud8', 0.0695)],
    "KB6": [('Stud3', 0.0547), ('Stud12', 0.0511)],
    "KB5": [('Stud15', 0.0399)],
    "KB4": [],
    "KB3": [('Stud16', 0.0266), ('Stud19', 0.0287)],
    "KB2": [('Stud1', 0.0137), ('Stud2', 0.0174), ('Stud9', 0.0155), ('Stud13', 0.0178), ('Stud17', 0.0156), ('Stud18', 0.0189)],
    "KB1": [('Stud4', -0.0028), ('Stud5', -0.0178), ('Stud6', 0.0002), ('Stud7', -0.0198), ('Stud10', -0.0074), ('Stud11', -0.0235), ('Stud14', -0.0115), ('Stud20', -0.0344)],
}

data_02 = {
    "KB7": [('Stud8', 0.0702)],
    "KB6": [('Stud3', 0.0546), ('Stud12', 0.0526)],
    "KB5": [('Stud15', 0.0408)],
    "KB4": [],
    "KB3": [('Stud2', 0.0213), ('Stud16', 0.0268), ('Stud19', 0.0264)],
    "KB2": [('Stud1', 0.0146), ('Stud9', 0.0160), ('Stud13', 0.0112), ('Stud17', 0.0138), ('Stud18', 0.0193)],
    "KB1": [('Stud4', -0.0035), ('Stud5', -0.0174), ('Stud6', 0.0011), ('Stud7', -0.0200), ('Stud10', -0.0026), ('Stud11', -0.0233), ('Stud14', -0.0136), ('Stud20', -0.0345)],
}

data_5 = {
    "KB7": [('Stud8', 0.0690)],
    "KB6": [('Stud3', 0.0580)],
    "KB5": [('Stud12', 0.0408)],
    "KB4": [('Stud15', 0.0347), ('Stud19', 0.0344)],
    "KB3": [('Stud9', 0.0220), ('Stud13', 0.0256), ('Stud16', 0.0250)],
    "KB2": [('Stud2', 0.0132), ('Stud17', 0.0168), ('Stud18', 0.0171)],
    "KB1": [('Stud1', 0.0093), ('Stud4', 0.0006), ('Stud5', -0.0191), ('Stud6', 0.0019), ('Stud7', -0.0208), ('Stud10', -0.0121), ('Stud11', -0.0228), ('Stud14', -0.0093), ('Stud20', -0.0340)],
}

data_10 = {
    "KB7": [('Stud8', 0.0690)],
    "KB6": [('Stud3', 0.0588)],
    "KB5": [],
    "KB4": [('Stud12', 0.0383), ('Stud15', 0.0297), ('Stud19', 0.0360)],
    "KB3": [('Stud9', 0.0244), ('Stud13', 0.0280), ('Stud16', 0.0261), ('Stud17', 0.0207)],
    "KB2": [('Stud18', 0.0148)],
    "KB1": [('Stud1', 0.0086), ('Stud2', 0.0096), ('Stud4', 0.0020), ('Stud5', -0.0209), ('Stud6', 0.0033), ('Stud7', -0.0212), ('Stud10', -0.0129), ('Stud11', -0.0227), ('Stud14', -0.0079), ('Stud20', -0.0337)],
}

# =========================
# 分类边界
# =========================

classfy_01 = [0.0101, 0.0201, 0.0302, 0.0403, 0.0504, 0.0604, 0.0705]
classfy_02 = [0.0100, 0.0201, 0.0301, 0.0401, 0.0501, 0.0602, 0.0702]
classfy_05 = [0.0100, 0.0199, 0.0299, 0.0399, 0.0499, 0.0598, 0.0698]
classfy_1 = [0.0099, 0.0199, 0.0298, 0.0397, 0.0497, 0.0596, 0.0695]
classfy_2 = [0.0099, 0.0198, 0.0297, 0.0396, 0.0495, 0.0594, 0.0693]
classfy_5 = [0.0099, 0.0197, 0.0296, 0.0394, 0.0493, 0.0591, 0.0690]
classfy_10 = [0.0099, 0.0197, 0.0296, 0.0394, 0.0493, 0.0591, 0.0690]

# ============================================================
# 1. Organize the data you have already defined
# ============================================================

theta_data = {
    0.1: data_01,
    0.2: data_02,
    0.5: data_05,
    1.0: data_1,
    2.0: data_2,
    5.0: data_5,
    10.0: data_10
}

theta_boundaries = {
    0.1: classfy_01,
    0.2: classfy_02,
    0.5: classfy_05,
    1.0: classfy_1,
    2.0: classfy_2,
    5.0: classfy_5,
    10.0: classfy_10
}

BASELINE = 2


# ============================================================
# 2. Convert dictionaries into score and classification tables
# ============================================================

def extract_score_and_class(data):
    """
    Convert:
       {'KB7': [('Stud8', 0.031)], ...}
    into:
       score_dict = {'Stud8': 0.031, ...}
       class_dict = {'Stud8': 'KB7', ...}
    """

    score_dict = {}
    class_dict = {}

    for category, items in data.items():

        for alternative, score in items:

            if alternative in score_dict:
                raise ValueError(f"{alternative} appears more than once.")
            score_dict[alternative] = score
            class_dict[alternative] = category
    return score_dict, class_dict


score_maps = {}
class_maps = {}

for theta, data in theta_data.items():
    score_maps[theta], class_maps[theta] = extract_score_and_class(data)

# Make sure Stud1, ..., Stud20 are in numerical order
alternatives = sorted(score_maps[BASELINE].keys(), key=lambda x: int(x.replace("Stud", "")))

# Score table
score_df = pd.DataFrame({theta: pd.Series(score_maps[theta]) for theta in theta_data}).reindex(alternatives)

# Classification table
class_df = pd.DataFrame({theta: pd.Series(class_maps[theta]) for theta in theta_data}).reindex(alternatives)

print("\nIBM score table:")
print(score_df)

print("\nClassification table:")
print(class_df)

# ============================================================
# 3. Generate rankings directly from IBM scores
# ============================================================

rank_df = score_df.rank(axis=0, ascending=False, method="min")

print("\nRank table:")
print(rank_df)


# ============================================================
# 4. Rank reversal frequency
# ============================================================

def rank_reversal_frequency(rank_ref, rank_test):
    """
    Strict pairwise rank reversal.
    A reversal occurs when:
        A > B in baseline,
    but
        A < B in the tested scenario.
    Ties are not counted as strict reversals.
    Denominator = n(n-1)/2.
    """

    a = np.asarray(rank_ref, dtype=float)
    b = np.asarray(rank_test, dtype=float)

    n = len(a)

    reversal_number = 0

    for i, j in combinations(range(n), 2):

        baseline_relation = np.sign(a[i] - a[j])

        test_relation = np.sign(b[i] - b[j])

        if baseline_relation * test_relation < 0:
            reversal_number += 1

    total_pairs = n * (n - 1) / 2

    reversal_frequency = (reversal_number / total_pairs)

    return reversal_number, reversal_frequency


# ============================================================
# 5. Top-k Jaccard similarity
# ============================================================

def top_k_set(rank_series, k):
    return set(rank_series.index[rank_series <= k])


def jaccard_similarity(a, b):
    union = a | b

    if len(union) == 0:
        return 1.0

    return len(a & b) / len(union)


# ============================================================
# 6. Ranking stability
# ============================================================

baseline_rank = rank_df[BASELINE]

ranking_results = []

for theta in rank_df.columns:
    current_rank = rank_df[theta]

    # Spearman correlation
    rho = spearmanr(baseline_rank, current_rank).statistic

    # Kendall tau-b
    tau = kendalltau(baseline_rank, current_rank, variant="b").statistic

    # Rank reversals
    reversal_number, rrf = rank_reversal_frequency(baseline_rank, current_rank)

    # Rank displacement
    rank_difference = np.abs(current_rank - baseline_rank)

    mean_rank_change = (rank_difference.mean())

    max_rank_change = (rank_difference.max())

    # Top-k stability
    top1_jaccard = jaccard_similarity(top_k_set(baseline_rank, 1), top_k_set(current_rank, 1))

    top3_jaccard = jaccard_similarity(top_k_set(baseline_rank, 3), top_k_set(current_rank, 3))

    top5_jaccard = jaccard_similarity(top_k_set(baseline_rank, 5), top_k_set(current_rank, 5))

    ranking_results.append({
        "Theta": theta,
        "Spearman_rho": rho,
        "Kendall_tau_b": tau,
        "Rank_reversal_number": reversal_number,
        "Rank_reversal_frequency": rrf,
        "Rank_reversal_frequency_percent":
            rrf * 100,
        "Mean_absolute_rank_change":
            mean_rank_change,
        "Maximum_rank_change":
            max_rank_change,
        "Top1_Jaccard":
            top1_jaccard,
        "Top3_Jaccard":
            top3_jaccard,
        "Top5_Jaccard":
            top5_jaccard
    })

ranking_results_df = pd.DataFrame(ranking_results)

print("\n======================================")
print("Ranking stability")
print("======================================")

print(ranking_results_df.round(4).to_string(index=False))

# ============================================================
# 7. Classification stability
# ============================================================

# Ordered category mapping
category_number = {
    "KB1": 1,
    "KB2": 2,
    "KB3": 3,
    "KB4": 4,
    "KB5": 5,
    "KB6": 6,
    "KB7": 7
}

baseline_class = class_df[BASELINE]

classification_results = []

for theta in class_df.columns:
    current_class = class_df[theta]
    # --------------------------------------------------------
    # String labels for ARI, NMI, RI
    # --------------------------------------------------------
    y_baseline = (baseline_class.values)
    y_current = (current_class.values)
    # --------------------------------------------------------
    # Numerical ordered labels for ordinal metrics
    # --------------------------------------------------------
    baseline_number = (baseline_class.map(category_number).values)
    current_number = (current_class.map(category_number).values)
    # --------------------------------------------------------
    # Exact classification agreement
    # --------------------------------------------------------
    exact_agreement = np.mean(baseline_number == current_number)
    # --------------------------------------------------------
    # Adjusted Rand Index
    # --------------------------------------------------------
    ari = adjusted_rand_score(y_baseline, y_current)
    # --------------------------------------------------------
    # Normalized Mutual Information
    # --------------------------------------------------------
    nmi = normalized_mutual_info_score(y_baseline, y_current)
    # --------------------------------------------------------
    # Rand Index
    # --------------------------------------------------------
    ri = rand_score(y_baseline, y_current)
    # --------------------------------------------------------
    # Quadratic weighted Cohen's kappa
    #
    # Because KB1-KB7 are ORDERED categories.
    # labels=[1,...,7] ensures the same ordinal scale
    # is used for every theta.
    # --------------------------------------------------------
    weighted_kappa = cohen_kappa_score(baseline_number, current_number, labels=list(range(1, 8)), weights="quadratic")
    # --------------------------------------------------------
    # Category displacement
    # --------------------------------------------------------
    class_difference = np.abs(baseline_number - current_number)
    mean_class_change = (class_difference.mean())
    max_class_change = (class_difference.max())
    # Percentage remaining within one category
    within_one_category = np.mean(class_difference <= 1)
    # --------------------------------------------------------
    # Highest class KB7 stability
    # --------------------------------------------------------
    baseline_KB7 = set(baseline_class.index[baseline_class == "KB7"])
    current_KB7 = set(current_class.index[current_class == "KB7"])
    KB7_jaccard = jaccard_similarity(baseline_KB7, current_KB7)

    # Retention of baseline KB7 members
    if len(baseline_KB7) > 0:
        KB7_retention = (len(baseline_KB7 & current_KB7) / len(baseline_KB7))
    else:
        KB7_retention = np.nan

    classification_results.append({
        "Theta":
            theta,
        "Classification_agreement":
            exact_agreement,
        "Classification_agreement_percent":
            exact_agreement * 100,
        "Adjusted_Rand_Index":
            ari,
        "Normalized_Mutual_Information":
            nmi,
        "Rand_Index":
            ri,
        "Quadratic_weighted_Kappa":
            weighted_kappa,
        "Mean_category_change":
            mean_class_change,
        "Maximum_category_change":
            max_class_change,
        "Within_one_category":
            within_one_category,
        "Within_one_category_percent":
            within_one_category * 100,
        "KB7_Jaccard":
            KB7_jaccard,
        "KB7_retention":
            KB7_retention,
        "Number_in_KB7":
            len(current_KB7)
    })

classification_results_df = pd.DataFrame(classification_results)

print("\n======================================")
print("Classification stability")
print("======================================")

print(classification_results_df.round(4).to_string(index=False))

# ============================================================
# 8. Identify alternatives that change categories
# ============================================================

change_records = []

for theta in class_df.columns:
    if theta == BASELINE:
        continue
    for alt in alternatives:
        base_cat = (class_df.loc[alt, BASELINE])
        test_cat = (class_df.loc[alt, theta])
        if base_cat != test_cat:
            base_num = (category_number[base_cat])
            test_num = (category_number[test_cat])
            change_records.append({
                "Theta":
                    theta,
                "Alternative":
                    alt,
                "Baseline_category":
                    base_cat,
                "New_category":
                    test_cat,
                "Category_shift":
                    test_num - base_num,
                "Absolute_shift":
                    abs(test_num - base_num)
            })

classification_changes_df = pd.DataFrame(change_records)

print("\n======================================")
print("Classification changes")
print("======================================")

print(classification_changes_df.to_string(index=False))

# ============================================================
# 9. Category distributions
# ============================================================

category_order = ["KB1", "KB2", "KB3", "KB4", "KB5", "KB6", "KB7"]

category_distribution = pd.DataFrame(
    {theta: class_df[theta].value_counts().reindex(category_order, fill_value=0) for theta in class_df.columns})

print("\n======================================")
print("Category distribution")
print("======================================")

print(category_distribution)

# ============================================================
# 10. Winner stability
# ============================================================

winner_results = []

baseline_winner = (score_df[BASELINE].idxmax())

for theta in score_df.columns:
    scores = score_df[theta]
    winner = scores.idxmax()
    sorted_scores = (scores.sort_values(ascending=False))
    best_score = (sorted_scores.iloc[0])
    second_score = (sorted_scores.iloc[1])
    recommendation_margin = (best_score - second_score)
    winner_results.append({
        "Theta":
            theta,
        "Winner":
            winner,
        "Winner_score":
            best_score,
        "Second_best":
            sorted_scores.index[1],
        "Second_best_score":
            second_score,
        "Recommendation_margin":
            recommendation_margin,
        "Baseline_winner_retained":
            int(winner == baseline_winner)
    })

winner_results_df = pd.DataFrame(winner_results)

print("\n======================================")
print("Final recommendation stability")
print("======================================")

print(winner_results_df.round(4).to_string(index=False))

# ============================================================
# 11. Export all results
# ============================================================

with pd.ExcelWriter("theta_sensitivity_analysis.xlsx") as writer:
    score_df.to_excel(writer, sheet_name="IBM_scores")
    rank_df.to_excel(writer, sheet_name="Ranks")
    class_df.to_excel(writer, sheet_name="Classifications")
    ranking_results_df.to_excel(writer, sheet_name="Ranking_stability", index=False)
    classification_results_df.to_excel(writer, sheet_name="Classification_stability", index=False)
    classification_changes_df.to_excel(writer, sheet_name="Classification_changes", index=False)
    category_distribution.to_excel(writer, sheet_name="Category_distribution")
    winner_results_df.to_excel(writer, sheet_name="Recommendation_stability", index=False)

print("\nResults exported to 'theta_sensitivity_analysis.xlsx'")
