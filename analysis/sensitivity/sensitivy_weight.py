"""
TODIM-MULTMOOA Evaluation System for All Learners.
Original author: CTBU_XuBJ
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

LinguisticTuple = tuple[str, float]
DecisionMatrix = list[list[float]]
RankedResults = list[tuple[str, float]]

OUTPUT_DIR = Path("evaluation_results")
RESULT_FILE_PREFIX = "TODIM_MULTMOOA_Results"

LINGUISTIC_TERM_SET: dict[str, int] = {
    "s_0": 0,
    "s_1": 1,
    "s_2": 2,
    "s_3": 3,
    "s_4": 4,
    "s_5": 5,
    "s_6": 6,
}

# Weight vector for TODIM criteria.
CRITERIA_WEIGHTS = [1.0, 0.1622, 0.3964, 0.5946, 0.2973, 0.5135]

# TODIM loss attenuation coefficient.
LOSS_ATTENUATION_FACTOR = 2

# Comprehensive weight vector used by MULTIMOORA methods.
COMPREHENSIVE_WEIGHTS = [0.3374, 0.0547, 0.1337, 0.2006, 0.1003, 0.1733]

# All criteria are benefit criteria in the original script.
BENEFIT_CRITERIA_COUNT = len(COMPREHENSIVE_WEIGHTS)

RAW_DECISION_MATRIX: list[list[LinguisticTuple]] = [
    [("s_3", -0.28), ("s_0", 0.23), ("s_2", 0.27), ("s_5", 0.44), ("s_3", 0.45), ("s_5", 0.28)],
    [("s_2", 0.31), ("s_0", 0.43), ("s_4", 0.37), ("s_5", -0.43), ("s_6", 0.0), ("s_5", 0.39)],
    [("s_5", 0.25), ("s_4", 0.42), ("s_6", 0.0), ("s_6", 0.0), ("s_0", 0.44), ("s_4", 0.29)],
    [("s_5", 0.21), ("s_1", 0.22), ("s_3", 0.18), ("s_0", 0.29), ("s_1", 0.13), ("s_2", 0.19)],
    [("s_1", 0.48), ("s_5", -0.16), ("s_5", 0.34), ("s_0", 0.22), ("s_2", 0.27), ("s_4", 0.19)],
    [("s_4", 0.15), ("s_0", 0.38), ("s_2", 0.27), ("s_4", -0.24), ("s_1", 0.18), ("s_0", 0.43)],
    [("s_1", 0.31), ("s_5", 0.37), ("s_0", 0.4), ("s_6", 0.0), ("s_2", 0.32), ("s_1", 0.45)],
    [("s_6", 0.0), ("s_4", -0.25), ("s_4", 0.46), ("s_4", 0.44), ("s_6", 0.0), ("s_3", 0.25)],
    [("s_6", 0.0), ("s_1", 0.21), ("s_5", 0.2), ("s_5", 0.24), ("s_0", 0.43), ("s_0", 0.41)],
    [("s_2", 0.44), ("s_0", 0.26), ("s_6", 0.0), ("s_1", 0.39), ("s_3", 0.31), ("s_1", 0.28)],
    [("s_0", 0.44), ("s_2", 0.12), ("s_3", 0.4), ("s_2", 0.47), ("s_3", 0.49), ("s_6", 0.0)],
    [("s_4", 0.38), ("s_1", 0.21), ("s_5", -0.28), ("s_4", 0.43), ("s_3", 0.19), ("s_3", 0.46)],
    [("s_6", 0.0), ("s_1", 0.22), ("s_2", 0.2), ("s_5", 0.4), ("s_6", 0.0), ("s_0", 0.16)],
    [("s_4", 0.44), ("s_1", 0.34), ("s_1", 0.28), ("s_0", 0.23), ("s_5", 0.3), ("s_1", 0.2)],
    [("s_3", 0.29), ("s_0", 0.43), ("s_2", 0.23), ("s_6", 0.0), ("s_5", 0.47), ("s_5", 0.46)],
    [("s_6", 0.0), ("s_2", 0.26), ("s_1", 0.22), ("s_3", 0.3), ("s_4", 0.5), ("s_1", 0.21)],
    [("s_5", 0.39), ("s_4", 0.46), ("s_2", 0.46), ("s_0", 0.33), ("s_3", 0.17), ("s_6", 0.0)],
    [("s_5", 0.19), ("s_1", 0.24), ("s_5", 0.3), ("s_1", 0.25), ("s_1", 0.14), ("s_2", 0.4)],
    [("s_5", 0.23), ("s_5", 0.31), ("s_6", 0.0), ("s_3", 0.44), ("s_0", 0.31), ("s_2", 0.42)],
    [("s_0", 0.21), ("s_1", 0.38), ("s_0", 0.3), ("s_0", 0.39), ("s_1", 0.12), ("s_1", 0.3)],
]


class ResultLogger:
    """Print results to the console and persist them to a result file."""

    def __init__(self, output_dir: Path = OUTPUT_DIR) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.file_path = output_dir / f"{RESULT_FILE_PREFIX}_{timestamp}.txt"

    def write(self, content: object = "", title: str | None = None) -> None:
        """Print content and append it to the result file."""
        lines: list[str] = []

        if title:
            lines.append(f"\n=== {title} ===")
        lines.append(str(content))

        for line in lines:
            print(line)

        with self.file_path.open("a", encoding="utf-8") as file:
            file.write("\n".join(lines) + "\n")


def learner_name(index: int) -> str:
    """Return the 1-based learner label used in reports."""
    return f"Stud{index + 1}"


def calculate_numerical_scale(
        linguistic_terms: dict[str, int],
        term: str,
        alpha: float,
) -> float:
    """Convert a 2-tuple linguistic value into a numerical scale value."""
    current_index = int(term.split("_")[1])
    current_value = linguistic_terms[term]

    if alpha >= 0 and f"s_{current_index + 1}" in linguistic_terms:
        next_value = linguistic_terms[f"s_{current_index + 1}"]
        return current_value + alpha * (next_value - current_value)

    previous_key = f"s_{current_index - 1}"
    if alpha < 0 and previous_key not in linguistic_terms:
        raise ValueError(f"Cannot apply negative alpha {alpha} to the first term {term}.")

    previous_value = linguistic_terms.get(previous_key, current_value)
    return current_value + alpha * (current_value - previous_value)


def transform_to_numerical_matrix(
        raw_matrix: Sequence[Sequence[LinguisticTuple]],
        linguistic_terms: dict[str, int],
) -> DecisionMatrix:
    """Convert the raw 2-tuple linguistic decision matrix into numerical values."""
    return [
        [calculate_numerical_scale(linguistic_terms, term, alpha) for term, alpha in row]
        for row in raw_matrix
    ]


def calculate_todim_dominance_matrix(
        raw_matrix: Sequence[Sequence[LinguisticTuple]],
        linguistic_terms: dict[str, int],
        weights: Sequence[float],
        loss_attenuation_factor: float,
) -> DecisionMatrix:
    """Calculate the overall TODIM relative dominance matrix."""
    weight_sum = sum(weights)
    criterion_count = len(raw_matrix[0])
    learner_count = len(raw_matrix)
    overall_dominance_by_criterion: DecisionMatrix = []

    for criterion_index in range(criterion_count):
        criterion_scores: list[float] = []

        for learner_i in range(learner_count):
            dominance_sum = 0.0
            value_i = calculate_numerical_scale(
                linguistic_terms,
                raw_matrix[learner_i][criterion_index][0],
                raw_matrix[learner_i][criterion_index][1],
            )

            for learner_k in range(learner_count):
                value_k = calculate_numerical_scale(
                    linguistic_terms,
                    raw_matrix[learner_k][criterion_index][0],
                    raw_matrix[learner_k][criterion_index][1],
                )

                if value_i > value_k:
                    dominance = ((weights[criterion_index] / weight_sum) * (value_i - value_k)) ** 0.5
                elif value_i == value_k:
                    dominance = 0.0
                else:
                    dominance = -((weight_sum / weights[criterion_index]) * (
                                value_k - value_i)) ** 0.5 / loss_attenuation_factor

                dominance_sum += dominance

            criterion_scores.append(float(round(dominance_sum, 4)))

        overall_dominance_by_criterion.append(criterion_scores)

    return np.asarray(overall_dominance_by_criterion, dtype=float).T.tolist()


def ratio_system(
        decision_matrix: Sequence[Sequence[float]],
        weights: Sequence[float],
        benefit_criteria_count: int,
) -> tuple[list[float], RankedResults, RankedResults]:
    """Calculate learner scores and rankings using the ratio system method."""
    results: RankedResults = []
    values: list[float] = []

    for learner_index, row in enumerate(decision_matrix):
        weighted_values = [value * weight for value, weight in zip(row, weights)]
        score = sum(weighted_values[:benefit_criteria_count]) - sum(
            weighted_values[benefit_criteria_count:]
        )
        rounded_score = float(round(score, 4))
        values.append(rounded_score)
        results.append((learner_name(learner_index), rounded_score))

    sorted_results = sorted(results, key=lambda item: item[1], reverse=True)
    return values, results, sorted_results


def reference_point_method(
        decision_matrix: Sequence[Sequence[float]],
        weights: Sequence[float],
        benefit_criteria_count: int,
) -> tuple[list[float], RankedResults, RankedResults]:
    """Calculate learner scores and rankings using the reference point method."""
    matrix = np.asarray(decision_matrix, dtype=float)
    reference_points: list[float] = []

    for criterion_index, criterion_values in enumerate(matrix.T):
        if criterion_index < benefit_criteria_count:
            reference_points.append(float(np.max(criterion_values)))
        else:
            reference_points.append(float(np.min(criterion_values)))

    values: list[float] = []
    results: RankedResults = []

    for learner_index, row in enumerate(matrix):
        distances = [
            abs(weight * reference_point - weight * value)
            for value, reference_point, weight in zip(row, reference_points, weights)
        ]
        score = float(round(max(distances), 4))
        values.append(score)
        results.append((learner_name(learner_index), score))

    sorted_results = sorted(results, key=lambda item: item[1])
    return values, results, sorted_results


def full_multiplicative_method(
        decision_matrix: Sequence[Sequence[float]],
        weights: Sequence[float],
        benefit_criteria_count: int,
) -> tuple[list[float], RankedResults, RankedResults]:
    """Calculate learner scores and rankings using the full multiplicative method."""
    matrix = np.asarray(decision_matrix, dtype=float)
    min_values = np.min(matrix, axis=0)

    values: list[float] = []
    results: RankedResults = []

    for learner_index, row in enumerate(matrix):
        weighted_values = [
            (value - min_value + 1) ** weight
            for value, min_value, weight in zip(row, min_values, weights)
        ]
        benefit_product = multiply(weighted_values[:benefit_criteria_count])
        cost_product = multiply(weighted_values[benefit_criteria_count:])
        score = float(round(benefit_product / cost_product, 4))
        values.append(score)
        results.append((learner_name(learner_index), score))

    sorted_results = sorted(results, key=lambda item: item[1], reverse=True)
    return values, results, sorted_results


def multiply(values: Iterable[float]) -> float:
    """Return the product of the given values."""
    result = 1.0
    for value in values:
        result *= value
    return result


def rankings_from_sorted_results(sorted_results: RankedResults, learner_count: int) -> list[int]:
    """Convert sorted ranking results into rankings by original learner order."""
    rankings: list[int | None] = [None] * learner_count

    for rank, (learner, _score) in enumerate(sorted_results, start=1):
        learner_index = int(learner.replace("Stud", "")) - 1
        rankings[learner_index] = rank

    if any(rank is None for rank in rankings):
        raise ValueError("Some learners are missing in sorted results.")

    return [int(rank) for rank in rankings]


def standardize_values(values: Sequence[float]) -> list[float]:
    """Standardize one-dimensional evaluation values by Euclidean norm."""
    norm = sum(value ** 2 for value in values) ** 0.5
    if norm == 0:
        raise ValueError("Cannot standardize values with zero Euclidean norm.")
    return [value / norm for value in values]


def standardize_values1(values: Sequence[float]) -> list[float]:
    """Min-shift + Euclidean norm (mirrors src/todim_multimoora/borda.py)."""
    minimum = min(values)
    norm = sum((value - minimum) ** 2 for value in values) ** 0.5
    if norm == 0:
        raise ValueError("Cannot standardize values with zero Euclidean norm.")
    return [(value - minimum) / norm for value in values]


def borda_rule_calculation(
        evaluation_values_list: Sequence[Sequence[float]],
        rankings_list: Sequence[Sequence[int]],
) -> tuple[list[float], RankedResults, RankedResults]:
    """Calculate comprehensive evaluation values based on the Borda rule."""
    standardized_ratio = standardize_values1(evaluation_values_list[0])
    standardized_reference = standardize_values(evaluation_values_list[1])
    standardized_multiplicative = standardize_values(evaluation_values_list[2])

    learner_count = len(standardized_ratio)
    denominator = learner_count * (learner_count + 1) / 2

    values: list[float] = []
    results: RankedResults = []

    for learner_index in range(learner_count):
        score = (
                standardized_ratio[learner_index]
                * (learner_count - rankings_list[0][learner_index] + 1)
                / denominator
                - standardized_reference[learner_index]
                * rankings_list[1][learner_index]
                / denominator
                + standardized_multiplicative[learner_index]
                * (learner_count - rankings_list[2][learner_index] + 1)
                / denominator
        )
        rounded_score = float(round(score, 4))
        values.append(rounded_score)
        results.append((learner_name(learner_index), rounded_score))

    sorted_results = sorted(results, key=lambda item: item[1], reverse=True)
    return values, results, sorted_results


def classification_rule_01(num_levels: int, max_evaluation_value: float) -> list[float]:
    """Calculate classification boundaries based on the number of levels."""
    return [
        round(((num_levels - level) / num_levels) * max_evaluation_value, 4)
        for level in range(1, num_levels)
    ]


def classify_students(
        evaluation_scores: Sequence[float],
        classification_boundaries: Sequence[float],
) -> dict[str, RankedResults]:
    """Classify students based on evaluation values and classification boundaries."""
    classified_students: dict[str, RankedResults] = {
        f"Level{level}": [] for level in range(1, len(classification_boundaries) + 1)
    }

    for learner_index, score in enumerate(evaluation_scores):
        for level, threshold in enumerate(classification_boundaries, start=1):
            if score <= threshold:
                classified_students[f"Level{level}"].append((learner_name(learner_index), score))
                break

    return classified_students


def classify_learners(
        num_levels: int,
        evaluation_results: Sequence[float],
        logger: ResultLogger,
) -> dict[str, RankedResults]:
    """Classify learners and log the classification results."""
    boundaries = sorted(classification_rule_01(num_levels, max(evaluation_results)))
    boundaries.append(max(evaluation_results))

    classification_result = classify_students(evaluation_results, boundaries)

    logger.write(f"Classification Boundaries (Rule 1): {boundaries}", "Learner Classification Results")
    logger.write("Classification Results:")

    for level, students in classification_result.items():
        if students:
            logger.write(f"{level}: {students}")

    return classification_result


def log_ranked_results(title: str, sorted_results: RankedResults, logger: ResultLogger,
                       rank_label: str = "Rank") -> None:
    """Log sorted ranking results with a consistent format."""
    logger.write(title, title)
    for rank, (learner, score) in enumerate(sorted_results, start=1):
        logger.write(f"{rank_label} {rank}: {learner} = {score}")


def initialize_report(logger: ResultLogger) -> None:
    """Write report metadata to the result file."""
    logger.write("TODIM-MULTMOOA Learner Evaluation Results")
    logger.write(f"Generated Time: {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.write("=" * 60)


def run_evaluation(logger: ResultLogger) -> None:
    """Run the full TODIM-MULTMOOA evaluation workflow."""
    initialize_report(logger)

    logger.write("Original Decision Matrix Data (20 learners × 6 evaluation criteria):", "Initial Data")
    for index, row in enumerate(RAW_DECISION_MATRIX):
        logger.write(f"{learner_name(index)}: {row}")

    logger.write(f"Linguistic Term Set Mapping: {LINGUISTIC_TERM_SET}", "Parameter Settings")
    logger.write(f"Weight Vector: {CRITERIA_WEIGHTS}")
    logger.write(f"Theta Parameter: {LOSS_ATTENUATION_FACTOR}")

    numerical_matrix = transform_to_numerical_matrix(
        RAW_DECISION_MATRIX,
        LINGUISTIC_TERM_SET,
    )
    logger.write("Numerical Matrix after NS Transformation:", "NS Value Calculation Results")
    for index, row in enumerate(numerical_matrix):
        logger.write(f"{learner_name(index)}: {[round(value, 4) for value in row]}")

    decision_matrix = calculate_todim_dominance_matrix(
        RAW_DECISION_MATRIX,
        LINGUISTIC_TERM_SET,
        CRITERIA_WEIGHTS,
        LOSS_ATTENUATION_FACTOR,
    )
    logger.write(
        f"TODIM Relative Dominance Matrix calculation completed, "
        f"{len(COMPREHENSIVE_WEIGHTS)} evaluation criteria in total",
        "TODIM Relative Dominance Calculation",
    )

    logger.write("Overall Relative Dominance Matrix:", "Overall Relative Dominance")
    logger.write(np.asarray(decision_matrix))
    logger.write(f"Comprehensive Weight Vector: {COMPREHENSIVE_WEIGHTS}")

    ratio_values, _ratio_results, sorted_ratio_results = ratio_system(
        decision_matrix,
        COMPREHENSIVE_WEIGHTS,
        BENEFIT_CRITERIA_COUNT,
    )
    log_ranked_results("Decision Results and Ranking under Ratio System Method:", sorted_ratio_results, logger)
    logger.write(f"Ratio System Evaluation Values: {ratio_values}")

    reference_values, _reference_results, sorted_reference_results = reference_point_method(
        decision_matrix,
        COMPREHENSIVE_WEIGHTS,
        BENEFIT_CRITERIA_COUNT,
    )
    log_ranked_results(
        "Decision Results and Ranking under Reference Point Method:",
        sorted_reference_results,
        logger,
    )
    logger.write(f"Reference Point Method Evaluation Values: {reference_values}")

    multiplicative_values, _multiplicative_results, sorted_multiplicative_results = (
        full_multiplicative_method(
            decision_matrix,
            COMPREHENSIVE_WEIGHTS,
            BENEFIT_CRITERIA_COUNT,
        )
    )
    log_ranked_results(
        "Decision Results and Ranking under Full Multiplicative Method:",
        sorted_multiplicative_results,
        logger,
    )
    logger.write(f"Full Multiplicative Method Evaluation Values: {multiplicative_values}")

    learner_count = len(ratio_values)
    ratio_rankings = rankings_from_sorted_results(sorted_ratio_results, learner_count)
    reference_rankings = rankings_from_sorted_results(sorted_reference_results, learner_count)
    multiplicative_rankings = rankings_from_sorted_results(sorted_multiplicative_results, learner_count)

    evaluation_values_list = [ratio_values, reference_values, multiplicative_values]
    rankings_list = [ratio_rankings, reference_rankings, multiplicative_rankings]

    logger.write("Ranking Data Imported from Previous Results:", "Borda Rule Input Data")
    logger.write(f"Ratio System Evaluation Values: {ratio_values}")
    logger.write(f"Ratio System Rankings: {ratio_rankings}")
    logger.write(f"Reference Point Method Evaluation Values: {reference_values}")
    logger.write(f"Reference Point Method Rankings: {reference_rankings}")
    logger.write(f"Full Multiplicative Method Evaluation Values: {multiplicative_values}")
    logger.write(f"Full Multiplicative Method Rankings: {multiplicative_rankings}")

    borda_values, _borda_results, sorted_borda_results = borda_rule_calculation(
        evaluation_values_list,
        rankings_list,
    )
    log_ranked_results(
        "Borda Comprehensive Evaluation Results:",
        sorted_borda_results,
        logger,
        rank_label="Overall Rank",
    )
    logger.write(f"Borda Comprehensive Evaluation Values: {borda_values}")

    final_rankings = rankings_from_sorted_results(sorted_borda_results, len(borda_values))
    logger.write("Final Comprehensive Results Imported from Borda:", "Final Comprehensive Results")
    logger.write(f"Final Comprehensive Evaluation Values: {borda_values}")
    logger.write(f"Final Rankings: {final_rankings}")

    final_classification_result = classify_learners(7, borda_values, logger)

    logger.write("\n" + "=" * 60, "Evaluation Summary Report")
    logger.write("Top 5 in Final Comprehensive Ranking:")
    for rank, (learner, score) in enumerate(sorted_borda_results[:5], start=1):
        logger.write(f"Rank {rank}: {learner} (Score: {score})")

    logger.write("\nBottom 5 in Final Comprehensive Ranking:")
    bottom_results = sorted_borda_results[-5:]
    first_bottom_rank = len(sorted_borda_results) - len(bottom_results) + 1
    for rank_offset, (learner, score) in enumerate(bottom_results):
        logger.write(f"Rank {first_bottom_rank + rank_offset}: {learner} (Score: {score})")

    logger.write("\nNumber of Learners by Level:")
    for level, learners in final_classification_result.items():
        if learners:
            logger.write(f"{level}: {len(learners)} learners")

    logger.write(f"\nResult file saved to: {logger.file_path}")
    print(f"\nAll calculation results have been saved to file: {logger.file_path}")


def main() -> None:
    """Script entry point."""
    logger = ResultLogger()
    run_evaluation(logger)


# 入口已移至文件末尾（先运行原始评价，再运行敏感性分析）


# ============================================================
# ============================================================
# PART B: BWM WEIGHT SENSITIVITY ANALYSIS
#
# 两级敏感性分析设计：
#   主分析 (Main analysis):
#       OAT (one-at-a-time) 确定性扰动 ±5%, ±10%, ±20%
#   补充分析 (Supplementary analysis):
#       Monte Carlo 全局随机扰动（所有权重同时变化，±20% 乘性范围）
#
# 说明：
#   1. 本部分直接复用上方原始模型中定义的常量和函数
#      （COMPREHENSIVE_WEIGHTS, LOSS_ATTENUATION_FACTOR,
#      RAW_DECISION_MATRIX, LINGUISTIC_TERM_SET,
#      BENEFIT_CRITERIA_COUNT, OUTPUT_DIR, classification_rule_01,
#      calculate_todim_dominance_matrix, ratio_system,
#      reference_point_method, full_multiplicative_method,
#      rankings_from_sorted_results, borda_rule_calculation,
#      learner_name），无需任何改动即可运行；
#   2. 统计指标（Spearman / Kendall tau-b / ARI / NMI /
#      Rand / 二次加权 Kappa / rankdata）全部采用下方纯 NumPy
#      实现，与 scipy.stats / sklearn.metrics 结果一致
#      （已经过数千组随机用例验证），因此本脚本不需要安装
#      scipy 或 sklearn，仅需 numpy、pandas、openpyxl；
#   3. 分类逻辑与原始模型 classify_learners 完全一致：
#      边界 = sorted(classification_rule_01(...)) + [max]，
#      每个情景按其自身 max 得分重新计算边界。
# ============================================================
# ============================================================

import pandas as pd


# ------------------------------------------------------------
# B-0. 纯 NumPy 统计函数（替代 scipy / sklearn，结果一致）
# ------------------------------------------------------------

def _rankdata(a, method="average"):
    """排名次（含并列处理），等价于 scipy.stats.rankdata。"""
    a = np.asarray(a, dtype=float)
    n = len(a)
    sorter = np.argsort(a, kind="mergesort")
    a_sorted = a[sorter]
    starts = np.flatnonzero(np.r_[True, a_sorted[1:] != a_sorted[:-1]])
    ends = np.r_[starts[1:], n]
    if method == "average":
        vals = (starts + ends - 1) / 2.0 + 1.0
    else:  # "min"
        vals = starts.astype(float) + 1.0
    group_id = np.repeat(np.arange(len(starts)), ends - starts)
    out = np.empty(n, dtype=float)
    out[sorter] = vals[group_id]
    return out


def _pearson(x, y):
    x = np.asarray(x, float) - np.mean(x)
    y = np.asarray(y, float) - np.mean(y)
    denom = np.sqrt((x @ x) * (y @ y))
    return (x @ y) / denom if denom > 0 else np.nan


def _spearman_rho(x, y):
    """等价于 scipy.stats.spearmanr(x, y).statistic。"""
    return _pearson(_rankdata(x), _rankdata(y))


def _kendall_tau_b(x, y):
    """等价于 scipy.stats.kendalltau(x, y, variant="b").statistic。"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    upper = np.triu_indices(len(x), 1)
    sx = np.sign(x[:, None] - x[None, :])[upper]
    sy = np.sign(y[:, None] - y[None, :])[upper]
    prod = sx * sy
    concordant = np.sum(prod > 0)
    discordant = np.sum(prod < 0)
    ties_x = np.sum((sx == 0) & (sy != 0))
    ties_y = np.sum((sx != 0) & (sy == 0))
    denom = np.sqrt((concordant + discordant + ties_x)
                    * (concordant + discordant + ties_y))
    return (concordant - discordant) / denom if denom > 0 else np.nan


def _contingency(a, b, labels=None):
    a = np.asarray(a)
    b = np.asarray(b)
    if labels is None:
        labels = np.union1d(np.unique(a), np.unique(b))
    index = {v: i for i, v in enumerate(labels)}
    table = np.zeros((len(labels), len(labels)))
    for x, y in zip(a, b):
        table[index[x], index[y]] += 1
    return table


def _comb2(v):
    return np.asarray(v, dtype=float) * (np.asarray(v, dtype=float) - 1) / 2.0


def _rand_index(a, b):
    """等价于 sklearn.metrics.rand_score。"""
    table = _contingency(a, b)
    n = table.sum()
    sum_cells = _comb2(table).sum()
    sum_rows = _comb2(table.sum(1)).sum()
    sum_cols = _comb2(table.sum(0)).sum()
    tn = _comb2(n) - sum_rows - sum_cols + sum_cells
    return (sum_cells + tn) / _comb2(n)


def _adjusted_rand_index(a, b):
    """等价于 sklearn.metrics.adjusted_rand_score（pair-counting 定义）。"""
    table = _contingency(a, b)
    n = table.sum()
    tp = _comb2(table).sum()
    sum_rows = _comb2(table.sum(1)).sum()
    sum_cols = _comb2(table.sum(0)).sum()
    fp = sum_cols - tp
    fn = sum_rows - tp
    tn = _comb2(n) - tp - fp - fn
    # 退化规则：两划分完全对应（仅标签重命名）时定义为 1.0
    if fn == 0 and fp == 0:
        return 1.0
    denom = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    return 2.0 * (tp * tn - fn * fp) / denom


def _normalized_mutual_information(a, b):
    """等价于 sklearn.metrics.normalized_mutual_info_score（默认 arithmetic 平均）。"""
    table = _contingency(a, b)
    n = table.sum()
    pi = table.sum(1) / n
    pj = table.sum(0) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        h_a = -(pi * np.where(pi > 0, np.log(pi), 0.0)).sum()
        h_b = -(pj * np.where(pj > 0, np.log(pj), 0.0)).sum()
        pij = table / n
        ratio = np.where(pij > 0, pij / np.outer(pi, pj), 1.0)
        mi = (pij * np.log(ratio)).sum()
    denom = (h_a + h_b) / 2.0
    return mi / denom if denom > 0 else 1.0


def _quadratic_weighted_kappa(a, b, labels):
    """等价于 sklearn.metrics.cohen_kappa_score(labels=..., weights="quadratic")。"""
    labels = list(labels)
    k = len(labels)
    table = _contingency(a, b, labels)
    n = table.sum()
    expected = np.outer(table.sum(1), table.sum(0)) / n
    weights = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2
    denom = (weights * expected).sum()
    if denom == 0:
        return 1.0 if np.array_equal(np.asarray(a), np.asarray(b)) else np.nan
    return 1.0 - (weights * table).sum() / denom


# ------------------------------------------------------------
# B-1. Parameter settings
# ------------------------------------------------------------

# Replace C1-C6 with the actual criterion names in the paper
# if necessary.
CRITERION_NAMES = ["C1", "C2", "C3", "C4", "C5", "C6"]

# Normalized BWM weights.
# Original: COMPREHENSIVE_WEIGHTS = [0.3374, 0.0547, 0.1337, 0.2006, 0.1003, 0.1733]
# They sum to 1 and are therefore used as the canonical BWM weight
# vector in the sensitivity analysis.
BASE_BWM_WEIGHTS = np.asarray(COMPREHENSIVE_WEIGHTS, dtype=float)
BASE_BWM_WEIGHTS = BASE_BWM_WEIGHTS / BASE_BWM_WEIGHTS.sum()

# Keep theta fixed during weight sensitivity analysis.
WEIGHT_SENSITIVITY_THETA = LOSS_ATTENUATION_FACTOR

# MAIN ANALYSIS: OAT perturbation levels
# -5%, -10%, -20%, +5%, +10%, +20%
# (i.e. ±5%, ±10%, ±20% around each criterion weight)
WEIGHT_PERTURBATIONS = [-0.20, -0.10, -0.05, 0.05, 0.10, 0.20]

# Number of classification levels (same as the original model)
NUM_LEVELS = 7

# SUPPLEMENTARY ANALYSIS: Monte Carlo settings
# MONTE_CARLO_RANGE = 0.20 gives multiplicative factors U(0.8, 1.2),
# consistent with the maximum OAT perturbation level (±20%).
MONTE_CARLO_SIMULATIONS = 5000
MONTE_CARLO_RANGE = 0.20
MONTE_CARLO_RANDOM_SEED = 42


# ------------------------------------------------------------
# B-2. Weight perturbation
# ------------------------------------------------------------

def perturb_one_weight(base_weights, criterion_index, delta):
    """
    One-at-a-time weight perturbation.

    The selected criterion weight is increased/decreased by the
    specified percentage. The remaining criterion weights are
    proportionally adjusted so that:

        1. all weights remain positive;
        2. sum(weights) = 1;
        3. relative proportions among the unperturbed criteria
           remain unchanged.

    Parameters
    ----------
    base_weights : array-like
        Original normalized BWM weights.
    criterion_index : int
        Index of the criterion to perturb.
    delta : float
        Relative perturbation (0.20 -> +20%, -0.10 -> -10%).

    Returns
    -------
    np.ndarray
        Perturbed normalized weight vector.
    """
    weights = np.asarray(base_weights, dtype=float).copy()
    weights = weights / weights.sum()

    old_target_weight = weights[criterion_index]
    new_target_weight = old_target_weight * (1.0 + delta)

    if new_target_weight <= 0 or new_target_weight >= 1:
        raise ValueError("Perturbed weight must be between 0 and 1.")

    # Adjustment factor for all other criteria
    adjustment_factor = (1.0 - new_target_weight) / (1.0 - old_target_weight)

    perturbed_weights = weights * adjustment_factor
    perturbed_weights[criterion_index] = new_target_weight

    # Numerical correction
    return perturbed_weights / perturbed_weights.sum()


# ------------------------------------------------------------
# B-3. Convert normalized BWM weights to TODIM relative weights
# ------------------------------------------------------------

def convert_to_todim_weights(normalized_weights):
    """
    Convert normalized BWM weights into relative TODIM weights.

    The first criterion is set to 1.0.

    Example:
        normalized: [0.300, 0.067, 0.133, 0.200, 0.100, 0.200]
    becomes approximately:
        [1.0000, 0.1622, 0.3964, 0.5946, 0.2973, 0.5135]
    which matches the original model's CRITERIA_WEIGHTS.

    Because calculate_todim_dominance_matrix uses ratios involving
    weights and their sum, multiplying the whole weight vector by a
    common constant does not change the theoretical result.
    """
    weights = np.asarray(normalized_weights, dtype=float)

    if weights[0] <= 0:
        raise ValueError("The first criterion weight must be positive.")

    return weights / weights[0]


# ------------------------------------------------------------
# B-4. Classification without logger
# ------------------------------------------------------------

def classify_scores_for_sensitivity(scores, num_levels=NUM_LEVELS):
    """
    Recalculate classification boundaries and classifications using
    exactly the same classification logic as the original model
    (see classify_learners above):
    boundaries = sorted(classification_rule_01(...)) + [max_score].

    Returns
    -------
    classification : np.ndarray
        Numerical class labels: Level1 -> 1, ..., Level7 -> 7
    boundaries : list
        Classification thresholds.
    """
    scores = np.asarray(scores, dtype=float)
    max_score = float(np.max(scores))

    boundaries = sorted(classification_rule_01(num_levels, max_score))
    boundaries.append(max_score)

    boundaries_arr = np.asarray(boundaries, dtype=float)

    # First threshold with score <= threshold, vectorized via binary
    # search (identical to the original sequential scan).
    level_indices = np.searchsorted(boundaries_arr, scores, side="left")

    if np.any(level_indices >= len(boundaries_arr)):
        bad = scores[level_indices >= len(boundaries_arr)][0]
        raise ValueError(
            f"Score {bad} was not assigned to any classification level."
        )

    return level_indices.astype(int) + 1, boundaries


# ------------------------------------------------------------
# B-5. Run the complete model using a new BWM weight vector
# ------------------------------------------------------------

def evaluate_with_bwm_weights(
        normalized_weights,
        theta=WEIGHT_SENSITIVITY_THETA,
        num_levels=NUM_LEVELS,
):
    """
    Recalculate the complete evaluation model:

        BWM weights -> TODIM -> Ratio System -> Reference Point Method
        -> Full Multiplicative Method -> Borda aggregation
        -> Final scores -> Final ranking -> Classification

    Parameters
    ----------
    normalized_weights : array-like
        Normalized BWM criterion weights.
    theta : float
        TODIM loss attenuation parameter.
    num_levels : int
        Number of classification levels.

    Returns
    -------
    dict
        Complete result for the weight scenario.
    """
    normalized_weights = np.asarray(normalized_weights, dtype=float)
    normalized_weights = normalized_weights / normalized_weights.sum()

    # TODIM relative weights
    todim_weights = convert_to_todim_weights(normalized_weights)

    # Step 1: TODIM dominance matrix
    decision_matrix = calculate_todim_dominance_matrix(
        RAW_DECISION_MATRIX, LINGUISTIC_TERM_SET, todim_weights, theta,
    )

    # Steps 2-4: the three MULTIMOORA subordinate methods
    ratio_values, _r, sorted_ratio_results = ratio_system(
        decision_matrix, normalized_weights, BENEFIT_CRITERIA_COUNT,
    )
    reference_values, _r, sorted_reference_results = reference_point_method(
        decision_matrix, normalized_weights, BENEFIT_CRITERIA_COUNT,
    )
    multiplicative_values, _r, sorted_multiplicative_results = (
        full_multiplicative_method(
            decision_matrix, normalized_weights, BENEFIT_CRITERIA_COUNT,
        )
    )

    learner_count = len(ratio_values)

    # Step 5: rankings for Borda aggregation
    rankings_list = [
        rankings_from_sorted_results(sorted_ratio_results, learner_count),
        rankings_from_sorted_results(sorted_reference_results, learner_count),
        rankings_from_sorted_results(sorted_multiplicative_results, learner_count),
    ]
    evaluation_values_list = [
        ratio_values, reference_values, multiplicative_values,
    ]

    # Step 6: Borda comprehensive evaluation
    borda_values, _b, sorted_borda_results = borda_rule_calculation(
        evaluation_values_list, rankings_list,
    )
    scores = np.asarray(borda_values, dtype=float)

    # Step 7: ranking with tie handling (method="min": equal scores
    # receive equal ranks)
    final_ranks = _rankdata(-scores, method="min").astype(int)

    # Step 8: identify top alternatives
    best_score = float(np.max(scores))
    winner_indices = np.where(np.isclose(scores, best_score))[0]
    winner_set = {learner_name(index) for index in winner_indices}

    # Main winner according to the sorted Borda result
    winner = sorted_borda_results[0][0]

    # Recommendation margin
    sorted_scores = np.sort(scores)[::-1]
    if len(sorted_scores) >= 2:
        second_best_score = float(sorted_scores[1])
        recommendation_margin = best_score - second_best_score
    else:
        second_best_score = np.nan
        recommendation_margin = np.nan

    # Classification
    classification, boundaries = classify_scores_for_sensitivity(
        scores, num_levels,
    )

    return {
        "weights": normalized_weights,
        "todim_weights": todim_weights,
        "scores": scores,
        "ranks": final_ranks,
        "winner": winner,
        "winner_set": winner_set,
        "winner_score": best_score,
        "second_best_score": second_best_score,
        "recommendation_margin": recommendation_margin,
        "classification": classification,
        "boundaries": boundaries,
        "sorted_results": sorted_borda_results,
        "ratio_values": ratio_values,
        "reference_values": reference_values,
        "multiplicative_values": multiplicative_values,
    }


# ------------------------------------------------------------
# B-6. Rank reversal frequency
# ------------------------------------------------------------

def calculate_rank_reversal_frequency(baseline_ranks, scenario_ranks):
    """
    Calculate strict pairwise rank reversal frequency.

    A strict reversal occurs when A ranks above B in the baseline
    but A ranks below B in the perturbed scenario.
    Pairs involving a tie are not counted as reversals.

    Denominator: n(n - 1) / 2
    """
    baseline_ranks = np.asarray(baseline_ranks, dtype=float)
    scenario_ranks = np.asarray(scenario_ranks, dtype=float)
    n = len(baseline_ranks)

    # Sign-difference matrices; a strict reversal is a sign flip.
    # Each unordered pair is counted once via the upper triangle.
    baseline_sign = np.sign(baseline_ranks[:, None] - baseline_ranks[None, :])
    scenario_sign = np.sign(scenario_ranks[:, None] - scenario_ranks[None, :])
    reversal_matrix = (baseline_sign * scenario_sign) < 0

    reversal_number = int(np.triu(reversal_matrix, k=1).sum())
    total_pairs = n * (n - 1) / 2

    return reversal_number, reversal_number / total_pairs


# ------------------------------------------------------------
# B-7. Top-k set and Jaccard similarity
# ------------------------------------------------------------

def get_top_k_set(ranks, k):
    """
    Return indices of alternatives ranked within top-k.
    Tied alternatives are all retained.
    """
    return set(np.where(np.asarray(ranks) <= k)[0])


def calculate_jaccard_similarity(set_a, set_b):
    union = set_a | set_b
    if len(union) == 0:
        return 1.0
    return len(set_a & set_b) / len(union)


# ------------------------------------------------------------
# B-8. Compare one weight scenario with baseline
# ------------------------------------------------------------

def compare_weight_scenario(baseline, scenario):
    """
    Calculate ranking stability, classification stability,
    and final recommendation stability.
    """
    baseline_ranks = np.asarray(baseline["ranks"])
    scenario_ranks = np.asarray(scenario["ranks"])

    # 8.1-8.2 Rank correlations
    spearman_rho = _spearman_rho(baseline_ranks, scenario_ranks)
    kendall_tau = _kendall_tau_b(baseline_ranks, scenario_ranks)

    # 8.3 Rank reversal
    reversal_number, reversal_frequency = calculate_rank_reversal_frequency(
        baseline_ranks, scenario_ranks,
    )

    # 8.4 Rank displacement
    rank_difference = np.abs(baseline_ranks - scenario_ranks)
    mean_rank_change = float(np.mean(rank_difference))
    max_rank_change = float(np.max(rank_difference))

    # 8.5 Top-k stability
    top1_jaccard = calculate_jaccard_similarity(
        get_top_k_set(baseline_ranks, 1), get_top_k_set(scenario_ranks, 1),
    )
    top3_jaccard = calculate_jaccard_similarity(
        get_top_k_set(baseline_ranks, 3), get_top_k_set(scenario_ranks, 3),
    )
    top5_jaccard = calculate_jaccard_similarity(
        get_top_k_set(baseline_ranks, 5), get_top_k_set(scenario_ranks, 5),
    )

    # 8.6 Classification stability
    baseline_class = np.asarray(baseline["classification"])
    scenario_class = np.asarray(scenario["classification"])

    classification_agreement = float(np.mean(baseline_class == scenario_class))
    adjusted_rand = _adjusted_rand_index(baseline_class, scenario_class)
    normalized_mutual_information = _normalized_mutual_information(
        baseline_class, scenario_class,
    )
    rand_index = _rand_index(baseline_class, scenario_class)

    # Level1-Level7 are ordinal categories, so quadratic weighted
    # kappa is also calculated.
    weighted_kappa = _quadratic_weighted_kappa(
        baseline_class, scenario_class,
        labels=list(range(1, NUM_LEVELS + 1)),
    )

    category_difference = np.abs(baseline_class - scenario_class)
    mean_category_change = float(np.mean(category_difference))
    max_category_change = float(np.max(category_difference))
    within_one_category = float(np.mean(category_difference <= 1))

    # 8.7 Final recommendation stability
    baseline_winner_retained = int(
        baseline["winner"] in scenario["winner_set"]
    )

    return {
        "Spearman_rho": spearman_rho,
        "Kendall_tau_b": kendall_tau,
        "Rank_reversal_number": reversal_number,
        "Rank_reversal_frequency": reversal_frequency,
        "Mean_absolute_rank_change": mean_rank_change,
        "Maximum_rank_change": max_rank_change,
        "Top1_Jaccard": top1_jaccard,
        "Top3_Jaccard": top3_jaccard,
        "Top5_Jaccard": top5_jaccard,
        "Classification_agreement": classification_agreement,
        "Adjusted_Rand_Index": adjusted_rand,
        "Normalized_Mutual_Information": normalized_mutual_information,
        "Rand_Index": rand_index,
        "Quadratic_weighted_Kappa": weighted_kappa,
        "Mean_category_change": mean_category_change,
        "Maximum_category_change": max_category_change,
        "Within_one_category": within_one_category,
        "Baseline_winner_retained": baseline_winner_retained,
        "Winner": scenario["winner"],
        "Winner_set": ", ".join(sorted(scenario["winner_set"])),
        "Winner_score": scenario["winner_score"],
        "Second_best_score": scenario["second_best_score"],
        "Recommendation_margin": scenario["recommendation_margin"],
    }


# ------------------------------------------------------------
# B-9. MAIN ANALYSIS:
#      One-at-a-time (OAT) sensitivity analysis at ±5%, ±10%, ±20%
# ------------------------------------------------------------

def run_oat_weight_sensitivity(
        base_weights=BASE_BWM_WEIGHTS,
        perturbations=WEIGHT_PERTURBATIONS,
        theta=WEIGHT_SENSITIVITY_THETA,
        baseline=None,
):
    """
    MAIN ANALYSIS — OAT BWM weight sensitivity analysis.

    Each criterion is separately perturbed by:
        ±5%, ±10%, ±20%  (i.e. -20%, -10%, -5%, +5%, +10%, +20%)
    All other weights are proportionally adjusted.

    Parameters
    ----------
    baseline : dict, optional
        Pre-computed baseline result. When omitted, it is computed
        from base_weights.

    Returns
    -------
    baseline : dict
    detailed_results : pd.DataFrame
        One row for each perturbation scenario.
    summary_results : pd.DataFrame
        Worst-case robustness summary for each criterion.
    """
    base_weights = np.asarray(base_weights, dtype=float)
    base_weights = base_weights / base_weights.sum()

    # Baseline calculation
    if baseline is None:
        baseline = evaluate_with_bwm_weights(base_weights, theta=theta)

    records = []

    # Perturb each criterion individually
    for criterion_index, criterion_name in enumerate(CRITERION_NAMES):
        for delta in perturbations:
            perturbed_weights = perturb_one_weight(
                base_weights, criterion_index, delta,
            )
            scenario = evaluate_with_bwm_weights(perturbed_weights, theta=theta)
            metrics = compare_weight_scenario(baseline, scenario)

            record = {
                "Criterion": criterion_name,
                "Criterion_index": criterion_index + 1,
                "Perturbation": delta,
                "Perturbation_percent": delta * 100,
                "Original_weight": base_weights[criterion_index],
                "Perturbed_weight": perturbed_weights[criterion_index],
            }

            # Store complete perturbed weight vector
            for j, criterion in enumerate(CRITERION_NAMES):
                record[f"Weight_{criterion}"] = perturbed_weights[j]

            record.update(metrics)
            records.append(record)

    detailed_results = pd.DataFrame(records)

    # Convert proportions into percentages
    detailed_results["Rank_reversal_frequency_percent"] = (
        detailed_results["Rank_reversal_frequency"] * 100
    )
    detailed_results["Classification_agreement_percent"] = (
        detailed_results["Classification_agreement"] * 100
    )
    detailed_results["Within_one_category_percent"] = (
        detailed_results["Within_one_category"] * 100
    )

    # Criterion-level worst-case summary
    summary_results = (
        detailed_results
        .groupby("Criterion", sort=False)
        .agg(
            Minimum_Spearman_rho=("Spearman_rho", "min"),
            Minimum_Kendall_tau_b=("Kendall_tau_b", "min"),
            Maximum_rank_reversal_frequency=("Rank_reversal_frequency", "max"),
            Maximum_mean_rank_change=("Mean_absolute_rank_change", "max"),
            Maximum_rank_change=("Maximum_rank_change", "max"),
            Minimum_Top1_Jaccard=("Top1_Jaccard", "min"),
            Minimum_Top3_Jaccard=("Top3_Jaccard", "min"),
            Minimum_classification_agreement=("Classification_agreement", "min"),
            Minimum_ARI=("Adjusted_Rand_Index", "min"),
            Minimum_NMI=("Normalized_Mutual_Information", "min"),
            Minimum_weighted_Kappa=("Quadratic_weighted_Kappa", "min"),
            Winner_retention_rate=("Baseline_winner_retained", "mean"),
            Minimum_recommendation_margin=("Recommendation_margin", "min"),
        )
        .reset_index()
    )

    summary_results["Maximum_RRF_percent"] = (
        summary_results["Maximum_rank_reversal_frequency"] * 100
    )
    summary_results["Minimum_classification_agreement_percent"] = (
        summary_results["Minimum_classification_agreement"] * 100
    )
    summary_results["Winner_retention_percent"] = (
        summary_results["Winner_retention_rate"] * 100
    )

    return baseline, detailed_results, summary_results


# ------------------------------------------------------------
# B-10. SUPPLEMENTARY ANALYSIS:
#       Monte Carlo global weight sensitivity analysis
# ------------------------------------------------------------

def run_monte_carlo_weight_sensitivity(
        base_weights=BASE_BWM_WEIGHTS,
        theta=WEIGHT_SENSITIVITY_THETA,
        n_simulations=MONTE_CARLO_SIMULATIONS,
        perturbation_range=MONTE_CARLO_RANGE,
        random_seed=MONTE_CARLO_RANDOM_SEED,
        baseline=None,
):
    """
    SUPPLEMENTARY ANALYSIS — global BWM weight sensitivity.

    Complements the OAT main analysis: all criterion weights are
    simultaneously perturbed. Each original weight is multiplied by
    a random factor U(1-r, 1+r) where r = perturbation_range. For
    perturbation_range = 0.20 the factors range from 0.80 to 1.20.
    The weights are then normalized to sum to 1.

    Parameters
    ----------
    baseline : dict, optional
        Pre-computed baseline result. When omitted, it is computed
        from base_weights.
    """
    rng = np.random.default_rng(random_seed)

    base_weights = np.asarray(base_weights, dtype=float)
    base_weights = base_weights / base_weights.sum()

    # Baseline
    if baseline is None:
        baseline = evaluate_with_bwm_weights(base_weights, theta=theta)

    # Pre-draw all random factors in one call; for scalar bounds the
    # pseudo-random stream is identical to drawing one row per
    # iteration, so seeded results are exactly reproducible.
    all_random_factors = rng.uniform(
        1.0 - perturbation_range,
        1.0 + perturbation_range,
        size=(n_simulations, len(base_weights)),
    )

    records = []
    rank_matrix = []
    class_matrix = []

    # Monte Carlo loop
    for simulation_index in range(1, n_simulations + 1):
        perturbed_weights = base_weights * all_random_factors[simulation_index - 1]
        perturbed_weights = perturbed_weights / perturbed_weights.sum()

        scenario = evaluate_with_bwm_weights(perturbed_weights, theta=theta)
        metrics = compare_weight_scenario(baseline, scenario)

        record = {"Simulation": simulation_index}
        for j, criterion in enumerate(CRITERION_NAMES):
            record[f"Weight_{criterion}"] = perturbed_weights[j]
        record.update(metrics)
        records.append(record)

        rank_matrix.append(scenario["ranks"])
        class_matrix.append(scenario["classification"])

    simulation_results = pd.DataFrame(records)
    rank_matrix = np.asarray(rank_matrix, dtype=float)
    class_matrix = np.asarray(class_matrix, dtype=float)

    # Alternative-level rank robustness
    baseline_ranks = baseline["ranks"]
    baseline_classes = baseline["classification"]

    alternative_records = []
    for learner_index in range(rank_matrix.shape[1]):
        ranks = rank_matrix[:, learner_index]
        classes = class_matrix[:, learner_index]

        alternative_records.append({
            "Alternative": learner_name(learner_index),
            "Baseline_rank": baseline_ranks[learner_index],
            "Mean_rank": np.mean(ranks),
            "SD_rank": np.std(ranks, ddof=1),
            "Minimum_rank": np.min(ranks),
            "Maximum_rank": np.max(ranks),
            "Rank_2.5_percentile": np.percentile(ranks, 2.5),
            "Rank_97.5_percentile": np.percentile(ranks, 97.5),
            "Probability_rank_1": np.mean(ranks == 1),
            "Baseline_class": baseline_classes[learner_index],
            "Mean_class": np.mean(classes),
            "Classification_retention": np.mean(
                classes == baseline_classes[learner_index]
            ),
        })

    alternative_summary = pd.DataFrame(alternative_records)

    # Winner probability
    winner_probability = (
        simulation_results["Winner"]
        .value_counts(normalize=True)
        .rename("Probability_of_being_first")
        .reset_index()
        .rename(columns={"Winner": "Alternative"})
    )

    # Global robustness summary
    global_summary = pd.DataFrame({
        "Metric": [
            "Baseline winner",
            "Winner retention probability",
            "Mean Spearman rho",
            "Minimum Spearman rho",
            "Mean Kendall tau-b",
            "Minimum Kendall tau-b",
            "Mean rank reversal frequency",
            "Maximum rank reversal frequency",
            "Mean classification agreement",
            "Minimum classification agreement",
            "Mean ARI",
            "Minimum ARI",
            "Mean weighted kappa",
            "Minimum weighted kappa",
            "Mean recommendation margin",
            "Minimum recommendation margin",
        ],
        "Value": [
            baseline["winner"],
            np.mean(simulation_results["Baseline_winner_retained"]),
            simulation_results["Spearman_rho"].mean(),
            simulation_results["Spearman_rho"].min(),
            simulation_results["Kendall_tau_b"].mean(),
            simulation_results["Kendall_tau_b"].min(),
            simulation_results["Rank_reversal_frequency"].mean(),
            simulation_results["Rank_reversal_frequency"].max(),
            simulation_results["Classification_agreement"].mean(),
            simulation_results["Classification_agreement"].min(),
            simulation_results["Adjusted_Rand_Index"].mean(),
            simulation_results["Adjusted_Rand_Index"].min(),
            simulation_results["Quadratic_weighted_Kappa"].mean(),
            simulation_results["Quadratic_weighted_Kappa"].min(),
            simulation_results["Recommendation_margin"].mean(),
            simulation_results["Recommendation_margin"].min(),
        ],
    })

    return (
        baseline,
        simulation_results,
        alternative_summary,
        winner_probability,
        global_summary,
    )


# ------------------------------------------------------------
# B-11. Weight scenario table
# ------------------------------------------------------------

def build_weight_scenario_table(detailed_results):
    """
    Create a compact table containing the perturbed weights
    of every OAT scenario.
    """
    columns = ["Criterion", "Perturbation_percent"]
    columns += [f"Weight_{criterion}" for criterion in CRITERION_NAMES]
    columns += [
        "Spearman_rho",
        "Kendall_tau_b",
        "Rank_reversal_frequency_percent",
        "Mean_absolute_rank_change",
        "Maximum_rank_change",
        "Classification_agreement_percent",
        "Adjusted_Rand_Index",
        "Quadratic_weighted_Kappa",
        "Winner",
        "Baseline_winner_retained",
        "Recommendation_margin",
    ]
    return detailed_results[columns].copy()


# ------------------------------------------------------------
# B-12. Export all results to Excel
# ------------------------------------------------------------

def export_weight_sensitivity_results(
        baseline,
        oat_detailed,
        oat_summary,
        mc_results,
        mc_alternative_summary,
        mc_winner_probability,
        mc_global_summary,
        filename="BWM_weight_sensitivity_analysis.xlsx",
):
    """
    Export all weight sensitivity results to one Excel file.

    Sheet organization mirrors the two-tier design:
        - Baseline_weights / Baseline_results: shared baseline;
        - OAT_main_results / OAT_all_results / OAT_summary:
          MAIN analysis (±5%, ±10%, ±20%);
        - Monte_Carlo_all / MC_rank_summary / MC_winner_probability /
          MC_global_summary: SUPPLEMENTARY analysis.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / filename

    # Baseline results
    baseline_table = pd.DataFrame({
        "Alternative": [
            learner_name(i) for i in range(len(baseline["scores"]))
        ],
        "Baseline_score": baseline["scores"],
        "Baseline_rank": baseline["ranks"],
        "Baseline_class": baseline["classification"],
    })

    # Baseline weights
    baseline_weight_table = pd.DataFrame({
        "Criterion": CRITERION_NAMES,
        "Normalized_BWM_weight": baseline["weights"],
        "TODIM_relative_weight": baseline["todim_weights"],
    })

    # Compact OAT table
    oat_table = build_weight_scenario_table(oat_detailed)

    # Save
    sheets = [
        ("Baseline_weights", baseline_weight_table),
        ("Baseline_results", baseline_table),
        ("OAT_main_results", oat_table),
        ("OAT_all_results", oat_detailed),
        ("OAT_summary", oat_summary),
        ("Monte_Carlo_all", mc_results),
        ("MC_rank_summary", mc_alternative_summary),
        ("MC_winner_probability", mc_winner_probability),
        ("MC_global_summary", mc_global_summary),
    ]

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for sheet_name, table in sheets:
            table.to_excel(writer, sheet_name=sheet_name, index=False)

    print("\nWeight sensitivity results saved to:")
    print(output_path)

    return output_path


# ------------------------------------------------------------
# B-13. Print the main OAT results
# ------------------------------------------------------------

def print_oat_results(baseline, detailed_results, summary_results):
    """
    Print concise results suitable for checking
    and preparing manuscript tables.
    """
    print("\n" + "=" * 80)
    print("MAIN ANALYSIS: OAT BWM WEIGHT SENSITIVITY (±5%, ±10%, ±20%)")
    print("=" * 80)

    print("\nBaseline normalized BWM weights:")
    for criterion, weight in zip(CRITERION_NAMES, baseline["weights"]):
        print(f"{criterion}: {weight:.6f}")

    print("\nBaseline winner:", baseline["winner"])
    print("Baseline winner score:", round(baseline["winner_score"], 6))
    print(
        "Baseline recommendation margin:",
        round(baseline["recommendation_margin"], 6),
    )

    # Detailed OAT results
    print("\n" + "-" * 80)
    print("OAT detailed results")
    print("-" * 80)

    display_columns = [
        "Criterion",
        "Perturbation_percent",
        "Perturbed_weight",
        "Spearman_rho",
        "Kendall_tau_b",
        "Rank_reversal_frequency_percent",
        "Mean_absolute_rank_change",
        "Maximum_rank_change",
        "Classification_agreement_percent",
        "Adjusted_Rand_Index",
        "Quadratic_weighted_Kappa",
        "Winner",
        "Baseline_winner_retained",
        "Recommendation_margin",
    ]
    print(
        detailed_results[display_columns]
        .round(4)
        .to_string(index=False)
    )

    # Summary
    print("\n" + "-" * 80)
    print("Criterion-level worst-case summary")
    print("-" * 80)

    summary_columns = [
        "Criterion",
        "Minimum_Spearman_rho",
        "Minimum_Kendall_tau_b",
        "Maximum_RRF_percent",
        "Maximum_mean_rank_change",
        "Maximum_rank_change",
        "Minimum_classification_agreement_percent",
        "Minimum_ARI",
        "Minimum_weighted_Kappa",
        "Winner_retention_percent",
        "Minimum_recommendation_margin",
    ]
    print(
        summary_results[summary_columns]
        .round(4)
        .to_string(index=False)
    )


# ------------------------------------------------------------
# B-14. Run complete weight sensitivity analysis
# ------------------------------------------------------------

def run_weight_sensitivity_analysis():
    """
    Two-tier BWM weight sensitivity analysis:

        1. MAIN analysis:
           OAT deterministic perturbations at ±5%, ±10%, ±20%;
        2. SUPPLEMENTARY analysis:
           Monte Carlo global random perturbations.

    and export all results.
    """
    # ========================================================
    # A. MAIN ANALYSIS: OAT sensitivity (±5%, ±10%, ±20%)
    # ========================================================

    baseline, oat_detailed, oat_summary = run_oat_weight_sensitivity(
        base_weights=BASE_BWM_WEIGHTS,
        perturbations=WEIGHT_PERTURBATIONS,
        theta=WEIGHT_SENSITIVITY_THETA,
    )

    print_oat_results(baseline, oat_detailed, oat_summary)

    # ========================================================
    # B. SUPPLEMENTARY ANALYSIS: Monte Carlo sensitivity
    #
    # The deterministic OAT baseline is reused here, saving one
    # complete model evaluation. Results are identical.
    # ========================================================

    print("\n" + "=" * 80)
    print("SUPPLEMENTARY ANALYSIS: MONTE CARLO GLOBAL WEIGHT SENSITIVITY")
    print("=" * 80)

    (
        _mc_baseline,
        mc_results,
        mc_alternative_summary,
        mc_winner_probability,
        mc_global_summary,
    ) = run_monte_carlo_weight_sensitivity(
        base_weights=BASE_BWM_WEIGHTS,
        theta=WEIGHT_SENSITIVITY_THETA,
        n_simulations=MONTE_CARLO_SIMULATIONS,
        perturbation_range=MONTE_CARLO_RANGE,
        random_seed=MONTE_CARLO_RANDOM_SEED,
        baseline=baseline,
    )

    print("\nMonte Carlo global summary:")
    print(mc_global_summary.to_string(index=False))

    print("\nProbability of being ranked first:")
    print(mc_winner_probability.round(4).to_string(index=False))

    print("\nAlternative-level rank robustness:")
    print(mc_alternative_summary.round(4).to_string(index=False))

    # ========================================================
    # C. Export
    # ========================================================

    output_path = export_weight_sensitivity_results(
        baseline=baseline,
        oat_detailed=oat_detailed,
        oat_summary=oat_summary,
        mc_results=mc_results,
        mc_alternative_summary=mc_alternative_summary,
        mc_winner_probability=mc_winner_probability,
        mc_global_summary=mc_global_summary,
    )

    return {
        "baseline": baseline,
        "oat_detailed": oat_detailed,
        "oat_summary": oat_summary,
        "mc_results": mc_results,
        "mc_alternative_summary": mc_alternative_summary,
        "mc_winner_probability": mc_winner_probability,
        "mc_global_summary": mc_global_summary,
        "output_path": output_path,
    }


if __name__ == "__main__":
    # main()
    run_weight_sensitivity_analysis()