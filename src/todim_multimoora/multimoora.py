"""The three MULTIMOORA sub-models: RS, RPS and FMF."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

RankedResults = list[tuple[str, float]]


def learner_name(index: int) -> str:
    """Return the 1-based learner label used in reports."""
    return f"Stud{index + 1}"


def multiply(values: Iterable[float]) -> float:
    """Return the product of the given values."""
    result = 1.0
    for value in values:
        result *= value
    return result


def ratio_system(
    decision_matrix: Sequence[Sequence[float]],
    weights: Sequence[float],
    benefit_criteria_count: int,
) -> tuple[list[float], RankedResults, RankedResults]:
    """Ratio System (RS): weighted sum of benefit minus cost contributions."""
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
    """Reference Point Method (RPS): minimax deviation from the ideal point."""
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
    """Full Multiplicative Method (FMF): ratio of weighted products.

    Each column is shifted by (value - min + 1) so that all bases are
    strictly positive before exponentiation, keeping the method valid for
    matrices containing non-positive entries (e.g. TODIM dominance values).
    """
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


def rankings_from_sorted_results(sorted_results: RankedResults, learner_count: int) -> list[int]:
    """Convert sorted ranking results into ranks in original learner order."""
    rankings: list[int | None] = [None] * learner_count

    for rank, (learner, _score) in enumerate(sorted_results, start=1):
        learner_index = int(learner.replace("Stud", "")) - 1
        rankings[learner_index] = rank

    if any(rank is None for rank in rankings):
        raise ValueError("Some learners are missing in sorted results.")

    return [int(rank) for rank in rankings]
