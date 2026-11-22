"""TODIM relative-dominance computation."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .data import LinguisticTuple
from .linguistic import calculate_numerical_scale

DominanceMatrix = list[list[float]]


def pairwise_dominance(
    value_i: float,
    value_k: float,
    relative_weight: float,
    loss_attenuation_factor: float,
) -> float:
    """Prospect-theory dominance of alternative i over k on one criterion.

    Gains are amplified with the square root of the relative weight, while
    losses are attenuated by the factor theta, modelling loss aversion.
    """
    if value_i > value_k:
        return (relative_weight * (value_i - value_k)) ** 0.5
    if value_i == value_k:
        return 0.0
    return -((1.0 / relative_weight) * (value_k - value_i)) ** 0.5 / loss_attenuation_factor


def calculate_todim_dominance_matrix(
    raw_matrix: Sequence[Sequence[LinguisticTuple]],
    linguistic_terms: dict[str, int],
    weights: Sequence[float],
    loss_attenuation_factor: float,
) -> DominanceMatrix:
    """Calculate the per-criterion TODIM relative dominance matrix.

    Returns a matrix of shape (n_alternatives, n_criteria) whose entry
    (i, j) is the dominance degree of alternative i over all other
    alternatives on criterion j, i.e. sum_k phi_j(i, k).
    """
    weight_sum = sum(weights)
    criterion_count = len(raw_matrix[0])
    learner_count = len(raw_matrix)
    dominance_by_criterion: DominanceMatrix = []

    for criterion_index in range(criterion_count):
        relative_weight = weights[criterion_index] / weight_sum
        criterion_scores: list[float] = []
        values = [
            calculate_numerical_scale(
                linguistic_terms,
                raw_matrix[i][criterion_index][0],
                raw_matrix[i][criterion_index][1],
            )
            for i in range(learner_count)
        ]

        for value_i in values:
            dominance_sum = 0.0
            for value_k in values:
                dominance_sum += pairwise_dominance(
                    value_i, value_k, relative_weight, loss_attenuation_factor
                )
            criterion_scores.append(float(round(dominance_sum, 4)))

        dominance_by_criterion.append(criterion_scores)

    return np.asarray(dominance_by_criterion, dtype=float).T.tolist()


def todim_global_scores(dominance_matrix: Sequence[Sequence[float]]) -> list[float]:
    """Classic TODIM global dominance: row-wise sum of the dominance matrix."""
    return [float(round(sum(row), 4)) for row in dominance_matrix]
