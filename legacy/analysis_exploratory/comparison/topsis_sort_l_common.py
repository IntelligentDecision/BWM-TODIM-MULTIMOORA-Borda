"""Crisp TOPSISort-L rules on a common numerical decision matrix.

This module intentionally separates the reusable calculation functions from
``compara_TOPSIS_Sort.py`` so that the method can be evaluated under the same
input matrix and weights as TODIMSort and MULTIMOORASort.  It implements the
three non-profile classification rules described in the comparison study:
closeness-index based assignment, DTPIS-based assignment, and DTNIS-based
assignment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import stats


@dataclass
class TOPSISortRuleResult:
    """Ranking and aligned labels for one TOPSISort-L rule."""

    name: str
    statistic: np.ndarray
    rankings: list[int]
    labels: list[str]
    orientation: str


def _validate_inputs(matrix: np.ndarray, weights: Sequence[float], num_levels: int) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(matrix, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("matrix must be two-dimensional")
    if weights.shape != (matrix.shape[1],):
        raise ValueError("weights must contain one value per criterion")
    if np.any(weights < 0) or not np.any(weights > 0):
        raise ValueError("weights must be non-negative and not all zero")
    if num_levels < 2:
        raise ValueError("num_levels must be at least two")
    return matrix, weights / weights.sum()


def _ranks(values: np.ndarray, higher_is_better: bool) -> list[int]:
    return [int(rank) for rank in stats.rankdata(-values if higher_is_better else values, method="ordinal")]


def _rule01_thresholds(num_levels: int) -> list[float]:
    """Thresholds on [0,1] used by the closeness-index rule."""
    thresholds = [level / num_levels for level in range(1, num_levels)]
    return thresholds + [1.0]


def _distance_thresholds(positive_ideal: np.ndarray, negative_ideal: np.ndarray, num_levels: int) -> list[float]:
    diameter = float(np.linalg.norm(positive_ideal - negative_ideal))
    thresholds = [level * diameter / num_levels for level in range(1, num_levels)]
    return thresholds + [diameter]


def _assign_by_ascending_thresholds(
    statistic: np.ndarray,
    thresholds: Sequence[float],
    num_levels: int,
    higher_is_better: bool,
) -> list[str]:
    """Assign Level1(low) ... Levelk(high) using ascending thresholds.

    For a statistic where larger is better, crossing the first threshold means
    Level2, and so on.  For a distance where smaller is better, the direction
    is reversed so that all labels share the same ordinal meaning.
    """
    labels: list[str] = []
    thresholds = list(thresholds)
    for value in statistic:
        crossed = 0
        while crossed < num_levels - 1 and value > thresholds[crossed]:
            crossed += 1
        if higher_is_better:
            level = crossed + 1
        else:
            level = num_levels - crossed
        labels.append(f"Level{level}")
    return labels


def run_topsis_sort_l_common(
    matrix: np.ndarray,
    weights: Sequence[float],
    num_levels: int,
    criterion_types: Sequence[str] | None = None,
) -> dict[str, TOPSISortRuleResult]:
    """Run TOPSIS ranking and the three non-profile TOPSISort-L rules.

    All criteria may be benefit or cost.  Category labels are aligned as
    ``Level1`` = worst and ``Level{num_levels}`` = best across all rules.
    """
    matrix, weights = _validate_inputs(matrix, weights, num_levels)
    n_criteria = matrix.shape[1]
    if criterion_types is None:
        criterion_types = ["max"] * n_criteria
    if len(criterion_types) != n_criteria or not all(t in {"max", "min"} for t in criterion_types):
        raise ValueError("criterion_types must contain 'max' or 'min' for every criterion")

    # Standard TOPSIS vector normalization followed by weighting.
    norms = np.sqrt(np.sum(matrix**2, axis=0))
    norms[norms == 0] = 1.0
    weighted = (matrix / norms) * weights

    positive_ideal = np.array([
        np.max(weighted[:, j]) if kind == "max" else np.min(weighted[:, j])
        for j, kind in enumerate(criterion_types)
    ])
    negative_ideal = np.array([
        np.min(weighted[:, j]) if kind == "max" else np.max(weighted[:, j])
        for j, kind in enumerate(criterion_types)
    ])

    distance_positive = np.linalg.norm(weighted - positive_ideal, axis=1)
    distance_negative = np.linalg.norm(weighted - negative_ideal, axis=1)
    closeness = distance_negative / (distance_positive + distance_negative)

    distance_thresholds = _distance_thresholds(positive_ideal, negative_ideal, num_levels)

    closeness_thresholds = _rule01_thresholds(num_levels)
    results = {
        "TOP-C": TOPSISortRuleResult(
            name="TOP-C",
            statistic=closeness,
            rankings=_ranks(closeness, higher_is_better=True),
            labels=_assign_by_ascending_thresholds(
                closeness, closeness_thresholds, num_levels, higher_is_better=True
            ),
            orientation="larger closeness is better",
        ),
        "TOP-DP": TOPSISortRuleResult(
            name="TOP-DP",
            statistic=distance_positive,
            rankings=_ranks(distance_positive, higher_is_better=False),
            labels=_assign_by_ascending_thresholds(
                distance_positive, distance_thresholds, num_levels, higher_is_better=False
            ),
            orientation="smaller positive-ideal distance is better",
        ),
        "TOP-DN": TOPSISortRuleResult(
            name="TOP-DN",
            statistic=distance_negative,
            rankings=_ranks(distance_negative, higher_is_better=True),
            labels=_assign_by_ascending_thresholds(
                distance_negative, distance_thresholds, num_levels, higher_is_better=True
            ),
            orientation="larger negative-ideal distance is better",
        ),
    }
    return results
