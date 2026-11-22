"""2-tuple linguistic representation and numerical-scale (NS) transformation."""

from __future__ import annotations

from typing import Sequence

from .data import LinguisticTuple

NumericalMatrix = list[list[float]]


def calculate_numerical_scale(
    linguistic_terms: dict[str, int],
    term: str,
    alpha: float,
) -> float:
    """Convert a 2-tuple linguistic value ``(s_i, alpha)`` into a numeric scale.

    For ``alpha >= 0`` the value is interpolated towards the next term; for
    ``alpha < 0`` it is interpolated towards the previous term, so the result
    always lies within the granularity interval of the term set.
    """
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
) -> NumericalMatrix:
    """Convert the raw 2-tuple linguistic decision matrix into NS values."""
    return [
        [calculate_numerical_scale(linguistic_terms, term, alpha) for term, alpha in row]
        for row in raw_matrix
    ]


def vector_normalize(matrix: Sequence[Sequence[float]]) -> NumericalMatrix:
    """Column-wise vector (Euclidean) normalisation, as used by MULTIMOORA."""
    rows = [list(map(float, row)) for row in matrix]
    n_criteria = len(rows[0])
    denominators = [
        sum(row[j] ** 2 for row in rows) ** 0.5 for j in range(n_criteria)
    ]
    return [
        [row[j] / denominators[j] if denominators[j] else 0.0 for j in range(n_criteria)]
        for row in rows
    ]
