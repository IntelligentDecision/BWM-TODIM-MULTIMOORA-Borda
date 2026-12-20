"""Borda-rule fusion of the MULTIMOORA sub-models and learner classification."""

from __future__ import annotations

from typing import Sequence

from .multimoora import RankedResults, learner_name


def l2_normalize(values: Sequence[float]) -> list[float]:
    """Normalise a score vector by its Euclidean norm: ``v / ||v||``.

    Used for the reference-point (RPS) and full-multiplicative (FMF)
    components of the improved Borda rule.
    """
    norm = sum(value ** 2 for value in values) ** 0.5
    if norm == 0:
        raise ValueError("Cannot normalize values with zero Euclidean norm.")
    return [value / norm for value in values]


def min_shift_l2_normalize(values: Sequence[float]) -> list[float]:
    """Min-shift then Euclidean-normalise: ``(v - min(v)) / ||v - min(v)||``.

    Shifting by the minimum makes every component non-negative before the
    norm is taken.  Used for the ratio-system (RS) component of the improved
    Borda rule, where the raw scores may be negative.
    """
    minimum = min(values)
    shifted = [value - minimum for value in values]
    norm = sum(value ** 2 for value in shifted) ** 0.5
    if norm == 0:
        raise ValueError("Cannot normalize values with zero Euclidean norm.")
    return [value / norm for value in shifted]


# Historical names kept for backward compatibility with earlier revisions of
# the project.  Prefer the explicit names above in new code.
standardize_values = l2_normalize
standardize_values1 = min_shift_l2_normalize


def normalized_components(
    values: Sequence[Sequence[float]],
) -> tuple[list[float], list[float], list[float]]:
    """Eqs. (14)–(16). Only the ratio system is shifted before L2 scaling."""
    rs, rp, fmf = values
    return min_shift_l2_normalize(rs), l2_normalize(rp), l2_normalize(fmf)


def score_only_scores(values: Sequence[Sequence[float]]) -> list[float]:
    """M4 / S1 use the same normalized scores and signs as Eq. (17)."""
    return [rs - rp + fmf for rs, rp, fmf in zip(*normalized_components(values))]


def conventional_borda_points(rankings: Sequence[Sequence[int]]) -> list[float]:
    """M5 / C1 award m - rank + 1 points for each component."""
    m = len(rankings[0])
    return [float(sum(m - rank + 1 for rank in row)) for row in zip(*rankings)]


def borda_terms(
    values: Sequence[Sequence[float]],
    rankings: Sequence[Sequence[int]],
) -> list[tuple[float, float, float]]:
    """Signed, unrounded contributions to Eq. (17) in learner order."""
    rs, rp, fmf = normalized_components(values)
    rs_rank, rp_rank, fmf_rank = rankings
    m = len(rs)
    denominator = m * (m + 1) / 2
    return [
        (
            rs[i] * (m - rs_rank[i] + 1) / denominator,
            -rp[i] * rp_rank[i] / denominator,
            fmf[i] * (m - fmf_rank[i] + 1) / denominator,
        )
        for i in range(m)
    ]


def borda_rule_calculation(
    evaluation_values_list: Sequence[Sequence[float]],
    rankings_list: Sequence[Sequence[int]],
) -> tuple[list[float], RankedResults, RankedResults]:
    """Fuse the RS / RPS / FMF results into comprehensive scores.

    ``evaluation_values_list`` is ``[RS values, RPS values, FMF values]`` and
    ``rankings_list`` the matching per-learner rank vectors.  The improved
    Borda score of learner *i* is::

        RS*_i  (m - r_RS,i  + 1) / D
        - RPS*_i r_RPS,i / D
        + FMF*_i (m - r_FMF,i + 1) / D

    with ``D = m (m + 1) / 2``; RPS is subtracted because it is a distance
    from the reference point.
    """
    terms = borda_terms(evaluation_values_list, rankings_list)
    values = [float(round(sum(row), 4)) for row in terms]
    results = [(learner_name(i), value) for i, value in enumerate(values)]

    sorted_results = sorted(results, key=lambda item: item[1], reverse=True)
    return values, results, sorted_results


def classification_rule_01(num_levels: int, max_evaluation_value: float) -> list[float]:
    """Classification boundaries for rule 01, given the maximum score."""
    return [
        round(((num_levels - level) / num_levels) * max_evaluation_value, 4)
        for level in range(1, num_levels)
    ]


def classification_boundaries(
    num_levels: int, evaluation_scores: Sequence[float]
) -> list[float]:
    """Sorted rule-01 boundaries plus the maximum score as the top boundary."""
    boundaries = sorted(classification_rule_01(num_levels, max(evaluation_scores)))
    boundaries.append(max(evaluation_scores))
    return boundaries


def classify_students(
    evaluation_scores: Sequence[float],
    classification_boundaries: Sequence[float],
) -> dict[str, RankedResults]:
    """Assign learners to levels using ascending classification boundaries.

    ``classification_boundaries`` has ``num_levels`` entries (the last one is
    the maximum score); a learner is placed in the first level whose boundary
    it does not exceed.  Level 1 therefore holds the lowest-scoring learners.
    """
    classified_students: dict[str, RankedResults] = {
        f"Level{level}": [] for level in range(1, len(classification_boundaries) + 1)
    }

    for learner_index, score in enumerate(evaluation_scores):
        for level, threshold in enumerate(classification_boundaries, start=1):
            if score <= threshold:
                classified_students[f"Level{level}"].append(
                    (learner_name(learner_index), score)
                )
                break

    return classified_students
