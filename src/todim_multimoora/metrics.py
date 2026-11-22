"""Ranking and classification agreement metrics shared by the experiments."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import stats


def ranks_from_scores(
    scores: Sequence[float],
    higher_is_better: bool = True,
    tie_method: str = "ordinal",
) -> list[int]:
    """Return the rank of every element in original order (rank 1 = best).

    ``tie_method="ordinal"`` breaks ties by original position (deterministic);
    ``tie_method="min"`` keeps genuine ties, which is what the conventional
    Borda rule requires.
    """
    values = np.asarray(scores, dtype=float)
    return [
        int(rank)
        for rank in stats.rankdata(
            -values if higher_is_better else values,
            method=tie_method,
        )
    ]


def rank_correlation_metrics(
    reference_rankings: Sequence[int],
    variant_rankings: Sequence[int],
    top_k: int = 5,
) -> dict[str, float]:
    """Spearman / Kendall / top-k overlap / mean absolute rank displacement."""
    reference = np.asarray(reference_rankings)
    variant = np.asarray(variant_rankings)
    rho, rho_p = stats.spearmanr(reference, variant)
    tau, tau_p = stats.kendalltau(reference, variant)
    # Membership by rank threshold (robust to tied ranks), not by argsort order.
    reference_top = set(np.flatnonzero(reference <= top_k))
    variant_top = set(np.flatnonzero(variant <= top_k))
    top_overlap = len(reference_top & variant_top) / top_k
    mad = float(np.mean(np.abs(reference - variant)))
    return {
        "spearman_rho": round(float(rho), 4),
        "spearman_p": float(rho_p),
        "kendall_tau": round(float(tau), 4),
        "kendall_p": float(tau_p),
        f"top_{top_k}_overlap": round(top_overlap, 4),
        "mean_abs_rank_change": round(mad, 4),
    }


def _ordered_labels(*label_sequences: Sequence[str]) -> list[str]:
    """Union of ``Level1..Levelk`` labels in level order."""
    labels = sorted(set().union(*(set(labels) for labels in label_sequences)))
    return sorted(labels, key=lambda label: int(label.replace("Level", "")))


def _label_counts(
    reference: Sequence[str], comparison: Sequence[str], labels: Sequence[str]
) -> np.ndarray:
    matrix = np.zeros((len(labels), len(labels)), dtype=float)
    index = {label: i for i, label in enumerate(labels)}
    for reference_label, comparison_label in zip(reference, comparison):
        matrix[index[reference_label], index[comparison_label]] += 1.0
    return matrix


def cohens_kappa(reference: Sequence[str], comparison: Sequence[str]) -> float:
    """Cohen's kappa for two nominal label vectors."""
    labels = _ordered_labels(reference, comparison)
    observed = _label_counts(reference, comparison, labels)
    learner_count = observed.sum()
    if learner_count == 0:
        raise ValueError("Cannot calculate kappa for empty label vectors.")

    p_o = float(np.trace(observed) / learner_count)
    row_marginals = observed.sum(axis=1) / learner_count
    col_marginals = observed.sum(axis=0) / learner_count
    p_e = float(np.dot(row_marginals, col_marginals))
    if np.isclose(p_e, 1.0):
        return 1.0
    return float((p_o - p_e) / (1.0 - p_e))


def quadratic_weighted_kappa(
    reference: Sequence[str], comparison: Sequence[str]
) -> float:
    """Quadratic weighted kappa for ordinal ``Level1..Levelk`` labels."""
    labels = _ordered_labels(reference, comparison)
    observed = _label_counts(reference, comparison, labels)
    learner_count = observed.sum()
    if learner_count == 0:
        raise ValueError("Cannot calculate weighted kappa for empty label vectors.")

    class_indices = np.arange(len(labels), dtype=float)
    squared_distances = (class_indices[:, None] - class_indices[None, :]) ** 2
    normaliser = (len(labels) - 1) ** 2
    weights = squared_distances / normaliser

    weighted_observed = float(np.sum(weights * observed) / learner_count)
    row_marginals = observed.sum(axis=1) / learner_count
    col_marginals = observed.sum(axis=0) / learner_count
    expected = np.outer(row_marginals, col_marginals)
    weighted_expected = float(np.sum(weights * expected))

    if np.isclose(weighted_expected, 0.0):
        return 1.0 if np.isclose(weighted_observed, 0.0) else 0.0
    return float(1.0 - weighted_observed / weighted_expected)


def classification_agreement_metrics(
    reference_labels: Sequence[str], comparison_labels: Sequence[str]
) -> dict[str, float]:
    """Exact agreement, Cohen's kappa and quadratic weighted kappa."""
    if len(reference_labels) != len(comparison_labels):
        raise ValueError("Reference and comparison label vectors must have equal length.")
    reference = list(reference_labels)
    comparison = list(comparison_labels)
    return {
        "exact_agreement": round(
            float(np.mean(np.asarray(reference) == np.asarray(comparison))), 4
        ),
        "cohens_kappa": round(cohens_kappa(reference, comparison), 4),
        "quadratic_weighted_kappa": round(
            quadratic_weighted_kappa(reference, comparison), 4
        ),
    }
