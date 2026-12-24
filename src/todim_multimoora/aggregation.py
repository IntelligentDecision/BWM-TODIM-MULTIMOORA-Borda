"""Aggregation-strategy comparison for the TODIM-MULTIMOORA framework.

Experiment question
-------------------
Compare the **proposed improved Borda aggregation** with:

1. conventional Borda ranking (rank points only);
2. score-only aggregation (normalised component scores only); and
3. alternative explicit weightings of the three MULTIMOORA components
   (RS, RPS and FMF), while retaining the rank-position coefficients of
   the proposed rule.

For every alternative, the experiment reports rank correlation with the
proposed aggregation (Spearman's rho, Kendall's tau, top-k overlap and mean
absolute rank displacement) and classification agreement (exact agreement,
Cohen's kappa and quadratic weighted kappa).

Aggregation definitions
-----------------------
Let RS*, RPS* and FMF* be the normalised component scores used by the
framework.  The proposed aggregation is

    RS* (m - r_RS + 1) / D  -  RPS* r_RPS / D
    + FMF* (m - r_FMF + 1) / D,

where ``m`` is the number of learners, ``r_j`` is a component rank and
``D = m(m + 1) / 2``.  Alternative component weightings use

    w_RS  RS* (m - r_RS + 1) / D  -  w_RPS  RPS* r_RPS / D
    + w_FMF  FMF* (m - r_FMF + 1) / D,

with non-negative weights summing to one.  Conventional Borda uses
``(m - r_RS + 1) + (m - r_RPS + 1) + (m - r_FMF + 1)`` and score-only
aggregation uses ``RS* - RPS* + FMF*``.

Two classification agreements are reported.  ``*_own_threshold`` uses the
pipeline's Rule-01 boundaries recomputed from each variant's own maximum
score.  ``*_fixed_threshold`` applies the proposed variant's Rule-01
internal cutoffs to every variant. This diagnostic is sensitive to the scale
of the scores. The final category extends above the maximum P0 score.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from . import config
from .borda import (
    classification_boundaries,
    classify_students,
    conventional_borda_points,
    normalized_components,
    score_only_scores,
)
from .metrics import (
    classification_agreement_metrics,
    rank_correlation_metrics,
    ranks_from_scores,
)
from .multimoora import learner_name
from .pipeline import EvaluationResult, run_framework


DEFAULT_ALTERNATIVE_WEIGHTINGS: dict[str, tuple[float, float, float]] = {
    "W1": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    "W2": (0.50, 0.25, 0.25),  # RS emphasis
    "W3": (0.25, 0.50, 0.25),  # RPS emphasis
    "W4": (0.25, 0.25, 0.50),  # FMF emphasis
}


@dataclass
class AggregationVariant:
    """Scores, ranks, class labels and metadata for one aggregation strategy."""

    name: str
    description: str
    scores: list[float]
    rankings: list[int] | list[float]
    labels: list[str]
    component_weights: tuple[float, float, float] | None = None


@dataclass
class AggregationComparisonResult:
    """Tables produced by :func:`run_aggregation_comparison`."""

    rankings: pd.DataFrame
    scores: pd.DataFrame
    classification_labels: pd.DataFrame
    metrics: pd.DataFrame
    output_dir: Path
    fixed_labels: pd.DataFrame


# ---------------------------------------------------------------------------
# Core calculations
# ---------------------------------------------------------------------------

def _rank_weighted_component_score(
    components: Sequence[Sequence[float]],
    rankings: tuple[Sequence[int], Sequence[int], Sequence[int]],
    component_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> list[float]:
    """Fuse normalised component scores with explicit component weights.

    The rank-position coefficients are the same as in the proposed rule:
    higher-is-better components receive ``m - rank + 1`` while the RPS
    distance receives ``rank``.  The explicit component weights therefore
    isolate the effect of re-weighting RS/RPS/FMF.
    """
    weights = np.asarray(component_weights, dtype=float)
    if weights.shape != (3,) or np.any(weights < 0) or not np.any(weights > 0):
        raise ValueError("Component weights must be three non-negative values, not all zero.")
    weights = weights / weights.sum()

    rs, rps, fmf = (np.asarray(values) for values in components)
    rs_rank, rps_rank, fmf_rank = (np.asarray(r, dtype=int) for r in rankings)
    learner_count = len(rs)
    denominator = learner_count * (learner_count + 1) / 2.0

    scores = (
        weights[0] * rs * (learner_count - rs_rank + 1)
        - weights[1] * rps * rps_rank
        + weights[2] * fmf * (learner_count - fmf_rank + 1)
    ) / denominator
    return scores.tolist()


def _labels_from_boundaries(
    scores: Sequence[float],
    boundaries: Sequence[float],
    learner_count: int,
) -> list[str]:
    """Convert ``classify_students`` output into labels in learner order."""
    classified = classify_students(scores, boundaries)
    labels: list[str | None] = [None] * learner_count
    for level, learners in classified.items():
        for learner, _score in learners:
            labels[int(learner.replace("Stud", "")) - 1] = level

    if any(label is None for label in labels):
        raise ValueError("Classification boundaries did not assign every learner to a level.")
    return [str(label) for label in labels]


def _validate_variant(variant: AggregationVariant) -> None:
    """Guard against rank-direction and label-length errors before reporting."""
    n = len(variant.scores)
    if len(variant.rankings) != n or len(variant.labels) != n:
        raise ValueError(f"{variant.name}: scores, rankings and labels must have equal length.")
    ranks = np.asarray(variant.rankings)
    if variant.name == "C1":
        if not np.array_equal(ranks, ranks_from_scores(variant.scores, tie_method="average")):
            raise ValueError("C1: inconsistent conventional Borda midranks.")
    elif ranks.min() != 1 or ranks.max() > n:
        raise ValueError(f"{variant.name}: ranks must lie in 1..{n} and contain rank 1.")


# ---------------------------------------------------------------------------
# Variant constructors
# ---------------------------------------------------------------------------

def _proposed_variant(result: EvaluationResult, num_levels: int) -> AggregationVariant:
    boundaries = classification_boundaries(num_levels, result.borda_values)
    return AggregationVariant(
        name="P0",
        description="Proposed improved Borda aggregation (rank coefficients + component scores)",
        scores=result.borda_values,
        rankings=result.borda_rankings,
        labels=_labels_from_boundaries(result.borda_values, boundaries, len(result.borda_values)),
    )


def _conventional_borda_variant(result: EvaluationResult, num_levels: int) -> AggregationVariant:
    learner_count = len(result.borda_values)
    points = conventional_borda_points(
        [result.ratio_rankings, result.reference_rankings, result.multiplicative_rankings]
    )
    rankings = ranks_from_scores(points, tie_method="average")
    boundaries = classification_boundaries(num_levels, points)
    return AggregationVariant(
        name="C1",
        description="Conventional Borda: sum of rank points, no component-score information",
        scores=points,
        rankings=rankings,
        labels=_labels_from_boundaries(points, boundaries, learner_count),
        component_weights=(1.0, 1.0, 1.0),
    )


def _score_only_variant(result: EvaluationResult, num_levels: int) -> AggregationVariant:
    scores = score_only_scores(
        [result.ratio_values, result.reference_values, result.multiplicative_values]
    )
    rankings = ranks_from_scores(scores)
    boundaries = classification_boundaries(num_levels, scores)
    return AggregationVariant(
        name="S1",
        description="Score-only aggregation: RS* - RPS* + FMF*, no rank coefficients",
        scores=scores,
        rankings=rankings,
        labels=_labels_from_boundaries(scores, boundaries, len(scores)),
        component_weights=(1.0, 1.0, 1.0),
    )


def _weighted_variants(
    result: EvaluationResult,
    num_levels: int,
    alternative_weightings: Mapping[str, tuple[float, float, float]],
) -> list[AggregationVariant]:
    components = normalized_components(
        [result.ratio_values, result.reference_values, result.multiplicative_values]
    )
    rankings = (
        result.ratio_rankings,
        result.reference_rankings,
        result.multiplicative_rankings,
    )
    descriptions = {
        "W1": "Alternative weighting: equal RS/RPS/FMF weights with rank coefficients",
        "W2": "Alternative weighting: RS emphasis (0.50, 0.25, 0.25) with rank coefficients",
        "W3": "Alternative weighting: RPS emphasis (0.25, 0.50, 0.25) with rank coefficients",
        "W4": "Alternative weighting: FMF emphasis (0.25, 0.25, 0.50) with rank coefficients",
    }

    variants: list[AggregationVariant] = []
    for name, weights in alternative_weightings.items():
        scores = _rank_weighted_component_score(components, rankings, weights)
        ranks = ranks_from_scores(scores)
        boundaries = classification_boundaries(num_levels, scores)
        variants.append(
            AggregationVariant(
                name=name,
                description=descriptions.get(name, f"Alternative weighting {weights}"),
                scores=scores,
                rankings=ranks,
                labels=_labels_from_boundaries(scores, boundaries, len(scores)),
                component_weights=tuple(float(w) for w in weights),
            )
        )
    return variants


# ---------------------------------------------------------------------------
# Experiment driver
# ---------------------------------------------------------------------------

def run_aggregation_comparison(
    raw_matrix=None,
    linguistic_terms: dict[str, int] | None = None,
    todim_weights: Sequence[float] | None = None,
    comprehensive_weights: Sequence[float] | None = None,
    loss_attenuation_factor: float = config.LOSS_ATTENUATION_FACTOR,
    num_levels: int = config.NUM_CLASSIFICATION_LEVELS,
    top_k: int = 5,
    alternative_weightings: Mapping[str, tuple[float, float, float]] | None = None,
    output_dir: Path = config.AGGREGATION_RESULTS_DIR,
    make_figures: bool = True,
    save_outputs: bool = True,
) -> AggregationComparisonResult:
    """Run the aggregation comparison and persist tables, metrics and figures.

    Parameters
    ----------
    save_outputs:
        Set to False for in-memory figure generation without writing reports.
    alternative_weightings:
        Mapping from variant name to ``(RS weight, RPS weight, FMF weight)``.
        The default contains equal, RS-emphasis, RPS-emphasis and FMF-emphasis
        schemes.  The proposed aggregation P0 is always the reference.
    """
    output_dir = Path(output_dir)

    framework = run_framework(
        raw_matrix=raw_matrix,
        linguistic_terms=linguistic_terms,
        todim_weights=todim_weights,
        comprehensive_weights=comprehensive_weights,
        loss_attenuation_factor=loss_attenuation_factor,
        num_levels=num_levels,
    )
    weightings = (
        DEFAULT_ALTERNATIVE_WEIGHTINGS
        if alternative_weightings is None
        else dict(alternative_weightings)
    )

    proposed = _proposed_variant(framework, num_levels)
    alternatives = [
        _conventional_borda_variant(framework, num_levels),
        _score_only_variant(framework, num_levels),
        *_weighted_variants(framework, num_levels, weightings),
    ]
    variants = [proposed, *alternatives]

    for variant in variants:
        _validate_variant(variant)

    learner_index = [learner_name(i) for i in range(len(proposed.scores))]
    ranking_table = pd.DataFrame(
        {variant.name: variant.rankings for variant in variants}, index=learner_index
    )
    score_table = pd.DataFrame(
        {variant.name: variant.scores for variant in variants}, index=learner_index
    )
    classification_table = pd.DataFrame(
        {variant.name: variant.labels for variant in variants}, index=learner_index
    )

    # The last boundary is the upper endpoint of the last class. Extending
    # this endpoint keeps exactly num_levels classes for every score scale.
    fixed_boundaries = classification_boundaries(num_levels, proposed.scores)
    fixed_boundaries[-1] = float("inf")
    fixed_table = pd.DataFrame({
        v.name: _labels_from_boundaries(v.scores, fixed_boundaries, len(v.scores))
        for v in variants
    }, index=learner_index)

    metric_rows: list[dict[str, object]] = []
    for variant in alternatives:
        row: dict[str, object] = {
            "variant": variant.name,
            "description": variant.description,
            "component_weights_rs_rps_fmf": (
                "proposed dynamic" if variant.component_weights is None else variant.component_weights
            ),
        }
        row.update(rank_correlation_metrics(proposed.rankings, variant.rankings, top_k=top_k))
        row.update(
            {
                f"own_threshold_{key}": value
                for key, value in classification_agreement_metrics(
                    proposed.labels, variant.labels
                ).items()
            }
        )

        row.update(
            {
                f"fixed_threshold_{key}": value
                for key, value in classification_agreement_metrics(
                    proposed.labels, fixed_table[variant.name].tolist()
                ).items()
            }
        )
        metric_rows.append(row)

    metrics_table = pd.DataFrame(metric_rows).set_index("variant")

    result = AggregationComparisonResult(
        rankings=ranking_table,
        scores=score_table,
        classification_labels=classification_table,
        metrics=metrics_table,
        output_dir=output_dir,
        fixed_labels=fixed_table,
    )
    if not save_outputs:
        return result

    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    ranking_table.to_csv(output_dir / f"aggregation_rankings_{timestamp}.csv")
    score_table.to_csv(output_dir / f"aggregation_scores_{timestamp}.csv")
    classification_table.to_csv(output_dir / f"aggregation_classifications_{timestamp}.csv")
    fixed_table.to_csv(output_dir / f"fixed_levels_{timestamp}.csv")
    metrics_table.to_csv(output_dir / f"aggregation_metrics_{timestamp}.csv")

    with pd.ExcelWriter(output_dir / f"aggregation_comparison_{timestamp}.xlsx") as writer:
        ranking_table.to_excel(writer, sheet_name="rankings")
        score_table.to_excel(writer, sheet_name="scores")
        classification_table.to_excel(writer, sheet_name="classifications")
        fixed_table.to_excel(writer, sheet_name="fixed_levels")
        metrics_table.to_excel(writer, sheet_name="metrics_vs_P0")

    if make_figures:
        _plot_aggregation_comparison(
            ranking_table, metrics_table, classification_table, output_dir, timestamp
        )

    return result


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def _plot_aggregation_comparison(
    ranking_table: pd.DataFrame,
    metrics_table: pd.DataFrame,
    classification_table: pd.DataFrame,
    output_dir: Path,
    timestamp: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(19, 6.8))

    # (a) Rankings of the proposed rule and every aggregation alternative.
    ax = axes[0]
    rank_data = ranking_table.to_numpy(dtype=float)
    image = ax.imshow(rank_data, aspect="auto", cmap="RdYlGn_r")
    ax.set_xticks(range(ranking_table.shape[1]), ranking_table.columns, rotation=30)
    ax.set_yticks(range(ranking_table.shape[0]), ranking_table.index)
    ax.set_title("(a) Learner ranks by aggregation strategy")
    ax.set_xlabel("Aggregation strategy")
    ax.set_ylabel("Learner")
    for row in range(rank_data.shape[0]):
        for column in range(rank_data.shape[1]):
            ax.text(column, row, f"{rank_data[row, column]:g}", ha="center", va="center", fontsize=6)
    fig.colorbar(image, ax=ax, label="Rank")

    # (b) Rank-correlation metrics against P0.
    ax = axes[1]
    x = np.arange(len(metrics_table))
    width = 0.36
    ax.bar(x - width / 2, metrics_table["spearman_rho"], width, label="Spearman ρ")
    ax.bar(x + width / 2, metrics_table["kendall_tau"], width, label="Kendall τ")
    ax.set_xticks(x, metrics_table.index, rotation=30)
    ax.set_ylim(min(0, metrics_table[["spearman_rho", "kendall_tau"]].min().min()), 1.06)
    ax.set_ylabel("Rank correlation with P0")
    ax.set_title("(b) Rank correlation vs. proposed aggregation")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1)

    # (c) Classification agreement against P0.
    ax = axes[2]
    x = np.arange(len(metrics_table))
    width = 0.25
    ax.bar(x - width, metrics_table["own_threshold_exact_agreement"], width, label="Own thresholds: exact agreement")
    ax.bar(x, metrics_table["own_threshold_quadratic_weighted_kappa"], width, label="Own thresholds: weighted κ")
    ax.bar(x + width, metrics_table["fixed_threshold_quadratic_weighted_kappa"], width, label="Fixed thresholds: weighted κ")
    ax.set_xticks(x, metrics_table.index, rotation=30)
    lower = metrics_table[["own_threshold_quadratic_weighted_kappa",
                           "fixed_threshold_quadratic_weighted_kappa"]].min().min()
    ax.set_ylim(min(0, lower), 1.06)
    ax.set_ylabel("Agreement with P0 classification")
    ax.set_title("(c) Classification agreement vs. proposed aggregation")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1)

    fig.tight_layout()
    fig.savefig(output_dir / f"aggregation_comparison_{timestamp}.png", dpi=300)
    fig.savefig(output_dir / f"aggregation_comparison_{timestamp}.svg")
    plt.close(fig)
