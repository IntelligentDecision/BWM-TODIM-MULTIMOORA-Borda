"""Ablation study for the TODIM-MULTIMOORA framework.

Research question (reviewer request)
------------------------------------
Justify applying the three MULTIMOORA sub-models (RS, RPS, FMF) to the
TODIM-derived dominance values instead of the original decision matrix,
and compare the proposed framework with appropriate ablation baselines.

Ablation variants
-----------------
M0  Full framework (proposed):
        2-tuple linguistic matrix -> NS -> TODIM dominance matrix
        -> RS / RPS / FMF -> Borda fusion.
M1  w/o TODIM (input ablation):
        NS matrix -> vector normalisation -> RS / RPS / FMF -> Borda.
        This is classical MULTIMOORA applied to the *original* decision
        matrix; comparing M0 with M1 isolates the contribution of feeding
        TODIM dominance values into the three sub-models.
M2  w/o MULTIMOORA (aggregation ablation):
        classic TODIM only -- global dominance score per alternative.
M3  w/o Borda fusion (sub-model ablation), on TODIM dominance values:
        M3a ratio system only, M3b reference point only,
        M3c full multiplicative only.
M4  score-only aggregation (fusion-rule ablation), on TODIM dominance values:
        RS* - RPS* + FMF*, each component L2-normalised, *without* the
        rank-position coefficients of the improved Borda rule.
M5  conventional Borda (fusion-rule ablation), on TODIM dominance values:
        sum of rank points (m - rank + 1) over the three sub-models, using
        ranks only and no score information.

Comparison metrics: Spearman's rho and Kendall's tau against M0, top-k
overlap, and mean absolute rank displacement.

Conventions
-----------
Every ranking is "rank of each learner in the original order", rank 1 = best.
Every variant carries a ``higher_is_better`` flag for its scores; the flag is
used to verify that the rankings are consistent with the scores before any
metric is computed (see ``_check_rank_consistency``).
"""

from __future__ import annotations

import datetime as dt
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from . import config
from .borda import borda_rule_calculation
from .data import RAW_DECISION_MATRIX, LinguisticMatrix
from .linguistic import transform_to_numerical_matrix, vector_normalize
from .metrics import rank_correlation_metrics, ranks_from_scores
from .multimoora import (
    full_multiplicative_method,
    learner_name,
    rankings_from_sorted_results,
    ratio_system,
    reference_point_method,
)
from .pipeline import EvaluationResult, run_framework
from .todim import calculate_todim_dominance_matrix, todim_global_scores


@dataclass
class VariantResult:
    """Scores and ranks produced by one ablation variant."""

    name: str
    description: str
    scores: list[float]
    rankings: list[int]  # rank of each learner in original order, 1 = best
    higher_is_better: bool = True  # direction of ``scores`` (False for RPS)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _check_rank_consistency(variant: VariantResult, tol: float = 1e-9) -> None:
    """Fail loudly if a variant's rankings contradict its own scores.

    Ordered by rank, the scores must be monotone (non-increasing when higher
    is better, non-decreasing otherwise); ties are tolerated. This catches
    reversed rank direction, "sorted index list" instead of "rank per
    learner", and 0-based ranks, all of which would otherwise corrupt the
    correlation metrics silently.
    """
    ranks = np.asarray(variant.rankings)
    scores = np.asarray(variant.scores, dtype=float)
    if len(ranks) != len(scores):
        raise ValueError(f"{variant.name}: {len(ranks)} ranks for {len(scores)} scores")
    if ranks.min() != 1 or ranks.max() > len(ranks):
        raise ValueError(
            f"{variant.name}: ranks must lie in 1..{len(ranks)} with rank 1 "
            f"present (got min={ranks.min()}, max={ranks.max()})"
        )
    diffs = np.diff(scores[np.argsort(ranks, kind="stable")])
    ok = np.all(diffs <= tol) if variant.higher_is_better else np.all(diffs >= -tol)
    if not ok:
        raise ValueError(
            f"{variant.name}: rankings are inconsistent with scores "
            f"(check rank direction / ranking format)"
        )


def _unit_norm(values: Sequence[float]) -> np.ndarray:
    """Plain Euclidean normalisation ``v / ||v||``.

    M4 is defined (as in the paper) with a plain L2 normalisation for *all*
    three components, including RS; the proposed rule instead applies the
    min-shifted normalisation to RS.  M4 therefore differs from M0 both in
    the RS normalisation convention and in the absence of rank coefficients,
    which is the documented fusion-rule ablation.
    """
    v = np.asarray(values, dtype=float)
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 0 else np.zeros_like(v)


# ---------------------------------------------------------------------------
# Variant constructors
# ---------------------------------------------------------------------------

def _variant_m0(result: EvaluationResult) -> VariantResult:
    return VariantResult(
        name="M0",
        description="Full framework: TODIM dominance -> MULTIMOORA (RS+RPS+FMF) -> Borda",
        scores=result.borda_values,
        rankings=result.borda_rankings,
    )


def _variant_m1(
    raw_matrix: LinguisticMatrix,
    linguistic_terms: dict[str, int],
    comprehensive_weights: Sequence[float],
) -> VariantResult:
    """MULTIMOORA on the (vector-normalised) original decision matrix."""
    ns_matrix = transform_to_numerical_matrix(raw_matrix, linguistic_terms)
    normalised = vector_normalize(ns_matrix)
    benefit = len(comprehensive_weights)
    n = len(ns_matrix)

    if np.asarray(normalised, dtype=float).min() <= 0:
        warnings.warn(
            "M1: the normalised matrix contains non-positive entries; the full "
            "multiplicative method degenerates (product 0, ties) for the "
            "affected learners.",
            RuntimeWarning,
            stacklevel=2,
        )

    rs_values, _, sorted_rs = ratio_system(normalised, comprehensive_weights, benefit)
    rps_values, _, sorted_rps = reference_point_method(normalised, comprehensive_weights, benefit)
    fmf_values, _, sorted_fmf = full_multiplicative_method(
        normalised, comprehensive_weights, benefit
    )

    rankings = [
        rankings_from_sorted_results(sorted_rs, n),
        rankings_from_sorted_results(sorted_rps, n),
        rankings_from_sorted_results(sorted_fmf, n),
    ]
    borda_values, _, sorted_borda = borda_rule_calculation(
        [rs_values, rps_values, fmf_values], rankings
    )
    return VariantResult(
        name="M1",
        description="w/o TODIM: MULTIMOORA (RS+RPS+FMF) -> Borda on the original "
        "decision matrix (classical MULTIMOORA)",
        scores=borda_values,
        rankings=rankings_from_sorted_results(sorted_borda, n),
    )


def _variant_m2(
    raw_matrix: LinguisticMatrix,
    linguistic_terms: dict[str, int],
    todim_weights: Sequence[float],
    loss_attenuation_factor: float,
) -> VariantResult:
    """Classic TODIM only: rank by the global dominance score."""
    dominance = calculate_todim_dominance_matrix(
        raw_matrix, linguistic_terms, todim_weights, loss_attenuation_factor
    )
    global_scores = todim_global_scores(dominance)
    return VariantResult(
        name="M2",
        description="w/o MULTIMOORA: classic TODIM global dominance only",
        scores=global_scores,
        rankings=ranks_from_scores(global_scores),
    )


def _variant_m3(result: EvaluationResult) -> list[VariantResult]:
    """Single sub-models applied to the TODIM dominance values."""
    return [
        VariantResult(
            name="M3a",
            description="w/o RPS & FMF: ratio system only, on TODIM dominance values",
            scores=result.ratio_values,
            rankings=result.ratio_rankings,
        ),
        VariantResult(
            name="M3b",
            description="w/o RS & FMF: reference point method only, on TODIM dominance values",
            scores=result.reference_values,
            rankings=result.reference_rankings,
            higher_is_better=False,  # RPS: smaller distance to the reference point is better
        ),
        VariantResult(
            name="M3c",
            description="w/o RS & RPS: full multiplicative method only, on TODIM dominance values",
            scores=result.multiplicative_values,
            rankings=result.multiplicative_rankings,
        ),
    ]


def _variant_m4(result: EvaluationResult) -> VariantResult:
    """Score-only aggregation: RS* - RPS* + FMF*, no rank coefficients.

    Same vector normalisation and same signs as the improved Borda rule
    (RPS is a distance, hence subtracted); the only thing removed relative
    to M0 is the rank-position weighting.
    """
    rs = _unit_norm(result.ratio_values)
    rp = _unit_norm(result.reference_values)
    fmf = _unit_norm(result.multiplicative_values)
    scores = (rs - rp + fmf).tolist()
    return VariantResult(
        name="M4",
        description="score-only aggregation: RS* - RPS* + FMF* (L2-normalised, "
        "no rank coefficients) on TODIM dominance values",
        scores=scores,
        rankings=ranks_from_scores(scores),
    )


def _variant_m5(result: EvaluationResult) -> VariantResult:
    """Conventional Borda: rank points only, no score information."""
    m = len(result.ratio_rankings)
    points = [
        (m - a + 1) + (m - b + 1) + (m - c + 1)
        for a, b, c in zip(
            result.ratio_rankings,
            result.reference_rankings,
            result.multiplicative_rankings,
        )
    ]
    return VariantResult(
        name="M5",
        description="conventional Borda: sum of rank points (m - rank + 1) over "
        "RS/RPS/FMF on TODIM dominance values; ties retained",
        scores=[float(p) for p in points],
        rankings=ranks_from_scores(points, tie_method="min"),
    )


# ---------------------------------------------------------------------------
# Study driver
# ---------------------------------------------------------------------------

def run_ablation_study(
    raw_matrix: LinguisticMatrix = RAW_DECISION_MATRIX,
    linguistic_terms: dict[str, int] = config.LINGUISTIC_TERM_SET,
    todim_weights: Sequence[float] = config.TODIM_CRITERIA_WEIGHTS,
    comprehensive_weights: Sequence[float] = config.COMPREHENSIVE_WEIGHTS,
    loss_attenuation_factor: float = config.LOSS_ATTENUATION_FACTOR,
    output_dir: Path = config.ABLATION_RESULTS_DIR,
    make_figures: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all ablation variants and persist rankings, metrics and figures."""
    output_dir.mkdir(parents=True, exist_ok=True)

    framework = run_framework(
        raw_matrix=raw_matrix,
        linguistic_terms=linguistic_terms,
        todim_weights=todim_weights,
        comprehensive_weights=comprehensive_weights,
        loss_attenuation_factor=loss_attenuation_factor,
    )

    variants: list[VariantResult] = [
        _variant_m0(framework),
        _variant_m1(raw_matrix, linguistic_terms, comprehensive_weights),
        _variant_m2(raw_matrix, linguistic_terms, todim_weights, loss_attenuation_factor),
        *_variant_m3(framework),
        _variant_m4(framework),
        _variant_m5(framework),
    ]

    # Verify rank direction/format of every variant before computing metrics.
    for v in variants:
        _check_rank_consistency(v)

    learner_index = [learner_name(i) for i in range(len(raw_matrix))]

    ranking_table = pd.DataFrame(
        {v.name: v.rankings for v in variants}, index=learner_index
    )
    score_table = pd.DataFrame(
        {v.name: v.scores for v in variants}, index=learner_index
    )

    metric_rows = []
    for v in variants[1:]:
        row = {"variant": v.name, "description": v.description}
        row.update(rank_correlation_metrics(variants[0].rankings, v.rankings))
        metric_rows.append(row)
    metrics_table = pd.DataFrame(metric_rows).set_index("variant")

    # Pairwise agreement among the three sub-models (justifies the fusion).
    sub_pairs = [("M3a", "M3b"), ("M3a", "M3c"), ("M3b", "M3c")]
    rank_map = {v.name: v.rankings for v in variants}
    submodel_agreement = pd.DataFrame(
        [
            {
                "pair": f"{a} vs {b}",
                "spearman_rho": round(
                    float(stats.spearmanr(rank_map[a], rank_map[b])[0]), 4
                ),
            }
            for a, b in sub_pairs
        ]
    ).set_index("pair")

    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    ranking_table.to_csv(output_dir / f"ablation_rankings_{timestamp}.csv")
    score_table.to_csv(output_dir / f"ablation_scores_{timestamp}.csv")
    with pd.ExcelWriter(output_dir / f"ablation_results_{timestamp}.xlsx") as writer:
        ranking_table.to_excel(writer, sheet_name="rankings")
        score_table.to_excel(writer, sheet_name="scores")
        metrics_table.to_excel(writer, sheet_name="metrics_vs_M0")
        submodel_agreement.to_excel(writer, sheet_name="submodel_agreement")

    if make_figures:
        _plot_ablation(ranking_table, metrics_table, output_dir, timestamp)

    return ranking_table, metrics_table


def _plot_ablation(
    ranking_table: pd.DataFrame,
    metrics_table: pd.DataFrame,
    output_dir: Path,
    timestamp: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))

    # (a) Ranking heat-map across variants.
    ax = axes[0]
    data = ranking_table.to_numpy()
    im = ax.imshow(data, aspect="auto", cmap="RdYlGn_r")
    ax.set_xticks(range(ranking_table.shape[1]), ranking_table.columns, rotation=30)
    ax.set_yticks(range(ranking_table.shape[0]), ranking_table.index)
    ax.set_title("(a) Rankings of the proposed framework and ablation variants")
    ax.set_xlabel("Variant")
    ax.set_ylabel("Learner")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(
                j, i, int(data[i, j]), ha="center", va="center",
                fontsize=6, color="black",
            )
    fig.colorbar(im, ax=ax, label="Rank")

    # (b) Rank-correlation metrics vs. the full framework (M0).
    ax = axes[1]
    x = np.arange(len(metrics_table))
    width = 0.35
    ax.bar(x - width / 2, metrics_table["spearman_rho"], width, label="Spearman $\\rho$")
    ax.bar(x + width / 2, metrics_table["kendall_tau"], width, label="Kendall $\\tau$")
    ax.set_xticks(x, metrics_table.index)
    # Lower bound follows the data so that negative correlations are not clipped.
    lower = min(
        0.0, float(metrics_table[["spearman_rho", "kendall_tau"]].min().min())
    ) - 0.05
    ax.set_ylim(lower, 1.05)
    ax.axhline(1.0, color="grey", linestyle="--", linewidth=0.8)
    ax.axhline(0.0, color="black", linewidth=0.6)
    ax.set_ylabel("Rank correlation with M0 (full framework)")
    ax.set_title("(b) Agreement of each ablation variant with M0")
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_dir / f"ablation_comparison_{timestamp}.png", dpi=300)
    fig.savefig(output_dir / f"ablation_comparison_{timestamp}.svg")
    plt.close(fig)