"""End-to-end TODIM-MULTIMOORA evaluation pipeline."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from . import config
from .borda import (
    borda_rule_calculation,
    classification_boundaries,
    classify_students,
)
from .data import RAW_DECISION_MATRIX, LinguisticMatrix
from .linguistic import transform_to_numerical_matrix
from .multimoora import (
    RankedResults,
    full_multiplicative_method,
    learner_name,
    rankings_from_sorted_results,
    ratio_system,
    reference_point_method,
)
from .todim import calculate_todim_dominance_matrix
from .utils import ResultLogger


@dataclass
class EvaluationResult:
    """Structured output of one full framework run."""

    numerical_matrix: list[list[float]]
    dominance_matrix: list[list[float]]
    ratio_values: list[float]
    reference_values: list[float]
    multiplicative_values: list[float]
    ratio_rankings: list[int]
    reference_rankings: list[int]
    multiplicative_rankings: list[int]
    sorted_ratio: RankedResults
    sorted_reference: RankedResults
    sorted_multiplicative: RankedResults
    borda_values: list[float]
    borda_rankings: list[int]
    sorted_borda: RankedResults
    classification: dict[str, RankedResults] = field(default_factory=dict)


def run_framework(
    raw_matrix: LinguisticMatrix | None = None,
    linguistic_terms: dict[str, int] | None = None,
    todim_weights: Sequence[float] | None = None,
    comprehensive_weights: Sequence[float] | None = None,
    loss_attenuation_factor: float = config.LOSS_ATTENUATION_FACTOR,
    num_levels: int = config.NUM_CLASSIFICATION_LEVELS,
) -> EvaluationResult:
    """Run the complete TODIM-MULTIMOORA pipeline and return all artefacts."""
    raw_matrix = raw_matrix if raw_matrix is not None else RAW_DECISION_MATRIX
    linguistic_terms = linguistic_terms or config.LINGUISTIC_TERM_SET
    todim_weights = todim_weights or config.TODIM_CRITERIA_WEIGHTS
    comprehensive_weights = comprehensive_weights or config.COMPREHENSIVE_WEIGHTS
    benefit_count = len(comprehensive_weights)

    numerical_matrix = transform_to_numerical_matrix(raw_matrix, linguistic_terms)
    dominance_matrix = calculate_todim_dominance_matrix(
        raw_matrix, linguistic_terms, todim_weights, loss_attenuation_factor
    )

    ratio_values, _, sorted_ratio = ratio_system(
        dominance_matrix, comprehensive_weights, benefit_count
    )
    reference_values, _, sorted_reference = reference_point_method(
        dominance_matrix, comprehensive_weights, benefit_count
    )
    multiplicative_values, _, sorted_multiplicative = full_multiplicative_method(
        dominance_matrix, comprehensive_weights, benefit_count
    )

    learner_count = len(raw_matrix)
    ratio_rankings = rankings_from_sorted_results(sorted_ratio, learner_count)
    reference_rankings = rankings_from_sorted_results(sorted_reference, learner_count)
    multiplicative_rankings = rankings_from_sorted_results(
        sorted_multiplicative, learner_count
    )

    borda_values, _, sorted_borda = borda_rule_calculation(
        [ratio_values, reference_values, multiplicative_values],
        [ratio_rankings, reference_rankings, multiplicative_rankings],
    )
    borda_rankings = rankings_from_sorted_results(sorted_borda, learner_count)

    boundaries = classification_boundaries(num_levels, borda_values)
    classification = classify_students(borda_values, boundaries)

    return EvaluationResult(
        numerical_matrix=numerical_matrix,
        dominance_matrix=dominance_matrix,
        ratio_values=ratio_values,
        reference_values=reference_values,
        multiplicative_values=multiplicative_values,
        ratio_rankings=ratio_rankings,
        reference_rankings=reference_rankings,
        multiplicative_rankings=multiplicative_rankings,
        sorted_ratio=sorted_ratio,
        sorted_reference=sorted_reference,
        sorted_multiplicative=sorted_multiplicative,
        borda_values=borda_values,
        borda_rankings=borda_rankings,
        sorted_borda=sorted_borda,
        classification=classification,
    )


# ---------------------------------------------------------------------------
# Reporting layer (mirrors the original script's textual output)
# ---------------------------------------------------------------------------

def _log_ranked_results(
    title: str,
    sorted_results: RankedResults,
    logger: ResultLogger,
    rank_label: str = "Rank",
) -> None:
    logger.write(title, title)
    for rank, (learner, score) in enumerate(sorted_results, start=1):
        logger.write(f"{rank_label} {rank}: {learner} = {score}")


def run_evaluation_with_report(
    logger: ResultLogger | None = None,
    **kwargs,
) -> EvaluationResult:
    """Run the framework and write a full textual report (as the legacy script)."""
    logger = logger or ResultLogger(config.EVALUATION_RESULTS_DIR, config.RESULT_FILE_PREFIX)

    logger.write("TODIM-MULTIMOORA Learner Evaluation Results")
    logger.write(f"Generated Time: {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.write("=" * 60)

    logger.write("Original Decision Matrix Data (20 learners x 6 evaluation criteria):", "Initial Data")
    for index, row in enumerate(RAW_DECISION_MATRIX):
        logger.write(f"{learner_name(index)}: {row}")

    logger.write(f"Linguistic Term Set Mapping: {config.LINGUISTIC_TERM_SET}", "Parameter Settings")
    logger.write(f"Weight Vector: {config.TODIM_CRITERIA_WEIGHTS}")
    logger.write(f"Theta Parameter: {config.LOSS_ATTENUATION_FACTOR}")

    result = run_framework(**kwargs)

    logger.write("Numerical Matrix after NS Transformation:", "NS Value Calculation Results")
    for index, row in enumerate(result.numerical_matrix):
        logger.write(f"{learner_name(index)}: {[round(value, 4) for value in row]}")

    logger.write(
        f"TODIM Relative Dominance Matrix calculation completed, "
        f"{len(config.COMPREHENSIVE_WEIGHTS)} evaluation criteria in total",
        "TODIM Relative Dominance Calculation",
    )
    logger.write("Overall Relative Dominance Matrix:", "Overall Relative Dominance")
    logger.write(np.asarray(result.dominance_matrix))
    logger.write(f"Comprehensive Weight Vector: {config.COMPREHENSIVE_WEIGHTS}")

    n = len(result.borda_values)

    _log_ranked_results(
        "Decision Results and Ranking under Ratio System Method:", result.sorted_ratio, logger
    )
    logger.write(f"Ratio System Evaluation Values: {result.ratio_values}")
    _log_ranked_results(
        "Decision Results and Ranking under Reference Point Method:",
        result.sorted_reference,
        logger,
    )
    logger.write(f"Reference Point Method Evaluation Values: {result.reference_values}")
    _log_ranked_results(
        "Decision Results and Ranking under Full Multiplicative Method:",
        result.sorted_multiplicative,
        logger,
    )
    logger.write(f"Full Multiplicative Method Evaluation Values: {result.multiplicative_values}")

    logger.write("Ranking Data Imported from Previous Results:", "Borda Rule Input Data")
    logger.write(f"Ratio System Evaluation Values: {result.ratio_values}")
    logger.write(f"Ratio System Rankings: {result.ratio_rankings}")
    logger.write(f"Reference Point Method Evaluation Values: {result.reference_values}")
    logger.write(f"Reference Point Method Rankings: {result.reference_rankings}")
    logger.write(f"Full Multiplicative Method Evaluation Values: {result.multiplicative_values}")
    logger.write(f"Full Multiplicative Method Rankings: {result.multiplicative_rankings}")

    _log_ranked_results(
        "Borda Comprehensive Evaluation Results:",
        result.sorted_borda,
        logger,
        rank_label="Overall Rank",
    )
    logger.write(f"Borda Comprehensive Evaluation Values: {result.borda_values}")

    logger.write("Final Comprehensive Results Imported from Borda:", "Final Comprehensive Results")
    logger.write(f"Final Comprehensive Evaluation Values: {result.borda_values}")
    logger.write(f"Final Rankings: {result.borda_rankings}")

    boundaries = classification_boundaries(config.NUM_CLASSIFICATION_LEVELS, result.borda_values)
    logger.write(f"Classification Boundaries (Rule 1): {boundaries}", "Learner Classification Results")
    logger.write("Classification Results:")
    for level, students in result.classification.items():
        if students:
            logger.write(f"{level}: {students}")

    logger.write("\n" + "=" * 60, "Evaluation Summary Report")
    logger.write("Top 5 in Final Comprehensive Ranking:")
    for rank, (learner, score) in enumerate(result.sorted_borda[:5], start=1):
        logger.write(f"Rank {rank}: {learner} (Score: {score})")

    logger.write("\nBottom 5 in Final Comprehensive Ranking:")
    bottom = result.sorted_borda[-5:]
    first_bottom_rank = n - len(bottom) + 1
    for offset, (learner, score) in enumerate(bottom):
        logger.write(f"Rank {first_bottom_rank + offset}: {learner} (Score: {score})")

    logger.write("\nNumber of Learners by Level:")
    for level, learners in result.classification.items():
        if learners:
            logger.write(f"{level}: {len(learners)} learners")

    logger.write(f"\nResult file saved to: {logger.file_path}")
    print(f"\nAll calculation results have been saved to file: {logger.file_path}")
    return result
