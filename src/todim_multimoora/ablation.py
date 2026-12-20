"""BTMB component ablations and weighting controls for Table 26 and Fig. 14.

The default mode compares M1–M8 with M0. Manuscript mode reproduces M0–M5.
The separate M8 vs M2 contrast holds the TODIM matrix and additive ordering
fixed. See docs/ABLATION.md.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from . import config
from .borda import (
    borda_rule_calculation,
    borda_terms,
    conventional_borda_points,
    l2_normalize,
    score_only_scores,
)
from .data import RAW_DECISION_MATRIX, LinguisticMatrix
from .linguistic import vector_normalize
from .metrics import rank_correlation_metrics, ranks_from_scores
from .multimoora import (
    full_multiplicative_method,
    learner_name,
    rankings_from_sorted_results,
    ratio_system,
    reference_point_method,
)
from .pipeline import EvaluationResult, run_framework
from .todim import todim_global_scores


@dataclass
class VariantResult:
    """Scores and ranks in original learner order (1 = best)."""

    name: str
    description: str
    scores: list[float]
    rankings: Sequence[float]
    higher_is_better: bool = True
    tie_method: str = "ordinal"


def _check_rank_consistency(variant: VariantResult) -> None:
    """Compare with a fresh ranking, including fractional Borda ties."""
    scores = np.asarray(variant.scores, dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError(f"{variant.name}: non-finite scores")
    expected = ranks_from_scores(
        scores, higher_is_better=variant.higher_is_better,
        tie_method=variant.tie_method,
    )
    if not np.array_equal(variant.rankings, expected):
        raise ValueError(f"{variant.name}: rankings are inconsistent with scores")


def _aggregate_matrix(
    name: str,
    description: str,
    matrix: Sequence[Sequence[float]],
    weights: Sequence[float],
) -> VariantResult:
    """Apply the complete downstream model to a fixed input (M1 or M8)."""
    values, rankings = [], []
    for method in (ratio_system, reference_point_method, full_multiplicative_method):
        scores, _, ordered = method(matrix, weights, len(weights))
        values.append(scores)
        rankings.append(rankings_from_sorted_results(ordered, len(matrix)))
    scores, _, ordered = borda_rule_calculation(values, rankings)
    return VariantResult(
        name, description, scores, rankings_from_sorted_results(ordered, len(matrix))
    )


def _fusion_variants(result: EvaluationResult, mode: str) -> list[VariantResult]:
    """Change only the fusion, retaining all M0 component scores and ranks."""
    values = [result.ratio_values, result.reference_values, result.multiplicative_values]
    rankings = [
        result.ratio_rankings, result.reference_rankings, result.multiplicative_rankings,
    ]
    if mode == "manuscript":
        # Original Table 26 uses plain L2 on RS, unlike S1 in Table 24.
        rs, rp, fmf = (np.asarray(l2_normalize(column)) for column in values)
        scores = (rs - rp + fmf).tolist()
        description = "Scores only (unshifted RS)"
        tie_method = "min"
    else:
        scores = score_only_scores(values)
        description = "Scores only (S1)"
        tie_method = "average"
    points = conventional_borda_points(rankings)
    variants = [
        VariantResult("M4", description, scores, ranks_from_scores(scores)),
        VariantResult(
            "M5", "Conventional Borda rank points", points,
            ranks_from_scores(points, tie_method=tie_method), tie_method=tie_method,
        ),
    ]
    if mode == "manuscript":
        return variants

    # Drop one signed term, without re-ranking or re-scaling the other two.
    terms = borda_terms(values, rankings)
    for j, (name, component) in enumerate(zip(("M7a", "M7b", "M7c"), ("RS", "RP", "FMF"))):
        scores = [sum(row[:j] + row[j + 1:]) for row in terms]
        variants.append(VariantResult(
            name, f"Omit {component} from Eq. (17)", scores, ranks_from_scores(scores)
        ))
    return variants


def run_ablation_study(
    raw_matrix: LinguisticMatrix = RAW_DECISION_MATRIX,
    linguistic_terms: dict[str, int] = config.LINGUISTIC_TERM_SET,
    todim_weights: Sequence[float] = config.TODIM_CRITERIA_WEIGHTS,
    comprehensive_weights: Sequence[float] = config.COMPREHENSIVE_WEIGHTS,
    loss_attenuation_factor: float = config.LOSS_ATTENUATION_FACTOR,
    output_dir: Path = config.ABLATION_RESULTS_DIR,
    make_figures: bool = True,
    *,
    mode: str = "revised",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ranks and metrics relative to M0.

    The revised study writes directly to output_dir. The earlier M0–M5
    protocol writes to its manuscript subdirectory to keep outputs distinct.
    """
    if mode not in ("revised", "manuscript"):
        raise ValueError("mode must be 'revised' or 'manuscript'")
    output_dir = Path(output_dir)
    if mode == "manuscript":
        output_dir = output_dir / mode
    output_dir.mkdir(parents=True, exist_ok=True)
    n = len(comprehensive_weights)
    if not n or len(todim_weights) != n or any(len(row) != n for row in raw_matrix):
        raise ValueError("Each weight vector must match the number of criteria.")
    full = run_framework(
        raw_matrix=raw_matrix, linguistic_terms=linguistic_terms,
        todim_weights=list(todim_weights), comprehensive_weights=list(comprehensive_weights),
        loss_attenuation_factor=loss_attenuation_factor,
    )
    totals = todim_global_scores(full.dominance_matrix)
    m4, m5, *omissions = _fusion_variants(full, mode)
    variants = [
        VariantResult("M0", "Full framework", full.borda_values, full.borda_rankings),
        _aggregate_matrix(
            "M1", "Vector-normalized assessments in place of TODIM dominance",
            vector_normalize(full.numerical_matrix), comprehensive_weights,
        ),
        VariantResult("M2", "Global TODIM sum", totals, ranks_from_scores(totals)),
        VariantResult("M3a", "RS alone", full.ratio_values, full.ratio_rankings),
        VariantResult(
            "M3b", "RP alone", full.reference_values, full.reference_rankings,
            higher_is_better=False,
        ),
        VariantResult(
            "M3c", "FMF alone", full.multiplicative_values, full.multiplicative_rankings,
        ),
        m4, m5,
    ]
    if mode == "revised":
        uniform = [1 / n] * n
        equal = run_framework(
            raw_matrix=raw_matrix, linguistic_terms=linguistic_terms,
            todim_weights=uniform, comprehensive_weights=uniform,
            loss_attenuation_factor=loss_attenuation_factor,
        )
        variants.extend([
            VariantResult(
                "M6", "Uniform weights at both stages", equal.borda_values, equal.borda_rankings,
            ),
            *omissions,
            _aggregate_matrix(
                "M8", "Uniform weights in MULTIMOORA only", full.dominance_matrix, uniform,
            ),
        ])
    for variant in variants:
        _check_rank_consistency(variant)

    learner_index = [learner_name(i) for i in range(len(raw_matrix))]
    ranking_table = pd.DataFrame({v.name: v.rankings for v in variants}, index=learner_index)
    score_table = pd.DataFrame({v.name: v.scores for v in variants}, index=learner_index)
    metrics_table = pd.DataFrame([
        {
            "variant": v.name,
            "description": v.description,
            **rank_correlation_metrics(full.borda_rankings, v.rankings),
        }
        for v in variants[1:]
    ]).set_index("variant")

    sub_pairs = [("M3a", "M3b"), ("M3a", "M3c"), ("M3b", "M3c")]
    submodel_agreement = pd.DataFrame([
        {
            "pair": f"{a} vs {b}",
            "spearman_rho": round(float(stats.spearmanr(ranking_table[a], ranking_table[b])[0]), 4),
        }
        for a, b in sub_pairs
    ]).set_index("pair")

    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    tables = {
        "rankings": ranking_table,
        "scores": score_table,
        "metrics_vs_M0": metrics_table,
        "submodel_agreement": submodel_agreement,
    }
    if mode == "revised":
        # A different reference, kept separate from Table 26 and Fig. 14.
        tables["M8_vs_M2"] = pd.DataFrame([{
            "variant": "M8", "reference": "M2",
            **rank_correlation_metrics(ranking_table["M2"], ranking_table["M8"]),
        }]).set_index("variant")
    with pd.ExcelWriter(output_dir / f"ablation_results_{timestamp}.xlsx") as writer:
        for name, table in tables.items():
            table.to_excel(writer, sheet_name=name)
            table.to_csv(output_dir / f"ablation_{name}_{timestamp}.csv")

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
    from matplotlib.colors import LinearSegmentedColormap

    fig, (heat, bars) = plt.subplots(
        1, 2, figsize=(13, 8), gridspec_kw={"width_ratios": [1.5, 1]},
        layout="constrained",
    )
    data = ranking_table.to_numpy(dtype=float)
    cmap = LinearSegmentedColormap.from_list("ranks", ["#0c5769", "#f2f8f9"])
    image = heat.imshow(data, aspect="auto", cmap=cmap, vmin=1, vmax=len(data))
    heat.set_xticks(range(data.shape[1]), ranking_table.columns)
    heat.set_yticks(range(len(data)), ranking_table.index)
    heat.set_title("(a) Learner ranks", loc="left", pad=16)
    ties = "average" if "M8" in ranking_table else "minimum"
    heat.set_xlabel(f"Rank 1 is best. Tied Borda totals receive {ties} ranks.", labelpad=12)
    for (i, j), value in np.ndenumerate(data):
        heat.text(
            j, i, f"{value:g}", ha="center", va="center", fontsize=10,
            color="white" if image.norm(value) < 0.4 else "#102839",
        )

    y = np.arange(len(metrics_table))
    for offset, key, label, color in [
        (-0.18, "spearman_rho", "Spearman ρ", "#116978"),
        (0.18, "kendall_tau", "Kendall τ-b", "#c96330"),
    ]:
        group = bars.barh(y + offset, metrics_table[key], 0.31, label=label, color=color)
        bars.bar_label(group, fmt="%.4f", padding=4, fontsize=9)
    bars.set_yticks(y, metrics_table.index)
    bars.set_ylim(len(y) - 0.45, -0.55)
    lower = min(0.0, metrics_table[["spearman_rho", "kendall_tau"]].min().min())
    bars.set_xticks(np.arange(-1 if lower < 0 else 0, 1.01, 0.25))
    bars.set_xlim(lower - 0.21 if lower < 0 else 0, 1.21)
    bars.set_title("(b) Rank agreement with M0", loc="left", pad=16)
    bars.set_axisbelow(True)
    bars.grid(axis="x", color="#d2dfe4", linewidth=0.7)
    bars.legend(loc="upper center", bbox_to_anchor=(0.5, -0.035), ncol=2, frameon=False)
    for ax in (heat, bars):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
    fig.savefig(output_dir / f"ablation_comparison_{timestamp}.png", dpi=300)
    fig.savefig(output_dir / f"ablation_comparison_{timestamp}.svg")
    plt.close(fig)
