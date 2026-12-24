#!/usr/bin/env python3
"""Unified comparison of the proposed method, TODIMSort, MULTIMOORASort, and TOPSISort-L.

This script implements the common-input protocol requested during review:
all methods receive the same 2-tuple-to-NS numerical matrix, the same BWM
weights, the same learner order, the same benefit criterion types, and the
same number of ordered levels (seven).  Only method-specific sorting logic and
method-specific normalization are retained.  Category boundaries are NOT
identical across methods: TODIMSort and MULTIMOORASort use the common limiting
profiles, TOPSISort-L uses its non-profile rules, and the proposed method uses
its own classification rule.  Rank agreement, rank reversals, Top-k overlap,
and aligned classification agreement are reported against the proposed method.

Before any metric is computed, every method's output is validated for label
range, rank/level direction, and rank/score consistency, so that convention
errors fail loudly instead of silently distorting the comparison.
"""

from __future__ import annotations

import datetime as dt
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMPARISON_DIR = Path(__file__).resolve().parent
for path in (PROJECT_ROOT / "src", COMPARISON_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from todim_multimoora import config, run_framework
from todim_multimoora.aggregation import classification_agreement_metrics
from todim_multimoora.data import RAW_DECISION_MATRIX
from todim_multimoora.linguistic import transform_to_numerical_matrix

from MULTIMOORASort import MultimooraSort
from TODIMSort import TODIMSort
from topsis_sort_l_common import run_topsis_sort_l_common


METHOD_ORDER = ["P0", "TOD", "MUL", "TOP-C", "TOP-DP", "TOP-DN"]

# Criterion-type vocabulary expected by each implementation.
TODIM_BENEFIT = "benefit"
MULTIMOORA_BENEFIT = "max"

# Set to True if the proposed framework labels its BEST category "Level1"
# (e.g. Level k corresponds to KB k with thresholds decreasing in k).  The
# direction check in run_unified_sorting_comparison() fails loudly if this
# flag does not match the framework's actual convention.
PROPOSED_LEVEL1_IS_BEST = False

# Direction of each method's raw score column (used to cross-check rankings).
# MULTIMOORASort is rank-based: its "score" column holds the dominance-based
# final rank (1 = best), so a *lower* value is better.
SCORE_HIGHER_IS_BETTER = {
    "P0": True,
    "TOD": True,
    "MUL": False,
    "TOP-C": True,
    "TOP-DP": False,  # smaller distance to the positive ideal is better
    "TOP-DN": True,
}


# ----------------------------------------------------------------------
# Label / rank helpers and validation
# ----------------------------------------------------------------------
def _level_numbers(labels: list[str]) -> np.ndarray:
    return np.asarray([int(label.replace("Level", "")) for label in labels], dtype=int)


def _proposed_labels(framework, learner_count: int, num_levels: int) -> list[str]:
    labels: list[str | None] = [None] * learner_count
    for level, learners in framework.classification.items():
        level_no = int(str(level).replace("Level", ""))
        if not 1 <= level_no <= num_levels:
            raise ValueError(f"Proposed level {level!r} is outside the common category range.")
        if PROPOSED_LEVEL1_IS_BEST:
            level_no = num_levels + 1 - level_no
        for learner, _score in learners:
            index = int(learner.replace("Stud", "")) - 1
            if not 0 <= index < learner_count:
                raise ValueError(f"Learner {learner!r} is outside the common learner range.")
            if labels[index] is not None:
                raise ValueError(f"{learner} is assigned to more than one proposed level.")
            labels[index] = f"Level{level_no}"
    if any(label is None for label in labels):
        raise ValueError("The proposed method did not assign every learner to a level.")
    return [str(label) for label in labels]


def _validate_labels(name: str, labels: list[str], num_levels: int) -> None:
    valid = {f"Level{k}" for k in range(1, num_levels + 1)}
    bad = sorted(set(labels) - valid)
    if bad:
        raise ValueError(f"{name}: labels outside Level1..Level{num_levels}: {bad}")


def _check_direction(name: str, rank: list[int], labels: list[str]) -> None:
    """Rank 1 = best and Level7 = best, so rank and level must be negatively related."""
    rho = stats.spearmanr(np.asarray(rank, dtype=float), _level_numbers(labels)).statistic
    if np.isfinite(rho) and rho >= 0:
        raise ValueError(
            f"{name}: Spearman(rank, level) = {rho:.3f} >= 0; "
            "check ranking direction and label alignment."
        )


def _check_rank_matches_score(
    name: str, rank: list[int], score: list[float], higher_better: bool
) -> None:
    """Ranking must be a monotone function of the score (tie-method tolerant)."""
    values = np.asarray(score, dtype=float)
    if not np.isfinite(values).all():
        return  # rank-based methods (e.g. MULTIMOORASort) carry no numeric score
    expected = stats.rankdata(-values if higher_better else values, method="min")
    rho = stats.spearmanr(expected, np.asarray(rank, dtype=float)).statistic
    if not np.isfinite(rho) or rho < 1 - 1e-9:
        raise ValueError(
            f"{name}: ranking is inconsistent with its score vector "
            f"(Spearman between derived and reported ranks = {rho}). "
            "Check the ranking direction and learner index alignment."
        )


def _validate_method_outputs(methods: dict, learner_count: int, num_levels: int) -> None:
    for name in METHOD_ORDER:
        rank = methods[name]["rank"]
        label = methods[name]["label"]
        score = methods[name]["score"]
        if not (len(rank) == len(label) == len(score) == learner_count):
            raise ValueError(f"{name}: output lengths do not match the learner count ({learner_count}).")
        if min(rank) < 1 or max(rank) > learner_count:
            raise ValueError(f"{name}: ranks must lie in 1..{learner_count}.")
        _validate_labels(name, label, num_levels)
        _check_direction(name, rank, label)
        _check_rank_matches_score(name, rank, score, SCORE_HIGHER_IS_BETTER.get(name, True))


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def rank_metrics(reference, comparison, top_k: int = 5) -> dict[str, float]:
    """Keep fractional midranks. Include all ties at the kth observation."""
    ref = np.asarray(reference, dtype=float)
    cmp_ = np.asarray(comparison, dtype=float)
    if ref.shape != cmp_.shape or ref.ndim != 1 or not 1 <= top_k <= len(ref):
        raise ValueError("Invalid comparison ranks or top_k.")
    spearman = stats.spearmanr(ref, cmp_)
    kendall = stats.kendalltau(ref, cmp_)

    pair_count = 0
    reversals = 0
    for i in range(len(ref)):
        for j in range(i + 1, len(ref)):
            pair_count += 1
            if (ref[i] - ref[j]) * (cmp_[i] - cmp_[j]) < 0:
                reversals += 1

    # Rank-threshold definition: deterministic under ties (a tie at the
    # boundary may enlarge a top-k set beyond k; the Jaccard index accounts for it).
    ref_top = set(np.flatnonzero(ref <= np.sort(ref)[top_k - 1]))
    cmp_top = set(np.flatnonzero(cmp_ <= np.sort(cmp_)[top_k - 1]))
    intersection = len(ref_top & cmp_top)
    union = len(ref_top | cmp_top)

    return {
        "spearman_rho": round(float(spearman.statistic), 4),
        "spearman_p": float(spearman.pvalue),
        "kendall_tau": round(float(kendall.statistic), 4),
        "kendall_p": float(kendall.pvalue),
        "reversals": reversals,
        "pairs": pair_count,
        "pairwise_rank_reversal_rate": round(reversals / pair_count, 4),
        f"top_{top_k}_overlap": intersection,
        f"top_{top_k}_jaccard": round(intersection / union, 4),
        "mean_abs_rank_change": round(float(np.mean(np.abs(ref - cmp_))), 4),
    }


def _quadratic_weighted_kappa(
    reference: list[str], comparison: list[str], num_levels: int
) -> float:
    """Quadratic weighted kappa on the FULL ordered scale Level1..Level{num_levels}.

    Empty intermediate levels keep their distance, unlike implementations that
    build the label set from the observed labels only.
    """
    ref = _level_numbers(reference) - 1
    cmp_ = _level_numbers(comparison) - 1
    observed = np.zeros((num_levels, num_levels), dtype=float)
    for a, b in zip(ref, cmp_):
        observed[a, b] += 1.0
    observed /= observed.sum()
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0))
    grid = np.arange(num_levels)
    weights = (grid[:, None] - grid[None, :]) ** 2 / (num_levels - 1) ** 2
    denominator = float((weights * expected).sum())
    if denominator == 0.0:
        return float("nan")
    return 1.0 - float((weights * observed).sum()) / denominator


def _category_counts(labels: list[str], num_levels: int) -> dict[str, int]:
    return {
        f"Level{level}": labels.count(f"Level{level}")
        for level in range(1, num_levels + 1)
    }


def _axis_lower(frame: pd.DataFrame, floor: float = 0.0, pad: float = 0.05) -> float:
    """Lower y-limit that never hides negative bars."""
    values = frame.to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    low = min(floor, float(finite.min())) if finite.size else floor
    return low - pad


# ----------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------
def _write_figure(
    rankings: pd.DataFrame,
    rank_metrics: pd.DataFrame,
    agreement: pd.DataFrame,
    category_distribution: pd.DataFrame,
    output_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(18, 10.5))

    # Panel (a): full ranking heatmap.
    ax = axes[0, 0]
    rank_values = rankings.to_numpy(dtype=float)
    image = ax.imshow(rank_values, aspect="auto", cmap="RdYlGn_r")
    ax.set_title("(a) Learner ranks under the common input protocol")
    ax.set_xticks(range(rankings.shape[1]), rankings.columns)
    ax.set_yticks(range(rankings.shape[0]), rankings.index)
    ax.set_xlabel("Method")
    ax.set_ylabel("Learner")
    for row in range(rank_values.shape[0]):
        for column in range(rank_values.shape[1]):
            ax.text(column, row, int(rank_values[row, column]), ha="center", va="center", fontsize=6)
    fig.colorbar(image, ax=ax, label="Rank")

    # Panel (b): rank correlation against P0.
    ax = axes[0, 1]
    x = np.arange(len(rank_metrics))
    width = 0.36
    ax.bar(x - width / 2, rank_metrics["spearman_rho"], width, label="Spearman ρ")
    ax.bar(x + width / 2, rank_metrics["kendall_tau"], width, label="Kendall τ")
    ax.set_xticks(x, rank_metrics["method"])
    ax.set_ylim(_axis_lower(rank_metrics[["spearman_rho", "kendall_tau"]]), 1.05)
    ax.set_ylabel("Rank correlation with P0")
    ax.set_title("(b) Rank agreement")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    # Panel (c): aligned classification agreement.
    ax = axes[1, 0]
    agreement_columns = ["exact_agreement", "quadratic_weighted_kappa", "cohens_kappa"]
    x = np.arange(len(agreement))
    width = 0.28
    ax.bar(x - width, agreement["exact_agreement"], width, label="Exact agreement")
    ax.bar(x, agreement["quadratic_weighted_kappa"], width, label="Quadratic weighted κ")
    ax.bar(x + width, agreement["cohens_kappa"], width, label="Cohen κ")
    ax.set_xticks(x, agreement["method"])
    ax.set_ylim(_axis_lower(agreement[agreement_columns]), 1.05)
    ax.set_ylabel("Agreement with P0")
    ax.set_title("(c) Aligned seven-level classification agreement")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    # Panel (d): category distribution.
    ax = axes[1, 1]
    distribution = category_distribution.set_index("method")
    image = ax.imshow(distribution.to_numpy(), aspect="auto", cmap="YlGnBu")
    ax.set_title("(d) Category distributions after semantic alignment")
    ax.set_xticks(range(distribution.shape[1]), distribution.columns, rotation=30)
    ax.set_yticks(range(distribution.shape[0]), distribution.index)
    for row in range(distribution.shape[0]):
        for column in range(distribution.shape[1]):
            ax.text(column, row, int(distribution.iloc[row, column]), ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=ax, label="Learner count")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    fig.savefig(output_path.with_suffix(".svg"))
    plt.close(fig)


# ----------------------------------------------------------------------
# Main comparison
# ----------------------------------------------------------------------
def calculate_sorting_tables(top_k: int = 5) -> dict[str, object]:
    """Compute the common-input comparison in memory, without exporting files."""
    # Common inputs
    # ------------------------------------------------------------------
    linguistic_terms = config.LINGUISTIC_TERM_SET
    weights = np.asarray(config.COMPREHENSIVE_WEIGHTS, dtype=float)
    num_levels = config.NUM_CLASSIFICATION_LEVELS
    theta = config.LOSS_ATTENUATION_FACTOR
    ns_matrix = np.asarray(
        transform_to_numerical_matrix(RAW_DECISION_MATRIX, linguistic_terms),
        dtype=float,
    )
    learner_names = [f"Stud{i + 1}" for i in range(ns_matrix.shape[0])]
    criterion_types = [MULTIMOORA_BENEFIT] * ns_matrix.shape[1]

    if weights.shape != (ns_matrix.shape[1],) or not np.isclose(weights.sum(), 1.0):
        raise ValueError("Weights must match the criteria count and sum to 1.")
    if ns_matrix.min() < 0 or ns_matrix.max() > 6:
        raise ValueError("The NS matrix lies outside the 0–6 scale.")
    zero_entries = int((ns_matrix == 0).sum())
    if zero_entries:
        warnings.warn(
            f"The NS matrix contains {zero_entries} zero entries; multiplicative "
            "aggregation forms may collapse to zero for the affected learners.",
            stacklevel=2,
        )

    # Six limiting profiles define seven common levels on the 0–6 NS scale.
    profile_levels = np.linspace(5.5, 0.5, num_levels - 1)
    profile_limits = np.tile(profile_levels[:, None], (1, ns_matrix.shape[1]))

    common_inputs = pd.DataFrame([
        ("Input matrix", "2-tuple linguistic matrix converted once to the common NS matrix"),
        ("Learners", len(learner_names)),
        ("Criteria", ns_matrix.shape[1]),
        ("Criterion types", "All benefit (max)"),
        ("Criteria weights", str(tuple(round(float(v), 4) for v in weights))),
        ("Weight source", "BWM comprehensive weights used by all methods"),
        ("TODIM loss attenuation coefficient", theta),
        ("Number of ordered levels", num_levels),
        ("Common limiting profiles", str(tuple(round(float(v), 4) for v in profile_levels))),
        ("Profile use", "TODIMSort and MULTIMOORASort; TOPSISort-L uses non-profile rules"),
        ("Category boundaries",
         "Level count is common; P0 uses the framework's own classification rule, "
         "TODIMSort/MULTIMOORASort use the common limiting profiles"),
        ("Zero entries in NS matrix", zero_entries),
        ("TOPSISort-L implementation", "Crisp numerical implementation of the three non-profile rules"),
    ], columns=["item", "value"])

    # ------------------------------------------------------------------
    # Proposed method
    # ------------------------------------------------------------------
    proposed = run_framework()
    proposed_rank = list(map(int, proposed.borda_rankings))
    proposed_label = _proposed_labels(proposed, len(learner_names), num_levels)

    # ------------------------------------------------------------------
    # TODIMSort with common matrix, weights, theta, and profiles
    # ------------------------------------------------------------------
    todimsort = TODIMSort(
        criteria_weights=weights.tolist(),
        theta=float(theta),
        profile_type="limiting",
        criterion_types=[TODIM_BENEFIT] * ns_matrix.shape[1],
    )
    todim_result = todimsort.sort_alternatives(ns_matrix, profile_limits)
    todim_rank = list(map(int, todim_result["ranking"]))
    # TODIMSort category 1 is best, so reverse it to Level1(worst)...Level7(best).
    todim_label = [
        f"Level{num_levels + 1 - int(category)}"
        for category in todim_result["assignments"]
    ]

    # ------------------------------------------------------------------
    # Weighted MULTIMOORASort with common matrix, weights, and profiles
    # ------------------------------------------------------------------
    multimoora_sort = MultimooraSort(
        decision_matrix=ns_matrix,
        criteria_types=criterion_types,
        profile_limits=profile_limits,
        criteria_weights=weights.tolist(),
        alternative_names=learner_names,
    )
    multimoora_result = multimoora_sort.run_multimoora_sort()
    total_object_rank = np.asarray(multimoora_result["franking_total"], dtype=float)
    multimoora_rank = [
        int(rank) for rank in stats.rankdata(total_object_rank, method="min")
    ]
    # In this implementation, larger category numbers denote better categories.
    multimoora_label = [
        f"Level{int(category)}" for category in multimoora_result["class"]
    ]

    # ------------------------------------------------------------------
    # TOPSISort-L common implementation
    # ------------------------------------------------------------------
    topsis_results = run_topsis_sort_l_common(
        ns_matrix,
        weights=weights,
        num_levels=num_levels,
        criterion_types=criterion_types,
    )

    methods = {
        "P0": {
            "rank": proposed_rank,
            "label": proposed_label,
            "score": list(map(float, proposed.borda_values)),
        },
        "TOD": {
            "rank": todim_rank,
            "label": todim_label,
            "score": list(map(float, todim_result["alternative_dominances"])),
        },
        "MUL": {
            "rank": multimoora_rank,
            # MULTIMOORA Sort is rank-based and does not produce a cardinal
            # score; the final dominance rank is stored instead (lower is better).
            "score": list(map(float, multimoora_rank)),
            "label": multimoora_label,
        },
        "TOP-C": {
            "rank": list(map(int, topsis_results["TOP-C"].rankings)),
            "label": list(topsis_results["TOP-C"].labels),
            "score": list(map(float, topsis_results["TOP-C"].statistic)),
        },
        "TOP-DP": {
            "rank": list(map(int, topsis_results["TOP-DP"].rankings)),
            "label": list(topsis_results["TOP-DP"].labels),
            "score": list(map(float, topsis_results["TOP-DP"].statistic)),
        },
        "TOP-DN": {
            "rank": list(map(int, topsis_results["TOP-DN"].rankings)),
            "label": list(topsis_results["TOP-DN"].labels),
            "score": list(map(float, topsis_results["TOP-DN"].statistic)),
        },
    }

    # Fail loudly on convention errors before any metric is computed.
    _validate_method_outputs(methods, len(learner_names), num_levels)

    ranking_table = pd.DataFrame(
        {name: methods[name]["rank"] for name in METHOD_ORDER},
        index=learner_names,
    )
    classification_table = pd.DataFrame(
        {name: methods[name]["label"] for name in METHOD_ORDER},
        index=learner_names,
    )
    score_table = pd.DataFrame(
        {name: methods[name]["score"] for name in METHOD_ORDER},
        index=learner_names,
    )

    # ------------------------------------------------------------------
    # Independent outcome measures
    # ------------------------------------------------------------------
    metric_rows = []
    agreement_rows = []
    distribution_rows = []
    for name in METHOD_ORDER:
        if name == "P0":
            continue
        rank_row = {"method": name}
        rank_row.update(rank_metrics(proposed_rank, methods[name]["rank"], top_k=top_k))
        metric_rows.append(rank_row)

        agreement_row = {"method": name}
        agreement_row.update(classification_agreement_metrics(proposed_label, methods[name]["label"]))
        # Independent full-scale QWK: empty intermediate levels keep their distance.
        qwk_full = _quadratic_weighted_kappa(proposed_label, methods[name]["label"], num_levels)
        agreement_row["qwk_full_scale"] = round(qwk_full, 4) if np.isfinite(qwk_full) else np.nan
        reported_qwk = agreement_row.get("quadratic_weighted_kappa")
        if (
            reported_qwk is not None
            and np.isfinite(qwk_full)
            and np.isfinite(float(reported_qwk))
            and abs(float(reported_qwk) - qwk_full) > 1e-3
        ):
            warnings.warn(
                f"{name}: quadratic_weighted_kappa from classification_agreement_metrics "
                f"({float(reported_qwk):.4f}) differs from the full-scale value ({qwk_full:.4f}); "
                "the label set used there may be built from observed levels only.",
                stacklevel=2,
            )
        agreement_rows.append(agreement_row)

        distribution_row = {"method": name}
        distribution_row.update(_category_counts(methods[name]["label"], num_levels))
        distribution_rows.append(distribution_row)

    proposed_distribution = {"method": "P0"}
    proposed_distribution.update(_category_counts(proposed_label, num_levels))
    distribution_rows.insert(0, proposed_distribution)

    rank_metric_table = pd.DataFrame(metric_rows).set_index("method")
    agreement_table = pd.DataFrame(agreement_rows).set_index("method")
    category_distribution = pd.DataFrame(distribution_rows)

    implementation_notes = pd.DataFrame([
        ("TOD", f"TODIMSort uses common NS inputs, common BWM weights, theta={theta}, and common limiting profiles."),
        ("MUL", "MULTIMOORASort uses weighted RS, weighted reference-point distance, and weighted multiplicative aggregation. Its score column in unified_scores / method_scores holds the dominance-based final rank (lower is better), not a cardinal score."),
        ("TOP-C", "TOPSISort-L closeness-index non-profile rule; larger values are better."),
        ("TOP-DP", "TOPSISort-L positive-ideal-distance non-profile rule; smaller values are better and labels are reversed."),
        ("TOP-DN", "TOPSISort-L negative-ideal-distance non-profile rule; larger values are better."),
        ("Alignment", "All category labels are aligned so Level1 is the lowest and Level7 is the highest category."),
        ("Categories", "The number of levels is common; category boundaries are method-specific (see common_inputs)."),
        ("Top-k", f"Top-{top_k} sets include all ties at the kth observation."),
        ("qwk_full_scale", "Quadratic weighted kappa computed on the full Level1..Level7 scale, including empty levels."),
        ("Validation", "Label range, rank/level direction, and rank/score consistency are checked before metrics are computed."),
    ], columns=["method", "implementation_note"])

    return {
        "common_inputs": common_inputs,
        "rankings": ranking_table,
        "classifications": classification_table,
        "scores": score_table,
        "rank_metrics": rank_metric_table,
        "classification_agreement": agreement_table,
        "category_distribution": category_distribution,
        "implementation_notes": implementation_notes,
        "multimoora": multimoora_result,
        "ns_matrix": ns_matrix,
        "dominance_matrix": np.asarray(proposed.dominance_matrix),
    }


def run_unified_sorting_comparison(
    output_dir: Path | None = None,
    top_k: int = 5,
    update_comparison_outputs: bool = True,
) -> dict[str, object]:
    output_dir = Path(output_dir or PROJECT_ROOT / "results" / "sorting_comparison_unified")
    output_dir.mkdir(parents=True, exist_ok=True)

    result = calculate_sorting_tables(top_k)
    common_inputs = result["common_inputs"]
    ranking_table = result["rankings"]
    classification_table = result["classifications"]
    score_table = result["scores"]
    rank_metric_table = result["rank_metrics"]
    agreement_table = result["classification_agreement"]
    category_distribution = result["category_distribution"]
    implementation_notes = result["implementation_notes"]

    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    common_inputs.to_csv(output_dir / f"common_inputs_{timestamp}.csv", index=False)
    ranking_table.to_csv(output_dir / f"unified_rankings_{timestamp}.csv")
    classification_table.to_csv(output_dir / f"unified_classifications_{timestamp}.csv")
    score_table.to_csv(output_dir / f"unified_scores_{timestamp}.csv")
    rank_metric_table.to_csv(output_dir / f"rank_metrics_vs_P0_{timestamp}.csv")
    agreement_table.to_csv(output_dir / f"classification_agreement_vs_P0_{timestamp}.csv")
    category_distribution.to_csv(output_dir / f"category_distributions_{timestamp}.csv", index=False)

    excel_path = output_dir / f"unified_method_comparison_{timestamp}.xlsx"
    with pd.ExcelWriter(excel_path) as writer:
        common_inputs.to_excel(writer, sheet_name="common_inputs", index=False)
        ranking_table.to_excel(writer, sheet_name="rankings")
        classification_table.to_excel(writer, sheet_name="classifications")
        score_table.to_excel(writer, sheet_name="method_scores")
        rank_metric_table.to_excel(writer, sheet_name="rank_metrics_vs_P0")
        agreement_table.to_excel(writer, sheet_name="classification_agreement")
        category_distribution.to_excel(writer, sheet_name="category_distribution", index=False)
        implementation_notes.to_excel(writer, sheet_name="implementation_notes", index=False)

    figure_path = output_dir / f"unified_method_comparison_{timestamp}.png"
    _write_figure(ranking_table, rank_metric_table.reset_index(), agreement_table.reset_index(), category_distribution, figure_path)

    # Keep legacy outputs for traceability, then update the canonical comparison files.
    if update_comparison_outputs:
        canonical_xlsx = COMPARISON_DIR / "method_comparison_results.xlsx"
        legacy_xlsx = COMPARISON_DIR / "method_comparison_results_legacy.xlsx"
        if canonical_xlsx.exists() and not legacy_xlsx.exists():
            shutil.copy2(canonical_xlsx, legacy_xlsx)
        shutil.copy2(excel_path, canonical_xlsx)

        canonical_png = COMPARISON_DIR / "method_ranking_comparison.png"
        legacy_png = COMPARISON_DIR / "method_ranking_comparison_legacy.png"
        if canonical_png.exists() and not legacy_png.exists():
            shutil.copy2(canonical_png, legacy_png)
        shutil.copy2(figure_path, canonical_png)

        canonical_svg = canonical_png.with_suffix(".svg")
        legacy_svg = COMPARISON_DIR / "method_ranking_comparison_legacy.svg"
        if canonical_svg.exists() and not legacy_svg.exists():
            shutil.copy2(canonical_svg, legacy_svg)
        shutil.copy2(figure_path.with_suffix(".svg"), canonical_svg)

    result.update(excel_path=excel_path, figure_path=figure_path, output_dir=output_dir)
    return result


if __name__ == "__main__":
    result = run_unified_sorting_comparison()
    print("\n=== Common input protocol ===")
    print(result["common_inputs"].to_string(index=False))
    print("\n=== Rankings ===")
    print(result["rankings"].to_string())
    print("\n=== Rank metrics vs. P0 ===")
    print(result["rank_metrics"].to_string())
    print("\n=== Aligned classification agreement vs. P0 ===")
    print(result["classification_agreement"].to_string())
    print("\n=== Category distributions ===")
    print(result["category_distribution"].to_string(index=False))
    print(f"\nExcel: {result['excel_path']}")
    print(f"Figure: {result['figure_path']}")
