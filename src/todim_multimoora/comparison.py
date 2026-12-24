"""Manuscript benchmark comparison (Table in Sec. 6.2(3), Figures 8, 9, 10, 11, 12).

Protocol used by the final manuscript
-------------------------------------
* **Our (P0)** -- the proposed BTMB pipeline on the study data.
* **MUL** -- the original *unweighted* MULTIMOORA Sort implementation.  Its
  ranking is the order returned by ``get_results_dataframe``; ties in its
  integer final scores are displayed as competition ranks, whereas the
  manuscript comparison resolves the displayed order by the implementation's
  own ordering.  That ordering is converted to the ordinary 1..20 ranks below.
* **TOD** -- TODIMSort on the numerical assessment matrix with the reported
  four-decimal BWM weights and theta = 2.
* **TOP** -- the standalone TOPSISort-L closeness ranking on its supplied
  dominance input.  The two equal closeness scores receive average ranks (4.5).

The common-input experiments in the earlier working tree are deliberately not
used as the manuscript's canonical comparison: they answer a different
methodological question and yield different numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from . import config
from .data import RAW_DECISION_MATRIX
from .linguistic import transform_to_numerical_matrix
from .pipeline import EvaluationResult, run_framework
from .benchmarks.multimoorasort import MultimooraSort
from .benchmarks.todimsort import TODIMSort
from .benchmarks.topsisort_l import run_standalone as run_topsisort_l

METHOD_ORDER = ("MUL", "TOD", "TOP", "Our")
PAIR_ORDER = ("MUL", "TOD", "TOP", "Our")


@dataclass
class ManuscriptComparison:
    """All values needed for the comparative paragraph and replacing Fig. 12."""

    rankings: pd.DataFrame
    pairwise: pd.DataFrame
    matrices: dict[str, pd.DataFrame]
    top_category_counts: pd.DataFrame
    top_category_members: dict[str, list[str]]
    top_distances: pd.DataFrame | None = None


def _learner_names(n: int = 20) -> list[str]:
    return [f"Stud{i}" for i in range(1, n + 1)]


def benchmark_multimoora_unweighted(
    numerical_matrix: np.ndarray | None = None,
) -> pd.DataFrame:
    """Return the original unweighted MULTIMOORA Sort result (Fig. 11 / MUL).

    The benchmark's raw ``FR`` column contains competition ranks and therefore
    ties.  The comparison in the manuscript uses the ordered rows returned by
    this very implementation, so we expose that order as ``Rank`` and keep the
    raw competition ranks in ``FR`` for auditability.
    """
    x = (
        np.asarray(transform_to_numerical_matrix(RAW_DECISION_MATRIX, config.LINGUISTIC_TERM_SET))
        if numerical_matrix is None
        else np.asarray(numerical_matrix, dtype=float)
    )
    # The profile grid used by the supplied benchmark example (six profiles).
    profiles = np.array([[v] * x.shape[1] for v in (0.90, 0.75, 0.60, 0.45, 0.30, 0.15)])
    names = _learner_names(len(x))
    model = MultimooraSort(
        decision_matrix=x,
        criteria_types=["max"] * x.shape[1],
        profile_limits=profiles,
        criteria_weights=None,  # original unweighted specification
        alternative_names=names,
    )
    model.run_multimoora_sort()
    table = model.get_results_dataframe().reset_index(drop=True)
    table["Rank"] = np.arange(1, len(table) + 1, dtype=float)
    order = table.set_index("Alt")["Rank"].to_dict()
    table = table.copy()
    table["Learner"] = table["Alt"]
    table["Rank"] = table["Learner"].map(order).astype(float)
    table = table.set_index("Learner")
    return table


def benchmark_todimsort(
    numerical_matrix: np.ndarray | None = None,
    weights: Sequence[float] | None = None,
    theta: float = config.LOSS_ATTENUATION_FACTOR,
) -> pd.DataFrame:
    """Return TODIMSort's ranking, dominance score and assigned class."""
    x = (
        np.asarray(transform_to_numerical_matrix(RAW_DECISION_MATRIX, config.LINGUISTIC_TERM_SET))
        if numerical_matrix is None
        else np.asarray(numerical_matrix, dtype=float)
    )
    weights = list(config.COMPREHENSIVE_WEIGHTS if weights is None else weights)
    # Limiting profiles of the supplied TODIMSort example (seven profiles).
    profiles = np.array([[v] * x.shape[1] for v in (0.90, 0.75, 0.60, 0.45, 0.30, 0.15, 0.0)])
    model = TODIMSort(criteria_weights=weights, theta=theta, profile_type="limiting")
    result = model.sort_alternatives(x, profiles)
    return pd.DataFrame(
        {
            "Learner": _learner_names(len(x)),
            "Dominance": np.asarray(result["alternative_dominances"], dtype=float),
            "Rank": np.asarray(result["ranking"], dtype=float),
            "Class": np.asarray(result["assignments"], dtype=int),
        }
    ).set_index("Learner")


def benchmark_topsisort(weights: Sequence[float] | None = None) -> dict[str, object]:
    """Return the standalone TOPSISort-L quantities used in Figs. 8-9."""
    return run_topsisort_l(weights=config.COMPREHENSIVE_WEIGHTS if weights is None else weights)


def _jaccard_at(ranks_a: np.ndarray, ranks_b: np.ndarray, k: int) -> float:
    """Jaccard overlap of the best-k sets; ties are kept on both sides."""
    a = set(np.flatnonzero(ranks_a <= k))
    b = set(np.flatnonzero(ranks_b <= k))
    return len(a & b) / len(a | b) if a | b else 1.0


def pairwise_metrics(a: Sequence[float], b: Sequence[float]) -> dict[str, float | int]:
    """Spearman, Kendall tau-b, strict pairwise reversals and Top-k overlaps."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    n = len(x)
    if n != len(y):
        raise ValueError("rank vectors must have equal length")
    rho = float(stats.spearmanr(x, y).statistic)
    tau = float(stats.kendalltau(x, y, variant="b").statistic)
    sx = np.sign(x[:, None] - x[None, :])
    sy = np.sign(y[:, None] - y[None, :])
    reversals = int(np.triu((sx * sy) < 0, k=1).sum())
    total_pairs = n * (n - 1) // 2
    diff = np.abs(x - y)
    return {
        "spearman_rho": rho,
        "kendall_tau_b": tau,
        "reversals": reversals,
        "pairs": total_pairs,
        "reversal_percent": reversals / total_pairs * 100.0,
        "mean_abs_rank_change": float(diff.mean()),
        "max_abs_rank_change": int(diff.max()),
        "top1_jaccard": _jaccard_at(x, y, 1),
        "top3_jaccard": _jaccard_at(x, y, 3),
        "top5_jaccard": _jaccard_at(x, y, 5),
    }


def _matrix_from_pairs(pairwise: pd.DataFrame, column: str) -> pd.DataFrame:
    diagonal = 0.0 if column == "reversal_percent" else 1.0
    mat = pd.DataFrame(np.eye(len(PAIR_ORDER)) * diagonal, index=PAIR_ORDER, columns=PAIR_ORDER)
    for row in pairwise.itertuples(index=False):
        a, b = row.method_a, row.method_b
        mat.loc[a, b] = mat.loc[b, a] = getattr(row, column)
    return mat


def _topsis_categories(groups: dict[str, dict[str, list[tuple[str, float]]]]) -> tuple[pd.DataFrame, dict[str, list[str]], dict[str, list[str]]]:
    """Summarise the TOPSISort-L rules; keep raw S-labels and occupied sets."""
    rows: list[dict[str, object]] = []
    members: dict[str, list[str]] = {}
    for key, name in (("closeness", "TOP-Closeness"), ("dtpis", "TOP-DTPIS"), ("dtnis", "TOP-DTNIS")):
        raw = groups[key]
        nonempty = {label: [person for person, _ in entries] for label, entries in raw.items() if entries}
        rows.append(
            {
                "method": name,
                "occupied_categories": len(nonempty),
                "nonempty_categories": ", ".join(nonempty.keys()),
                "members": "; ".join(f"{lab}: {', '.join(v)}" for lab, v in nonempty.items()),
            }
        )
        members[name] = nonempty
    return pd.DataFrame(rows), members, {k: [x for x in raw] for k, raw in groups.items()}


def compare_methods(result: EvaluationResult | None = None) -> ManuscriptComparison:
    """Compute the corrected cross-method comparison for the manuscript."""
    main = run_framework() if result is None else result
    names = _learner_names(len(main.borda_values))
    mul = benchmark_multimoora_unweighted()
    tod = benchmark_todimsort()
    top = benchmark_topsisort()
    closeness = np.asarray(top["closeness"], dtype=float)
    top_ranks = stats.rankdata(-closeness, method="average")  # ties Stud9/Stud13 -> 4.5
    rankings = pd.DataFrame(
        {
            "MUL": mul["Rank"].reindex(names).to_numpy(dtype=float),
            "TOD": tod["Rank"].reindex(names).to_numpy(dtype=float),
            "TOP": top_ranks,
            "Our": np.asarray(main.borda_rankings, dtype=float),
        },
        index=names,
    )

    rows: list[dict[str, object]] = []
    for a, b in combinations(PAIR_ORDER, 2):
        row: dict[str, object] = {"method_a": a, "method_b": b}
        row.update(pairwise_metrics(rankings[a], rankings[b]))
        rows.append(row)
    pairwise = pd.DataFrame(rows)
    matrices = {
        "spearman": _matrix_from_pairs(pairwise, "spearman_rho"),
        "kendall": _matrix_from_pairs(pairwise, "kendall_tau_b"),
        "reversal": _matrix_from_pairs(pairwise, "reversal_percent"),
        "top5": _matrix_from_pairs(pairwise, "top5_jaccard"),
    }

    top_tables = _topsis_categories(top["groups"])[0]
    # Include the proposed method's occupied categories (7) for the narrative.
    occupied = sum(1 for items in main.classification.values() if items)
    proposed_row = pd.DataFrame([{
        "method": "BTMB-Sort (P0)",
        "occupied_categories": occupied,
        "nonempty_categories": ", ".join(k for k, v in main.classification.items() if v),
        "members": "; ".join(f"{k}: {', '.join(name for name, _ in v)}" for k, v in main.classification.items() if v),
    }])
    category_counts = pd.concat([proposed_row, top_tables], ignore_index=True)

    distances = pd.DataFrame(
        {
            "Learner": names,
            "PositiveIdealDistance": np.asarray(top["dp"], dtype=float),
            "NegativeIdealDistance": np.asarray(top["dn"], dtype=float),
            "Closeness": closeness,
            "Rank_TOP": top_ranks,
        }
    ).set_index("Learner")
    return ManuscriptComparison(
        rankings=rankings,
        pairwise=pairwise,
        matrices=matrices,
        top_category_counts=category_counts,
        top_category_members={r.method: r.members for r in top_tables.itertuples(index=False)},
        top_distances=distances,
    )
