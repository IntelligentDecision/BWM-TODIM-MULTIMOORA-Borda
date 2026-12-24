"""Section 6.2 figures and source tables, calculated together in one run."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from itertools import combinations
import hashlib
import io
import json
from pathlib import Path
import runpy
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from run_unified_sorting_comparison import (
    PROJECT_ROOT, calculate_sorting_tables, rank_metrics,
)
from todim_multimoora import config, run_aggregation_comparison
from todim_multimoora.metrics import classification_agreement_metrics

EXAMPLE = Path(__file__).with_name("compara_TOPSIS_Sort.py")
PROTOCOLS = {
    "script": "TOP: standalone dominance matrix, column min-max, three-decimal stages",
    "same_input": "TOP: numerical assessments, column min-max, three-decimal stages",
    "unified": "TOP: numerical assessments, column vector normalization, full precision",
}
RULES = ("TOP-C", "TOP-DP", "TOP-DN")
PAIR_ORDER = ("MUL", "TOD", "TOP-C", "P0")


def example_rules(index, levels, numerical=None, example=EXAMPLE):
    """Use the supplied file unchanged, including its normalized benchmark input.

    Its top-level example only prints. Call its public calculation functions
    for structured values so no printed lists need to be parsed for plotting.
    """
    with redirect_stdout(io.StringIO()):
        api = runpy.run_path(str(example))
        w = np.asarray(api["w"], dtype=float)
        if numerical is None:
            matrix = np.asarray(api["dm"], dtype=float)
            normalized = api["ndm"]
        else:
            matrix = np.asarray(numerical, dtype=float)
            normalized = api["data_prepare"](matrix, [])
        if matrix.shape != (len(index), len(w)) or not np.isfinite(normalized).all():
            raise ValueError("Check the standalone learner order, criteria and column ranges.")
        if not np.allclose(w, config.COMPREHENSIVE_WEIGHTS):
            warnings.warn("TOP weights differ from the framework. See weights.csv.", stacklevel=2)
        weighted = api["weighted_dm"](normalized, w)
        positive, negative = api["Determination_ideal_solutions"](weighted)
        dp, dn = api["Distance_to_ideal_solutions"](weighted, positive, negative)
        c = api["calculate_closeness_index"](dp, dn)
        cut_c = sorted(api["classfy_rule01"](levels)) + [1.0]
        cut_p, upper_p = api["classfy_rule02"](positive, negative, levels)
        cut_n, upper_n = api["classfy_rule03"](positive, negative, levels)
    values = pd.DataFrame(dict(zip(RULES, (c, dp, dn))), index=index)
    bounds = pd.DataFrame(dict(zip(RULES, (
        cut_c, sorted(cut_p) + [upper_p], sorted(cut_n) + [upper_n],
    ))), index=range(1, levels + 1))
    raw = pd.DataFrame(index=index)
    for key in RULES:
        groups = api["classify_sate"](values[key].tolist(), bounds[key].tolist())
        labels = [(person, int(group[1:])) for group, rows in groups.items() for person, _ in rows]
        if len(labels) != len(index) or set(dict(labels)) != set(index):
            raise ValueError(f"{key}: missing or duplicate learner assignment.")
        raw[key] = pd.Series(dict(labels))
    return matrix, w, normalized, values, bounds, raw


def pair_table(ranks):
    rows = []
    for a, b in combinations(PAIR_ORDER, 2):
        row = rank_metrics(ranks[a], ranks[b])
        # Use counts to avoid rounding the rate twice before display.
        rows.append(dict(A=a, B=b, rho=row["spearman_rho"], tau_b=row["kendall_tau"],
                         reversals=row["reversals"], pairs=row["pairs"],
                         percent=100 * row["reversals"] / row["pairs"],
                         overlap=row["top_5_overlap"], J5=row["top_5_jaccard"]))
    return pd.DataFrame(rows).set_index(["A", "B"])


def calculate(protocol="script", *, example=EXAMPLE):
    """Select one TOP protocol and recalculate all dependent metrics."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"Unknown protocol {protocol}")
    common = calculate_sorting_tables()
    scores = common["scores"].copy()
    ranks = common["rankings"].copy()
    levels = common["classifications"].apply(lambda col: col.str[5:].astype(int))
    ids = scores.index
    num_levels = config.NUM_CLASSIFICATION_LEVELS
    numerical = common["ns_matrix"]
    weights = np.asarray(config.COMPREHENSIVE_WEIGHTS)
    columns = [f"C{i+1}" for i in range(len(weights))]
    data = {"scores": scores, "ranks": ranks, "levels": levels}
    if protocol == "unified":
        matrix, w = numerical, weights
        lengths = np.linalg.norm(matrix, axis=0)
        normalized = matrix / np.where(lengths == 0, 1.0, lengths)
    else:
        matrix, w, normalized, values, bounds, raw = example_rules(
            ids, num_levels, numerical if protocol == "same_input" else None, example
        )
        if protocol == "script":
            # The example stores Table 12 to three decimal places. Guard against
            # silently plotting a stale case when the framework inputs change.
            if not np.allclose(matrix, common["dominance_matrix"], rtol=0, atol=.001):
                warnings.warn(
                    "Standalone TOP input differs from the current dominance matrix. "
                    "Check learner order and the case data, or use --protocol same_input.",
                    stacklevel=2,
                )
            data["framework_dominance"] = pd.DataFrame(
                common["dominance_matrix"], index=ids, columns=columns
            )
        data["raw_groups"] = raw
        data["thresholds"] = bounds
        for col in RULES:
            scores[col] = values[col]
            ranks[col] = values[col].rank(method="average", ascending=col == "TOP-DP")
            # A smaller distance to the positive ideal is better.
            levels[col] = num_levels + 1 - raw[col] if col == "TOP-DP" else raw[col]
    data["weights"] = pd.DataFrame([weights, w], index=["framework", "TOP"], columns=columns)
    data["TOP_input"] = pd.DataFrame(matrix, index=ids, columns=columns)
    data["Table20"] = pd.DataFrame(normalized, index=ids, columns=columns)
    data["Table21"] = pd.DataFrame(numerical, index=ids, columns=columns)
    data["distribution"] = levels.apply(
        lambda col: col.value_counts().reindex(range(1, num_levels + 1), fill_value=0)
    ).T
    data["pairs"] = pair_table(ranks)
    label_text = "Level" + levels.astype(str)
    data["vs_P0"] = pd.DataFrame({
        key: {**rank_metrics(ranks.P0, ranks[key]),
              **classification_agreement_metrics(label_text.P0, label_text[key])}
        for key in ranks if key != "P0"
    }).T

    mul = common["multimoora"]
    components = pd.DataFrame(index=ids)
    for label, source, sign in (("RS", "rs", -1), ("RP", "refs", 1), ("FMF", "ms", -1)):
        components[label] = rankdata(sign * np.asarray(mul[source]), method="min")
    components["Final"] = ranks.MUL
    data["MUL_components"] = components

    agg = run_aggregation_comparison(save_outputs=False)
    if not agg.rankings.P0.equals(ranks.P0) or not agg.classification_labels.P0.equals(label_text.P0):
        raise ValueError("P0 differs between the sorting and aggregation calculations.")
    data["aggregation_ranks"] = agg.rankings
    data["aggregation_scores"] = agg.scores
    data["aggregation_levels"] = agg.classification_labels
    data["fixed_levels"] = agg.fixed_labels
    data["aggregation_metrics"] = agg.metrics

    for key, frame in data.items():
        if not frame.index.is_unique or frame.isna().any().any():
            raise ValueError(f"Incomplete or duplicate data in {key}")
    if not levels.isin(range(1, num_levels + 1)).all().all():
        raise ValueError("Out-of-range classification.")
    return data


def export(protocol, root):
    """Rebuild the whole protocol together so adjacent figures agree."""
    from paper_plots import save_figures

    tables = calculate(protocol)
    folder = Path(root) / protocol
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(folder / f"{name}.csv", encoding="utf-8-sig")
    save_figures(tables, folder)
    manifest = {
        "protocol": protocol,
        "TOP": PROTOCOLS[protocol],
        "standalone_sha256": (
            hashlib.sha256(EXAMPLE.read_bytes()).hexdigest() if protocol != "unified" else None
        ),
        "theta": config.LOSS_ATTENUATION_FACTOR,
        "levels": config.NUM_CLASSIFICATION_LEVELS,
        "learners": len(tables["scores"]),
        "figures": {
            "Fig08": ["scores"], "Fig09": ["levels", "distribution"],
            "Fig10": ["ranks", "scores", "levels"], "Fig11": ["MUL_components"],
            "Fig12": ["ranks", "pairs"], "Fig13": ["aggregation_ranks", "aggregation_metrics"],
        },
    }
    (folder / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return folder


def main(figure=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=PROTOCOLS, default="script")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results" / "comparison_figures")
    args = parser.parse_args()
    folder = export(args.protocol, args.output)
    print(PROTOCOLS[args.protocol])
    print(f"Figures 8-13 and source data: {folder}")
    if figure is not None:
        print(folder / f"Fig{figure:02d}.png")


if __name__ == "__main__":
    main()
