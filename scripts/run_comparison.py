#!/usr/bin/env python3
"""Rebuild the manuscript benchmark comparison and Figures 8 and 12.

Canonical protocol: unweighted MULTIMOORA Sort, TODIMSort with the reported
BWM weights, standalone TOPSISort-L closeness ranking, and BTMB-Sort.  This is
intentionally *not* the abandoned common-input exploratory protocol.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from todim_multimoora import config, run_framework
from todim_multimoora.comparison import compare_methods
from todim_multimoora.plotting import comparison_matrices, distance_closeness


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=config.MANUSCRIPT_COMPARISON_DIR)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    main_result = run_framework()
    comparison = compare_methods(main_result)
    comparison.rankings.to_csv(args.output_dir / "benchmark_rankings.csv", encoding="utf-8-sig")
    comparison.pairwise.to_csv(args.output_dir / "pairwise_metrics.csv", index=False, encoding="utf-8-sig")
    comparison.top_category_counts.to_csv(args.output_dir / "topsis_category_counts.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(args.output_dir / "benchmark_matrices.xlsx") as writer:
        for name, frame in comparison.matrices.items():
            frame.to_excel(writer, sheet_name=name)
    if not args.no_figures:
        figures = args.output_dir / "figures"
        distance_closeness(comparison, main_result, figures / "Fig08_distance_closeness.png")
        comparison_matrices(comparison, figures / "Fig12_method_comparison.png")
    print("=== Benchmark rank vectors (1 = best) ===")
    print(comparison.rankings.to_string())
    print("\n=== Pairwise metrics ===")
    print(comparison.pairwise.round(4).to_string(index=False))
    print("\n=== Occupied TOPSISort-L categories ===")
    print(comparison.top_category_counts[["method", "occupied_categories", "nonempty_categories"]].to_string(index=False))
    print(f"\nResults written to: {args.output_dir}")


if __name__ == "__main__":
    main()
