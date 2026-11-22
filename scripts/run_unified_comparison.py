#!/usr/bin/env python3
"""Run the unified sorting-method comparison.

Compares the proposed BWM-TODIM-MULTIMOORA-Borda framework (P0) with
TODIMSort, weighted MULTIMOORASort and the three non-profile TOPSISort-L
rules on the common-input protocol described in
``analysis/comparison/UNIFIED_COMPARISON.md``.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (PROJECT_ROOT / "src", PROJECT_ROOT / "analysis" / "comparison"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from run_unified_sorting_comparison import run_unified_sorting_comparison

if __name__ == "__main__":
    result = run_unified_sorting_comparison()
    print("\n=== Rankings ===")
    print(result["rankings"].to_string())
    print("\n=== Rank metrics vs. P0 ===")
    print(result["rank_metrics"].to_string())
    print("\n=== Aligned classification agreement vs. P0 ===")
    print(result["classification_agreement"].to_string())
    print(f"\nExcel: {result['excel_path']}")
    print(f"Figure: {result['figure_path']}")
