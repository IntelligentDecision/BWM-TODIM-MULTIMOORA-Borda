#!/usr/bin/env python3
"""Run the aggregation-strategy comparison and print a console summary."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from todim_multimoora import config, run_aggregation_comparison


if __name__ == "__main__":
    result = run_aggregation_comparison()

    print("\n=== Learner ranks by aggregation strategy ===")
    print(result.rankings.to_string())
    print("\n=== Classification labels by aggregation strategy ===")
    print(result.classification_labels.to_string())
    print("\n=== Rank correlations and classification agreement vs. P0 (proposed) ===")
    print(result.metrics.to_string())
    print(f"\nResults written to: {config.AGGREGATION_RESULTS_DIR}")
