#!/usr/bin/env python3
"""Run the ablation study and print a console summary."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from todim_multimoora import config, run_ablation_study

if __name__ == "__main__":
    ranking_table, metrics_table = run_ablation_study()
    print("\n=== Rankings per variant (learners x variants) ===")
    print(ranking_table)
    print("\n=== Rank-correlation metrics vs. M0 (full framework) ===")
    print(metrics_table.to_string())
    print(f"\nResults written to: {config.ABLATION_RESULTS_DIR}")
