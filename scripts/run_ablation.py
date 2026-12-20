#!/usr/bin/env python3
"""Run the ablation study and print a console summary."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from todim_multimoora import config, run_ablation_study
from todim_multimoora.metrics import rank_correlation_metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("revised", "manuscript"), default="revised",
        help="Run the revised M0–M8 study (default) or reproduce the original M0–M5 results.",
    )
    args = parser.parse_args()
    ranking_table, metrics_table = run_ablation_study(mode=args.mode)
    print("\n=== Rankings per variant (learners x variants) ===")
    print(ranking_table.to_string())
    print("\n=== Rank-correlation metrics vs. M0 (full framework) ===")
    print(metrics_table.to_string())
    output_dir = config.ABLATION_RESULTS_DIR
    if args.mode == "revised":
        print("\n=== Separate contrast: M8 vs. global TODIM (M2) ===")
        metrics = rank_correlation_metrics(ranking_table["M2"], ranking_table["M8"])
        print("  ".join(f"{key}={value:.4g}" for key, value in metrics.items()))
    else:
        output_dir = output_dir / args.mode
    print(f"\nResults written to: {output_dir}")
