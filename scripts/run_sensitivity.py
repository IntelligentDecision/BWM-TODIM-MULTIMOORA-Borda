#!/usr/bin/env python3
"""Recompute the theta and weight perturbations (Tables 14-17 and Fig. 5 data).

The Monte Carlo run evaluates the full pipeline 5,000 times by default and
therefore takes roughly one minute on a laptop.  Use ``--simulations N`` for a
fast smoke test; published Table 17 uses the default 5,000 and seed 42.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from todim_multimoora import config
from todim_multimoora.plotting import theta_classification
from todim_multimoora.sensitivity import (
    MC_SEED,
    MC_SIMULATIONS,
    monte_carlo_weight_sensitivity,
    oat_weight_sensitivity,
    summarise_oat,
    theta_sensitivity,
)


def _show(message: str) -> None:
    print(message, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=config.SENSITIVITY_RESULTS_DIR)
    parser.add_argument("--simulations", type=int, default=MC_SIMULATIONS)
    parser.add_argument("--seed", type=int, default=MC_SEED)
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--theta-only", action="store_true", help="skip both weight-perturbation experiments")
    parser.add_argument("--skip-mc", action="store_true", help="run theta and OAT only")
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    theta_result = theta_sensitivity()
    theta_result.scores.to_csv(out / "theta_borda_scores.csv", encoding="utf-8-sig")
    theta_result.labels.to_csv(out / "theta_class_labels.csv", encoding="utf-8-sig")
    theta_result.rank_metrics.to_csv(out / "theta_rank_stability.csv", index=False, encoding="utf-8-sig")
    theta_result.classification_metrics.to_csv(out / "theta_classification_stability.csv", index=False, encoding="utf-8-sig")
    if not args.no_figures:
        theta_classification(theta_result, out / "figures" / "Fig05_theta_classification.png")
    _show("Theta: wrote scores, labels, rank stability and classification stability.")
    if args.theta_only:
        return

    oat = oat_weight_sensitivity()
    oat.to_csv(out / "weight_oat_36_scenarios.csv", index=False, encoding="utf-8-sig")
    _show(f"OAT: {len(oat)} scenarios. Summary: {summarise_oat(oat)}")
    if args.skip_mc:
        return

    started = time.time()
    def progress(done: int, total: int) -> None:
        _show(f"  Monte Carlo {done}/{total} ({time.time() - started:.0f}s)")

    mc = monte_carlo_weight_sensitivity(n_simulations=args.simulations, random_seed=args.seed, progress=progress)
    mc.draws.to_csv(out / "weight_mc_draws.csv", index=False, encoding="utf-8-sig")
    mc.summary.to_csv(out / "weight_mc_summary.csv", encoding="utf-8-sig")
    mc.class_histogram.to_csv(out / "weight_mc_class_histogram.csv", index=False, encoding="utf-8-sig")
    mc.retention.to_csv(out / "weight_mc_class_retention.csv", index=False, encoding="utf-8-sig")
    _show("\nMonte Carlo summary:")
    _show(mc.summary.round(4).to_string())
    _show(f"\nResults written to: {out}")


if __name__ == "__main__":
    main()
