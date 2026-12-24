#!/usr/bin/env python3
"""Rebuild every reported result in dependency order.

Writes only below ``results/`` (git-ignored).  The default full run includes
5,000 Monte Carlo draws; use ``--quick`` for a short smoke run.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="use 25 Monte Carlo draws for a smoke test")
    args = parser.parse_args()
    jobs = [
        ("main evaluation", ["scripts/run_evaluation.py"]),
        ("ablation", ["scripts/run_ablation.py"]),
        ("aggregation comparison", ["scripts/run_aggregation_comparison.py"]),
        ("benchmark comparison", ["scripts/run_comparison.py"]),
        ("sensitivity", ["scripts/run_sensitivity.py", "--simulations", "25"] if args.quick else ["scripts/run_sensitivity.py"]),
    ]
    for title, command in jobs:
        print(f"\n=== {title} ===", flush=True)
        completed = subprocess.run([sys.executable, str(ROOT / command[0]), *command[1:]], cwd=ROOT)
        if completed.returncode:
            raise SystemExit(f"{title} failed with exit code {completed.returncode}")
    print("\nAll results written below results/. For the full Monte Carlo table omit --quick.")


if __name__ == "__main__":
    main()
