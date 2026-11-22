#!/usr/bin/env python3
"""Run the full TODIM-MULTIMOORA evaluation and write the text report."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from todim_multimoora import run_evaluation_with_report

if __name__ == "__main__":
    run_evaluation_with_report()
