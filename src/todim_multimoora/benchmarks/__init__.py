"""Vendored sorting benchmarks used only by :mod:`todim_multimoora.comparison`.

The implementations originate from the benchmark scripts supplied with the
study.  They are kept separate from the core BTMB package because their
normalization, weighting and classification conventions are method-specific.
"""

from .multimoorasort import MultimooraSort
from .todimsort import TODIMSort
from .topsisort_l import run_standalone as run_topsisort_l

__all__ = ["MultimooraSort", "TODIMSort", "run_topsisort_l"]
