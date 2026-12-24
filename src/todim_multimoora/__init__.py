"""TODIM-MULTIMOORA learner evaluation framework.

Public API
----------
- :func:`run_framework` -- structured full-pipeline run.
- :func:`run_evaluation_with_report` -- full run + legacy-style text report.
- :func:`run_ablation_study` -- ablation experiment suite.
- :func:`run_aggregation_comparison` -- aggregation-strategy comparison.
- :func:`theta_sensitivity`, :func:`oat_weight_sensitivity` and
  :func:`monte_carlo_weight_sensitivity` -- robustness analyses.
- :func:`compare_methods` -- final-manuscript comparison with the three
  benchmark sorting methods.

The ranking / classification agreement metrics shared by the experiments live
in :mod:`todim_multimoora.metrics`.
"""

from .ablation import run_ablation_study
from .aggregation import run_aggregation_comparison
from .comparison import ManuscriptComparison, compare_methods
from .pipeline import EvaluationResult, run_evaluation_with_report, run_framework
from .sensitivity import (
    MonteCarloResult,
    ThetaSensitivityResult,
    monte_carlo_weight_sensitivity,
    oat_weight_sensitivity,
    theta_sensitivity,
)

__all__ = [
    "EvaluationResult",
    "run_framework",
    "run_evaluation_with_report",
    "run_ablation_study",
    "run_aggregation_comparison",
    "ManuscriptComparison",
    "compare_methods",
    "MonteCarloResult",
    "ThetaSensitivityResult",
    "theta_sensitivity",
    "oat_weight_sensitivity",
    "monte_carlo_weight_sensitivity",
]

__version__ = "1.2.0"
