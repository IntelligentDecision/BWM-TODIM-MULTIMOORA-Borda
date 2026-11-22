"""TODIM-MULTIMOORA learner evaluation framework.

Public API
----------
- :func:`run_framework` -- structured full-pipeline run.
- :func:`run_evaluation_with_report` -- full run + legacy-style text report.
- :func:`run_ablation_study` -- ablation experiment suite.
- :func:`run_aggregation_comparison` -- aggregation-strategy comparison.

The ranking / classification agreement metrics shared by the experiments live
in :mod:`todim_multimoora.metrics`.
"""

from .ablation import run_ablation_study
from .aggregation import run_aggregation_comparison
from .pipeline import EvaluationResult, run_evaluation_with_report, run_framework

__all__ = [
    "EvaluationResult",
    "run_framework",
    "run_evaluation_with_report",
    "run_ablation_study",
    "run_aggregation_comparison",
]

__version__ = "1.1.0"
