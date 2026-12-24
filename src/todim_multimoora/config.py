"""Central configuration for the TODIM-MULTIMOORA evaluation framework.

All experiment hyper-parameters live here so that the pipeline, the
ablation study and the analysis scripts share a single source of truth.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Linguistic term set: 7-granularity balanced scale S = {s_0, ..., s_6}
# ---------------------------------------------------------------------------
LINGUISTIC_TERM_SET: dict[str, int] = {
    "s_0": 0,
    "s_1": 1,
    "s_2": 2,
    "s_3": 3,
    "s_4": 4,
    "s_5": 5,
    "s_6": 6,
}

# ---------------------------------------------------------------------------
# Criteria weights
# ---------------------------------------------------------------------------
# Relative (un-normalised) weights used inside the TODIM dominance function
# (w_rj = w_j / w_r with w_r = max_j w_j).  They are the BWM weights below
# divided by the largest weight and are obtained from scripts/solve_bwm.py.
TODIM_CRITERIA_WEIGHTS: list[float] = [1.0, 0.1622, 0.3964, 0.5946, 0.2973, 0.5135]

# Normalised comprehensive weights used by the three MULTIMOORA sub-models
# (BWM solution as reported in the paper, four decimal places).
COMPREHENSIVE_WEIGHTS: list[float] = [0.3374, 0.0547, 0.1337, 0.2006, 0.1003, 0.1733]

# TODIM loss-attenuation coefficient theta (prospect-theory loss aversion).
LOSS_ATTENUATION_FACTOR: float = 2.0

# All six criteria are benefit criteria in this study.
BENEFIT_CRITERIA_COUNT: int = len(COMPREHENSIVE_WEIGHTS)

# Number of classification levels used by classification rule 01.
NUM_CLASSIFICATION_LEVELS: int = 7

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
RESULTS_DIR: Path = PROJECT_ROOT / "results"
EVALUATION_RESULTS_DIR: Path = RESULTS_DIR / "evaluation"
ABLATION_RESULTS_DIR: Path = RESULTS_DIR / "ablation"
AGGREGATION_RESULTS_DIR: Path = RESULTS_DIR / "aggregation"
SORTING_COMPARISON_DIR: Path = RESULTS_DIR / "sorting_comparison_unified"
SENSITIVITY_RESULTS_DIR: Path = RESULTS_DIR / "sensitivity"
MANUSCRIPT_COMPARISON_DIR: Path = RESULTS_DIR / "comparison"

RESULT_FILE_PREFIX = "TODIM_MULTIMOORA_Results"
