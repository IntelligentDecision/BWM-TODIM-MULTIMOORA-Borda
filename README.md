# BWM–TODIM–MULTIMOORA–Borda Learner Evaluation Framework

A reproducible implementation of the hybrid **BWM → TODIM → MULTIMOORA → Borda**
framework for learning-effect evaluation in online English teaching with
2-tuple linguistic information, together with the three comparison studies
requested during review:

- an **ablation study** that justifies applying the three MULTIMOORA sub-models
  to TODIM-derived dominance values rather than to the original decision matrix;
- an **aggregation-strategy comparison** of the improved Borda rule against
  conventional Borda, score-only fusion and alternative component weightings;
- a **unified sorting-method comparison** against TODIMSort, MULTIMOORASort and
  three TOPSISort-L rules under a common-input protocol.

## Framework overview

```
2-tuple linguistic decision matrix  (20 learners × 6 criteria)
        │  NS transformation (linguistic.py)
        ▼
Numerical scale (NS) matrix
        │  pairwise dominance with loss aversion θ (todim.py)
        ▼
TODIM relative dominance matrix
        │  three sub-models (multimoora.py)
        ├── RS   — ratio system
        ├── RPS  — reference point method
        └── FMF  — full multiplicative method
        │  rank fusion (borda.py)
        ▼
Borda comprehensive scores → final ranking → level classification
```

Criteria weights are derived with the Best–Worst Method
(`scripts/solve_bwm.py`, model in `src/todim_multimoora/config.py`).

## Project layout

```
.
├── README.md
├── requirements.txt            # pinned to the tested environment
├── pyproject.toml              # optional `pip install -e .`
├── src/todim_multimoora/       # installable-style core package
│   ├── config.py               # weights, θ, term set, result paths
│   ├── data.py                 # benchmark 2-tuple decision matrix
│   ├── linguistic.py           # NS transformation, vector normalisation
│   ├── todim.py                # TODIM dominance matrix / global scores
│   ├── multimoora.py           # RS, RPS, FMF sub-models
│   ├── borda.py                # improved Borda fusion + classification
│   ├── metrics.py              # rank / classification agreement metrics
│   ├── ablation.py             # variants M0–M5 and their metrics
│   ├── aggregation.py          # aggregation-strategy comparison (P0, C1, S1, W1–W4)
│   ├── pipeline.py             # end-to-end evaluation + report writer
│   └── utils.py                # result logger
├── scripts/
│   ├── run_evaluation.py       # full evaluation → results/evaluation/*.txt
│   ├── run_ablation.py         # ablation study → results/ablation/*
│   ├── run_aggregation_comparison.py
│   │                           # proposed vs. Borda/score-only/weighted fusion
│   ├── run_unified_comparison.py
│   │                           # common-input comparison with sorting baselines
│   └── solve_bwm.py            # BWM weight optimisation (needs pulp)
├── docs/
│   ├── ABLATION.md             # ablation design, results and justification
│   ├── AGGREGATION_COMPARISON.md
│   └── WEIGHT_SENSITIVITY_PROTOCOL.md
├── tests/
│   └── test_regression.py      # pins the published numbers
├── analysis/                   # legacy exploratory scripts (see analysis/README.md)
│   ├── comparison/             # unified sorting comparison + older comparison scripts
│   ├── sensitivity/            # θ and weight sensitivity analyses
│   └── misc/                   # visualisation and stability scripts
├── legacy/                     # original monolithic scripts (provenance only)
└── results/                    # generated output (git-ignored)
```

## Quick start

```bash
pip install -r requirements.txt

# 1) Main evaluation: rankings, Borda scores, level classification report
python scripts/run_evaluation.py

# 2) Ablation study (Tables M1–M5 + figure)
python scripts/run_ablation.py

# 3) Aggregation-strategy comparison (P0, C1, S1, W1–W4)
python scripts/run_aggregation_comparison.py

# 4) Unified comparison with TODIMSort / MULTIMOORASort / TOPSISort-L
python scripts/run_unified_comparison.py

# 5) (Optional) Re-derive the BWM criteria weights
python scripts/solve_bwm.py

# 6) Regression tests pinning the published numbers
python -m unittest discover -s tests -v
```

The scripts set up `sys.path` themselves, so they run from any working
directory.  Everything is also importable after an optional editable install:

```bash
pip install -e .
```

```python
from todim_multimoora import (
    run_framework,
    run_ablation_study,
    run_aggregation_comparison,
)

result = run_framework()                    # structured EvaluationResult
print(result.borda_rankings)                # [12, 11, 2, 14, 17, 13, ...]

ranking_table, metrics = run_ablation_study()
comparison = run_aggregation_comparison()
print(comparison.metrics)
```

## Environment

The numbers in the paper were produced with Python **3.10.16** and the
versions pinned in `requirements.txt`:

| Package | Version |
|---|---|
| numpy | 1.26.4 |
| pandas | 1.5.3 |
| scipy | 1.15.3 |
| matplotlib | 3.10.9 |
| openpyxl | >= 3.1 |
| pulp (optional, BWM) | 2.7.0 |
| scikit-learn (optional, legacy sensitivity) | 1.7.2 |

## Results

The main run gives the published ranking (Stud8 best, Stud20 worst; Borda
scores 0.0693 and −0.0343):

```
Final ranking = [12, 11, 2, 14, 17, 13, 18, 1, 9, 15, 19, 3, 7, 16, 4, 6, 10, 8, 5, 20]
```

### Ablation study (summary)

The full framework (**M0**) is compared with classical MULTIMOORA on the
original decision matrix (**M1**), classic TODIM only (**M2**), single
sub-models on dominance values (**M3a–c**), score-only fusion (**M4**) and
conventional Borda (**M5**).  M1–M0 differ substantially (Spearman
ρ = 0.9504, mean absolute rank displacement 1.2 positions), no single
sub-model reproduces M0 (ρ ≤ 0.9353), and the simpler fusion rules stay
close but are not identical (M4: ρ = 0.9880; M5: ρ = 0.9902).  Full design,
numbers and the theoretical justification are in
[docs/ABLATION.md](docs/ABLATION.md).

### Aggregation-strategy comparison (summary)

The proposed improved Borda fusion (**P0**) is compared with conventional
Borda rank points (**C1**), score-only fusion (**S1**) and explicit RS/RPS/FMF
component weightings (**W1–W4**) in
[docs/AGGREGATION_COMPARISON.md](docs/AGGREGATION_COMPARISON.md).  The
experiment reports Spearman/Kendall rank correlations, Top-5 overlap, mean
rank displacement, and seven-level classification agreement (exact agreement,
Cohen's kappa and quadratic weighted kappa) under both per-variant and fixed
classification thresholds.

### Unified sorting-method comparison (summary)

Under a common-input protocol — same NS matrix, BWM weights, θ = 2, seven
ordered categories and common limiting profiles — the proposed method is
compared with TODIMSort, weighted MULTIMOORASort and the TOPSISort-L
closeness / DTPIS / DTNIS rules.  Rank agreement with P0 ranges from
ρ = 0.6992 (TODIMSort) to ρ = 0.9519 (TOPSISort-L closeness); see
[analysis/comparison/UNIFIED_COMPARISON.md](analysis/comparison/UNIFIED_COMPARISON.md)
for the full protocol and results.

## Data and weights

- `src/todim_multimoora/data.py` contains the fixed 20 × 6 benchmark matrix
  (Table 8 of the paper) as 2-tuple linguistic values.
- The comprehensive BWM weights are
  `(0.3374, 0.0547, 0.1337, 0.2006, 0.1003, 0.1733)`; the TODIM relative
  weights are the same vector divided by its maximum.
- `scripts/solve_bwm.py` re-solves the BWM linear program and reproduces the
  four-decimal weights.

## Notes

- `results/` is git-ignored; every script creates timestamped outputs under
  `results/<experiment>/` (CSV, Excel, PNG and SVG).
- `legacy/` keeps the original monolithic scripts for provenance and is not
  part of the pipeline.
- `analysis/` contains the exploratory scripts from the study; they are kept
  as-is and are not imported by the package.  See `analysis/README.md`.
- `tests/test_regression.py` pins the final ranking, the ablation metrics and
  the aggregation metrics, and fails if a refactor changes any published
  number.
- Original author of the study scripts: CTBU_XuBJ.

## Errata and housekeeping history

**Numerical / code fixes**

1. `analysis/comparison/TODIMSort.py`: the `ranking` field previously returned
   the argsort *order* instead of per-alternative ranks; fixed, and the
   hardcoded ranks in `TODIMSort_map.py` were updated accordingly.
2. `compara_TOPSIS_Sort.py` and `sensitivity/sensitivity_analysis_theta.py`:
   `np.mat` was removed in NumPy 2.x — replaced with `np.asarray`.
3. `sensitivity/sensitivity_theta.py`: the hardcoded θ ranking table contained
   transcription errors; regenerated, and `theta_ranking_stability.xlsx`
   re-exported.
4. Classification labels were regenerated for `sensitive_map.py`,
   `seensitivi_classify.py` and `misc/class_map.py`.

**This revision**

5. Added ablation variant M5 (conventional Borda) and updated
   `docs/ABLATION.md` to the final M4/M5 values; the ablation tables now match
   `scripts/run_ablation.py` exactly.
6. Aggregation comparison confirmed against the published Tables 22–24
   (see `docs/AGGREGATION_COMPARISON.md`); its values are now pinned by the
   regression tests.
7. The unified comparison was rebuilt around the common-input protocol; the
   previous outputs are retained as `method_comparison_results_legacy.xlsx`
   and `method_ranking_comparison_legacy.*`.
8. MULTIMOORASort's score column in the unified workbook now holds its
   dominance-based final rank instead of an empty column (documented in the
   `implementation_notes` sheet).
9. Repository housekeeping: removed the unusable Python 3.6 `venv/` and
   `.idea/`, pinned `requirements.txt`, added `pyproject.toml`, regression
   tests, `analysis/README.md`, and a proper `.gitignore`; stale timestamped
   outputs were removed from `analysis/comparison/` and `results/`.
