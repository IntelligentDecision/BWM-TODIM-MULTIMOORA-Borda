# Exploratory and legacy analysis scripts

This directory holds the exploratory analyses that accompanied the paper.  It
is kept for provenance: the maintained, reproducible pipeline lives in
`src/todim_multimoora/` and is driven by the scripts in `scripts/`.

Most modules here were written before the package was refactored and are not
imported by it.  File names with historical spelling (`sensitivy_weight.py`,
`seensitivi_classify.py`, `sensity_map.py`) are retained on purpose so that
the archived outputs and the paper's notes keep matching.

## `comparison/`

Common-input comparison with the three sorting baselines (paper §6.2(3)):

| File | Role |
|---|---|
| `run_unified_sorting_comparison.py` | Current comparison driver (P0 vs TODIMSort, MULTIMOORASort, TOPSISort-L closeness/DTPIS/DTNIS). Also exposed as `scripts/run_unified_comparison.py`. |
| `topsis_sort_l_common.py` | Crisp implementation of the three non-profile TOPSISort-L rules. |
| `TODIMSort.py` | TODIMSort implementation, usable with common weights/profiles. |
| `MULTIMOORASort.py` | Weighted MULTIMOORASort implementation. |
| `UNIFIED_COMPARISON.md` | Protocol, current results and interpretation. |
| `method_comparison_results.xlsx`, `method_ranking_comparison.png/.svg` | Canonical outputs of the comparison driver; refreshed on every run. |
| `*_legacy.xlsx`, `*_legacy.png/.svg` | Outputs of the earlier (non-common-input) protocol, kept for traceability. |

### Section 6.2 figures

From the repository root run one of the following commands.

```bash
python scripts/run_comparison_figures.py
python scripts/run_comparison_figures.py --protocol same_input
python scripts/run_comparison_figures.py --protocol unified
```

Each command computes all scores and classifications from source, builds
the figures from the resulting tables in memory, and writes the same tables
as CSV. The output is `results/comparison_figures/<protocol>/`. Use
`--output DIR` to change the parent directory. Each protocol has its own
folder. A repeat run replaces that protocol's figures and tables.

| Protocol | TOP input | Normalization and precision |
|---|---|---|
| `script` (default) | Three-decimal dominance values in `compara_TOPSIS_Sort.py` (Table 12) | Per-column min–max, multiplication by the supplied weights, three-decimal intermediate rounding |
| `same_input` | Numerical assessments from the case study (Table 21) | Same functions and rounding as the standalone script |
| `unified` | Numerical assessments from the case study (Table 21) | The common-input driver's vector normalization and full precision |

The standalone example is preserved. It contains a fixed, ordered case matrix.
The script protocol exports the current framework result as
`framework_dominance.csv` and warns if any supplied value differs from it
by more than 0.001, the precision of the standalone inputs.
When the case changes, update the standalone input in the same learner order
or select a Table 21 protocol to calculate from the framework inputs.
All three protocols take P0, TOD and MUL from the current comparison code.
The common-input workbook remains a separate result of
`scripts/run_unified_comparison.py`. Archived pictures in this directory
are historical and are never loaded to produce the figures.

| Figure | Previously used entry point | Calculated data |
|---|---|---|
| 8 | `close_distance.py` | Distances, closeness and P0 score in `scores.csv` |
| 9 | `compara_map.py` | `levels.csv` and nonempty categories in `distribution.csv` |
| 10 | `TODIMSort_map.py` | TOD scores and levels in the order given by `ranks.csv` |
| 11 | `MULTIMOORA_map.py` | Learner-only RS, RP, FMF and final ranks in `MUL_components.csv` |
| 12 | `compare_map.py` | Six pairs from `ranks.csv`, saved in `pairs.csv` |
| 13 | `scripts/run_comparison_figures.py` | `aggregation_ranks.csv` and `aggregation_metrics.csv`, including fixed-threshold agreement |

For consistency, each of the five earlier plotting commands also rebuilds
the complete set. Use the PNG files at 350 dpi or the SVG files. The
`run.json` file maps each figure to source tables in the same folder.
The earlier code with manually entered arrays remains available in
[the previous revision](https://github.com/IntelligentDecision/BWM-TODIM-MULTIMOORA-Borda/tree/1893a7915dc26b848ac87e8a6fe65e49455ff4e6/analysis/comparison).

A smaller positive-ideal distance is preferable. Raw groups are retained for
the two min–max protocols, and TOP-DP is reversed for plots so Level 7 is
the highest level throughout. Figure 12 uses TOP-C. The two min–max
protocols assign average ranks to ties. MUL keeps its tied minimum ranks.
Top-5 sets include every learner tied for the fifth position.
A tied pair does not count as a strict reversal. The denominator includes
all learner pairs. In Figure 13 the top level includes all scores above the
sixth internal cutoff. The tests compare the plotted lines, dots, cells
and bars with calculations and repeat the analysis after changing a copy
of the standalone input.

## `sensitivity/`

| File | Role |
|---|---|
| `sensitivy_weight.py` | Weight robustness: OAT (±5/10/20% per criterion, 36 scenarios) and Monte Carlo (5,000 simulations, seed 42). See `docs/WEIGHT_SENSITIVITY_PROTOCOL.md`. |
| `sensitivity_theta.py`, `sensitivity_analysis_theta.py` | Loss-attenuation θ sensitivity and rank-stability tables. |
| `seensitivi_classify.py` | Classification agreement metrics across θ (uses scikit-learn). |
| `sensitive_map.py`, `sensitive_weight_map.py`, `sensity_map.py` | Figures for the sensitivity experiments. |
| `evaluation_results/`, `figures/`, `theta_*.xlsx` | Archived outputs of the experiments. |

## `misc/`

`class_map.py` (classification lollipop chart) and
`stability_analysis_weight.py` (rank-stability diagnostics) are retained as
exploratory scripts.

## Notes

- The scripts may expect to be run from their own directory and write their
  figures to the current working directory.
- The current BWM weights are in `src/todim_multimoora/config.py`.  Some
  legacy scripts hard-code the same numbers; if the weights change, those
  copies must be updated too.
- Outputs under `results/` are generated by the maintained pipeline and are
  git-ignored; the archived workbooks/figures kept here are the historical
  evidence for the paper.
