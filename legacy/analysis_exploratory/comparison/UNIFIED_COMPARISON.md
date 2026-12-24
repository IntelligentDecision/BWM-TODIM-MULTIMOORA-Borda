# Unified sorting-method comparison

This directory contains the revised, common-input comparison requested during
review.  The proposed TODIM–MULTIMOORA–Borda method is compared with
TODIMSort, weighted MULTIMOORASort, and a transparent crisp implementation of
the three non-profile TOPSISort-L rules.

## Common experimental protocol

All methods use:

- the same 20 × 6 matrix obtained by converting the original 2-tuple
  linguistic evaluations to the numerical scale (NS);
- the same learner identifiers and learner order;
- the same six benefit criteria;
- the same BWM criteria weights
  `(0.3374, 0.0547, 0.1337, 0.2006, 0.1003, 0.1733)`;
- TODIM loss attenuation coefficient `theta = 2`;
- the same seven ordered categories;
- common limiting profiles `(5.5, 4.5, 3.5, 2.5, 1.5, 0.5)` for
  TODIMSort and MULTIMOORASort.

TOPSISort-L is compared through a crisp numerical implementation of its
closeness-index, positive-ideal-distance (DTPIS), and
negative-ideal-distance (DTNIS) non-profile rules.  All labels are aligned so
that Level1 is the lowest category and Level7 is the highest category.

## Files

- `run_unified_sorting_comparison.py` — unified experiment driver;
- `topsis_sort_l_common.py` — reusable TOPSISort-L non-profile rules;
- `MULTIMOORASort.py` — revised to support common BWM weights;
- `TODIMSort.py` — used with the common NS matrix, BWM weights, theta, and
  profiles;
- `method_comparison_results.xlsx` — updated canonical result workbook;
- `method_ranking_comparison.png` / `.svg` — updated canonical figure;
- `*_legacy.*` — original outputs retained for traceability.

MULTIMOORASort is rank-based and has no cardinal score.  Its column in
`unified_scores_*.csv` / the `method_scores` sheet contains the
dominance-based final rank (lower is better); this is recorded in the
`implementation_notes` sheet as well.

## Run

From the project root:

```bash
python scripts/run_unified_comparison.py
```

The analysis script can also be run directly:

```bash
python analysis/comparison/run_unified_sorting_comparison.py
```

The script writes timestamped CSV, Excel, PNG, and SVG outputs under:

```text
results/sorting_comparison_unified/
```

It also updates the canonical comparison files in this directory.

## Current common-input results vs. P0

Rank agreement:

| Method | Spearman ρ | Kendall τ | Rank reversal | Top-5 Jaccard |
|---|---:|---:|---:|---:|
| TODIMSort | 0.6992 | 0.5263 | 0.2368 | 0.4286 |
| MULTIMOORASort | 0.9329 | 0.8267 | 0.0789 | 1.0000 |
| TOPSISort-L closeness | 0.9519 | 0.8421 | 0.0789 | 1.0000 |
| TOPSISort-L DTPIS | 0.9368 | 0.8316 | 0.0842 | 1.0000 |
| TOPSISort-L DTNIS | 0.8812 | 0.6947 | 0.1526 | 0.2500 |

Aligned classification agreement:

| Method | Exact agreement | Cohen κ | Quadratic weighted κ |
|---|---:|---:|---:|
| TODIMSort | 0.15 | 0.0608 | 0.4800 |
| MULTIMOORASort | 0.10 | -0.0028 | 0.5164 |
| TOPSISort-L closeness | 0.15 | 0.0685 | 0.3974 |
| TOPSISort-L DTPIS | 0.15 | 0.0286 | 0.6508 |
| TOPSISort-L DTNIS | 0.15 | 0.0736 | 0.2670 |

These results quantify agreement and divergence under identical inputs.  They
do not constitute accuracy or superiority claims because external ground-truth
outcome labels are unavailable.
