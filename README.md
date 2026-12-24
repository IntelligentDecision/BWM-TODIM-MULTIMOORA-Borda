# BWM–TODIM–MULTIMOORA–Borda

Reproducible code for the revised manuscript **“A Hybrid 2-Tuple Linguistic MCDM Framework for Learning-Effectiveness Evaluation and Resource Recommendation”**.

The repository contains the complete evaluation pipeline and the corrected results for the final R3 manuscript:

- **BWM → TODIM → MULTIMOORA → improved Borda → BTMB-Sort** (`src/todim_multimoora/`);
- **ablation study** M1–M8 (Table 26, Figure 14);
- **aggregation-strategy comparison** P0, C1, S1, W1–W4 (Tables 23–25, Figure 13);
- **θ and BWM-weight sensitivity** (Tables 14–17, Figures 5–7);
- **benchmark comparison** with TODIMSort, MULTIMOORA Sort and TOPSISort-L (Figure 12).

All published values below were regenerated from the code in this repository after the data/code audit of 24 December 2026.

## Final corrected numbers

### Main result

```
Final ranking (Stud1 … Stud20) =
[12, 11, 2, 14, 17, 13, 18, 1, 9, 15, 19, 3, 7, 16, 4, 6, 10, 8, 5, 20]
```

Stud8 is first with Borda score **0.0693**; Stud20 is last with **−0.0343**. The seven classification boundaries are `[0.0099, 0.0198, 0.0297, 0.0396, 0.0495, 0.0594, 0.0693]`.

### Aggregation comparison — W2 correction

W2 uses component weights `(0.50, 0.25, 0.25)` and the rank coefficients of the improved Borda rule. The code keeps the **same score scale as P0** (weights have arithmetic mean one), so W1 reproduces P0 and W2(Stud2) is **0.021871628**, above the Level-2 upper boundary 0.0218. Therefore:

| W2 item | Correct value |
|---|---:|
| Stud2 class | **Level 3** |
| exact classification agreement with P0 | **75%** (15/20) |
| unweighted Cohen’s κ | **0.6774** |
| quadratic weighted κ | **0.9621** |

The other W2 ranking results are ρ = 0.9850, τ-b = 0.9263 and MARC = 0.6. The common-fixed-threshold diagnostic is **not reported** because no common threshold vector is defined for the final manuscript.

### Benchmark comparison — corrected values

The canonical protocol is the one used in the final manuscript: **MUL** is the original *unweighted* MULTIMOORA Sort, **TOD** is TODIMSort with the reported four-decimal BWM weights, **TOP** is the standalone TOPSISort-L closeness ordering (average ranks for its 4.5 tie), and **Our** is the current BTMB-Sort result.

| Pair | Spearman ρ | Kendall τ-b | Reversals /190 | Reversal rate | Top-5 Jaccard |
|---|---:|---:|---:|---:|---:|
| MUL–TOD | 0.976 | 0.895 | 10 | 5.3% | 0.667 |
| MUL–TOP | 0.651 | 0.491 | 48 | 25.3% | 0.429 |
| MUL–Our | 0.723 | 0.558 | 42 | 22.1% | 0.667 |
| TOD–TOP | 0.714 | 0.533 | 44 | 23.2% | 0.429 |
| TOD–Our | 0.761 | 0.558 | 42 | 22.1% | 0.667 |
| TOP–Our | 0.936 | 0.807 | 18 | 9.5% | 0.429 |

TOPSISort-L occupies **5** categories under the closeness rule, **6** under DTPIS and **6** under DTNIS; BTMB-Sort occupies **7**. In particular, `Our–TOP` has ρ = 0.936, τ-b = 0.807, reversal rate 9.5%, and Top-5 Jaccard 3/7 = 0.429. These numbers supersede the old mixed-protocol values that are preserved in `legacy/`.

### Sensitivity results

- **θ study:** Tables 14–16 are reproduced by `theta_sensitivity()`. The corrected score table has seven settings: θ = 0.1, 0.2, 0.5, 1, 2, 5, 10. Figure 5 therefore has **seven** classification panels, including θ = 0.2.
- **Weight perturbations:** the reported four-decimal BWM weights are the base weights. Rank ties in rounded Borda scores use `rankdata(method="min")`, which retains tied learners and reproduces the manuscript’s OAT and Monte Carlo results.
- **Monte Carlo:** 5,000 independent multiplicative perturbations, factors `U(0.8, 1.2)`, seed 42. The resulting Table 17 values are, for example, Spearman mean = **0.9767**, minimum = **0.9068**; classification agreement mean = **82.35%**, SD = **8.78**; Top-5 Jaccard = 1 in **74.8%** of draws; ρ ≥ 0.95 in **89.2%**; maximum category change 0/1/2 levels in **77/4317/606** draws. The class-agreement histogram is `{50:4, 55:5, 60:35, 65:245, 70:413, 75:754, 80:1008, 85:928, 90:972, 95:559, 100:77}`.

The detailed numerical audit is in [docs/RESULTS_AUDIT.md](docs/RESULTS_AUDIT.md).

## Quick start

Tested with Python **3.10.16**, NumPy 1.26.4, pandas 1.5.3, SciPy 1.15.3, Matplotlib 3.10.9 and PuLP 2.7.0.

```bash
python -m pip install -r requirements.txt
# optional editable install: python -m pip install -e .

# Core result and classification report
python scripts/run_evaluation.py

# All sensitivity tables (theta + 36 OAT + 5000 Monte Carlo; about one minute)
python scripts/run_sensitivity.py

# Faster smoke run (not the published N)
python scripts/run_sensitivity.py --simulations 20

# Aggregation comparison P0,C1,S1,W1-W4 and corrected Fig. 13 data
python scripts/run_aggregation_comparison.py

# Benchmark comparison and corrected Figs. 8 and 12 data
python scripts/run_comparison.py

# Everything in dependency order (use --quick for 25 Monte Carlo draws)
python scripts/reproduce_all.py

# Ablation study (M1-M8)
python scripts/run_ablation.py

# Optional: re-solve the BWM linear programme
python scripts/solve_bwm.py

# All regression tests, including the 5,000-draw Monte Carlo check
python -m unittest discover -s tests -v
```

Every script inserts `src/` on `sys.path`; the working directory does not matter. Generated files are written below `results/` (git-ignored). `tests/` writes scratch data below `tests/_artifacts/` and removes it afterwards.

### Python API

```python
from todim_multimoora import (
    run_framework, run_ablation_study, run_aggregation_comparison,
    theta_sensitivity, oat_weight_sensitivity,
    monte_carlo_weight_sensitivity, compare_methods,
)

main = run_framework()
agg = run_aggregation_comparison(save_outputs=False, make_figures=False)
assert agg.classification_labels.at["Stud2", "W2"] == "Level3"

theta = theta_sensitivity()
oat = oat_weight_sensitivity()
mc = monte_carlo_weight_sensitivity()        # 5,000 draws, seed 42
comparison = compare_methods(main)
print(comparison.pairwise)
```

## Project layout

```
.
├── README.md
├── requirements.txt
├── pyproject.toml
├── src/todim_multimoora/
│   ├── config.py / data.py / linguistic.py      # inputs and transformations
│   ├── todim.py / multimoora.py / borda.py      # core BTMB model
│   ├── pipeline.py                              # end-to-end evaluation
│   ├── metrics.py                               # agreement metrics
│   ├── ablation.py                              # M0–M8 study
│   ├── aggregation.py                           # corrected P0/C1/S1/W1–W4 study
│   ├── sensitivity.py                           # theta, OAT and Monte Carlo
│   ├── comparison.py                            # final benchmark comparison
│   ├── plotting.py                              # corrected Figs. 5, 8, 12, 13
│   └── benchmarks/                              # vendored TODIMSort/MULTIMOORA Sort/TOPSISort-L
├── scripts/                                     # command-line entry points
├── docs/RESULTS_AUDIT.md                        # corrections, values and rounding protocol
├── tests/
│   ├── test_regression.py                       # main ranking, ablation, aggregation
│   └── test_manuscript_results.py               # sensitivity, comparisons, figures
└── legacy/
    ├── original monolithic scripts and exploratory analysis (archive, not imported)
    └── docs_previous/                           # previous review-protocol notes
```

`legacy/` is retained only for provenance and remains available in Git history. It contains earlier scripts with hard-coded old values/protocols and **must not be used** to regenerate the final manuscript. The active pipeline has no dependency on `legacy/`.

## Reprocessing rules and provenance

- **Weights.** The four-decimal BWM weights reported in the paper are the canonical inputs: `0.3374, 0.0547, 0.1337, 0.2006, 0.1003, 0.1733`; relative TODIM weights are obtained by dividing by the maximum. The exact LP solution `(111,18,44,66,33,57)/329` rounds to the same four decimals. Using rounded four-decimal inputs reproduces the main tables exactly; using the unrounded LP solution changes only trailing digits of some raw intermediate scores and does not alter ranks or the W2 conclusion.
- **Scale matters for BTMB-Sort.** Rule-01 rounds both scores and boundaries to four decimals. The alternative weighted aggregations must stay on P0’s score scale; otherwise W2/Stud2 falls to the wrong side of the rounded boundary. The fixed-threshold sensitivity that was under-specified in an earlier draft is omitted.
- **MULTIMOORA Sort.** The comparison uses its original unweighted specification. The code does not claim equal weighting with BTMB-Sort/TODIMSort/TOPSISort-L. An earlier “common-input/weighted MUL” experiment is archived only; it gives a different comparison and is not reported in the final manuscript.
- **TOPSISort-L.** The standalone implementation is used with its normalized dominance input and its historical three-decimal rounding; its two tied closeness values (Stud9 and Stud13) receive average ranks 4.5. The fitted distance/closeness values are shown in Figure 8, where the overlaid Borda series is the **current** main result (Stud8 = 0.0693).
- **Ablation.** Default `run_ablation_study()` is the revised M0–M8 study reported in the manuscript. The optional `mode="manuscript"` keeps a historical M0–M4 reproduction for comparison only.
- **No original file rewriting.** Reproducible runs write to git-ignored `results/`; the tests delete their scratch artefacts.

## Environment

| Package | Version used |
|---|---:|
| Python | 3.10.16 |
| numpy | 1.26.4 |
| pandas | 1.5.3 |
| scipy | 1.15.3 |
| matplotlib | 3.10.9 |
| openpyxl | ≥3.1 |
| pulp (optional, BWM only) | 2.7.0 |

## History and licence note

Original study scripts: CTBU_XuBJ / IntelligentDecision. This repository is a cleaned reproducibility release (`v1.2.0`) following the R3 data and figure audit. See [docs/RESULTS_AUDIT.md](docs/RESULTS_AUDIT.md) for old→correct values and [legacy](legacy/) for untouched historical scripts.
