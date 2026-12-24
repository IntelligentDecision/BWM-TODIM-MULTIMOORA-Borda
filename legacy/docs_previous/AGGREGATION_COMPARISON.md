# Aggregation-strategy comparison

This document describes the experiment requested to compare the proposed
TODIM–MULTIMOORA aggregation rule with conventional Borda aggregation,
score-only aggregation and alternative RS/RPS/FMF component weightings.

## Research question

Does the proposed improved Borda rule produce rankings and learner-level
classifications that are consistent with, or materially different from, simpler
or alternatively weighted aggregation rules?

## Variants

| ID | Aggregation strategy |
|---|---|
| **P0** | Proposed improved Borda aggregation: normalised component scores combined with component-rank coefficients |
| **C1** | Conventional Borda: rank points only, with average ranks for tied totals (M5) |
| **S1** | Score-only aggregation: `RS* - RPS* + FMF*`, with no rank coefficients (M4) |
| **W1** | Equal component weighting `(1/3, 1/3, 1/3)`, retaining rank coefficients |
| **W2** | RS emphasis `(0.50, 0.25, 0.25)`, retaining rank coefficients |
| **W3** | RPS emphasis `(0.25, 0.50, 0.25)`, retaining rank coefficients |
| **W4** | FMF emphasis `(0.25, 0.25, 0.50)`, retaining rank coefficients |

Here `RS*`, `RPS*` and `FMF*` are the component scores after the same
normalisations used by the proposed rule: min-shifted Euclidean normalisation
for RS, Euclidean normalisation for RPS, and Euclidean normalisation for FMF.
RPS is subtracted because it is a distance from the reference point.

For learner count `m`, ranks `r_RS`, `r_RPS`, `r_FMF`, and
`D = m(m + 1) / 2`, the proposed score is

```text
RS* (m - r_RS + 1) / D
- RPS* r_RPS / D
+ FMF* (m - r_FMF + 1) / D.
```

The explicitly weighted alternatives use

```text
w_RS RS* (m - r_RS + 1) / D
- w_RPS RPS* r_RPS / D
+ w_FMF FMF* (m - r_FMF + 1) / D,
```

where `(w_RS, w_RPS, w_FMF)` is non-negative and sums to one. Conventional
Borda uses `(m - r_RS + 1) + (m - r_RPS + 1) + (m - r_FMF + 1)`.

## Metrics

### Rank correlation

Every alternative is compared with P0 using:

- Spearman's `ρ`;
- Kendall's `τ`;
- Top-5 overlap;
- mean absolute rank displacement.

### Classification agreement

The seven-level Rule-01 classification is compared using:

- exact classification agreement;
- Cohen's `κ`;
- quadratic weighted `κ` (appropriate for ordinal `Level1`–`Level7` labels).

Two threshold conventions are reported:

1. **Own thresholds**: Rule-01 boundaries are recomputed from each variant's
   own maximum score. This is the convention already used by the pipeline for
   any single evaluation score.
2. **Fixed thresholds** use P0's six internal Rule-01 cutoffs. Scores equal
   to a cutoff stay in the lower class. Scores above the sixth cutoff belong
   to Level 7, even when they exceed P0's maximum. The previous code appended
   a boundary, creating an unintended eighth class. With seven levels,
   C1 and S1 have fixed-threshold exact agreement of 5% and 25% respectively.
   The S1 nominal and quadratic weighted κ values are 0.1477 and 0.2042.

The own-threshold result is the primary framework-consistent classification
comparison; the fixed-threshold result is a scale-sensitivity diagnostic.

## Reproduction

```bash
python scripts/run_aggregation_comparison.py
```

The command writes the following files under `results/aggregation/`:

- `aggregation_rankings_<timestamp>.csv`
- `aggregation_scores_<timestamp>.csv`
- `aggregation_classifications_<timestamp>.csv`
- `fixed_levels_<timestamp>.csv`
- `aggregation_metrics_<timestamp>.csv`
- `aggregation_comparison_<timestamp>.xlsx`
- `aggregation_comparison_<timestamp>.png` / `.svg`

Programmatic use:

```python
import sys
sys.path.insert(0, "src")

from todim_multimoora import run_aggregation_comparison

result = run_aggregation_comparison()
print(result.metrics)
```

Additional component-weighting schemes can be supplied without editing the
module:

```python
result = run_aggregation_comparison(
    alternative_weightings={
        "W5": (0.40, 0.40, 0.20),
        "W6": (0.20, 0.40, 0.40),
    }
)
```

## Representative result

Current benchmark run, compared with P0:

| Variant | Spearman ρ | Kendall τ | Top-5 overlap | Mean abs. rank change | Own-threshold exact agreement | Own-threshold weighted κ | Fixed-threshold weighted κ |
|---|---:|---:|---:|---:|---:|---:|---:|
| C1 conventional Borda | 0.9902 | 0.9630 | 1.0000 | 0.4000 | 0.1000 | 0.6170 | 0.0000 |
| S1 score-only | 0.9925 | 0.9579 | 1.0000 | 0.3000 | 0.6000 | 0.9355 | 0.2042 |
| W1 equal weighting | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.3673 |
| W2 RS emphasis | 0.9850 | 0.9263 | 1.0000 | 0.6000 | 0.8000 | 0.9697 | 0.4583 |
| W3 RPS emphasis | 0.9970 | 0.9789 | 1.0000 | 0.2000 | 0.7000 | 0.9545 | 0.2059 |
| W4 FMF emphasis | 0.9820 | 0.9368 | 1.0000 | 0.4000 | 0.8000 | 0.9692 | 0.4583 |

### Interpretation

- Rankings are highly correlated across all aggregation strategies; every
  alternative retains the same Top-5 learners as P0.
- Equal explicit weighting W1 is rank-identical to P0. This follows because
  P0's coefficients are common positive scale factors: multiplying the entire
  P0 formula by `1/3` does not change ranks. Thus the proposed rule can be
  interpreted as an equal-component-weight rule whose rank coefficients supply
  additional score-position weighting.
- Conventional Borda and score-only aggregation alter several middle ranks
  despite high rank correlation. Their lower own-threshold classification
  agreement shows that rank agreement alone does not guarantee the same
  seven-level labels.
- The lower fixed-threshold agreement values are a scale-sensitivity diagnostic,
  not a contradiction of the ranking result. Rule-01 thresholds are defined as
  fractions of a score vector's maximum, so applying one score vector's
  thresholds to another scale can produce different labels even when ranks are
  identical.
