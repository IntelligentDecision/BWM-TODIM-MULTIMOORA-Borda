# Ablation study for Table 26 and Fig. 14

Run `python scripts/run_ablation.py` from the repository root. The default
case uses 20 learners, six benefit criteria and θ = 2. The input data and
both weight vectors come from the same configuration as the main evaluation.
Rank 1 denotes the best learner.

## Choosing the version

| Command | Variants | M4 RS normalization | M5 ties | Directory |
|---|---|---|---|---|
| `python scripts/run_ablation.py` | M0–M8 | Minimum shift, then L2 | Average rank | `results/ablation/` |
| `python scripts/run_ablation.py --mode manuscript` | M0–M5 | Direct L2 | Minimum rank | `results/ablation/manuscript/` |

In Python, use `run_ablation_study(mode="revised")` (default) or
`run_ablation_study(mode="manuscript")`. The latter reproduces the earlier
Section 6.3 numbers. M4 in that version has ρ = 0.9880, τ-b = 0.9474,
top-five overlap = 1.0 and MARC = 0.5. Its M5 ties are displayed as 13
and 9 in Fig. 14. All other Table 26 metrics through M5 match the revised
results. This mode omits M6–M8 and the M8 vs M2 control. Both versions
use the same M0. The figures retain their respective rank values in a
common layout.

## Revised design

M0 uses criterion-level TODIM dominance, the ratio system (RS), reference
point method (RP, also called RPS in the code), full multiplicative form
(FMF), and score–rank Borda aggregation. The following table reports agreement
with M0. MARC is the mean absolute rank change in positions. Top-5 overlap
is the intersection size divided by five. No ties cross the fifth position
in this dataset.

| Variant | Change | Spearman ρ | Kendall τ-b | Top-5 overlap | MARC |
|---|---|---:|---:|---:|---:|
| M1 | Vector-normalized assessments in place of dominance | 0.9504 | 0.8526 | 1.0 | 1.2 |
| M2 | Global TODIM row sum | 0.7068 | 0.5263 | 0.6 | 3.4 |
| M3a | RS alone | 0.8947 | 0.7263 | 0.8 | 2.0 |
| M3b | RP alone | 0.9353 | 0.8211 | 0.8 | 1.4 |
| M3c | FMF alone | 0.9263 | 0.7895 | 0.8 | 1.4 |
| M4 | Scores only (S1) | 0.9925 | 0.9579 | 1.0 | 0.3 |
| M5 | Conventional Borda points (C1) | 0.9902 | 0.9630 | 1.0 | 0.4 |
| M6 | Uniform weights in TODIM and MULTIMOORA | 0.8692 | 0.6947 | 0.8 | 2.3 |
| M7a | Omit RS | 0.9654 | 0.9158 | 0.8 | 0.7 |
| M7b | Omit RP | 0.9368 | 0.8105 | 1.0 | 1.3 |
| M7c | Omit FMF | 0.9895 | 0.9368 | 1.0 | 0.6 |
| M8 | Uniform weights in MULTIMOORA only | 0.6932 | 0.5263 | 0.6 | 3.5 |

## What each comparison measures

**Input representation.** M1 vector-normalizes each column of the numerical
assessment matrix. It retains the downstream weights, the positive shift in
FMF and the full Borda aggregation. The change includes the scale of the
input. Stud1, Stud2, Stud16 and Stud18 move by three or four places, while
the five highest-ranked learners remain the same.

**Global and component rankings.** M2 sums the entries of each row of the
M0 dominance matrix. This removes both the second weighting stage and
multi-component fusion. M3a–c rank learners directly by each component.
Higher scores are better for RS and FMF. Smaller deviations are better for
RP. The three pairwise Spearman correlations are 0.7203 (RS, RP), 0.8346
(RS, FMF), and 0.8226 (RP, FMF).

**Scores and ranks.** M4 and S1 use the same score-only function. RS is
shifted by its minimum before L2 normalization. RP and FMF use direct L2
normalization. The score is `RS* - RP* + FMF*`. Earlier M4 results used
unshifted RS, changing both the normalization and the rank coefficients.
The revised M4 removes only the rank coefficients. M5 and C1 sum
`m - rank + 1` over the three component ranks. Tied point totals receive
average positions (Stud4 and Stud6 at 13.5, Stud9 and Stud17 at 9.5).
All other benchmark rankings are untied. See the
[aggregation comparison](AGGREGATION_COMPARISON.md).

**Weighting.** M6 recomputes the dominance matrix and all subsequent scores
with equal criterion weights (1/6 here). M8 reuses the M0 dominance matrix
and replaces only the MULTIMOORA weights. M8 vs M0 thus measures sensitivity
to the second use of criterion weights.

**Individual terms.** M7a–c each omit one signed contribution to Eq. (17)
before rounding the fused score. The two retained terms keep their original
normalized scores, ranks and denominator. M7a brings Stud16 into the top five
in place of Stud19. M7b moves Stud2 from 11th to 6th. M7c leaves the top five
unchanged and moves learners by 0.6 positions on average.

## Separate comparison with M2

With equal outer weights and six benefit criteria, the M8 RS score equals
the M2 row sum divided by six before rounding. Their additive rankings agree
in this dataset. The M8 vs M2 comparison measures the combined change from
adding RP and FMF and applying score–rank fusion at fixed additive ordering.

| Variant | Reference | Spearman ρ | Kendall τ-b | Top-5 overlap | MARC |
|---|---|---:|---:|---:|---:|
| M8 | M2 | 0.8511 | 0.6842 | 0.8 | 2.5 |

These statistics describe sensitivity of rankings within this cohort.
Independent evidence would be needed to assess educational accuracy.

## Outputs

The function `run_ablation_study()` returns the ranking table and the
metrics relative to M0. It writes timestamped files in `results/ablation/`.
The Excel workbook has five sheets, each also available as a CSV.

- `rankings` and `scores` contain one row per learner and one column per variant.
- `metrics_vs_M0` contains the twelve comparisons for Table 26.
- `M8_vs_M2` contains the separate comparison with global TODIM.
- `submodel_agreement` contains the pairwise component correlations.

The PNG and SVG figures show the ranks and correlations with M0. Use
`make_figures=False` in Python to produce just the tables. Run
`python -m unittest discover -s tests -v` to check the results.
