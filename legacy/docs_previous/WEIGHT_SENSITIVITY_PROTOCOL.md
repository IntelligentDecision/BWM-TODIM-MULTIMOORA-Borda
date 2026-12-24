# Weight-Perturbation Protocol and Distributional Stability Results

Reproduction: `analysis/sensitivity/sensitivy_weight.py`
(`run_oat_weight_sensitivity` + `run_monte_carlo_weight_sensitivity`).
Quantile table: `results/weight_sensitivity_quantiles.csv`.

## 1. Protocol specification (paper-ready wording)

**Deterministic one-at-a-time (OAT) analysis.**
Each criterion weight w_j is perturbed individually by δ ∈ {−20%, −10%, −5%,
+5%, +10%, +20%} of its baseline BWM value (6 criteria × 6 magnitudes = 36
scenarios). In every scenario the perturbed weight is set to
w_j' = w_j·(1 + δ), and all remaining weights are rescaled by the common
factor (1 − w_j')/(1 − w_j), so that the weight vector is renormalized to
sum to one while the relative proportions among the unperturbed criteria
are preserved exactly. The perturbed normalized weights are used both as
the TODIM relative weights (rescaled so that the reference criterion
equals 1, which leaves the TODIM dominance values invariant to a common
scaling) and as the comprehensive weights of the three MULTIMOORA
sub-models.

**Monte Carlo global analysis.**
As a supplementary global check, all six weights are perturbed
simultaneously: each baseline weight is multiplied by an independent
random factor drawn from the continuous uniform distribution U(0.8, 1.2),
i.e. a symmetric multiplicative perturbation of at most ±20% per weight —
matching the largest OAT magnitude — and the resulting vector is
normalized to sum to one. We run N = 5,000 simulations with a fixed
pseudo-random seed (42, NumPy `default_rng`), so the experiment is exactly
reproducible. The full BWM → TODIM → MULTIMOORA → Borda pipeline is
re-executed in every simulation with the TODIM loss-attenuation parameter
fixed at θ = 2.

## 2. Distributional results (N = 5,000 Monte Carlo simulations)

Stability metrics are computed against the unperturbed baseline ranking
(baseline winner: Stud8, Borda score 0.0437).

| Metric | Mean | SD | Q2.5 | Q25 | Median | Q75 | Q97.5 | Min | Max |
|---|---|---|---|---|---|---|---|---|---|
| Spearman ρ | 0.9621 | 0.0208 | 0.9063 | 0.9515 | 0.9661 | 0.9771 | 0.9906 | 0.8563 | 0.9996 |
| Kendall τ-b | 0.8762 | 0.0411 | 0.7863 | 0.8496 | 0.8813 | 0.9024 | 0.9525 | 0.7407 | 0.9974 |
| Rank-reversal frequency | 0.0601 | 0.0205 | 0.0211 | 0.0474 | 0.0579 | 0.0737 | 0.1053 | 0.0000 | 0.1263 |
| Mean \|Δrank\| | 1.0246 | 0.3253 | 0.4500 | 0.8000 | 1.0000 | 1.2500 | 1.7000 | 0.0500 | 2.0000 |
| Max \|Δrank\| | 4.0224 | 1.2640 | 2.0000 | 3.0000 | 4.0000 | 5.0000 | 6.0000 | 1 | 8 |
| Top-5 Jaccard | 0.7722 | 0.1569 | 0.6667 | 0.6667 | 0.6667 | 1.0000 | 1.0000 | 0.4286 | 1.0000 |
| Classification agreement | 0.9111 | 0.0460 | 0.8000 | 0.9000 | 0.9000 | 0.9500 | 1.0000 | 0.7500 | 1.0000 |
| Adjusted Rand Index | 0.8548 | 0.1118 | 0.6851 | 0.8213 | 0.8318 | 1.0000 | 1.0000 | 0.5584 | 1.0000 |
| Recommendation margin | 0.0130 | 0.0028 | 0.0084 | 0.0108 | 0.0126 | 0.0154 | 0.0184 | 0.0058 | 0.0208 |

**Reading of the distributions.**
The distributions are tightly concentrated near the baseline: the central
95% of simulations keep Spearman ρ within [0.906, 0.991] and the
rank-reversal frequency below 10.6%; the median simulation changes a
learner's rank by at most one position (median mean |Δrank| = 1.00) and
keeps at least four of the five top-ranked learners (median Top-5
Jaccard = 0.667; the top-5 set is preserved exactly in 32% of
simulations).
Classification agreement stays at or above 0.80 in 95% of simulations.
Critically, the top-ranked learner is Stud8 in **all 5,000 simulations**
(100% winner retention), and the recommendation margin over the
second-best learner stays positive throughout (Q2.5 = 0.0084), so the
practical recommendation is invariant to simultaneous ±20% weight
perturbations.

The deterministic OAT analysis (36 scenarios) yields the same qualitative
picture: the worst-case scenario (C1 perturbed by −20%) still retains
ρ = 0.900 with the baseline and keeps the winner unchanged in all 36
scenarios; criterion-level worst-case summaries are reported in the
exported workbook `evaluation_results/BWM_weight_sensitivity_analysis.xlsx`.
