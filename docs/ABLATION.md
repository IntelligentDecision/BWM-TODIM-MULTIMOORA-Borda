# Ablation Study: Why Apply the MULTIMOORA Sub-models to TODIM-Derived Dominance Values?

This document answers the reviewer request:

> *Justify applying the three MULTIMOORA submodels to TODIM-derived dominance
> values rather than the original decision matrix. Compare the proposed
> framework with appropriate ablation baselines.*

All results below are reproducible with `python scripts/run_ablation.py`
(tables in `results/ablation/*.csv` / `*.xlsx`, figure
`ablation_comparison_*.png/.svg`).

## 1. Ablation design

| Variant | TODIM dominance | MULTIMOORA sub-models | Fusion | Purpose |
|---------|-----------------|-----------------------|--------|---------|
| **M0** (proposed) | ✔ | RS + RPS + FMF | Borda | Full framework |
| **M1** | ✘ (original NS matrix, vector-normalised) | RS + RPS + FMF | Borda | **Input ablation** — isolates the effect of feeding dominance values instead of the original decision matrix (equivalent to classical MULTIMOORA) |
| **M2** | ✔ | ✘ (global dominance sum only) | — | **Aggregation ablation** — classic TODIM only |
| **M3a** | ✔ | RS only | — | Sub-model ablation |
| **M3b** | ✔ | RPS only | — | Sub-model ablation |
| **M3c** | ✔ | FMF only | — | Sub-model ablation |
| **M4** | ✔ | RS + RPS + FMF | score-only fusion `RS* − RPS* + FMF*` (no rank coefficients) | Fusion-rule ablation |
| **M5** | ✔ | RS + RPS + FMF | conventional Borda rank points only | Fusion-rule ablation |

M4 uses a plain L2 normalisation for all three components (as specified for
this ablation in the paper), whereas M0 applies the min-shifted L2
normalisation to RS; M5 discards the component scores entirely and keeps only
the ranks.

## 2. Results

Rank-correlation metrics of each variant against the full framework M0
(20 learners × 6 criteria, θ = 2):

| Variant | Spearman ρ | Kendall τ | Top-5 overlap | Mean |Δrank| |
|---------|-----------|-----------|---------------|--------------|
| M1 (w/o TODIM) | 0.9504 | 0.8526 | 1.00 | 1.20 |
| M2 (TODIM only) | 0.7068 | 0.5263 | 0.60 | 3.40 |
| M3a (RS only) | 0.8947 | 0.7263 | 0.80 | 2.00 |
| M3b (RPS only) | 0.9353 | 0.8211 | 0.80 | 1.40 |
| M3c (FMF only) | 0.9263 | 0.7895 | 0.80 | 1.40 |
| M4 (score-only fusion) | 0.9880 | 0.9474 | 1.00 | 0.50 |
| M5 (conventional Borda) | 0.9902 | 0.9630 | 1.00 | 0.40 |

Pairwise agreement of the three sub-models on the dominance values:
ρ(M3a, M3b) = 0.7203, ρ(M3a, M3c) = 0.8346, ρ(M3b, M3c) = 0.8226.

Representative rank changes M1 → M0 (original matrix → dominance values):
Stud1 9 → 12, Stud2 7 → 11, Stud12 4 → 3, Stud16 10 → 6, Stud18 12 → 8.
The top performer (Stud8) and the bottom performer (Stud20) are stable,
while the midfield — where loss-averse pairwise discrimination matters
most — is reordered.

## 3. Justification

**(1) Behavioural information is lost on the original matrix.**
The TODIM dominance values encode prospect-theory loss aversion
(θ = 2): losses relative to peers are penalised more than equivalent gains
are rewarded. Applying RS/RPS/FMF directly to the original decision matrix
(variant M1) treats all criteria differences symmetrically and discards
exactly the behavioural effect the framework is designed to capture.
The observed M1–M0 discrepancy (ρ = 0.950, mean |Δrank| = 1.2) confirms
that the dominance layer is not a redundant transformation but a
material modelling decision.

**(2) Commensurability of the sub-model inputs.**
TODIM dominance values are dimensionless, pairwise and computed on a common
scale across criteria, so they can be aggregated directly by the weighted
arithmetic (RS), minimax deviation (RPS) and weighted geometric (FMF)
operators without an additional normalisation convention. In contrast,
classical MULTIMOORA on the raw matrix (M1) first requires a vector
normalisation whose arbitrary choice already perturbs the input; on
dominance values this extra degree of freedom disappears, and the FMF
positivity shift (value − min + 1) is well defined for the signed
dominance scale.

**(3) The three sub-models provide complementary, non-redundant views.**
On dominance values the pairwise sub-model correlations are only moderate
(ρ down to 0.72 between RS and RPS): RS captures the overall weighted
superiority, RPS captures the worst-case deviation from the ideal
alternative, and FMF penalises unbalanced criterion profiles
multiplicatively. No single sub-model reproduces M0 (M3a–M3c deviate from
M0 with ρ ≤ 0.94 and top-5 overlap of 0.8 for all three), so fusing them
is necessary for a robust consensus ranking.

**(4) The improved Borda fusion is not equivalent to simpler fusion rules.**
Both fusion-rule baselines are close to M0 — score-only fusion M4 gives
ρ = 0.988 with a mean displacement of 0.5 positions, and conventional Borda
M5 gives ρ = 0.990 with 0.4 positions — but neither reproduces M0's
ordering. The proposed rule combines the normalised component scores with
rank-position coefficients, which damps the influence of outlying sub-model
scores (notably the signed RPS deviations). This is the documented
fusion-rule ablation: the combination of score magnitudes and rank
positions is what yields the published consensus ranking.

**(5) MULTIMOORA triangulation dominates one-shot aggregation.**
Classic TODIM (M2) — a single weighted sum of dominance values — is the
weakest baseline (ρ = 0.707, top-5 overlap 0.60). Subjecting the
dominance matrix to three structurally different sub-models and a rank
fusion therefore contributes substantial discriminative robustness beyond
what the TODIM layer alone provides.

**Conclusion.** Each layer of the framework is empirically load-bearing:
the TODIM dominance transformation (M0 vs M1), the triple sub-model
aggregation (M0 vs M2 and M3a–c), and the improved Borda fusion
(M0 vs M4 and M5) each change the final ranking in a systematic,
non-trivial way, and only their combination yields the proposed consensus
result.
