# R3 results audit and correction record

This file records the data/code discrepancies found during the 24 December 2026 audit and the values implemented in version 1.2.0. It is the technical reference for the corrected manuscript tables and graphs. The final manuscript is `manuscript-R-notrack.docx`.

## 1. Core evaluation

The inputs in `data.py` (20 learners × 6 criteria) reproduce the main pipeline. The BWM weights are reported to four decimal places:

`w = [0.3374, 0.0547, 0.1337, 0.2006, 0.1003, 0.1733]`

The exact LP solution is `(111,18,44,66,33,57)/329`; its MMSV is `21/329 = 0.0638297872` and CR is `0.0277757` with `CI(5)=2.298`.

Using the four-decimal chain reproduces Tables 12–14, including `Stud9` Borda = 0.0172. The unrounded LP solution changes trailing digits of some raw intermediate scores but gives the same ranks and classifications. The main final result is:

| Item | Final value |
|---|---|
| Final rank vector (Stud1 … Stud20) | `[12, 11, 2, 14, 17, 13, 18, 1, 9, 15, 19, 3, 7, 16, 4, 6, 10, 8, 5, 20]` |
| Stud8 | Borda = 0.0693; rank 1; Level 7 (KB7) |
| Stud20 | Borda = −0.0343; rank 20; Level 1 (KB1) |
| Boundaries | `[0.0099, 0.0198, 0.0297, 0.0396, 0.0495, 0.0594, 0.0693]` |
| Level counts | `8, 5, 2, 2, 1, 1, 1` |

## 2. Aggregation-strategy comparison (Tables 23–25, Figure 13)

**Old error.** An earlier refactor divided every explicitly weighted variant by 3 relative to P0. Because Rule-01 rounds scores and boundaries to four decimals, W2(Stud2) became 0.0072905 and was labelled Level 2, producing 80%, κ=.7394 and weighted κ=.9697. The corrected implementation retains the P0 scale (component weights have arithmetic mean one). W2(Stud2)=0.021871628 exceeds the Level-2 upper boundary 0.0218 and is Level 3.

| Metric (vs P0) | C1 | S1 | W1 | W2 | W3 | W4 |
|---|---:|---:|---:|---:|---:|---:|
| Spearman ρ | .9902 | .9925 | 1.0000 | .9850 | .9970 | .9820 |
| Kendall τ-b | .9630 | .9579 | 1.0000 | .9263 | .9789 | .9368 |
| Mean absolute rank change | .4 | .3 | .0 | .6 | .2 | .4 |
| Top-5 overlap | 1 | 1 | 1 | 1 | 1 | 1 |
| Exact agreement, independent thresholds | 10% | 60% | 100% | **75%** | 70% | 80% |
| Unweighted Cohen κ | −.0227 | .5016 | 1.0000 | **.6774** | .5789 | .7368 |
| Quadratic weighted κ | .6170 | .9355 | 1.0000 | **.9621** | .9545 | .9692 |

- **Table 23** is unchanged except **W2/Stud2: Level 2 → Level 3**.
- **Table 25** keeps the independent-threshold block above. The half headed “Fixed Thresholds” was removed from the final manuscript because no common threshold vector was specified; the code therefore no longer reports that diagnostic. An earlier code-only experiment which applied P0 cutoffs to every variant yielded e.g. 5% for C1, 25% for S1, etc., and was not reproducible from a manuscript definition.
- **Figure 13(a)** must show average ranks with halves (C1: Stud4=13.5, Stud6=13.5; Stud9=9.5, Stud17=9.5), not truncate them to 13/9. **Figure 13(b)** is unchanged. **Figure 13(c)** used the incorrect W2 values and a truncated y-axis; the regenerated version uses independent thresholds on a 0–1 scale and W2 = 75%, .9621.

## 3. Benchmark comparison (Section 6.2(3), Figures 8–12)

The canonical protocol is **not** the old “unified weighted” experiment. It is the one represented by the final manuscript:

- **MUL** — original unweighted MULTIMOORA Sort (Fig. 11); its ordered result yields ranks `[12,5,2,17,11,19,14,1,15,16,8,4,10,18,7,9,6,13,3,20]`.
- **TOD** — TODIMSort with the reported BWM weights and θ=2. Its updated ranks are `[12,6,2,18,10,19,15,1,13,17,11,5,8,16,7,9,4,14,3,20]`, dominance mean .5781, class counts `1,1,3,6,7,1,1`.
- **TOP** — standalone TOPSISort-L closeness ranking: `[11,13,2,12,19,14,16,1,4.5,17,18,3,4.5,15,9,7,8,10,6,20]`. The tied scores at Stud9 and Stud13 receive average rank 4.5. Distances and closeness in Fig. 8 are correct (Stud8: dp=.094, dn=.410, closeness=.813).
- **Our** — current BTMB-Sort ranking.

Correct pairwise values:

| Pair | ρ | τ-b | reversals/190 | reversal % | Top-5 Jaccard |
|---|---:|---:|---:|---:|---:|
| MUL–TOD | .976 | .895 | 10 | 5.3 | .667 |
| MUL–TOP | .651 | .491 | 48 | 25.3 | .429 |
| MUL–Our | .723 | .558 | 42 | 22.1 | .667 |
| TOD–TOP | .714 | .533 | 44 | 23.2 | .429 |
| TOD–Our | .761 | .558 | 42 | 22.1 | .667 |
| TOP–Our | .936 | .807 | 18 | 9.5 | .429 |

**Old text to discard** (it mixed an older TOD array and an earlier 80% W2): TOP–MUL .515/29.5%, TOP–TOD .479/32.6%, Our–TOP .702/.582/20.5%, and “Top-5 .667 with every benchmark”. **Correct interpretation:** TOP agrees less with MUL and TOD than MUL and TOD agree with each other, but Our–TOP agrees more strongly than Our–MUL/Our–TOD. Our–TOP Top-5 is 3/7=.429; Our–MUL and Our–TOD are .667.

**Figure 12** must be generated from the table above. A partially edited version that updates Our/TOP but keeps the old TOD row is still wrong in nine off-diagonal cells (symmetric counted once here): ρ MUL–TOD .986→.976, TOD–TOP .720→.714, TOD–Our .770→.761; τ .926→.895, .544→.533, .568→.558; reversal 3.7→5.3, 22.6→23.2, 21.6→22.1. The Top-5 panel is unchanged.

**TOPSISort-L category counts:** BTMB-Sort 7; closeness rule 5 (S1,S3,S4,S5,S6); DTPIS rule 6 (S2–S7); DTNIS rule 6 (S1,S3–S7). The old sentence “4, 4, 3” was wrong; Figure 9 itself was already consistent with 7/5/6/6.

**Weighting statement:** the old manuscript said all four methods used the same BWM weights. This is false for the reported MUL benchmark: `MultimooraSort` has no weight argument and the numbers match its unweighted run. Final text should say: BTMB-Sort, TODIMSort and TOPSISort-L use the BWM weights; MULTIMOORA Sort is reported in its original unweighted specification. A separate weighted benchmark would be a different experiment and is not reported.

## 4. Sensitivity (Tables 14–17, Figures 5–7)

- **Theta.** `theta_sensitivity()` runs all seven values {0.1,0.2,0.5,1,2,5,10}; its scores equal Table 14 to four decimals. The old six-panel Fig. 5 omitted θ=.2; the new figure includes it. Rank and classification metrics reproduce Tables 15–16.
- **OAT.** `oat_weight_sensitivity()` runs 36 scenarios. For ties, ranks are taken with method `min`, retaining tied learners. Summary: median ρ=.99699, minimum .92180, median reversal 1.0526%, maximum 9.4737%, median accuracy 95%, minimum 65% (C1 ±20%), 36/36 keep Top-1 and Top-3. For example C1(+20%) ρ=.9857, reversal 2.6316%; C3(−20%) ρ=.9936. Using ordinal ranks for ties would give .982/.992 and is **not** the figure protocol.
- **Monte Carlo.** `monte_carlo_weight_sensitivity()` uses the four-decimal BWM weights, `default_rng(42)`, factors U(0.8,1.2), and renormalises each draw. It reproduces Table 17 and Fig. 7, including the class histogram `{50:4,55:5,60:35,65:245,70:413,75:754,80:1008,85:928,90:972,95:559,100:77}`. Key statistics: ρ mean .976726 (SD .019136), minimum .906767; reversal mean 3.8885% (max 11.5789%); accuracy mean 82.353%, SD 8.77917%; QWK mean .969948; Top-5 Jaccard mean .916671 (SD .144956, min .428571); maximum category change 0/1/2 levels = 77/4317/606; winner margin min .0047, baseline .0127. ρ≥.95 = 89.22%, Top-5 Jaccard=1 = 74.84%, accuracy≥75% = 85.96%. Using unrounded LP weights instead gives small last-digit differences (e.g. SD 8.774 vs 8.78); the manuscript values are the four-decimal chain.

## 5. Ablation (Table 26, Figure 14)

The default `run_ablation_study()` is the revised M1–M8 study and matches Table 26 (e.g. M2 ρ=.7068, τ=.5263, Top-5=.6, MARC=3.4; M8 ρ=.6932, MARC=3.5). The optional `mode="manuscript"` retains the earlier M0–M4 comparison for historical traceability only. No change to the final ablation values was required.

## 6. Code changes in v1.2.0

1. Fixed `aggregation.py`: retain P0 scale for component weightings; tests now pin W2 scores/classes/statistics and W1=P0.
2. Removed the unspecified fixed-threshold diagnostic from the reported aggregation output and its figure.
3. Added `sensitivity.py` and `scripts/run_sensitivity.py` implementing theta/OAT/Monte Carlo on the current pipeline.
4. Added `comparison.py` + `scripts/run_comparison.py` implementing the final manuscript benchmark protocol.
5. Moved old exploratory scripts and stale figures to `legacy/analysis_exploratory`; they are not imported or maintained.
6. Regenerated Figures 5, 8, 12 and 13 from result objects in `plotting.py`; no hard-coded stale arrays are used for these figures.
7. Removed obsolete common-input exploration from the active package, tests and docs; history remains in Git and in `legacy/`.
8. Regression tests now cover the corrected W2, final comparison matrix, seven-theta figure, OAT tie protocol and full 5,000-draw Monte Carlo distribution.
