"""Regression tests for the corrected manuscript tables, graphs and protocols."""

from __future__ import annotations

import shutil
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from todim_multimoora import config, run_framework
from todim_multimoora.comparison import compare_methods, benchmark_todimsort
from todim_multimoora.plotting import (
    aggregation_comparison,
    comparison_matrices,
    distance_closeness,
    theta_classification,
)
from todim_multimoora.sensitivity import (
    monte_carlo_weight_sensitivity,
    oat_weight_sensitivity,
    summarise_oat,
    theta_sensitivity,
)
from todim_multimoora.aggregation import run_aggregation_comparison

class CorrectedComparisonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.main = run_framework()
        cls.comparison = compare_methods(cls.main)

    def test_benchmark_rank_vectors(self) -> None:
        expected = {
            "MUL": [12, 5, 2, 17, 11, 19, 14, 1, 15, 16, 8, 4, 10, 18, 7, 9, 6, 13, 3, 20],
            "TOD": [12, 6, 2, 18, 10, 19, 15, 1, 13, 17, 11, 5, 8, 16, 7, 9, 4, 14, 3, 20],
            "TOP": [11, 13, 2, 12, 19, 14, 16, 1, 4.5, 17, 18, 3, 4.5, 15, 9, 7, 8, 10, 6, 20],
            "Our": self.main.borda_rankings,
        }
        for name, ranks in expected.items():
            self.assertEqual(self.comparison.rankings[name].tolist(), ranks, name)
        self.assertEqual(self.comparison.rankings.at["Stud9", "TOP"], 4.5)
        self.assertEqual(self.comparison.rankings.at["Stud13", "TOP"], 4.5)

    def _pair(self, a: str, b: str):
        rows = self.comparison.pairwise
        return rows.loc[rows["method_a"].eq(a) & rows["method_b"].eq(b)].iloc[0]

    def test_corrected_pairwise_metrics(self) -> None:
        # (rho, tau-b, reversals, top5 Jaccard)
        expected = {
            ("MUL", "TOD"): (0.976, 0.895, 10, 0.667),
            ("MUL", "TOP"): (0.651, 0.491, 48, 0.429),
            ("MUL", "Our"): (0.723, 0.558, 42, 0.667),
            ("TOD", "TOP"): (0.714, 0.533, 44, 0.429),
            ("TOD", "Our"): (0.761, 0.558, 42, 0.667),
            ("TOP", "Our"): (0.936, 0.807, 18, 0.429),
        }
        for (a, b), (rho, tau, reversals, j5) in expected.items():
            row = self._pair(a, b)
            self.assertAlmostEqual(row["spearman_rho"], rho, delta=0.00051)
            self.assertAlmostEqual(row["kendall_tau_b"], tau, delta=0.00051)
            self.assertEqual(row["reversals"], reversals)
            self.assertAlmostEqual(row["top5_jaccard"], j5, delta=0.00051)
        self.assertEqual(self.comparison.matrices["reversal"].at["Our", "TOP"], 18 / 190 * 100)
        np.testing.assert_array_equal(np.diag(self.comparison.matrices["reversal"]), np.zeros(4))
        self.assertAlmostEqual(self.comparison.matrices["top5"].at["Our", "TOP"], 3 / 7)

    def test_topsis_category_counts_and_distances(self) -> None:
        counts = self.comparison.top_category_counts.set_index("method")["occupied_categories"].to_dict()
        self.assertEqual(counts["BTMB-Sort (P0)"], 7)
        self.assertEqual(counts["TOP-Closeness"], 5)
        self.assertEqual(counts["TOP-DTPIS"], 6)
        self.assertEqual(counts["TOP-DTNIS"], 6)
        d = self.comparison.top_distances
        self.assertEqual(d.loc["Stud8", "Closeness"], 0.813)
        self.assertEqual(d.loc["Stud20", "Closeness"], 0.117)

    def test_todimsort_uses_current_bwm_weights(self) -> None:
        tod = benchmark_todimsort()
        self.assertAlmostEqual(float(tod["Dominance"].mean()), 0.5781, delta=0.000051)
        self.assertEqual(tod["Class"].value_counts().sort_index().tolist(), [1, 1, 3, 6, 7, 1, 1])
        self.assertEqual(tod["Rank"].tolist(), self.comparison.rankings["TOD"].tolist())

    def test_corrected_figures_use_the_right_series(self) -> None:
        plots = __import__("todim_multimoora.plotting", fromlist=["_plt"])._plt()
        try:
            fig = comparison_matrices(self.comparison)
            self.assertAlmostEqual(fig.axes[0].images[0].get_array()[2, 3], .9356901752342097)
            self.assertAlmostEqual(fig.axes[2].images[0].get_array()[2, 3], 18 / 190 * 100)
            fig = distance_closeness(self.comparison, self.main)
            np.testing.assert_allclose(fig.axes[0].lines[3].get_ydata(), self.main.borda_values)
            self.assertEqual(fig.axes[0].lines[3].get_label(), "TODIM_MULTIMOORA")
        finally:
            plots.close("all")

    def test_theta_figure_has_all_seven_panels(self) -> None:
        plots = __import__("todim_multimoora.plotting", fromlist=["_plt"])._plt()
        try:
            theta = theta_sensitivity()
            self.assertEqual(list(theta.scores.columns), ["0.1", "0.2", "0.5", "1", "2", "5", "10"])
            fig = theta_classification(theta)
            self.assertEqual(len(fig.axes), 8)
            titles = [ax.get_title() for ax in fig.axes[:7]]
            self.assertIn("θ = 0.2", titles[1])
        finally:
            plots.close("all")


class CorrectedSensitivityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.theta = theta_sensitivity()
        cls.oat = oat_weight_sensitivity()

    def test_theta_scores_match_table14_rounded_chain(self) -> None:
        self.assertEqual(self.theta.scores.shape, (20, 7))
        self.assertEqual(self.theta.scores["2"].tolist(), run_framework().borda_values)
        expected_rows = {
            "Stud1": [.0133, .0146, .0148, .0137, .0102, .0093, .0086],
            "Stud9": [.0159, .0160, .0152, .0155, .0172, .0220, .0244],
            "Stud20": [-.0345, -.0345, -.0345, -.0344, -.0343, -.0340, -.0337],
        }
        for learner, values in expected_rows.items():
            np.testing.assert_allclose(self.theta.scores.loc[learner].to_numpy(float), values, atol=5.1e-5)

    def test_theta_classification_and_rank_summaries(self) -> None:
        self.assertEqual(
            self.theta.classification_metrics["classification_agreement_percent"].round(8).tolist(),
            [75, 75, 80, 80, 100, 90, 75],
        )
        self.assertEqual(
            self.theta.classification_metrics["maximum_category_change"].tolist(), [2, 1, 1, 1, 0, 1, 1]
        )
        self.assertEqual(self.theta.rank_metrics["rank_reversal_number"].tolist(), [10, 11, 9, 4, 0, 3, 5])
        self.assertEqual(self.theta.labels.loc["Stud19"].tolist(), ["KB3", "KB3", "KB3", "KB3", "KB4", "KB4", "KB4"])

    def test_oat_summary_and_tie_sensitive_cells(self) -> None:
        summary = summarise_oat(self.oat)
        self.assertEqual(summary["total_scenarios"], 36)
        self.assertAlmostEqual(summary["min_spearman"], 0.9218045112781955)
        self.assertAlmostEqual(summary["median_reversal_percent"], 1.0526315789473684)
        self.assertAlmostEqual(summary["max_reversal_percent"], 9.473684210526317)
        self.assertEqual(summary["min_classification_agreement_percent"], 65.0)
        self.assertEqual(summary["median_classification_agreement_percent"], 95.0)
        self.assertEqual(summary["scenarios_with_top1_top3_identical"], 36)
        # Fig. 6 used average/min ranks for ties; ordinal ranks would give .982/.992 here.
        c1_plus = self.oat[(self.oat.criterion == "C1") & (self.oat.relative_change_percent == 20)].iloc[0]
        c3_minus = self.oat[(self.oat.criterion == "C3") & (self.oat.relative_change_percent == -20)].iloc[0]
        self.assertEqual(round(float(c1_plus["spearman_rho"]), 3), .986)
        self.assertEqual(round(float(c3_minus["spearman_rho"]), 3), .994)
        self.assertEqual(round(float(c1_plus["rank_reversal_frequency_percent"]), 2), 2.63)


class FullMonteCarloRegressionTest(unittest.TestCase):
    """One full 5,000-draw run pins Table 17 and Figure 7 (about one minute)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.mc = monte_carlo_weight_sensitivity()

    def test_table17_summary(self) -> None:
        s = self.mc.summary.round(4)
        expected = {
            "spearman_rho": [.9767, .0191, .9068, .9368, .9642, .9820, .9925, .9974, 1.0000],
            "kendall_tau_b": [.9218, .0458, .7684, .8316, .8947, .9263, .9579, .9868, 1.0000],
            "rank_reversal_frequency_percent": [3.89, 2.28, 0, .53, 2.11, 3.68, 5.26, 8.42, 11.58],
            "mean_absolute_rank_change": [.66, .35, 0, .15, .40, .60, .90, 1.30, 1.80],
            "maximum_rank_change": [3.06, 1.47, 0, 1, 2, 3, 4, 5, 6],
            "top5_jaccard": [.9167, .1450, .4286, .6667, .8333, 1, 1, 1, 1],
            "classification_agreement_percent": [82.353, 8.7792, 50, 65, 75, 85, 90, 95, 100],
            "adjusted_rand_index": [.7305, .1194, .5150, .5451, .6334, .7072, .8167, .9529, 1],
            "normalized_mutual_information": [.8121, .0771, .6576, .7011, .7560, .8052, .8674, .9488, 1],
            "quadratic_weighted_kappa": [.9699, .0178, .9030, .9338, .9609, .9710, .9844, .9921, 1],
            "maximum_category_change": [1.11, .35, 0, 1, 1, 1, 1, 2, 2],
            "winner_score_margin": [.0130, .0024, .0047, .0095, .0110, .0125, .0152, .0170, .0195],
        }
        cols = ["mean", "sd", "min", "p5", "p25", "p50", "p75", "p95", "max"]
        for metric, values in expected.items():
            actual = s.loc[metric, cols].astype(float).tolist()
            digits = 2 if metric in (
                "rank_reversal_frequency_percent", "mean_absolute_rank_change",
                "maximum_rank_change", "maximum_category_change",
            ) else 4
            for got, want in zip(actual, values):
                self.assertAlmostEqual(got, want, delta=(0.0051 if digits == 2 else 0.00051), msg=f"{metric}: {got} vs {want}")

    def test_figure7_class_histogram_and_narrative(self) -> None:
        hist = self.mc.class_histogram.set_index("classification_agreement_percent")
        self.assertEqual(hist["simulations"].to_dict(), {50: 4, 55: 5, 60: 35, 65: 245, 70: 413, 75: 754, 80: 1008, 85: 928, 90: 972, 95: 559, 100: 77})
        self.assertEqual(self.mc.draws["winner"].value_counts().to_dict(), {"Stud8": 5000})
        self.assertEqual((self.mc.draws["maximum_category_change"] == 0).sum(), 77)
        self.assertEqual((self.mc.draws["maximum_category_change"] == 1).sum(), 4317)
        self.assertEqual((self.mc.draws["maximum_category_change"] == 2).sum(), 606)
        self.assertAlmostEqual((self.mc.draws["spearman_rho"] >= .95).mean() * 100, 89.22, places=2)
        self.assertAlmostEqual((self.mc.draws["top5_jaccard"] == 1).mean() * 100, 74.84, places=2)
        self.assertAlmostEqual((self.mc.draws["classification_agreement_percent"] >= 75).mean() * 100, 85.96, places=2)
        self.assertAlmostEqual(float(self.mc.draws["winner_score_margin"].min()), .0047, places=4)
        self.assertEqual(self.mc.retention.loc[0, "retention_rate"], .4806)
        self.assertEqual(self.mc.retention.loc[15, "retention_rate"], .861)


if __name__ == "__main__":
    unittest.main(verbosity=2)
