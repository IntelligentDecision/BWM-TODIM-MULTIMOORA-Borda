"""Regression tests pinning the published numbers of the framework.

Run from the project root with::

    python -m unittest discover -s tests -v

Every test writes its artefacts to a temporary directory, so the tests never
touch ``results/`` or the canonical comparison files.
"""

from __future__ import annotations

import shutil
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (PROJECT_ROOT / "src", PROJECT_ROOT / "analysis" / "comparison"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from todim_multimoora import run_ablation_study, run_aggregation_comparison, run_framework

ARTIFACTS_ROOT = PROJECT_ROOT / "tests" / "_artifacts"


def _fresh_artifact_dir(name: str) -> Path:
    """Create an empty output directory under ``tests/_artifacts``.

    The DSH sandbox denies writes to the system temporary directory, so the
    tests keep their artefacts inside the project instead.
    """
    path = ARTIFACTS_ROOT / name
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    return path


class FrameworkRegressionTest(unittest.TestCase):
    """Pin the final ranking and Borda scores of the full framework."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.result = run_framework()

    def test_learner_count(self) -> None:
        self.assertEqual(len(self.result.borda_values), 20)
        self.assertEqual(len(self.result.dominance_matrix), 20)

    def test_final_ranking_matches_paper(self) -> None:
        expected = [12, 11, 2, 14, 17, 13, 18, 1, 9, 15, 19, 3, 7, 16, 4, 6, 10, 8, 5, 20]
        self.assertEqual(self.result.borda_rankings, expected)

    def test_top_and_bottom_scores(self) -> None:
        self.assertEqual(self.result.sorted_borda[0], ("Stud8", 0.0693))
        self.assertEqual(self.result.sorted_borda[-1], ("Stud20", -0.0343))

    def test_classification_is_complete(self) -> None:
        labels = sum(
            1 for learners in self.result.classification.values() for _ in learners
        )
        self.assertEqual(labels, 20)


class AblationRegressionTest(unittest.TestCase):
    """Pin the ablation metrics of Table 26."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.out_dir = _fresh_artifact_dir("ablation")
        cls.rankings, cls.metrics = run_ablation_study(
            output_dir=cls.out_dir, make_figures=False
        )

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.out_dir, ignore_errors=True)

    def _row(self, variant: str) -> dict:
        return {column: self.metrics.at[variant, column] for column in self.metrics}

    def test_variants_present(self) -> None:
        self.assertEqual(
            list(self.metrics.index),
            ["M1", "M2", "M3a", "M3b", "M3c", "M4", "M5", "M6", "M7a", "M7b", "M7c", "M8"],
        )

    def test_original_manuscript_mode(self) -> None:
        ranks, metrics = run_ablation_study(
            mode="manuscript", output_dir=self.out_dir, make_figures=False,
        )
        expected = {
            "M1": (0.9504, 0.8526, 1.0, 1.2),
            "M2": (0.7068, 0.5263, 0.6, 3.4),
            "M3a": (0.8947, 0.7263, 0.8, 2.0),
            "M3b": (0.9353, 0.8211, 0.8, 1.4),
            "M3c": (0.9263, 0.7895, 0.8, 1.4),
            "M4": (0.9880, 0.9474, 1.0, 0.5),
            "M5": (0.9902, 0.9630, 1.0, 0.4),
        }
        self.assertEqual(list(ranks), ["M0", *expected])
        self.assertEqual(list(metrics.index), list(expected))
        columns = ["spearman_rho", "kendall_tau", "top_5_overlap", "mean_abs_rank_change"]
        for name, values in expected.items():
            with self.subTest(name=name):
                self.assertEqual(tuple(metrics.at[name, key] for key in columns), values)
        self.assertEqual(ranks.loc[["Stud4", "Stud6", "Stud9", "Stud17"], "M5"].tolist(),
                         [13, 13, 9, 9])
        self.assertEqual(ranks["M0"].tolist(), self.rankings["M0"].tolist())
        directory = self.out_dir / "manuscript"
        self.assertFalse(list(directory.glob("*M8*")))
        with pd.ExcelFile(next(directory.glob("*.xlsx"))) as book:
            self.assertNotIn("M8_vs_M2", book.sheet_names)

    def test_reject_unknown_ablation_mode(self) -> None:
        with self.assertRaisesRegex(ValueError, "mode"):
            run_ablation_study(mode="unknown", output_dir=self.out_dir, make_figures=False)

    def test_m1_metrics(self) -> None:
        row = self._row("M1")
        self.assertEqual(row["spearman_rho"], 0.9504)
        self.assertEqual(row["kendall_tau"], 0.8526)
        self.assertEqual(row["mean_abs_rank_change"], 1.2)

    def test_m2_metrics(self) -> None:
        row = self._row("M2")
        self.assertEqual(row["spearman_rho"], 0.7068)
        self.assertEqual(row["top_5_overlap"], 0.6)

    def test_m4_score_only_fusion(self) -> None:
        row = self._row("M4")
        self.assertEqual(row["spearman_rho"], 0.9925)
        self.assertEqual(row["kendall_tau"], 0.9579)
        self.assertEqual(row["mean_abs_rank_change"], 0.3)

    def test_m5_conventional_borda(self) -> None:
        row = self._row("M5")
        self.assertEqual(row["spearman_rho"], 0.9902)
        self.assertEqual(row["kendall_tau"], 0.9630)
        self.assertEqual(row["mean_abs_rank_change"], 0.4)

    def test_weight_and_component_controls(self) -> None:
        expected = {
            "M6":  (0.8692, 0.6947, 0.8, 2.3),
            "M7a": (0.9654, 0.9158, 0.8, 0.7),
            "M7b": (0.9368, 0.8105, 1.0, 1.3),
            "M7c": (0.9895, 0.9368, 1.0, 0.6),
            "M8":  (0.6932, 0.5263, 0.6, 3.5),
        }
        columns = ["spearman_rho", "kendall_tau", "top_5_overlap", "mean_abs_rank_change"]
        for name, values in expected.items():
            with self.subTest(name=name):
                self.assertEqual(tuple(self.metrics.at[name, key] for key in columns), values)

    def test_separate_m8_vs_m2_export(self) -> None:
        workbook = next(self.out_dir.glob("ablation_results_*.xlsx"))
        control = pd.read_excel(workbook, sheet_name="M8_vs_M2", index_col=0)
        self.assertEqual(control.loc["M8", "reference"], "M2")
        self.assertEqual(control.loc["M8", "spearman_rho"], 0.8511)
        self.assertEqual(control.loc["M8", "kendall_tau"], 0.6842)
        self.assertEqual(control.loc["M8", "top_5_overlap"], 0.8)
        self.assertEqual(control.loc["M8", "mean_abs_rank_change"], 2.5)
        csv = pd.read_csv(next(self.out_dir.glob("ablation_M8_vs_M2_*.csv")), index_col=0)
        pd.testing.assert_frame_equal(control, csv)

    def test_fusion_controls_match_aggregation_study(self) -> None:
        comparison = run_aggregation_comparison(
            output_dir=self.out_dir / "comparison", make_figures=False
        )
        scores = pd.read_csv(next(self.out_dir.glob("ablation_scores_*.csv")), index_col=0)
        for variant, strategy in [("M4", "S1"), ("M5", "C1")]:
            with self.subTest(variant=variant):
                np.testing.assert_allclose(scores[variant], comparison.scores[strategy])
                self.assertEqual(
                    self.rankings[variant].tolist(), comparison.rankings[strategy].tolist()
                )
        self.assertEqual(self.rankings.loc[["Stud4", "Stud6"], "M5"].tolist(), [13.5, 13.5])
        self.assertEqual(self.rankings.loc[["Stud9", "Stud17"], "M5"].tolist(), [9.5, 9.5])

    def test_omissions_preserve_the_other_terms(self) -> None:
        scores = pd.read_csv(next(self.out_dir.glob("ablation_scores_*.csv")), index_col=0)
        rs, rp, fmf = (scores[k].to_numpy() for k in ("M3a", "M3b", "M3c"))
        rs = rs - min(rs)
        m = len(rs)
        denominator = m * (m + 1) / 2
        a = rs / np.linalg.norm(rs) * (m + 1 - self.rankings["M3a"]) / denominator
        b = -rp / np.linalg.norm(rp) * self.rankings["M3b"] / denominator
        c = fmf / np.linalg.norm(fmf) * (m + 1 - self.rankings["M3c"]) / denominator
        np.testing.assert_allclose(scores["M7a"], b + c)
        np.testing.assert_allclose(scores["M7b"], a + c)
        np.testing.assert_allclose(scores["M7c"], a + b)

    def test_weighting_controls_respect_input_and_theta(self) -> None:
        from todim_multimoora.data import RAW_DECISION_MATRIX

        # Non-default weights and a smaller input catch hard-coded six-criterion runs.
        inputs = dict(raw_matrix=[row[:3] for row in RAW_DECISION_MATRIX[:10]],
                      loss_attenuation_factor=1.25)
        inner = [0.6, 0.1, 0.3]
        uniform = [1 / 3] * 3
        ranks, _ = run_ablation_study(
            **inputs, todim_weights=inner, comprehensive_weights=[0.2, 0.3, 0.5],
            output_dir=self.out_dir / "custom", make_figures=False,
        )
        for variant, weights in [("M6", uniform), ("M8", inner)]:
            expected = run_framework(
                **inputs, todim_weights=weights, comprehensive_weights=uniform
            )
            self.assertEqual(ranks[variant].tolist(), expected.borda_rankings)
            if variant == "M8":
                self.assertEqual(ranks["M2"].tolist(), expected.ratio_rankings)

    def test_m0_ranking_is_reference(self) -> None:
        self.assertEqual(
            self.rankings["M0"].tolist(),
            run_framework().borda_rankings,
        )


class AggregationRegressionTest(unittest.TestCase):
    """Pin the aggregation comparison of Tables 22-24."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.out_dir = _fresh_artifact_dir("aggregation")
        cls.result = run_aggregation_comparison(
            output_dir=cls.out_dir, make_figures=False
        )

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.out_dir, ignore_errors=True)

    def test_proposed_ranking(self) -> None:
        self.assertEqual(
            self.result.rankings["P0"].tolist(),
            run_framework().borda_rankings,
        )

    def test_equal_weighting_is_rank_identical(self) -> None:
        self.assertEqual(
            self.result.rankings["W1"].tolist(),
            self.result.rankings["P0"].tolist(),
        )

    def test_conventional_borda_metrics(self) -> None:
        row = self.result.metrics.loc["C1"]
        self.assertEqual(row["spearman_rho"], 0.9902)
        self.assertEqual(row["kendall_tau"], 0.9630)
        self.assertEqual(row["mean_abs_rank_change"], 0.4)
        self.assertEqual(row["own_threshold_quadratic_weighted_kappa"], 0.6170)

    def test_score_only_metrics(self) -> None:
        row = self.result.metrics.loc["S1"]
        self.assertEqual(row["spearman_rho"], 0.9925)
        self.assertEqual(row["own_threshold_exact_agreement"], 0.6)

    def test_fixed_threshold_diagnostic(self) -> None:
        row = self.result.metrics.loc["C1"]
        self.assertEqual(row["fixed_threshold_quadratic_weighted_kappa"], 0.0)


class UnifiedComparisonRegressionTest(unittest.TestCase):
    """Pin the common-input method comparison and the MUL score column."""

    @classmethod
    def setUpClass(cls) -> None:
        from run_unified_sorting_comparison import run_unified_sorting_comparison

        cls.out_dir = _fresh_artifact_dir("unified")
        cls.result = run_unified_sorting_comparison(
            output_dir=cls.out_dir, update_comparison_outputs=False
        )

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.out_dir, ignore_errors=True)

    def test_rank_metrics_against_proposed(self) -> None:
        metrics = self.result["rank_metrics"]
        self.assertEqual(metrics.loc["TOD", "spearman_rho"], 0.6992)
        self.assertEqual(metrics.loc["MUL", "spearman_rho"], 0.9329)
        self.assertEqual(metrics.loc["MUL", "top_5_jaccard"], 1.0)

    def test_multimoora_score_column_is_populated(self) -> None:
        scores = self.result["scores"]["MUL"]
        self.assertFalse(scores.isna().any())
        self.assertEqual(
            scores.tolist(), self.result["rankings"]["MUL"].tolist()
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
