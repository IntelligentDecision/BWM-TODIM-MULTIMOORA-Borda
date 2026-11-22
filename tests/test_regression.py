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
    """Pin the ablation metrics of Table 25."""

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
        return self.metrics.loc[variant].to_dict()

    def test_variants_present(self) -> None:
        self.assertEqual(
            list(self.metrics.index), ["M1", "M2", "M3a", "M3b", "M3c", "M4", "M5"]
        )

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
        self.assertEqual(row["spearman_rho"], 0.9880)
        self.assertEqual(row["kendall_tau"], 0.9474)
        self.assertEqual(row["mean_abs_rank_change"], 0.5)

    def test_m5_conventional_borda(self) -> None:
        row = self._row("M5")
        self.assertEqual(row["spearman_rho"], 0.9902)
        self.assertEqual(row["kendall_tau"], 0.9630)
        self.assertEqual(row["mean_abs_rank_change"], 0.4)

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
