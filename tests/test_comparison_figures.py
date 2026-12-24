"""Verify the calculations represented by the artists in Figures 8–13."""
import ast
from contextlib import redirect_stdout
import io
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.stats import kendalltau, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis" / "comparison"))

from paper_comparison import EXAMPLE, calculate
import paper_plots as plots


class ComparisonFigureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = calculate()

    def tearDown(self):
        plots.plt.close("all")

    def test_distances_and_levels_match_the_unmodified_example(self):
        output = io.StringIO()
        with redirect_stdout(output):
            runpy.run_path(str(EXAMPLE), run_name="__main__")
        groups = [ast.literal_eval(line) for line in output.getvalue().splitlines()
                  if line.startswith("{'S")]
        self.assertEqual(len(groups), 3)
        fig8 = plots.distances(self.data)
        fig9 = plots.classifications(self.data)
        curves = [fig8.axes[1].lines[0], *fig8.axes[0].lines]
        for j, (key, labels) in enumerate(zip(("TOP-C", "TOP-DP", "TOP-DN"), groups)):
            points = fig9.axes[j+1].collections[0].get_offsets()
            self.assertEqual(sum(map(len, labels.values())), len(points))
            for label, rows in labels.items():
                for name, value in rows:
                    i = int(name[4:]) - 1
                    self.assertEqual(curves[j].get_ydata()[i], value)
                    raw = int(label[1:])
                    expected = len(labels) + 1 - raw if key == "TOP-DP" else raw
                    self.assertEqual(points[i, 1], expected)
        np.testing.assert_allclose([p.get_height() for p in fig8.axes[2].patches], self.data["scores"].P0)
        np.testing.assert_array_equal(fig9.axes[0].collections[0].get_offsets()[:, 1], self.data["levels"].P0)

    def test_tod_and_mul_keep_learner_alignment(self):
        ranks = self.data["ranks"]
        order = ranks.TOD.sort_values(kind="stable").index
        ax = plots.todim(self.data).axes[0]
        self.assertEqual([t.get_text() for t in ax.get_xticklabels()], [s[4:] for s in order])
        np.testing.assert_allclose(ax.lines[0].get_ydata(), self.data["scores"].loc[order, "TOD"])
        self.assertEqual([int(t.get_text()) for t in ax.texts], self.data["levels"].loc[order, "TOD"].tolist())
        ax = plots.multimoora(self.data).axes[0]
        order = [t.get_text() for t in ax.get_yticklabels()]
        np.testing.assert_array_equal(ax.images[0].get_array()[:, -1], ranks.loc[order, "MUL"])
        np.testing.assert_array_equal(ax.images[0].get_array(), self.data["MUL_components"].loc[order])

    def test_pair_panels_against_independent_rank_calculations(self):
        axes = plots.pairwise(self.data).axes
        names = [t.get_text() for t in axes[0].get_xticklabels()]
        self.assertEqual(names, ["MUL", "TOD", "TOP-C", "P0"])
        for i, name in enumerate(names):
            for j, other in enumerate(names):
                a, b = (self.data["ranks"][key].to_numpy() for key in (name, other))
                x, y = np.triu_indices(len(a), 1)
                inverse = np.mean((a[x]-a[y]) * (b[x]-b[y]) < 0)
                ta, tb = (set(np.where(r <= np.sort(r)[4])[0]) for r in (a, b))
                expected = [spearmanr(a, b).statistic, kendalltau(a, b).statistic,
                            100*inverse, len(ta & tb) / len(ta | tb)]
                for ax, value in zip(axes, expected):
                    self.assertAlmostEqual(ax.images[0].get_array()[i, j], value, delta=.000051)
        self.assertEqual(self.data["ranks"].at["Stud9", "TOP-C"], 4.5)
        self.assertEqual(self.data["pairs"].at[("TOP-C", "P0"), "reversals"], 18)

    def test_aggregation_bars_match_counts_in_seven_levels(self):
        ranks, corr, bars = plots.aggregation(self.data).axes
        np.testing.assert_array_equal(ranks.images[0].get_array(), self.data["aggregation_ranks"])
        metrics = self.data["aggregation_metrics"]
        np.testing.assert_allclose(corr.lines[0].get_ydata(), metrics.spearman_rho)
        np.testing.assert_allclose(corr.lines[1].get_ydata(), metrics.kendall_tau)
        self.assertEqual(bars.get_ylim()[0], 0)
        for group, key in zip(bars.containers, ("aggregation_levels", "fixed_levels")):
            table = self.data[key]
            self.assertTrue(table.isin([f"Level{i}" for i in range(1, 8)]).all().all())
            expected = table[metrics.index].eq(table.P0, axis=0).mean() * 100
            np.testing.assert_allclose([p.get_height() for p in group], expected)
        self.assertEqual(metrics.loc["C1", "fixed_threshold_exact_agreement"], .05)
        self.assertEqual(metrics.loc["S1", "fixed_threshold_exact_agreement"], .25)

    def test_changed_input_propagates_to_artists(self):
        # Reverse only the standalone inputs in a scratch copy.
        with TemporaryDirectory() as folder:
            copy = Path(folder) / EXAMPLE.name
            text = EXAMPLE.read_text(encoding="utf-8")
            copy.write_text(text.replace("ndm = data_prepare(", "dm = dm[::-1]\nndm = data_prepare("),
                            encoding="utf-8")
            with self.assertWarnsRegex(UserWarning, "differs from the current dominance matrix"):
                changed = calculate(example=copy)
        original = self.data
        np.testing.assert_array_equal(plots.distances(changed).axes[1].lines[0].get_ydata(),
                                      original["scores"]["TOP-C"].to_numpy()[::-1])
        np.testing.assert_array_equal(plots.classifications(changed).axes[1].collections[0].get_offsets()[:, 1],
                                      original["levels"]["TOP-C"].to_numpy()[::-1])
        before = plots.pairwise(original).axes[0].images[0].get_array()
        after = plots.pairwise(changed).axes[0].images[0].get_array()
        self.assertNotEqual(before[2, 3], after[2, 3])
        np.testing.assert_array_equal(original["ranks"][["P0", "TOD", "MUL"]],
                                      changed["ranks"][["P0", "TOD", "MUL"]])

    def test_protocols_and_boundary_ties(self):
        standalone = self.data["pairs"].loc[("TOP-C", "P0")]
        self.assertEqual(standalone.rho, .9357)
        self.assertEqual(standalone.J5, .4286)
        for key, rho, j5 in [("same_input", .9583, .5714), ("unified", .9519, 1.)]:
            row = calculate(key)["pairs"].loc[("TOP-C", "P0")]
            self.assertEqual(row.rho, rho)
            self.assertEqual(row.J5, j5)


if __name__ == "__main__":
    unittest.main()
