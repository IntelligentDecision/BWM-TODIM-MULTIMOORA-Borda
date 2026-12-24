# Legacy monolithic scripts

These two files are the original, self-contained scripts from the first
revision of this repository (author: CTBU_XuBJ).  They are kept unchanged for
provenance and to document how the refactored package was derived; they are
**not** part of the reproducible pipeline.

| File | Purpose |
|---|---|
| `TODIM_MULTIMOORA.py` | Monolithic BWM → TODIM → MULTIMOORA → Borda evaluation of the 20 learners, with console/report output into `evaluation_results/`. It still uses the earlier draft weights (`[1.0, 0.2233, 0.4433, 0.6667, 0.3333, 0.6667]` and `[0.3, 0.067, 0.133, 0.2, 0.1, 0.2]`). |
| `Solve_BWM.py` | Best–Worst-Method linear program solved with GLPK (`pulp.GLPK_CMD()`), with the comparison vectors hard-coded. |

The refactored framework in `src/todim_multimoora/` replaces these scripts and
uses the final BWM weights reported in the paper (see `config.py`).  To re-solve
the BWM model with the maintained entry point, use `scripts/solve_bwm.py`
(PuLP's bundled CBC solver; no GLPK installation required).

`analysis_exploratory/` and `docs_previous/` are the earlier working scripts,
figures and review-protocol notes.  Several of them contain hard-coded values
before the R3 data and figure correction (e.g. an old TODIMSort vector, the
incorrect 80% W2 agreement, and six rather than seven theta panels).  They are
archived for provenance only and are not imported, tested or maintained.
