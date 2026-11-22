#!/usr/bin/env python3
"""Solve the Best-Worst Method (BWM) linear model for criteria weights.

The comparison vectors (best-to-others and others-to-worst) reproduce the
model of the original study: criterion 1 is the best criterion and criterion
2 is the worst criterion.  The 2n - 3 = 9 preference constraints are

    |w_i - a_ij * w_j| <= MMSV,

and the objective minimises MMSV (the maximum absolute deviation).

PuLP is used with whichever bundled/external solver is available (CBC or
GLPK).  The resulting weights should agree with
``todim_multimoora.config.COMPREHENSIVE_WEIGHTS`` to four decimal places.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pulp
from pulp import GLPK_CMD, PULP_CBC_CMD, LpMinimize, LpProblem, LpVariable, lpSum

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from todim_multimoora import config  # noqa: E402

BEST, WORST = 0, 1
A_B = [1, 5, 3, 2, 4, 2]  # best-to-others:  a_Bj
A_W = [5, 1, 2, 4, 3, 2]  # others-to-worst: a_jW
N_CRITERIA = len(A_B)

if A_B[WORST] != A_W[BEST]:
    raise ValueError(f"a_BW mismatch: A_B[W]={A_B[WORST]} vs A_W[B]={A_W[BEST]}")

# (i, j, a_ij): |w_i - a_ij * w_j| <= MMSV constraints.
CONSTRAINT_PAIRS = (
    [(BEST, j, a) for j, a in enumerate(A_B) if j != BEST]
    + [(j, WORST, a) for j, a in enumerate(A_W) if j not in (BEST, WORST)]
)


def _select_solver():
    """Return the first available PuLP solver (CBC preferred, then GLPK)."""
    available = set(pulp.listSolvers(onlyAvailable=True))
    for name, solver_class in (("PULP_CBC_CMD", PULP_CBC_CMD), ("GLPK_CMD", GLPK_CMD)):
        if name in available:
            return solver_class(msg=False)
    raise RuntimeError(
        "No PuLP MILP solver is available.  Install GLPK (and add glpsol to "
        "PATH) or use a PuLP build that bundles CBC, then rerun this script."
    )


def solve_bwm(n_criteria: int = N_CRITERIA) -> tuple[list[float], float]:
    """Solve the BWM linear programming model; return (weights, MMSV)."""
    if n_criteria != N_CRITERIA:
        raise ValueError(
            f"the comparison vectors define {N_CRITERIA} criteria, got {n_criteria}"
        )

    problem = LpProblem("WeightOptimization", LpMinimize)
    weights = [LpVariable(f"w_{j}", lowBound=0, upBound=1) for j in range(n_criteria)]
    mmsv = LpVariable("MMSV", lowBound=0)

    for i, j, a_ij in CONSTRAINT_PAIRS:
        problem += weights[i] - a_ij * weights[j] <= mmsv
        problem += -weights[i] + a_ij * weights[j] <= mmsv

    problem += lpSum(weights) == 1
    problem += mmsv
    problem.solve(_select_solver())

    if pulp.LpStatus[problem.status] != "Optimal":
        raise RuntimeError(f"BWM model was not solved to optimality: {problem.status}")

    solution = [float(variable.value()) for variable in weights]
    return solution, float(mmsv.value())


def main() -> None:
    weights, mmsv = solve_bwm()
    print("Final Weights:")
    for j, value in enumerate(weights):
        print(f"w_{j}: {value:.4f}")
    print(f"MMSV (consistency): {mmsv:.4f}")

    reported = list(config.COMPREHENSIVE_WEIGHTS)
    deviation = max(abs(a - b) for a, b in zip(weights, reported))
    matches = [round(value, 4) for value in weights] == [
        round(value, 4) for value in reported
    ]
    print(f"Comprehensive weights in config.py: {reported}")
    print(f"max |deviation| = {deviation:.2e}; matches to 4 dp: {matches}")


if __name__ == "__main__":
    main()
