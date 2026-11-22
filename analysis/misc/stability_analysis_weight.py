"""
Criterion dependence / redundancy analysis on a group evaluation matrix.

Rows = alternatives (learners), columns = criteria (numeric values in [0, 6],
i.e. 2-tuple linguistic terms already converted via Delta^-1).

Modules (each can be used independently):
  1. correlation_tables      Spearman / Pearson / Kendall + p-values
  2. collinearity_diagnostics VIF, eigenvalues, PCA variance, condition number
  3. weighted_redundancy     R = sum_{i<j} w_i w_j |rho_ij|  (needs BWM weights)
  4. critic_weights          data-driven weights, for sensitivity comparison
  5. leave_one_out           rank stability when a criterion is removed
  6. plot_heatmap            correlation heatmap

Dependencies: numpy, pandas, scipy, matplotlib (matplotlib only for the plot)
"""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr

# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
CRITERIA = ["C1", "C2", "C3", "C4", "C5", "C6"]
# Optional readable names (order must match the columns)
CRITERIA_NAMES = {
    "C1": "Knowledge mastery",
    "C2": "Learning progress",
    "C3": "Error types & reflection",
    "C4": "Dynamic feedback",
    "C5": "Engagement & initiative",
    "C6": "Long-term outcomes",
}

DATA = [
    [2.72, 0.23, 2.27, 5.44, 3.45, 5.28],
    [2.31, 0.43, 4.37, 4.57, 6.00, 5.39],
    [5.25, 4.42, 6.00, 6.00, 0.44, 4.29],
    [5.21, 1.22, 3.18, 0.29, 1.13, 2.19],
    [1.48, 4.84, 5.34, 0.22, 2.27, 4.19],
    [4.15, 0.38, 2.27, 3.76, 1.18, 0.43],
    [1.31, 5.37, 0.40, 6.00, 2.32, 1.45],
    [6.00, 3.75, 4.46, 4.44, 6.00, 3.25],
    [6.00, 1.21, 5.20, 5.24, 0.43, 0.41],
    [2.44, 0.26, 6.00, 1.39, 3.31, 1.28],
    [0.44, 2.12, 3.40, 2.47, 3.49, 6.00],
    [4.38, 1.21, 4.72, 4.43, 3.19, 3.46],
    [6.00, 1.22, 2.20, 5.40, 6.00, 0.16],
    [4.44, 1.34, 1.28, 0.23, 5.30, 1.20],
    [3.29, 0.43, 2.23, 6.00, 5.47, 5.46],
    [6.00, 2.26, 1.22, 3.30, 4.50, 1.21],
    [5.39, 4.46, 2.46, 0.33, 3.17, 6.00],
    [5.19, 1.24, 5.30, 1.25, 1.14, 2.40],
    [5.23, 5.31, 6.00, 3.44, 0.31, 2.42],
    [0.21, 1.38, 0.30, 0.39, 1.12, 1.30],
]


def load_matrix(path=None):
    """Load from CSV (first column = alternative id, header = criteria) or use DATA."""
    if path:
        return pd.read_csv(path, index_col=0)
    idx = [f"Stud{i}" for i in range(1, len(DATA) + 1)]
    return pd.DataFrame(DATA, index=idx, columns=CRITERIA)


# ----------------------------------------------------------------------
# 1. Correlation tables
# ----------------------------------------------------------------------
def _pairwise(df, func):
    cols = df.columns
    r = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
    p = pd.DataFrame(np.zeros((len(cols), len(cols))), index=cols, columns=cols)
    for a, b in combinations(cols, 2):
        stat, pval = func(df[a], df[b])
        r.loc[a, b] = r.loc[b, a] = stat
        p.loc[a, b] = p.loc[b, a] = pval
    return r, p


def correlation_tables(df):
    """Return dict of (r, p) tuples for spearman / pearson / kendall."""
    return {
        "spearman": _pairwise(df, spearmanr),
        "pearson": _pairwise(df, pearsonr),
        "kendall": _pairwise(df, kendalltau),
    }


def summarize_correlation(r, p):
    """Range, mean |r|, strongest pair, number of significant pairs (alpha=.05)."""
    pairs = [(a, b, r.loc[a, b], p.loc[a, b]) for a, b in combinations(r.columns, 2)]
    abs_r = np.array([abs(x[2]) for x in pairs])
    top = max(pairs, key=lambda x: abs(x[2]))
    return {
        "min": min(x[2] for x in pairs),
        "max": max(x[2] for x in pairs),
        "mean_abs": abs_r.mean(),
        "strongest_pair": (top[0], top[1], top[2], top[3]),
        "n_sig_0.05": sum(x[3] < 0.05 for x in pairs),
        "n_pairs": len(pairs),
    }


# ----------------------------------------------------------------------
# 2. Collinearity diagnostics
# ----------------------------------------------------------------------
def collinearity_diagnostics(df):
    """VIF (via inverse of the Pearson correlation matrix), eigen/PCA, condition number."""
    R = np.corrcoef(df.values, rowvar=False)
    vif = pd.Series(np.diag(np.linalg.inv(R)), index=df.columns, name="VIF")
    eig = np.sort(np.linalg.eigvalsh(R))[::-1]
    ratio = eig / eig.sum()
    return {
        "VIF": vif,
        "eigenvalues": eig,
        "explained_ratio": ratio,
        "cumulative_ratio": np.cumsum(ratio),
        "condition_number": eig.max() / eig.min(),
    }


# ----------------------------------------------------------------------
# 3. Weighted redundancy index
# ----------------------------------------------------------------------
def weighted_redundancy(rho, weights):
    """
    R      = sum_{i<j} w_i w_j |rho_ij|
    R_norm = R / sum_{i<j} w_i w_j   (weight-averaged |rho|; comparable across weight sets)
    `weights` : array-like aligned with rho's columns, summing to 1 (e.g. BWM weights).
    """
    w = np.asarray(weights, dtype=float)
    cols = list(rho.columns)
    num = den = 0.0
    for i, j in combinations(range(len(cols)), 2):
        num += w[i] * w[j] * abs(rho.iloc[i, j])
        den += w[i] * w[j]
    return {"R": num, "R_norm": num / den}


# ----------------------------------------------------------------------
# 4. CRITIC weights (sensitivity comparison only; benefit-type criteria)
# ----------------------------------------------------------------------
def critic_weights(df):
    X = df.values.astype(float)
    rng = X.max(axis=0) - X.min(axis=0)
    Z = (X - X.min(axis=0)) / np.where(rng == 0, 1, rng)
    sigma = Z.std(axis=0, ddof=1)
    R = np.corrcoef(Z, rowvar=False)
    info = sigma * (1 - R).sum(axis=0)
    return pd.Series(info / info.sum(), index=df.columns, name="CRITIC")


# ----------------------------------------------------------------------
# 5. Rank stability
# ----------------------------------------------------------------------
def default_rank_fn(df, weights):
    """
    PLACEHOLDER: weighted-sum score. Replace with your own pipeline
    (TODIM / MULTIMOORA / Borda) returning a score Series where larger = better.
    Signature: rank_fn(df, weights) -> pd.Series indexed like df.
    """
    w = np.asarray(weights, dtype=float)
    return pd.Series(df.values @ (w / w.sum()), index=df.index)


def compare_scores(score_a, score_b):
    """Kendall tau and Spearman rho between two score vectors (rank agreement)."""
    return {
        "kendall_tau": kendalltau(score_a, score_b)[0],
        "spearman_rho": spearmanr(score_a, score_b)[0],
    }


def leave_one_out(df, weights, rank_fn=default_rank_fn, topk=3):
    """
    Remove each criterion in turn, renormalise remaining weights, recompute scores,
    and compare with the baseline ranking (tau, rho, Top-k overlap).
    """
    w = pd.Series(np.asarray(weights, dtype=float), index=df.columns)
    base = rank_fn(df, w.values)
    base_top = set(base.nlargest(topk).index)
    rows = []
    for c in df.columns:
        keep = [x for x in df.columns if x != c]
        w2 = w[keep] / w[keep].sum()
        s = rank_fn(df[keep], w2.values)
        row = {"removed": c, **compare_scores(base, s)}
        row[f"top{topk}_overlap"] = len(base_top & set(s.nlargest(topk).index))
        rows.append(row)
    return pd.DataFrame(rows).set_index("removed")


# ----------------------------------------------------------------------
# 6. Plot
# ----------------------------------------------------------------------
def plot_heatmap(r, path="criteria_correlation_heatmap.png", title="Spearman correlation"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(r.values, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(r))); ax.set_xticklabels(r.columns)
    ax.set_yticks(range(len(r))); ax.set_yticklabels(r.index)
    for i in range(len(r)):
        for j in range(len(r)):
            ax.text(j, i, f"{r.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
if __name__ == "__main__":
    pd.set_option("display.width", 120)
    df = load_matrix()  # or load_matrix("group_matrix.csv")
    print(f"n = {len(df)} alternatives, m = {df.shape[1]} criteria\n")

    corr = correlation_tables(df)
    for name, (r, p) in corr.items():
        print(f"[{name}] r:\n{r.round(2)}\n[{name}] p:\n{p.round(3)}\n")
        s = summarize_correlation(r, p)
        print(f"[{name}] range [{s['min']:.2f}, {s['max']:.2f}], mean|r|={s['mean_abs']:.2f}, "
              f"strongest={s['strongest_pair'][0]}-{s['strongest_pair'][1]} "
              f"(r={s['strongest_pair'][2]:.2f}, p={s['strongest_pair'][3]:.3f}), "
              f"significant pairs: {s['n_sig_0.05']}/{s['n_pairs']}\n")

    diag = collinearity_diagnostics(df)
    print("VIF:\n", diag["VIF"].round(2).to_string())
    print("eigenvalues:", diag["eigenvalues"].round(3))
    print("cumulative variance ratio:", diag["cumulative_ratio"].round(3))
    print(f"condition number: {diag['condition_number']:.2f}\n")

    w_critic = critic_weights(df)
    print("CRITIC weights:\n", w_critic.round(4).to_string(), "\n")

    # ---- Fill in your BWM weights (same order as columns, sum to 1) ----
    w_bwm = [0.3374, 0.0547, 0.1337, 0.2006, 0.1003, 0.1733]
    if w_bwm is not None:
        rho = corr["spearman"][0]
        print("Weighted redundancy (BWM):", weighted_redundancy(rho, w_bwm))
        print("Weighted redundancy (CRITIC):", weighted_redundancy(rho, w_critic.values))
        # Replace default_rank_fn with your TODIM/MULTIMOORA/Borda pipeline:
        print(leave_one_out(df, w_bwm, rank_fn=default_rank_fn).round(3))
        base = default_rank_fn(df, w_bwm)
        print("BWM vs CRITIC ranking:", compare_scores(base, default_rank_fn(df, w_critic.values)))

    plot_heatmap(corr["spearman"][0])