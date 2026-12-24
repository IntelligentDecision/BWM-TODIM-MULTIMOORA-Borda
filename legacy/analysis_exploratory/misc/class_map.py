"""
Learner classification result plot (horizontal lollipop chart).

Visualises each learner's comprehensive evaluation value grouped by
classification level (KB1-KB7), together with the classification
boundaries and the mapping between classification levels and
knowledge-base difficulty levels.

Outputs: PNG (600 dpi), PDF (vector), SVG (vector).
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

# ---------------------------------------------------------------------------
# Global style
# ---------------------------------------------------------------------------

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "font.size": 14,
    # Keep text editable in vector exports.
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

# ---------------------------------------------------------------------------
# Data and configuration
# ---------------------------------------------------------------------------

DATA: dict[str, list[tuple[str, float]]] = {
    "KB7": [('Stud8', 0.0693)],
    "KB6": [('Stud3', 0.0566)],
    "KB5": [('Stud12', 0.0461)],
    "KB4": [('Stud15', 0.0384), ('Stud19', 0.0317)],
    "KB3": [('Stud13', 0.0216), ('Stud16', 0.0264)],
    "KB2": [('Stud1', 0.0102), ('Stud2', 0.0151), ('Stud9', 0.0172), ('Stud17', 0.0171), ('Stud18', 0.0185)],
    "KB1": [('Stud4', -0.0014), ('Stud5', -0.0183), ('Stud6', 0.0003), ('Stud7', -0.0209), ('Stud10', -0.0082),
            ('Stud11', -0.0228), ('Stud14', -0.0111), ('Stud20', -0.0343)],
}

CLASSIFY_BOUNDARIES: list[float] = [
    0.0099, 0.0198, 0.0297, 0.0396, 0.0495, 0.0594, 0.0693,
]

LEVEL_COLORS: dict[str, str] = {
    "KB7": "#1B9E77",
    "KB6": "#4CAF50",
    "KB5": "#8BC34A",
    "KB4": "#F4C542",
    "KB3": "#F4A261",
    "KB2": "#E76F51",
    "KB1": "#8D99AE",
}

# Reviewer request: state the correspondence between classification level
# and knowledge-base difficulty explicitly in the figure legend.
DIFFICULTY_LABELS: dict[str, str] = {
    "KB7": "Difficulty level 7 (highest)",
    "KB6": "Difficulty level 6",
    "KB5": "Difficulty level 5",
    "KB4": "Difficulty level 4 (moderate)",
    "KB3": "Difficulty level 3",
    "KB2": "Difficulty level 2",
    "KB1": "Difficulty level 1 (lowest)",
}

# Left-hand label panel geometry (in ax_label data coordinates, xlim = [0, 1]).
BADGE_X, BADGE_W = 0.03, 0.30
BADGE_CENTER_X = BADGE_X + BADGE_W / 2
COUNT_X = 0.38
NAME_X = 0.62

DEFAULT_COLOR = "#CCCCCC"


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class Row:
    """One chart row: a learner entry, or a placeholder for an empty level."""
    level: str
    student: str
    score: float | None
    y: float = 0.0

    @property
    def is_empty(self) -> bool:
        return self.score is None


def _level_number(level: str) -> int:
    """Extract the numeric part of a level key such as 'KB3' -> 3."""
    return int(level.removeprefix("KB"))


def build_rows(data: dict[str, list[tuple[str, float]]]) -> tuple[list[Row], dict[str, tuple[int, int]]]:
    """Flatten grouped data into top-to-bottom rows and record level ranges."""
    levels = sorted(data, key=_level_number, reverse=True)

    rows: list[Row] = []
    level_ranges: dict[str, tuple[int, int]] = {}

    for level in levels:
        start = len(rows)
        learners = sorted(data[level], key=lambda item: item[1], reverse=True)

        if learners:
            rows.extend(Row(level, name, score) for name, score in learners)
        else:
            rows.append(Row(level, "No learners", None))

        level_ranges[level] = (start, len(rows) - 1)

    n = len(rows)
    for i, row in enumerate(rows):
        row.y = n - 1 - i

    return rows, level_ranges


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def _draw_level_bands(
        ax: Axes,
        ax_label: Axes,
        data: dict[str, list[tuple[str, float]]],
        rows: list[Row],
        level_ranges: dict[str, tuple[int, int]],
        levels: list[str],
) -> None:
    """Draw alternating background bands, coloured badges and learner counts."""
    for idx, level in enumerate(levels):
        start, end = level_ranges[level]
        y_top = rows[start].y + 0.5
        y_bottom = rows[end].y - 0.5
        y_center = (y_top + y_bottom) / 2

        color = LEVEL_COLORS.get(level, DEFAULT_COLOR)
        alpha = 0.10 if idx % 2 == 0 else 0.05

        for target in (ax, ax_label):
            target.axhspan(y_bottom, y_top, color=color, alpha=alpha, zorder=0)

        ax_label.add_patch(FancyBboxPatch(
            (BADGE_X, y_center - 0.28), BADGE_W, 0.56,
            boxstyle="round,pad=0.03,rounding_size=0.08",
            linewidth=0, facecolor=color,
            transform=ax_label.transData,
        ))
        ax_label.text(BADGE_CENTER_X, y_center, level,
                      ha="center", va="center",
                      fontsize=14, color="white", fontweight="bold")
        ax_label.text(COUNT_X, y_center, f"{len(data[level])} learner(s)",
                      ha="left", va="center",
                      fontsize=13, color="#333333", fontweight="bold")


def _draw_boundaries(ax: Axes, boundaries: list[float], n: int) -> None:
    """Draw vertical classification boundaries B1-B7 with top labels."""
    for i, value in enumerate(boundaries, start=1):
        ax.axvline(value, color="#555555", linestyle="--",
                   linewidth=1.5, alpha=0.8, zorder=1)
        ax.text(value, n + 0.15, f"B{i}\n{value:.3f}",
                ha="center", va="bottom",
                fontsize=11, color="#333333", fontweight="bold")


def _draw_lollipops(
        ax: Axes,
        ax_label: Axes,
        rows: list[Row],
        x_min: float,
        x_max: float,
) -> None:
    """Draw the horizontal lollipop for every learner row."""
    label_offset = (x_max - x_min) * 0.014
    empty_x = x_min + (x_max - x_min) * 0.03

    for row in rows:
        if row.is_empty:
            ax_label.text(NAME_X, row.y, "No learners",
                          ha="left", va="center",
                          fontsize=13, color="#999999", style="italic")
            ax.text(empty_x, row.y, "No learners in this level",
                    ha="left", va="center",
                    fontsize=13, color="#999999", style="italic")
            continue

        color = LEVEL_COLORS.get(row.level, "#666666")

        ax_label.text(NAME_X, row.y, row.student,
                      ha="left", va="center",
                      fontsize=14, color="#222222", fontweight="bold")

        ax.hlines(row.y, xmin=0, xmax=row.score, color=color, linewidth=4.5, alpha=0.45, zorder=2)
        ax.scatter(row.score, row.y, s=180, color=color, edgecolor="white", linewidth=1.8, zorder=3)
        ax.text(row.score + label_offset, row.y, f"{row.score:.3f}", ha="left", va="center",
                fontsize=16, color="#111111", fontweight="bold")


def _build_legend(ax: Axes, levels: list[str]) -> None:
    """Legend mapping classification level -> knowledge-base difficulty."""
    handles = [
        Line2D([0], [0], marker="o", linestyle="None",
               label=f"{level}  —  {DIFFICULTY_LABELS[level]}",
               markerfacecolor=LEVEL_COLORS[level],
               markeredgecolor="white", markeredgewidth=1.0,
               markersize=12)
        for level in levels
    ]

    legend = ax.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(0.995, 0.015),
        frameon=True, fancybox=False,
        facecolor="white", edgecolor="#BBBBBB", framealpha=0.96,
        fontsize=12, ncol=1,
        title="Classification Level ↔ Knowledge-base Difficulty",
        title_fontsize=13,
        borderpad=0.9, labelspacing=0.60, handletextpad=0.7,
    )
    legend.get_title().set_fontweight("bold")


# ---------------------------------------------------------------------------
# Main plot
# ---------------------------------------------------------------------------

def plot_classification_lollipop(
        data: dict[str, list[tuple[str, float]]],
        classify_boundaries: list[float],
        save_png_path: str | None = "classification_result_lollipop_hd.png",
        save_pdf_path: str | None = "classification_result_lollipop_hd.pdf",
        save_svg_path: str | None = "classification_result_lollipop_hd.svg",
) -> Figure:
    """Render the grouped lollipop chart and write the requested outputs."""
    rows, level_ranges = build_rows(data)
    levels = sorted(data, key=_level_number, reverse=True)
    n = len(rows)

    valid_scores = [row.score for row in rows if row.score is not None]
    x_min = min(min(valid_scores), min(classify_boundaries), 0.0) - 0.008
    x_max = max(max(valid_scores), max(classify_boundaries), 0.0) + 0.012

    fig, (ax_label, ax) = plt.subplots(
        1, 2,
        figsize=(22, max(12, n * 0.62)),
        dpi=600,
        gridspec_kw={"width_ratios": [2.4, 6.2]},
        sharey=True,
    )
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax_label.set_facecolor("white")

    ax.set_ylim(-1.0, n + 0.5)
    ax_label.set_ylim(-1.0, n + 0.5)

    # --- Left label panel -------------------------------------------------
    ax_label.set_xlim(0, 1)
    ax_label.axis("off")

    # --- Main axes --------------------------------------------------------
    ax.set_xlim(x_min, x_max)
    ax.set_yticks([])
    ax.set_xlabel("Comprehensive Evaluation Value", fontsize=18, labelpad=16, fontweight="bold")

    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#333333")
    ax.spines["bottom"].set_linewidth(1.5)

    ax.tick_params(axis="x", labelsize=14, width=1.2, length=6)
    ax.grid(axis="x", linestyle="--", linewidth=1.0, alpha=0.25)
    ax.set_axisbelow(True)

    # --- Content ----------------------------------------------------------
    _draw_level_bands(ax, ax_label, data, rows, level_ranges, levels)
    _draw_boundaries(ax, classify_boundaries, n)

    ax.axvline(0, color="#111111", linewidth=2.0, alpha=0.9, zorder=1)
    _draw_lollipops(ax, ax_label, rows, x_min, x_max)

    # --- Column headers ---------------------------------------------------
    ax_label.text(BADGE_X, n + 0.2, "Level", ha="left", va="bottom", fontsize=16, fontweight="bold", color="#111111")
    ax_label.text(NAME_X, n + 0.2, "Learner", ha="left", va="bottom", fontsize=16, fontweight="bold", color="#111111")

    # --- Legend and footnotes --------------------------------------------
    _build_legend(ax, levels)

    # fig.text(
    #     0.3, 0.05,
    #     "KB1 represents the lowest knowledge-base difficulty, whereas KB7 represents the highest knowledge-base difficulty.",
    #     ha="center", va="center", fontsize=15, color="#333333", )
    fig.text(
        0.5, 0.050,
        "Classification boundaries: " + ", ".join(
            f"B{i}={value:.4f}" for i, value in enumerate(classify_boundaries, start=1)),
        ha="center", va="center", fontsize=15, color="#555555",
    )

    # --- Layout and export ------------------------------------------------
    plt.tight_layout(rect=[0, 0.055, 1, 0.97])

    for path in (save_png_path, save_pdf_path, save_svg_path):
        if path:
            fig.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")

    return fig


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    plot_classification_lollipop(data=DATA, classify_boundaries=CLASSIFY_BOUNDARIES, )
    plt.show()


if __name__ == "__main__":
    main()
