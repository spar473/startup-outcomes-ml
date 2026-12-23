"""One figure style for the whole study.

Colours have fixed jobs: blue is an honest result, vermillion a leaky one, grey a reference. The
three hues are from the Okabe-Ito set and stay apart under the common forms of colour blindness.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from .registry import REPO, SYNTHETIC

HONEST, LEAKY, THIRD = "#0072B2", "#D55E00", "#009E73"
GREY, INK, MUTED, GRID = "#8A8A8A", "#1F1F1F", "#5C5C5C", "#E3E3E3"
MODEL_COLOURS = {"base_rate": GREY, "logistic": THIRD, "boosting": HONEST, "hazard": "#CC79A7",
                  "catboost": "#E69F00", "tabicl": INK}
# Shape as well as colour, so the rungs can be told apart without colour vision.
MODEL_MARKERS = {"base_rate": "s", "logistic": "o", "boosting": "^", "hazard": "D",
                 "catboost": "s", "tabicl": "v"}
MODEL_NAMES = {"base_rate": "Base rate", "logistic": "Logistic regression",
               "boosting": "Gradient boosting", "hazard": "Discrete-time hazard",
               "catboost": "CatBoost", "tabicl": "TabICLv2"}
FIGURES = REPO / "docs" / "figures"

STYLE = {
    "figure.dpi": 100, "savefig.dpi": 200, "figure.facecolor": "white", "axes.facecolor": "white",
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#BDBDBD", "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
    "lines.linewidth": 2, "lines.markersize": 7, "legend.frameon": False, "svg.hashsalt": "startup",
}


def use_style() -> None:
    mpl.rcParams.update(STYLE)


def subplots(width=8.0, height=4.5, **kwargs):
    use_style()
    return plt.subplots(figsize=(width, height), **kwargs)


def titled(fig: Figure, title: str, dataset_id: str, detail: str, legend: dict | None = None) -> None:
    """The finding as the title; dataset id and sample size underneath; an optional legend in one row
    along the bottom."""
    h = fig.get_figheight()
    title = "\n".join(textwrap.fill(part, int(9.4 * fig.get_figwidth())) for part in title.split("\n"))
    lines = title.count("\n") + 1
    note = "SYNTHETIC DATA, not evidence. " if dataset_id == SYNTHETIC else ""
    below = textwrap.wrap(f"{note}Dataset: {dataset_id}. {detail}", int(14 * fig.get_figwidth()),
                          break_on_hyphens=False)
    bottom = 0.0
    if legend:
        bottom = 0.34 / h
        fig.legend(**legend, loc="lower center", ncols=len(legend["handles"]), fontsize=9, handletextpad=0.4)
    fig.tight_layout(rect=(0, bottom, 1, 1 - (0.28 + 0.25 * lines + 0.16 * len(below)) / h))
    fig.text(0.012, 1 - 0.12 / h, title, fontsize=13, fontweight="bold", va="top", color=INK)
    fig.text(0.012, 1 - (0.20 + 0.235 * lines) / h, "\n".join(below), fontsize=8.5, linespacing=1.3,
             va="top", color=MUTED)


def save(fig: Figure, name: str, dataset_id: str) -> list[Path]:
    """PNG at 200 dpi and SVG. Synthetic figures never land in docs/figures."""
    folder = REPO / "outputs" / "synthetic-figures" if dataset_id == SYNTHETIC else FIGURES
    folder.mkdir(parents=True, exist_ok=True)
    out = [folder / f"{name}.png", folder / f"{name}.svg"]
    fig.savefig(out[0], dpi=200)
    fig.savefig(out[1], metadata={"Date": None})
    return out


def whiskers(ax, x, est, lo, hi, colour, *, horizontal=False, label=None, marker="o") -> None:
    """Dot with a 95% interval."""
    if horizontal:
        ax.hlines(x, lo, hi, color=colour, linewidth=2, zorder=2)
        ax.scatter(est, x, color=colour, s=55, zorder=3, edgecolor="white", label=label, marker=marker)
    else:
        ax.vlines(x, lo, hi, color=colour, linewidth=2, zorder=2)
        ax.scatter(x, est, color=colour, s=55, zorder=3, edgecolor="white", label=label, marker=marker)
