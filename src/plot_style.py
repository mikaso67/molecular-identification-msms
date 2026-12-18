"""Shared matplotlib style: white background, one blue accent, light grid."""

import matplotlib.pyplot as plt

BLUE = "#2E6FBA"
GRAY = "#9AA3AD"
INK = "#2B2F33"


def apply_style() -> None:
    plt.rcParams.update({
        "figure.figsize": (8, 4),
        "figure.dpi": 110,
        "axes.edgecolor": GRAY,
        "axes.labelcolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#E6E9EC",
        "grid.linewidth": 0.8,
        "xtick.color": INK,
        "ytick.color": INK,
        "font.size": 10,
        "legend.frameon": False,
    })
