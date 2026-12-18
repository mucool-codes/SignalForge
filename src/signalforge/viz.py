"""One chart style for every report: thin marks, quiet axes, the reference palette."""

import matplotlib.pyplot as plt

BLUE, ORANGE = "#257de0", "#f47230"
INK, QUIET, GRID = "#191919", "#666666", "#e6e6e6"


def style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 110,
            "savefig.bbox": "tight",
            "font.size": 10.5,
            "axes.edgecolor": GRID,
            "axes.labelcolor": QUIET,
            "axes.titlecolor": INK,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": QUIET,
            "ytick.color": QUIET,
            "legend.frameon": False,
        }
    )
