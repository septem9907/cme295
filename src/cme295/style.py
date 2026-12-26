"""One plot style for every notebook."""

import random

import matplotlib.pyplot as plt
import numpy as np
import torch
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap

# Fixed order, chosen so that neighbouring colours stay distinct for colour-blind readers.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

SEQUENTIAL = LinearSegmentedColormap.from_list(
    "cme295_blue", ["#f4f9ff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
DIVERGING = LinearSegmentedColormap.from_list(
    "cme295_blue_red", ["#1757ac", "#84b9f3", "#efefef", "#f3a1a1", "#c22f30"]
)


def setup(seed: int = 0) -> None:
    """Seed every random generator and apply the plot style."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    plt.rcParams.update(
        {
            "figure.figsize": (7, 3.6),
            "figure.dpi": 100,
            "figure.constrained_layout.use": True,
            "axes.prop_cycle": cycler(color=COLORS),
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#b5b5b5",
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.titlelocation": "left",
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelcolor": "#666666",
            "grid.color": "#ebebeb",
            "xtick.color": "#666666",
            "ytick.color": "#666666",
            "text.color": "#191919",
            "lines.linewidth": 2,
            "legend.frameon": False,
            "image.cmap": SEQUENTIAL.name,
        }
    )


def heatmap(matrix, xlabels=None, ylabels=None, title="", ax=None, annotate=False, diverging=False):
    """Draw a matrix as a labelled heatmap. Rows are y (top to bottom), columns are x."""
    values = np.asarray(matrix.detach() if hasattr(matrix, "detach") else matrix, dtype=float)
    if ax is None:
        width = min(9, max(3.2, 0.5 * values.shape[1] + 1.6))
        height = min(8, max(2.4, 0.42 * values.shape[0] + 1.2))
        _, ax = plt.subplots(figsize=(width, height))
    limit = np.nanmax(np.abs(values)) if diverging else None
    image = ax.imshow(
        values,
        cmap=DIVERGING if diverging else SEQUENTIAL,
        vmin=-limit if diverging else None,
        vmax=limit,
        aspect="auto",
    )
    ax.grid(False)
    ax.set_title(title)
    if xlabels is not None:
        rotation = 45 if max(len(str(label)) for label in xlabels) > 3 else 0
        ax.set_xticks(range(len(xlabels)), xlabels, rotation=rotation, ha="right" if rotation else "center")
    if ylabels is not None:
        ax.set_yticks(range(len(ylabels)), ylabels)
    if annotate:
        for (row, col), value in np.ndenumerate(values):
            red, green, blue, _ = image.cmap(image.norm(value))
            dark_cell = 0.3 * red + 0.59 * green + 0.11 * blue < 0.55
            ax.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if dark_cell else "#191919")
    ax.figure.colorbar(image, ax=ax, shrink=0.85)
    return ax


# Registering the colormaps lets `plt.imshow` use the sequential one by default.
for _cmap in (SEQUENTIAL, DIVERGING):
    if _cmap.name not in plt.colormaps():
        plt.matplotlib.colormaps.register(_cmap)
