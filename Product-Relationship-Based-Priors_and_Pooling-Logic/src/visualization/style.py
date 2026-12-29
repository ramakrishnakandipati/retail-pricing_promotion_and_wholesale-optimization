"""Shared chart styling: a fixed categorical order so colour follows the entity."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
MAGENTA, GREEN, VIOLET, RED = "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
CATEGORICAL = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
MODEL_COLOR = {"graph_car": BLUE, "taxonomy": ORANGE}
MODEL_LABEL = {"graph_car": "Graph-CAR", "taxonomy": "Taxonomy baseline"}
MODALITY_COLOR = {"emb": BLUE, "pmi": ORANGE, "attr": AQUA}
MODALITY_LABEL = {"emb": "Text embedding", "pmi": "Basket PMI", "attr": "Attribute Jaccard"}

plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True, "font.size": 9,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
