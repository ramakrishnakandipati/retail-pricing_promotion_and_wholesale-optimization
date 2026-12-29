"""Publication-quality figures for the graph, the posterior and the incrementality decomposition."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from src.optimizer import COMPONENTS, interval  # noqa: E402
from src.serving import PromoEngine  # noqa: E402
from src.utils import get_logger, load_config, out_dir, read_json  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED, GREEN = ("#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2",
                                                  "#ec4647", "#008a17")
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
CATEGORY_COLORS = [BLUE, ORANGE, AQUA, YELLOW, VIOLET, "#ee7fac"]
LABELS = {"incremental": "Incremental\nunits margin", "subsidy": "Discount\nsubsidy",
          "cannibalization": "Cannibalization", "halo": "Halo lift", "spillover": "Residual\nspillover"}

plt.rcParams.update({"figure.facecolor": "white", "axes.edgecolor": "#bbbbbb", "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "grid.color": GRID, "axes.axisbelow": True, "font.size": 9,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False,
                     "savefig.dpi": 220, "savefig.bbox": "tight"})


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)


def heatmaps(engine: PromoEngine, path) -> None:
    order = np.lexsort((engine.skus.subcategory, engine.skus.category))
    sub = engine.skus.subcategory.to_numpy()[order]
    starts = np.flatnonzero(np.r_[True, sub[1:] != sub[:-1]])
    centres = (starts + np.r_[starts[1:], len(sub)]) / 2
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4), constrained_layout=True)
    pmi = engine.graph["pmi"].copy()
    np.fill_diagonal(pmi, np.nan)
    for ax, matrix, title, cmap, limits in (
            (axes[0], engine.graph["cosine"], "Embedding cosine similarity", "Blues", (0, 1)),
            (axes[1], pmi, "Basket co-occurrence PMI", "RdBu_r", (-1.5, 1.5))):
        sns.heatmap(matrix[np.ix_(order, order)], ax=ax, cmap=cmap, vmin=limits[0], vmax=limits[1], square=True,
                    xticklabels=False, yticklabels=False, cbar_kws={"shrink": 0.75})
        ax.set_title(title)
        ax.set_xticks(centres, sub[starts], rotation=90, fontsize=7)
        ax.set_yticks(centres, sub[starts], rotation=0, fontsize=7)
        for s in starts[1:]:
            ax.axhline(s, color="#999999", lw=0.4)
            ax.axvline(s, color="#999999", lw=0.4)
    save(fig, path)


def network(engine: PromoEngine, path) -> None:
    g = nx.Graph()
    g.add_nodes_from(range(len(engine.skus)))
    edges = {kind: {tuple(sorted(e)) for e in zip(*engine.graph[f"{kind}_edges"])} for kind in ("sub", "comp")}
    g.add_edges_from(edges["sub"], weight=1.0)
    g.add_edges_from(edges["comp"], weight=0.35)
    # lay out each connected component in its own cell so small clusters stay readable
    components = sorted(nx.connected_components(g), key=len, reverse=True)
    n_cols = int(np.ceil(len(components) / 2))
    pos = {}
    for c, nodes in enumerate(components):
        local = nx.spring_layout(g.subgraph(sorted(nodes)), seed=7, k=1.1, iterations=300, weight="weight")
        offset = np.array([2.7 * (c % n_cols), -2.9 * (c // n_cols)])
        pos.update({node: xy + offset for node, xy in local.items()})
    fig, ax = plt.subplots(figsize=(13, 8.5))
    for kind, color, label, style in (("sub", RED, "Substitute edge", "solid"),
                                      ("comp", GREEN, "Complement edge", "dashed")):
        nx.draw_networkx_edges(g, pos, edgelist=list(edges[kind]), edge_color=color, alpha=0.4, style=style,
                               ax=ax, label=label)
    for color, category in zip(CATEGORY_COLORS, engine.skus.category.unique()):
        nodes = np.flatnonzero(engine.skus.category.to_numpy() == category).tolist()
        nx.draw_networkx_nodes(g, pos, nodelist=nodes, node_color=color, node_size=110, edgecolors="white",
                               ax=ax, label=category)
    for subcat, group in engine.skus.groupby("subcategory"):
        members = list(group.index)
        component = next(c for c in components if members[0] in c)
        middle = np.mean([pos[i] for i in component], axis=0)
        centre = np.mean([pos[i] for i in members], axis=0)
        anchor = middle + 1.35 * (centre - middle)
        ax.text(*anchor, subcat, fontsize=8, fontweight="bold", ha="center", va="center",
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 1})
    ax.set_title("Learned substitution and complement graph")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.axis("off")
    save(fig, path)


def vif_chart(diag: dict, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    series = [("All other SKU promos", np.array(diag["per_sku_max_before"]), ORANGE),
              ("Graph neighbours only", np.array(diag["per_sku_max_after"]), BLUE)]
    for label, values, color in series:
        axes[0].plot(np.sort(values)[::-1], color=color, lw=2, label=label)
    axes[0].set(yscale="log", xlabel="SKU equations (sorted)", ylabel="Maximum VIF (log scale)",
                title="Worst collinearity per SKU equation")
    axes[0].axhline(5, color=MUTED, ls=":", lw=1)
    axes[0].legend()
    axes[0].grid(True)
    stats = ["mean", "median", "p95", "max"]
    x = np.arange(len(stats))
    for offset, key, color, label in ((-0.2, "before", ORANGE, series[0][0]), (0.2, "after", BLUE, series[1][0])):
        bars = axes[1].bar(x + offset, [diag[key][s] for s in stats], 0.38, color=color, label=label)
        axes[1].bar_label(bars, fmt="%.1f", fontsize=8)
    axes[1].set_xticks(x, ["Mean", "Median", "95th pct", "Max"])
    axes[1].set(title="VIF distribution before and after pruning", ylabel="VIF")
    axes[1].legend()
    save(fig, path)


def recovery_chart(engine: PromoEngine, truth, ridge: np.ndarray, report: dict, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True, constrained_layout=True)
    estimates = {"bayesian": {k: engine.gamma[k].mean(0) for k in ("sub", "comp")},
                 "ridge": {k: ridge for k in ("sub", "comp")}}
    titles = {"bayesian": "Sign-constrained Bayesian", "ridge": "Unconstrained ridge"}
    for ax, (model, est) in zip(axes, estimates.items()):
        for kind, color, label in (("sub", RED, "Substitute"), ("comp", GREEN, "Complement")):
            mask = engine.graph[f"{kind}_adj"]
            ax.scatter(truth[f"gamma_{kind}"][mask], est[kind][mask], s=12, color=color, alpha=0.6, label=label)
        ax.axline((0, 0), slope=1, color=MUTED, ls="--", lw=1)
        ax.axhline(0, color=GRID, lw=1)
        ax.axvline(0, color=GRID, lw=1)
        wrong = sum(report["recovery"][model][k]["wrong_sign_count"] for k in ("sub", "comp"))
        ax.set(title=f"{titles[model]} ({wrong} wrong-sign edges)", xlabel="True effect", ylabel="Estimated effect")
        ax.legend()
    save(fig, path)


def forest(engine: PromoEngine, truth, path, top: int = 15) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    names = engine.skus["name"].to_numpy()
    for ax, kind, color, title in ((axes[0], "sub", RED, "Strongest cannibalization effects"),
                                   (axes[1], "comp", GREEN, "Strongest halo effects")):
        rows, cols = engine.graph[f"{kind}_edges"]
        draws = engine.gamma[kind][:, rows, cols]
        order = np.argsort(-np.abs(draws.mean(0)))[:top]
        for y, e in enumerate(order[::-1]):
            v = interval(draws[:, e])
            ax.plot([v["p05"], v["p95"]], [y, y], color=color, lw=2)
            ax.plot(v["mean"], y, "o", color=color)
            ax.plot(truth[f"gamma_{kind}"][rows[e], cols[e]], y, "x", color=INK, ms=6)
        ax.set_yticks(range(len(order)), [f"{names[cols[e]]} → {names[rows[e]]}" for e in order[::-1]], fontsize=7)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set(title=title, xlabel="Log-demand effect at 25% depth (dot: posterior mean, line: 90%, ×: truth)")
        ax.grid(True, axis="x")
    save(fig, path)


def waterfall_axis(ax, result: dict, title: str) -> None:
    running = 0.0
    for x, key in enumerate(COMPONENTS):
        v = interval(result["components"][key])
        ax.bar(x, v["mean"], bottom=running, color=GREEN if v["mean"] >= 0 else RED, width=0.6)
        end = running + v["mean"]
        ax.errorbar(x, end, yerr=[[v["mean"] - v["p05"]], [v["p95"] - v["mean"]]], color=INK, capsize=3, lw=1)
        ax.annotate(f"{v['mean']:+.0f}", (x + 0.33, end), fontsize=8, va="center")
        running = end
    net = interval(result["net"])
    ax.bar(len(COMPONENTS), net["mean"], color=BLUE, width=0.6)
    ax.errorbar(len(COMPONENTS), net["mean"], yerr=[[net["mean"] - net["p05"]], [net["p95"] - net["mean"]]],
                color=INK, capsize=3, lw=1)
    ax.annotate(f"{net['mean']:+.0f}", (len(COMPONENTS) + 0.33, net["mean"]), fontsize=8, va="center")
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xticks(range(len(COMPONENTS) + 1), [LABELS[k] for k in COMPONENTS] + ["Net margin\nchange"], fontsize=8)
    ax.set(title=title, ylabel="Weekly contribution margin ($)")
    ax.grid(True, axis="y")


def waterfall(engine: PromoEngine, roi: pd.DataFrame, path) -> None:
    approved = roi.iloc[0]
    trap = roi[roi.false_winner].sort_values("cannibalization").iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    for ax, row in zip(axes, (approved, trap)):
        result = engine.simulate_raw({row.sku_id: row.discount_depth})
        waterfall_axis(ax, result, f"{row['name']} at {row.discount_depth:.0%} off: {row.verdict}")
    save(fig, path)


def main() -> None:
    cfg = load_config()
    log = get_logger(cfg, "visualize")
    engine = PromoEngine(cfg)
    data, metrics = out_dir(cfg, "data"), out_dir(cfg, "metrics")
    features, plots = out_dir(cfg, "feature_visualizations"), out_dir(cfg, "plots")
    truth = dict(np.load(data / "ground_truth.npz"))
    ridge = np.load(out_dir(cfg, "models") / "baselines.npz")["ridge_gamma"]
    report = read_json(metrics / "evaluation_report.json")

    heatmaps(engine, features / "pmi_and_similarity_heatmaps.png")
    network(engine, features / "substitution_complement_network.png")
    vif_chart(read_json(metrics / "graph_vif_diagnostics.json"), features / "collinearity_vif_comparison.png")
    recovery_chart(engine, truth, ridge, report, plots / "parameter_recovery_comparison.png")
    forest(engine, truth, plots / "posterior_cross_elasticity_forest.png")
    waterfall(engine, pd.read_csv(metrics / "promotion_roi.csv"), plots / "category_incrementality_waterfall.png")
    log.info("six figures written to %s and %s", features, plots)


if __name__ == "__main__":
    main()
