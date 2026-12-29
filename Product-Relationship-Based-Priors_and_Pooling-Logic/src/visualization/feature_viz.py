"""EDA and graph-feature figures written to outputs/feature_visualizations/ (300 DPI)."""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import plotly.express as px
import scipy.sparse as sp
import seaborn as sns
import umap

from src.models.endogeneity import pooled_elasticities, residuals
from src.utils.config import ensure_dirs, load_config, out_dir
from src.utils.gpu_utils import configure_env, torch_device
from src.utils.logging_utils import get_logger
from src.visualization.style import (BLUE, CATEGORICAL, INK, MODALITY_COLOR, MODALITY_LABEL, MUTED, ORANGE, plt,
                                     save)


def modality_distributions(graph, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for m, color in MODALITY_COLOR.items():
        values = sp.triu(sp.load_npz(graph / f"W_warm_{m}.npz"), k=1).data
        for ax in axes:
            sns.kdeplot(values, ax=ax, color=color, fill=True, alpha=0.18, linewidth=2, clip=(0, 1),
                        label=f"{MODALITY_LABEL[m]} (n={len(values):,})")
    axes[0].set_title("Non-zero edge weights by modality")
    axes[1].set_title("Same, log density")
    axes[1].set_yscale("log")
    axes[1].set_ylim(1e-2, None)
    for ax in axes:
        ax.set_xlabel("similarity weight")
        ax.set_xlim(0, 1)
    axes[0].legend()
    save(fig, path)


def umap_clusters(graph, skus, truth, seed, path, html_path):
    emb = np.load(graph / "embeddings.npy")
    xy = umap.UMAP(n_neighbors=15, min_dist=0.2, metric="cosine", random_state=seed).fit_transform(emb)
    warm = np.load(graph / "warm_idx.npy")
    coo = sp.triu(sp.load_npz(graph / "W_warm.npz"), k=1).tocoo()
    top = np.argsort(-coo.data)[:600]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4))
    for ax, (title, labels) in zip(axes, (("Latent behavioural archetype (hidden from models)", truth.archetype),
                                          ("Taxonomy department", skus.department))):
        for r, c in zip(coo.row[top], coo.col[top]):
            ax.plot(*xy[warm[[r, c]]].T, color="#999999", alpha=0.25, linewidth=0.5, zorder=1)
        for color, name in zip(CATEGORICAL, sorted(labels.unique())):
            sel = (labels == name).to_numpy()
            warm_sel, cold_sel = sel & ~skus.is_cold.to_numpy(), sel & skus.is_cold.to_numpy()
            ax.scatter(*xy[warm_sel].T, s=16, color=color, label=name, zorder=2, edgecolors="white", linewidths=0.4)
            ax.scatter(*xy[cold_sel].T, s=30, color=color, marker="^", zorder=3, edgecolors=INK, linewidths=0.6)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=8)
    fig.suptitle("UMAP of SKU text embeddings with the 600 strongest graph edges (triangles = cold-start)")
    save(fig, path)
    frame = skus.assign(x=xy[:, 0], y=xy[:, 1], archetype=truth.archetype)
    px.scatter(frame, x="x", y="y", color="archetype", symbol="is_cold", hover_data=["name", "department"],
               color_discrete_sequence=CATEGORICAL, template="plotly_white").write_html(html_path,
                                                                                       include_plotlyjs="cdn")


def degree_and_sparsity(graph, truth, path):
    w = sp.load_npz(graph / "W_warm.npz")
    cold = sp.load_npz(graph / "W_cold.npz")
    warm = np.load(graph / "warm_idx.npy")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    degrees = (np.asarray(w.sum(1)).ravel(), np.asarray(cold.sum(1)).ravel())
    bins = np.linspace(0, max(d.max() for d in degrees) * 1.05, 40)
    for d, color, label in zip(degrees, (BLUE, ORANGE), ("warm (540)", "cold-start (60)")):
        axes[0].hist(d, bins=bins, density=True, alpha=0.65, color=color, label=label)
    axes[0].set_xlabel("weighted degree $d_i$")
    axes[0].set_ylabel("density")
    axes[0].set_title("Node degree distribution")
    axes[0].legend()
    order = np.argsort(truth.archetype.to_numpy()[warm], kind="stable")
    dense = w.toarray()[np.ix_(order, order)]
    axes[1].spy(dense > 0, markersize=0.25, color=BLUE)
    axes[1].grid(False)
    axes[1].set_title(f"Adjacency sparsity, ordered by archetype ({w.nnz / np.prod(w.shape):.1%} non-zero)")
    save(fig, path)


def price_eda(cfg, data, models, truth, path):
    train = pd.read_parquet(data / "panel_train.parquet")
    with open(models / "first_stage.pkl", "rb") as fh:
        stage = pickle.load(fh)
    frame = pd.DataFrame({"sku": train.sku_idx, "x": np.log(train.price), "y": np.log1p(train.units),
                          "v": residuals(stage, train, torch_device())})
    v_hat = frame.v.to_numpy()
    within = frame[["x", "y", "v"]] - frame.groupby("sku")[["x", "y", "v"]].transform("mean")
    within["archetype"] = truth.archetype.to_numpy()[frame.sku]
    fig, axes = plt.subplots(3, 4, figsize=(13, 9.2))
    rng = np.random.default_rng(cfg["seed"])
    for ax, (color, name) in zip(axes[:2].ravel(), zip(CATEGORICAL, sorted(within.archetype.unique()))):
        part = within[within.archetype == name]
        sample = part.iloc[rng.choice(len(part), 3000, replace=False)]
        ax.scatter(sample.x, sample.y, s=3, alpha=0.25, color=color)
        rows = np.flatnonzero(within.archetype.to_numpy() == name)
        slope = pooled_elasticities(train.iloc[rows], v_hat[rows])[0]
        line = np.array([-0.3, 0.3])
        ax.plot(line, slope * line, color=INK, linewidth=2)
        true = truth.beta_true[truth.archetype == name].mean()
        ax.set_title(f"{name}\nOLS {slope:.2f} | true {true:.2f}", fontsize=9)
        ax.set_xlim(-0.35, 0.35)
        ax.set_xlabel("log price (within SKU)")
        ax.set_ylabel("log(Q+1) (within SKU)")

    sample = within.iloc[rng.choice(len(within), 50000, replace=False)]
    axes[2, 0].hist(sample.v, bins=60, color=BLUE)
    axes[2, 0].set_title("First-stage residual $\\hat v$")
    axes[2, 1].hexbin(sample.v, sample.x, gridsize=45, cmap="Blues", mincnt=1)
    axes[2, 1].set_title("$\\hat v$ vs log price")
    ols = np.polyfit(within.x, within.y, 1)[0]
    ols_c, cf_c = pooled_elasticities(train, v_hat)
    demand_resid = sample.y - ols * sample.x
    edges = np.quantile(sample.v, np.linspace(0, 1, 21))
    group = np.clip(np.searchsorted(edges, sample.v) - 1, 0, 19)
    axes[2, 2].plot(sample.v.groupby(group).mean(), demand_resid.groupby(group).mean(), marker="o", color=BLUE)
    axes[2, 2].set_title("OLS demand residual vs $\\hat v$\n(slope $\\neq$ 0: price is endogenous)", fontsize=9)
    values = [ols_c, cf_c, truth.beta_true.to_numpy()[frame.sku.unique()].mean()]
    bars = axes[2, 3].bar(["pooled\nOLS", "control\nfunction", "true\nmean"], values,
                          color=[ORANGE, BLUE, MUTED], width=0.6)
    axes[2, 3].bar_label(bars, fmt="%.2f", padding=2)
    axes[2, 3].set_title("Pooled elasticity with controls")
    axes[2, 3].margins(y=0.2)
    fig.suptitle("Price-volume EDA by archetype (top) and control-function diagnostics (bottom)")
    fig.tight_layout()
    save(fig, path)


def main() -> None:
    configure_env()
    cfg = load_config()
    ensure_dirs(cfg)
    log = get_logger(cfg, "feature_viz")
    data, graph, models = (out_dir(cfg, n) for n in ("data", "graph", "models"))
    out = out_dir(cfg, "feature_visualizations")
    skus, truth = pd.read_csv(data / "skus.csv"), pd.read_csv(data / "sku_truth.csv")
    modality_distributions(graph, out / "modality_similarity_distributions.png")
    umap_clusters(graph, skus, truth, cfg["seed"], out / "umap_product_graph_clusters.png",
                  out / "umap_product_graph_clusters.html")
    degree_and_sparsity(graph, truth, out / "node_degree_and_sparsity.png")
    price_eda(cfg, data, models, truth, out / "price_volume_eda_and_endogeneity.png")
    log.info("feature figures written to %s", out)


if __name__ == "__main__":
    main()
