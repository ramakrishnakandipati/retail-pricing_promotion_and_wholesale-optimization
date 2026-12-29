"""Publication-grade figures written to outputs/plots and outputs/feature_visualizations."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
from plotly.subplots import make_subplots

# Colorblind-validated categorical slots; color follows the model everywhere.
MODEL_COLORS = {
    "naive_xgb": "#f47230",
    "drop_oos_xgb": "#f2a600",
    "uncensored_poisson": "#6a4ce2",
    "censored_poisson": "#00b894",
    "censored_negbin": "#257de0",
    "oracle": "#666666",
}
MODEL_LABELS = {
    "naive_xgb": "Naive XGBoost (raw sales)",
    "drop_oos_xgb": "Drop-OOS XGBoost",
    "uncensored_poisson": "Uncensored Poisson",
    "censored_poisson": "Censored Poisson",
    "censored_negbin": "Censored NegBin",
    "oracle": "Oracle (true demand)",
}
REGIME_COLORS = {"abundant": "#257de0", "moderate": "#00b894", "scarce": "#f47230"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 300, "font.size": 10, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID,
        "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
        "legend.frameon": False, "axes.titlesize": 11, "lines.linewidth": 2.0,
    })


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def demand_censorship_recovery(history: pd.DataFrame, sku_id: str, path: Path) -> None:
    """history: one SKU's test-window rows with model predictions."""
    _style()
    fig, ax = plt.subplots(figsize=(12, 5))
    days = history["day"].to_numpy()
    for day in days[history["stockout"].to_numpy() == 1]:
        ax.axvspan(day - 0.5, day + 0.5, color="#000000", alpha=0.07, lw=0)
    ax.plot(days, history["demand_true"], color=INK, marker="o", ms=4, lw=1.2, label="True latent demand $D_t$")
    ax.plot(days, history["sales"], color=MUTED, ls=":", marker="x", ms=5, lw=1.2, label="Observed sales $y_t$")
    for key in ("naive_xgb", "drop_oos_xgb", "censored_negbin"):
        ax.plot(days, history[f"pred_{key}"], color=MODEL_COLORS[key], label=MODEL_LABELS[key])
    ax.set_xlabel("Day")
    ax.set_ylabel("Units per day")
    ax.set_title(f"{sku_id}: demand recovery in the test window (shaded days are censored)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    _save(fig, path)


def elasticity_recovery(truth: np.ndarray, estimates: Dict[str, np.ndarray], path: Path) -> None:
    _style()
    keys = ["naive_xgb", "drop_oos_xgb", "censored_negbin"]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6))
    low = min(truth.min(), *(estimates[k].min() for k in keys)) - 0.2
    high = max(truth.max(), *(estimates[k].max() for k in keys)) + 0.2
    for ax, key in zip(axes[:3], keys):
        ax.plot([low, high], [low, high], color=MUTED, lw=1, ls="--")
        ax.scatter(truth, estimates[key], s=16, alpha=0.75, color=MODEL_COLORS[key])
        ax.set(xlim=(low, high), ylim=(low, high), xlabel=r"True $\beta_i$", title=MODEL_LABELS[key])
    axes[0].set_ylabel(r"Estimated $\hat\beta_i$")
    edges = np.quantile(truth, np.linspace(0, 1, 7))
    bins = np.clip(np.searchsorted(edges, truth, side="right") - 1, 0, 5)
    centers = np.array([truth[bins == b].mean() for b in range(6)])
    for offset, key in zip((-0.04, 0.0, 0.04), keys):
        error = estimates[key] - truth
        axes[3].errorbar(
            centers + offset,
            [error[bins == b].mean() for b in range(6)],
            yerr=[error[bins == b].std() for b in range(6)],
            color=MODEL_COLORS[key], marker="o", capsize=3, label=MODEL_LABELS[key],
        )
    axes[3].axhline(0, color=MUTED, lw=1, ls="--")
    axes[3].set(xlabel=r"True $\beta_i$ (bin mean)", ylabel=r"$\hat\beta_i-\beta_i$ (mean $\pm$ sd)", title="Error by true elasticity")
    axes[3].legend(fontsize=8)
    fig.tight_layout()
    _save(fig, path)


def shadow_price_frontier(frontier: Dict, path: Path, html_path: Path) -> None:
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    days = np.arange(1, frontier["horizon"] + 1)
    for name, result in frontier["regimes"].items():
        color = REGIME_COLORS[name]
        label = f"{name} ($I$={result['inventory']}, $\\lambda^*$={result['shadow_price']:.2f})"
        axes[0, 0].plot(days, result["prices"], color=color, marker="o", ms=4, label=label)
        axes[0, 1].plot(days, result["inventory"] - np.cumsum(result["sales"]), color=color, marker="o", ms=4, label=label)
    axes[0, 0].set(title=r"Optimal price $p_t^*$", xlabel="Horizon day", ylabel="Price ($)")
    axes[0, 1].set(title="Remaining inventory", xlabel="Horizon day", ylabel="Units")
    axes[0, 0].legend(fontsize=8)
    curve = frontier["curve"]
    axes[1, 0].plot(curve["inventory"], curve["shadow_price"], color=INK)
    axes[1, 0].set(title=r"Shadow price $\lambda^*$ against stock", xlabel=r"$I_{total}$ (units)", ylabel=r"$\lambda^*$ (\$/unit)")
    axes[1, 1].plot(curve["inventory"], curve["margin"], color=INK)
    axes[1, 1].set(title="Efficient frontier: expected margin against stock", xlabel=r"$I_{total}$ (units)", ylabel="Expected gross margin (\\$)")
    for name, result in frontier["regimes"].items():
        for ax, key in ((axes[1, 0], "shadow_price"), (axes[1, 1], "margin")):
            ax.scatter(result["inventory"], result[key], color=REGIME_COLORS[name], s=60, zorder=3, edgecolor="white", linewidth=2)
    fig.suptitle(f"Scarcity pricing for {frontier['sku_id']} over {frontier['horizon']} days")
    fig.tight_layout()
    _save(fig, path)

    web = make_subplots(rows=1, cols=2, subplot_titles=("Optimal price ($)", "Remaining inventory (units)"))
    for name, result in frontier["regimes"].items():
        style = dict(name=name, legendgroup=name, line=dict(color=REGIME_COLORS[name]))
        web.add_trace(go.Scatter(x=days, y=result["prices"], **style), row=1, col=1)
        web.add_trace(go.Scatter(x=days, y=result["inventory"] - np.cumsum(result["sales"]), showlegend=False, **style), row=1, col=2)
    web.write_html(str(html_path), include_plotlyjs="cdn")


def margin_lift_by_regime(table: pd.DataFrame, path: Path, html_path: Path) -> None:
    """table: columns regime, model, gross_margin, stockout_rate."""
    _style()
    models = [m for m in MODEL_COLORS if m in set(table["model"])]
    regimes = sorted(table["regime"].unique())
    fig, axes = plt.subplots(2, 1, figsize=(12, 8.5), sharex=True)
    width = 0.8 / len(models)
    for i, model in enumerate(models):
        rows = table[table["model"] == model].set_index("regime").loc[regimes]
        x = np.arange(len(regimes)) + (i - (len(models) - 1) / 2) * width
        for ax, column, fmt in ((axes[0], "gross_margin", "{:,.0f}"), (axes[1], "stockout_rate", "{:.1f}")):
            bars = ax.bar(x, rows[column], width * 0.92, color=MODEL_COLORS[model], label=MODEL_LABELS[model])
            ax.bar_label(bars, labels=[fmt.format(v) for v in rows[column]], fontsize=7, padding=2)
    axes[0].set_ylabel("Realized gross margin per SKU-horizon (\\$)")
    axes[1].set_ylabel("Stockout rate (% of horizon days)")
    axes[1].set_xticks(np.arange(len(regimes)), [f"{r}% censored training data" for r in regimes])
    axes[0].legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    _save(fig, path)

    web = make_subplots(rows=2, cols=1, subplot_titles=("Realized gross margin ($)", "Stockout rate (%)"))
    for model in models:
        rows = table[table["model"] == model].set_index("regime").loc[regimes]
        for row, column in ((1, "gross_margin"), (2, "stockout_rate")):
            web.add_trace(go.Bar(x=[f"{r}%" for r in regimes], y=rows[column], name=MODEL_LABELS[model],
                                 marker_color=MODEL_COLORS[model], legendgroup=model, showlegend=row == 1), row=row, col=1)
    web.write_html(str(html_path), include_plotlyjs="cdn")


def censorship_heatmap(frame: pd.DataFrame, path: Path) -> None:
    _style()
    table = frame.assign(depth=(frame["promo_depth"] * 100).round().astype(int)).pivot_table(
        index="category", columns="depth", values="stockout", aggfunc="mean") * 100
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.grid(False)
    sns.heatmap(table, annot=True, fmt=".1f", cmap="Blues", linewidths=2, ax=ax, cbar_kws={"label": "Censored SKU-days (%)"})
    ax.set(xlabel="Promotional depth (% off)", ylabel="", title="Stockout censorship rate by category and promo depth")
    _save(fig, path)


def feature_drivers(names, gammas: Dict[str, np.ndarray], importance: Dict[str, float], path: Path) -> None:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    y = np.arange(len(names))
    series = [("true", INK), ("censored_negbin", MODEL_COLORS["censored_negbin"]),
              ("uncensored_poisson", MODEL_COLORS["uncensored_poisson"])]
    for i, (key, color) in enumerate(series):
        axes[0].barh(y + (i - 1) * 0.27, gammas[key], 0.25, color=color, label="True" if key == "true" else MODEL_LABELS[key])
    axes[0].set_yticks(y, names)
    axes[0].invert_yaxis()
    axes[0].set(title=r"Covariate effects $\hat\gamma$", xlabel="Log-demand effect")
    axes[0].legend()
    ordered = sorted(importance.items(), key=lambda kv: kv[1])
    axes[1].barh([k for k, _ in ordered], [v * 100 for _, v in ordered], color=MODEL_COLORS["naive_xgb"])
    axes[1].set(title="Naive XGBoost feature importance", xlabel="Share of total gain (%)")
    fig.tight_layout()
    _save(fig, path)
