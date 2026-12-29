"""Posterior diagnostics, elasticity comparisons and profit curves -> outputs/plots/."""
from __future__ import annotations

import arviz as az
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.evaluation.evaluator import hdi
from src.serving import MODELS, PricingEngine
from src.utils.config import ensure_dirs, load_config, out_dir
from src.utils.gpu_utils import configure_env
from src.utils.logging_utils import get_logger
from src.visualization.style import (BLUE, CATEGORICAL, INK, MODEL_COLOR, MODEL_LABEL, MUTED, ORANGE, plt, save)

SCALARS = {"mu0": r"$\mu_0$", "rho": r"$\rho$", "tau": r"$\tau$", "delta": r"$\delta$", "sigma": r"$\sigma$"}


def trace_and_rank(models_dir, path):
    idata = az.from_netcdf(str(models_dir / "graph_car_idata.nc"), engine="h5netcdf")
    fig, axes = plt.subplots(len(SCALARS), 3, figsize=(13, 2.1 * len(SCALARS)))
    for row, (name, label) in zip(axes, SCALARS.items()):
        chains = idata.posterior[name].values
        rhat = float(az.rhat(idata, var_names=[name])[name])
        ess = float(az.ess(idata, var_names=[name])[name])
        ranks = chains.ravel().argsort().argsort().reshape(chains.shape)
        for color, chain, rank in zip(CATEGORICAL, chains, ranks):
            row[0].plot(chain, color=color, linewidth=0.5, alpha=0.8)
            row[1].hist(chain, bins=40, density=True, histtype="step", color=color, linewidth=1)
            row[2].hist(rank, bins=20, range=(0, chains.size), histtype="step", color=color, linewidth=1)
        row[0].set_ylabel(label, fontsize=12)
        row[0].set_title(f"trace: R-hat={rhat:.3f}, ESS={ess:,.0f}", fontsize=9)
        row[1].set_title("posterior density by chain", fontsize=9)
        row[2].set_title("rank histogram (flat = mixed)", fontsize=9)
    fig.suptitle("Graph-CAR NUTS diagnostics")
    fig.tight_layout()
    save(fig, path)


def forest_selection(engine, truth, per_archetype: int = 5) -> np.ndarray:
    """A few warm and cold SKUs per archetype, spanning departments."""
    chosen = []
    for _, group in truth.groupby("archetype"):
        idx = group.sku_idx.to_numpy()
        warm = idx[~engine.skus.is_cold.to_numpy()[idx]]
        first_per_dept = engine.skus.iloc[warm].groupby("department").sku_idx.first().to_numpy()
        chosen.extend(first_per_dept[:per_archetype])
    chosen = np.array(chosen)
    return chosen[np.argsort(truth.beta_true.to_numpy()[chosen])]


def forest(engine, truth, path, html_path):
    idx = forest_selection(engine, truth)
    y = np.arange(len(idx))
    fig, ax = plt.subplots(figsize=(9, 0.24 * len(idx) + 1.5))
    inter = go.Figure()
    labels = [f"{engine.skus.sku_id.iat[i]} {truth.archetype.iat[i]}" for i in idx]
    for offset, name in zip((-0.18, 0.18), MODELS):
        draws = engine.posterior[name][1][:, idx]
        lo, hi = hdi(draws)
        mean = draws.mean(0)
        ax.hlines(y + offset, lo, hi, color=MODEL_COLOR[name], linewidth=2, label=f"{MODEL_LABEL[name]} 90% HDI")
        ax.plot(mean, y + offset, "o", color=MODEL_COLOR[name], markersize=3.5)
        inter.add_trace(go.Scatter(x=mean, y=labels, mode="markers", name=MODEL_LABEL[name],
                                   marker={"color": MODEL_COLOR[name]},
                                   error_x={"type": "data", "symmetric": False, "array": hi - mean,
                                            "arrayminus": mean - lo}))
    true = truth.beta_true.to_numpy()[idx]
    ax.plot(true, y, "|", color=INK, markersize=9, markeredgewidth=2, label="ground truth")
    inter.add_trace(go.Scatter(x=true, y=labels, mode="markers", name="ground truth",
                               marker={"color": INK, "symbol": "line-ns-open", "size": 10}))
    ax.set_yticks(y, labels, fontsize=7)
    ax.set_xlabel("own-price elasticity")
    ax.set_title("Elasticity forest: warm SKUs across archetypes and departments")
    ax.legend(loc="lower right")
    save(fig, path)
    inter.update_layout(template="plotly_white", height=20 * len(idx) + 200, xaxis_title="own-price elasticity")
    inter.write_html(html_path, include_plotlyjs="cdn")


def cold_scatter(engine, truth, path):
    true = truth.beta_true.to_numpy()[engine.cold]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5), sharex=True, sharey=True)
    for ax, name in zip(axes, MODELS):
        draws = engine.posterior[name][1][:, engine.cold]
        mean = draws.mean(0)
        lo, hi = hdi(draws)
        ax.vlines(true, lo, hi, color=MODEL_COLOR[name], alpha=0.3, linewidth=1.5)
        ax.plot(true, mean, "o", color=MODEL_COLOR[name], markersize=5)
        lim = [-3.6, 0.0]
        ax.plot(lim, lim, "--", color=MUTED, linewidth=1)
        corr = np.corrcoef(true, mean)[0, 1]
        ax.set_title(f"{MODEL_LABEL[name]}\nMAE {np.abs(mean - true).mean():.3f} | r {corr:.2f} | "
                     f"90% coverage {((true >= lo) & (true <= hi)).mean():.0%}")
        ax.set_xlabel("true elasticity")
    axes[0].set_ylabel("predicted elasticity (posterior mean, 90% HDI)")
    fig.suptitle(f"Cold-start elasticity recovery on {len(true)} held-out SKUs (dashed = perfect)")
    fig.tight_layout()
    save(fig, path)


def profit_curves(engine, truth, path):
    warm = engine.warm
    beta = engine.posterior["graph_car"][1].mean(0)
    order = warm[np.argsort(beta[warm])]
    picks = [order[int(q * (len(order) - 1))] for q in (0.05, 0.35, 0.65)] + [engine.cold[0]]
    fig, axes = plt.subplots(2, len(picks), figsize=(15, 6.4), sharex="col")
    for col, i in enumerate(picks):
        res = engine.optimize(engine.skus.sku_id.iat[i])
        c = res["curves"]
        price = np.array(c["price"])
        for ax, key, label in ((axes[0, col], "profit", "expected weekly gross profit"),
                               (axes[1, col], "units", "expected weekly units")):
            ax.fill_between(price, c[f"{key}_p05"], c[f"{key}_p95"], color=BLUE, alpha=0.18, label="90% band")
            ax.plot(price, c[f"{key}_mean"], color=BLUE, linewidth=2, label="posterior mean")
            ax.axvline(res["current_price"], color=MUTED, linestyle="--", label="current price")
            ax.axvline(res["optimal_price"], color=ORANGE, linewidth=2, label="optimal price $P^*$")
            if col == 0:
                ax.set_ylabel(label)
        kind = "cold" if engine.skus.is_cold.iat[i] else "warm"
        axes[0, col].set_title(f"{engine.skus.sku_id.iat[i]} ({kind}) elasticity {beta[i]:.2f}\n"
                               f"{res['current_price']:.2f} -> {res['optimal_price']:.2f}")
        axes[1, col].set_xlabel("price")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    save(fig, path)


def main() -> None:
    configure_env()
    cfg = load_config()
    ensure_dirs(cfg)
    log = get_logger(cfg, "model_plots")
    engine = PricingEngine(cfg)
    truth = pd.read_csv(out_dir(cfg, "data") / "sku_truth.csv")
    out = out_dir(cfg, "plots")
    trace_and_rank(out_dir(cfg, "models"), out / "mcmc_trace_and_hyperpriors.png")
    forest(engine, truth, out / "elasticity_forest_comparison.png", out / "elasticity_forest_comparison.html")
    cold_scatter(engine, truth, out / "cold_start_recovery_scatter.png")
    profit_curves(engine, truth, out / "price_optimization_profit_curves.png")
    log.info("model figures written to %s", out)


if __name__ == "__main__":
    main()
