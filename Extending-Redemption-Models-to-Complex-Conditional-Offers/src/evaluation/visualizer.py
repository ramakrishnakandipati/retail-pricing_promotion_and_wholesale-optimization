"""Writes the diagnostic PNGs to ``outputs/plots`` and ``outputs/feature_visualizations``."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from matplotlib.colors import LinearSegmentedColormap

from src.features.offer_decomposer import complexity, marginal_rate, threshold_distance
from src.models import baseline_estimator
from src.serving import Service
from src.utils import load_config, out_dir, read_json, seed_everything
from src.utils.logger import get_logger

BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
RAMP = LinearSegmentedColormap.from_list("blues", ["#eef5fd", "#257de0", "#0d3b73"])
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 200, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "lines.linewidth": 2, "font.size": 10,
                     "legend.frameon": False})


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def bunching_histogram(cfg, path):
    trips = pd.read_parquet(out_dir(cfg, "data") / "trips.parquet")
    spend = trips[trips.offer_type == "multi_tier"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    bins = np.arange(-30, 31, 1.5)
    control = trips[trips.offer_type == "control"].y.to_numpy()
    for ax, T in zip(axes, (40, 60, 90)):
        offered = spend[spend.T1 == T].y - T
        ax.hist(control - T, bins=bins, density=True, color="#b9bec6", label="control (no offer)")
        ax.hist(offered, bins=bins, density=True, histtype="step", color=BLUE, linewidth=2, label="offer")
        ax.axvline(0, color=ORANGE, linestyle="--")
        ax.set(title=f"First threshold ${T}", xlabel="spend minus threshold ($)")
    axes[0].set_ylabel("density")
    axes[0].legend()
    save(fig, path)


def calibration(rows, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    bins = pd.qcut(rows.p_qual, 15, duplicates="drop")
    g = rows.groupby(bins, observed=True)[["p_qual", "qualified"]].mean()
    axes[0].plot([0, 1], [0, 1], color="#b9bec6", linestyle="--", label="perfect")
    axes[0].plot(g.p_qual, g.qualified, "o-", color=BLUE, markersize=7, label="holdout")
    axes[0].set(title="Qualification calibration", xlabel="predicted P(qualify)", ylabel="observed share")
    axes[0].legend()
    w = rows.groupby(["offer_type", "tier"])[["p_window", "in_window"]].mean()
    x = np.arange(len(w))
    axes[1].bar(x - 0.2, w.in_window, 0.38, color=BLUE, label="observed")
    axes[1].bar(x + 0.2, w.p_window, 0.38, color=ORANGE, label="predicted")
    axes[1].set_xticks(x, [f"{a.replace('_', ' ')}\ntier {b}" for a, b in w.index], fontsize=8)
    axes[1].set(title="Trips landing in [T, 1.05 T]", ylabel="share")
    axes[1].legend()
    save(fig, path)


def substitution(service, path):
    fam = service.families[0]
    prices = np.linspace(0.6, 1.1, 40) * sum(fam["prices"])
    rows = [service.predict_bundle({"family_id": 0, "trio_price": float(p)}) for p in prices]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    series = {"a la carte": lambda r: sum(r["shares"][k] for k in ("item_1", "item_2", "item_3", "all_separate")),
              "bundle duo": lambda r: r["shares"]["bundle_duo"], "bundle trio": lambda r: r["shares"]["bundle_trio"]}
    for (label, f), color in zip(series.items(), (BLUE, ORANGE, AQUA)):
        axes[0].plot(prices, [f(r) for r in rows], color=color, label=label)
    axes[0].set(title=f"{fam['name']}: choice shares", xlabel="trio bundle price ($)", ylabel="share of shoppers")
    axes[0].legend()
    lambdas = np.linspace(0.15, 1.0, 25)
    grid = np.array([[service.predict_bundle({"family_id": 0, "trio_price": float(p), "lambda_b": float(l)})["bcr"]
                      for p in prices[::2]] for l in lambdas])
    im = axes[1].imshow(grid, origin="lower", aspect="auto", cmap=RAMP,
                        extent=[prices[0], prices[-1], lambdas[0], lambdas[-1]])
    axes[1].grid(False)
    axes[1].set(title="Cannibalization ratio (BCR) surface", xlabel="trio bundle price ($)", ylabel="lambda, bundle nest")
    fig.colorbar(im, ax=axes[1], label="BCR")
    save(fig, path)


def frontier(results, min_redemption, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    chosen = [r for r in results if r["segment"] and r["offer_type"] == "spend" and r["n_tiers"] == 1]
    limits = np.linspace(0, 1, 101)
    for r, color in zip(chosen, (BLUE, ORANGE, AQUA, VIOLET)):
        f = pd.DataFrame(r["frontier"])
        f = f[f.redemption >= min_redemption]
        best = [f[f.osr <= limit].delta_gm.max() for limit in limits]
        ax.plot(limits, best, color=color, label=r["segment"])
    ax.axvline(chosen[0]["tau_osr"], color="#666666", linestyle="--", label="OSR limit")
    ax.axhline(0, color="#666666", linewidth=1)
    ax.set_ylim(bottom=max(ax.get_ylim()[0], -4))
    ax.set(title="Best incremental margin available under each subsidy limit",
           xlabel="maximum organic subsidy rate", ylabel="incremental margin per shopper ($)")
    ax.legend()
    save(fig, path)


def discount_curve(cfg, service, path):
    base = torch.as_tensor(service.baseline_spend[:20000])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = torch.linspace(0, 40, 400)
    for R, color in ((2, BLUE), (5, ORANGE), (10, AQUA)):
        axes[0].plot(x, marginal_rate(R, x, 1.0, cfg["economics"]["epsilon"]), color=color, label=f"reward ${R}")
    axes[0].set(yscale="log", title="Marginal discount rate", xlabel="threshold distance ($)", ylabel="r_marg")
    axes[0].legend()
    distance = threshold_distance(60.0, base)
    rate = marginal_rate(5.0, distance, 1.0, cfg["economics"]["epsilon"])
    axes[1].hist(np.log10(rate.numpy()), bins=60, color=BLUE)
    axes[1].set(title=r"Across shoppers: spend \$60, get \$5", xlabel="log10 r_marg (right spike: organic)",
                ylabel="shoppers")
    save(fig, path)


def heatmap(ax, values, xlabels, ylabels, fmt):
    ax.imshow(values, cmap=RAMP, aspect="auto")
    ax.set_xticks(range(len(xlabels)), xlabels)
    ax.set_yticks(range(len(ylabels)), ylabels)
    ax.grid(False)
    for (i, j), v in np.ndenumerate(values):
        ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8,
                color="white" if v > values.min() + 0.55 * np.ptp(values) else "#191919")


def complexity_heatmap(cfg, path):
    units = [0, 1, 2, 3, 5, 8]
    flags = [("plain", 0, 0), ("multi-category", 1, 0), ("exact SKU", 0, 1), ("both", 1, 1)]
    values = np.array([[float(complexity(m, e, u, cfg["economics"]["friction_weights"])) for u in units]
                       for _, m, e in flags])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    heatmap(ax, values, units, [f[0] for f in flags], "{:.2f}")
    ax.set(title="Hurdle complexity score H", xlabel="required units")
    save(fig, path)


def distance_heatmap(service, path):
    thresholds = [30, 40, 50, 60, 75, 90, 120]
    seg = service.shoppers.segment.to_numpy()
    values = np.array([[np.clip(t - service.baseline_spend[seg == s], 0, None).mean() for t in thresholds]
                       for s in range(len(service.segments))])
    fig, ax = plt.subplots(figsize=(9, 3.6))
    heatmap(ax, values, [f"${t}" for t in thresholds], service.segments, "{:.0f}")
    ax.set(title="Mean threshold distance ($) by segment", xlabel="threshold")
    save(fig, path)


def importance(cfg, service, path):
    booster = xgb.Booster()
    booster.load_model(out_dir(cfg, "models") / "baseline_spend.json")
    sample = service.shoppers.sample(2000, random_state=cfg["seed"]).shopper_id.to_numpy()
    rng = np.random.default_rng(cfg["seed"])
    rows = pd.DataFrame({"shopper_id": sample, "dow": rng.integers(0, 7, 2000), "payweek": rng.integers(0, 2, 2000),
                         "month": rng.integers(0, 6, 2000), "focal_category": 0})
    rows["weekend"] = (rows.dow >= 5).astype(int)
    X = baseline_estimator.feature_frame(rows, service.shoppers)[baseline_estimator.SPEND_FEATURES]
    shap_values = booster.predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]      # exact TreeSHAP
    mean = pd.Series(np.abs(shap_values).mean(0), index=X.columns).sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(mean.index, mean.values, height=0.6, color=BLUE)
    ax.set(title="Baseline spend model: mean |SHAP| value", xlabel="dollars of predicted spend")
    save(fig, path)


def visualize(cfg: dict) -> None:
    log = get_logger("visualizer", cfg=cfg)
    seed_everything(cfg["seed"])
    plots, features = out_dir(cfg, "plots"), out_dir(cfg, "feature_visualizations")
    service = Service(cfg)
    rows = pd.read_parquet(out_dir(cfg, "data") / "holdout_scores.parquet")
    bunching_histogram(cfg, plots / "threshold_bunching_histogram.png")
    calibration(rows, plots / "hurdle_calibration_curve.png")
    substitution(service, plots / "nested_logit_substitution.png")
    frontier(read_json(out_dir(cfg, "metrics") / "optimization_results.json"),
             cfg["guardrails"]["min_redemption"], plots / "margin_vs_osr_frontier.png")
    discount_curve(cfg, service, features / "marginal_discount_curve.png")
    complexity_heatmap(cfg, features / "hurdle_complexity_heatmap.png")
    distance_heatmap(service, features / "threshold_distance_heatmap.png")
    importance(cfg, service, features / "baseline_feature_importance.png")
    log.info("saved %d plots and %d feature visualizations", len(list(plots.glob("*.png"))),
             len(list(features.glob("*.png"))))


if __name__ == "__main__":
    visualize(load_config())
