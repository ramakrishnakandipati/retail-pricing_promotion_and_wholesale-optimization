"""Full pipeline: simulate, train, optimize, evaluate and save every artifact.

    python -m src.pipeline.train_and_evaluate [--config configs/config.yaml]
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from typing import Any, Dict

import numpy as np
import pandas as pd
from scipy.stats import poisson

from src.data.feature_engineering import build_features, history_state, origin_day, time_split
from src.data.synthetic_generator import COVARIATES, World, build_world, calendar_features, simulate_regime
from src.evaluation import metrics, visualizer
from src.models.baselines import XGBDemandModel, uncensored_poisson, xgb_device
from src.models.censored_demand import CensoredNegBinModel, CensoredPoissonModel, to_tensors, train_model
from src.optimization.lagrangian_pricer import solve_on_grid, solve_parametric
from src.utils.device import get_device, gpu_name, load_config, output_dir, seed_everything
from src.utils.logger import get_logger

NEURAL = ("uncensored_poisson", "censored_poisson", "censored_negbin")
MODEL_KEYS = ("naive_xgb", "drop_oos_xgb", *NEURAL)


def regime_key(rate: float) -> str:
    return str(int(round(rate * 100)))


def pricing_problem(world: World, cfg: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """The common decision problem: price every SKU for T days from the test start."""
    opt = cfg["optimization"]
    horizon = opt["horizon_days"]
    n = len(world.sku)
    start = cfg["simulation"]["n_days"] - int(
        cfg["simulation"]["n_days"] * (1 - cfg["split"]["train_frac"] - cfg["split"]["val_frac"]))
    days = np.arange(start, start + horizon)
    cov = np.zeros((n, horizon, len(COVARIATES)))
    cal = calendar_features(days)
    for j, name in enumerate(COVARIATES[3:], start=3):
        cov[..., j] = cal[name][None, :]
    ref = world.sku["ref_price"].to_numpy()
    beta = world.sku["beta_true"].to_numpy()
    log_scale = world.sku["alpha_true"].to_numpy()[:, None] + cov @ world.gamma
    ref_demand = np.exp(log_scale + beta[:, None] * np.log(ref)[:, None]).sum(1)
    grid = np.linspace(opt["price_min_ratio"], opt["price_max_ratio"], opt["price_grid_size"])
    return {
        "days": days, "covariates": cov, "ref": ref, "beta": beta, "log_scale": log_scale,
        "cost": world.sku["unit_cost"].to_numpy(),
        "p_min": ref * opt["price_min_ratio"], "p_max": ref * opt["price_max_ratio"],
        "price_grid": ref[:, None] * grid[None, :],
        "inventories": [np.maximum(np.round(r * ref_demand), 1.0) for r in opt["inventory_ratios"]],
    }


def xgb_demand_grid(model: XGBDemandModel, world: World, problem, state: pd.DataFrame) -> np.ndarray:
    """Tabulate XGBoost demand for every (SKU, horizon day, grid price)."""
    n, horizon, _ = problem["covariates"].shape
    size = problem["price_grid"].shape[1]
    sku = np.repeat(np.arange(n), horizon * size)
    frame = pd.DataFrame(np.repeat(problem["covariates"].reshape(n * horizon, -1), size, axis=0), columns=COVARIATES)
    frame["sku_idx"] = sku
    frame["ref_price"] = problem["ref"][sku]
    categories = sorted(world.sku["category"].unique())
    frame["category_code"] = pd.Categorical(world.sku["category"], categories=categories).codes[sku]
    for name in state.columns:
        frame[name] = state[name].fillna(0.0).to_numpy()[sku]
    price = np.tile(problem["price_grid"], (1, horizon)).ravel()
    return model.predict_at_price(frame.assign(price=price), price).reshape(n, horizon, size)


def true_demand_draws(world: World, problem, prices: np.ndarray, gamma_mix: np.ndarray, uniform: np.ndarray) -> np.ndarray:
    """NB demand at the given prices with common random numbers across policies."""
    mu = np.exp(problem["log_scale"] + problem["beta"][:, None] * np.log(prices))
    return poisson.ppf(uniform, mu[None] * gamma_mix)


def evaluate_pricing(world, cfg, problem, models, state, device) -> Dict[str, Dict[str, float]]:
    opt = cfg["optimization"]
    rng = np.random.default_rng(cfg["seed"] + 7)
    shape = (opt["simulation_draws"],) + problem["log_scale"].shape
    gamma_mix = rng.gamma(world.phi, 1.0 / world.phi, shape)
    uniform = rng.random(shape)
    bounds = (problem["p_min"], problem["p_max"], opt["bisection_iters"], device)
    grids = {k: xgb_demand_grid(models[k], world, problem, state) for k in ("naive_xgb", "drop_oos_xgb")}

    totals: Dict[str, list] = {}
    for inventory in problem["inventories"]:
        solutions = {
            "oracle": solve_parametric(problem["log_scale"], problem["beta"], problem["cost"], inventory, *bounds)
        }
        for key, grid in grids.items():
            solutions[key] = solve_on_grid(problem["price_grid"], grid, problem["cost"], inventory,
                                           opt["bisection_iters"], device)
        for key in NEURAL:
            model = models[key]
            log_scale = model.alpha().detach().cpu().numpy()[:, None] + problem["covariates"] @ model.weights()
            solutions[key] = solve_parametric(log_scale, model.elasticities(), problem["cost"], inventory, *bounds)
        for key, solution in solutions.items():
            prices = solution.prices.cpu().numpy()
            draws = true_demand_draws(world, problem, prices, gamma_mix, uniform)
            outcome = metrics.realized_outcomes(prices, problem["cost"], inventory, draws)
            totals.setdefault(key, []).append(outcome)
    return {k: {m: float(np.mean([o[m] for o in v])) for m in v[0]} for k, v in totals.items()}


def predict_frame(key: str, model, frame: pd.DataFrame) -> np.ndarray:
    if key in NEURAL:
        return model.predict(frame["sku_idx"].to_numpy(), frame["price"].to_numpy(), frame[COVARIATES].to_numpy())
    return model.predict(frame)


def run_regime(world: World, cfg, rate: float, problem, device, xgb_dev: str, logger) -> Dict[str, Any]:
    raw, actual = simulate_regime(world, cfg, rate)
    origin = origin_day(cfg)
    frame = build_features(raw, world.sku, origin)
    train, val, test = time_split(frame, cfg)
    logger.info("regime %s%%: censored share %.3f, train/val/test rows %d/%d/%d",
                regime_key(rate), actual, len(train), len(val), len(test))
    n, ref = len(world.sku), world.sku["ref_price"].to_numpy()

    models, histories, seconds = {}, {}, {}
    for key, drop in (("naive_xgb", False), ("drop_oos_xgb", True)):
        started = time.time()
        models[key] = XGBDemandModel(cfg, drop, xgb_dev).fit(train, val)
        seconds[key] = time.time() - started
    builders = {
        "uncensored_poisson": lambda: uncensored_poisson(n, len(COVARIATES), ref),
        "censored_poisson": lambda: CensoredPoissonModel(n, len(COVARIATES), ref),
        "censored_negbin": lambda: CensoredNegBinModel(n, len(COVARIATES), ref),
    }
    tensors = (to_tensors(train, COVARIATES, device), to_tensors(val, COVARIATES, device))
    for key, build in builders.items():
        seed_everything(cfg["seed"])
        started = time.time()
        models[key] = build()
        histories[key] = train_model(models[key], *tensors, cfg, device, logger, key)
        seconds[key] = time.time() - started

    estimates = {k: models[k].elasticities(frame[frame["day"] <= origin], n) for k in ("naive_xgb", "drop_oos_xgb")}
    estimates.update({k: models[k].elasticities() for k in NEURAL})
    truth = world.sku["beta_true"].to_numpy()
    predictions = {k: predict_frame(k, models[k], test) for k in MODEL_KEYS}
    censored = test["stockout"].to_numpy() == 1
    demand, mu_true = test["demand_true"].to_numpy(), test["mu_true"].to_numpy()

    state = history_state(frame, origin)
    pricing = evaluate_pricing(world, cfg, problem, models, state, device)
    results = {}
    for key in MODEL_KEYS:
        results[key] = {
            "elasticity_mape": metrics.elasticity_mape(estimates[key], truth),
            "oos_wape": metrics.wape(predictions[key][censored], demand[censored]),
            "oos_bias_pct": metrics.bias_pct(predictions[key][censored], mu_true[censored]),
            "all_wape": metrics.wape(predictions[key], demand),
            "train_seconds": round(seconds[key], 2),
            **pricing[key],
        }
    results["oracle"] = {
        "elasticity_mape": 0.0,
        "oos_wape": metrics.wape(mu_true[censored], demand[censored]),
        "oos_bias_pct": 0.0,
        "all_wape": metrics.wape(mu_true, demand),
        "train_seconds": 0.0,
        **pricing["oracle"],
    }
    for key in results:
        results[key]["margin_lift_pct"] = metrics.margin_lift_pct(
            results[key]["gross_margin"], results["naive_xgb"]["gross_margin"])
        logger.info("regime %s%% %-18s beta_mape=%6.2f oos_wape=%6.2f margin=%8.1f lift=%6.2f%% stockout=%5.2f%%",
                    regime_key(rate), key, results[key]["elasticity_mape"], results[key]["oos_wape"],
                    results[key]["gross_margin"], results[key]["margin_lift_pct"], results[key]["stockout_rate"])
    return {
        "frame": frame, "test": test, "models": models, "estimates": estimates, "predictions": predictions,
        "state": state, "histories": histories,
        "summary": {"target_rate": rate, "actual_rate": actual, "models": results},
    }


def build_frontier(world, cfg, problem, model, device) -> Dict[str, Any]:
    """Three stock regimes for one demonstration SKU, plus the full stock curve."""
    horizon = cfg["frontier"]["horizon_days"]
    levels = cfg["frontier"]["inventory_levels"]
    cov = problem["covariates"][:, :horizon]
    if cov.shape[1] < horizon:
        raise ValueError("frontier.horizon_days must not exceed optimization.horizon_days")
    log_scale = model.alpha().detach().cpu().numpy()[:, None] + cov @ model.weights()
    beta = model.elasticities()
    bounds = (problem["p_min"], problem["p_max"], cfg["optimization"]["bisection_iters"], device)
    free = solve_parametric(log_scale, beta, problem["cost"], 1e12, *bounds).demand.sum(1).cpu().numpy()
    floor = np.exp(log_scale + beta[:, None] * np.log(problem["p_max"])[:, None]).sum(1)
    # A SKU for which "scarce" is still solvable by price and "abundant" is not binding.
    eligible = (floor < levels["scarce"]) & (free > levels["moderate"]) & (free < levels["abundant"])
    pool = np.flatnonzero(eligible) if eligible.any() else np.arange(len(beta))
    i = int(pool[np.argmin(np.abs(free[pool] - 1.5 * levels["moderate"]))])

    def solve(inventories):
        count = len(inventories)
        return solve_parametric(
            np.repeat(log_scale[i:i + 1], count, axis=0), beta[i], problem["cost"][i], np.asarray(inventories, float),
            problem["p_min"][i], problem["p_max"][i], cfg["optimization"]["bisection_iters"], device)

    main = solve(list(levels.values()))
    regimes = {}
    for row, (name, inventory) in enumerate(levels.items()):
        regimes[name] = {
            "inventory": inventory,
            "shadow_price": float(main.shadow_price[row]),
            "prices": main.prices[row].cpu().numpy().tolist(),
            "sales": main.sales[row].cpu().numpy().tolist(),
            "margin": float(main.margin[row]),
            "rationed": bool(main.rationed[row]),
        }
    stock = np.linspace(levels["scarce"] * 0.75, levels["abundant"] * 1.05, 120)
    curve = solve(stock)
    return {
        "sku_id": world.sku["sku_id"].iloc[i], "horizon": horizon, "regimes": regimes,
        "curve": {
            "inventory": stock.tolist(),
            "shadow_price": curve.shadow_price.cpu().numpy().tolist(),
            "margin": curve.margin.cpu().numpy().tolist(),
        },
    }


def save_serving_artifacts(world, cfg, run, rate, device, xgb_dev) -> None:
    models_dir = output_dir(cfg, "models")
    for key, model in run["models"].items():
        model.save(models_dir / (f"{key}.pt" if key in NEURAL else f"{key}.json"))
    sku = world.sku.copy()
    for name in run["state"].columns:
        sku[name] = run["state"][name].fillna(0.0).to_numpy()
    for key in MODEL_KEYS:
        sku[f"beta_{key}"] = run["estimates"][key]
    meta = {
        "version": datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"),
        "regime": regime_key(rate),
        "trained_on": str(device),
        "xgboost_device": xgb_dev,
        "covariates": COVARIATES,
        "categories": sorted(world.sku["category"].unique()),
        "skus": sku.to_dict(orient="records"),
    }
    (models_dir / "serving.json").write_text(json.dumps(meta), encoding="utf-8")


def save_plots(world, cfg, run, frontier, table, device) -> None:
    plots, features = output_dir(cfg, "plots"), output_dir(cfg, "feature_visualizations")
    test = run["test"].copy()
    for key in MODEL_KEYS:
        test[f"pred_{key}"] = run["predictions"][key]

    # Showcase the SKU and 60-day window with the most promotional stockouts.
    test["promo_stockout"] = ((test["stockout"] == 1) & (test["promo_depth"] > 0)).astype(int)
    sku_idx = test.groupby("sku_idx")["promo_stockout"].sum().idxmax()
    one = test[test["sku_idx"] == sku_idx]
    window = one["promo_stockout"].rolling(min(60, len(one))).sum().to_numpy()
    end = int(np.nanargmax(window)) + 1
    visualizer.demand_censorship_recovery(one.iloc[max(end - 60, 0):end], world.sku["sku_id"].iloc[sku_idx],
                                          plots / "demand_censorship_recovery.png")
    visualizer.elasticity_recovery(world.sku["beta_true"].to_numpy(), run["estimates"],
                                   plots / "elasticity_recovery_comparison.png")
    visualizer.shadow_price_frontier(frontier, plots / "shadow_price_efficient_frontier.png",
                                     plots / "shadow_price_efficient_frontier.html")
    visualizer.margin_lift_by_regime(table, plots / "margin_lift_by_oos_regime.png",
                                     plots / "margin_lift_by_oos_regime.html")
    visualizer.censorship_heatmap(run["frame"], features / "stockout_censorship_heatmap.png")
    visualizer.feature_drivers(
        COVARIATES,
        {"true": world.gamma, "censored_negbin": run["models"]["censored_negbin"].weights(),
         "uncensored_poisson": run["models"]["uncensored_poisson"].weights()},
        run["models"]["naive_xgb"].feature_importance(),
        features / "feature_importance_and_drivers.png",
    )

    frame = run["frame"].copy()
    for key in ("naive_xgb", "censored_negbin"):
        frame[f"pred_{key}"] = predict_frame(key, run["models"][key], frame)
    columns = ["sku_id", "day", "price", "promo_depth", "inv_start", "inv_end", "sales", "stockout",
               "demand_true", "pred_naive_xgb", "pred_censored_negbin"]
    frame[columns].to_csv(output_dir(cfg, "data") / "history.csv.gz", index=False)


def main(config_path: str | None = None) -> Dict[str, Any]:
    cfg = load_config(config_path)
    logger = get_logger("pipeline", output_dir(cfg, "logs") / "training.log")
    seed_everything(cfg["seed"])
    device = get_device(cfg["device"]["prefer_cuda"])
    xgb_dev = xgb_device(cfg["device"]["prefer_cuda"])
    logger.info("torch device=%s gpu=%s xgboost device=%s", device, gpu_name(), xgb_dev)

    started = time.time()
    world = build_world(cfg)
    problem = pricing_problem(world, cfg)
    primary = cfg["simulation"]["primary_regime"]
    regimes, rows, primary_run = {}, [], None
    for rate in cfg["simulation"]["regimes"]:
        run = run_regime(world, cfg, rate, problem, device, xgb_dev, logger)
        key = regime_key(rate)
        regimes[key] = run["summary"]
        rows += [{"regime": int(key), "model": m, **v} for m, v in run["summary"]["models"].items()]
        if np.isclose(rate, primary):
            primary_run = run
    if primary_run is None:
        raise ValueError("simulation.primary_regime must be one of simulation.regimes")

    table = pd.DataFrame(rows)
    frontier = build_frontier(world, cfg, problem, primary_run["models"]["censored_negbin"], device)
    save_serving_artifacts(world, cfg, primary_run, primary, device, xgb_dev)
    save_plots(world, cfg, primary_run, frontier, table, device)

    scores = regimes[regime_key(primary)]["models"]
    naive, ours = scores["naive_xgb"], scores["censored_negbin"]
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "device": str(device), "gpu": gpu_name(), "xgboost_device": xgb_dev,
        "runtime_seconds": round(time.time() - started, 1),
        "primary_regime": regime_key(primary),
        "headline": {
            "comparison": "censored_negbin vs naive_xgb",
            "elasticity_mape_naive": naive["elasticity_mape"],
            "elasticity_mape_censored": ours["elasticity_mape"],
            "elasticity_mape_reduction_pct": (1 - ours["elasticity_mape"] / naive["elasticity_mape"]) * 100,
            "oos_wape_naive": naive["oos_wape"],
            "oos_wape_censored": ours["oos_wape"],
            "oos_wape_improvement_pct": (1 - ours["oos_wape"] / naive["oos_wape"]) * 100,
            "gross_margin_lift_pct": ours["margin_lift_pct"],
        },
        "regimes": regimes,
        "frontier": {k: v for k, v in frontier.items() if k != "curve"},
    }
    metrics_dir = output_dir(cfg, "metrics")
    (metrics_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    table.to_csv(metrics_dir / "benchmark_by_regime.csv", index=False)
    (metrics_dir / "training_history.json").write_text(json.dumps(primary_run["histories"]), encoding="utf-8")
    logger.info("pipeline finished in %.1fs; headline=%s", summary["runtime_seconds"], summary["headline"])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    main(parser.parse_args().config)
