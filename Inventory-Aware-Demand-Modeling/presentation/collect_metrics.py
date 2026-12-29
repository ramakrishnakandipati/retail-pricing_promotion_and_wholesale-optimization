"""Every model at every stage of the flow, for the presentation.

Uses the saved checkpoints and the same common random numbers as the benchmark,
and writes outputs/metrics/model_comparison.json.

    python presentation/collect_metrics.py      (project .venv, after run_e2e.sh)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.data.feature_engineering import HISTORY_FEATURES
from src.evaluation import metrics
from src.models.baselines import XGBDemandModel
from src.models.censored_demand import load_model
from src.optimization.lagrangian_pricer import solve_on_grid, solve_parametric
from src.pipeline.flow import FlowBuilder, SCENARIOS
from src.pipeline.train_and_evaluate import MODEL_KEYS, NEURAL, xgb_demand_grid
from src.utils.device import output_dir


def main() -> None:
    builder = FlowBuilder()
    cfg, problem, engine, world = builder.cfg, builder.problem, builder.engine, builder.world
    device, iters = engine.device, cfg["optimization"]["bisection_iters"]
    models_dir = output_dir(cfg, "models")
    ref = problem["ref"]
    at_ref = np.argmin(np.abs(problem["price_grid"] - ref[:, None]), axis=1)

    neural, grids = {}, {}
    for key in NEURAL:
        model = load_model(models_dir / f"{key}.pt", device)
        log_scale = model.alpha().detach().cpu().numpy()[:, None] + problem["covariates"] @ model.weights()
        neural[key] = (log_scale, model.elasticities())
    grids["naive_xgb"] = builder.naive_grid
    drop = XGBDemandModel.load(cfg, models_dir / "drop_oos_xgb.json", True)
    grids["drop_oos_xgb"] = xgb_demand_grid(drop, world, problem, engine.skus[HISTORY_FEATURES])

    def solve(key: str, inventory: np.ndarray):
        if key == "oracle":
            return solve_parametric(problem["log_scale"], problem["beta"], problem["cost"], inventory,
                                    problem["p_min"], problem["p_max"], iters, device)
        if key in neural:
            log_scale, beta = neural[key]
            return solve_parametric(log_scale, beta, problem["cost"], inventory,
                                    problem["p_min"], problem["p_max"], iters, device)
        return solve_on_grid(problem["price_grid"], grids[key], problem["cost"], inventory, iters, device)

    def horizon_at_reference(key: str) -> np.ndarray:
        if key in grids:
            return grids[key][np.arange(len(ref)), :, at_ref].sum(1)
        log_scale, beta = (problem["log_scale"], problem["beta"]) if key == "oracle" else neural[key]
        return builder._total(log_scale, beta, ref)

    keys = [*MODEL_KEYS, "oracle"]
    truth = horizon_at_reference("oracle")
    stages = {}
    for key in keys:
        demand = horizon_at_reference(key)
        statuses, shadows, prices = [], [], []
        for inventory in problem["inventories"]:
            solution = solve(key, inventory)
            shadow, rationed = solution.shadow_price.cpu().numpy(), solution.rationed.cpu().numpy()
            statuses.append(np.where(rationed, 2, np.where(shadow > 0, 1, 0)))
            shadows.append(shadow[(shadow > 0) & ~rationed])
            prices.append((solution.prices.cpu().numpy() / ref[:, None]).mean())
        statuses, shadows = np.concatenate(statuses), np.concatenate(shadows)
        stages[key] = {
            "horizon_wape": metrics.wape(demand, truth),
            "horizon_bias": metrics.bias_pct(demand, truth),
            "share_unconstrained": float((statuses == 0).mean() * 100),
            "share_scarce": float((statuses == 1).mean() * 100),
            "share_rationed": float((statuses == 2).mean() * 100),
            "mean_shadow_price": float(shadows.mean()) if shadows.size else 0.0,
            "price_ratio": float(np.mean(prices)),
        }

    flows = {}
    solved = {s: {k: solve(k, builder.stock_for(s)) for k in keys} for s in SCENARIOS}
    for scenario, number, i in builder.examples():
        inventory = float(builder.stock_for(scenario)[i])
        row = engine.skus.iloc[i]
        rows = {}
        for key in keys:
            solution = solved[scenario][key]
            price = solution.prices[i].cpu().numpy()
            rows[key] = {
                "elasticity": float(world.sku["beta_true"].iloc[i] if key == "oracle" else row[f"beta_{key}"]),
                "horizon_demand": float(horizon_at_reference(key)[i]),
                "shadow_price": float(solution.shadow_price[i]),
                "price": float(price.mean()),
                **builder._replay(i, price, inventory),
            }
        flows[f"{scenario}_{number}"] = {"sku_id": row["sku_id"], "inventory": inventory, "models": rows}

    path = output_dir(cfg, "metrics") / "model_comparison.json"
    path.write_text(json.dumps({"stages": stages, "flows": flows}, indent=1), encoding="utf-8")
    print(f"wrote {path}")
    for key, values in stages.items():
        print(f"{key:<20}", {k: round(v, 2) for k, v in values.items()})


if __name__ == "__main__":
    main()
