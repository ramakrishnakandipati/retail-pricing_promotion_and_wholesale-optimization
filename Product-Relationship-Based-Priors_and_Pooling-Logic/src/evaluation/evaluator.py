r"""Benchmark Graph-CAR against the taxonomy baseline.

$$\text{WAPE}=\frac{\sum|Q-\hat Q|}{\sum Q},\quad \text{RMSE}=\sqrt{\tfrac1n\sum(Q-\hat Q)^2},\quad
\text{coverage}=\tfrac1N\sum_i\mathbb I(\beta_i^{true}\in\text{HDI}_{90,i}),\quad
\text{lift}=\frac{\sum_i\Pi_i(P_i^*)-\sum_i\Pi_i(P_i^{cur})}{\sum_i\Pi_i(P_i^{cur})}$$

| Symbol | Meaning |
|---|---|
| $Q,\hat Q$ | observed and predicted weekly units (SKU, store) |
| $\beta_i^{true}$ | simulator elasticity |
| $\Pi_i(P)$ | expected gross profit, under the model posterior or the true simulated demand |

``oracle`` is the lift available to someone who knows the true demand curve.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from src.data.synthetic_retail_gen import CONTROL_NAMES
from src.models.endogeneity import pooled_elasticities, residuals
from src.models.price_optimizer import optimize_prices
from src.serving import MODELS, PricingEngine
from src.utils.config import ensure_dirs, load_config, out_dir
from src.utils.gpu_utils import audit, configure_env
from src.utils.logging_utils import get_logger

LABELS = {"graph_car": "Graph-CAR", "taxonomy": "Taxonomy baseline"}


def hdi(samples: np.ndarray, prob: float = 0.90) -> tuple[np.ndarray, np.ndarray]:
    """Narrowest interval per column of (S, N) draws."""
    s = np.sort(samples, axis=0)
    n = s.shape[0]
    width = int(np.floor(prob * n))
    spans = s[width:] - s[: n - width]
    start = spans.argmin(0)
    cols = np.arange(s.shape[1])
    return s[start, cols], s[start + width, cols]


def predict_rows(engine: PricingEngine, model: str, frame: pd.DataFrame, n_draws: int = 400) -> np.ndarray:
    """Posterior-mean E[Q] for observed rows. Warm rows use the control-function residual;
    cold rows have no first-stage SKU effect, so their residual is zero."""
    device = engine.device
    d = engine.draws[model]
    keep = np.arange(0, len(d["sigma"]), max(1, len(d["sigma"]) // n_draws))
    alpha, beta = engine.posterior[model]
    idx = frame.sku_idx.to_numpy()
    x = np.log(frame.price.to_numpy()) - np.log(engine.skus.base_price.to_numpy())[idx]
    controls = frame[CONTROL_NAMES].to_numpy() - engine.stage["control_mean"]
    warm = not engine.skus.is_cold.to_numpy()[idx].any()
    v = residuals(engine.stage, frame, device) if warm else np.zeros(len(frame))
    s2 = d["sigma"] ** 2 if warm else engine.sigma2_eff(model)

    def t(a, dtype=torch.float32):
        return torch.as_tensor(np.array(a), device=device, dtype=dtype)

    A, B, G, TH = t(alpha[keep]), t(beta[keep]), t(d["gamma"][keep]), t(d["theta"][keep])
    DL, S2 = t(d["delta"][keep]), t(s2[keep])
    sku, store = t(idx, torch.long), t(frame.store.to_numpy(), torch.long)
    X, V, C = t(x), t(v), t(controls)
    out = []
    for start in range(0, len(frame), 10_000):
        p = slice(start, start + 10_000)
        mu = (A[:, sku[p]] + G[:, store[p]] + B[:, sku[p]] * X[p] + DL[:, None] * V[p] + TH @ C[p].T)
        out.append(torch.expm1(mu + 0.5 * S2[:, None]).clamp_min(0).mean(0).cpu().numpy())
    return np.concatenate(out)


def forecast_metrics(actual: np.ndarray, pred: np.ndarray) -> dict:
    return {"wape": float(np.abs(actual - pred).sum() / actual.sum()),
            "rmse": float(np.sqrt(np.mean((actual - pred) ** 2)))}


def elasticity_metrics(draws: np.ndarray, truth: np.ndarray) -> dict:
    mean = draws.mean(0)
    lo, hi = hdi(draws)
    return {"mae": float(np.abs(mean - truth).mean()), "rmse": float(np.sqrt(np.mean((mean - truth) ** 2))),
            "coverage90": float(((truth >= lo) & (truth <= hi)).mean()), "mean_hdi_width": float((hi - lo).mean())}


class TrueDemand:
    """The simulator's demand curve, evaluated at the same control state the models price in."""

    def __init__(self, engine: PricingEngine, truth: pd.DataFrame, dgp: dict):
        theta = np.array([dgp["theta"][c] for c in CONTROL_NAMES])
        state = engine.stage["control_mean"].copy()
        state[CONTROL_NAMES.index("promo")] = 0.0
        self.alpha = truth.alpha_true.to_numpy()[None]
        self.beta = truth.beta_true.to_numpy()[None]
        self.gamma = np.array(dgp["store_effect"])[None]
        self.sigma2 = np.array([dgp["noise_idio"] ** 2 + dgp["noise_common"] ** 2])
        self.shift = np.array([theta @ state])
        self.engine = engine

    def optimum(self) -> dict:
        b, e = self.engine.cfg["business"], self.engine
        return optimize_prices(self.alpha, self.beta, self.gamma, self.sigma2, self.shift,
                               e.skus.base_price, e.market.current_price, e.market.current_cost,
                               band=b["price_band"], min_margin=b["min_margin"], grid=b["price_grid"],
                               device=e.device)

    def profit(self, prices: np.ndarray) -> np.ndarray:
        e = self.engine
        x = np.log(prices / e.skus.base_price.to_numpy())
        level = self.alpha[0][:, None] + self.gamma[0][None] + self.shift[0] + 0.5 * self.sigma2[0]
        units = np.maximum(np.exp(level + (self.beta[0] * x)[:, None]) - 1, 0).sum(1)
        return (prices - e.market.current_cost.to_numpy()) * units


def main() -> None:
    configure_env()
    cfg = load_config()
    ensure_dirs(cfg)
    log = get_logger(cfg, "evaluate")
    engine = PricingEngine(cfg)
    data, metrics, models = out_dir(cfg, "data"), out_dir(cfg, "metrics"), out_dir(cfg, "models")
    truth = pd.read_csv(data / "sku_truth.csv")
    test = pd.read_parquet(data / "panel_test.parquet")
    cold_rows = pd.read_parquet(data / "panel_coldstart.parquet")
    cold_rows = cold_rows[cold_rows.week >= cfg["data"]["n_weeks"] - cfg["data"]["holdout_weeks"]]
    true_demand = TrueDemand(engine, truth, json.loads((data / "dgp_truth.json").read_text()))
    oracle = true_demand.optimum()
    current = engine.market.current_price.to_numpy()
    true_current = true_demand.profit(current)

    summary = {"scenario": cfg["scenario"] or "main", "n_skus": len(engine.skus), "n_cold": len(engine.cold),
               "graph": engine.graph_stats, "models": {}}
    elasticity_rows, cold_eval, opt_records, lifts = [], [], {}, {}
    for name in MODELS:
        alpha, beta = engine.posterior[name]
        bt = truth.beta_true.to_numpy()
        warm_pred = predict_rows(engine, name, test)
        cold_pred = predict_rows(engine, name, cold_rows)
        keep = engine.thin(name)
        b = cfg["business"]
        res = optimize_prices(alpha[keep], beta[keep], engine.draws[name]["gamma"][keep],
                              engine.sigma2_eff(name)[keep], engine.control_shift(name)[keep],
                              engine.skus.base_price, current, engine.market.current_cost,
                              band=b["price_band"], min_margin=b["min_margin"], grid=b["price_grid"],
                              device=engine.device)
        true_star = true_demand.profit(res["p_star"])
        conv = json.loads((metrics / f"convergence_{name}.json").read_text())
        model_lift = 100 * (res["profit_star"].sum() / res["profit_current"].sum() - 1)
        true_lift = 100 * (true_star.sum() / true_current.sum() - 1)
        lifts[name] = {"model_expected_pct": float(model_lift), "true_demand_pct": float(true_lift)}
        d = engine.draws[name]
        summary["models"][name] = {
            "label": LABELS[name],
            "warm_oos": forecast_metrics(test.units.to_numpy(), warm_pred),
            "cold_demand": forecast_metrics(cold_rows.units.to_numpy(), cold_pred),
            "warm_elasticity": elasticity_metrics(beta[:, engine.warm], bt[engine.warm]),
            "cold_elasticity": elasticity_metrics(beta[:, engine.cold], bt[engine.cold]),
            "margin_lift": lifts[name],
            "hyperparameters": {k: engine.summary(d[k]) for k in
                                ("mu0", "rho", "tau", "delta", "sigma", "s_sku", "s_sub") if k in d},
            "convergence": conv, "train_seconds": conv["svi_seconds"] + conv["nuts_seconds"]}
        lo, hi = hdi(beta)
        for i, sku in enumerate(engine.skus.sku_id):
            elasticity_rows.append({"sku_id": sku, "model": name, "is_cold": bool(engine.skus.is_cold.iat[i]),
                                    **engine.summary(beta[:, i]), "hdi_low": float(lo[i]),
                                    "hdi_high": float(hi[i]), "beta_true": float(bt[i])})
        opt_records[name] = [
            {"sku_id": sku, "is_cold": bool(engine.skus.is_cold.iat[i]), "current_price": float(current[i]),
             "cost": float(engine.market.current_cost.iat[i]), "optimal_price": round(float(res["p_star"][i]), 2),
             "feasible": bool(res["feasible"][i]),
             "expected_unit_lift": float(res["units_star"][i] - res["units_current"][i]),
             "expected_profit_lift": float(res["profit_star"][i] - res["profit_current"][i]),
             "true_profit_lift": float(true_star[i] - true_current[i])}
            for i, sku in enumerate(engine.skus.sku_id)]
    summary["oracle_margin_lift_pct"] = float(100 * (true_demand.profit(oracle["p_star"]).sum()
                                                     / true_current.sum() - 1))
    summary["gpu_training_wall_clock_s"] = sum(m["train_seconds"] for m in summary["models"].values())

    for i in engine.cold:
        row = {"sku_id": engine.skus.sku_id.iat[i], "department": engine.skus.department.iat[i],
               "beta_true": float(truth.beta_true.iat[i])}
        for name in MODELS:
            draws = engine.posterior[name][1][:, i]
            row[f"{name}_mean"] = float(draws.mean())
            row[f"{name}_p05"], row[f"{name}_p95"] = (float(q) for q in np.quantile(draws, [0.05, 0.95]))
        cold_eval.append(row)

    # first-stage diagnostic: pooled within-SKU elasticity with and without the control function
    train = pd.read_parquet(data / "panel_train.parquet")
    naive, iv = pooled_elasticities(train, residuals(engine.stage, train, engine.device))
    summary["endogeneity"] = {"instrument_F": engine.stage["instrument_F"], "pooled_ols_elasticity": naive,
                              "pooled_control_function_elasticity": iv,
                              "true_mean_elasticity": float(truth.beta_true.to_numpy()[engine.warm].mean())}

    (metrics / "benchmark_summary.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame(elasticity_rows).to_csv(metrics / "sku_elasticities.csv", index=False)
    pd.DataFrame(cold_eval).to_csv(metrics / "cold_start_eval.csv", index=False)
    (metrics / "optimization_results.json").write_text(json.dumps(
        {"summary": lifts, "business": cfg["business"], "results": opt_records}, indent=1))
    audit(cfg, "evaluate", include_jax=False)
    for name, m in summary["models"].items():
        log.info("%s | warm WAPE %.4f RMSE %.2f | cold beta MAE %.3f | cov %.2f | lift model %.2f%% true %.2f%%",
                 name, m["warm_oos"]["wape"], m["warm_oos"]["rmse"], m["cold_elasticity"]["mae"],
                 m["warm_elasticity"]["coverage90"], m["margin_lift"]["model_expected_pct"],
                 m["margin_lift"]["true_demand_pct"])
    log.info("endogeneity: %s | oracle lift %.2f%%", summary["endogeneity"], summary["oracle_margin_lift_pct"])


if __name__ == "__main__":
    main()
