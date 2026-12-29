"""End-to-end flow of individual pricing decisions, with the metrics produced at every stage.

One builder feeds the UI tab, outputs/metrics/flow_examples.json and the README
section, so all three show the same numbers.

There is one scenario per solver outcome (ample, scarce, rationed) with two SKUs
each. SKUs are picked from observable history and model estimates only: among
those eligible for the scenario, the one with the most censored training days and
the one with the fewest. Ground truth is used afterwards to check the decision.

    python -m src.pipeline.flow
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.data.feature_engineering import HISTORY_FEATURES, origin_day
from src.data.synthetic_generator import build_world
from src.evaluation import metrics
from src.optimization.lagrangian_pricer import solve_on_grid, solve_parametric
from src.pipeline.inference import InferenceService
from src.pipeline.train_and_evaluate import pricing_problem, true_demand_draws, xgb_demand_grid
from src.utils.device import load_config, output_dir

STAGES = ["Sales and stock history", "Demand recovery", "Horizon forecast",
          "Shadow price", "Price decision", "Ground-truth check"]
SCENARIOS = {
    "ample": "Ample stock: inventory does not bind",
    "scarce": "Scarce stock: price rations demand",
    "rationed": "Rationed: stock runs short even at the maximum price",
}
# Horizon stock as a multiple of the censored model's forecast demand.
STOCK_RULES = {
    "ample": (1.5, "inventory-blind price", "1.5 x forecast demand at the inventory-blind price"),
    "scarce": (0.5, "inventory-blind price", "0.5 x forecast demand at the inventory-blind price"),
    "rationed": (0.5, "maximum price", "0.5 x forecast demand at the maximum price"),
}
POLICIES = {
    "censored": "Censored NegBin, scarcity-aware",
    "blind": "Censored NegBin, ignores stock",
    "naive": "Naive XGBoost, scarcity-aware",
    "oracle": "Oracle (true demand)",
}


# "true mean" is the best any forecast can do: its error is pure demand noise.
PREDICTORS = ("pred_censored_negbin", "pred_naive_xgb", "mu_true")


def money(value: float, digits: int = 2) -> str:
    return f"{'-' if value < 0 else ''}${abs(value):,.{digits}f}"


class FlowBuilder:
    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        self.cfg = cfg or load_config()
        self.engine = engine = InferenceService(self.cfg)
        self.world = build_world(self.cfg)
        self.problem = problem = pricing_problem(self.world, self.cfg)
        self.history = pd.read_csv(output_dir(self.cfg, "data") / "history.csv.gz")
        summary = output_dir(self.cfg, "metrics") / "benchmark_summary.json"
        self.summary = json.loads(summary.read_text(encoding="utf-8"))
        self.origin = origin_day(self.cfg)
        train = self.history[self.history["day"] <= self.origin]
        self.censored_share = train.groupby("sku_id")["stockout"].mean().reindex(engine.skus["sku_id"]).to_numpy()

        model = engine.censored
        self.beta = model.elasticities()
        self.log_scale = model.alpha().detach().cpu().numpy()[:, None] + problem["covariates"] @ model.weights()
        state = engine.skus[HISTORY_FEATURES]
        self.naive_grid = xgb_demand_grid(engine.naive, self.world, problem, state)

        rng = np.random.default_rng(self.cfg["seed"] + 7)
        shape = (self.cfg["optimization"]["simulation_draws"],) + problem["log_scale"].shape
        self.gamma_mix = rng.gamma(self.world.phi, 1.0 / self.world.phi, shape)
        self.uniform = rng.random(shape)

        unbounded = self._solve(np.full(len(self.beta), 1e12))
        self.blind_price = unbounded.prices[:, 0].cpu().numpy()
        self.demand_blind = unbounded.demand.sum(1).cpu().numpy()
        self.demand_at_max = self._total(self.log_scale, self.beta, problem["p_max"])

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _total(log_scale, beta, price) -> np.ndarray:
        """Expected horizon demand at a single price per SKU."""
        return np.exp(log_scale + (beta * np.log(price))[:, None]).sum(1)

    def _solve(self, inventory, fixed_lambda: Optional[float] = None):
        p = self.problem
        return solve_parametric(self.log_scale, self.beta, p["cost"], inventory, p["p_min"], p["p_max"],
                                self.cfg["optimization"]["bisection_iters"], self.engine.device, fixed_lambda)

    def stock_for(self, scenario: str) -> np.ndarray:
        ratio, basis, _ = STOCK_RULES[scenario]
        demand = self.demand_at_max if basis == "maximum price" else self.demand_blind
        return np.maximum(np.round(ratio * demand), 1.0)

    def _policies(self, inventory: np.ndarray) -> Dict[str, Any]:
        p, iters, device = self.problem, self.cfg["optimization"]["bisection_iters"], self.engine.device
        return {
            "censored": self._solve(inventory),
            "blind": self._solve(inventory, fixed_lambda=0.0),
            "naive": solve_on_grid(p["price_grid"], self.naive_grid, p["cost"], inventory, iters, device),
            "oracle": solve_parametric(p["log_scale"], p["beta"], p["cost"], inventory, p["p_min"], p["p_max"],
                                       iters, device),
        }

    def _replay(self, i: int, prices: np.ndarray, inventory: float) -> Dict[str, float]:
        p = self.problem
        one = {"log_scale": p["log_scale"][i:i + 1], "beta": p["beta"][i:i + 1]}
        draws = true_demand_draws(self.world, one, prices[None, :], self.gamma_mix[:, i:i + 1],
                                  self.uniform[:, i:i + 1])
        return metrics.realized_outcomes(prices[None, :], p["cost"][i:i + 1], np.array([inventory]), draws)

    def examples(self) -> List[Tuple[str, int, int]]:
        """(scenario, example number, SKU index)."""
        eligible = {
            "ample": np.ones(len(self.beta), dtype=bool),
            "scarce": self.demand_at_max < 0.45 * self.demand_blind,   # price can clear half the demand
            "rationed": self.demand_at_max >= 4,                       # enough units to show a shortfall
        }
        picks, used = [], set()
        for scenario in ("scarce", "rationed", "ample"):
            pool = [i for i in np.flatnonzero(eligible[scenario]) if i not in used]
            if len(pool) < 2:
                raise ValueError(f"fewer than two SKUs qualify for the {scenario!r} scenario")
            ranked = sorted(pool, key=lambda i: (-self.censored_share[i], i))
            for number, i in enumerate((ranked[0], ranked[-1]), start=1):
                used.add(i)
                picks.append((scenario, number, int(i)))
        order = list(SCENARIOS)
        return sorted(picks, key=lambda pick: (order.index(pick[0]), pick[1]))

    # ------------------------------------------------------------------ one flow
    def build(self, scenario: str, number: int, i: int, policies: Dict[str, Any]) -> Dict[str, Any]:
        engine, problem = self.engine, self.problem
        row = engine.skus.iloc[i]
        hist = self.history[self.history["sku_id"] == row["sku_id"]]
        train = hist[hist["day"] <= self.origin]
        test = hist[hist["day"] >= engine.first_test_day]
        test = test.assign(mu_true=self.world.mu[i, test["day"].to_numpy()])
        censored_days = test[test["stockout"] == 1]
        in_stock, out = train[train["stockout"] == 0], train[train["stockout"] == 1]
        horizon = self.cfg["optimization"]["horizon_days"]
        ref, inventory = float(row["ref_price"]), float(self.stock_for(scenario)[i])
        grid = problem["price_grid"][i]
        at_ref = int(np.argmin(np.abs(grid - ref)))

        forecast = float(np.exp(self.log_scale[i] + self.beta[i] * np.log(ref)).sum())
        forecast_naive = float(self.naive_grid[i, :, at_ref].sum())
        truth = float(np.exp(problem["log_scale"][i] + problem["beta"][i] * np.log(ref)).sum())

        best = policies["censored"]
        shadow = float(best.shadow_price[i])
        price = float(best.prices[i, 0])
        demand = float(best.demand[i].sum())
        status = "rationed" if bool(best.rationed[i]) else ("scarce" if shadow > 0 else "unconstrained")

        outcomes = {}
        for key, solution in policies.items():
            prices = solution.prices[i].cpu().numpy()
            outcomes[key] = {"price": float(prices.mean()), **self._replay(i, prices, inventory)}

        def wape(column: str, frame: pd.DataFrame) -> float:
            return metrics.wape(frame[column].to_numpy(), frame["demand_true"].to_numpy()) if len(frame) else float("nan")

        stages = [
            (f"{self.censored_share[i]:.0%} of training days censored", [
                ("Category / reference price / unit cost", f"{row['category']} / {money(ref)} / {money(row['unit_cost'])}"),
                ("Training days (censored)", f"{len(train)} ({int(train['stockout'].sum())})"),
                ("Mean sales, in-stock vs censored days",
                 f"{in_stock['sales'].mean():.1f} vs {out['sales'].mean() if len(out) else 0:.1f} units"),
                ("Observed price range", f"{money(train['price'].min())} to {money(train['price'].max())}"),
                ("Days on a promotion", f"{(train['promo_depth'] > 0).mean():.0%}"),
            ]),
            (f"elasticity {self.beta[i]:.2f} (true {row_true(self.world, i):.2f})", [
                ("Elasticity: true", f"{row_true(self.world, i):.2f}"),
                ("Elasticity: censored NegBin / Drop-OOS / naive",
                 f"{row['beta_censored_negbin']:.2f} / {row['beta_drop_oos_xgb']:.2f} / {row['beta_naive_xgb']:.2f}"),
                ("Test-window censored days", f"{len(censored_days)} of {len(test)}"),
                ("Demand error on those days (WAPE), censored / naive / true mean",
                 " / ".join(f"{wape(c, censored_days):.1f}%" for c in PREDICTORS)),
                ("Demand error on all test days, censored / naive / true mean",
                 " / ".join(f"{wape(c, test):.1f}%" for c in PREDICTORS)),
            ]),
            (f"{forecast:,.0f} units at reference price (true {truth:,.0f})", [
                (f"{horizon}-day demand at reference price: censored / naive / true",
                 f"{forecast:,.0f} / {forecast_naive:,.0f} / {truth:,.0f}"),
                ("Forecast error, censored / naive",
                 f"{(forecast / truth - 1):+.1%} / {(forecast_naive / truth - 1):+.1%}"),
                ("Price bounds", f"{money(problem['p_min'][i])} to {money(problem['p_max'][i])}"),
                ("Forecast demand at inventory-blind / maximum price",
                 f"{self.demand_blind[i]:,.0f} / {self.demand_at_max[i]:,.0f}"),
            ]),
            (f"λ* = {money(shadow)} ({status})", [
                ("Stock for the horizon", f"{inventory:,.0f} units = {STOCK_RULES[scenario][2]}"),
                ("Demand if stock is ignored", f"{self.demand_blind[i]:,.0f} units"),
                ("Shadow price λ*", f"{money(shadow, 3)} per unit"),
                ("Status", status),
                ("Expected demand at the chosen price", f"{demand:,.1f} units"),
                ("Slackness residual λ*(demand − stock)",
                 "not applicable (rationed)" if status == "rationed" else f"{shadow * (demand - inventory):.2e}"),
            ]),
            (f"price {money(price)} (ignoring stock {money(self.blind_price[i])})", [
                ("Scarcity-aware price", money(price)),
                ("Price ignoring stock", money(self.blind_price[i])),
                ("Naive XGBoost price (day average)", money(outcomes["naive"]["price"])),
                ("Oracle price", money(outcomes["oracle"]["price"])),
                ("Expected margin, scarcity-aware / ignoring stock",
                 f"{money(float(best.margin[i]), 0)} / {money(float(policies['blind'].margin[i]), 0)}"),
            ]),
            (f"realized margin {money(outcomes['censored']['gross_margin'], 0)} "
             f"(oracle {money(outcomes['oracle']['gross_margin'], 0)})", [
                (POLICIES[key], f"margin {money(o['gross_margin'], 0)}, stockout days {o['stockout_rate']:.1f}%, "
                                f"stock sold {o['sell_through']:.0f}%") for key, o in outcomes.items()
            ]),
        ]

        days = test.tail(60)
        return {
            "key": f"{scenario}_{number}", "scenario": scenario, "title": SCENARIOS[scenario], "number": number,
            "sku_id": row["sku_id"], "inventory": inventory, "status": status, "shadow_price": shadow,
            "stages": [{"name": name, "headline": headline, "metrics": [list(m) for m in values]}
                       for name, (headline, values) in zip(STAGES, stages)],
            "series": {
                "history": {c: days[c].tolist() for c in
                            ("day", "sales", "stockout", "demand_true", "mu_true", "pred_censored_negbin", "pred_naive_xgb")},
                "price_grid": grid.tolist(),
                "curve": {
                    "censored": np.exp(self.log_scale[i][:, None] + self.beta[i] * np.log(grid)).sum(0).tolist(),
                    "naive": self.naive_grid[i].sum(0).tolist(),
                    "true": np.exp(problem["log_scale"][i][:, None] + problem["beta"][i] * np.log(grid)).sum(0).tolist(),
                },
                "depletion": {key: (inventory - np.cumsum(s.sales[i].cpu().numpy())).tolist()
                              for key, s in policies.items()},
                "outcomes": outcomes,
            },
        }

    # ------------------------------------------------------------------ all SKUs
    def overall(self) -> List[Dict[str, Any]]:
        """Metrics for every stage across the whole assortment."""
        problem, primary = self.problem, self.summary["primary_regime"]
        scores = self.summary["regimes"][primary]["models"]
        ref = problem["ref"]
        truth = self._total(problem["log_scale"], problem["beta"], ref)
        forecast = self._total(self.log_scale, self.beta, ref)
        at_ref = np.argmin(np.abs(problem["price_grid"] - ref[:, None]), axis=1)
        naive = self.naive_grid[np.arange(len(ref)), :, at_ref].sum(1)
        train = self.history[self.history["day"] <= self.origin]

        statuses, shadows, residuals, prices = [], [], [], {"censored": [], "naive": [], "oracle": []}
        for inventory in problem["inventories"]:
            policies = self._policies(inventory)
            best = policies["censored"]
            shadow, rationed = best.shadow_price.cpu().numpy(), best.rationed.cpu().numpy()
            statuses.append(np.where(rationed, "rationed", np.where(shadow > 0, "scarce", "unconstrained")))
            shadows.append(shadow)
            residuals.append(np.abs(shadow * (best.demand.sum(1).cpu().numpy() - inventory))[~rationed])
            for key in prices:
                prices[key].append((policies[key].prices.cpu().numpy() / ref[:, None]).mean())
        statuses = np.concatenate(statuses)
        shadows, residuals = np.concatenate(shadows), np.concatenate(residuals)
        share = {s: (statuses == s).mean() for s in ("unconstrained", "scarce", "rationed")}
        ratios = ", ".join(f"{r}x" for r in self.cfg["optimization"]["inventory_ratios"])

        def pair(key: str, fmt: str = "{:.1f}%") -> str:
            return " / ".join(fmt.format(scores[m][key]) for m in ("censored_negbin", "naive_xgb"))

        rows = [
            [("SKUs / training SKU-days", f"{len(ref)} / {len(train):,}"),
             ("Censored share of training days", f"{train['stockout'].mean():.1%}")],
            [("Elasticity MAPE, censored / naive", pair("elasticity_mape")),
             ("Demand error on censored test days, censored / naive", pair("oos_wape")),
             ("Demand bias on censored test days, censored / naive", pair("oos_bias_pct", "{:+.1f}%"))],
            [("Horizon demand error at reference price, censored / naive",
              f"{metrics.wape(forecast, truth):.1f}% / {metrics.wape(naive, truth):.1f}%"),
             ("Horizon demand bias, censored / naive",
              f"{metrics.bias_pct(forecast, truth):+.1f}% / {metrics.bias_pct(naive, truth):+.1f}%")],
            [("Decisions (SKUs x stock levels)", f"{len(statuses):,} at stock = {ratios} of true reference demand"),
             ("Unconstrained / scarce / rationed",
              f"{share['unconstrained']:.0%} / {share['scarce']:.0%} / {share['rationed']:.0%}"),
             ("Mean shadow price where binding", money(float(shadows[shadows > 0].mean()) if (shadows > 0).any() else 0.0)),
             ("Largest slackness residual", f"{residuals.max() if residuals.size else 0.0:.1e}")],
            [("Mean price / reference price: censored", f"{np.mean(prices['censored']):.3f}"),
             ("Mean price / reference price: naive", f"{np.mean(prices['naive']):.3f}"),
             ("Mean price / reference price: oracle", f"{np.mean(prices['oracle']):.3f}")],
            [("Realized margin per SKU-horizon: censored / naive / oracle",
              " / ".join(money(scores[m]["gross_margin"], 1) for m in ("censored_negbin", "naive_xgb", "oracle"))),
             ("Margin lift vs naive: censored / oracle",
              f"{scores['censored_negbin']['margin_lift_pct']:+.1f}% / {scores['oracle']['margin_lift_pct']:+.1f}%"),
             ("Stockout days: censored / naive / oracle",
              " / ".join(f"{scores[m]['stockout_rate']:.1f}%" for m in ("censored_negbin", "naive_xgb", "oracle")))],
        ]
        return [{"name": name, "metrics": [list(m) for m in values]} for name, values in zip(STAGES, rows)]

    def run(self) -> Dict[str, Any]:
        solved = {s: self._policies(self.stock_for(s)) for s in SCENARIOS}
        return {
            "stages": STAGES,
            "regime": self.summary["primary_regime"],
            "horizon_days": self.cfg["optimization"]["horizon_days"],
            "policies": POLICIES,
            "flows": [self.build(s, n, i, solved[s]) for s, n, i in self.examples()],
            "overall": self.overall(),
        }


def row_true(world, i: int) -> float:
    return float(world.sku["beta_true"].iloc[i])


def main(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = cfg or load_config()
    result = FlowBuilder(cfg).run()
    path = output_dir(cfg, "metrics") / "flow_examples.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    for flow in result["flows"]:
        print(f"{flow['key']:<11} {flow['sku_id']}  " + " | ".join(s["headline"] for s in flow["stages"]))
    return result


if __name__ == "__main__":
    main()
