"""Stage-by-stage comparison of the alternative models at each step of the flow.

Every alternative is fitted on the training weeks and judged on the holdout weeks or on the
ground-truth simulator. Writes outputs/metrics/model_comparison.json.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
import xgboost as xgb

from src.data.synthetic_generator import CONTEXT, context_features, snap
from src.models.demand_model import XGB_FEATURES, regression_metrics
from src.optimization import stackelberg_solver as st
from src.serving import Engine
from src.utils import out_dir, read_json, write_json
from src.utils.logger import get_logger


def _elasticity_scores(est: np.ndarray, true: np.ndarray) -> dict[str, float]:
    return {"eta_mae": float(np.abs(est - true).mean()), "eta_corr": float(np.corrcoef(est, true)[0, 1]),
            "negative_share": float((est < 0).mean())}


def fit_pair_ols(train: pd.DataFrame, n_pairs: int) -> np.ndarray:
    """Independent log-linear regression per pair: [mu, eta, delta, w_sin, w_cos, w_holiday]."""
    coef = np.zeros((n_pairs, 6))
    for pid, rows in train.groupby("pair_id"):
        x = np.column_stack([np.ones(len(rows)), rows.log_price, rows.promo, rows[CONTEXT]])
        coef[pid] = np.linalg.lstsq(x, np.log1p(rows.units), rcond=None)[0]
    return coef


class Comparison:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        cfg = engine.cfg
        df = engine.history.copy()
        self.train = df[df.week <= cfg["data"]["train_weeks"]]
        self.test = df[df.week > cfg["data"]["train_weeks"]]
        self.centre = self.train.groupby("pair_id").log_price.mean()
        self.booster = xgb.XGBRegressor()
        self.booster.load_model(out_dir("models") / "xgboost_demand.json")
        self.ols = fit_pair_ols(self.train, len(engine.pairs))
        self.week = cfg["evaluation"]["planning_week"]
        self.policy = read_json(out_dir("metrics") / "policy_report.json")

    # ------------------------------------------------------------- stage 2
    def _xgb_frame(self, pair_ids: np.ndarray, price: np.ndarray, promo: np.ndarray, week: np.ndarray
                   ) -> pd.DataFrame:
        pairs = self.engine.pairs.iloc[pair_ids]
        x = context_features(week)
        frame = pd.DataFrame({"log_price": np.log(price), "promo": promo,
                              **{name: x[:, i] for i, name in enumerate(CONTEXT)},
                              "pair_log_price": self.centre.to_numpy()[pair_ids]})
        for column in ("sku_id", "account_id", "channel_id", "dma_id", "category_id"):
            frame[column] = pairs[column].to_numpy()
        return frame[XGB_FEATURES]

    def demand_models(self) -> dict[str, Any]:
        eng, test = self.engine, self.test
        ids, actual = test.pair_id.to_numpy(), test.units.to_numpy(float)
        true_eta = eng.pairs.true_eta.to_numpy()
        mean = self.train.groupby("pair_id").units.mean().to_numpy()[ids]

        c = self.ols[ids]
        ols_pred = np.expm1(c[:, 0] + c[:, 1] * test.log_price + c[:, 2] * test.promo
                            + (c[:, 3:] * test[CONTEXT].to_numpy()).sum(1)).to_numpy()

        frame = self._xgb_frame(ids, test.p_r.to_numpy(), test.promo.to_numpy(), test.week.to_numpy())
        xgb_pred = np.expm1(self.booster.predict(frame))
        # implied elasticity: arc between 90% and 110% of the pair's typical price, promo off
        every, price = eng.pairs.pair_id.to_numpy(), np.exp(self.centre.to_numpy())
        off, week = np.zeros(len(every)), np.full(len(every), self.week)
        lo, hi = (self.booster.predict(self._xgb_frame(every, price * m, off, week)) for m in (0.9, 1.1))
        xgb_eta = (hi - lo) / np.log(1.1 / 0.9)

        p = eng.params.iloc[ids]
        with torch.no_grad():
            context = eng.net.context_effect(torch.tensor(context_features(test.week.to_numpy()),
                                                          dtype=torch.float32)).numpy()
        net_pred = np.expm1(p.mu.to_numpy() + p.eta.to_numpy() * test.log_price.to_numpy()
                            + p.delta.to_numpy() * test.promo.to_numpy() + context)
        return {
            "Historical mean": regression_metrics(actual, mean),
            "Per-pair regression": {**regression_metrics(actual, ols_pred),
                                    **_elasticity_scores(self.ols[:, 1], true_eta)},
            "XGBoost": {**regression_metrics(actual, xgb_pred), **_elasticity_scores(xgb_eta, true_eta)},
            "ElasticityNet": {**regression_metrics(actual, net_pred),
                              **_elasticity_scores(eng.params.eta.to_numpy(), true_eta)},
        }

    # ------------------------------------------------------------- stage 3
    def passthrough_models(self) -> dict[str, Any]:
        eng = self.engine
        train, test = (d.dropna(subset=["d_p_r", "p_r_lag"]) for d in (self.train, self.test))
        truth = eng.pairs.drop_duplicates(["account_id", "category_id"])
        y = test.d_p_r.to_numpy()

        def score(pred: np.ndarray, taus: tuple[np.ndarray, np.ndarray] | None) -> dict[str, float]:
            out = {"rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
                   "r2": float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())}
            if taus:
                out["tau_up_mae"] = float(np.abs(taus[0] - truth.true_tau_up).mean())
                out["tau_down_mae"] = float(np.abs(taus[1] - truth.true_tau_down).mean())
            return out

        def design(d: pd.DataFrame, asymmetric: bool) -> np.ndarray:
            price = [d.d_pw_up, d.d_pw_down] if asymmetric else [d.d_pw_up + d.d_pw_down]
            return np.column_stack([np.ones(len(d)), *price, d.d_a_scan, d.p_r_lag, d.p_w_lag])

        def ols(tr: pd.DataFrame, te: pd.DataFrame, asymmetric: bool) -> tuple[np.ndarray, np.ndarray]:
            beta = np.linalg.lstsq(design(tr, asymmetric), tr.d_p_r, rcond=None)[0]
            return design(te, asymmetric) @ beta, beta

        results = {"No price change": score(np.zeros_like(y), None)}
        for name, asymmetric in (("Pooled symmetric ECM", False), ("Pooled asymmetric ECM", True)):
            pred, beta = ols(train, test, asymmetric)
            taus = (np.full(len(truth), beta[1]), np.full(len(truth), beta[2 if asymmetric else 1]))
            results[name] = score(pred, taus)
        pred, up, down = np.zeros_like(y), {}, {}
        for channel in sorted(train.channel_id.unique()):
            mask = (test.channel_id == channel).to_numpy()
            pred[mask], beta = ols(train[train.channel_id == channel], test[mask], True)
            up[channel], down[channel] = beta[1], beta[2]
        results["Per-channel asymmetric ECM"] = score(
            pred, (truth.channel_id.map(up).to_numpy(), truth.channel_id.map(down).to_numpy()))
        ecm = self.ecm_predict(test)
        metrics = read_json(out_dir("metrics") / "ecm_metrics.json")
        results["Hierarchical asymmetric ECM"] = {**score(ecm, None), "tau_up_mae": metrics["tau_up_mae"],
                                                  "tau_down_mae": metrics["tau_down_mae"]}
        return results

    def ecm_predict(self, d: pd.DataFrame) -> np.ndarray:
        c = d[["account_id", "category_id"]].merge(self.engine.ecm, how="left", on=["account_id", "category_id"])
        col = lambda n: d[n].to_numpy()
        return (c.alpha.to_numpy() + c.tau_up.to_numpy() * col("d_pw_up") + c.tau_down.to_numpy() * col("d_pw_down")
                + c.gamma.to_numpy() * col("d_a_scan")
                + c.theta.to_numpy() * (col("p_r_lag") - c.beta.to_numpy() * col("p_w_lag")))

    # ------------------------------------------------------------- stages 4-6
    def xgb_batch(self) -> st.PairBatch:
        """Solver batch whose demand is XGBoost tabulated on each pair's shelf price grid."""
        batch = self.engine.batch()
        grid = batch.grid.cpu().numpy().astype(float)
        n, g = grid.shape
        ids = np.repeat(np.arange(n), g)
        price = grid.ravel()
        promo = (price <= self.engine.pairs.p_promo.to_numpy()[ids] + 1e-4).astype(int)
        pred = np.expm1(self.booster.predict(self._xgb_frame(ids, price, promo, np.full(n * g, self.week))))
        batch.table = torch.tensor(pred.reshape(n, g), dtype=torch.float32, device=batch.device)
        return batch

    def ols_batch(self) -> st.PairBatch:
        c = self.ols
        context = c[:, 3:] @ context_features(np.array([self.week]))[0]
        return st.make_batch(self.engine.pairs, c[:, 0] + context, c[:, 1], c[:, 2], self.engine.device)

    def shelf_price_and_decision(self) -> tuple[dict[str, Any], dict[str, Any]]:
        eng = self.engine
        cons = st.Constraints.from_config(budget=self.policy["trade_budget"])
        truth = eng.batch(truth=True)
        batches = {"Per-pair regression": self.ols_batch(), "XGBoost": self.xgb_batch(),
                   "ElasticityNet": eng.batch(), "Oracle (true demand)": truth}
        decision, terms = {}, {}
        for name, batch in batches.items():
            sol = st.solve(batch, cons)
            out = st.evaluate_terms(truth, cons, sol.p_w, sol.a_off, sol.a_scan)
            planned = st.evaluate_terms(batch, cons, sol.p_w, sol.a_off, sol.a_scan)
            terms[name] = (sol, out, planned)
            decision[name] = {"true_profit": float(out["wholesaler_profit"].sum()),
                              "planned_profit": float(planned["wholesaler_profit"].sum()),
                              "trade_spend": float(out["spend"].sum()), "volume": float(out["demand"].sum())}
        oracle = decision["Oracle (true demand)"]["true_profit"]
        for row in decision.values():
            row["share_of_oracle"] = row["true_profit"] / oracle

        # how well can each method predict the shelf price at the chosen Stackelberg terms?
        sol, real, planned = terms["ElasticityNet"]
        p_w, a_off, a_scan = (v.cpu().numpy() for v in (sol.p_w, sol.a_off, sol.a_scan))
        pairs, actual = eng.pairs, real["p_r"].cpu().numpy()
        last = eng.recent.groupby("pair_id").tail(1).set_index("pair_id").loc[pairs.pair_id]
        future = pairs[["account_id", "category_id"]].assign(
            d_pw_up=np.maximum(p_w - last.p_w.to_numpy(), 0), d_pw_down=np.minimum(p_w - last.p_w.to_numpy(), 0),
            d_a_scan=a_scan - last.a_scan.to_numpy(), p_r_lag=last.p_r.to_numpy(), p_w_lag=last.p_w.to_numpy())
        predictions = {
            "Naive markup": snap((p_w - a_off - a_scan) / (1 - pairs.m_bar.to_numpy())),
            "Pass-through ECM forecast": snap(last.p_r.to_numpy() + self.ecm_predict(future)),
            "Best response (learned demand)": planned["p_r"].cpu().numpy(),
        }
        promo = pairs.p_promo.to_numpy() + 1e-4
        shelf = {name: {"exact_match": float((np.abs(p - actual) < 0.005).mean()),
                        "mae": float(np.abs(p - actual).mean()),
                        "trigger_accuracy": float(((p <= promo) == (actual <= promo)).mean())}
                 for name, p in predictions.items()}
        return shelf, decision


def build_comparison(engine: Engine | None = None) -> dict[str, Any]:
    comparison = Comparison(engine or Engine())
    shelf, decision = comparison.shelf_price_and_decision()
    report = {"demand": comparison.demand_models(), "passthrough": comparison.passthrough_models(),
              "shelf_price": shelf, "decision": decision}
    write_json(out_dir("metrics") / "model_comparison.json", report)
    log = get_logger("comparison")
    for stage, models in report.items():
        log.info("%s\n%s", stage, pd.DataFrame(models).T.round(3).to_string())
    return report


if __name__ == "__main__":
    build_comparison()
