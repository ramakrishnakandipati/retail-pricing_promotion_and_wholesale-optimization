"""One inference layer over the trained artifacts, shared by the backtester, API and UI."""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
import torch

from src import __version__
from src.data.synthetic_generator import CONTEXT, TRUE_W, context_features
from src.features.feature_engineering import load_features
from src.models.demand_model import ElasticityNet
from src.optimization import stackelberg_solver as st
from src.utils import load_config, out_dir
from src.utils.gpu_utils import get_device, telemetry

OVERRIDES = ("c_w", "p_promo", "m_bar", "lam")


class Engine:
    """Loads data and models once and answers what-if questions."""

    def __init__(self, device: torch.device | None = None) -> None:
        self.cfg = load_config()
        self.device = device or get_device()
        models = out_dir("models")
        self.history, self.pairs = load_features()
        params = pd.read_csv(models / "demand_params.csv")
        self.ecm = pd.read_csv(models / "ecm_coefficients.csv")
        sizes = {"channel": int(self.pairs.channel_id.max()) + 1, "account": int(self.pairs.account_id.max()) + 1,
                 "sku": int(self.pairs.sku_id.max()) + 1, "pair": len(self.pairs)}
        net = ElasticityNet(sizes)
        net.load_state_dict(torch.load(models / "elasticity_net.pt", map_location="cpu",
                                       weights_only=True)["state_dict"])
        x = torch.tensor(context_features(np.array([self.cfg["evaluation"]["planning_week"]])), dtype=torch.float32)
        with torch.no_grad():
            self.context_effect = float(net.eval().context_effect(x)[0])
        self.net = net
        self.true_context = float(context_features(np.array([self.cfg["evaluation"]["planning_week"]]))[0] @ TRUE_W)
        self.params = params
        recent = self.history[self.history.week > self.cfg["data"]["n_weeks"]
                              - self.cfg["evaluation"]["status_quo_weeks"]]
        self.recent = recent.sort_values(["pair_id", "week"])

    # ---------------------------------------------------------------- batches
    def batch(self, pair_ids: np.ndarray | None = None, truth: bool = False,
              overrides: dict[str, float] | None = None) -> st.PairBatch:
        ids = np.arange(len(self.pairs)) if pair_ids is None else np.asarray(pair_ids)
        pairs = self.pairs.iloc[ids].copy()
        for key, value in (overrides or {}).items():
            if key in OVERRIDES and value is not None:
                pairs[key] = value
        if truth:
            mu, eta, delta = (pairs[f"true_{k}"].to_numpy() for k in ("mu", "eta", "delta"))
            mu = mu + self.true_context
        else:
            p = self.params.iloc[ids]
            mu, eta, delta = p.mu.to_numpy() + self.context_effect, p.eta.to_numpy(), p.delta.to_numpy()
        return st.make_batch(pairs, mu, eta, delta, self.device)

    def pair_id(self, sku: str, account: str) -> int:
        match = self.pairs[(self.pairs.sku == sku) & (self.pairs.account == account)]
        if match.empty:
            raise ValueError(f"unknown sku/account: {sku}/{account}")
        return int(match.pair_id.iloc[0])

    def select(self, skus: list[str] | None = None, accounts: list[str] | None = None) -> np.ndarray:
        mask = np.ones(len(self.pairs), bool)
        for column, values in (("sku", skus), ("account", accounts)):
            if values:
                unknown = sorted(set(values) - set(self.pairs[column]))
                if unknown:
                    raise ValueError(f"unknown {column}: {unknown}")
                mask &= self.pairs[column].isin(values).to_numpy()
        return self.pairs.pair_id.to_numpy()[mask]

    def status_quo_spend(self, pair_ids: np.ndarray) -> float:
        """Average weekly trade spend of recent historical terms under the planning-week best response."""
        cons = st.Constraints.from_config()
        batch = self.batch(pair_ids)
        weeks = self.cfg["evaluation"]["status_quo_weeks"]
        rows = self.recent[self.recent.pair_id.isin(pair_ids)]
        cols = {k: torch.tensor(rows[k].to_numpy(np.float32).reshape(len(pair_ids), weeks), device=self.device)
                for k in ("p_w", "a_off", "a_scan")}
        total = 0.0
        for t in range(weeks):
            total += float(st.evaluate_terms(batch, cons, cols["p_w"][:, t], cols["a_off"][:, t],
                                             cols["a_scan"][:, t])["spend"].sum())
        return total / weeks

    def passthrough(self, pair_id: int) -> dict[str, float]:
        row = self.pairs.iloc[pair_id]
        coef = self.ecm[(self.ecm.account_id == row.account_id) & (self.ecm.category_id == row.category_id)].iloc[0]
        return {k: float(coef[k]) for k in ("tau_up", "tau_down", "gamma", "theta", "beta")}

    # ---------------------------------------------------------------- queries
    def predict(self, sku: str, account: str, p_w: float, a_off: float, a_scan: float) -> dict[str, Any]:
        pid = self.pair_id(sku, account)
        batch = self.batch(np.array([pid]))
        cons = st.Constraints.from_config()
        vec = [torch.tensor([v], dtype=torch.float32, device=self.device) for v in (p_w, a_off, a_scan)]
        out = st.evaluate_terms(batch, cons, *vec)
        row = self.pairs.iloc[pid]
        ecm = self.passthrough(pid)
        previous = float(self.recent[self.recent.pair_id == pid].p_w.iloc[-1])
        return {
            "sku": sku, "account": account, "channel": row.channel,
            "retail_price": round(float(out["p_r"][0]), 2), "expected_demand": float(out["demand"][0]),
            "scan_back_triggered": bool(out["triggered"][0]), "promo_price_ceiling": float(row.p_promo),
            "retailer_margin": float(out["retailer_margin"][0]),
            "retailer_profit": float(out["retailer_profit"][0]),
            "wholesaler_margin": float(out["wholesaler_margin"][0]),
            "wholesaler_profit": float(out["wholesaler_profit"][0]),
            "meets_margin_floor": bool(out["feasible"][0]),
            "passthrough": {**ecm, "current_p_w": previous,
                            "applicable_tau": ecm["tau_up"] if p_w >= previous else ecm["tau_down"]},
        }

    def optimize(self, pair_ids: np.ndarray, m_w_min: float | None = None, delta_max: float | None = None,
                 phi_div: float | None = None, budget: float | None = None,
                 overrides: dict[str, float] | None = None, include_naive: bool = True) -> dict[str, Any]:
        """Solve the bi-level problem. ``budget=None`` uses the status-quo-based default."""
        if budget is None:
            budget = self.cfg["constraints"]["budget_multiplier"] * self.status_quo_spend(pair_ids)
        cons = st.Constraints.from_config(m_w_min=m_w_min, delta_max=delta_max, phi_div=phi_div, budget=budget)
        batch = self.batch(pair_ids, overrides=overrides)
        sol = st.solve(batch, cons)
        out = st.evaluate_terms(batch, cons, sol.p_w, sol.a_off, sol.a_scan)
        plan = self.pairs.iloc[pair_ids][["sku", "account", "channel", "dma", "c_w", "p_promo"]].reset_index(drop=True)
        for key, value in (overrides or {}).items():
            if key in plan and value is not None:
                plan[key] = value
        for name, tensor in (("p_w", sol.p_w), ("a_off", sol.a_off), ("a_scan", sol.a_scan), ("p_r", out["p_r"]),
                             ("demand", out["demand"]), ("wholesaler_profit", out["wholesaler_profit"]),
                             ("retailer_profit", out["retailer_profit"]),
                             ("wholesaler_margin", out["wholesaler_margin"]), ("trade_spend", out["spend"])):
            plan[name] = tensor.cpu().numpy().astype(float).round(4)
        plan["feasible"] = sol.feasible.cpu().numpy()
        profit = float(out["wholesaler_profit"].sum())
        summary = {"pairs": len(plan), "wholesaler_profit": profit,
                   "retailer_profit": float(out["retailer_profit"].sum()), "volume": float(out["demand"].sum()),
                   "trade_spend": float(out["spend"].sum()), "budget": float(budget), "budget_met": sol.budget_met,
                   "budget_multiplier": sol.budget_multiplier,
                   "max_dma_spread": st.dma_spread(self.pairs.iloc[pair_ids], plan.p_w.to_numpy()),
                   "infeasible_pairs": int((~plan.feasible).sum())}
        if include_naive:
            naive = st.solve(batch, cons, naive=True)
            scored = st.evaluate_terms(batch, cons, naive.p_w, naive.a_off, naive.a_scan)
            base = float(scored["wholesaler_profit"].sum())
            summary.update(naive_wholesaler_profit=base, profit_lift_vs_naive=profit - base,
                           profit_lift_vs_naive_pct=100 * (profit - base) / abs(base))
        return {"summary": summary, "plan": plan}

    def reaction_curve(self, pair_id: int, a_off: float, a_scan: float, overrides: dict[str, float] | None = None,
                       phi_div: float | None = None, points: int = 200) -> pd.DataFrame:
        """Retailer best response and profits as p_w sweeps the solver's price range."""
        batch = self.batch(np.array([pair_id]), overrides=overrides)
        lo, hi = self.cfg["solver"]["pw_grid_range"]
        p_w = torch.linspace(lo, hi, points, device=self.device)[None, :] * batch.p_list[:, None]
        off, scan = torch.full_like(p_w, a_off), torch.full_like(p_w, a_scan)
        with torch.no_grad():
            out = st.best_response(batch, p_w, off, scan)
            value = st.wholesaler_terms(batch, st.Constraints.from_config(phi_div=phi_div), p_w, off, out)
        cols = {"p_w": p_w, "p_r": out["p_r"], "demand": out["demand"], "wholesaler_profit": value["profit"],
                "retailer_profit": out["retailer_profit"]}
        return pd.DataFrame({k: v[0].cpu().numpy() for k, v in cols.items()})

    def trade_spend_surface(self, pair_ids: np.ndarray, p_w: float | None = None, points: int = 21,
                            max_frac: float | None = None, overrides: dict[str, float] | None = None
                            ) -> dict[str, Any]:
        """Totals over the pairs on an a_off x a_scan grid (shares of list price)."""
        batch = self.batch(pair_ids, overrides=overrides)
        max_frac = max_frac or self.cfg["solver"]["allowance_max_frac"]
        frac = torch.linspace(0, max_frac, points, device=self.device)
        off, scan = torch.meshgrid(frac, frac, indexing="ij")
        scale = batch.p_list[:, None]
        a_off, a_scan = scale * off.reshape(1, -1), scale * scan.reshape(1, -1)
        base = torch.full_like(batch.p_list, p_w) if p_w else batch.p_list
        price = base[:, None].expand_as(a_off)
        cons = st.Constraints.from_config()
        totals = {k: torch.zeros(points * points, device=self.device)
                  for k in ("wholesaler_profit", "retailer_profit", "volume", "trade_spend", "retail_price")}
        with torch.no_grad():
            for i in range(0, len(batch), 64):
                sub, sl = batch.slice(slice(i, i + 64)), slice(i, i + 64)
                out = st.best_response(sub, price[sl], a_off[sl], a_scan[sl])
                value = st.wholesaler_terms(sub, cons, price[sl], a_off[sl], out)
                for key, tensor in (("wholesaler_profit", value["profit"]),
                                    ("retailer_profit", out["retailer_profit"]), ("volume", out["demand"]),
                                    ("trade_spend", out["spend"]), ("retail_price", out["p_r"])):
                    totals[key] += tensor.sum(0)
        totals["retail_price"] /= len(batch)
        return {"allowance_share": frac.cpu().tolist(),
                **{k: v.reshape(points, points).cpu().tolist() for k, v in totals.items()}}

    def health(self) -> dict[str, Any]:
        artifacts = sorted(p.name for p in out_dir("models").iterdir())
        return {"status": "ok", "version": __version__, "gpu": telemetry(), "artifacts": artifacts,
                "pairs": len(self.pairs), "context_features": CONTEXT}


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    return Engine()
