"""Counterfactual policy evaluation on the ground-truth simulator.

The optimiser plans with *learned* demand; every policy is then scored with the *true* demand and the
true retailer best response, so no policy is graded by its own model.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch

from src.optimization import stackelberg_solver as st
from src.serving import Engine
from src.utils import out_dir, write_json
from src.utils.gpu_utils import telemetry
from src.utils.logger import get_logger

POLICIES = {"historical": "Status quo", "naive": "Naive single-level", "stackelberg": "Stackelberg bi-level"}
Terms = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def score(engine: Engine, truth: st.PairBatch, cons: st.Constraints, terms: list[Terms]
          ) -> tuple[pd.DataFrame, dict[str, float]]:
    """Average outcome of one or more weekly term sets, per pair and in total."""
    forward_buy = torch.tensor(engine.pairs.forward_buy.to_numpy(np.float32), device=truth.device)
    acc: dict[str, torch.Tensor] = {}
    spreads, violations = [], 0.0
    for p_w, a_off, a_scan in terms:
        out = st.evaluate_terms(truth, cons, p_w, a_off, a_scan)
        zero = torch.zeros_like(a_off)
        bare = st.evaluate_terms(truth, cons, p_w, zero, zero)
        excess = forward_buy * (a_off / p_w) * out["demand"]
        values = {
            "wholesaler_profit": out["wholesaler_profit"], "retailer_profit": out["retailer_profit"],
            "volume": out["demand"], "trade_spend": out["spend"],
            "incremental_profit": out["wholesaler_profit"] - bare["wholesaler_profit"],
            "shelf_savings": (bare["p_r"] - out["p_r"]) * out["demand"],
            "leakage": a_off * excess, "forward_bought_units": excess,
            "p_w": p_w, "a_off": a_off, "a_scan": a_scan, "p_r": out["p_r"],
        }
        for key, tensor in values.items():
            acc[key] = acc.get(key, 0) + tensor / len(terms)
        spreads.append(st.dma_spread(engine.pairs, p_w.cpu().numpy()))
        violations += float((~out["feasible"]).float().mean()) / len(terms)
    frame = pd.DataFrame({k: v.cpu().numpy().astype(float) for k, v in acc.items()})
    totals = {k: float(frame[k].sum()) for k in ("wholesaler_profit", "retailer_profit", "volume", "trade_spend",
                                                 "incremental_profit", "shelf_savings", "leakage",
                                                 "forward_bought_units")}
    spend = max(totals["trade_spend"], 1e-9)
    totals.update(trade_spend_roi=totals["incremental_profit"] / spend,
                  passthrough_efficiency=totals["shelf_savings"] / spend,
                  max_dma_spread=float(np.mean(spreads)), margin_floor_violation_rate=violations)
    return frame, totals


def run(engine: Engine | None = None) -> dict[str, Any]:
    engine = engine or Engine()
    log = get_logger("backtest")
    ids = engine.pairs.pair_id.to_numpy()
    truth, learned = engine.batch(truth=True), engine.batch()
    base = st.Constraints.from_config()

    weeks = engine.cfg["evaluation"]["status_quo_weeks"]
    cols = {k: torch.tensor(engine.recent[k].to_numpy(np.float32).reshape(len(ids), weeks), device=engine.device)
            for k in ("p_w", "a_off", "a_scan")}
    history = [(cols["p_w"][:, t], cols["a_off"][:, t], cols["a_scan"][:, t]) for t in range(weeks)]
    hist_frame, hist_totals = score(engine, truth, base, history)

    budget = engine.cfg["constraints"]["budget_multiplier"] * hist_totals["trade_spend"]
    cons = st.Constraints.from_config(budget=budget)
    frames, totals, predicted = {"historical": hist_frame}, {"historical": hist_totals}, {}
    for name, batch, naive in (("naive", learned, True), ("stackelberg", learned, False), ("oracle", truth, False)):
        sol = st.solve(batch, cons, naive=naive)
        frames[name], totals[name] = score(engine, truth, cons, [(sol.p_w, sol.a_off, sol.a_scan)])
        if name != "oracle":
            planned = st.evaluate_terms(batch, cons, sol.p_w, sol.a_off, sol.a_scan)
            predicted[name] = {"wholesaler_profit": float(planned["wholesaler_profit"].sum()),
                               "planned_spend": sol.spend, "budget_multiplier": sol.budget_multiplier,
                               "infeasible_pairs": int((~sol.feasible).sum())}
        log.info("%-12s profit %.0f volume %.0f spend %.0f", name, totals[name]["wholesaler_profit"],
                 totals[name]["volume"], totals[name]["trade_spend"])

    def lift(a: str, b: str, key: str = "wholesaler_profit") -> float:
        return 100 * (totals[a][key] - totals[b][key]) / abs(totals[b][key])

    report: dict[str, Any] = {
        "scored_on": "ground-truth simulator", "planning_week": engine.cfg["evaluation"]["planning_week"],
        "trade_budget": budget, "policies": totals, "model_predicted": predicted,
        "lift": {"stackelberg_vs_historical_pct": lift("stackelberg", "historical"),
                 "stackelberg_vs_naive_pct": lift("stackelberg", "naive"),
                 "naive_vs_historical_pct": lift("naive", "historical"),
                 "stackelberg_volume_vs_historical_pct": lift("stackelberg", "historical", "volume"),
                 "stackelberg_retailer_profit_vs_historical_pct": lift("stackelberg", "historical",
                                                                       "retailer_profit"),
                 "share_of_oracle_pct": 100 * totals["stackelberg"]["wholesaler_profit"]
                 / totals["oracle"]["wholesaler_profit"],
                 "leakage_saved_vs_historical": totals["historical"]["leakage"] - totals["stackelberg"]["leakage"]},
        "gpu": telemetry(),
    }
    folder = out_dir("metrics")
    write_json(folder / "policy_report.json", report)
    pd.DataFrame(totals).T.rename_axis("policy").to_csv(folder / "policy_comparison.csv")
    keys = engine.pairs[["sku", "account", "channel", "dma"]]
    pd.concat([pd.concat([keys, f.round(4)], axis=1).assign(policy=n) for n, f in frames.items()]) \
        .to_csv(folder / "policy_by_pair.csv", index=False)
    log.info("lift %s", report["lift"])
    return report


if __name__ == "__main__":
    run()
