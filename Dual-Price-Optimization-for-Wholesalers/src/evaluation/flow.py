"""End-to-end flow of individual SKU-account decisions, with the metrics produced at every stage.

One builder feeds the UI tab, ``outputs/metrics/flow_examples.json`` and the README section, so all
three show the same numbers.

Each retail channel gets two examples, picked from model estimates only: the pair with the largest
predicted profit change against status quo and the pair with the smallest. The ground-truth simulator
is used afterwards to check each decision.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch

from src.data.synthetic_generator import CHANNELS, CONTEXT, context_features
from src.optimization import stackelberg_solver as st
from src.serving import Engine
from src.utils import out_dir, read_json, write_json
from src.utils.logger import get_logger

STAGES = ["Account and SKU data", "Demand model", "Pass-through model", "Retailer best response",
          "Wholesaler optimisation", "Decision and check"]
SHORT = dict(zip(CHANNELS, ("EDLP", "Hi-Lo", "C-Store")))


def money(value: float, digits: int = 0) -> str:
    return f"{'-' if value < 0 else ''}${abs(value):,.{digits}f}"


class FlowBuilder:
    """Solves the full problem once (as the backtest does) and explains chosen pairs stage by stage."""

    def __init__(self, engine: Engine | None = None) -> None:
        self.engine = engine or Engine()
        metrics = out_dir("metrics")
        self.policy = read_json(metrics / "policy_report.json")
        self.demand = read_json(metrics / "demand_metrics.json")
        self.ecm = read_json(metrics / "ecm_metrics.json")
        self.by_pair = pd.read_csv(metrics / "policy_by_pair.csv")

        eng = self.engine
        self.cons = st.Constraints.from_config(budget=self.policy["trade_budget"])
        self.learned, self.truth = eng.batch(), eng.batch(truth=True)
        self.tables = st.build_tables(self.learned, self.cons)
        sol = self.solution = st.solve_tables(self.learned, self.tables, self.cons)
        self.model = self._numpy(st.evaluate_terms(self.learned, self.cons, sol.p_w, sol.a_off, sol.a_scan))
        self.real = self._numpy(st.evaluate_terms(self.truth, self.cons, sol.p_w, sol.a_off, sol.a_scan))
        zero = torch.zeros_like(sol.p_w)
        self.bare = self._numpy(st.evaluate_terms(self.learned, self.cons, sol.p_w, zero, zero))
        self.p_w, self.a_off, self.a_scan = (v.cpu().numpy() for v in (sol.p_w, sol.a_off, sol.a_scan))

        weeks = eng.cfg["evaluation"]["status_quo_weeks"]
        cols = {k: torch.tensor(eng.recent[k].to_numpy(np.float32).reshape(len(eng.pairs), weeks), device=eng.device)
                for k in ("p_w", "a_off", "a_scan")}
        self.status_quo_model = sum(
            st.evaluate_terms(self.learned, self.cons, cols["p_w"][:, t], cols["a_off"][:, t],
                              cols["a_scan"][:, t])["wholesaler_profit"] for t in range(weeks)).cpu().numpy() / weeks
        self.predicted_change = self.model["wholesaler_profit"] - self.status_quo_model
        self.holdout = self._holdout_wape()

    @staticmethod
    def _numpy(out: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
        return {k: v.cpu().numpy() for k, v in out.items()}

    def _holdout_wape(self) -> np.ndarray:
        """Demand WAPE per pair on the holdout weeks."""
        eng = self.engine
        rows = eng.history[eng.history.week > eng.cfg["data"]["train_weeks"]]
        p = eng.params.iloc[rows.pair_id.to_numpy()]
        week_x = torch.tensor(context_features(rows.week.to_numpy()), dtype=torch.float32)
        with torch.no_grad():
            context = eng.net.context_effect(week_x).numpy()
        pred = np.expm1(p.mu.to_numpy() + p.eta.to_numpy() * rows.log_price.to_numpy()
                        + p.delta.to_numpy() * rows.promo.to_numpy() + context)
        frame = pd.DataFrame({"pair": rows.pair_id.to_numpy(), "err": np.abs(rows.units.to_numpy() - pred),
                              "units": rows.units.to_numpy()}).groupby("pair").sum()
        return (frame.err / frame.units).to_numpy()

    def scored(self, pid: int, policy: str) -> pd.Series:
        """Ground-truth outcome of one policy for one pair, from the backtest."""
        row = self.engine.pairs.iloc[pid]
        match = self.by_pair[(self.by_pair.policy == policy) & (self.by_pair.sku == row.sku)
                             & (self.by_pair.account == row.account)]
        return match.iloc[0]

    def examples(self) -> list[tuple[str, int, int]]:
        """(channel, example number, pair id): largest and smallest predicted change per channel."""
        picks = []
        for channel in CHANNELS:
            ids = self.engine.pairs[self.engine.pairs.channel == channel].pair_id.to_numpy()
            change = self.predicted_change[ids]
            picks += [(channel, 1, int(ids[change.argmax()])), (channel, 2, int(ids[change.argmin()]))]
        return picks

    def build(self, channel: str, number: int, pid: int) -> dict[str, Any]:
        eng = self.engine
        row, par = eng.pairs.iloc[pid], eng.params.iloc[pid]
        hist = eng.history[eng.history.pair_id == pid]
        off_weeks, plain = hist[hist.a_off > 0], hist[(hist.a_off == 0) & (hist.a_scan == 0)]
        ratio = lambda f: f.shipments.sum() / f.units.sum() if len(f) else float("nan")
        ecm = eng.passthrough(pid)
        m, r, bare = ({k: v[pid] for k, v in d.items()} for d in (self.model, self.real, self.bare))
        p_w, a_off, a_scan = float(self.p_w[pid]), float(self.a_off[pid]), float(self.a_scan[pid])

        stage1 = (f"{row.sku} at {row.account}, list {money(row.p_list, 2)}", [
            ("Channel / DMA / category", f"{row.channel} / {row.dma} / {row.category}"),
            ("Unit cost c_w / list price", f"{money(row.c_w, 2)} / {money(row.p_list, 2)}"),
            ("Promo ceiling p_promo", money(row.p_promo, 2)),
            ("Margin target / penalty λ", f"{row.m_bar:.1%} / {money(row.lam)}"),
            ("Weeks of history (off-invoice / scan-back)",
             f"{len(hist)} ({len(off_weeks)} / {int((hist.a_scan > 0).sum())})"),
            ("Mean shelf price / weekly units", f"{money(hist.p_r.mean(), 2)} / {hist.units.mean():,.0f}"),
            ("Shipments / scan, off-invoice weeks vs plain weeks", f"{ratio(off_weeks):.2f} vs {ratio(plain):.2f}")])
        stage2 = (f"elasticity {par.eta:.2f} (true {row.true_eta:.2f})", [
            ("Elasticity η, learned / true", f"{par.eta:.3f} / {row.true_eta:.3f}"),
            ("Promo lift δ, learned / true", f"{par.delta:.3f} / {row.true_delta:.3f}"),
            ("Holdout WAPE for this pair", f"{self.holdout[pid]:.1%}")])
        stage3 = (f"τ+ {ecm['tau_up']:.2f}, τ- {ecm['tau_down']:.2f}", [
            ("τ+ estimated / planted", f"{ecm['tau_up']:.2f} / {row.true_tau_up:.2f}"),
            ("τ- estimated / planted", f"{ecm['tau_down']:.2f} / {row.true_tau_down:.2f}"),
            ("θ estimated / planted", f"{ecm['theta']:.2f} / {row.true_theta:.2f}"),
            ("Long-run markup β", f"{ecm['beta']:.2f}"),
            ("Role", "diagnostic; the solver computes the best response directly")])
        stage4 = (f"shelf price {money(m['p_r'], 2)}" + (", scan-back triggered" if m["triggered"] and a_scan else ""), [
            ("Best shelf price p_r*", money(m["p_r"], 2)),
            ("Same p_w with no allowance", money(bare["p_r"], 2)),
            ("Scan-back triggered (p_r* ≤ p_promo)", "yes" if m["triggered"] else "no"),
            ("Retail margin / target", f"{m['retailer_margin']:.1%} / {row.m_bar:.1%}"),
            ("Expected units", f"{m['demand']:,.0f} (no allowance {bare['demand']:,.0f})"),
            ("Retailer profit per week", money(m["retailer_profit"])),
            ("Shelf prices evaluated per candidate", f"{int(self.learned.grid_mask[pid].sum())}"),
            ("True best shelf price at these terms", money(r["p_r"], 2))])

        feasible = self.tables.feasible[pid]
        alone = float(self.tables.profit[pid].masked_fill(~feasible, float("-inf")).max())
        same = eng.pairs[(eng.pairs.sku_id == row.sku_id) & (eng.pairs.dma_id == row.dma_id)].pair_id.to_numpy()
        stage5 = (f"p_w {money(p_w, 2)}, off {money(a_off, 2)}, scan {money(a_scan, 2)}", [
            ("Optimal p_w / a_off / a_scan", f"{money(p_w, 2)} / {money(a_off, 2)} / {money(a_scan, 2)}"),
            ("Candidate tuples (feasible)", f"{feasible.numel():,} ({int(feasible.sum()):,})"),
            ("Wholesaler margin / floor", f"{m['wholesaler_margin']:.1%} / {self.cons.m_w_min:.0%}"),
            ("DMA p_w across accounts",
             ", ".join(money(float(self.p_w[i]), 2) for i in same)
             + f" (limit spread {money(self.cons.delta_max, 2)})"),
            ("Weekly trade spend", money(m["spend"])),
            ("Profit given up to parity and budget", money(max(alone - m["wholesaler_profit"], 0.0))),
            ("Expected wholesaler profit", money(m["wholesaler_profit"]))])

        policies = {k: self.scored(pid, k) for k in ("historical", "naive", "stackelberg")}
        change = float(self.predicted_change[pid])
        true_change = float(policies["stackelberg"].wholesaler_profit - policies["historical"].wholesaler_profit)
        verdict = "ADOPT" if change > 0 else "KEEP STATUS QUO"
        correct = (change > 0) == (true_change > 0)
        stage6 = (f"{verdict}: true change {money(true_change)} per week", [
            ("Verdict (from model estimates)", verdict),
            ("Predicted change vs status quo", money(change)),
            ("True change vs status quo", money(true_change)),
            ("Predicted direction matches truth", "yes" if correct else "no"),
            *[(f"True wholesaler profit: {name}", money(policies[key].wholesaler_profit)) for key, name in
              (("historical", "status quo"), ("naive", "naive"), ("stackelberg", "Stackelberg"))],
            ("True retailer profit: status quo to Stackelberg",
             f"{money(policies['historical'].retailer_profit)} to {money(policies['stackelberg'].retailer_profit)}"),
            ("True volume: status quo to Stackelberg",
             f"{policies['historical'].volume:,.0f} to {policies['stackelberg'].volume:,.0f}")])

        parts = (stage1, stage2, stage3, stage4, stage5, stage6)
        label = f"{SHORT[channel]} {number}"
        return {
            "label": label, "slug": label.lower().replace(" ", "_").replace("-", ""), "channel": channel,
            "title": f"{channel} {number}: {row.sku} at {row.account}", "pair_id": pid, "verdict": verdict,
            "correct": bool(correct), "predicted_change": change, "true_change": true_change,
            "terms": {"p_w": p_w, "a_off": a_off, "a_scan": a_scan},
            "true_profit": {k: float(v.wholesaler_profit) for k, v in policies.items()},
            "stages": [{"stage": i, "name": name, "summary": summary, "metrics": [list(x) for x in metrics]}
                       for i, (name, (summary, metrics)) in enumerate(zip(STAGES, parts), 1)],
        }

    def overall(self, flows: list[dict]) -> list[list[str]]:
        """Quality of each stage over all pairs: [stage, metric, value]."""
        eng, totals, lift = self.engine, self.policy["policies"], self.policy["lift"]
        hist = eng.history
        ratio = lambda f: f.shipments.sum() / f.units.sum()
        net, xgb, rec = (self.demand[k] for k in ("elasticity_net", "xgboost", "elasticity_recovery"))
        same_price = np.abs(self.model["p_r"] - self.real["p_r"]) < 0.005
        frame = self.by_pair.pivot_table(index=["sku", "account"], columns="policy", values="wholesaler_profit")
        rows = [
            (1, "SKU-account pairs / weekly rows", f"{len(eng.pairs):,} / {len(hist):,}"),
            (1, "Shipments / scan: off-invoice weeks vs plain weeks",
             f"{ratio(hist[hist.a_off > 0]):.2f} vs {ratio(hist[(hist.a_off == 0) & (hist.a_scan == 0)]):.2f}"),
            (2, "Holdout WAPE: ElasticityNet / XGBoost", f"{net['wape']:.1%} / {xgb['wape']:.1%}"),
            (2, "Holdout R²: ElasticityNet / XGBoost", f"{net['r2']:.3f} / {xgb['r2']:.3f}"),
            (2, "Elasticity correlation / mean absolute error", f"{rec['eta_corr']:.3f} / {rec['eta_mae']:.3f}"),
            (3, "Holdout R² of weekly price change", f"{self.ecm['holdout']['r2']:.3f}"),
            (3, "Mean absolute error of τ+ / τ-",
             f"{self.ecm['tau_up_mae']:.3f} / {self.ecm['tau_down_mae']:.3f}"),
            (4, "Predicted shelf price equals true best response", f"{same_price.mean():.1%} of pairs"),
            (4, "Mean absolute shelf price error", money(np.abs(self.model["p_r"] - self.real["p_r"]).mean(), 2)),
            (4, "Scan-back trigger predicted correctly",
             f"{(self.model['triggered'] == self.real['triggered']).mean():.1%} of pairs"),
            (5, "Trade spend, planned / budget", f"{money(self.solution.spend)} / {money(self.cons.budget)}"),
            (5, "Largest DMA spread / limit",
             f"{money(st.dma_spread(eng.pairs, self.p_w), 2)} / {money(self.cons.delta_max, 2)}"),
            (5, "Pairs with no feasible terms", f"{int((~self.solution.feasible).sum())}"),
            (6, "Weekly wholesaler profit: status quo / naive / Stackelberg",
             " / ".join(money(totals[k]["wholesaler_profit"]) for k in ("historical", "naive", "stackelberg"))),
            (6, "Stackelberg vs status quo / vs naive",
             f"{lift['stackelberg_vs_historical_pct']:+.1f}% / {lift['stackelberg_vs_naive_pct']:+.1f}%"),
            (6, "Share of oracle profit", f"{lift['share_of_oracle_pct']:.1f}%"),
            (6, "Pairs where Stackelberg truly beats status quo",
             f"{(frame.stackelberg > frame.historical).mean():.1%}"),
            (6, "Examples whose predicted direction matches truth",
             f"{sum(f['correct'] for f in flows)} of {len(flows)}")]
        return [[f"{stage} {STAGES[stage - 1]}", metric, value] for stage, metric, value in rows]


def build_flows(engine: Engine | None = None) -> dict[str, Any]:
    builder = FlowBuilder(engine)
    flows = [builder.build(*example) for example in builder.examples()]
    result = {"stages": STAGES, "overall": builder.overall(flows), "flows": flows, "context": CONTEXT}
    write_json(out_dir("metrics") / "flow_examples.json", result)
    log = get_logger("flow")
    for f in flows:
        log.info("%s %s predicted %+.0f true %+.0f", f["title"], f["verdict"], f["predicted_change"],
                 f["true_change"])
    return result


if __name__ == "__main__":
    build_flows()
