"""Inference engine over the trained posterior, shared by the Flask API and the Streamlit app."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.common import gamma_parts, load_graph, load_panel
from src.optimizer import interval, simulate_campaign, summarise
from src.utils import load_config, out_dir, read_json


class NotFound(KeyError):
    pass


class PromoEngine:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        data, models = out_dir(self.cfg, "data"), out_dir(self.cfg, "models")
        panel = load_panel(data, self.cfg["data"]["ref_depth"])
        self.skus = panel["skus"]
        self.graph = load_graph(data)
        with np.load(models / "posterior_draws.npz") as z:
            self.draws = {k: z[k].astype(np.float64) for k in z.files}
        self.gamma = gamma_parts(self.draws, self.graph)
        self.index = {s: i for i, s in enumerate(self.skus.sku_id)}
        # planning week: end of training trend, neutral season, no holiday
        context = np.array([self.cfg["data"]["train_weeks"] / 156.0, 0.0, 0.0, 0.0])
        self.base_log_mu = self.draws["alpha"] + (self.draws["theta"] @ context)[:, None]
        self.price = self.skus.price_reg.to_numpy()
        self.cost = self.skus.unit_cost.to_numpy()

    def position(self, sku_id: str) -> int:
        if sku_id not in self.index:
            raise NotFound(f"unknown sku_id '{sku_id}'")
        return self.index[sku_id]

    def simulate_raw(self, campaign: dict[str, float], weeks: int = 1) -> dict:
        positions = {self.position(s): d for s, d in campaign.items()}
        return simulate_campaign(self.base_log_mu, self.draws["beta"], self.gamma, self.price, self.cost,
                                 positions, self.cfg["data"]["ref_depth"], weeks)

    def simulate(self, campaign: dict[str, float], weeks: int = 1) -> dict:
        result = self.simulate_raw(campaign, weeks)
        summary = summarise(result, self.cfg["business"])
        delta = (result["y1"] - result["y0"]).mean(0)
        promoted = set(result["promoted"].tolist())
        affected = [i for i in np.argsort(-np.abs(delta * (self.price - self.cost)))
                    if i not in promoted and abs(delta[i]) > 0.05][:12]
        summary["affected_skus"] = [{"sku_id": self.skus.sku_id[i], "name": self.skus["name"][i],
                                     "delta_units": float(delta[i]),
                                     "delta_margin": float(delta[i] * (self.price[i] - self.cost[i]))}
                                    for i in affected]
        summary["campaign"] = [{"sku_id": s, "discount_depth": d} for s, d in campaign.items()]
        summary["duration_weeks"] = weeks
        return summary

    def _edges(self, i: int, kind: str, reverse: bool = False) -> list[dict]:
        adj = self.graph[f"{kind}_adj"]
        partners = np.flatnonzero(adj[:, i] if reverse else adj[i])
        out = []
        for j in partners:
            values = self.gamma[kind][:, j, i] if reverse else self.gamma[kind][:, i, j]
            out.append({"sku_id": self.skus.sku_id[j], "name": self.skus["name"][j], "gamma": interval(values),
                        "cosine": float(self.graph["cosine"][i, j]), "pmi": float(self.graph["pmi"][i, j])})
        return sorted(out, key=lambda e: -abs(e["gamma"]["mean"]))

    def sku_graph(self, sku_id: str) -> dict:
        i = self.position(sku_id)
        return {"sku_id": sku_id, "name": self.skus["name"][i],
                "substitutes": self._edges(i, "sub"), "complements": self._edges(i, "comp"),
                "affects_as_substitute": self._edges(i, "sub", reverse=True),
                "affects_as_complement": self._edges(i, "comp", reverse=True)}

    def catalog(self) -> list[dict]:
        rows = []
        for i, sku in enumerate(self.skus.itertuples()):
            graph = self.sku_graph(sku.sku_id)
            rows.append({"sku_id": sku.sku_id, "name": sku.name, "category": sku.category,
                         "subcategory": sku.subcategory, "price_reg": float(sku.price_reg),
                         "unit_cost": float(sku.unit_cost),
                         "margin_pct": float((sku.price_reg - sku.unit_cost) / sku.price_reg),
                         "beta": interval(self.draws["beta"][:, i]),
                         "top_substitutes": [e["sku_id"] for e in graph["substitutes"][:3]],
                         "top_complements": [e["sku_id"] for e in graph["complements"][:3]]})
        return rows

    def optimize_calendar(self, depths: list[float] | None = None, sku_ids: list[str] | None = None,
                          weeks: int = 1, top_n: int | None = None) -> list[dict]:
        """Best depth per SKU by risk-adjusted score, ranked across SKUs."""
        rows = []
        for sku_id in sku_ids or list(self.skus.sku_id):
            i = self.position(sku_id)
            best = None
            for depth in depths or self.cfg["business"]["candidate_depths"]:
                s = summarise(self.simulate_raw({sku_id: depth}, weeks), self.cfg["business"])
                row = {"sku_id": sku_id, "name": self.skus["name"][i],
                       "subcategory": self.skus.subcategory[i], "discount_depth": depth,
                       "expected_net_profit": s["net_profit"]["mean"], "p05": s["net_profit"]["p05"],
                       "p95": s["net_profit"]["p95"], "prob_positive": s["prob_positive"],
                       "promoted_lift_pct": s["promoted_lift_pct"],
                       "cannibalization": s["margin"]["cannibalization"]["mean"],
                       "halo": s["margin"]["halo"]["mean"], "score": s["score"], "verdict": s["verdict"],
                       "false_winner": s["false_winner"]}
                if best is None or row["score"] > best["score"]:
                    best = row
            rows.append(best)
        rows.sort(key=lambda r: -r["score"])
        for rank, row in enumerate(rows, 1):
            row["rank"] = rank
        return rows[:top_n] if top_n else rows

    def metrics(self, name: str):
        return read_json(out_dir(self.cfg, "metrics") / f"{name}.json")

    def summary_table(self) -> pd.DataFrame:
        return pd.read_csv(out_dir(self.cfg, "models") / "posterior_summary.csv")
