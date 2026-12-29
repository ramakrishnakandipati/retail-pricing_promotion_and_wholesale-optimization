"""PricingEngine: loads artifacts from outputs/ and serves live inference (API, UI, plots).

Needs only NumPy and PyTorch; posterior draws are read from .npz files.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from src.data.synthetic_retail_gen import CONTROL_NAMES, week_controls
from src.graph.similarity_graph import (MODALITIES, attach, attribute_set, embed, load_encoder, multi_hot)
from src.models.graph_car_model import cold_start_posterior
from src.models.price_optimizer import optimize_prices
from src.models.taxonomy_baseline import cold_start_posterior_taxonomy, taxonomy_codes
from src.utils.config import load_config, out_dir
from src.utils.gpu_utils import configure_env, torch_device

MODELS = ("graph_car", "taxonomy")


class NotFound(KeyError):
    """Unknown SKU or store."""


class PricingEngine:
    def __init__(self, cfg: dict | None = None):
        configure_env()
        self.cfg = cfg or load_config()
        self.device = torch_device()
        data, graph, models = (out_dir(self.cfg, n) for n in ("data", "graph", "models"))
        self.skus = pd.read_csv(data / "skus.csv")
        self.market = pd.read_csv(models / "sku_market.csv")
        with open(models / "first_stage.pkl", "rb") as fh:
            self.stage = pickle.load(fh)
        self.encoder_meta = json.loads((models / "encoder.json").read_text())
        self.graph_stats = json.loads((graph / "graph_stats.json").read_text())
        self.warm = np.load(graph / "warm_idx.npy")
        self.cold = np.load(graph / "cold_idx.npy")
        self.w_warm = sp.load_npz(graph / "W_warm.npz").tocsr()
        self.w_cold = sp.load_npz(graph / "W_cold.npz").toarray()
        self.w_mod = {m: (sp.load_npz(graph / f"W_warm_{m}.npz").tocsr(),
                          sp.load_npz(graph / f"W_cold_{m}.npz").tocsr()) for m in MODALITIES}
        self.draws = {name: dict(np.load(models / f"{name}_draws.npz")) for name in MODELS}
        self.codes = taxonomy_codes(self.skus)
        self.pos = {s: i for i, s in enumerate(self.skus.sku_id)}
        self.warm_pos = {int(i): k for k, i in enumerate(self.warm)}
        self.cold_pos = {int(i): k for k, i in enumerate(self.cold)}

        cold_car = cold_start_posterior(self.draws["graph_car"], self.w_cold, self.cfg["seed"])
        cold_tax = cold_start_posterior_taxonomy(self.draws["taxonomy"], self.codes, self.warm, self.cold,
                                                 self.cfg["seed"])
        self.posterior = {}
        for name, (a_cold, b_cold) in (("graph_car", cold_car), ("taxonomy", cold_tax)):
            draws = self.draws[name]
            alpha = np.empty((len(draws["sigma"]), len(self.skus)), np.float32)
            beta = np.empty_like(alpha)
            alpha[:, self.warm], beta[:, self.warm] = draws["alpha"], draws["beta"]
            alpha[:, self.cold], beta[:, self.cold] = a_cold, b_cold
            self.posterior[name] = (alpha, beta)
        self._encoder = None

    # ---- shared helpers -------------------------------------------------------------------
    @property
    def encoder(self):
        if self._encoder is None:
            self._encoder = load_encoder(self.encoder_meta["encoder"], self.device)
            self.embeddings = torch.as_tensor(np.load(out_dir(self.cfg, "graph") / "embeddings.npy"),
                                              device=self.device)
        return self._encoder

    def index(self, sku_id: str) -> int:
        if sku_id not in self.pos:
            raise NotFound(f"unknown sku_id '{sku_id}'")
        return self.pos[sku_id]

    def control_shift(self, name: str, promo: float = 0.0, week: int | None = None) -> np.ndarray:
        """theta' (x - x_bar) for a counterfactual state; unspecified controls sit at their mean."""
        mean = self.stage["control_mean"]
        raw = mean.copy()
        raw[CONTROL_NAMES.index("promo")] = float(promo)
        if week is not None:
            row = week_controls(int(week) + 1).iloc[int(week)]
            for col in ("sin1", "cos1", "sin2", "cos2", "holiday"):
                raw[CONTROL_NAMES.index(col)] = row[col]
        return self.draws[name]["theta"] @ (raw - mean)

    def sigma2_eff(self, name: str) -> np.ndarray:
        d = self.draws[name]
        return d["sigma"] ** 2 + d["delta"] ** 2 * self.stage["residual_var"]

    def thin(self, name: str) -> np.ndarray:
        n = len(self.draws[name]["sigma"])
        return np.arange(0, n, max(1, n // self.cfg["business"]["opt_draws"]))

    @staticmethod
    def summary(samples: np.ndarray) -> dict:
        p05, p50, p95 = np.quantile(samples, [0.05, 0.5, 0.95])
        return {"mean": float(samples.mean()), "sd": float(samples.std()), "p05": float(p05),
                "p50": float(p50), "p95": float(p95)}

    # ---- graph ----------------------------------------------------------------------------
    def neighbors(self, sku_id: str, k: int = 10) -> dict:
        i = self.index(sku_id)
        cold = i in self.cold_pos
        row = self.cold_pos[i] if cold else self.warm_pos[i]
        weights = self.w_cold[row] if cold else self.w_warm[row].toarray().ravel()
        order = np.argsort(-weights)[:k]
        mods = {m: self.w_mod[m][1 if cold else 0][row].toarray().ravel() for m in MODALITIES}
        beta = self.posterior["graph_car"][1]
        out = []
        for j in order[weights[order] > 0]:
            g = int(self.warm[j])
            info = self.skus.iloc[g]
            out.append({"sku_id": info.sku_id, "name": info["name"], "department": info.department,
                        "weight": float(weights[j]), "w_tilde": float(weights[j] / weights.sum()),
                        **{f"w_{m}": float(mods[m][j]) for m in MODALITIES},
                        "beta_mean": float(beta[:, g].mean())})
        return {"sku_id": sku_id, "name": self.skus.name.iat[i], "department": self.skus.department.iat[i],
                "is_cold": bool(cold), "degree": float(weights.sum()), "beta": self.summary(beta[:, i]),
                "neighbors": out}

    # ---- demand ---------------------------------------------------------------------------
    def predict_demand(self, sku_id: str, store: int, price: float, promo: bool = False,
                       week: int | None = None, model: str = "graph_car") -> dict:
        i = self.index(sku_id)
        d = self.draws[model]
        if not 0 <= int(store) < d["gamma"].shape[1]:
            raise NotFound(f"unknown store {store}")
        alpha, beta = self.posterior[model]
        ref = self.skus.base_price.iat[i]
        mu = (alpha[:, i] + d["gamma"][:, int(store)] + beta[:, i] * np.log(price / ref)
              + self.control_shift(model, promo, week))
        sd = np.sqrt(self.sigma2_eff(model))
        rng = np.random.default_rng(self.cfg["seed"])
        units = np.maximum(np.expm1(mu + sd * rng.standard_normal(len(mu))), 0.0)
        p10, p50, p90 = np.quantile(units, [0.1, 0.5, 0.9])
        return {"sku_id": sku_id, "store": int(store), "price": float(price), "promo": bool(promo),
                "model": model, "mean": float(units.mean()), "p10": float(p10), "p50": float(p50),
                "p90": float(p90)}

    # ---- cold start -----------------------------------------------------------------------
    def cold_start(self, description: str, brand: str, size: str, price_tier: str,
                   dietary_tags: list[str] | None = None, k: int = 10) -> dict:
        gcfg = self.encoder_meta["graph"]
        vocab = self.encoder_meta["attribute_vocab"]
        new_emb = embed(self.encoder, [description])
        sets = [attribute_set(r.brand, r.size, r.price_tier, r.dietary_tags)
                for r in self.skus.iloc[self.warm].itertuples()]
        warm_attrs = multi_hot(sets, vocab, self.device)
        new_set = attribute_set(brand, size, price_tier, dietary_tags or [])
        new_attrs = multi_hot([new_set], vocab, self.device)
        sizes = torch.tensor([float(len(new_set))], device=self.device)
        w, mods = attach(new_emb, new_attrs, self.embeddings[torch.as_tensor(self.warm, device=self.device)],
                         warm_attrs, gcfg, sizes)
        w = w.cpu().numpy().astype(np.float64)
        alpha, beta = cold_start_posterior(self.draws["graph_car"], w, self.cfg["seed"])
        mods = {m: v.cpu().numpy()[0] for m, v in mods.items()}
        order = np.argsort(-w[0])[:k]
        neighbors = []
        for j in order[w[0][order] > 0]:
            info = self.skus.iloc[int(self.warm[j])]
            neighbors.append({"sku_id": info.sku_id, "name": info["name"], "department": info.department,
                              "weight": float(w[0, j]), "w_tilde": float(w[0, j] / w[0].sum()),
                              "w_emb": float(mods["emb"][j]), "w_attr": float(mods["attr"][j]), "w_pmi": 0.0,
                              "beta_mean": float(self.draws["graph_car"]["beta"][:, j].mean())})
        return {"degree": float(w.sum()), "beta": self.summary(beta[:, 0]), "alpha": self.summary(alpha[:, 0]),
                "beta_draws": beta[:, 0], "alpha_draws": alpha[:, 0], "neighbors": neighbors,
                "unknown_attributes": sorted(new_set - set(vocab))}

    # ---- optimisation ---------------------------------------------------------------------
    def optimize(self, sku_id: str | None = None, *, cost: float | None = None,
                 current_price: float | None = None, price_band: float | None = None,
                 min_margin: float | None = None, promo: bool = False, model: str = "graph_car",
                 curves: bool = True, alpha_draws=None, beta_draws=None) -> dict:
        """Optimise one catalogue SKU, or supplied draws (cold-start) with explicit cost and price."""
        bcfg = self.cfg["business"]
        keep = self.thin(model)
        if sku_id is not None:
            i = self.index(sku_id)
            alpha_draws, beta_draws = (a[:, i] for a in self.posterior[model])
            ref = self.skus.base_price.iat[i]
            current_price = current_price or self.market.current_price.iat[i]
            cost = cost or self.market.current_cost.iat[i]
        elif cost is None or current_price is None or alpha_draws is None:
            raise ValueError("cost, current_price and posterior draws are required without a sku_id")
        else:
            ref = current_price
        band = bcfg["price_band"] if price_band is None else price_band
        margin = bcfg["min_margin"] if min_margin is None else min_margin
        res = optimize_prices(np.asarray(alpha_draws)[keep, None], np.asarray(beta_draws)[keep, None],
                              self.draws[model]["gamma"][keep], self.sigma2_eff(model)[keep],
                              self.control_shift(model, promo)[keep], [ref], [current_price], [cost],
                              band=band, min_margin=margin, grid=bcfg["price_grid"], device=self.device,
                              curves=curves)
        out = {"sku_id": sku_id, "model": model, "cost": float(cost), "current_price": float(current_price),
               "optimal_price": float(res["p_star"][0]), "feasible": bool(res["feasible"][0]),
               "expected_units_current": float(res["units_current"][0]),
               "expected_units_optimal": float(res["units_star"][0]),
               "expected_profit_current": float(res["profit_current"][0]),
               "expected_profit_optimal": float(res["profit_star"][0]),
               "price_band": band, "min_margin": margin}
        base = out["expected_profit_current"]
        out["profit_lift_pct"] = 100 * (out["expected_profit_optimal"] - base) / base if base > 0 else None
        if curves:
            out["curves"] = {k: v[0].tolist() for k, v in res["curves"].items()}
        return out
