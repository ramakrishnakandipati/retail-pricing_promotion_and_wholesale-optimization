"""Online inference on the saved checkpoints: demand curves and price optimization."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.data.feature_engineering import HISTORY_FEATURES
from src.data.synthetic_generator import COVARIATES, calendar_features
from src.models.baselines import XGBDemandModel
from src.models.censored_demand import load_model
from src.optimization.lagrangian_pricer import solve_parametric
from src.utils.device import get_device, load_config, output_dir


class UnknownSKU(KeyError):
    """The requested sku_id is not part of the trained assortment."""


class InvalidRequest(ValueError):
    """A request that is well formed but not solvable."""


class InferenceService:
    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        self.cfg = cfg or load_config()
        models_dir = output_dir(self.cfg, "models")
        meta_path = models_dir / "serving.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"{meta_path} not found; run python -m src.pipeline.train_and_evaluate")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.skus = pd.DataFrame(self.meta["skus"])
        self.index = {sku: i for i, sku in enumerate(self.skus["sku_id"])}
        self.device = get_device(self.cfg["device"]["prefer_cuda"])
        self.censored = load_model(models_dir / "censored_negbin.pt", self.device)
        self.naive = XGBDemandModel.load(self.cfg, models_dir / "naive_xgb.json")
        days = self.cfg["simulation"]["n_days"]
        split = self.cfg["split"]
        self.first_test_day = int(days * split["train_frac"]) + int(days * split["val_frac"])

    def model_versions(self) -> Dict[str, str]:
        tag = f"{self.meta['version']}-regime{self.meta['regime']}"
        return {"censored_negbin": tag, "naive_xgb": tag}

    def sku_row(self, sku_id: str) -> pd.Series:
        if sku_id not in self.index:
            raise UnknownSKU(sku_id)
        return self.skus.iloc[self.index[sku_id]]

    def covariate_matrix(self, promo: List[Dict], days: np.ndarray) -> np.ndarray:
        """One covariate row per horizon day from promo flags and the calendar."""
        cal = calendar_features(days)
        matrix = np.zeros((len(days), len(COVARIATES)))
        for j, name in enumerate(COVARIATES):
            if name in cal:
                matrix[:, j] = cal[name]
            else:
                matrix[:, j] = [float(entry.get(name, 0.0)) for entry in promo]
        return matrix

    def _naive_frame(self, row: pd.Series, covariates: np.ndarray) -> pd.DataFrame:
        frame = pd.DataFrame(covariates, columns=COVARIATES)
        i = self.index[row["sku_id"]]
        frame["sku_idx"] = i
        frame["ref_price"] = row["ref_price"]
        frame["category_code"] = self.meta["categories"].index(row["category"])
        for name in HISTORY_FEATURES:
            frame[name] = row[name]
        return frame

    def price_warnings(self, row: pd.Series, prices: np.ndarray) -> List[str]:
        opt = self.cfg["optimization"]
        low, high = row["ref_price"] * opt["price_min_ratio"], row["ref_price"] * opt["price_max_ratio"]
        if prices.min() < low - 1e-9 or prices.max() > high + 1e-9:
            return [f"Some prices fall outside the well-observed range [{low:.2f}, {high:.2f}]; "
                    "forecasts there are extrapolations."]
        return []

    def predict_demand(self, sku_id: str, prices: List[float], promo: Dict, day: Optional[int]) -> Dict[str, Any]:
        row = self.sku_row(sku_id)
        ladder = np.asarray(prices, dtype=float)
        day = self.first_test_day if day is None else day
        covariates = self.covariate_matrix([promo], np.array([day]))
        repeated = np.repeat(covariates, len(ladder), axis=0)
        sku = np.full(len(ladder), self.index[sku_id])
        censored = self.censored.predict(sku, ladder, repeated)
        frame = self._naive_frame(row, repeated)
        naive = self.naive.predict_at_price(frame.assign(price=ladder), ladder)
        return {
            "sku_id": sku_id,
            "day": int(day),
            "reference_price": float(row["ref_price"]),
            "prices": ladder.tolist(),
            "censored_negbin": {"demand": censored.tolist(), "elasticity": float(row["beta_censored_negbin"])},
            "naive_xgb": {"demand": naive.tolist(), "elasticity": float(row["beta_naive_xgb"])},
            "warnings": self.price_warnings(row, ladder),
        }

    def optimize_price(
        self,
        sku_id: str,
        inventory: float,
        horizon: int,
        unit_cost: Optional[float] = None,
        price_min: Optional[float] = None,
        price_max: Optional[float] = None,
        horizon_features: Optional[List[Dict]] = None,
        promo_lift_pct: float = 0.0,
        start_day: Optional[int] = None,
    ) -> Dict[str, Any]:
        row = self.sku_row(sku_id)
        opt = self.cfg["optimization"]
        cost = float(row["unit_cost"] if unit_cost is None else unit_cost)
        low = float(row["ref_price"] * opt["price_min_ratio"] if price_min is None else price_min)
        high = float(row["ref_price"] * opt["price_max_ratio"] if price_max is None else price_max)
        if low >= high:
            raise InvalidRequest("price_min must be strictly below price_max")
        start = self.first_test_day if start_day is None else start_day
        days = np.arange(start, start + horizon)
        covariates = self.covariate_matrix(horizon_features or [{}] * horizon, days)
        model = self.censored
        i = self.index[sku_id]
        beta = float(model.elasticities()[i])
        log_scale = (float(model.alpha().detach().cpu()[i]) + covariates @ model.weights()
                     + np.log1p(promo_lift_pct / 100.0))[None, :]
        args = (log_scale, beta, cost, inventory, low, high, opt["bisection_iters"], self.device)
        best = solve_parametric(*args)
        blind = solve_parametric(*args, fixed_lambda=0.0)

        def schedule(solution) -> Dict[str, Any]:
            return {
                "prices": solution.prices[0].cpu().numpy().tolist(),
                "demand": solution.demand[0].cpu().numpy().tolist(),
                "sales": solution.sales[0].cpu().numpy().tolist(),
                "gross_margin": float(solution.margin[0]),
            }

        shadow = float(best.shadow_price[0])
        constrained, unconstrained = schedule(best), schedule(blind)
        status = "rationed" if bool(best.rationed[0]) else ("scarce" if shadow > 0 else "unconstrained")
        lift = constrained["gross_margin"] - unconstrained["gross_margin"]
        return {
            "sku_id": sku_id,
            "status": status,
            "shadow_price": shadow,
            "elasticity": beta,
            "unit_cost": cost,
            "price_bounds": [low, high],
            "inventory": float(inventory),
            "horizon": horizon,
            "optimal": constrained,
            "inventory_blind": unconstrained,
            "expected_margin_lift": lift,
            "expected_margin_lift_pct": (lift / abs(unconstrained["gross_margin"]) * 100.0
                                         if unconstrained["gross_margin"] else 0.0),
            "warnings": self.price_warnings(row, np.array([low, high])),
        }
