"""Benchmark baselines.

* Naive XGBoost: fits raw sales y_t, stockouts and all.
* Drop-OOS XGBoost: discards rows with s_t = 1 before fitting.
* Uncensored Poisson: the same structural PyTorch model as the censored one but
  treating y_t as true demand. Comparing it with the censored Poisson isolates
  the effect of the censored likelihood from the effect of the model class.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import torch
import xgboost as xgb

from src.data.feature_engineering import XGB_FEATURES, XGB_MONOTONE, add_price_features
from src.models.censored_demand import CensoredPoissonModel


def xgb_device(prefer_cuda: bool = True) -> str:
    """'cuda' when this XGBoost build can train on the GPU, otherwise 'cpu'."""
    if not (prefer_cuda and torch.cuda.is_available()):
        return "cpu"
    try:
        probe = xgb.DMatrix(np.random.default_rng(0).random((64, 2)), label=np.arange(64) % 3)
        booster = xgb.train({"device": "cuda", "tree_method": "hist"}, probe, 1)
        return "cuda" if '"device":"cuda' in booster.save_config().replace(" ", "") else "cpu"
    except xgb.core.XGBoostError:
        return "cpu"


class XGBDemandModel:
    """Poisson-objective gradient boosted demand model, monotone non-increasing in price."""

    def __init__(self, cfg: Dict[str, Any], drop_oos: bool = False, device: str = "cpu"):
        self.cfg = cfg
        self.drop_oos = drop_oos
        self.device = device
        self.booster: xgb.Booster | None = None

    def _matrix(self, frame: pd.DataFrame, label: bool) -> xgb.DMatrix:
        return xgb.DMatrix(
            frame[XGB_FEATURES].to_numpy(dtype=np.float32),
            label=frame["sales"].to_numpy() if label else None,
            feature_names=XGB_FEATURES,
        )

    def fit(self, train: pd.DataFrame, val: pd.DataFrame) -> "XGBDemandModel":
        if self.drop_oos:
            train, val = train[train["stockout"] == 0], val[val["stockout"] == 0]
        p = self.cfg["xgboost"]
        params = {
            "objective": "count:poisson",
            "tree_method": "hist",
            "device": self.device,
            "max_depth": p["max_depth"],
            "eta": p["learning_rate"],
            "subsample": p["subsample"],
            "colsample_bytree": p["colsample_bytree"],
            "min_child_weight": p["min_child_weight"],
            "monotone_constraints": "(" + ",".join(map(str, XGB_MONOTONE)) + ")",
            "seed": self.cfg["seed"],
        }
        self.booster = xgb.train(
            params,
            self._matrix(train, True),
            num_boost_round=p["n_estimators"],
            evals=[(self._matrix(val, True), "val")],
            early_stopping_rounds=p["early_stopping_rounds"],
            verbose_eval=False,
        )
        self.booster = self.booster[: self.booster.best_iteration + 1]
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(self._matrix(frame, False)).astype(float)

    def predict_at_price(self, frame: pd.DataFrame, price: np.ndarray) -> np.ndarray:
        changed = frame.copy()
        changed["price"] = price
        return self.predict(add_price_features(changed))

    def elasticities(self, frame: pd.DataFrame, n_skus: int, step: float = 0.15) -> np.ndarray:
        """Arc elasticity per SKU by finite difference of log predictions in log price."""
        price = frame["price"].to_numpy()
        up = np.log(self.predict_at_price(frame, price * (1 + step)))
        down = np.log(self.predict_at_price(frame, price * (1 - step)))
        arc = (up - down) / np.log((1 + step) / (1 - step))
        sku = frame["sku_idx"].to_numpy()
        return np.bincount(sku, arc, n_skus) / np.bincount(sku, minlength=n_skus)

    def feature_importance(self) -> Dict[str, float]:
        gain = self.booster.get_score(importance_type="total_gain")
        total = sum(gain.values()) or 1.0
        return {name: gain.get(name, 0.0) / total for name in XGB_FEATURES}

    def save(self, path: Path) -> None:
        self.booster.save_model(str(path))

    @classmethod
    def load(cls, cfg: Dict[str, Any], path: Path, drop_oos: bool = False) -> "XGBDemandModel":
        model = cls(cfg, drop_oos, "cpu")
        model.booster = xgb.Booster(model_file=str(path))
        return model


def uncensored_poisson(n_skus: int, n_covariates: int, ref_price: np.ndarray) -> CensoredPoissonModel:
    return CensoredPoissonModel(n_skus, n_covariates, ref_price, censoring=False)
