r"""Unpromoted baseline $\hat B^0_{u,t}$ (XGBoost, ``device="cuda"``) for basket spend and category units.

Trained on randomized control trips only. Control trips get out-of-fold predictions; exposed trips
are scored by the final model, which never saw them, so no offer effect leaks into the baseline.

The residual ratios $\rho = Y / \hat B^0$ of control trips give the no-offer spend distribution (category units
use a Poisson around the baseline):

$$P_0(Y \ge T) = 1 - F_\rho(T / \hat B^0), \qquad E[Y \mid Y < T] = \hat B^0 \, E[\rho \mid \rho < T / \hat B^0]$$
| Symbol | Meaning |
|---|---|
| $F_\rho$ | empirical CDF of the out-of-fold residual ratios |
| $T$ | offer threshold ($ or units) |
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.model_selection import KFold

from src.utils import load_config, out_dir, seed_everything, write_json
from src.utils.device import get_device
from src.utils.logger import get_logger

warnings.filterwarnings("ignore", message=".*mismatched devices.*")   # CPU frames, CUDA booster

SPEND_FEATURES = ["hist_mean_spend", "hist_std_spend", "hist_units", "hist_unit_price", "tenure_months",
                  "seg_0", "seg_1", "seg_2", "seg_3", "dow", "weekend", "payweek", "month"]
UNIT_FEATURES = SPEND_FEATURES + ["focal_category", "focal_affinity", "expected_units"]


def feature_frame(rows: pd.DataFrame, shoppers: pd.DataFrame) -> pd.DataFrame:
    """``rows`` needs shopper_id, dow, weekend, payweek, month, focal_category."""
    s = shoppers.iloc[rows.shopper_id.to_numpy()]
    out = pd.DataFrame(index=range(len(rows)))
    for col in ["hist_mean_spend", "hist_std_spend", "hist_units", "hist_unit_price", "tenure_months"]:
        out[col] = s[col].to_numpy()
    for k in range(4):
        out[f"seg_{k}"] = (s.segment.to_numpy() == k).astype(int)
    for col in ["dow", "weekend", "payweek", "month", "focal_category"]:
        out[col] = rows[col].to_numpy()
    aff = s[[c for c in s.columns if c.startswith("affinity_")]].to_numpy()
    out["focal_affinity"] = aff[np.arange(len(rows)), out.focal_category]
    out["expected_units"] = out.hist_units * out.focal_affinity
    return out


class Residuals:
    """Empirical no-offer distribution around the baseline, evaluated on tensors."""

    def __init__(self, ratios: np.ndarray, device):
        r = torch.as_tensor(np.sort(ratios), dtype=torch.float32, device=device)
        self.ratios = r
        self.cum = torch.cat([torch.zeros(1, device=device), torch.cumsum(r.double(), 0).float()])

    def organic(self, threshold, baseline):
        """Return (P0(Y >= T), E[Y | Y < T])."""
        x = (threshold / baseline.clamp(min=0.05)).contiguous()
        k = torch.searchsorted(self.ratios, x)
        below = self.cum[k] / k.clamp(min=1)
        below = torch.where(k > 0, below, x)
        return 1.0 - k.float() / len(self.ratios), baseline * below


class PoissonBaseline:
    """No-offer distribution of category units: Poisson around the count:poisson baseline."""

    def organic(self, threshold, baseline):
        """Return (P0(Q >= T), E[Q | Q < T]) for integer T >= 1."""
        rate = baseline.clamp(min=0.05).contiguous()
        k = threshold.round().clamp(min=1.0).contiguous()
        below = torch.special.gammaincc(k, rate)                                  # P(Q <= k - 1)
        fewer = torch.where(k > 1, torch.special.gammaincc((k - 1).clamp(min=1.0), rate), torch.zeros_like(rate))
        return 1.0 - below, rate * fewer / below.clamp(min=1e-12)


def load_residuals(cfg: dict, device) -> dict:
    stored = np.load(out_dir(cfg, "models") / "baseline_residuals.npz")
    return {"spend": Residuals(stored["spend"], device), "units": PoissonBaseline()}


def train(cfg: dict) -> dict:
    log = get_logger("baseline", cfg=cfg)
    seed_everything(cfg["seed"])
    data_dir, model_dir = out_dir(cfg, "data"), out_dir(cfg, "models")
    trips = pd.read_parquet(data_dir / "trips.parquet")
    shoppers = pd.read_parquet(data_dir / "shoppers.parquet")
    X = feature_frame(trips, shoppers)
    control = np.flatnonzero((trips.offer_type == "control").to_numpy())
    params = {k: cfg["baseline"][k] for k in ["n_estimators", "max_depth", "learning_rate", "subsample"]}
    device = get_device(cfg).type
    targets = {"spend": (SPEND_FEATURES, trips.spend.to_numpy(), "reg:squarederror"),
               "units": (UNIT_FEATURES, trips.focal_units0.to_numpy().astype(float), "count:poisson")}
    report, scored, residuals = {"device": device}, {}, {}
    for name, (cols, y, objective) in targets.items():
        def fit(index, dev):
            model = xgb.XGBRegressor(tree_method="hist", device=dev, objective=objective,
                                     random_state=cfg["seed"], **params)
            model.fit(X.iloc[index][cols], y[index])
            return model
        try:
            fit(control[:500], device)
        except xgb.core.XGBoostError as exc:
            log.warning("XGBoost on %s failed, falling back to CPU: %s", device, exc)
            device = report["device"] = "cpu"
        oof = np.zeros(len(trips))
        for train_idx, test_idx in KFold(cfg["baseline"]["folds"], shuffle=True,
                                         random_state=cfg["seed"]).split(control):
            oof[control[test_idx]] = fit(control[train_idx], device).predict(X.iloc[control[test_idx]][cols])
        final = fit(control, device)
        exposed = np.setdiff1d(np.arange(len(trips)), control)
        oof[exposed] = final.predict(X.iloc[exposed][cols])
        pred = np.clip(oof, 0.05, None)
        scored[f"b0_{name}"] = pred
        if name == "spend":
            residuals[name] = y[control] / pred[control]
        final.save_model(model_dir / f"baseline_{name}.json")
        err = y[control] - pred[control]
        report[name] = {"mae": round(float(np.abs(err).mean()), 3),
                        "r2": round(float(1 - (err**2).mean() / y[control].var()), 4),
                        "bias": round(float(-err.mean()), 4), "train_rows": int(len(control)),
                        "feature_importance": dict(zip(cols, map(float, final.feature_importances_)))}
    np.savez(model_dir / "baseline_residuals.npz", **residuals)
    pd.DataFrame(scored).to_parquet(data_dir / "baseline_scores.parquet", index=False)
    write_json(out_dir(cfg, "metrics") / "baseline_metrics.json", report)
    log.info("baseline on %s: spend R2 %.3f, units R2 %.3f", report["device"], report["spend"]["r2"],
             report["units"]["r2"])
    return report


if __name__ == "__main__":
    train(load_config())
