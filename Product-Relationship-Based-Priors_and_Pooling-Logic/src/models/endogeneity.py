r"""First-stage control function for price-demand simultaneity (GPU, float64).

$$\log P_{ist}=\mu_i+\kappa_s+\pi^\top Z_{ist}+\lambda^\top X_{ist}+v_{ist},\qquad
\hat v_{ist}=\log P_{ist}-\widehat{\log P}_{ist}$$

| Symbol | Meaning |
|---|---|
| $Z_{ist}$ | excluded instruments: log wholesale cost, lagged log price, freight index |
| $X_{ist}$ | exogenous demand controls (Fourier seasonality, holiday, promo, competitor price) |
| $\mu_i,\kappa_s$ | SKU and store fixed effects |
| $\hat v_{ist}$ | residual carrying the demand shock the price setter reacted to |
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import torch

from src.data.synthetic_retail_gen import CONTROL_NAMES
from src.utils.config import ensure_dirs, load_config, out_dir
from src.utils.gpu_utils import audit, configure_env, torch_device
from src.utils.logging_utils import get_logger

INSTRUMENTS = ["log_cost", "lag_log_price", "freight"]
CHUNK = 50_000


def _design(frame: pd.DataFrame, warm_pos: np.ndarray, n_sku: int, n_store: int, cols: list[str], device):
    """Yield (design, start) chunks of [SKU dummies | store dummies | cols]."""
    sku = torch.as_tensor(warm_pos[frame.sku_idx.to_numpy()].copy(), device=device, dtype=torch.long)
    store = torch.as_tensor(frame.store.to_numpy(copy=True), device=device, dtype=torch.long)
    dense = torch.as_tensor(frame[cols].to_numpy(np.float64, copy=True), device=device)
    for start in range(0, len(frame), CHUNK):
        part = slice(start, start + CHUNK)
        z = torch.zeros(len(sku[part]), n_sku + n_store + len(cols), device=device, dtype=torch.float64)
        rows = torch.arange(len(z), device=device)
        z[rows, sku[part]] = 1.0
        z[rows, n_sku + store[part]] = 1.0
        z[:, n_sku + n_store:] = dense[part]
        yield z, start


def fit_first_stage(train: pd.DataFrame, warm_idx: np.ndarray, n_total: int, n_store: int, device,
                    cols: list[str] | None = None) -> dict:
    cols = cols or INSTRUMENTS + CONTROL_NAMES
    warm_pos = np.full(n_total, -1)
    warm_pos[warm_idx] = np.arange(len(warm_idx))
    p = len(warm_idx) + n_store + len(cols)
    gram = torch.zeros(p, p, device=device, dtype=torch.float64)
    cross = torch.zeros(p, device=device, dtype=torch.float64)
    y = torch.as_tensor(np.log(train.price.to_numpy()), device=device)
    for z, start in _design(train, warm_pos, len(warm_idx), n_store, cols, device):
        gram += z.T @ z
        cross += z.T @ y[start:start + len(z)]
    ridge = 1e-8 * torch.eye(p, device=device, dtype=torch.float64)  # SKU/store dummies are collinear
    coef = torch.linalg.solve(gram + ridge, cross)
    return {"coef": coef.cpu().numpy(), "warm_pos": warm_pos, "n_sku": len(warm_idx), "n_store": n_store,
            "cols": cols}


def residuals(stage: dict, frame: pd.DataFrame, device) -> np.ndarray:
    coef = torch.as_tensor(stage["coef"], device=device)
    fitted = [z @ coef for z, _ in _design(frame, stage["warm_pos"], stage["n_sku"], stage["n_store"],
                                           stage["cols"], device)]
    return np.log(frame.price.to_numpy()) - torch.cat(fitted).cpu().numpy()


def pooled_elasticities(train: pd.DataFrame, v: np.ndarray) -> tuple[float, float]:
    """Pooled elasticity with all controls and SKU and store effects: (naive OLS, control function).

    Sequential two-way demeaning is exact here because the panel is balanced."""
    cols = ["x", *CONTROL_NAMES, "v"]
    frame = train[CONTROL_NAMES].assign(x=np.log(train.price), v=v, y=np.log1p(train.units))[cols + ["y"]]
    within = frame - frame.groupby(train.sku_idx.to_numpy()).transform("mean")
    within -= within.groupby(train.store.to_numpy()).transform("mean")
    y = within.y.to_numpy()
    ols = np.linalg.lstsq(within[cols[:-1]].to_numpy(), y, rcond=None)[0][0]
    cf = np.linalg.lstsq(within[cols].to_numpy(), y, rcond=None)[0][0]
    return float(ols), float(cf)


def main() -> None:
    configure_env()
    cfg = load_config()
    ensure_dirs(cfg)
    log = get_logger(cfg, "first_stage")
    device = torch_device()
    data, models = out_dir(cfg, "data"), out_dir(cfg, "models")
    train = pd.read_parquet(data / "panel_train.parquet")
    skus = pd.read_csv(data / "skus.csv")
    warm = np.flatnonzero(~skus.is_cold.to_numpy())
    n_store = cfg["data"]["n_stores"]

    full = fit_first_stage(train, warm, len(skus), n_store, device)
    v = residuals(full, train, device)
    restricted = fit_first_stage(train, warm, len(skus), n_store, device, cols=CONTROL_NAMES)
    v_r = residuals(restricted, train, device)
    df = len(train) - len(full["coef"])
    f_stat = ((v_r @ v_r - v @ v) / len(INSTRUMENTS)) / (v @ v / df)

    full["control_mean"] = train[CONTROL_NAMES].mean().to_numpy()
    full["residual_var"] = float(v.var())
    full["instrument_F"] = float(f_stat)
    with open(models / "first_stage.pkl", "wb") as fh:
        pickle.dump(full, fh)

    # current shelf price and unit cost per SKU (last 4 training weeks; list values for cold SKUs)
    recent = train[train.week >= train.week.max() - 3]
    market = skus[["sku_idx", "sku_id", "base_price", "base_cost"]].copy()
    market["current_price"] = recent.groupby("sku_idx").price.mean().reindex(market.sku_idx).to_numpy()
    market["current_cost"] = np.exp(recent.groupby("sku_idx").log_cost.mean()).reindex(market.sku_idx).to_numpy()
    market["current_price"] = market.current_price.fillna(market.base_price).round(2)
    market["current_cost"] = market.current_cost.fillna(market.base_cost).round(2)
    market.to_csv(models / "sku_market.csv", index=False)
    audit(cfg, "first_stage", include_jax=False)
    log.info("first stage: n=%d instrument F=%.0f residual sd=%.4f", len(train), f_stat, v.std())


if __name__ == "__main__":
    main()
