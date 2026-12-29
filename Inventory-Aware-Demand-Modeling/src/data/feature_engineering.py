"""Features for the demand models.

The structural (PyTorch) models use price, SKU identity and the covariate vector
x. The XGBoost baselines additionally use lagged sales and rolling stockout
rate. Those history features are frozen at the forecast origin (the last day of
the training window) for later rows, so no future information leaks in.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.data.synthetic_generator import COVARIATES

HISTORY_FEATURES = ["lag_1", "lag_7", "roll_mean_28", "roll_stockout_28"]
PRICE_FEATURES = ["log_price", "log_rel_price"]
XGB_FEATURES = ["price", *PRICE_FEATURES, *COVARIATES, "sku_idx", "category_code", "ref_price", *HISTORY_FEATURES]
# Demand may not increase with any price feature.
XGB_MONOTONE = tuple(-1 if f in ("price", *PRICE_FEATURES) else 0 for f in XGB_FEATURES)


def add_price_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame["log_price"] = np.log(frame["price"])
    frame["log_rel_price"] = np.log(frame["price"] / frame["ref_price"])
    return frame


def build_features(frame: pd.DataFrame, sku: pd.DataFrame, origin_day: int) -> pd.DataFrame:
    """Add price, category and history features. Rows must be sorted by (sku_idx, day)."""
    out = frame.copy()
    out["ref_price"] = sku["ref_price"].values[out["sku_idx"]]
    out["category_code"] = pd.Categorical(out["category"], categories=sorted(sku["category"].unique())).codes
    add_price_features(out)
    sales = out.groupby("sku_idx")["sales"]
    out["lag_1"] = sales.shift(1)
    out["lag_7"] = sales.shift(7)
    out["roll_mean_28"] = sales.transform(lambda s: s.shift(1).rolling(28, min_periods=1).mean())
    out["roll_stockout_28"] = out.groupby("sku_idx")["stockout"].transform(
        lambda s: s.shift(1).rolling(28, min_periods=1).mean()
    )
    future = out["day"] > origin_day
    state = history_state(out, origin_day)
    for name in HISTORY_FEATURES:
        out.loc[future, name] = state[name].values[out.loc[future, "sku_idx"]]
    out[HISTORY_FEATURES] = out[HISTORY_FEATURES].fillna(0.0)
    return out


def history_state(frame: pd.DataFrame, origin_day: int) -> pd.DataFrame:
    """History features as known at the end of `origin_day`, one row per SKU."""
    past = frame[frame["day"] <= origin_day]
    last28 = past[past["day"] > origin_day - 28].groupby("sku_idx")
    return pd.DataFrame({
        "lag_1": past[past["day"] == origin_day].set_index("sku_idx")["sales"],
        "lag_7": past[past["day"] == origin_day - 6].set_index("sku_idx")["sales"],
        "roll_mean_28": last28["sales"].mean(),
        "roll_stockout_28": last28["stockout"].mean(),
    }).sort_index()


def time_split(frame: pd.DataFrame, cfg: Dict) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    days = cfg["simulation"]["n_days"]
    train_end = int(days * cfg["split"]["train_frac"])
    val_end = train_end + int(days * cfg["split"]["val_frac"])
    return (
        frame[frame["day"] < train_end],
        frame[(frame["day"] >= train_end) & (frame["day"] < val_end)],
        frame[frame["day"] >= val_end],
    )


def origin_day(cfg: Dict) -> int:
    return int(cfg["simulation"]["n_days"] * cfg["split"]["train_frac"]) - 1
