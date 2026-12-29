"""Model features: asymmetric price differences, lags, shipment-to-scan ratios, DMA and price endings."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils import out_dir


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    folder = out_dir("data")
    return pd.read_csv(folder / "panel.csv"), pd.read_csv(folder / "pairs.csv")


def build_features(panel: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    df = panel.merge(pairs[["pair_id", "category_id", "channel_id", "dma_id"]], on="pair_id")
    df = df.sort_values(["pair_id", "week"]).reset_index(drop=True)
    g = df.groupby("pair_id", sort=False)
    d_pw = g["p_w"].diff()
    df["d_pw_up"] = d_pw.clip(lower=0)
    df["d_pw_down"] = d_pw.clip(upper=0)
    df["d_a_scan"] = g["a_scan"].diff()
    df["d_p_r"] = g["p_r"].diff()
    df["p_r_lag"] = g["p_r"].shift()
    df["p_w_lag"] = g["p_w"].shift()
    # shipments relative to scan-out, lagged and rolling: above 1 indicates forward-buying
    df["ship_scan_ratio"] = df["shipments"] / df["units"].clip(lower=1)
    df["ship_scan_ratio_lag"] = g["ship_scan_ratio"].shift()
    df["ship_scan_ratio_4w"] = (g["shipments"].transform(lambda s: s.rolling(4, min_periods=1).sum())
                                / g["units"].transform(lambda s: s.rolling(4, min_periods=1).sum()))
    cents = np.round((df["p_r"] % 1) * 100).astype(int)
    for ending in (49, 79, 99):
        df[f"ends_{ending}"] = (cents == ending).astype(int)
    df["log_price"] = np.log(df["p_r"])
    return df


def load_features() -> tuple[pd.DataFrame, pd.DataFrame]:
    panel, pairs = load_raw()
    return build_features(panel, pairs), pairs
