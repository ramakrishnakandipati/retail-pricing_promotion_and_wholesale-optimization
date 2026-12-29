r"""Benchmark metrics.

Elasticity MAPE  = mean_i |beta_hat_i - beta_i| / |beta_i|
Uncensored OOS WAPE = sum |D_hat - D| / sum D over censored test rows
Realized margin  = sum_t (p_t - c) min(D_t, stock remaining)
Stockout rate    = share of horizon days with unmet demand
"""
from __future__ import annotations

from typing import Dict

import numpy as np


def elasticity_mape(estimate: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean(np.abs(estimate - truth) / np.abs(truth)) * 100.0)


def wape(prediction: np.ndarray, actual: np.ndarray) -> float:
    return float(np.abs(prediction - actual).sum() / max(np.abs(actual).sum(), 1e-12) * 100.0)


def bias_pct(prediction: np.ndarray, actual: np.ndarray) -> float:
    return float((prediction.sum() - actual.sum()) / max(actual.sum(), 1e-12) * 100.0)


def margin_lift_pct(margin: float, reference: float) -> float:
    return float((margin - reference) / abs(reference) * 100.0)


def realized_outcomes(
    prices: np.ndarray,
    cost: np.ndarray,
    inventory: np.ndarray,
    demand_draws: np.ndarray,
) -> Dict[str, float]:
    """Replay a price schedule against true stochastic demand.

    prices: (n, T); cost, inventory: (n,); demand_draws: (R, n, T).
    Returns margin per SKU-horizon averaged over draws, and the stockout rate.
    """
    cumulative = demand_draws.cumsum(axis=2)
    served = np.minimum(cumulative, inventory[None, :, None])
    sales = np.diff(served, axis=2, prepend=0)
    margin = ((prices - cost[:, None])[None] * sales).sum(axis=(1, 2)) / prices.shape[0]
    return {
        "gross_margin": float(margin.mean()),
        "stockout_rate": float((sales < demand_draws).mean() * 100.0),
        "sell_through": float(sales.sum(axis=2).mean(axis=0).sum() / inventory.sum() * 100.0),
    }
