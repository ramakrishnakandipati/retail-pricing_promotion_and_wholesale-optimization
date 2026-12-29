"""Synthetic B2B wholesale sell-in and retail POS sell-through data.

Ground truth used to generate the data (and later to score policies):

* shelf price: asymmetric error correction
  ``dp_r = tau+ dp_w+ + tau- dp_w- + gamma da_scan + theta (p_r[t-1] - beta p_w[t-1]) + e``,
  then snapped to .49 / .79 / .99;
* demand: ``log D = mu + eta log p_r + delta I(p_r <= p_promo) + w'x + e``;
* shipments: off-invoice deals pull volume forward, which is drawn down over the next weeks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils import load_config, out_dir, write_json
from src.utils.logger import get_logger

CHANNELS = ["EDLP Mass", "Hi-Lo Grocery", "Convenience"]
CATEGORIES = ["Beverages", "Snacks", "Household", "Personal Care"]
DMAS = ["DMA-North", "DMA-South", "DMA-East", "DMA-West"]
ENDINGS = (0.49, 0.79, 0.99)
CONTEXT = ["season_sin", "season_cos", "holiday"]
TRUE_W = np.array([0.10, 0.06, 0.18])
#                     EDLP   Hi-Lo  C-store
TAU_UP = np.array([0.92, 0.85, 0.75])
TAU_DOWN = np.array([0.88, 0.45, 0.55])
BETA = np.array([1.30, 1.45, 1.62])
THETA = np.array([-0.30, -0.22, -0.18])
M_BAR = np.array([0.23, 0.31, 0.38])
KAPPA_LAMBDA = np.array([2.0, 0.8, 1.2])    # margin-penalty strength, x baseline profit per 10 margin points
FORWARD_BUY = np.array([3.0, 7.0, 2.0])     # shipment uplift per unit off-invoice share


def price_ladder(max_price: float = 80.0) -> np.ndarray:
    """All feasible shelf prices with .49 / .79 / .99 endings."""
    return np.round((np.arange(0, int(max_price))[:, None] + np.array(ENDINGS)).ravel(), 2)


def snap(prices: np.ndarray) -> np.ndarray:
    """Round each price to the nearest allowed ending."""
    ladder = price_ladder()
    hi = np.clip(np.searchsorted(ladder, prices), 1, len(ladder) - 1)
    lo = hi - 1
    return np.where(prices - ladder[lo] <= ladder[hi] - prices, ladder[lo], ladder[hi])


def context_features(week: np.ndarray) -> np.ndarray:
    """Season and holiday context x_{k,t} for 1-based week numbers."""
    angle = 2 * np.pi * np.asarray(week) / 52.0
    holiday = np.isin((np.asarray(week) - 1) % 52 + 1, [22, 27, 47, 51, 52]).astype(float)
    return np.stack([np.sin(angle), np.cos(angle), holiday], axis=-1)


def generate(seed: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = load_config()
    n_skus, n_acc, n_weeks = (cfg["data"][k] for k in ("n_skus", "n_accounts", "n_weeks"))
    rng = np.random.default_rng(cfg["seed"] if seed is None else seed)

    sku_cat = np.arange(n_skus) % len(CATEGORIES)
    c_w = rng.uniform(3.0, 9.0, n_skus).round(2)
    p_list = (c_w / (1 - rng.uniform(0.28, 0.34, n_skus))).round(2)
    acc_channel = np.arange(n_acc) % len(CHANNELS)
    acc_dma = (np.arange(n_acc) // len(CHANNELS)) % len(DMAS)

    # one row per SKU-account pair
    sku = np.repeat(np.arange(n_skus), n_acc)
    acc = np.tile(np.arange(n_acc), n_skus)
    ch, n = acc_channel[acc], len(sku)
    eta = (np.array([-2.7, -3.1, -2.6, -2.9])[sku_cat[sku]] + np.array([-0.25, -0.35, 0.45])[ch]
           + rng.normal(0, 0.15, n_acc)[acc] + rng.normal(0, 0.25, n_skus)[sku] + rng.normal(0, 0.1, n))
    eta = np.clip(eta, -4.3, -1.7)
    delta = np.clip(np.array([0.12, 0.35, 0.18])[ch] + rng.normal(0, 0.05, n), 0.03, None)
    p_ref = BETA[ch] * p_list[sku]
    base_units = rng.lognormal(np.log(220), 0.5, n_skus)[sku] * np.array([1.6, 1.0, 0.4])[ch]
    mu = np.log(base_units) - eta * np.log(p_ref)
    p_promo = snap(0.93 * p_ref)
    m_bar = M_BAR[ch] + rng.normal(0, 0.01, n_acc)[acc]
    lam = KAPPA_LAMBDA[ch] * (m_bar * p_ref * base_units) / 0.01

    # wholesale list price path per SKU: occasional up and down moves
    move = (rng.random((n_skus, n_weeks)) < 0.20) * rng.choice([-1, 1], (n_skus, n_weeks)) \
        * rng.uniform(0.04, 0.10, (n_skus, n_weeks))
    level = np.ones((n_skus, n_weeks))
    for t in range(1, n_weeks):
        step = move[:, t].copy()
        out = np.abs(level[:, t - 1] + step - 1) > 0.12
        step[out] *= -1
        level[:, t] = level[:, t - 1] + step
    p_w = np.round(p_list[:, None] * level, 2)[sku]                      # (pairs, weeks)

    deal_p = np.array([0.04, 0.14, 0.07])[ch][:, None]
    scan_p = np.array([0.05, 0.16, 0.08])[ch][:, None]
    off_on = rng.random((n, n_weeks)) < deal_p
    scan_on = rng.random((n, n_weeks)) < scan_p
    a_off = np.round(off_on * rng.uniform(0.04, 0.16, (n, n_weeks)) * p_w, 2)
    a_scan = np.round(scan_on * rng.uniform(0.04, 0.16, (n, n_weeks)) * p_w, 2)

    tau_up = np.clip(TAU_UP[ch] + rng.normal(0, 0.02, n_acc)[acc], 0, 1.2)
    tau_dn = np.clip(TAU_DOWN[ch] + rng.normal(0, 0.02, n_acc)[acc], 0, 1.2)
    beta, theta = BETA[ch], THETA[ch]
    latent = np.zeros((n, n_weeks))
    latent[:, 0] = beta * p_w[:, 0]
    for t in range(1, n_weeks):
        d_pw = p_w[:, t] - p_w[:, t - 1]
        latent[:, t] = (latent[:, t - 1] + tau_up * np.maximum(d_pw, 0) + tau_dn * np.minimum(d_pw, 0)
                        - 0.6 * (a_scan[:, t] - a_scan[:, t - 1])
                        + theta * (latent[:, t - 1] - beta * p_w[:, t - 1]) + rng.normal(0, 0.05, n))
    # temporary price reductions: funded by scan-backs, plus the retailer's own Hi-Lo events
    funded = scan_on & (rng.random((n, n_weeks)) < 0.7)
    own = rng.random((n, n_weeks)) < np.array([0.01, 0.07, 0.02])[ch][:, None]
    shelf = np.where(funded | own, np.minimum(latent, p_promo[:, None] * rng.uniform(0.95, 1.0, (n, n_weeks))), latent)
    p_r = snap(shelf)

    weeks = np.arange(1, n_weeks + 1)
    x = context_features(weeks)
    promo = p_r <= p_promo[:, None]
    log_d = (mu[:, None] + eta[:, None] * np.log(p_r) + delta[:, None] * promo + (x @ TRUE_W)[None, :]
             + rng.normal(0, 0.12, (n, n_weeks)))
    units = np.round(np.exp(log_d))

    pull = FORWARD_BUY[ch][:, None] * (a_off / p_w) * units              # forward-bought excess
    drawdown = np.zeros_like(pull)
    for lag in (1, 2, 3):
        drawdown[:, lag:] += pull[:, :-lag] / 3
    shipments = np.round(np.maximum(units * rng.lognormal(0, 0.05, (n, n_weeks)) + pull - drawdown, 0))

    pair_id = np.repeat(np.arange(n), n_weeks)
    panel = pd.DataFrame({
        "pair_id": pair_id, "sku_id": sku[pair_id], "account_id": acc[pair_id], "week": np.tile(weeks, n),
        "p_w": p_w.ravel(), "a_off": a_off.ravel(), "a_scan": a_scan.ravel(), "p_r": p_r.ravel(),
        "units": units.ravel().astype(int), "shipments": shipments.ravel().astype(int),
        "promo": promo.ravel().astype(int),
    })
    for i, name in enumerate(CONTEXT):
        panel[name] = np.tile(x[:, i], n)

    pairs = pd.DataFrame({
        "pair_id": np.arange(n), "sku_id": sku, "account_id": acc,
        "sku": [f"SKU-{i + 1:03d}" for i in sku], "account": [f"ACC-{i + 1:02d}" for i in acc],
        "category_id": sku_cat[sku], "category": [CATEGORIES[i] for i in sku_cat[sku]],
        "channel_id": ch, "channel": [CHANNELS[i] for i in ch],
        "dma_id": acc_dma[acc], "dma": [DMAS[i] for i in acc_dma[acc]],
        "c_w": c_w[sku], "p_list": p_list[sku], "p_promo": p_promo, "p_ref": p_ref.round(2),
        "m_bar": m_bar, "lam": lam, "forward_buy": FORWARD_BUY[ch],
        "true_mu": mu, "true_eta": eta, "true_delta": delta,
        "true_tau_up": tau_up, "true_tau_down": tau_dn, "true_theta": theta, "true_beta": beta,
    })
    return panel, pairs


def main() -> None:
    log = get_logger("data")
    panel, pairs = generate()
    folder = out_dir("data")
    panel.to_csv(folder / "panel.csv", index=False)
    pairs.to_csv(folder / "pairs.csv", index=False)
    write_json(folder / "ground_truth.json", {"context": CONTEXT, "w": TRUE_W.tolist()})
    log.info("panel rows=%d pairs=%d weeks=%d skus=%d accounts=%d", len(panel), len(pairs),
             panel.week.nunique(), pairs.sku_id.nunique(), pairs.account_id.nunique())


if __name__ == "__main__":
    main()
