r"""Ground-truth retail simulator with stockout right-censoring.

$$\mu_{i,t} = \exp(\alpha_i + \beta_i \ln p_{i,t} + \gamma^\top x_{i,t}), \quad
D_{i,t} \sim \mathrm{NB}(\mu_{i,t}, \phi)$$
$$y_{i,t} = \min(D_{i,t}, I^{start}_{i,t}), \quad
s_{i,t} = 1[I^{end}_{i,t} = 0 \lor y_{i,t} \ge I^{start}_{i,t}]$$

Glossary: i SKU, t day, p unit price ($), x covariates (promo depth, display,
feature, weekend, annual and weekly seasonality), alpha log-demand intercept,
beta own-price elasticity (< 0), gamma covariate effects, phi dispersion
(Var = mu + mu^2/phi), D latent demand (units), y observed sales (units),
I on-hand inventory (units), s censoring flag.

Promotions lift demand and cut price, so stockouts cluster exactly where demand
and discounts are highest. That is what biases a model trained on raw sales.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

COVARIATES = [
    "promo_depth", "display", "feature", "is_weekend",
    "sin_annual", "cos_annual", "sin_weekly", "cos_weekly",
]
TRUE_GAMMA = np.array([0.90, 0.30, 0.22, 0.18, 0.15, -0.08, 0.07, -0.05])


@dataclass
class World:
    """Ground truth shared by all stockout regimes (used only for evaluation)."""

    sku: pd.DataFrame          # sku_id, category, ref_price, unit_cost, alpha_true, beta_true
    covariates: np.ndarray     # (n_skus, n_days, K)
    price: np.ndarray          # (n_skus, n_days)
    mu: np.ndarray             # (n_skus, n_days)
    demand: np.ndarray         # (n_skus, n_days)
    phi: float
    gamma: np.ndarray


def calendar_features(day: np.ndarray) -> Dict[str, np.ndarray]:
    day = np.asarray(day)
    return {
        "is_weekend": (day % 7 >= 5).astype(float),
        "sin_annual": np.sin(2 * np.pi * day / 365.25),
        "cos_annual": np.cos(2 * np.pi * day / 365.25),
        "sin_weekly": np.sin(2 * np.pi * day / 7),
        "cos_weekly": np.cos(2 * np.pi * day / 7),
    }


def build_world(cfg: Dict[str, Any]) -> World:
    sim = cfg["simulation"]
    rng = np.random.default_rng(cfg["seed"])
    n, days = sim["n_skus"], sim["n_days"]
    categories = sim["categories"]
    cat_idx = np.arange(n) % len(categories)
    cat_beta = rng.uniform(-0.5, 0.5, len(categories))
    low, high = sim["elasticity_range"]
    beta = np.clip(rng.uniform(low, high, n) + 0.4 * cat_beta[cat_idx], low, high)
    ref_price = np.round(rng.uniform(2.0, 12.0, n), 2)
    base_units = np.exp(rng.normal(np.log(14.0), 0.35, n))
    alpha = np.log(base_units) - beta * np.log(ref_price)

    promo = rng.random((n, days)) < sim["promo_probability"]
    depth = np.where(promo, rng.choice(sim["promo_depths"], (n, days)), 0.0)
    display = (promo & (rng.random((n, days)) < sim["display_probability_given_promo"])).astype(float)
    feature = (promo & (rng.random((n, days)) < sim["feature_probability_given_promo"])).astype(float)
    weekly_noise = rng.normal(0.0, sim["price_noise_sd"], (n, days // 7 + 1))
    noise = np.repeat(weekly_noise, 7, axis=1)[:, :days]
    price = np.round(ref_price[:, None] * np.exp(noise) * (1.0 - depth), 2)

    cal = calendar_features(np.arange(days))
    cov = np.zeros((n, days, len(COVARIATES)))
    cov[..., 0], cov[..., 1], cov[..., 2] = depth, display, feature
    for j, name in enumerate(COVARIATES[3:], start=3):
        cov[..., j] = cal[name][None, :]

    mu = np.exp(alpha[:, None] + beta[:, None] * np.log(price) + cov @ TRUE_GAMMA)
    phi = float(sim["dispersion_phi"])
    demand = rng.poisson(rng.gamma(phi, mu / phi))

    sku = pd.DataFrame({
        "sku_id": [f"SKU{i:04d}" for i in range(n)],
        "category": [categories[c] for c in cat_idx],
        "ref_price": ref_price,
        "unit_cost": np.round(ref_price * cfg["optimization"]["cost_ratio"], 2),
        "alpha_true": alpha,
        "beta_true": beta,
    })
    return World(sku, cov, price, mu, demand, phi, TRUE_GAMMA.copy())


def _run_inventory(world: World, service: float, cycle: int, noise: np.ndarray):
    """Periodic-review replenishment: each cycle tops stock up to an order-up-to level.

    The level is `service` times the SKU's non-promo demand per cycle, so the
    retailer plans for baseline demand and promotions can exhaust the shelf.
    """
    n, days = world.demand.shape
    no_promo = world.covariates[..., 0] == 0
    base = (world.mu * no_promo).sum(1) / no_promo.sum(1)
    start = np.zeros((n, days), dtype=np.int64)
    end = np.zeros((n, days), dtype=np.int64)
    stock = np.zeros(n, dtype=np.int64)
    for t in range(days):
        if t % cycle == 0:
            target = np.round(service * base * cycle * noise[:, t // cycle]).astype(np.int64)
            stock = np.maximum(stock, target)
        start[:, t] = stock
        stock = stock - np.minimum(world.demand[:, t], stock)
        end[:, t] = stock
    sales = start - end
    censored = (end == 0) | (sales >= start)
    return start, end, sales, censored


def simulate_regime(world: World, cfg: Dict[str, Any], target_rate: float) -> Tuple[pd.DataFrame, float]:
    """Calibrate the order-up-to multiplier so the censored share hits `target_rate`."""
    cycle = cfg["simulation"]["replenishment_cycle_days"]
    rng = np.random.default_rng(cfg["seed"] + 1)
    n, days = world.demand.shape
    noise = rng.lognormal(0.0, 0.20, (n, days // cycle + 1))
    low, high = 0.05, 6.0
    for _ in range(30):
        mid = 0.5 * (low + high)
        rate = _run_inventory(world, mid, cycle, noise)[3].mean()
        low, high = (mid, high) if rate > target_rate else (low, mid)
    start, end, sales, censored = _run_inventory(world, 0.5 * (low + high), cycle, noise)

    frame = pd.DataFrame({
        "sku_idx": np.repeat(np.arange(n), days),
        "day": np.tile(np.arange(days), n),
        "price": world.price.ravel(),
        "inv_start": start.ravel(),
        "inv_end": end.ravel(),
        "sales": sales.ravel(),
        "stockout": censored.ravel().astype(np.int8),
        "demand_true": world.demand.ravel(),
        "mu_true": world.mu.ravel(),
    })
    for j, name in enumerate(COVARIATES):
        frame[name] = world.covariates[..., j].ravel()
    frame["sku_id"] = world.sku["sku_id"].values[frame["sku_idx"]]
    frame["category"] = world.sku["category"].values[frame["sku_idx"]]
    return frame, float(censored.mean())
