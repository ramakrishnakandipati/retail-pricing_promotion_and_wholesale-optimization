r"""Scarcity-constrained pricing by batched Lagrangian dual bisection.

$$\max_{p_{1:T}} \sum_t (p_t - c) \hat D_t(p_t) \quad \text{s.t.} \quad
\sum_t \hat D_t(p_t) \le I_{total}, \; p_t \in [p_{min}, p_{max}]$$
$$L(p, \lambda) = \sum_t (p_t - (c + \lambda)) \hat D_t(p_t) + \lambda I_{total},
\quad \lambda \ge 0$$
$$\lambda^* (\sum_t \hat D_t(p_t^*) - I_{total}) = 0$$

Glossary: T horizon (days), p_t price ($), c unit landed cost ($), D_t(p)
unconstrained expected demand (units), I_total allocatable stock for the whole
horizon (units), lambda shadow price of stock ($/unit).

For constant elasticity demand D_t(p) = A_t p^beta the inner problem has the
closed form p* = clip(beta (c + lambda) / (1 + beta), p_min, p_max) when
beta < -1 and p* = p_max otherwise. Demand is non-increasing in lambda, so
lambda* is found by bisection, for all SKUs in one batch.

If demand exceeds stock even when every price is at p_max, price alone cannot
ration it: the SKU is flagged `rationed`, every price is p_max, lambda is
p_max - c (the margin one more unit of stock would earn) and complementary
slackness does not apply.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import torch


@dataclass
class PricingSolution:
    prices: torch.Tensor          # (n, T) optimal price schedule
    shadow_price: torch.Tensor    # (n,) lambda*
    demand: torch.Tensor          # (n, T) unconstrained expected demand at p*
    sales: torch.Tensor           # (n, T) demand allocated from stock, in day order
    margin: torch.Tensor          # (n,) expected gross margin on allocated sales
    rationed: torch.Tensor        # (n,) True if infeasible even at p_max


def _as_batch(value, n: int, device, dtype=torch.float64) -> torch.Tensor:
    tensor = torch.as_tensor(np.asarray(value) if not torch.is_tensor(value) else value,
                             dtype=dtype, device=device)
    return tensor.expand(n).clone() if tensor.ndim == 0 else tensor


def allocate(demand: torch.Tensor, inventory: torch.Tensor) -> torch.Tensor:
    """Serve demand day by day until the horizon stock is exhausted."""
    cumulative = torch.minimum(demand.cumsum(1), inventory[:, None])
    return torch.diff(cumulative, dim=1, prepend=torch.zeros_like(cumulative[:, :1]))


def _bisect(
    policy: Callable[[torch.Tensor], tuple],
    inventory: torch.Tensor,
    cost: torch.Tensor,
    lambda_max: torch.Tensor,
    rationed_lambda: torch.Tensor,
    iterations: int,
) -> PricingSolution:
    zero = torch.zeros_like(inventory)
    binding = policy(zero)[1].sum(1) > inventory
    rationed = policy(lambda_max)[1].sum(1) > inventory
    low, high = zero.clone(), lambda_max.clone()
    for _ in range(iterations):
        mid = 0.5 * (low + high)
        over = policy(mid)[1].sum(1) > inventory
        low = torch.where(over, mid, low)
        high = torch.where(over, high, mid)
    # `high` is always the feasible side of the bracket.
    shadow = torch.where(rationed, rationed_lambda, torch.where(binding, high, zero))
    prices, demand = policy(shadow)
    sales = allocate(demand, inventory)
    margin = ((prices - cost[:, None]) * sales).sum(1)
    return PricingSolution(prices, shadow, demand, sales, margin, rationed)


def solve_parametric(
    log_scale,
    beta,
    cost,
    inventory,
    price_min,
    price_max,
    iterations: int = 60,
    device: Optional[torch.device] = None,
    fixed_lambda: Optional[float] = None,
) -> PricingSolution:
    """Solve constant elasticity demand D_t(p) = exp(log_scale_t + beta ln p).

    log_scale: (n, T); beta, cost, inventory, price_min, price_max: (n,) or scalar.
    `fixed_lambda=0` gives the inventory-blind price schedule for comparison.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_scale = torch.as_tensor(np.asarray(log_scale), dtype=torch.float64, device=device)
    n, horizon = log_scale.shape
    beta, cost, inventory, price_min, price_max = (
        _as_batch(v, n, device) for v in (beta, cost, inventory, price_min, price_max)
    )
    elastic = beta < -1.0
    markup = torch.where(elastic, beta / torch.where(elastic, 1.0 + beta, -torch.ones_like(beta)), 0.0 * beta)

    def policy(lam: torch.Tensor):
        interior = torch.clamp(markup * (cost + lam), price_min, price_max)
        price = torch.where(elastic, interior, price_max)
        prices = price[:, None].expand(n, horizon)
        demand = torch.exp(log_scale + beta[:, None] * torch.log(prices))
        return prices, demand

    safe_markup = torch.where(elastic, markup, torch.ones_like(markup))
    lambda_max = torch.where(elastic, (price_max / safe_markup - cost).clamp_min(0.0), 0.0 * beta)
    lambda_max = lambda_max * (1.0 + 1e-9)
    if fixed_lambda is not None:
        lam = torch.full_like(beta, float(fixed_lambda))
        prices, demand = policy(lam)
        sales = allocate(demand, inventory)
        margin = ((prices - cost[:, None]) * sales).sum(1)
        return PricingSolution(prices, lam, demand, sales, margin, demand.sum(1) > inventory)
    return _bisect(policy, inventory, cost, lambda_max, (price_max - cost).clamp_min(0.0), iterations)


def solve_on_grid(
    price_grid,
    demand_grid,
    cost,
    inventory,
    iterations: int = 60,
    device: Optional[torch.device] = None,
) -> PricingSolution:
    """Same dual bisection for an arbitrary demand model tabulated on a price grid.

    price_grid: (n, G) ascending prices; demand_grid: (n, T, G) expected demand.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    price_grid = torch.as_tensor(np.asarray(price_grid), dtype=torch.float64, device=device)
    demand_grid = torch.as_tensor(np.asarray(demand_grid), dtype=torch.float64, device=device)
    n, horizon, _ = demand_grid.shape
    cost, inventory = (_as_batch(v, n, device) for v in (cost, inventory))

    def policy(lam: torch.Tensor):
        value = (price_grid[:, None, :] - (cost + lam)[:, None, None]) * demand_grid
        choice = value.argmax(dim=2, keepdim=True)
        prices = torch.gather(price_grid[:, None, :].expand(n, horizon, -1), 2, choice)[..., 0]
        demand = torch.gather(demand_grid, 2, choice)[..., 0]
        return prices, demand

    lambda_max = price_grid[:, -1] * 50.0
    rationed_lambda = (price_grid[:, -1] - cost).clamp_min(0.0)
    return _bisect(policy, inventory, cost, lambda_max, rationed_lambda, iterations)
