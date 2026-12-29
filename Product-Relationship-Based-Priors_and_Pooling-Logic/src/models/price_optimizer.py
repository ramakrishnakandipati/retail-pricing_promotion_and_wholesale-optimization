r"""Posterior-aware constrained gross-profit optimizer (GPU).

$$P_i^*=\arg\max_{P\in[P_i^{min},P_i^{max}]}\frac1S\sum_{s=1}^S(P-c_i)\,\mathbb E[Q_i(P)\mid\theta^{(s)}]
\quad\text{s.t.}\quad\frac{P-c_i}{P}\ge m_i^{min}$$

$$\mathbb E[Q_i(P)\mid\theta^{(s)}]=\sum_{st}\Big(e^{\alpha_i+\gamma_{st}+\beta_i\log(P/P_i^0)+\text{shift}+\sigma_{eff}^2/2}-1\Big)_+$$

| Symbol | Meaning |
|---|---|
| $c_i$ | unit cost |
| $[P^{min},P^{max}]$ | current price $\times(1\mp$ band) |
| $m^{min}$ | minimum gross-margin fraction |
| $S$ | posterior draws |
| $\sigma_{eff}^2$ | $\sigma^2+\delta^2\mathrm{Var}(\hat v)$: a set price carries no information about the shock |

The store sum is evaluated as $G\,e^{(\cdot)}-n_{st}$ with $G=\sum_{st}e^{\gamma_{st}}$, clipped at zero.
The problem is one-dimensional per SKU, so a two-pass GPU grid search is used:
it finds the global optimum on the feasible interval, which gradient ascent need not.
"""
from __future__ import annotations

import numpy as np
import torch

BATCH = 64


def _t(a, device):
    return torch.as_tensor(np.array(a, dtype=np.float32), device=device)


def demand(prices, alpha, beta, log_ref, log_g, shift, sigma2, n_store):
    """prices (M,G), alpha/beta (S,M), log_g/shift/sigma2 (S,) -> units (S,M,G)."""
    x = prices.log() - log_ref[:, None]
    level = alpha + (log_g + shift + 0.5 * sigma2)[:, None]
    return (torch.exp(level[:, :, None] + beta[:, :, None] * x[None]) - n_store).clamp_min(0.0)


def _expected(prices, cost, args):
    units = demand(prices, *args)
    return units, (prices - cost[:, None]) * units.mean(0)


def optimize_prices(alpha, beta, gamma, sigma2, shift, ref_price, current_price, cost, *, band: float,
                    min_margin: float, grid: int, device, curves: bool = False) -> dict:
    """alpha, beta: (S,M) draws; gamma: (S,stores); sigma2, shift: (S,); prices and cost: (M,)."""
    alpha, beta, gamma = _t(alpha, device), _t(beta, device), _t(gamma, device)
    sigma2, shift = _t(sigma2, device), _t(shift, device)
    log_ref, current, cost = _t(ref_price, device).log(), _t(current_price, device), _t(cost, device)
    log_g, n_store = torch.logsumexp(gamma, dim=1), gamma.shape[1]
    out: dict[str, list] = {k: [] for k in ("p_star", "feasible", "units_star", "units_current",
                                            "profit_star", "profit_current")}
    curve: dict[str, list] = {k: [] for k in ("price", "profit_mean", "profit_p05", "profit_p95",
                                              "units_mean", "units_p05", "units_p95")}
    frac = torch.linspace(1 - band, 1 + band, grid, device=device)
    for start in range(0, len(current), BATCH):
        part = slice(start, start + BATCH)
        c, p0 = cost[part], current[part]
        args = (alpha[:, part], beta[:, part], log_ref[part], log_g, shift, sigma2, n_store)
        floor = c / (1.0 - min_margin)
        prices = p0[:, None] * frac[None]
        units, profit = _expected(prices, c, args)
        if curves:
            q = torch.tensor([0.05, 0.95], device=device)
            u_q = torch.quantile(units, q, dim=0)
            margin = prices - c[:, None]
            a, b = margin * u_q[0], margin * u_q[1]
            for key, val in (("price", prices), ("profit_mean", profit), ("profit_p05", torch.minimum(a, b)),
                             ("profit_p95", torch.maximum(a, b)), ("units_mean", units.mean(0)),
                             ("units_p05", u_q[0]), ("units_p95", u_q[1])):
                curve[key].append(val.cpu().numpy())
        del units
        ok = prices >= floor[:, None] - 1e-6
        feasible = ok.any(1)
        best = profit.masked_fill(~ok, -torch.inf).argmax(1)
        rows = torch.arange(len(p0), device=device)
        # refine within one grid step of the coarse optimum, still inside the constraints
        step = p0 * 2 * band / (grid - 1)
        low = torch.maximum(torch.maximum(prices[rows, best] - step, p0 * (1 - band)), floor)
        high = torch.maximum(torch.minimum(prices[rows, best] + step, p0 * (1 + band)), low)
        fine = low[:, None] + (high - low)[:, None] * torch.linspace(0, 1, 41, device=device)[None]
        _, fine_profit = _expected(fine, c, args)
        p_star = torch.where(feasible, fine[rows, fine_profit.argmax(1)], p0)
        star_units, star_profit = _expected(p_star[:, None], c, args)
        cur_units, cur_profit = _expected(p0[:, None], c, args)
        for key, val in (("p_star", p_star), ("feasible", feasible), ("units_star", star_units.mean(0)[:, 0]),
                         ("units_current", cur_units.mean(0)[:, 0]), ("profit_star", star_profit[:, 0]),
                         ("profit_current", cur_profit[:, 0])):
            out[key].append(val.cpu().numpy())
    result = {k: np.concatenate(v) for k, v in out.items()}
    if curves:
        result["curves"] = {k: np.concatenate(v) for k, v in curve.items()}
    return result
