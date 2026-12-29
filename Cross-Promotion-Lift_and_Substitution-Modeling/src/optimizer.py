r"""Net category incrementality simulator and promotion-calendar optimizer.

For a campaign $A$ (promoted SKUs with depths $d_a$), per posterior draw:

$$\Delta\Pi_{net}=\sum_{a\in A}\Big[\underbrace{(\hat y_a^{promo}-\hat y_a^{base})(p_a^{promo}-c_a)}_{incremental}
-\underbrace{\hat y_a^{base}(p_a^{reg}-p_a^{promo})}_{subsidy}\Big]
+\sum_{j\notin A}\Delta\hat y_j\,(p_j-c_j)$$

The sum over $j\notin A$ covers every SKU whose neighbourhood contains a promoted SKU (reverse
neighbours), plus residual low-rank spillover. Each $\Delta\hat y_j$ is split exactly into
cannibalization, halo and spillover with the logarithmic mean $L(y_1,y_0)=(y_1-y_0)/\log(y_1/y_0)$:
$\Delta\hat y_j=L\,(s_j+c_j+l_j)$, where $s,c,l$ are the log-demand effects of each channel.
"""
from __future__ import annotations

import numpy as np

COMPONENTS = ["incremental", "subsidy", "cannibalization", "halo", "spillover"]


def log_mean(y1: np.ndarray, y0: np.ndarray) -> np.ndarray:
    diff = np.log(y1) - np.log(y0)
    small = np.abs(diff) < 1e-10
    return np.where(small, y0, (y1 - y0) / np.where(small, 1.0, diff))


def simulate_campaign(base_log_mu: np.ndarray, beta: np.ndarray, gamma: dict, price_reg: np.ndarray,
                      cost: np.ndarray, campaign: dict[int, float], ref_depth: float, weeks: int = 1) -> dict:
    """``base_log_mu`` and ``beta`` are (S, N); ``gamma`` holds (S, N, N) matrices per channel."""
    n = base_log_mu.shape[1]
    promoted = np.array(sorted(campaign), dtype=int)
    depth = np.zeros(n)
    depth[promoted] = [campaign[i] for i in promoted]
    promo = depth[promoted] / ref_depth
    effect = {k: gamma[k][:, :, promoted] @ promo for k in ("sub", "comp", "lowrank")}
    y0 = np.exp(base_log_mu)
    y1 = np.exp(base_log_mu + beta * np.log1p(-depth) + effect["sub"] + effect["comp"] + effect["lowrank"])

    others = np.setdiff1d(np.arange(n), promoted)
    margin_reg = price_reg - cost
    price_promo = price_reg * (1 - depth)
    mean = log_mean(y1, y0)
    units = {name: mean[:, others] * effect[key][:, others]
             for name, key in (("cannibalization", "sub"), ("halo", "comp"), ("spillover", "lowrank"))}
    money = {"incremental": ((y1 - y0) * (price_promo - cost))[:, promoted].sum(1),
             "subsidy": -(y0 * (price_reg - price_promo))[:, promoted].sum(1),
             **{name: u @ margin_reg[others] for name, u in units.items()}}
    money = {k: v * weeks for k, v in money.items()}
    return {"promoted": promoted, "y0": y0 * weeks, "y1": y1 * weeks,
            "components": money, "net": sum(money.values()),
            "units": {"promoted_lift": (y1 - y0)[:, promoted].sum(1) * weeks,
                      **{k: v.sum(1) * weeks for k, v in units.items()}},
            "promoted_base_units": y0[:, promoted].sum(1) * weeks}


def interval(x: np.ndarray) -> dict:
    lo, med, hi = np.percentile(x, [5, 50, 95])
    return {"mean": float(np.mean(x)), "median": float(med), "p05": float(lo), "p95": float(hi)}


def verdict(net: np.ndarray, tau_prob: float) -> tuple[float, str]:
    probability = float(np.mean(net > 0))
    return probability, "APPROVE" if probability >= tau_prob else "REJECT (CANNIBALIZATION TRAP)"


def summarise(result: dict, business: dict) -> dict:
    probability, decision = verdict(result["net"], business["tau_prob"])
    money = {k: interval(v) for k, v in result["components"].items()}
    own = money["incremental"]["mean"] + money["subsidy"]["mean"]
    driver = None
    if decision != "APPROVE":
        driver = "cannibalization" if -money["cannibalization"]["mean"] > max(-own, 0) else "discount subsidy"
    lift_pct = float(np.mean(result["units"]["promoted_lift"] / result["promoted_base_units"]))
    net = result["net"]
    return {"margin": money, "net_profit": interval(net),
            "units": {k: interval(v) for k, v in result["units"].items()},
            "promoted_lift_pct": lift_pct, "prob_positive": probability, "verdict": decision,
            "rejection_driver": driver,
            "score": float(net.mean() - business["risk_aversion"] * net.std()),
            "false_winner": bool(lift_pct >= business["false_winner_lift"] and net.mean() < 0)}
