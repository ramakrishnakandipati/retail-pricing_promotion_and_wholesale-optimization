r"""Offer economics and the GPU counterfactual optimizer.

For a ladder of cumulative tiers, $q_m = P_m - P_{m+1}$ is the chance the highest tier reached is $m$
and $o_m$ the same quantity without the offer (from the baseline residuals). Then per exposed shopper

$$E[B - B^0] = \sum_m (q_m - o_m)(T_m + \bar E^{move}_m) - (P_1 - P^0_1)\left[a + \kappa (T_1 - a)\right], \quad a = E[Y \mid Y < T_1]$$

$$\Delta GM = E[B - B^0]\,\bar m_{cat} - \sum_m q_m R_m, \qquad
OSR = \frac{\sum_u \sum_m I(\hat B^0_u \ge T_m)\, q_{u,m} R_m}{\sum_u \sum_m q_{u,m} R_m}$$

| Symbol | Meaning |
|---|---|
| $P_1, P^0_1$ | chance of reaching the first tier with and without the offer |
| $\kappa \in [0, 1]$ | how close to the threshold moved shoppers already were, fitted on training outcomes |
| $\bar E^{move}_m$ | expected excess above $T_m$ of a shopper who had to stretch (baseline at most $0.8 T_m$), capped at the next threshold |
| $\bar m_{cat}$ | gross margin share; unit hurdles are converted to dollars with the unit price |

The optimizer maximizes $\Delta GM$ over thresholds and reward rates subject to $OSR \le \tau_{OSR}$.
"""
from __future__ import annotations

import itertools

import torch

from src.features.offer_decomposer import complexity, hurdle_features
from src.models.hurdle_bunching_net import excess_cdf, excess_mean

STRETCH_ANCHOR = 0.8   # baseline / threshold of a typical stretcher


@torch.no_grad()
def evaluate_ladder(cfg, model, residuals, population, T, R, H, is_units, unit_price, margin):
    """Evaluate ``c`` candidate ladders of ``m`` tiers on ``n`` shoppers.

    T, R (dollars) and H are (c, m); ``population`` holds baseline, segment and shopper tensors of length n.
    Returns a dict of (c, n, m) and (c, n) tensors.
    """
    baseline = population["baseline"][None, :, None]
    Tc, Rc, Hc = T[:, None, :], R[:, None, :], H[:, None, :]
    unit = torch.as_tensor(float(is_units), device=T.device)
    price = torch.as_tensor(float(unit_price), device=T.device)
    features = hurdle_features(baseline, Tc, Rc, Hc, unit, price, cfg["economics"]["epsilon"])
    organic, _ = residuals.organic(Tc.expand(features.shape[:-1]), baseline.expand(features.shape[:-1]))
    out = model(features, population["segment"][None, :, None], population["shopper"][None, :, None], organic)
    p = torch.cummin(torch.sigmoid(out["logit"]), dim=-1).values     # a higher tier is never easier
    p = torch.maximum(p, organic)                                    # an offer does not remove qualifiers
    following = lambda x: torch.cat([x[..., 1:], torch.zeros_like(x[..., :1])], -1)
    q, o = p - following(p), organic - following(organic)
    excess = excess_mean(out, unit.expand(p.shape))
    # shoppers who move because of the offer start below the threshold: take their excess, not the
    # excess of big spenders who clear it anyway
    mover = hurdle_features(torch.minimum(baseline, STRETCH_ANCHOR * Tc), Tc, Rc, Hc, unit, price,
                            cfg["economics"]["epsilon"])
    moved = excess_mean(model(mover, population["segment"][None, :, None], population["shopper"][None, :, None]),
                        unit.expand(p.shape))
    ceiling = torch.cat([T[:, 1:] - T[:, :-1], torch.full_like(T[:, :1], float("inf"))], 1)[:, None, :]
    excess = torch.minimum(excess, ceiling)
    moved = torch.minimum(moved, ceiling)
    _, anchor = residuals.organic(Tc[..., :1].expand(features.shape[0], features.shape[1], 1),
                                  baseline.expand(features.shape[0], features.shape[1], 1))
    start = anchor + model.kappa[int(is_units)] * (Tc[..., 0:1] - anchor).clamp(min=0.0)
    # qualifiers gained, minus the spend the same shoppers would have had without the offer
    lift = ((q - o) * (Tc + moved)).sum(-1) - ((p[..., :1] - organic[..., :1]) * start).squeeze(-1)
    reward = (q * Rc).sum(-1)
    window = torch.clamp(0.05 * Tc, min=1.0) if is_units else 0.05 * Tc
    qualified_out = {
        "p_qual": p, "p_organic": organic, "tier_share": q, "pi_bunch": torch.sigmoid(out["pi_logit"]),
        "excess": excess, "p_window": p * excess_cdf(out, window.expand(p.shape)),
        "incremental": lift, "reward": reward, "delta_gm": lift * price * margin - reward,
        "subsidized": (q * Rc * (baseline >= Tc)).sum(-1),
        "subsidized_probabilistic": (torch.minimum(o, q).clamp(min=0) * Rc).sum(-1)}
    return qualified_out


def summarize(result) -> dict:
    """Average over shoppers: one value per candidate."""
    reward = result["reward"].sum(1)
    return {"delta_gm": result["delta_gm"].mean(1), "reward": result["reward"].mean(1),
            "incremental": result["incremental"].mean(1),
            "redemption": result["tier_share"].sum(-1).mean(1),
            "osr": result["subsidized"].sum(1) / reward.clamp(min=1e-9),
            "osr_probabilistic": result["subsidized_probabilistic"].sum(1) / reward.clamp(min=1e-9)}


def friction(cfg, T, is_units, multi_category, exact_sku):
    units = T if is_units else torch.zeros_like(T)
    weights = cfg["economics"]["friction_weights"]
    return complexity(float(multi_category), float(exact_sku), units.cpu(), weights).to(T.device)


def _ladders(thresholds, rates, n_tiers):
    """All increasing ladders from the grids; rewards rise with thresholds."""
    t = torch.tensor(list(itertools.combinations(thresholds.tolist(), n_tiers)))
    r = torch.tensor(list(itertools.combinations_with_replacement(rates.tolist(), n_tiers)))
    return t.repeat_interleave(len(r), 0), r.repeat(len(t), 1)


def optimize(cfg, model, residuals, population, *, is_units=False, unit_price=1.0, margin=None, n_tiers=1,
             tau_osr=None, multi_category=False, exact_sku=False) -> dict:
    """Coarse grid then a local refinement around the best feasible ladder, batched on the GPU."""
    opt = cfg["optimizer"]
    margin = cfg["economics"]["margin"] if margin is None else margin
    tau = cfg["guardrails"]["tau_osr"] if tau_osr is None else tau_osr
    floor, cap = cfg["guardrails"]["min_reward_rate"], cfg["guardrails"]["max_reward_rate"]
    constraint = {"indicator": "osr", "probabilistic": "osr_probabilistic"}[cfg["guardrails"]["osr_constraint"]]
    device = population["baseline"].device
    median = float(population["baseline"].median())
    t_steps, r_steps = {1: (opt["threshold_steps"], opt["reward_steps"]), 2: (14, 8), 3: (10, 6)}[n_tiers]
    if is_units:
        thresholds = torch.arange(max(1, round(median)), max(1, round(median)) + max(10, n_tiers + 2)).float()
    else:
        thresholds = torch.linspace(*map(float, opt["threshold_range"]), t_steps)
    rates = torch.linspace(floor, cap, r_steps)

    def score(T, rate):
        T, rate = T.to(device), rate.to(device)
        R = T * rate * (unit_price if is_units else 1.0)
        H = friction(cfg, T, is_units, multi_category, exact_sku)
        parts = []
        for start in range(0, len(T), opt["chunk"]):
            s = slice(start, start + opt["chunk"])
            parts.append(summarize(evaluate_ladder(cfg, model, residuals, population, T[s], R[s], H[s],
                                                   is_units, unit_price, margin)))
        return T, rate, R, {k: torch.cat([p[k] for p in parts]) for k in parts[0]}

    def best_of(stats):
        feasible = (stats[constraint] <= tau) & (stats["redemption"] >= cfg["guardrails"]["min_redemption"])
        if not feasible.any():
            return None
        return int(torch.where(feasible, stats["delta_gm"], torch.full_like(stats["delta_gm"], -1e18)).argmax())

    T, rate, R, stats = score(*_ladders(thresholds, rates, n_tiers))
    pick = best_of(stats)
    frontier = [{"threshold": float(T[i, 0]), "top_threshold": float(T[i, -1]), "reward_rate": float(rate[i, 0]),
                 "osr": float(stats[constraint][i]), "redemption": float(stats["redemption"][i]), "delta_gm": float(stats["delta_gm"][i])} for i in range(len(T))]
    base = {"tau_osr": tau, "margin": margin, "n_tiers": n_tiers, "candidates": len(T),
            "population": len(population["baseline"]), "frontier": frontier}
    if pick is None:
        return {**base, "feasible": False, "recommendation": "no feasible offer under the OSR constraint",
                "best": None}

    if not is_units:   # refine: fine grid one coarse step around the winner
        step_t = float(thresholds[1] - thresholds[0])
        step_r = float(rates[1] - rates[0])
        axes = [torch.linspace(-1, 1, {1: 15, 2: 5, 3: 3}[n_tiers])] * n_tiers
        offsets = torch.cartesian_prod(*axes).reshape(-1, n_tiers)
        shifts = torch.linspace(-1, 1, 11)
        t_fine = (T[pick].cpu() + offsets * step_t).clamp(*map(float, opt["threshold_range"]))
        t_fine = t_fine.repeat_interleave(len(shifts), 0)
        r_fine = (rate[pick].cpu() + (shifts * step_r)[:, None]).clamp(floor, cap).repeat(len(offsets), 1)
        if n_tiers > 1:
            ok = (t_fine[:, 1:] > t_fine[:, :-1]).all(1)
            t_fine, r_fine = t_fine[ok], r_fine[ok]
        T2, rate2, R2, stats2 = score(t_fine, r_fine)
        second = best_of(stats2)
        if second is not None and stats2["delta_gm"][second] > stats["delta_gm"][pick]:
            T, rate, R, stats, pick = T2, rate2, R2, stats2, second

    best = {"tiers": [{"threshold": round(float(t), 2), "reward": round(float(r), 2), "reward_rate": round(float(k), 4)}
                      for t, r, k in zip(T[pick], R[pick], rate[pick])],
            **{k: float(v[pick]) for k, v in stats.items()}}
    advice = "launch" if best["delta_gm"] > 0 else "do not promote: every feasible offer loses margin"
    return {**base, "feasible": True, "recommendation": advice, "best": best}
