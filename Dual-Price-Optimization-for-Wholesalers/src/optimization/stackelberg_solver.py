r"""GPU-vectorised bi-level Stackelberg solver.

Lower level (retailer account k, solved exactly on its price grid G_k)::

    p_r* = argmax_{p_r in G_k} [ (p_r - (p_w - a_off) + a_scan I(p_r <= p_promo)) D(p_r)
                                 - lambda_k (m(p_r) - m_bar_k)^2 ]

Upper level (wholesaler)::

    max sum_k (p_w - c_w - a_off - a_scan I(p_r* <= p_promo) - phi max(0, a_off - a_bar)) D(p_r*)

subject to the margin floor ``m_w_min``, the DMA parity band ``|p_w,k - p_w,j| <= delta_max`` for one
SKU, and the trade budget ``B_trade``. The margin floor is a mask; parity is solved exactly on the
grid by searching every price window of width ``delta_max``; the budget couples all pairs and is
handled by bisection on a Lagrange multiplier (feasible, but not proven globally optimal).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
import torch

from src.data.synthetic_generator import price_ladder
from src.utils import load_config


@dataclass
class Constraints:
    m_w_min: float
    delta_max: float
    phi_div: float
    a_off_bar_frac: float
    budget: float | None = None     # None = no trade budget

    @classmethod
    def from_config(cls, **overrides: float | None) -> "Constraints":
        cfg = load_config()["constraints"]
        base = cls(cfg["m_w_min"], cfg["delta_max"], cfg["phi_div"], cfg["a_off_bar_frac"])
        return replace(base, **{k: v for k, v in overrides.items() if v is not None})


@dataclass
class PairBatch:
    """Tensors describing N SKU-account pairs. ``grid`` is the (N, G) shelf price grid."""

    c_w: torch.Tensor
    p_list: torch.Tensor
    p_promo: torch.Tensor
    mu: torch.Tensor       # log demand intercept including the planning-week context effect
    eta: torch.Tensor
    delta: torch.Tensor
    m_bar: torch.Tensor
    lam: torch.Tensor
    grid: torch.Tensor
    grid_mask: torch.Tensor
    group: torch.Tensor    # SKU-DMA parity group index
    table: torch.Tensor | None = None   # optional (N, G) demand on the grid; replaces the log-linear form

    def __len__(self) -> int:
        return len(self.c_w)

    @property
    def device(self) -> torch.device:
        return self.c_w.device

    def slice(self, sl: slice) -> "PairBatch":
        values = (getattr(self, f) for f in self.__dataclass_fields__)
        return PairBatch(*(None if v is None else v[sl] for v in values))


def make_batch(pairs: pd.DataFrame, mu: np.ndarray, eta: np.ndarray, delta: np.ndarray,
               device: torch.device) -> PairBatch:
    """Build a batch. The shelf grid spans 0.65x to 1.6x each pair's reference price."""
    ladder = price_ladder()
    ref = pairs.p_ref.to_numpy(float)
    lo = np.searchsorted(ladder, 0.65 * ref)
    hi = np.searchsorted(ladder, 1.60 * ref)
    width = int((hi - lo).max())
    idx = lo[:, None] + np.arange(width)[None, :]
    mask = idx < hi[:, None]
    grid = ladder[np.minimum(idx, len(ladder) - 1)]
    group = pairs.groupby(["sku_id", "dma_id"], sort=False).ngroup().to_numpy()

    def t(a: np.ndarray) -> torch.Tensor:
        return torch.tensor(np.asarray(a, dtype=np.float32), device=device)

    return PairBatch(t(pairs.c_w), t(pairs.p_list), t(pairs.p_promo), t(mu), t(eta), t(delta),
                     t(pairs.m_bar), t(pairs.lam), t(grid), torch.tensor(mask, device=device),
                     torch.tensor(group, device=device))


def demand(batch: PairBatch, price: torch.Tensor) -> torch.Tensor:
    """D(p_r) for price of shape (N, ...)."""
    if batch.table is not None:                        # tabulated demand: prices must lie on the grid
        idx = torch.searchsorted(batch.grid.contiguous(), price.reshape(len(batch), -1).contiguous())
        return torch.gather(batch.table, 1, idx.clamp(max=batch.grid.shape[1] - 1)).reshape(price.shape)
    shape = (len(batch),) + (1,) * (price.dim() - 1)
    promo = price <= batch.p_promo.view(shape) + 1e-4
    return torch.exp(batch.mu.view(shape) + batch.eta.view(shape) * torch.log(price)
                     + batch.delta.view(shape) * promo)


def retailer_utility(batch: PairBatch, p_w: torch.Tensor, a_off: torch.Tensor, a_scan: torch.Tensor) -> torch.Tensor:
    """Retailer objective on the whole price grid. Inputs (N, C); output (N, C, G)."""
    price = batch.grid[:, None, :]
    promo = price <= batch.p_promo[:, None, None] + 1e-4
    unit = price - (p_w - a_off)[..., None] + a_scan[..., None] * promo
    units = demand(batch, batch.grid)[:, None, :]
    penalty = batch.lam[:, None, None] * (unit / price - batch.m_bar[:, None, None]) ** 2
    utility = unit * units - penalty
    return utility.masked_fill(~batch.grid_mask[:, None, :], float("-inf"))


def best_response(batch: PairBatch, p_w: torch.Tensor, a_off: torch.Tensor, a_scan: torch.Tensor
                  ) -> dict[str, torch.Tensor]:
    """Retailer's optimal shelf price and resulting demand and margins for candidates (N, C)."""
    idx = retailer_utility(batch, p_w, a_off, a_scan).argmax(dim=2)
    p_r = torch.gather(batch.grid, 1, idx)
    return outcomes(batch, p_w, a_off, a_scan, p_r)


def outcomes(batch: PairBatch, p_w: torch.Tensor, a_off: torch.Tensor, a_scan: torch.Tensor,
             p_r: torch.Tensor) -> dict[str, torch.Tensor]:
    """Quantities implied by terms and a shelf price, all (N, C)."""
    triggered = p_r <= batch.p_promo[:, None] + 1e-4
    units = demand(batch, p_r)
    scan_paid = a_scan * triggered
    unit_r = p_r - (p_w - a_off) + scan_paid
    return {"p_r": p_r, "demand": units, "triggered": triggered, "scan_paid": scan_paid,
            "spend": (a_off + scan_paid) * units, "retailer_profit": unit_r * units,
            "retailer_margin": unit_r / p_r}


def wholesaler_terms(batch: PairBatch, cons: Constraints, p_w: torch.Tensor, a_off: torch.Tensor,
                     out: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    c = batch.c_w[:, None]
    a_bar = cons.a_off_bar_frac * batch.p_list[:, None]
    unit = p_w - c - a_off - out["scan_paid"]
    margin = unit / p_w
    penalty = cons.phi_div * torch.clamp(a_off - a_bar, min=0)
    return {"profit": (unit - penalty) * out["demand"], "margin": margin,
            "feasible": margin >= cons.m_w_min - 1e-6}


def candidate_grid(batch: PairBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, int, int]]:
    """3-D action tensor (p_w x a_off x a_scan) per pair, flattened to (N, C)."""
    cfg = load_config()["solver"]
    lo, hi = cfg["pw_grid_range"]
    n_w, n_a = cfg["pw_grid_points"], cfg["allowance_grid_points"]
    w = torch.linspace(lo, hi, n_w, device=batch.device)
    a = torch.linspace(0, cfg["allowance_max_frac"], n_a, device=batch.device)
    ww, off, scan = torch.meshgrid(w, a, a, indexing="ij")
    scale = batch.p_list[:, None]
    return scale * ww.reshape(1, -1), scale * off.reshape(1, -1), scale * scan.reshape(1, -1), (n_w, n_a, n_a)


@dataclass
class Tables:
    """Per-pair values of every candidate, laid out as (N, n_pw, n_allowance)."""

    p_w: torch.Tensor
    a_off: torch.Tensor
    a_scan: torch.Tensor
    profit: torch.Tensor
    spend: torch.Tensor
    feasible: torch.Tensor


@dataclass
class Solution:
    p_w: torch.Tensor
    a_off: torch.Tensor
    a_scan: torch.Tensor
    spend: float
    budget_multiplier: float
    budget_met: bool
    feasible: torch.Tensor = field(repr=False)     # False = no candidate met the margin floor


def _markup_price(batch: PairBatch, net_cost: torch.Tensor) -> torch.Tensor:
    """Nearest grid price to net cost marked up at the retailer's target margin, (N, C)."""
    target = net_cost / (1 - batch.m_bar[:, None])
    dist = (batch.grid[:, None, :] - target[..., None]).abs()
    idx = dist.masked_fill(~batch.grid_mask[:, None, :], float("inf")).argmin(dim=2)
    return torch.gather(batch.grid, 1, idx)


def build_tables(batch: PairBatch, cons: Constraints, naive: bool = False) -> Tables:
    """Evaluate every candidate tuple for every pair, in chunks that fit GPU memory.

    ``naive=True`` is the single-level benchmark: it assumes allowances and price are passed through
    one-for-one at the retailer's target markup, instead of solving the retailer's problem.
    """
    step = load_config()["solver"]["chunk_pairs"]
    parts: dict[str, list[torch.Tensor]] = {k: [] for k in Tables.__dataclass_fields__}
    with torch.no_grad():
        for start in range(0, len(batch), step):
            sub = batch.slice(slice(start, start + step))
            p_w, a_off, a_scan, shape = candidate_grid(sub)
            if naive:
                # an untriggered scan-back is never paid to the retailer, so it cannot be passed through
                funded = _markup_price(sub, p_w - a_off - a_scan)
                unfunded = _markup_price(sub, p_w - a_off)
                price = torch.where(funded <= sub.p_promo[:, None] + 1e-4, funded, unfunded)
                out = outcomes(sub, p_w, a_off, a_scan, price)
            else:
                out = best_response(sub, p_w, a_off, a_scan)
            value = wholesaler_terms(sub, cons, p_w, a_off, out)
            view = (len(sub), shape[0], shape[1] * shape[2])
            for key, tensor in (("p_w", p_w), ("a_off", a_off), ("a_scan", a_scan), ("profit", value["profit"]),
                                ("spend", out["spend"]), ("feasible", value["feasible"])):
                parts[key].append(tensor.reshape(view))
    return Tables(**{k: torch.cat(v) for k, v in parts.items()})


def _select(batch: PairBatch, tables: Tables, delta_max: float, mult: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Best (p_w index, allowance index) per pair for a budget multiplier, with DMA parity."""
    n, n_w, _ = tables.profit.shape
    score = (tables.profit - mult * tables.spend).masked_fill(~tables.feasible, float("-inf"))
    by_w, best_allow = score.max(dim=2)                                      # (N, n_w)
    prices = tables.p_w[:, :, 0]
    step = prices[:, 1] - prices[:, 0]
    widths = torch.clamp(torch.floor((delta_max + 1e-6) / step).long() + 1, 1, n_w)   # same within a SKU
    pos = torch.arange(n_w, device=batch.device)
    in_window = (pos[None, None, :] >= pos[None, :, None]) & (pos[None, None, :] < pos[None, :, None]
                                                             + widths[:, None, None])
    window_val, window_arg = by_w[:, None, :].expand(n, n_w, n_w).masked_fill(~in_window, float("-inf")).max(dim=2)
    # pick, for each SKU-DMA group, the window that maximises the group total
    n_groups = int(batch.group.max()) + 1
    finite = torch.where(torch.isfinite(window_val), window_val, torch.full_like(window_val, -1e12))
    total = torch.zeros(n_groups, n_w, device=batch.device).index_add_(0, batch.group, finite)
    start = total.argmax(dim=1)[batch.group]
    w_idx = window_arg[torch.arange(n, device=batch.device), start]
    a_idx = best_allow[torch.arange(n, device=batch.device), w_idx]
    return w_idx, a_idx


def solve_tables(batch: PairBatch, tables: Tables, cons: Constraints) -> Solution:
    """Apply DMA parity and the trade budget to the candidate tables."""
    n = len(batch)
    rows = torch.arange(n, device=batch.device)

    def evaluate(mult: float) -> tuple[torch.Tensor, torch.Tensor, float]:
        w_idx, a_idx = _select(batch, tables, cons.delta_max, mult)
        return w_idx, a_idx, float(tables.spend[rows, w_idx, a_idx].sum())

    with torch.no_grad():
        w_idx, a_idx, spend = evaluate(0.0)
        mult = 0.0
        if cons.budget is not None and spend > cons.budget:
            lo, hi = 0.0, 1.0
            while evaluate(hi)[2] > cons.budget and hi < 1e4:
                hi *= 4
            for _ in range(load_config()["solver"]["budget_bisection_iters"]):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if evaluate(mid)[2] > cons.budget else (lo, mid)
            mult = hi
            w_idx, a_idx, spend = evaluate(mult)
        feasible = tables.feasible[rows, w_idx, a_idx]
        return Solution(tables.p_w[rows, w_idx, a_idx], tables.a_off[rows, w_idx, a_idx],
                        tables.a_scan[rows, w_idx, a_idx], spend, mult,
                        cons.budget is None or spend <= cons.budget * (1 + 1e-6), feasible)


def solve(batch: PairBatch, cons: Constraints, naive: bool = False) -> Solution:
    return solve_tables(batch, build_tables(batch, cons, naive), cons)


def evaluate_terms(batch: PairBatch, cons: Constraints, p_w: torch.Tensor, a_off: torch.Tensor,
                   a_scan: torch.Tensor) -> dict[str, torch.Tensor]:
    """Score fixed terms (one per pair) with the exact retailer best response."""
    with torch.no_grad():
        pw, off, scan = p_w[:, None], a_off[:, None], a_scan[:, None]
        step = 256
        outs = [best_response(batch.slice(slice(i, i + step)), pw[i:i + step], off[i:i + step], scan[i:i + step])
                for i in range(0, len(batch), step)]
        out = {k: torch.cat([o[k] for o in outs]) for k in outs[0]}
        value = wholesaler_terms(batch, cons, pw, off, out)
        out.update(wholesaler_profit=value["profit"], wholesaler_margin=value["margin"], feasible=value["feasible"])
        return {k: v[:, 0] for k, v in out.items()}


def dma_spread(pairs: pd.DataFrame, p_w: np.ndarray) -> float:
    """Largest p_w difference inside any SKU-DMA group."""
    frame = pairs[["sku_id", "dma_id"]].assign(p_w=p_w)
    g = frame.groupby(["sku_id", "dma_id"]).p_w
    return float((g.max() - g.min()).max())
