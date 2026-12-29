r"""Two-part hurdle model with threshold bunching (PyTorch).

Part 1, monotone network with shopper embedding $\eta_u$ over the no-offer floor $P^0$:

$$P(B_{u,t} \ge T_m) = 1 - (1 - P^0)\left(1 - \sigma\left(f_\theta(\hat B^0, \Delta B, r_{marg}, H_m, \eta_u)\right)\right)$$

$\sigma(f_\theta)$ is the chance the offer moves a shopper who would otherwise have fallen short.
Unit hurdles use $P^0 = 0$: a Poisson floor on small counts was too coarse and hid the offer effect.

Part 2, excess $E = B - T_m \ge 0$ as a HalfNormal spike plus a Gamma tail:

$$p(E) = \pi_{bunch}\,\mathrm{HalfNormal}(E;\sigma_0) + (1-\pi_{bunch})\,\mathrm{Gamma}(E;\alpha,\beta)$$

$f_\theta$ uses positive weights on the monotone inputs, so it cannot fall when ``r_marg`` rises or
rise when the distance or friction rises. Unit excess is dequantized with U(0,1) noise.
Parameter tables are in ``src/formulas.py``.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from src.features.offer_decomposer import MONO_DOWN, MONO_UP, N_FEATURES, complexity, hurdle_features
from src.models.baseline_estimator import load_residuals
from src.utils import load_config, out_dir, seed_everything, write_json
from src.utils.device import get_device
from src.utils.logger import get_logger

N_SEGMENTS = 4


class MonotoneNet(nn.Module):
    def __init__(self, n_mono: int, n_ctx: int, hidden: int):
        super().__init__()
        self.w = nn.ParameterList([nn.Parameter(torch.randn(i, o) * 0.5 - 2.0)
                                   for i, o in [(n_mono, hidden), (hidden, hidden), (hidden, 1)]])
        self.ctx = nn.ModuleList([nn.Linear(n_ctx, o) for o in (hidden, hidden, 1)])

    def forward(self, mono, ctx):
        h = torch.tanh(mono @ F.softplus(self.w[0]) + self.ctx[0](ctx))
        h = torch.tanh(h @ F.softplus(self.w[1]) + self.ctx[1](ctx))
        return (h @ F.softplus(self.w[2]) + self.ctx[2](ctx)).squeeze(-1)


class HurdleBunchingNet(nn.Module):
    def __init__(self, n_shoppers: int, hidden: int = 64):
        super().__init__()
        self.n_shoppers = n_shoppers
        self.shopper_eta = nn.Embedding(n_shoppers + 1, 1)   # last row: unknown shopper
        nn.init.zeros_(self.shopper_eta.weight)
        self.segment_eta = nn.Embedding(N_SEGMENTS, 1)
        nn.init.zeros_(self.segment_eta.weight)
        n_ctx = N_FEATURES - MONO_UP - MONO_DOWN + N_SEGMENTS
        self.qualify = MonotoneNet(MONO_UP + MONO_DOWN + 1, n_ctx, hidden)
        self.mdn = nn.Sequential(nn.Linear(N_FEATURES + N_SEGMENTS + 1, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 3))
        self.raw_sigma0 = nn.Parameter(torch.zeros(2))       # spend, units
        self.register_buffer("kappa", torch.zeros(2))       # where movers start, see mover_position

    def forward(self, features, segment, shopper, organic=None):
        segment, shopper = torch.broadcast_tensors(segment, shopper)
        segment = segment.expand(features.shape[:-1])
        shopper = shopper.expand(features.shape[:-1])
        known = (shopper < self.n_shoppers).unsqueeze(-1)
        eta = self.segment_eta(segment) + self.shopper_eta(shopper) * known
        seg = F.one_hot(segment, N_SEGMENTS).float()
        up = features[..., :MONO_UP]
        down = features[..., MONO_UP:MONO_UP + MONO_DOWN]
        ctx = torch.cat([features[..., MONO_UP + MONO_DOWN:], seg], -1)
        logit = self.qualify(torch.cat([up, -down, eta], -1), ctx)
        if organic is not None:     # the offer can only add to those who would clear the threshold anyway
            floor = organic * (features[..., MONO_UP + MONO_DOWN] < 0.5)     # spend hurdles only
            log_miss = torch.log1p(-floor.clamp(0.0, 0.999)) + F.logsigmoid(-logit)
            logit = torch.log(-torch.expm1(log_miss).clamp(max=-1e-7)) - log_miss
        pi_logit, raw_a, raw_b = self.mdn(torch.cat([features, seg, eta], -1)).unbind(-1)
        sigma0 = 0.5 + 1.5 * torch.sigmoid(self.raw_sigma0)
        is_units = features[..., MONO_UP + MONO_DOWN]
        return {"logit": logit, "pi_logit": pi_logit, "alpha": 1.0 + F.softplus(raw_a),
                "beta": F.softplus(raw_b - 1.0) + 1e-3, "sigma0": torch.where(is_units > 0.5, sigma0[1], sigma0[0])}


def excess_nll(out, excess):
    e = excess.clamp(min=1e-3)
    log_half = math.log(2.0) - 0.5 * math.log(2 * math.pi) - torch.log(out["sigma0"]) - 0.5 * (e / out["sigma0"])**2
    a, b = out["alpha"], out["beta"]
    log_gamma = a * torch.log(b) - torch.lgamma(a) + (a - 1) * torch.log(e) - b * e
    return -torch.logsumexp(torch.stack([F.logsigmoid(out["pi_logit"]) + log_half,
                                         F.logsigmoid(-out["pi_logit"]) + log_gamma]), 0)


def excess_mean(out, is_units):
    pi = torch.sigmoid(out["pi_logit"])
    mean = pi * out["sigma0"] * math.sqrt(2 / math.pi) + (1 - pi) * out["alpha"] / out["beta"]
    return torch.where(is_units > 0.5, (mean - 0.5).clamp(min=0.0), mean)


def excess_cdf(out, width):
    pi = torch.sigmoid(out["pi_logit"])
    half = torch.erf(width / (out["sigma0"] * math.sqrt(2)))
    return pi * half + (1 - pi) * torch.special.gammainc(out["alpha"], out["beta"] * width)


def tier_rows(cfg: dict, trips: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """One row per exposed trip and tier: the training unit of the hurdle model."""
    exposed = trips.offer_type != "control"
    frames = []
    for j in (1, 2, 3):
        mask = exposed & trips[f"T{j}"].notna()
        t = trips[mask]
        is_units = (t.offer_type == "units").to_numpy()
        frames.append(pd.DataFrame({
            "trip_id": t.trip_id.to_numpy(), "shopper_id": t.shopper_id.to_numpy(), "segment": t.segment.to_numpy(),
            "day": t.day.to_numpy(), "offer_type": t.offer_type.to_numpy(), "tier": j,
            "T": t[f"T{j}"].to_numpy(), "R": t[f"R{j}"].to_numpy(), "unit_price": t.unit_price.to_numpy(),
            "multi_category": t.multi_category.to_numpy(), "exact_sku": t.exact_sku.to_numpy(),
            "focal_category": t.focal_category.to_numpy(), "is_units": is_units.astype(float),
            "baseline": np.where(is_units, scores.b0_units[mask], scores.b0_spend[mask]),
            "y": t.y.to_numpy(), "y0_true": t.y0_true.to_numpy()}))
    rows = pd.concat(frames, ignore_index=True)
    H = complexity(rows.multi_category.to_numpy(copy=True), rows.exact_sku.to_numpy(copy=True),
                   np.where(rows.is_units > 0, rows["T"], 0).copy(), cfg["economics"]["friction_weights"])
    rows["H"] = H.numpy()
    rows["qualified"] = (rows.y >= rows["T"] - 1e-9).astype(float)
    return rows


def tensors(cfg: dict, rows: pd.DataFrame, residuals: dict, device) -> dict:
    col = lambda name: torch.as_tensor(rows[name].to_numpy(), dtype=torch.float32, device=device)
    features = hurdle_features(col("baseline"), col("T"), col("R"), col("H"), col("is_units"), col("unit_price"),
                               cfg["economics"]["epsilon"])
    organic = torch.zeros(len(rows), device=device)
    for kind, flag in (("spend", 0.0), ("units", 1.0)):
        mask = col("is_units") == flag
        organic[mask] = residuals[kind].organic(col("T")[mask], col("baseline")[mask])[0]
    return {"x": features, "organic": organic, "segment": torch.as_tensor(rows.segment.to_numpy(), device=device).long(),
            "shopper": torch.as_tensor(rows.shopper_id.to_numpy(), device=device).long(),
            "qualified": col("qualified"), "excess": col("y") - col("T"), "is_units": col("is_units")}


def mover_position(rows: pd.DataFrame, residuals: dict, device) -> list:
    r"""Fit $\kappa$: shoppers moved by an offer would have spent $a + \kappa (T - a)$, $a = E[Y \mid Y < T]$.

    Movers are not observed, but their total no-offer spend is: everyone below $T$ without the offer,
    minus those still below $T$ with it, $(1 - P_0)\,a - E[Y \cdot 1(Y < T)]$, over a mass $P(Y \ge T) - P_0$.
    """
    out = []
    first = rows[rows.tier == 1]
    for flag, name in ((0.0, "spend"), (1.0, "units")):
        r = first[first.is_units == flag]
        col = lambda c: torch.as_tensor(r[c].to_numpy(copy=True), dtype=torch.float32, device=device)
        T, y, qualified = col("T"), col("y"), col("qualified")
        organic, anchor = residuals[name].organic(T, col("baseline"))
        mass = qualified - organic
        start = (1 - organic) * anchor - (1 - qualified) * y
        kappa = (start - mass * anchor).sum() / (mass * (T - anchor)).sum().clamp(min=1e-9)
        out.append(float(kappa.clamp(0.0, 1.0)))
    return out


def fit(cfg: dict, fit_rows: pd.DataFrame, device, use_floor: bool = True, log=None):
    """Train a network on tier rows. ``use_floor=False`` is the pure-sigmoid form, kept for comparison."""
    d = tensors(cfg, fit_rows, load_residuals(cfg, device), device)
    d["excess"] = d["excess"] + d["is_units"] * torch.rand_like(d["excess"])   # dequantize unit counts
    hp = cfg["hurdle"]
    n_shoppers = cfg["data"]["n_shoppers"]
    model = HurdleBunchingNet(n_shoppers, hp["hidden"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, hp["epochs"])
    n, history = len(fit_rows), []
    for epoch in range(hp["epochs"]):
        order = torch.randperm(n, device=device)
        totals = torch.zeros(2, device=device)
        for start in range(0, n, hp["batch_size"]):
            idx = order[start:start + hp["batch_size"]]
            out = model(d["x"][idx], d["segment"][idx], d["shopper"][idx], d["organic"][idx] if use_floor else None)
            bce = F.binary_cross_entropy_with_logits(out["logit"], d["qualified"][idx])
            positive = d["qualified"][idx] > 0.5
            nll = (excess_nll(out, d["excess"][idx].clamp(min=0)) * positive).sum() / positive.sum().clamp(min=1)
            penalty = hp["embedding_l2"] * model.shopper_eta(d["shopper"][idx]).pow(2).mean()
            optimizer.zero_grad()
            (bce + 0.3 * nll + penalty).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            totals += torch.stack([bce.detach(), nll.detach()]) * len(idx)
        schedule.step()
        bce_mean, nll_mean = (totals / n).tolist()
        history.append({"epoch": epoch + 1, "bce": bce_mean, "excess_nll": nll_mean})
        if log:
            log.info("epoch %d/%d bce %.4f excess_nll %.4f", epoch + 1, hp["epochs"], bce_mean, nll_mean)
    return model, n, history


def train(cfg: dict) -> dict:
    log = get_logger("hurdle", cfg=cfg)
    seed_everything(cfg["seed"])
    device = get_device(cfg)
    data_dir = out_dir(cfg, "data")
    trips = pd.read_parquet(data_dir / "trips.parquet")
    scores = pd.read_parquet(data_dir / "baseline_scores.parquet")
    rows = tier_rows(cfg, trips, scores)
    fit_rows = rows[rows.day < cfg["data"]["holdout_start_day"]]
    model, n, history = fit(cfg, fit_rows, device, log=log)
    model.kappa.copy_(torch.tensor(mover_position(fit_rows, load_residuals(cfg, device), device)))
    torch.save({"state_dict": model.state_dict(), "n_shoppers": model.n_shoppers, "hidden": cfg["hurdle"]["hidden"]},
               out_dir(cfg, "models") / "hurdle_bunching.pt")
    sigma0 = (0.5 + 1.5 * torch.sigmoid(model.raw_sigma0)).tolist()
    report = {"device": device.type, "train_rows": n, "sigma0_spend": sigma0[0], "sigma0_units": sigma0[1],
              "kappa_spend": model.kappa[0].item(), "kappa_units": model.kappa[1].item(),
              "history": history}
    write_json(out_dir(cfg, "metrics") / "hurdle_training.json", report)
    return report


def load(cfg: dict, device) -> HurdleBunchingNet:
    blob = torch.load(out_dir(cfg, "models") / "hurdle_bunching.pt", map_location=device, weights_only=True)
    model = HurdleBunchingNet(blob["n_shoppers"], blob["hidden"]).to(device)
    model.load_state_dict(blob["state_dict"])
    return model.eval()


if __name__ == "__main__":
    train(load_config())
