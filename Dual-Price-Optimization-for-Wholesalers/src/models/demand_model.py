"""Consumer demand: hierarchical elasticity network and a GPU XGBoost baseline.

``log D = mu_k + eta_k log p_r + delta_k I(p_r <= p_promo) + w'x + g(x)``

``eta_k = -softplus(.) < 0`` and ``delta_k = softplus(.) > 0`` by construction. Each is a sum of
global, channel, account, SKU and pair terms (finer terms shrunk toward zero). The context network
``g`` never sees price, so demand is monotone decreasing in price.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from torch import nn
from torch.nn import functional as F

from src.data.synthetic_generator import CONTEXT
from src.features.feature_engineering import load_features
from src.utils import load_config, out_dir, write_json
from src.utils.gpu_utils import get_device, set_seed
from src.utils.logger import get_logger

XGB_FEATURES = ["log_price", "promo", *CONTEXT, "sku_id", "account_id", "channel_id", "dma_id", "category_id",
                "pair_log_price"]


class ElasticityNet(nn.Module):
    """Hierarchical log-linear demand with a price-free context network."""

    def __init__(self, sizes: dict[str, int]) -> None:
        super().__init__()
        self.levels = ("channel", "account", "sku", "pair")
        self.effects = nn.ModuleDict({lvl: nn.Embedding(sizes[lvl], 3) for lvl in self.levels})
        for emb in self.effects.values():
            nn.init.zeros_(emb.weight)
        self.base = nn.Parameter(torch.tensor([5.0, 2.0, -1.5]))   # mu, raw eta, raw delta
        self.w = nn.Linear(len(CONTEXT), 1, bias=False)
        self.context_net = nn.Sequential(nn.Linear(len(CONTEXT), 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.context_net[-1].weight)
        nn.init.zeros_(self.context_net[-1].bias)

    def coefficients(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(mu at the pair's mean log price, eta, delta) for id columns [channel, account, sku, pair]."""
        total = self.base + sum(self.effects[lvl](ids[:, i]) for i, lvl in enumerate(self.levels))
        return total[:, 0], -F.softplus(total[:, 1]), F.softplus(total[:, 2])

    def context_effect(self, x: torch.Tensor) -> torch.Tensor:
        return (self.w(x) + self.context_net(x)).squeeze(-1)

    def forward(self, ids: torch.Tensor, log_price_c: torch.Tensor, promo: torch.Tensor,
                x: torch.Tensor) -> torch.Tensor:
        mu, eta, delta = self.coefficients(ids)
        return mu + eta * log_price_c + delta * promo + self.context_effect(x)

    def shrinkage(self) -> torch.Tensor:
        weights = {"channel": 0.1, "account": 1.0, "sku": 1.0, "pair": 4.0}
        return sum(weights[l] * self.effects[l].weight.pow(2).sum() for l in self.levels)


def id_columns(df: pd.DataFrame) -> np.ndarray:
    return df[["channel_id", "account_id", "sku_id", "pair_id"]].to_numpy(np.int64)


def regression_metrics(actual: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = actual - pred
    return {"wape": float(np.abs(err).sum() / actual.sum()), "rmse": float(np.sqrt(np.mean(err ** 2))),
            "r2": float(1 - (err ** 2).sum() / ((actual - actual.mean()) ** 2).sum())}


def train_elasticity(df: pd.DataFrame, pairs: pd.DataFrame, device: torch.device
                     ) -> tuple[ElasticityNet, pd.DataFrame, dict[str, float]]:
    cfg = load_config()
    hp, train_weeks = cfg["demand_model"], cfg["data"]["train_weeks"]
    log = get_logger("demand")
    train, test = df[df.week <= train_weeks], df[df.week > train_weeks]
    centre = train.groupby("pair_id")["log_price"].mean().to_numpy()

    def tensors(part: pd.DataFrame) -> list[torch.Tensor]:
        arrays = [id_columns(part), part.log_price.to_numpy() - centre[part.pair_id.to_numpy()],
                  part.promo.to_numpy(), part[CONTEXT].to_numpy(), np.log1p(part.units.to_numpy())]
        return [torch.tensor(a, dtype=torch.long if i == 0 else torch.float32, device=device)
                for i, a in enumerate(arrays)]

    sizes = {"channel": int(pairs.channel_id.max()) + 1, "account": int(pairs.account_id.max()) + 1,
             "sku": int(pairs.sku_id.max()) + 1, "pair": len(pairs)}
    model = ElasticityNet(sizes).to(device)
    ids, lp, promo, x, y = tensors(train)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=0.0)
    opt.param_groups[0]["weight_decay"] = 0.0
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, hp["epochs"])
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    for epoch in range(hp["epochs"]):
        order = torch.randperm(len(y), device=device)
        total = 0.0
        for idx in order.split(hp["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=use_amp):
                pred = model(ids[idx], lp[idx], promo[idx], x[idx])
            decay = sum(p.pow(2).sum() for p in model.context_net.parameters())
            loss = F.mse_loss(pred.float(), y[idx]) + hp["shrinkage"] * model.shrinkage() + hp["weight_decay"] * decay
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(idx)
        sched.step()
        if epoch % 100 == 0 or epoch == hp["epochs"] - 1:
            log.info("ElasticityNet epoch %d loss %.5f", epoch, total / len(y))

    model.eval()
    with torch.no_grad():
        t_ids, t_lp, t_promo, t_x, _ = tensors(test)
        pred = torch.expm1(model(t_ids, t_lp, t_promo, t_x)).cpu().numpy()
        first = train.drop_duplicates("pair_id")
        mu_c, eta, delta = model.coefficients(torch.tensor(id_columns(first), device=device))
    params = pd.DataFrame({"pair_id": first.pair_id.to_numpy(), "eta": eta.cpu().numpy(),
                           "delta": delta.cpu().numpy()}).sort_values("pair_id").reset_index(drop=True)
    params["mu"] = mu_c.cpu().numpy() - params.eta.to_numpy() * centre
    return model, params, regression_metrics(test.units.to_numpy(float), pred)


def train_xgboost(df: pd.DataFrame, device: torch.device) -> tuple[xgb.XGBRegressor, dict[str, float]]:
    cfg = load_config()
    train_weeks = cfg["data"]["train_weeks"]
    df = df.copy()
    centre = df[df.week <= train_weeks].groupby("pair_id")["log_price"].mean()
    df["pair_log_price"] = df.pair_id.map(centre)
    train, test = df[df.week <= train_weeks], df[df.week > train_weeks]
    constraints = tuple({"log_price": -1, "promo": 1}.get(f, 0) for f in XGB_FEATURES)
    model = xgb.XGBRegressor(tree_method="hist", device="cuda" if device.type == "cuda" else "cpu",
                             monotone_constraints=constraints, random_state=cfg["seed"], **cfg["xgboost"])
    model.fit(train[XGB_FEATURES], np.log1p(train.units))
    pred = np.expm1(model.predict(test[XGB_FEATURES]))
    return model, regression_metrics(test.units.to_numpy(float), pred)


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    device = get_device()
    log = get_logger("demand")
    df, pairs = load_features()
    model, params, net_metrics = train_elasticity(df, pairs, device)
    booster, xgb_metrics = train_xgboost(df, device)

    folder = out_dir("models")
    torch.save({"state_dict": model.state_dict()}, folder / "elasticity_net.pt")
    booster.save_model(folder / "xgboost_demand.json")
    params.to_csv(folder / "demand_params.csv", index=False)

    true_eta, true_delta = pairs.true_eta.to_numpy(), pairs.true_delta.to_numpy()
    report: dict[str, Any] = {
        "device": str(device), "holdout_weeks": cfg["data"]["n_weeks"] - cfg["data"]["train_weeks"],
        "elasticity_net": net_metrics, "xgboost": xgb_metrics,
        "elasticity_recovery": {
            "eta_mae": float(np.abs(params.eta - true_eta).mean()),
            "eta_corr": float(np.corrcoef(params.eta, true_eta)[0, 1]),
            "eta_bias": float((params.eta - true_eta).mean()),
            "delta_mae": float(np.abs(params.delta - true_delta).mean()),
            "all_eta_negative": bool((params.eta < 0).all()),
        },
    }
    write_json(out_dir("metrics") / "demand_metrics.json", report)
    log.info("holdout ElasticityNet %s | XGBoost %s", net_metrics, xgb_metrics)
    log.info("elasticity recovery %s", report["elasticity_recovery"])


if __name__ == "__main__":
    main()
