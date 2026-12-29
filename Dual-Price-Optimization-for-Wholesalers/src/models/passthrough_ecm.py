"""Hierarchical asymmetric error-correction pass-through model (one group per account-category).

``dp_r = alpha + tau+ dp_w+ + tau- dp_w- + gamma da_scan + theta (p_r[t-1] - beta p_w[t-1]) + e``

``theta`` is constrained to (-1, 0) and ``beta`` to be positive. Coefficients are sums of a global,
account, category and account-category term, with the finer terms shrunk.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from src.features.feature_engineering import load_features
from src.utils import load_config, out_dir, write_json
from src.utils.gpu_utils import get_device, set_seed
from src.utils.logger import get_logger

NAMES = ["alpha", "tau_up", "tau_down", "gamma", "theta", "beta"]


class HierarchicalECM(nn.Module):
    def __init__(self, n_accounts: int, n_categories: int) -> None:
        super().__init__()
        self.base = nn.Parameter(torch.tensor([0.0, 0.5, 0.5, 0.0, -1.5, 1.0]))
        self.account = nn.Parameter(torch.zeros(n_accounts, len(NAMES)))
        self.category = nn.Parameter(torch.zeros(n_categories, len(NAMES)))
        self.cell = nn.Parameter(torch.zeros(n_accounts, n_categories, len(NAMES)))

    def coefficients(self, acc: torch.Tensor, cat: torch.Tensor) -> torch.Tensor:
        raw = self.base + self.account[acc] + self.category[cat] + self.cell[acc, cat]
        return torch.cat([raw[:, :4], -torch.sigmoid(raw[:, 4:5]), F.softplus(raw[:, 5:6])], dim=1)

    def forward(self, acc: torch.Tensor, cat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """x columns: dp_w+, dp_w-, da_scan, p_r[t-1], p_w[t-1]."""
        a, tu, td, g, th, b = self.coefficients(acc, cat).unbind(1)
        return a + tu * x[:, 0] + td * x[:, 1] + g * x[:, 2] + th * (x[:, 3] - b * x[:, 4])


def fit_ecm(df: pd.DataFrame, device: torch.device) -> tuple[pd.DataFrame, dict[str, float]]:
    cfg = load_config()
    hp = cfg["ecm"]
    data = df.dropna(subset=["d_p_r", "p_r_lag"])
    train = data[data.week <= cfg["data"]["train_weeks"]]
    test = data[data.week > cfg["data"]["train_weeks"]]
    cols = ["d_pw_up", "d_pw_down", "d_a_scan", "p_r_lag", "p_w_lag"]

    def tensors(part: pd.DataFrame) -> tuple[torch.Tensor, ...]:
        return (torch.tensor(part.account_id.to_numpy(np.int64), device=device),
                torch.tensor(part.category_id.to_numpy(np.int64), device=device),
                torch.tensor(part[cols].to_numpy(np.float32), device=device),
                torch.tensor(part.d_p_r.to_numpy(np.float32), device=device))

    n_acc, n_cat = int(df.account_id.max()) + 1, int(df.category_id.max()) + 1
    model = HierarchicalECM(n_acc, n_cat).to(device)
    acc, cat, x, y = tensors(train)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, hp["epochs"])
    log = get_logger("ecm")
    for epoch in range(hp["epochs"]):
        opt.zero_grad(set_to_none=True)
        penalty = model.account.pow(2).mean() * 0.2 + model.category.pow(2).mean() + model.cell.pow(2).mean() * 4
        loss = F.mse_loss(model(acc, cat, x), y) + hp["shrinkage"] * penalty
        loss.backward()
        opt.step()
        sched.step()
        if epoch % 1000 == 0 or epoch == hp["epochs"] - 1:
            log.info("ECM epoch %d loss %.5f", epoch, loss.item())

    with torch.no_grad():
        t_acc, t_cat, t_x, t_y = tensors(test)
        err = model(t_acc, t_cat, t_x) - t_y
        metrics = {"rmse": float(err.pow(2).mean().sqrt()),
                   "r2": float(1 - err.pow(2).sum() / (t_y - t_y.mean()).pow(2).sum())}
        grid_a = torch.arange(n_acc, device=device).repeat_interleave(n_cat)
        grid_c = torch.arange(n_cat, device=device).repeat(n_acc)
        coef = model.coefficients(grid_a, grid_c).cpu().numpy()
    table = pd.DataFrame(coef, columns=NAMES)
    table.insert(0, "category_id", grid_c.cpu().numpy())
    table.insert(0, "account_id", grid_a.cpu().numpy())
    torch.save({"state_dict": model.state_dict()}, out_dir("models") / "passthrough_ecm.pt")
    return table, metrics


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    device = get_device()
    log = get_logger("ecm")
    df, pairs = load_features()
    table, metrics = fit_ecm(df, device)
    meta = pairs.drop_duplicates(["account_id", "category_id"])[
        ["account_id", "category_id", "account", "category", "channel", "true_tau_up", "true_tau_down", "true_theta"]]
    table = table.merge(meta, on=["account_id", "category_id"])
    table.to_csv(out_dir("models") / "ecm_coefficients.csv", index=False)
    by_channel = table.groupby("channel")[["tau_up", "tau_down", "true_tau_up", "true_tau_down", "theta",
                                           "true_theta", "beta"]].mean()
    report = {"device": str(device), "holdout": metrics,
              "tau_up_mae": float((table.tau_up - table.true_tau_up).abs().mean()),
              "tau_down_mae": float((table.tau_down - table.true_tau_down).abs().mean()),
              "by_channel": by_channel.round(4).to_dict(orient="index")}
    write_json(out_dir("metrics") / "ecm_metrics.json", report)
    log.info("ECM holdout %s\n%s", metrics, by_channel.round(3).to_string())


if __name__ == "__main__":
    main()
