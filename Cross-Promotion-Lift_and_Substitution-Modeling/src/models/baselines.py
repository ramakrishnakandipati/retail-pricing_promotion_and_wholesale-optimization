r"""Baselines fitted on the same training weeks.

1. Independent single-SKU Poisson GLM: $\log\mu_{it}=a_i+b_i\log(p_{it}/p^{reg}_i)+X_t c_i$ (no cross effects).
2. Unconstrained L2 ridge log-linear regression: $\log(y_{it}+1)=a_i+b_i\log p+X_t c_i+
\sum_{j\in\mathcal S_i\cup\mathcal C_i}g_{ij}Promo_{jt}$. Same graph support as the Bayesian model,
so the only structural difference is the absence of sign constraints (and of shrinkage hierarchy).
The penalty is chosen on the last 24 training weeks.
"""
from __future__ import annotations

import numpy as np
import torch

from src.models.common import load_graph, load_panel
from src.utils import get_logger, load_config, log_gpu, out_dir, torch_device


def _design(panel: dict, i: int, neighbors, device) -> torch.Tensor:
    t = len(panel["y"])
    cols = [np.ones((t, 1)), panel["log_price"][:, i:i + 1], panel["controls"], panel["promo"][:, neighbors]]
    return torch.tensor(np.hstack(cols), dtype=torch.float64, device=device)


def ridge_solve(x: torch.Tensor, y: torch.Tensor, lam: float) -> torch.Tensor:
    penalty = lam * torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
    penalty[0, 0] = 0.0
    return torch.linalg.solve(x.T @ x + penalty, x.T @ y)


def fit_ridge(panel: dict, neighbors: list, train: int, grid: list, device) -> tuple[np.ndarray, list, float]:
    n = panel["y"].shape[1]
    target = torch.log1p(torch.tensor(panel["y"], dtype=torch.float64, device=device))
    designs = [_design(panel, i, neighbors[i], device) for i in range(n)]
    split = train - 24
    errors = [sum(float(((d[split:train] @ ridge_solve(d[:split], target[:split, i], lam)
                          - target[split:train, i]) ** 2).sum()) for i, d in enumerate(designs)) for lam in grid]
    lam = grid[int(np.argmin(errors))]
    coefs = [ridge_solve(d[:train], target[:train, i], lam).cpu().numpy() for i, d in enumerate(designs)]
    gamma = np.zeros((n, n))
    base = 2 + panel["controls"].shape[1]
    for i, c in enumerate(coefs):
        gamma[i, neighbors[i]] = c[base:]
    fitted = np.stack([(d @ torch.tensor(coefs[i], device=device)).cpu().numpy() for i, d in enumerate(designs)], 1)
    return gamma, np.expm1(fitted).clip(min=0), lam


def fit_poisson(panel: dict, train: int, device) -> tuple[np.ndarray, np.ndarray]:
    """Newton (IRLS) iterations with a tiny ridge for numerical stability."""
    n = panel["y"].shape[1]
    y = torch.tensor(panel["y"], dtype=torch.float64, device=device)
    fitted, coefs = [], []
    for i in range(n):
        x = _design(panel, i, [], device)
        w = torch.zeros(x.shape[1], dtype=torch.float64, device=device)
        w[0] = torch.log(y[:train, i].mean())
        eye = 1e-6 * torch.eye(x.shape[1], dtype=torch.float64, device=device)
        for _ in range(50):
            mu = torch.exp(x[:train] @ w)
            step = torch.linalg.solve(x[:train].T @ (mu[:, None] * x[:train]) + eye, x[:train].T @ (y[:train, i] - mu))
            w = w + step
            if step.abs().max() < 1e-9:
                break
        coefs.append(w.cpu().numpy())
        fitted.append(torch.exp(x @ w).cpu().numpy())
    return np.stack(coefs), np.stack(fitted, 1)


def main() -> None:
    cfg = load_config()
    log = get_logger(cfg, "baselines")
    device = torch_device(cfg)
    data = out_dir(cfg, "data")
    panel, graph = load_panel(data, cfg["data"]["ref_depth"]), load_graph(data)
    train = cfg["data"]["train_weeks"]
    n = panel["y"].shape[1]
    sparse = graph["sub_adj"] | graph["comp_adj"]
    neighbors = [np.flatnonzero(sparse[i]).tolist() for i in range(n)]

    ridge_gamma, ridge_pred, lam = fit_ridge(panel, neighbors, train, cfg["model"]["ridge_grid"], device)
    poisson_coef, poisson_pred = fit_poisson(panel, train, device)
    np.savez_compressed(out_dir(cfg, "models") / "baselines.npz", ridge_gamma=ridge_gamma, ridge_pred=ridge_pred,
                        ridge_lambda=lam, poisson_coef=poisson_coef, poisson_pred=poisson_pred)
    log_gpu(cfg, "baselines")
    log.info("baselines trained on %s (ridge lambda=%s)", device, lam)


if __name__ == "__main__":
    main()
