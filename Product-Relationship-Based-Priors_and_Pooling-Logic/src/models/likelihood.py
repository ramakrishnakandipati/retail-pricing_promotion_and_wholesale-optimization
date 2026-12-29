r"""Log-log panel demand likelihood shared by both models, via sufficient statistics.

$$\log(Q_{ist}+1)\sim\mathcal N\big(\alpha_i+\gamma_s+\beta_i x_{ist}+\delta\hat v_{ist}+\tilde X_{ist}\theta,\ \sigma^2\big),
\qquad x_{ist}=\log P_{ist}-\log P^0_i$$

The mean is linear, $\mu=Zw$ with $w=(\alpha,\beta,\gamma,\delta,\theta)$, so

$$\log L=-\frac n2\log(2\pi\sigma^2)-\frac{y^\top y-2w^\top Z^\top y+w^\top Z^\top Z\,w}{2\sigma^2}$$

which is *exactly* the row-level Gaussian likelihood, at a cost independent of $n$.

| Symbol | Meaning |
|---|---|
| $y$ | $\log(Q+1)$ |
| $x_{ist}$ | log price relative to the SKU list price $P^0_i$ (centering improves mixing) |
| $\tilde X$ | controls centred at their training means |
| $\alpha_i,\beta_i$ | SKU intercept and own-price elasticity |
| $\gamma_s$ | store effect (sum-to-zero) |
| $\delta$ | control-function coefficient; $\theta$ control weights; $\sigma$ residual sd |
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import torch

from src.data.synthetic_retail_gen import CONTROL_NAMES
from src.models.endogeneity import residuals
from src.utils.config import out_dir

CHUNK = 50_000


def sufficient_stats(sku_pos, store, x, v, controls, y, n_sku: int, n_store: int, device) -> dict:
    """G = Z'Z, b = Z'y, yy = y'y on GPU in float64."""
    sku_pos = torch.as_tensor(sku_pos, device=device, dtype=torch.long)
    store = torch.as_tensor(store, device=device, dtype=torch.long)
    x, v, controls, y = (torch.as_tensor(np.asarray(a, np.float64), device=device) for a in (x, v, controls, y))
    k = controls.shape[1]
    p = 2 * n_sku + n_store + 1 + k
    gram = torch.zeros(p, p, device=device, dtype=torch.float64)
    cross = torch.zeros(p, device=device, dtype=torch.float64)
    for start in range(0, len(y), CHUNK):
        part = slice(start, start + CHUNK)
        m = len(y[part])
        z = torch.zeros(m, p, device=device, dtype=torch.float64)
        rows = torch.arange(m, device=device)
        z[rows, sku_pos[part]] = 1.0
        z[rows, n_sku + sku_pos[part]] = x[part]
        z[rows, 2 * n_sku + store[part]] = 1.0
        z[:, 2 * n_sku + n_store] = v[part]
        z[:, 2 * n_sku + n_store + 1:] = controls[part]
        gram += z.T @ z
        cross += z.T @ y[part]
    return {"G": gram.cpu().numpy(), "b": cross.cpu().numpy(), "yy": float((y @ y).item()), "n": int(len(y)),
            "n_sku": n_sku, "n_store": n_store, "n_control": k}


def load_training_stats(cfg: dict, device) -> dict:
    data, models = out_dir(cfg, "data"), out_dir(cfg, "models")
    train = pd.read_parquet(data / "panel_train.parquet")
    skus = pd.read_csv(data / "skus.csv")
    with open(models / "first_stage.pkl", "rb") as fh:
        stage = pickle.load(fh)
    idx = train.sku_idx.to_numpy()
    x = np.log(train.price.to_numpy()) - np.log(skus.base_price.to_numpy())[idx]
    controls = train[CONTROL_NAMES].to_numpy() - stage["control_mean"]
    return sufficient_stats(stage["warm_pos"][idx], train.store.to_numpy(), x, residuals(stage, train, device),
                            controls, np.log1p(train.units.to_numpy()), stage["n_sku"], stage["n_store"], device)


def gaussian_loglik(w, sigma, G, b, yy, n):
    """JAX expression of the log-likelihood above."""
    import jax.numpy as jnp

    sse = yy - 2.0 * jnp.dot(w, b) + jnp.dot(w, G @ w)
    return -0.5 * n * jnp.log(2.0 * jnp.pi * sigma**2) - 0.5 * sse / sigma**2


def nuisance_and_observe(stats: dict, beta) -> None:
    """Priors on everything except the elasticities, then the likelihood factor.

    Shared verbatim by Graph-CAR and the taxonomy baseline so that only p(beta) differs.
    """
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    mu_alpha = numpyro.sample("mu_alpha", dist.Normal(3.0, 2.0))
    sigma_alpha = numpyro.sample("sigma_alpha", dist.HalfNormal(1.5))
    alpha = numpyro.sample("alpha", dist.Normal(mu_alpha, sigma_alpha).expand([stats["n_sku"]]).to_event(1))
    gamma_raw = numpyro.sample("gamma_raw", dist.Normal(0.0, 0.5).expand([stats["n_store"]]).to_event(1))
    gamma = numpyro.deterministic("gamma", gamma_raw - gamma_raw.mean())
    delta = numpyro.sample("delta", dist.Normal(0.0, 2.0))
    theta = numpyro.sample("theta", dist.Normal(0.0, 0.5).expand([stats["n_control"]]).to_event(1))
    sigma = numpyro.sample("sigma", dist.HalfNormal(1.0))
    w = jnp.concatenate([alpha, beta, gamma, jnp.atleast_1d(delta), theta])
    numpyro.factor("loglik", gaussian_loglik(w, sigma, stats["G"], stats["b"], stats["yy"], stats["n"]))
