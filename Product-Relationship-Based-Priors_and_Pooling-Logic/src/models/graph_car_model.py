r"""Graph-CAR Bayesian demand model (NumPyro, GPU) and cold-start posterior prediction.

$$\boldsymbol\beta\sim\mathcal N\big(\mu_0\mathbf 1,\ \tau^2(D-\rho W)^{-1}\big),\quad
\mu_0\sim\mathcal N(-1.5,1),\ \rho\sim U(0,0.99),\ \tau\sim\text{HalfNormal}(0.5)$$

$$\beta_u\mid\boldsymbol\beta_{warm}\sim\mathcal N\Big(\mu_0+\rho\sum_j\tilde W_{uj}(\beta_j-\mu_0),\ \tau^2/d_u\Big),
\qquad\tilde W_{uj}=W_{uj}/d_u,\ d_u=\sum_jW_{uj}$$

| Symbol | Meaning |
|---|---|
| $W$, $D=\mathrm{diag}(d_i)$ | warm similarity graph and weighted degrees |
| $\mu_0$ | catalogue-wide mean elasticity |
| $\rho$ | pooling strength; $\tau$ conditional dispersion |
| $\beta_u$ | elasticity of a SKU with no sales history |

A cold SKU also needs an intercept to be priced. It is not in the specification,
so we use $\alpha_u\sim\mathcal N(\sum_j\tilde W_{uj}\alpha_j,\ s_u^2)$ with
$s_u^2=\sum_j\tilde W_{uj}(\alpha_j-\bar\alpha_u)^2$ (spread among neighbours).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from src.utils.config import ensure_dirs, load_config, out_dir
from src.utils.gpu_utils import configure_env, require_jax_gpu, torch_device


def symmetric_adjacency(w) -> sp.csr_matrix:
    """CAR requires exact symmetry; float32 -> float64 round-off is removed here."""
    w = sp.csr_matrix(w, dtype=np.float64)
    return ((w + w.T) * 0.5).tocsr()


def make_model(stats: dict, adjacency: sp.csr_matrix):
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    from src.models.likelihood import nuisance_and_observe

    stats = {**stats, "G": jnp.asarray(stats["G"]), "b": jnp.asarray(stats["b"])}

    def model():
        mu0 = numpyro.sample("mu0", dist.Normal(-1.5, 1.0))
        rho = numpyro.sample("rho", dist.Uniform(0.0, 0.99))
        tau = numpyro.sample("tau", dist.HalfNormal(0.5))
        beta = numpyro.sample("beta", dist.CAR(mu0 * jnp.ones(stats["n_sku"]), correlation=rho,
                                               conditional_precision=1.0 / tau**2, adj_matrix=adjacency,
                                               is_sparse=True))
        nuisance_and_observe(stats, beta)

    return model


def cold_start_moments(mu0, rho, tau, beta_warm, w_new):
    """Mean and sd of the CAR conditional. Shapes: draws (S,), beta (S,N), w_new (M,N) -> (S,M)."""
    degree = w_new.sum(1)
    w_tilde = w_new / degree[:, None]
    mu0, rho, tau = mu0[:, None], rho[:, None], tau[:, None]
    mean = mu0 + rho * ((beta_warm - mu0) @ w_tilde.T)
    return mean, tau / np.sqrt(degree)[None, :]


def cold_start_posterior(draws: dict, w_new: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Posterior predictive (alpha, beta), each (S, M), for M unseen SKUs."""
    w_new = np.asarray(w_new, dtype=np.float64)
    rng = np.random.default_rng(seed)
    mean, sd = cold_start_moments(draws["mu0"], draws["rho"], draws["tau"], draws["beta"], w_new)
    beta = mean + sd * rng.standard_normal(mean.shape)
    w_tilde = w_new / w_new.sum(1, keepdims=True)
    a_mean = draws["alpha"] @ w_tilde.T
    a_var = np.clip((draws["alpha"] ** 2) @ w_tilde.T - a_mean**2, 0.0, None)
    alpha = a_mean + np.sqrt(a_var) * rng.standard_normal(a_mean.shape)
    return alpha.astype(np.float32), beta.astype(np.float32)


def main() -> None:
    configure_env()
    cfg = load_config()
    ensure_dirs(cfg)
    require_jax_gpu()
    import numpyro

    numpyro.enable_x64()
    from src.models.inference import run_model
    from src.models.likelihood import load_training_stats

    stats = load_training_stats(cfg, torch_device())
    adjacency = symmetric_adjacency(sp.load_npz(out_dir(cfg, "graph") / "W_warm.npz"))
    run_model(make_model(stats, adjacency), cfg, "graph_car")


if __name__ == "__main__":
    main()
