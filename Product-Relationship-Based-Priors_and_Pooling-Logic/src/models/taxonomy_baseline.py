r"""Nested hierarchical baseline: Department -> Category -> Subcategory -> SKU.

$$m_d\sim\mathcal N(\mu_0,s_D^2),\quad m_c\sim\mathcal N(m_{d(c)},s_C^2),\quad
m_k\sim\mathcal N(m_{c(k)},s_S^2),\quad\beta_i\sim\mathcal N(m_{k(i)},s^2)$$

| Symbol | Meaning |
|---|---|
| $m_d,m_c,m_k$ | department, category, subcategory mean elasticity |
| $s_D,s_C,s_S,s$ | between-group and within-subcategory standard deviations |
| $\mu_0$ | global mean |

Likelihood, control function and nuisance priors are identical to Graph-CAR.
A cold SKU draws $\beta_u\sim\mathcal N(m_{k(u)},s^2)$.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import ensure_dirs, load_config, out_dir
from src.utils.gpu_utils import configure_env, require_jax_gpu, torch_device


def taxonomy_codes(skus: pd.DataFrame) -> dict:
    dept = pd.factorize(skus.department, sort=True)[0]
    cat = pd.factorize(skus.department + "/" + skus.category, sort=True)[0]
    sub = pd.factorize(skus.department + "/" + skus.category + "/" + skus.subcategory, sort=True)[0]
    cat_to_dept = pd.Series(dept).groupby(cat).first().to_numpy()
    sub_to_cat = pd.Series(cat).groupby(sub).first().to_numpy()
    return {"sku_sub": sub, "sub_to_cat": sub_to_cat, "cat_to_dept": cat_to_dept,
            "n_dept": int(dept.max()) + 1}


def make_model(stats: dict, codes: dict, warm: np.ndarray):
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    from src.models.likelihood import nuisance_and_observe

    stats = {**stats, "G": jnp.asarray(stats["G"]), "b": jnp.asarray(stats["b"])}
    sku_sub = jnp.asarray(codes["sku_sub"][warm])
    sub_to_cat, cat_to_dept = jnp.asarray(codes["sub_to_cat"]), jnp.asarray(codes["cat_to_dept"])

    def model():
        mu0 = numpyro.sample("mu0", dist.Normal(-1.5, 1.0))
        s_dept = numpyro.sample("s_dept", dist.HalfNormal(0.5))
        s_cat = numpyro.sample("s_cat", dist.HalfNormal(0.5))
        s_sub = numpyro.sample("s_sub", dist.HalfNormal(0.5))
        s_sku = numpyro.sample("s_sku", dist.HalfNormal(0.5))
        # group means are non-centred (they can collapse, giving a funnel); SKU betas are
        # centred because each is tightly identified by its own data
        z_dept = numpyro.sample("z_dept", dist.Normal(0.0, 1.0).expand([codes["n_dept"]]).to_event(1))
        z_cat = numpyro.sample("z_cat", dist.Normal(0.0, 1.0).expand([len(cat_to_dept)]).to_event(1))
        z_sub = numpyro.sample("z_sub", dist.Normal(0.0, 1.0).expand([len(sub_to_cat)]).to_event(1))
        m_dept = numpyro.deterministic("m_dept", mu0 + s_dept * z_dept)
        m_cat = numpyro.deterministic("m_cat", m_dept[cat_to_dept] + s_cat * z_cat)
        m_sub = numpyro.deterministic("m_sub", m_cat[sub_to_cat] + s_sub * z_sub)
        beta = numpyro.sample("beta", dist.Normal(m_sub[sku_sub], s_sku).to_event(1))
        nuisance_and_observe(stats, beta)

    return model


def cold_start_posterior_taxonomy(draws: dict, codes: dict, warm: np.ndarray, new: np.ndarray,
                                  seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(alpha, beta) draws for unseen SKUs from their subcategory."""
    rng = np.random.default_rng(seed)
    subs = codes["sku_sub"][new]
    beta = draws["m_sub"][:, subs] + draws["s_sku"][:, None] * rng.standard_normal((len(draws["s_sku"]), len(new)))
    alpha = np.empty_like(beta)
    for col, sub in enumerate(subs):
        members = draws["alpha"][:, codes["sku_sub"][warm] == sub]
        if members.shape[1] < 2:
            members = draws["alpha"]
        alpha[:, col] = members.mean(1) + members.std(1) * rng.standard_normal(len(members))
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
    skus = pd.read_csv(out_dir(cfg, "data") / "skus.csv")
    warm = np.flatnonzero(~skus.is_cold.to_numpy())
    run_model(make_model(stats, taxonomy_codes(skus), warm), cfg, "taxonomy")


if __name__ == "__main__":
    main()
