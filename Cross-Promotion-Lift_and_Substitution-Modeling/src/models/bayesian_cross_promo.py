r"""Sign-constrained, graph-sparse, low-rank Negative Binomial demand model (NumPyro).

$$y_{it}\sim NB2(\mu_{it},\phi),\qquad
\log\mu_{it}=\alpha_i+\beta_i\log\tfrac{p_{it}}{p_i^{reg}}+\sum_{j\in\mathcal S_i}\gamma^{sub}_{ij}Promo_{jt}
+\sum_{k\in\mathcal C_i}\gamma^{comp}_{ik}Promo_{kt}
+\sum_j[(UV^T)\odot M_{outside}]_{ij}Promo_{jt}+X_t\theta$$

with $\gamma^{sub}\sim-HalfNormal(\sigma_s)$, $\gamma^{comp}\sim HalfNormal(\sigma_c)$,
$\beta_i\sim N(-1.5,0.8^2)$, $U,V\sim N(0,\sigma_r^2)$, $\phi\sim Exponential(1)$.

Inference: SVI (fast, mean-field) followed by multi-chain NUTS initialised at the SVI median.
"""
from __future__ import annotations

import argparse
import time

from src.utils import configure_env, get_logger, load_config, log_gpu, out_dir, torch_device, write_json

configure_env(load_config())

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.models.common import load_graph, load_panel  # noqa: E402


def demand_model(y, log_price, promo, controls, sub_edges, comp_edges, m_outside, rank, sigma_r):
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    n = y.shape[1]
    mu_alpha = numpyro.sample("mu_alpha", dist.Normal(4.0, 2.0))
    sigma_alpha = numpyro.sample("sigma_alpha", dist.HalfNormal(1.0))
    # centred parameterisation: every SKU has >100 observations, so alpha is data-dominated
    alpha = numpyro.sample("alpha", dist.Normal(mu_alpha, sigma_alpha).expand([n]).to_event(1))
    beta = numpyro.sample("beta", dist.Normal(-1.5, 0.8).expand([n]).to_event(1))
    theta = numpyro.sample("theta", dist.Normal(0.0, 0.5).expand([controls.shape[1]]).to_event(1))
    sigma_s = numpyro.sample("sigma_s", dist.HalfNormal(0.25))
    sigma_c = numpyro.sample("sigma_c", dist.HalfNormal(0.25))
    mag_sub = numpyro.sample("mag_sub", dist.HalfNormal(1.0).expand([len(sub_edges[0])]).to_event(1))
    mag_comp = numpyro.sample("mag_comp", dist.HalfNormal(1.0).expand([len(comp_edges[0])]).to_event(1))
    gamma_sub = numpyro.deterministic("gamma_sub", -sigma_s * mag_sub)
    gamma_comp = numpyro.deterministic("gamma_comp", sigma_c * mag_comp)
    u = numpyro.sample("U", dist.Normal(0.0, sigma_r).expand([n, rank]).to_event(2))
    v = numpyro.sample("V", dist.Normal(0.0, sigma_r).expand([n, rank]).to_event(2))
    phi = numpyro.sample("phi", dist.Exponential(1.0))

    gamma = (u @ v.T) * m_outside
    gamma = gamma.at[sub_edges[0], sub_edges[1]].add(gamma_sub)
    gamma = gamma.at[comp_edges[0], comp_edges[1]].add(gamma_comp)
    log_mu = alpha + beta * log_price + promo @ gamma.T + (controls @ theta)[:, None]
    numpyro.sample("y", dist.NegativeBinomial2(jnp.exp(log_mu), phi), obs=y)


def low_rank_warm_start(y, log_price, promo, controls, m_outside, rank, sigma_r, device):
    """SVD of the off-graph block of a GPU ridge fit, giving initial U and V."""
    import torch

    def tensor(a):
        return torch.tensor(np.asarray(a, np.float64), device=device)

    t, n = y.shape
    target = torch.log1p(tensor(y))
    shared = torch.cat([torch.ones(t, 1, dtype=torch.float64, device=device), tensor(controls), tensor(promo)], 1)
    lp = tensor(log_price)
    coef = torch.zeros(n, n, dtype=torch.float64, device=device)
    for i in range(n):
        x = torch.cat([lp[:, i:i + 1], shared], 1)
        x[:, x.shape[1] - n + i] = 0.0                     # own promo acts through price
        penalty = 3.0 * torch.eye(x.shape[1], dtype=torch.float64, device=device)
        coef[i] = torch.linalg.solve(x.T @ x + penalty, x.T @ target[:, i])[-n:]
    u, s, vt = torch.linalg.svd(coef * tensor(m_outside))
    root = s[:rank].sqrt()
    clip = 2.0 * sigma_r
    return ((u[:, :rank] * root).clamp(-clip, clip).cpu().numpy(),
            (vt[:rank].T * root).clamp(-clip, clip).cpu().numpy())


def model_data(cfg: dict) -> tuple[dict, dict]:
    import jax.numpy as jnp

    data = out_dir(cfg, "data")
    panel, graph = load_panel(data, cfg["data"]["ref_depth"]), load_graph(data)
    train = slice(0, cfg["data"]["train_weeks"])
    kwargs = {"y": jnp.asarray(panel["y"][train], jnp.float32),
              "log_price": jnp.asarray(panel["log_price"][train], jnp.float32),
              "promo": jnp.asarray(panel["promo"][train], jnp.float32),
              "controls": jnp.asarray(panel["controls"][train], jnp.float32),
              "sub_edges": graph["sub_edges"], "comp_edges": graph["comp_edges"],
              "m_outside": jnp.asarray(graph["m_outside"], jnp.float32),
              "rank": cfg["model"]["rank"], "sigma_r": cfg["model"]["sigma_r"]}
    return kwargs, panel


def fit_svi(kwargs: dict, init: dict, cfg: dict, log):
    import jax
    import numpyro
    import optax
    from numpyro.infer import SVI, Trace_ELBO, init_to_value
    from numpyro.infer.autoguide import AutoNormal

    mcfg = cfg["model"]
    guide = AutoNormal(demand_model, init_loc_fn=init_to_value(values=init), init_scale=0.02)
    schedule = optax.exponential_decay(mcfg["svi_lr"], max(mcfg["svi_steps"] // 4, 1), 0.5)
    optimizer = numpyro.optim.optax_to_numpyro(optax.chain(optax.clip_by_global_norm(10.0), optax.adam(schedule)))
    svi = SVI(demand_model, guide, optimizer, Trace_ELBO())
    state = svi.init(jax.random.PRNGKey(cfg["seed"]), **kwargs)

    @jax.jit
    def chunk(state):
        return jax.lax.scan(lambda s, _: svi.update(s, **kwargs), state, None, length=200)

    start, losses_log = time.time(), []
    for done in range(200, mcfg["svi_steps"] + 1, 200):
        state, losses = chunk(state)
        losses_log.append({"step": done, "elbo_loss": float(losses[-1])})
    params = svi.get_params(state)
    seconds = time.time() - start
    log.info("SVI: %d steps, final loss %.1f, %.1fs", mcfg["svi_steps"], losses_log[-1]["elbo_loss"], seconds)
    draws = guide.sample_posterior(jax.random.PRNGKey(cfg["seed"] + 1), params,
                                   sample_shape=(mcfg["svi_samples"],))
    return guide.median(params), draws, losses_log, seconds


def fit_nuts(kwargs: dict, init: dict, cfg: dict, log):
    import jax
    from numpyro.infer import MCMC, NUTS, init_to_value

    mcfg = cfg["model"]
    kernel = NUTS(demand_model, target_accept_prob=mcfg["target_accept"], max_tree_depth=mcfg["max_tree_depth"],
                  init_strategy=init_to_value(values=init))
    mcmc = MCMC(kernel, num_warmup=mcfg["num_warmup"], num_samples=mcfg["num_samples"],
                num_chains=mcfg["num_chains"], chain_method="vectorized", progress_bar=False)
    start = time.time()
    mcmc.run(jax.random.PRNGKey(cfg["seed"] + 2), extra_fields=("diverging", "num_steps"), **kwargs)
    samples = {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=True).items()}
    extra = mcmc.get_extra_fields(group_by_chain=True)
    seconds = time.time() - start
    divergences = int(np.asarray(extra["diverging"]).sum())
    log.info("NUTS: %.1fs, divergences=%d, mean leapfrog=%.0f", seconds, divergences,
             float(np.asarray(extra["num_steps"]).mean()))
    return samples, np.asarray(extra["diverging"]), seconds


KEEP = ["alpha", "beta", "theta", "gamma_sub", "gamma_comp", "sigma_s", "sigma_c", "phi", "U", "V",
        "mu_alpha", "sigma_alpha"]


def save_posterior(samples: dict, diverging, graph: dict, cfg: dict, method: str) -> dict:
    """Write InferenceData, thinned draws and a parameter summary (R-hat, ESS, mean, 90% HDI)."""
    import arviz as az

    models = out_dir(cfg, "models")
    posterior = {k: samples[k] for k in KEEP}
    # U and V are only identified through their product, so diagnostics use U V^T off-graph.
    low = np.einsum("cdim,cdjm->cdij", samples["U"], samples["V"])
    rows, cols = np.nonzero(graph["m_outside"])
    step = max(len(rows) // 300, 1)
    identified = {k: v for k, v in posterior.items() if k not in ("U", "V")}
    identified["lowrank_effect"] = low[:, :, rows[::step], cols[::step]]

    stats = None if diverging is None else {"diverging": diverging}
    az.from_dict(posterior=posterior, sample_stats=stats).to_netcdf(str(models / "posterior.nc"), engine="h5netcdf")

    idata = az.from_dict(posterior=identified)
    summary = az.summary(idata, hdi_prob=0.90, kind="all" if method == "nuts" else "stats")
    summary.to_csv(models / "posterior_summary.csv", index_label="parameter")

    flat = {k: v.reshape((-1,) + v.shape[2:]).astype(np.float32) for k, v in posterior.items()}
    total = len(flat["beta"])
    keep = np.linspace(0, total - 1, min(cfg["business"]["draws"], total)).astype(int)
    np.savez_compressed(models / "posterior_draws.npz", **{k: v[keep] for k, v in flat.items()})

    diag = {"method": method, "draws_total": total, "draws_saved": len(keep)}
    if method == "nuts":
        diag.update(max_rhat=float(summary.r_hat.max()), min_ess_bulk=float(summary.ess_bulk.min()),
                    share_rhat_below_1_01=float((summary.r_hat <= 1.01).mean()),
                    divergences=int(diverging.sum()))
    return diag


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["nuts", "svi"], default="nuts",
                        help="nuts (SVI warm start + HMC, default) or svi only")
    args = parser.parse_args(argv)
    cfg = load_config()
    log = get_logger(cfg, "bayes")
    log_gpu(cfg, "bayesian model start")
    kwargs, panel = model_data(cfg)
    graph = load_graph(out_dir(cfg, "data"))

    train = cfg["data"]["train_weeks"]
    u0, v0 = low_rank_warm_start(panel["y"][:train], panel["log_price"][:train], panel["promo"][:train],
                                 panel["controls"][:train], graph["m_outside"], cfg["model"]["rank"],
                                 cfg["model"]["sigma_r"], torch_device(cfg))
    init = {"U": u0, "V": v0, "mu_alpha": 4.3, "sigma_alpha": 0.5, "alpha": np.log(panel["y"][:train].mean(0)),
            "beta": np.full(u0.shape[0], -1.5), "sigma_s": 0.15, "sigma_c": 0.15, "phi": 10.0}

    median, svi_draws, losses, svi_seconds = fit_svi(kwargs, init, cfg, log)
    pd.DataFrame(losses).to_csv(out_dir(cfg, "logs") / "svi_loss.csv", index=False)
    if args.method == "nuts":
        start = {k: v for k, v in median.items() if k in init or k in ("theta", "mag_sub", "mag_comp")}
        samples, diverging, nuts_seconds = fit_nuts(kwargs, start, cfg, log)
    else:
        samples = {k: np.asarray(v)[None] for k, v in svi_draws.items()}
        diverging, nuts_seconds = None, 0.0
    diag = save_posterior(samples, diverging, graph, cfg, args.method)
    diag.update(svi_seconds=round(svi_seconds, 1), nuts_seconds=round(nuts_seconds, 1),
                svi_vs_final_beta_mae=float(np.abs(np.asarray(svi_draws["beta"]).mean(0)
                                                   - samples["beta"].mean((0, 1))).mean()))
    report = log_gpu(cfg, "bayesian model end")
    diag.update(jax_backend=report["jax_backend"], jax_peak_mb=report["jax_peak_mb"],
                device=report["torch_device"])
    write_json(out_dir(cfg, "metrics") / "convergence.json", diag)
    log.info("diagnostics: %s", diag)


if __name__ == "__main__":
    main()
