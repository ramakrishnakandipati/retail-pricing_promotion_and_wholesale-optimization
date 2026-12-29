"""NUTS / SVI runners with telemetry, convergence diagnostics and artifact saving."""
from __future__ import annotations

import json
import pickle
import time

import numpy as np

from src.utils.config import out_dir
from src.utils.gpu_utils import audit
from src.utils.logging_utils import JsonlWriter, get_logger


def fit_svi(model, cfg: dict, name: str, telemetry: JsonlWriter, log):
    import jax
    import numpyro
    import optax
    from numpyro.infer import SVI, Trace_ELBO, init_to_value
    from numpyro.infer.autoguide import AutoNormal

    mcfg = cfg["model"]
    init = init_to_value(values={"mu_alpha": 3.0, "sigma_alpha": 0.5, "delta": 1.0, "sigma": 0.6,
                                 "mu0": -1.5, "rho": 0.5, "tau": 0.5})
    guide = AutoNormal(model, init_loc_fn=init, init_scale=0.02)
    schedule = optax.exponential_decay(mcfg["svi_lr"], mcfg["svi_steps"] // 4, 0.5)
    optimizer = numpyro.optim.optax_to_numpyro(optax.chain(optax.clip_by_global_norm(10.0), optax.adam(schedule)))
    svi = SVI(model, guide, optimizer, Trace_ELBO())
    state = svi.init(jax.random.PRNGKey(cfg["seed"]))

    @jax.jit
    def chunk(state):
        return jax.lax.scan(lambda s, _: svi.update(s), state, None, length=200)

    start = time.time()
    for done in range(200, mcfg["svi_steps"] + 1, 200):
        state, losses = chunk(state)
        telemetry.write(model=name, method="svi", step=done, elbo_loss=float(losses[-1]),
                        elapsed_s=round(time.time() - start, 2))
    params = svi.get_params(state)
    log.info("%s SVI: %d steps, final loss %.1f, %.1fs", name, mcfg["svi_steps"], float(losses[-1]),
             time.time() - start)
    return guide, params, time.time() - start


def fit_nuts(model, init_values: dict, cfg: dict, name: str, telemetry: JsonlWriter, log):
    import jax
    from numpyro.infer import MCMC, NUTS, init_to_value

    mcfg = cfg["model"]
    fields = ("diverging", "num_steps", "accept_prob", "adapt_state.step_size", "potential_energy")
    kernel = NUTS(model, target_accept_prob=mcfg["target_accept"], max_tree_depth=mcfg["max_tree_depth"],
                  init_strategy=init_to_value(values=init_values))
    mcmc = MCMC(kernel, num_warmup=mcfg["num_warmup"], num_samples=mcfg["num_samples"],
                num_chains=mcfg["num_chains"], chain_method="vectorized", progress_bar=False)
    start = time.time()

    def record(phase: str, extra: dict):
        steps = np.asarray(extra["num_steps"])
        for it in range(49, steps.shape[1], 50):
            telemetry.write(model=name, method="nuts", phase=phase, iteration=it + 1,
                            mean_leapfrog=float(steps[:, it].mean()),
                            accept_prob=float(np.asarray(extra["accept_prob"])[:, it].mean()),
                            step_size=float(np.asarray(extra["adapt_state.step_size"])[:, it].mean()),
                            potential_energy=float(np.asarray(extra["potential_energy"])[:, it].mean()),
                            divergences=int(np.asarray(extra["diverging"])[:, : it + 1].sum()))

    mcmc.warmup(jax.random.PRNGKey(cfg["seed"] + 1), collect_warmup=True, extra_fields=fields)
    record("warmup", mcmc.get_extra_fields(group_by_chain=True))
    log.info("%s NUTS warmup done in %.1fs", name, time.time() - start)
    mcmc.run(jax.random.PRNGKey(cfg["seed"] + 2), extra_fields=fields)
    extra = mcmc.get_extra_fields(group_by_chain=True)
    record("sampling", extra)
    elapsed = time.time() - start
    log.info("%s NUTS sampling done: total %.1fs, divergences=%d, mean leapfrog=%.0f", name, elapsed,
             int(np.asarray(extra["diverging"]).sum()), float(np.asarray(extra["num_steps"]).mean()))
    samples = {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=True).items()}
    return samples, np.asarray(extra["diverging"]), elapsed


def run_model(model, cfg: dict, name: str) -> None:
    """SVI, then NUTS initialised at the SVI median; save InferenceData, draws and diagnostics."""
    import arviz as az
    import jax

    log = get_logger(cfg, name)
    models, metrics = out_dir(cfg, "models"), out_dir(cfg, "metrics")
    telemetry = JsonlWriter(out_dir(cfg, "logs") / "training_telemetry.jsonl")

    guide, params, svi_time = fit_svi(model, cfg, name, telemetry, log)
    median = {k: v for k, v in guide.median(params).items()}
    svi_draws = guide.sample_posterior(jax.random.PRNGKey(cfg["seed"] + 3), params,
                                       sample_shape=(cfg["model"]["svi_samples"],))
    with open(models / f"{name}_svi.pkl", "wb") as fh:
        pickle.dump({"params": {k: np.asarray(v) for k, v in params.items()},
                     "median": {k: np.asarray(v) for k, v in median.items()}}, fh)

    samples, diverging, nuts_time = fit_nuts(model, median, cfg, name, telemetry, log)
    samples.pop("gamma_raw")
    idata = az.from_dict(posterior=samples, sample_stats={"diverging": diverging})
    idata.to_netcdf(str(models / f"{name}_idata.nc"), engine="h5netcdf")

    flat = {k: v.reshape((-1,) + v.shape[2:]).astype(np.float32) for k, v in samples.items()}
    np.savez_compressed(models / f"{name}_draws.npz", **flat)

    rhat, ess = az.rhat(idata), az.ess(idata)
    # store effects are deterministic but informative, so they are included
    worst_rhat = max(float(rhat[v].max()) for v in rhat.data_vars)
    min_ess = min(float(ess[v].min()) for v in ess.data_vars)
    svi_beta = np.asarray(svi_draws["beta"]) if "beta" in svi_draws else None
    diag = {"max_rhat": worst_rhat, "min_ess_bulk": min_ess, "divergences": int(diverging.sum()),
            "svi_seconds": round(svi_time, 2), "nuts_seconds": round(nuts_time, 2),
            "draws": int(flat["sigma"].shape[0]),
            "svi_vs_nuts_beta_mae": None if svi_beta is None else float(
                np.abs(svi_beta.mean(0) - flat["beta"].mean(0)).mean())}
    (metrics / f"convergence_{name}.json").write_text(json.dumps(diag, indent=2))
    audit(cfg, f"train_{name}")
    log.info("%s diagnostics: %s", name, diag)
