r"""Right-censored Poisson and Negative Binomial demand models in PyTorch.

$$\mu_{i,t} = \exp(\alpha_i + \beta_i \ln p_{i,t} + \gamma^\top x_{i,t}), \qquad
\beta_i = -\mathrm{softplus}(\tilde\beta_i) < 0$$
$$\ln L = \sum_{s=0} \ln P(D = y) + \sum_{s=1} \ln P(D \ge y)$$
$$P_{Pois}(D \ge y) = \gamma(y, \mu) / \Gamma(y) = \mathrm{gammainc}(y, \mu), \qquad
P_{NB}(D \ge y) = I_{\mu/(\mu+\phi)}(y, \phi)$$

Glossary: alpha_i log-demand intercept (R), beta_i price elasticity (< 0),
gamma covariate effects (R^K), phi dispersion (> 0, Var = mu + mu^2/phi),
y observed units, s censoring flag, I_x regularized incomplete beta function.

Note: `gammaincc(y, mu)` is the *upper* regularized gamma and equals P(D < y);
the survival probability is the *lower* one, `gammainc(y, mu)`.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch import nn

from src.utils.device import autocast, grad_scaler

_TINY = 1e-300
_SERIES_SWITCH = 1e-20


# --------------------------------------------------------------------------
# Poisson
# --------------------------------------------------------------------------
def poisson_log_pmf(y: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    return y * torch.log(mu) - mu - torch.lgamma(y + 1.0)


def _poisson_log_tail_series(y: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """log P(D >= y) = log pmf(y) + log(1 + mu/(y+1) + mu^2/((y+1)(y+2)) + ...).

    Used only deep in the tail (mu << y), where the series converges fast and
    `gammainc` would underflow.
    """
    term = torch.ones_like(mu)
    total = torch.ones_like(mu)
    for m in range(1, 500):
        term = term * mu / (y + m)
        total = total + term
        if m % 10 == 0 and bool((term.detach() <= 1e-16 * total.detach()).all()):
            break
    return poisson_log_pmf(y, mu) + torch.log(total)


def poisson_log_survival(y: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """log P(D >= y) for D ~ Poisson(mu). Differentiable in mu; y = 0 gives 0."""
    y, mu = torch.broadcast_tensors(y.double(), mu.double())
    positive = y > 0
    safe_y = torch.where(positive, y, torch.ones_like(y))
    surv = torch.special.gammainc(safe_y, mu)
    deep = positive & (surv.detach() < _SERIES_SWITCH)
    out = torch.where(
        positive & ~deep,
        torch.log(torch.where(deep | ~positive, torch.ones_like(surv), surv).clamp_min(_TINY)),
        torch.zeros_like(surv),
    )
    if bool(deep.any()):
        out = out.index_put(deep.nonzero(as_tuple=True), _poisson_log_tail_series(y[deep], mu[deep]))
    return out


# --------------------------------------------------------------------------
# Negative binomial
# --------------------------------------------------------------------------
def nb_log_pmf(y: torch.Tensor, mu: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    return (
        torch.lgamma(y + phi) - torch.lgamma(phi) - torch.lgamma(y + 1.0)
        + phi * (torch.log(phi) - torch.log(phi + mu))
        + y * (torch.log(mu) - torch.log(phi + mu))
    )


def _beta_continued_fraction(a: torch.Tensor, b: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Vectorized modified Lentz evaluation of the incomplete beta continued fraction."""

    def guard(v: torch.Tensor) -> torch.Tensor:
        return torch.where(v.abs() < _TINY, torch.full_like(v, _TINY), v)

    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = torch.ones_like(x)
    d = 1.0 / guard(1.0 - qab * x / qap)
    h = d.clone()
    for m in range(1, 401):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 / guard(1.0 + aa * d)
        c = guard(1.0 + aa / c)
        h = h * d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 / guard(1.0 + aa * d)
        c = guard(1.0 + aa / c)
        delta = d * c
        h = h * delta
        if m % 5 == 0 and bool(((delta - 1.0).abs() < 1e-14).all()):
            break
    return h


def _log_betainc(a: torch.Tensor, b: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """log I_x(a, b) for a, b > 0 and 0 < x < 1 (float64, no autograd)."""
    swap = x >= (a + 1.0) / (a + b + 2.0)
    aa = torch.where(swap, b, a)
    bb = torch.where(swap, a, b)
    xx = torch.where(swap, 1.0 - x, x)
    log_front = (
        aa * torch.log(xx) + bb * torch.log1p(-xx)
        + torch.lgamma(aa + bb) - torch.lgamma(aa) - torch.lgamma(bb)
    )
    log_value = log_front + torch.log(_beta_continued_fraction(aa, bb, xx)) - torch.log(aa)
    complement = torch.log1p(-torch.exp(log_value).clamp(max=1.0 - 1e-16))
    return torch.where(swap, complement, log_value)


def _nb_log_survival_value(y: torch.Tensor, mu: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    positive = y > 0
    safe_y = torch.where(positive, y, torch.ones_like(y))
    x = (mu / (mu + phi)).clamp(1e-300, 1.0 - 1e-16)
    return torch.where(positive, _log_betainc(safe_y, phi, x), torch.zeros_like(x))


class _NBLogSurvival(torch.autograd.Function):
    """log P(D >= y) = log I_{mu/(mu+phi)}(y, phi) with a custom backward.

    d/dmu is analytic (beta density times dx/dmu). d/dphi has no closed form and
    uses a central difference of the float64 continued fraction.
    """

    @staticmethod
    def forward(ctx, y, mu, phi):
        value = _nb_log_survival_value(y, mu, phi)
        ctx.save_for_backward(y, mu, phi, value)
        return value

    @staticmethod
    def backward(ctx, grad_output):
        y, mu, phi, value = ctx.saved_tensors
        positive = y > 0
        safe_y = torch.where(positive, y, torch.ones_like(y))
        x = (mu / (mu + phi)).clamp(1e-300, 1.0 - 1e-16)
        log_density = (
            (safe_y - 1.0) * torch.log(x) + (phi - 1.0) * torch.log1p(-x)
            + torch.lgamma(safe_y + phi) - torch.lgamma(safe_y) - torch.lgamma(phi)
        )
        d_mu = torch.exp(log_density - value) * phi / (mu + phi) ** 2
        step = 1e-5 * phi
        d_phi = (_nb_log_survival_value(y, mu, phi + step) - _nb_log_survival_value(y, mu, phi - step)) / (2 * step)
        zero = torch.zeros_like(value)
        return (
            None,
            grad_output * torch.where(positive, d_mu, zero),
            grad_output * torch.where(positive, d_phi, zero),
        )


def nb_log_survival(y: torch.Tensor, mu: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """log P(D >= y) for D ~ NB(mu, phi), differentiable in mu and phi."""
    y, mu, phi = torch.broadcast_tensors(y.double(), mu.double(), phi.double())
    return _NBLogSurvival.apply(y.contiguous(), mu.contiguous(), phi.contiguous())


# --------------------------------------------------------------------------
# Losses
# --------------------------------------------------------------------------
def _censored_nll(y, censored, log_pmf, log_surv_fn) -> torch.Tensor:
    log_lik = torch.zeros_like(y)
    exact = ~censored
    log_lik = log_lik.index_put(exact.nonzero(as_tuple=True), log_pmf(exact))
    if bool(censored.any()):
        log_lik = log_lik.index_put(censored.nonzero(as_tuple=True), log_surv_fn(censored))
    return -log_lik


def censored_poisson_nll(y, mu, censored) -> torch.Tensor:
    """Per-row negative log likelihood of right-censored Poisson demand."""
    y, mu = y.double(), mu.double()
    censored = censored.bool()
    return _censored_nll(
        y, censored,
        lambda m: poisson_log_pmf(y[m], mu[m]),
        lambda m: poisson_log_survival(y[m], mu[m]),
    )


def censored_negbin_nll(y, mu, phi, censored) -> torch.Tensor:
    """Per-row negative log likelihood of right-censored Negative Binomial demand."""
    y, mu, phi = y.double(), mu.double(), phi.double()
    censored = censored.bool()
    return _censored_nll(
        y, censored,
        lambda m: nb_log_pmf(y[m], mu[m], phi),
        lambda m: nb_log_survival(y[m], mu[m], phi),
    )


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
class CensoredDemandModel(nn.Module):
    """Hierarchical log-linear demand with SKU intercepts and negative elasticities.

    The intercept is parameterized at each SKU's reference price
    (a_i = alpha_i + beta_i ln ref_i) so intercept and slope are nearly
    orthogonal; `alpha()` returns the textbook intercept.
    """

    family = "poisson"

    def __init__(self, n_skus: int, n_covariates: int, ref_price: np.ndarray, censoring: bool = True):
        super().__init__()
        self.censoring = censoring
        self.n_covariates = n_covariates
        self.register_buffer("log_ref", torch.log(torch.as_tensor(np.asarray(ref_price), dtype=torch.float32)))
        self.intercept = nn.Parameter(torch.full((n_skus,), math.log(10.0)))
        self.beta_raw = nn.Parameter(torch.full((n_skus,), 2.0))
        self.gamma = nn.Parameter(torch.zeros(n_covariates))

    def beta(self) -> torch.Tensor:
        return -nn.functional.softplus(self.beta_raw)

    def alpha(self) -> torch.Tensor:
        return self.intercept - self.beta() * self.log_ref

    def linear_predictor(self, sku: torch.Tensor, log_price: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        rel = log_price - self.log_ref[sku]
        return self.intercept[sku] + self.beta()[sku] * rel + x @ self.gamma

    def mean(self, sku, log_price, x) -> torch.Tensor:
        return torch.exp(self.linear_predictor(sku, log_price, x).double().clamp(-20.0, 12.0))

    def nll(self, y, mu, censored) -> torch.Tensor:
        if not self.censoring:
            censored = torch.zeros_like(censored, dtype=torch.bool)
        return censored_poisson_nll(y, mu, censored)

    def prior_penalty(self, prior_alpha_sd: float, prior_beta_sd: float) -> torch.Tensor:
        """Gaussian partial pooling of SKU effects towards their population mean."""
        beta = self.beta()
        return 0.5 * (
            ((self.intercept - self.intercept.mean()) / prior_alpha_sd).pow(2).sum()
            + ((beta - beta.mean()) / prior_beta_sd).pow(2).sum()
        )

    @torch.no_grad()
    def predict(self, sku_idx: np.ndarray, price: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Unconstrained expected demand for rows of (sku, price, covariates)."""
        device = self.log_ref.device
        sku = torch.as_tensor(np.asarray(sku_idx), dtype=torch.long, device=device)
        log_price = torch.log(torch.as_tensor(np.asarray(price), dtype=torch.float32, device=device))
        cov = torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
        return self.mean(sku, log_price, cov).cpu().numpy()

    def elasticities(self) -> np.ndarray:
        return self.beta().detach().cpu().numpy().astype(float)

    def weights(self) -> np.ndarray:
        return self.gamma.detach().cpu().numpy().astype(float)

    def save(self, path: Path) -> None:
        torch.save({
            "family": self.family,
            "censoring": self.censoring,
            "n_skus": int(self.intercept.numel()),
            "n_covariates": self.n_covariates,
            "state_dict": self.state_dict(),
        }, path)


class CensoredPoissonModel(CensoredDemandModel):
    family = "poisson"


class CensoredNegBinModel(CensoredDemandModel):
    family = "negbin"

    def __init__(self, n_skus: int, n_covariates: int, ref_price: np.ndarray, censoring: bool = True):
        super().__init__(n_skus, n_covariates, ref_price, censoring)
        self.log_phi = nn.Parameter(torch.tensor(math.log(3.0)))

    def phi(self) -> torch.Tensor:
        return torch.exp(self.log_phi.double().clamp(-3.0, 6.0))

    def nll(self, y, mu, censored) -> torch.Tensor:
        if not self.censoring:
            censored = torch.zeros_like(censored, dtype=torch.bool)
        return censored_negbin_nll(y, mu, self.phi(), censored)


def load_model(path: Path, device: torch.device) -> CensoredDemandModel:
    payload = torch.load(path, map_location=device, weights_only=True)
    cls = CensoredNegBinModel if payload["family"] == "negbin" else CensoredPoissonModel
    model = cls(payload["n_skus"], payload["n_covariates"], np.ones(payload["n_skus"]), payload["censoring"])
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval()


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def to_tensors(frame, covariates, device) -> Dict[str, torch.Tensor]:
    return {
        "sku": torch.tensor(frame["sku_idx"].to_numpy(), dtype=torch.long, device=device),
        "log_price": torch.tensor(np.log(frame["price"].to_numpy()), dtype=torch.float32, device=device),
        "x": torch.tensor(frame[list(covariates)].to_numpy(), dtype=torch.float32, device=device),
        "y": torch.tensor(frame["sales"].to_numpy(), dtype=torch.float64, device=device),
        "s": torch.tensor(frame["stockout"].to_numpy(), dtype=torch.bool, device=device),
    }


def train_model(
    model: CensoredDemandModel,
    train: Dict[str, torch.Tensor],
    val: Dict[str, torch.Tensor],
    cfg: Dict[str, Any],
    device: torch.device,
    logger=None,
    name: Optional[str] = None,
) -> Dict[str, list]:
    """Minibatch Adam on the (censored) likelihood with early stopping on validation NLL."""
    tc = cfg["training"]
    amp = cfg["device"]["amp"]
    model.to(device)
    n = train["y"].numel()
    optimizer = torch.optim.Adam(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, tc["epochs"], eta_min=tc["lr"] * 0.05)
    scaler = grad_scaler(device, amp)
    generator = torch.Generator(device="cpu").manual_seed(cfg["seed"])
    history = {"train_nll": [], "val_nll": []}
    best, best_state, stale = float("inf"), None, 0

    for epoch in range(tc["epochs"]):
        model.train()
        order = torch.randperm(n, generator=generator).to(device)
        running = 0.0
        for idx in order.split(tc["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            with autocast(device, amp):
                eta = model.linear_predictor(train["sku"][idx], train["log_price"][idx], train["x"][idx])
            # The likelihood (lgamma, incomplete gamma/beta) is evaluated in float64.
            mu = torch.exp(eta.double().clamp(-20.0, 12.0))
            nll = model.nll(train["y"][idx], mu, train["s"][idx]).sum()
            penalty = model.prior_penalty(tc["prior_alpha_sd"], tc["prior_beta_sd"])
            loss = nll / idx.numel() + penalty / n
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += float(nll.detach())
        scheduler.step()

        model.eval()
        with torch.no_grad():
            mu = model.mean(val["sku"], val["log_price"], val["x"])
            val_nll = float(model.nll(val["y"], mu, val["s"]).mean())
        history["train_nll"].append(running / n)
        history["val_nll"].append(val_nll)
        if val_nll < best - 1e-5:
            best, best_state, stale = val_nll, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
        if logger and (epoch % 10 == 0 or stale >= tc["patience"]):
            logger.info("%s epoch %d train_nll=%.4f val_nll=%.4f", name, epoch, running / n, val_nll)
        if stale >= tc["patience"]:
            break

    model.load_state_dict(best_state)
    model.eval()
    return history
