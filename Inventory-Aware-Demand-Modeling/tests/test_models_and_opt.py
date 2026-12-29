"""Math, optimizer, simulator and API tests."""
from __future__ import annotations

import os

import numpy as np
import pytest
import torch
import yaml
from scipy.special import logsumexp
from scipy.stats import nbinom, poisson

from src.data.synthetic_generator import build_world, simulate_regime
from src.models.censored_demand import (
    CensoredNegBinModel, CensoredPoissonModel, censored_negbin_nll, censored_poisson_nll,
    nb_log_survival, poisson_log_survival, train_model,
)
from src.optimization.lagrangian_pricer import solve_on_grid, solve_parametric
from src.utils.device import get_device, load_config, seed_everything

DEVICE = get_device()


def tensor(values, grad=False):
    return torch.tensor(values, dtype=torch.float64, device=DEVICE, requires_grad=grad)


# ------------------------------------------------------------------ likelihood
CASES = [(0, 3.0), (1, 0.4), (5, 4.2), (20, 3.0), (3, 25.0), (60, 55.0)]


def test_censored_poisson_nll_matches_discrete_summation():
    y, mu = map(list, zip(*CASES))
    got = censored_poisson_nll(tensor(y), tensor(mu), torch.ones(len(y), dtype=torch.bool, device=DEVICE))
    expected = [-np.log(poisson.pmf(np.arange(k, k + 2000), m).sum()) for k, m in CASES]
    np.testing.assert_allclose(got.cpu().numpy(), expected, rtol=1e-9, atol=1e-12)


def test_uncensored_rows_use_the_pmf():
    y, mu = [0.0, 4.0], [2.0, 3.0]
    got = censored_poisson_nll(tensor(y), tensor(mu), torch.zeros(2, dtype=torch.bool, device=DEVICE))
    np.testing.assert_allclose(got.cpu().numpy(), -poisson.logpmf(y, mu), rtol=1e-12)


def test_poisson_deep_tail_is_finite_with_finite_gradient():
    mu = tensor([0.5, 2.0], grad=True)
    value = poisson_log_survival(tensor([120.0, 400.0]), mu)
    value.sum().backward()
    # scipy's logsf underflows here, so sum the pmf in log space instead.
    expected = [logsumexp(poisson.logpmf(np.arange(k, k + 200), m)) for k, m in [(120, 0.5), (400, 2.0)]]
    np.testing.assert_allclose(value.detach().cpu().numpy(), expected, rtol=1e-10)
    assert torch.isfinite(mu.grad).all() and (mu.grad > 0).all()


def test_negbin_survival_matches_scipy():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 150, 300).astype(float)
    mu = np.exp(rng.uniform(-1, 4.5, 300))
    phi = np.exp(rng.uniform(-1, 4, 300))
    got = nb_log_survival(tensor(y), tensor(mu), tensor(phi)).cpu().numpy()
    expected = np.where(y > 0, nbinom.logsf(y - 1, phi, phi / (phi + mu)), 0.0)
    keep = np.isfinite(expected)
    np.testing.assert_allclose(got[keep], expected[keep], rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("y,mu,phi", [(1, 5.0, 2.0), (12, 8.0, 6.0), (40, 9.0, 3.0), (7, 30.0, 0.8)])
def test_negbin_gradients_match_finite_differences(y, mu, phi):
    mu_t, phi_t = tensor([mu], grad=True), tensor([phi], grad=True)
    censored_negbin_nll(tensor([float(y)]), mu_t, phi_t, torch.tensor([True], device=DEVICE)).sum().backward()

    def nll(m, f):
        return -nbinom.logsf(y - 1, f, f / (f + m))

    h = 1e-5
    assert mu_t.grad.item() == pytest.approx((nll(mu + h, phi) - nll(mu - h, phi)) / (2 * h), rel=1e-4)
    assert phi_t.grad.item() == pytest.approx((nll(mu, phi + h) - nll(mu, phi - h)) / (2 * h), rel=1e-4)


# ------------------------------------------------------------------ models
def _toy_data(beta_true: float, censor: bool, n: int = 6000, n_skus: int = 6):
    rng = np.random.default_rng(1)
    sku = rng.integers(0, n_skus, n)
    price = 5.0 * np.exp(rng.normal(0, 0.2, n))
    demand = rng.poisson(20.0 * (price / 5.0) ** beta_true)
    stock = rng.integers(10, 35, n) if censor else np.full(n, 10**6)
    sales = np.minimum(demand, stock)
    data = {
        "sku": torch.tensor(sku, device=DEVICE),
        "log_price": torch.tensor(np.log(price), dtype=torch.float32, device=DEVICE),
        "x": torch.zeros((n, 1), dtype=torch.float32, device=DEVICE),
        "y": tensor(sales),
        "s": torch.tensor(sales >= stock, device=DEVICE),
    }
    return data, np.full(n_skus, 5.0)


@pytest.mark.parametrize("cls", [CensoredPoissonModel, CensoredNegBinModel])
def test_learned_elasticity_is_strictly_negative_even_if_data_slopes_up(cls):
    seed_everything(0)
    cfg = load_config()
    cfg["training"].update(epochs=15, batch_size=1024)
    data, ref = _toy_data(beta_true=1.5, censor=False)
    model = cls(6, 1, ref)
    train_model(model, data, data, cfg, DEVICE)
    assert (model.elasticities() < 0).all()


def test_censored_likelihood_recovers_elasticity_better_than_ignoring_censoring():
    cfg = load_config()
    cfg["training"].update(epochs=40, batch_size=1024)
    data, ref = _toy_data(beta_true=-2.5, censor=True)
    error = {}
    for censoring in (True, False):
        seed_everything(0)
        model = CensoredPoissonModel(6, 1, ref, censoring=censoring)
        train_model(model, data, data, cfg, DEVICE)
        error[censoring] = np.abs(model.elasticities() + 2.5).mean()
    assert error[True] < 0.15 < error[False]


# ------------------------------------------------------------------ optimizer
def _problem(n=64, horizon=10):
    rng = np.random.default_rng(3)
    beta = rng.uniform(-3.5, -1.2, n)
    ref = rng.uniform(3, 9, n)
    log_scale = np.log(15) - beta[:, None] * np.log(ref)[:, None] + rng.normal(0, 0.2, (n, horizon))
    return log_scale, beta, 0.55 * ref, 0.75 * ref, 1.35 * ref


def test_shadow_price_is_monotone_as_inventory_falls():
    log_scale, beta, cost, low, high = _problem()
    levels = [600, 300, 200, 150, 100, 70, 40, 10]
    shadows = np.stack([solve_parametric(log_scale, beta, cost, i, low, high, device=DEVICE)
                        .shadow_price.cpu().numpy() for i in levels])
    assert (np.diff(shadows, axis=0) >= -1e-9).all()
    assert (shadows >= 0).all() and (shadows[-1] > 0).all() and (shadows[0] == 0).any()


def test_kkt_complementary_slackness_and_feasibility():
    log_scale, beta, cost, low, high = _problem()
    inventory = np.linspace(40, 500, len(beta))
    solution = solve_parametric(log_scale, beta, cost, inventory, low, high, device=DEVICE)
    total = solution.demand.sum(1).cpu().numpy()
    shadow = solution.shadow_price.cpu().numpy()
    feasible = ~solution.rationed.cpu().numpy()
    assert (total[feasible] <= inventory[feasible] * (1 + 1e-9)).all()
    np.testing.assert_allclose((shadow * (total - inventory))[feasible], 0.0, atol=1e-6)
    prices = solution.prices.cpu().numpy()
    assert (prices >= low[:, None] - 1e-9).all() and (prices <= high[:, None] + 1e-9).all()
    assert (solution.sales.sum(1).cpu().numpy() <= inventory + 1e-9).all()


def test_optimal_prices_beat_a_brute_force_grid():
    log_scale, beta, cost, low, high = _problem(n=8)
    best = solve_parametric(log_scale, beta, cost, 120.0, low, high, device=DEVICE)
    grid = np.linspace(low, high, 4001, axis=1)
    demand = np.exp(log_scale[:, :, None] + beta[:, None, None] * np.log(grid)[:, None, :])
    on_grid = solve_on_grid(grid, demand, cost, 120.0, device=DEVICE)
    np.testing.assert_allclose(best.shadow_price.cpu(), on_grid.shadow_price.cpu(), atol=0.02)
    for i in range(len(beta)):
        flat = demand[i].sum(0)
        value = ((grid[i] - cost[i]) * flat)[flat <= 120.0]
        if value.size:
            assert best.margin[i].item() >= value.max() * (1 - 1e-6)


def test_unreachable_inventory_is_flagged_rationed():
    log_scale, beta, cost, low, high = _problem(n=4)
    solution = solve_parametric(log_scale, beta, cost, 1.0, low, high, device=DEVICE)
    assert solution.rationed.all()
    np.testing.assert_allclose(solution.prices.cpu().numpy(), np.repeat(high[:, None], 10, 1), rtol=1e-8)
    np.testing.assert_allclose(solution.sales.sum(1).cpu().numpy(), 1.0)
    np.testing.assert_allclose(solution.shadow_price.cpu().numpy(), high - cost)


# ------------------------------------------------------------------ simulator, flows and API
@pytest.fixture(scope="module")
def small_run(tmp_path_factory):
    """Train a miniature pipeline into a temporary outputs/ directory."""
    from src.pipeline import train_and_evaluate

    root = tmp_path_factory.mktemp("iap")
    cfg = load_config()
    cfg["simulation"].update(n_skus=12, n_days=240, regimes=[0.25])
    cfg["training"].update(epochs=6, batch_size=512)
    cfg["xgboost"].update(n_estimators=40)
    cfg["optimization"].update(simulation_draws=20)
    path = root / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    previous = os.environ.get("IAP_OUTPUTS")
    os.environ["IAP_OUTPUTS"] = str(root / "outputs")
    try:
        train_and_evaluate.main(str(path))
        yield cfg, root / "outputs"
    finally:
        if previous is None:
            os.environ.pop("IAP_OUTPUTS")
        else:
            os.environ["IAP_OUTPUTS"] = previous


def test_simulator_respects_the_censoring_process():
    cfg = load_config()
    cfg["simulation"].update(n_skus=20, n_days=200)
    frame, rate = simulate_regime(build_world(cfg), cfg, 0.25)
    assert abs(rate - 0.25) < 0.02
    np.testing.assert_array_equal(frame["sales"], np.minimum(frame["demand_true"], frame["inv_start"]))
    np.testing.assert_array_equal(
        frame["stockout"] == 1, (frame["inv_end"] == 0) | (frame["sales"] >= frame["inv_start"]))


def test_pipeline_writes_every_artifact(small_run):
    _, outputs = small_run
    for relative in (
        "models/censored_negbin.pt", "models/naive_xgb.json", "models/serving.json",
        "metrics/benchmark_summary.json", "plots/demand_censorship_recovery.png",
        "plots/elasticity_recovery_comparison.png", "plots/shadow_price_efficient_frontier.png",
        "plots/margin_lift_by_oos_regime.png", "feature_visualizations/stockout_censorship_heatmap.png",
        "feature_visualizations/feature_importance_and_drivers.png",
    ):
        assert (outputs / relative).stat().st_size > 0, relative


def test_flows_cover_each_outcome_with_two_examples(small_run):
    from src.pipeline import flow

    result = flow.main(small_run[0])
    assert [(f["scenario"], f["number"]) for f in result["flows"]] == [
        (s, n) for s in ("ample", "scarce", "rationed") for n in (1, 2)]
    expected = {"ample": "unconstrained", "scarce": "scarce", "rationed": "rationed"}
    for item in result["flows"]:
        assert item["status"] == expected[item["scenario"]]
        assert [s["name"] for s in item["stages"]] == flow.STAGES and all(s["metrics"] for s in item["stages"])
        assert (item["shadow_price"] == 0) == (item["scenario"] == "ample")
    assert [s["name"] for s in result["overall"]] == flow.STAGES


@pytest.fixture(scope="module")
def client(small_run):
    from api.app import create_app

    return create_app(small_run[0]).test_client()


def test_health_endpoint(client):
    body = client.get("/health").get_json()
    assert body["status"] == "ok" and body["device"] == DEVICE.type and "censored_negbin" in body["models"]


def test_predict_demand_endpoint(client):
    response = client.post("/api/v1/predict-demand", json={
        "sku_id": "SKU0001", "prices": [3, 4, 5, 6], "promo": {"promo_depth": 0.2, "display": 1}})
    body = response.get_json()
    assert response.status_code == 200
    assert (np.diff(body["censored_negbin"]["demand"]) < 0).all()
    assert (np.diff(body["naive_xgb"]["demand"]) <= 1e-6).all()


def test_optimize_price_endpoint(client):
    scarce = client.post("/api/v1/optimize-price", json={"sku_id": "SKU0002", "inventory": 60, "horizon": 7}).get_json()
    ample = client.post("/api/v1/optimize-price", json={"sku_id": "SKU0002", "inventory": 1e6, "horizon": 7}).get_json()
    assert len(scarce["optimal"]["prices"]) == 7
    assert ample["shadow_price"] == 0 and ample["status"] == "unconstrained"
    assert scarce["shadow_price"] >= ample["shadow_price"]
    assert scarce["expected_margin_lift"] >= -1e-6


def test_metrics_endpoint_and_docs(client):
    assert "headline" in client.get("/api/v1/metrics").get_json()
    paths = client.get("/apispec_1.json").get_json()["paths"]
    assert {"/health", "/api/v1/predict-demand", "/api/v1/optimize-price", "/api/v1/metrics"} <= set(paths)


@pytest.mark.parametrize("path,payload,status", [
    ("/api/v1/predict-demand", {"sku_id": "SKU0001", "prices": [-1]}, 400),
    ("/api/v1/predict-demand", {"sku_id": "NOPE", "prices": [3]}, 404),
    ("/api/v1/predict-demand", {"sku_id": "SKU0001", "prices": [3], "promo": {"oops": 1}}, 400),
    ("/api/v1/optimize-price", {"sku_id": "SKU0001", "horizon": 5}, 400),
    ("/api/v1/optimize-price", {"sku_id": "SKU0001", "horizon": 0, "inventory": 5}, 400),
    ("/api/v1/optimize-price", {"sku_id": "SKU0001", "horizon": 5, "inventory": 5,
                                "price_min": 9, "price_max": 3}, 400),
    ("/api/v1/optimize-price", [1, 2], 400),
])
def test_api_rejects_bad_requests(client, path, payload, status):
    response = client.post(path, json=payload)
    assert response.status_code == status and response.get_json()["details"]
