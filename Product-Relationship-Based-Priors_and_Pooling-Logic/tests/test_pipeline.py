"""Unit and integration tests. Artifact tests need the pipeline to have run first."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.gpu_utils import configure_env, torch_device  # noqa: E402

configure_env()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import torch  # noqa: E402

from src.graph.similarity_graph import attach, fuse, jaccard  # noqa: E402
from src.models.graph_car_model import cold_start_moments, symmetric_adjacency  # noqa: E402
from src.models.likelihood import gaussian_loglik, sufficient_stats  # noqa: E402
from src.models.price_optimizer import optimize_prices  # noqa: E402
from src.utils.config import load_config, out_dir  # noqa: E402

CFG = load_config()
GRAPH = out_dir(CFG, "graph")
needs_artifacts = pytest.mark.skipif(not (out_dir(CFG, "metrics") / "benchmark_summary.json").exists(),
                                     reason="run the pipeline first")


@needs_artifacts
def test_graph_is_sparse_symmetric_and_positive_definite():
    w = sp.load_npz(GRAPH / "W_warm.npz")
    assert abs(w - w.T).max() < 1e-7
    assert np.abs(w.diagonal()).max() == 0 and w.data.min() >= 0
    assert np.diff(w.indptr).min() >= CFG["graph"]["k_min"]
    assert w.nnz / np.prod(w.shape) < 0.25
    a = symmetric_adjacency(w).toarray()
    precision = np.diag(a.sum(1)) - 0.99 * a
    assert np.linalg.eigvalsh(precision).min() > 0


def test_fusion_renormalises_over_active_modalities():
    mods = {m: torch.ones(2, 3) * v for m, v in (("emb", 1.0), ("pmi", 0.0), ("attr", 0.5))}
    on = torch.tensor([True, True])
    active = {"emb": on, "attr": on, "pmi": torch.tensor([True, False])}
    alpha = {"emb": 0.4, "pmi": 0.35, "attr": 0.25}
    w = fuse(mods, active, alpha)
    assert w[0, 0].item() == pytest.approx(0.4 + 0.25 * 0.5)
    assert w[1, 0].item() == pytest.approx((0.4 + 0.25 * 0.5) / 0.65)


def test_jaccard_matches_set_definition():
    a = torch.tensor([[1.0, 1, 0, 0]])
    b = torch.tensor([[1.0, 0, 1, 0]])
    assert jaccard(a, b).item() == pytest.approx(1 / 3)


def test_cold_attach_has_floor_and_no_basket_signal():
    torch.manual_seed(0)
    emb = torch.nn.functional.normalize(torch.randn(30, 8), dim=1)
    attrs = (torch.rand(30, 10) > 0.6).float()
    w, mods = attach(emb[:2], attrs[:2], emb[2:], attrs[2:],
                     {"top_k": 5, "attr_top_k": 5, "k_min": 3, "alpha": {"emb": 0.4, "pmi": 0.35, "attr": 0.25}})
    assert (w > 0).sum(1).min().item() >= 3
    assert mods["pmi"].abs().sum().item() == 0


def test_car_log_prob_matches_dense_mvn():
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    numpyro.enable_x64()
    rng = np.random.default_rng(0)
    a = np.triu(rng.random((12, 12)) * (rng.random((12, 12)) < 0.5), 1)
    a[np.arange(11), np.arange(1, 12)] += 0.1
    a = a + a.T
    rho, tau, mu = 0.8, 0.4, -1.5
    car = dist.CAR(mu * jnp.ones(12), correlation=rho, conditional_precision=1 / tau**2,
                   adj_matrix=symmetric_adjacency(a), is_sparse=True)
    dense = dist.MultivariateNormal(mu * jnp.ones(12),
                                    precision_matrix=jnp.asarray((np.diag(a.sum(1)) - rho * a) / tau**2))
    value = jnp.asarray(rng.normal(mu, 0.5, 12))
    assert float(car.log_prob(value)) == pytest.approx(float(dense.log_prob(value)), rel=1e-6)


def test_sufficient_statistics_equal_row_level_likelihood():
    import numpyro

    numpyro.enable_x64()
    rng = np.random.default_rng(1)
    n, n_sku, n_store, k = 500, 5, 3, 2
    sku, store = rng.integers(n_sku, size=n), rng.integers(n_store, size=n)
    x, v, controls, y = rng.normal(size=n), rng.normal(size=n), rng.normal(size=(n, k)), rng.normal(3, 1, n)
    stats = sufficient_stats(sku, store, x, v, controls, y, n_sku, n_store, torch_device())
    alpha, beta, gamma = rng.normal(size=n_sku), rng.normal(size=n_sku), rng.normal(size=n_store)
    delta, theta, sigma = 0.7, rng.normal(size=k), 0.9
    mu = alpha[sku] + beta[sku] * x + gamma[store] + delta * v + controls @ theta
    direct = np.sum(-0.5 * np.log(2 * np.pi * sigma**2) - 0.5 * ((y - mu) / sigma) ** 2)
    w = np.concatenate([alpha, beta, gamma, [delta], theta])
    fast = gaussian_loglik(w, sigma, stats["G"], stats["b"], stats["yy"], stats["n"])
    assert float(fast) == pytest.approx(float(direct), rel=1e-9)


def test_cold_start_moments_by_hand():
    mean, sd = cold_start_moments(np.array([-2.0]), np.array([0.5]), np.array([0.6]),
                                  np.array([[-1.0, -3.0]]), np.array([[3.0, 1.0]]))
    assert mean[0, 0] == pytest.approx(-2.0 + 0.5 * (0.75 * 1.0 + 0.25 * -1.0))
    assert sd[0, 0] == pytest.approx(0.6 / 2.0)


def test_optimizer_respects_constraints_and_finds_analytic_optimum():
    draws = 4
    kwargs = dict(gamma=np.zeros((draws, 1)), sigma2=np.zeros(draws), shift=np.zeros(draws), grid=401,
                  device=torch_device(), ref_price=[4.0, 4.0], current_price=[4.0, 4.0])
    res = optimize_prices(np.full((draws, 2), 9.0), np.full((draws, 2), -3.0), cost=[2.8, 3.9], band=0.2,
                          min_margin=0.2, **kwargs)
    # constant-elasticity optimum c*b/(b+1) = 4.2 (the -1 offset is negligible at this volume)
    assert res["p_star"][0] == pytest.approx(4.2, abs=0.02)
    assert res["feasible"].tolist() == [True, False]
    assert res["p_star"][1] == pytest.approx(4.0)
    assert res["profit_star"][0] >= res["profit_current"][0]


# ---- end-to-end flow ------------------------------------------------------------------------
@needs_artifacts
def test_flow_examples_cover_every_stage_and_agree_with_saved_metrics():
    from src.flow import FlowBuilder, overall_metrics
    from src.serving import PricingEngine

    builder = FlowBuilder(PricingEngine(CFG))
    examples = builder.example_ids()
    assert [label.split()[0] for label, _ in examples] == ["Warm", "Warm", "Cold-start", "Cold-start"]
    saved = json.loads((out_dir(CFG, "metrics") / "optimization_results.json").read_text())["results"]["graph_car"]
    optimum = {r["sku_id"]: r["optimal_price"] for r in saved}
    for label, sku in examples:
        flow = builder.build(sku, label)
        assert [s["key"] for s in flow["stages"]] == ["data", "graph", "control", "elasticity", "forecast", "price"]
        assert flow["is_cold"] == label.startswith("Cold")
        assert float(flow["stages"][-1]["metrics"]["Optimal price"]) == pytest.approx(optimum[sku], abs=0.011)
    assert {r["Stage"][0] for r in overall_metrics(CFG)} >= set("1234567")


# ---- API ------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def client():
    from api.app import create_app

    return create_app(CFG).test_client()


@needs_artifacts
def test_health_and_swagger(client):
    body = client.get("/health").get_json()
    assert body["status"] == "ok" and all(body["artifacts"].values())
    spec = client.get("/apispec_1.json").get_json()
    assert {"/health", "/api/v1/predict/demand", "/api/v1/cold-start/infer", "/api/v1/optimize/price",
            "/api/v1/sku/{sku_id}/neighbors"} <= set(spec["paths"])
    assert client.get("/apidocs/").status_code == 200


@needs_artifacts
def test_neighbors(client):
    body = client.get("/api/v1/sku/SKU0000/neighbors?k=5").get_json()
    assert len(body["neighbors"]) == 5 and body["beta"]["mean"] < 0
    assert {"w_emb", "w_pmi", "w_attr"} <= set(body["neighbors"][0])
    assert client.get("/api/v1/sku/NOPE/neighbors").status_code == 404


@needs_artifacts
def test_demand_falls_with_price(client):
    def units(price):
        return client.post("/api/v1/predict/demand", json={"sku_id": "SKU0000", "store": 0, "price": price}).get_json()

    low, high = units(3.0), units(8.0)
    assert low["mean"] > high["mean"] and low["p10"] <= low["p50"] <= low["p90"]
    assert client.post("/api/v1/predict/demand", json={"sku_id": "SKU0000"}).status_code == 400
    bad = {"sku_id": "SKU0000", "store": 999, "price": 3.0}
    assert client.post("/api/v1/predict/demand", json=bad).status_code == 404


@needs_artifacts
def test_cold_start_and_optimize(client):
    payload = {"description": "Harbor coffee, regular pack. Ready in seconds for busy days.", "brand": "Harbor",
               "size": "regular", "price_tier": "mid", "dietary_tags": [], "price": 5.0, "cost": 3.0}
    body = client.post("/api/v1/cold-start/infer", json=payload).get_json()
    assert body["beta"]["sd"] > 0 and body["neighbors"] and "price_recommendation" in body
    assert 4.0 <= body["price_recommendation"]["optimal_price"] <= 6.0
    res = client.post("/api/v1/optimize/price", json={"sku_id": "SKU0000", "min_margin": 0.1}).get_json()
    assert res["current_price"] * 0.8 - 1e-6 <= res["optimal_price"] <= res["current_price"] * 1.2 + 1e-6
    assert client.post("/api/v1/optimize/price", json={"sku_id": "SKU0000", "price_band": 5}).status_code == 400
