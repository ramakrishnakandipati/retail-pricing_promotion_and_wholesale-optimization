"""Model, solver and API tests. Run after the pipeline has produced outputs/."""
from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch

from src.api.app import create_app
from src.data.synthetic_generator import CHANNELS
from src.evaluation.flow import build_flows
from src.optimization import stackelberg_solver as st
from src.serving import Engine
from src.utils import load_config


@pytest.fixture(scope="module")
def engine() -> Engine:
    return Engine()


@pytest.fixture(scope="module")
def client(engine):
    return create_app(engine).test_client()


def one_dma(engine: Engine) -> np.ndarray:
    pairs = engine.pairs
    return pairs[(pairs.sku.isin(["SKU-001", "SKU-002"]))].pair_id.to_numpy()


def test_tensor_shapes_and_device(engine):
    batch = engine.batch(np.arange(5))
    tables = st.build_tables(batch, st.Constraints.from_config())
    cfg = load_config()["solver"]
    n_w, n_a = cfg["pw_grid_points"], cfg["allowance_grid_points"]
    assert tables.profit.shape == (5, n_w, n_a * n_a)
    assert tables.profit.device.type == engine.device.type
    assert engine.device.type == ("cuda" if torch.cuda.is_available() else "cpu")


def test_elasticity_is_negative(engine):
    assert (engine.params.eta < 0).all()
    assert (engine.params.delta > 0).all()


def test_retailer_best_response_is_optimal(engine):
    """U_r(p*) >= U_r(p) for every price on the grid."""
    batch = engine.batch()
    rng = np.random.default_rng(0)
    p_w = batch.p_list[:, None] * torch.tensor(rng.uniform(0.9, 1.1, (len(batch), 6)), dtype=torch.float32,
                                               device=batch.device)
    a_off, a_scan = 0.05 * p_w, 0.08 * p_w
    utility = st.retailer_utility(batch, p_w, a_off, a_scan)
    chosen = st.best_response(batch, p_w, a_off, a_scan)["p_r"]
    index = (batch.grid[:, None, :] - chosen[..., None]).abs().masked_fill(~batch.grid_mask[:, None, :], 1e9).argmin(2)
    at_choice = torch.gather(utility, 2, index[..., None])[..., 0]
    assert torch.all(at_choice >= utility.max(dim=2).values - 1e-3)


def test_price_grid_endings(engine):
    batch = engine.batch(np.arange(20))
    cents = torch.round((batch.grid[batch.grid_mask] % 1) * 100).int()
    assert set(cents.unique().tolist()) <= {49, 79, 99}


def test_solver_matches_brute_force(engine):
    """Vectorised DMA parity search equals exhaustive enumeration on a tiny problem."""
    pairs = engine.pairs
    ids = pairs[(pairs.sku == "SKU-003") & (pairs.dma == "DMA-North")].pair_id.to_numpy()
    batch = engine.batch(ids)
    cons = st.Constraints.from_config(delta_max=0.3)
    cons.budget = None
    tables = st.build_tables(batch, cons)
    sol = st.solve_tables(batch, tables, cons)
    value = tables.profit.masked_fill(~tables.feasible, float("-inf")).max(dim=2).values.cpu().numpy()
    prices = tables.p_w[:, :, 0].cpu().numpy()
    best = -np.inf
    for combo in itertools.product(range(value.shape[1]), repeat=len(ids)):
        chosen = prices[np.arange(len(ids)), list(combo)]
        if chosen.max() - chosen.min() <= cons.delta_max + 1e-5:
            best = max(best, value[np.arange(len(ids)), list(combo)].sum())
    got = float(st.evaluate_terms(batch, cons, sol.p_w, sol.a_off, sol.a_scan)["wholesaler_profit"].sum())
    assert got == pytest.approx(best, rel=1e-4)


@pytest.mark.parametrize("delta_max", [0.0, 0.25])
def test_dma_parity_budget_and_margin_floor(engine, delta_max):
    ids = one_dma(engine)
    budget = 0.5 * engine.status_quo_spend(ids)
    result = engine.optimize(ids, delta_max=delta_max, budget=budget, include_naive=False)
    summary, plan = result["summary"], result["plan"]
    assert summary["max_dma_spread"] <= delta_max + 1e-3
    assert summary["trade_spend"] <= budget * (1 + 1e-4)
    assert plan.feasible.all()
    assert (plan.wholesaler_margin >= load_config()["constraints"]["m_w_min"] - 1e-4).all()


def test_zero_budget_gives_zero_spend(engine):
    result = engine.optimize(one_dma(engine), budget=0.0, include_naive=False)
    assert result["summary"]["trade_spend"] == pytest.approx(0.0, abs=1e-6)


def test_cpu_fallback(engine):
    cpu = Engine(torch.device("cpu"))
    a = cpu.predict("SKU-001", "ACC-02", 11.0, 0.0, 1.0)
    b = engine.predict("SKU-001", "ACC-02", 11.0, 0.0, 1.0)
    assert a["retail_price"] == b["retail_price"]


def test_flows_cover_each_channel(engine):
    """Two examples per channel, six stages each, chosen from model estimates."""
    result = build_flows(engine)
    flows = result["flows"]
    assert sorted(f["channel"] for f in flows) == sorted(list(CHANNELS) * 2)
    assert all([s["stage"] for s in f["stages"]] == [1, 2, 3, 4, 5, 6] for f in flows)
    assert {row[0].split()[0] for row in result["overall"]} == {"1", "2", "3", "4", "5", "6"}
    for f in flows:
        assert f["verdict"] == ("ADOPT" if f["predicted_change"] > 0 else "KEEP STATUS QUO")


def test_tabulated_demand_matches_parametric(engine):
    """A demand table built from the log-linear form must give the same solution."""
    ids, cons = one_dma(engine), st.Constraints.from_config()
    batch = engine.batch(ids)
    expected = st.solve(batch, cons)
    batch.table = st.demand(batch, batch.grid)
    got = st.solve(batch, cons)
    assert torch.allclose(got.p_w, expected.p_w) and torch.allclose(got.a_scan, expected.a_scan)


def test_health(client):
    body = client.get("/health")
    assert body.status_code == 200
    assert body.get_json()["gpu"]["cuda_available"] == torch.cuda.is_available()


@pytest.mark.parametrize("path,payload", [
    ("/api/v1/predict/demand-and-passthrough", {"sku": "SKU-001", "account": "ACC-02", "p_w": 11.0, "a_scan": 1.0}),
    ("/api/v1/optimize/bilevel", {"skus": ["SKU-001"], "m_w_min": 0.1, "delta_max": 0.2, "phi_div": 1.0}),
    ("/api/v1/simulate/trade-spend", {"skus": ["SKU-001"], "points": 5}),
])
def test_api_ok(client, path, payload):
    response = client.post(path, json=payload)
    assert response.status_code == 200, response.get_json()


@pytest.mark.parametrize("path,payload", [
    ("/api/v1/predict/demand-and-passthrough", {"sku": "SKU-999", "account": "ACC-02", "p_w": 11.0}),
    ("/api/v1/predict/demand-and-passthrough", {"sku": "SKU-001", "account": "ACC-02", "p_w": -1}),
    ("/api/v1/optimize/bilevel", {"skus": "SKU-001"}),
    ("/api/v1/simulate/trade-spend", {"points": 1000}),
])
def test_api_rejects_bad_input(client, path, payload):
    assert client.post(path, json=payload).status_code == 400


def test_swagger_lists_endpoints(client):
    assert client.get("/apidocs/").status_code == 200
    paths = client.get("/apispec_1.json").get_json()["paths"]
    assert {"/health", "/api/v1/optimize/bilevel", "/api/v1/predict/demand-and-passthrough",
            "/api/v1/simulate/trade-spend"} <= set(paths)
