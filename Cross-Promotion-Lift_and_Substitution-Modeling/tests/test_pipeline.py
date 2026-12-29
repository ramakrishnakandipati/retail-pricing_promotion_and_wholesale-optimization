"""Unit and integration tests; they run against the artifacts produced by the pipeline."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from api import schemas  # noqa: E402
from api.app import create_app  # noqa: E402
from src.optimizer import COMPONENTS, simulate_campaign  # noqa: E402
from src.serving import PromoEngine  # noqa: E402
from src.utils import load_config, out_dir  # noqa: E402


@pytest.fixture(scope="module")
def engine():
    return PromoEngine(load_config())


@pytest.fixture(scope="module")
def client(engine):
    return create_app(engine.cfg).test_client()


def test_synthetic_data_shape(engine):
    data = out_dir(engine.cfg, "data")
    panel = pd.read_csv(data / "panel.csv")
    skus = engine.skus
    assert (len(skus), skus.category.nunique(), skus.subcategory.nunique()) == (60, 6, 15)
    assert panel.week.nunique() == 156 and len(panel) == 156 * 60
    assert pd.read_csv(data / "baskets.csv").basket_id.nunique() >= 50_000


def test_graph_definitions(engine):
    g, cfg = engine.graph, engine.cfg["graph"]
    subcat = engine.skus.subcategory.to_numpy()
    i, j = g["sub_edges"]
    assert (subcat[i] == subcat[j]).all() and (i != j).all()
    assert (g["cosine"][i, j] > cfg["tau_sub"]).all() and (g["pmi"][i, j] < cfg["tau_co"]).all()
    i, k = g["comp_edges"]
    assert (subcat[i] != subcat[k]).all()
    assert (g["pmi"][i, k] > cfg["tau_comp"]).all() and (g["support"][i, k] >= cfg["s_min"]).all()
    assert not (g["m_outside"] & (g["sub_adj"] | g["comp_adj"] | np.eye(60, dtype=bool))).any()


def test_sign_constraints(engine):
    assert (engine.draws["gamma_sub"] <= 0).all()
    assert (engine.draws["gamma_comp"] >= 0).all()
    assert (engine.gamma["sub"] <= 0).all() and (engine.gamma["comp"] >= 0).all()


def test_beats_ridge_on_co_promo_weeks(engine):
    report = engine.metrics("evaluation_report")
    bayes, ridge = report["accuracy"]["bayesian"]["co_promo"], report["accuracy"]["ridge"]["co_promo"]
    assert bayes["n"] > 100
    assert bayes["rmse"] < ridge["rmse"] and bayes["mae"] < ridge["mae"]
    for kind in ("sub", "comp"):
        ours, theirs = report["recovery"]["bayesian"][kind], report["recovery"]["ridge"][kind]
        assert ours["rmse"] < theirs["rmse"]
        assert ours["sign_accuracy"] > theirs["sign_accuracy"]
        assert ours["wrong_sign_count"] == 0


def test_margin_identity(engine):
    """Components must add to the direct category margin difference, draw by draw."""
    campaign = {"SKU000": 0.30, "SKU020": 0.15}
    result = engine.simulate_raw(campaign, weeks=2)
    depth = np.zeros(len(engine.skus))
    for sku, d in campaign.items():
        depth[engine.position(sku)] = d
    before = result["y0"] @ (engine.price - engine.cost)
    after = result["y1"] @ (engine.price * (1 - depth) - engine.cost)
    assert set(result["components"]) == set(COMPONENTS)
    np.testing.assert_allclose(result["net"], after - before, rtol=1e-8, atol=1e-6)


def test_hand_computed_reverse_neighbour_case():
    """SKU 1 lists SKU 0 as a substitute; SKU 0 lists nothing. Promoting 0 must still hit SKU 1."""
    base = np.log(np.array([[100.0, 80.0]]))
    zero = np.zeros((1, 2, 2))
    sub = zero.copy()
    sub[0, 1, 0] = -0.2
    out = simulate_campaign(base, np.array([[-2.0, -2.0]]), {"sub": sub, "comp": zero, "lowrank": zero},
                            np.array([10.0, 8.0]), np.array([6.0, 5.0]), {0: 0.25}, ref_depth=0.25)
    y_promo, y_other = 100 * 0.75**-2, 80 * np.exp(-0.2)
    expected = (y_promo - 100) * (7.5 - 6) - 100 * (10 - 7.5) + (y_other - 80) * 3
    assert out["net"][0] == pytest.approx(expected)
    assert out["components"]["cannibalization"][0] == pytest.approx((y_other - 80) * 3)


def test_verdict_follows_probability(engine):
    for sku in ("SKU000", "SKU015", "SKU030"):
        out = engine.simulate({sku: 0.25})
        assert (out["verdict"] == "APPROVE") == (out["prob_positive"] >= engine.cfg["business"]["tau_prob"])


@pytest.mark.parametrize("method,path,body,model", [
    ("get", "/health", None, schemas.Health),
    ("get", "/api/v1/skus", None, schemas.SkuList),
    ("get", "/api/v1/sku/SKU000/graph", None, schemas.SkuGraph),
    ("post", "/api/v1/simulate", {"promotions": [{"sku_id": "SKU000", "discount_depth": 0.2},
                                                 {"sku_id": "SKU007", "discount_depth": 0.3}],
                                  "duration_weeks": 2}, schemas.SimulateResponse),
    ("post", "/api/v1/optimize-calendar", {"top_n": 5}, schemas.OptimizeResponse)])
def test_api_ok(client, method, path, body, model):
    response = getattr(client, method)(path, **({"json": body} if body else {}))
    assert response.status_code == 200, response.get_json()
    model.model_validate(response.get_json())


@pytest.mark.parametrize("body,status", [
    ({"promotions": []}, 400),
    ({"promotions": [{"sku_id": "SKU000", "discount_depth": 0.9}]}, 400),
    ({"promotions": [{"sku_id": "NOPE", "discount_depth": 0.2}]}, 404),
    ({"promotions": [{"sku_id": "SKU000", "discount_depth": 0.2}] * 2}, 400)])
def test_api_rejects_bad_requests(client, body, status):
    assert client.post("/api/v1/simulate", json=body).status_code == status


def test_swagger_and_missing_sku(client):
    assert client.get("/apidocs/").status_code == 200
    assert len(client.get("/apispec_1.json").get_json()["paths"]) == 5
    assert client.get("/api/v1/sku/NOPE/graph").status_code == 404


def test_end_to_end_flows(engine):
    flows = engine.metrics("flow_examples")["flows"]
    assert sorted((f["type"], f["number"]) for f in flows) == sorted(
        (kind, n) for kind in ("approve", "cannibal", "subsidy", "multi") for n in (1, 2))
    for flow in flows:
        assert [s["stage"] for s in flow["stages"]] == [1, 2, 3, 4, 5, 6]
        assert all(s["metrics"] for s in flow["stages"])
        out = engine.simulate(flow["campaign"])
        assert flow["result"]["verdict"] == out["verdict"]
        assert flow["result"]["expected_net"] == pytest.approx(out["net_profit"]["mean"])
        if flow["type"] == "approve":
            assert out["verdict"] == "APPROVE"
        if flow["type"] in ("cannibal", "subsidy"):
            assert out["rejection_driver"] == {"cannibal": "cannibalization", "subsidy": "discount subsidy"}[flow["type"]]
