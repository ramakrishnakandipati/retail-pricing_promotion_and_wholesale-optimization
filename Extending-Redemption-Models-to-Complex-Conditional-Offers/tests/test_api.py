import pytest

from src.api.app import create_app

TIERS = {"type": "multi_tier", "tiers": [{"threshold": 60, "reward": 3}, {"threshold": 90, "reward": 6}]}


@pytest.fixture(scope="module")
def client(service, cfg):
    return create_app(cfg).test_client()


def test_health(client):
    body = client.get("/health").get_json()
    assert body["status"] == "ok" and "hurdle_bunching.pt" in body["artifacts"]


def test_swagger_lists_every_endpoint(client):
    assert client.get("/apidocs/").status_code == 200
    paths = client.get("/apispec_1.json").get_json()["paths"]
    assert {"/health", "/api/v1/decompose-offer", "/api/v1/predict-hurdle", "/api/v1/predict-bundle",
            "/api/v1/optimize-offer"} <= set(paths)


def test_decompose(client):
    body = client.post("/api/v1/decompose-offer", json={"offer": TIERS, "shopper": {"baseline_spend": 45}}).get_json()
    assert body["tiers"][0]["delta_b"] == pytest.approx(15)
    assert body["tiers"][0]["r_marg"] == pytest.approx(3 / 15.01, rel=1e-4)
    bundle = client.post("/api/v1/decompose-offer", json={"offer": {"type": "bundle", "family_id": 0}}).get_json()
    assert bundle["delta_p_b"] > 0


def test_predict_hurdle(client):
    body = client.post("/api/v1/predict-hurdle", json={"offer": TIERS,
                                                       "shopper": {"segment": "Budget Stretchers"}}).get_json()
    first, second = body["tiers"]
    assert 0 <= second["p_qual"] <= first["p_qual"] <= 1
    assert first["p_qual"] >= first["p_qual_no_offer"]
    assert 0 <= body["osr"] <= 1


def test_predict_bundle(client):
    body = client.post("/api/v1/predict-bundle", json={"family_id": 0}).get_json()
    assert sum(body["shares"].values()) == pytest.approx(1, abs=1e-5)
    assert 0 <= body["bcr"] <= 1.05 and body["delta_q_bundle"] > 0


def test_optimize(client):
    body = client.post("/api/v1/optimize-offer", json={"segment": "Promo Cherry-Pickers", "n_tiers": 2}).get_json()
    assert body["feasible"] and len(body["best"]["tiers"]) == 2


@pytest.mark.parametrize("path,payload", [
    ("/api/v1/decompose-offer", {"offer": {"type": "nope"}}),
    ("/api/v1/decompose-offer", {}),
    ("/api/v1/predict-hurdle", {"offer": TIERS, "shopper": {"segment": "Martians"}}),
    ("/api/v1/predict-hurdle", {"offer": TIERS, "shopper": {"shopper_id": 10**9}}),
    ("/api/v1/predict-bundle", {"family_id": 99}),
    ("/api/v1/predict-bundle", {"family_id": 0, "lambda_b": 2}),
    ("/api/v1/optimize-offer", {"n_tiers": 9}),
    ("/api/v1/optimize-offer", {"offer_type": "units"}),
])
def test_bad_requests_get_clean_errors(client, path, payload):
    response = client.post(path, json=payload)
    assert response.status_code == 400 and response.get_json()["error"]


def test_non_json_body(client):
    assert client.post("/api/v1/predict-bundle", data="x", content_type="text/plain").status_code == 400
    assert client.get("/nowhere").get_json()["error"]
