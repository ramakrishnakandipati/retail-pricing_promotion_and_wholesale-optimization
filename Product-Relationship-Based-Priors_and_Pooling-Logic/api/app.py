"""Flask REST API with Flasgger Swagger UI (/apidocs) and JSONL request telemetry."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flasgger import Swagger  # noqa: E402
from flask import Flask, g, jsonify, redirect, request  # noqa: E402
from werkzeug.exceptions import HTTPException  # noqa: E402

from src.serving import MODELS, NotFound, PricingEngine  # noqa: E402
from src.utils.config import load_config, out_dir  # noqa: E402
from src.utils.gpu_utils import nvidia_smi  # noqa: E402
from src.utils.logging_utils import JsonlWriter  # noqa: E402

ARTIFACTS = {"models": ["graph_car_draws.npz", "taxonomy_draws.npz", "graph_car_idata.nc", "first_stage.pkl",
                        "encoder.json"],
             "graph": ["W_warm.npz", "W_cold.npz", "graph_stats.json"],
             "metrics": ["benchmark_summary.json", "sku_elasticities.csv", "optimization_results.json"]}


class BadRequest(ValueError):
    pass


def _body() -> dict:
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise BadRequest("request body must be a JSON object")
    return data


def _get(data: dict, key: str, cast, default=..., low=None, high=None):
    if key not in data or data[key] is None:
        if default is ...:
            raise BadRequest(f"missing required field '{key}'")
        return default
    try:
        value = cast(data[key])
    except (TypeError, ValueError):
        raise BadRequest(f"field '{key}' must be {cast.__name__}") from None
    if (low is not None and not value >= low) or (high is not None and not value <= high):
        raise BadRequest(f"field '{key}' must lie in [{low}, {high}]")
    return value


def create_app(cfg: dict | None = None) -> Flask:
    cfg = cfg or load_config()
    engine = PricingEngine(cfg)
    engine.encoder  # load once at start-up so the first cold-start request is fast
    telemetry = JsonlWriter(out_dir(cfg, "logs") / "api_requests.jsonl")
    app = Flask(__name__)
    Swagger(app, template={"info": {
        "title": "Graph-CAR Retail Pricing API", "version": "1.0.0",
        "description": "Posterior elasticity, demand, cold-start inference and constrained price optimization. "
                       "Formulas are written in LaTeX; see docs/METHODOLOGY.md for rendered derivations."}})

    @app.before_request
    def _start():
        g.start = time.perf_counter()

    @app.after_request
    def _log(response):
        if request.path == "/health" or request.path.startswith("/api/"):
            body = request.get_json(silent=True) if request.is_json else None
            telemetry.write(method=request.method, path=request.path, status=response.status_code,
                            latency_ms=round(1000 * (time.perf_counter() - g.start), 2),
                            payload_keys=sorted(body) if isinstance(body, dict) else [],
                            payload_bytes=request.content_length or 0)
        return response

    @app.errorhandler(BadRequest)
    def _bad(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(NotFound)
    def _missing(error):
        return jsonify(error=str(error.args[0])), 404

    @app.errorhandler(Exception)
    def _fail(error):
        if isinstance(error, HTTPException):
            return jsonify(error=error.description), error.code
        app.logger.exception("unhandled error")
        return jsonify(error="internal server error"), 500

    @app.get("/")
    def root():
        return redirect("/apidocs")

    @app.get("/health")
    def health():
        r"""GPU status, loaded checkpoints, graph statistics and artifact readiness.
        ---
        tags: [system]
        responses:
          200:
            description: Service status.
        """
        import torch

        ready = {f"{d}/{f}": (out_dir(cfg, d) / f).exists() for d, files in ARTIFACTS.items() for f in files}
        return jsonify(status="ok" if all(ready.values()) else "degraded",
                       gpu={"device": str(engine.device), "cuda_available": torch.cuda.is_available(),
                            **nvidia_smi()},
                       checkpoints={m: {"draws": int(len(engine.draws[m]["sigma"]))} for m in MODELS},
                       graph=engine.graph_stats, artifacts=ready)

    @app.get("/api/v1/sku/<sku_id>/neighbors")
    def neighbors(sku_id: str):
        r"""Top-k graph neighbours with modality decomposition and posterior elasticity.
        ---
        tags: [graph]
        description: |
          $$W_{ij}=\sum_{m}\tilde\alpha_m W^{(m)}_{ij},\qquad \tilde W_{ij}=W_{ij}/d_i$$
          W^(emb) is cosine similarity, W^(pmi) normalised PMI, W^(attr) Jaccard overlap;
          \alpha_m are fusion weights and d_i the weighted degree.
        parameters:
          - {in: path, name: sku_id, type: string, required: true, default: SKU0000}
          - {in: query, name: k, type: integer, default: 10, minimum: 1, maximum: 100}
        responses:
          200: {description: Neighbours and posterior beta summary.}
          404: {description: Unknown SKU.}
        """
        k = _get(request.args, "k", int, 10, 1, 100)
        return jsonify(engine.neighbors(sku_id, k))

    @app.post("/api/v1/predict/demand")
    def demand():
        r"""Posterior predictive weekly units for one SKU and store.
        ---
        tags: [demand]
        description: |
          $$\log(Q+1)\sim\mathcal N(\alpha_i+\gamma_s+\beta_i\log(P/P^0_i)+\tilde X\theta,\ \sigma^2+\delta^2 Var(\hat v))$$
          \alpha_i SKU intercept, \gamma_s store effect, \beta_i elasticity, P^0_i list price,
          X controls (promo, week seasonality), \sigma residual sd, \delta control-function coefficient.
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [sku_id, store, price]
              properties:
                sku_id: {type: string, example: SKU0000}
                store: {type: integer, example: 0}
                price: {type: number, example: 4.49}
                promo: {type: boolean, example: false}
                week: {type: integer, example: 100, description: optional week index for seasonality}
                model: {type: string, enum: [graph_car, taxonomy], example: graph_car}
        responses:
          200: {description: Mean and P10/P50/P90 units.}
          400: {description: Invalid payload.}
          404: {description: Unknown SKU or store.}
        """
        data = _body()
        model = _get(data, "model", str, "graph_car")
        if model not in MODELS:
            raise BadRequest(f"model must be one of {list(MODELS)}")
        return jsonify(engine.predict_demand(
            _get(data, "sku_id", str), _get(data, "store", int), _get(data, "price", float, low=0.01, high=1e5),
            _get(data, "promo", bool, False), _get(data, "week", int, None, 0, 1000), model))

    @app.post("/api/v1/cold-start/infer")
    def cold_start():
        r"""Attach an unseen SKU to the graph and infer its CAR elasticity posterior.
        ---
        tags: [cold-start]
        description: |
          $$\beta_u\mid\beta_{warm}\sim\mathcal N\left(\mu_0+\rho\sum_j\tilde W_{uj}(\beta_j-\mu_0),\ \tau^2/d_u\right)$$
          W_uj similarity to warm SKU j (embedding and attributes only), d_u=\sum_j W_uj,
          \mu_0 global mean, \rho pooling strength, \tau conditional scale.
          Supplying cost and price also returns an optimal price.
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [description, brand, size, price_tier]
              properties:
                description: {type: string, example: "Sunfield granola, large pack. Nutritious choice for a healthy lifestyle. Organic."}
                brand: {type: string, example: Sunfield}
                size: {type: string, enum: [single, regular, large, multipack], example: large}
                price_tier: {type: string, enum: [value, mid, premium], example: mid}
                dietary_tags: {type: array, items: {type: string}, example: [Organic]}
                price: {type: number, example: 5.5}
                cost: {type: number, example: 3.2}
        responses:
          200: {description: Elasticity posterior, neighbours and optional price recommendation.}
          400: {description: Invalid payload.}
        """
        data = _body()
        tags = data.get("dietary_tags") or []
        if not isinstance(tags, list):
            raise BadRequest("dietary_tags must be a list of strings")
        description = _get(data, "description", str).strip()
        if not description or len(description) > 2000:
            raise BadRequest("description must be 1-2000 characters")
        size, tier = _get(data, "size", str), _get(data, "price_tier", str)
        if size not in ("single", "regular", "large", "multipack") or tier not in ("value", "mid", "premium"):
            raise BadRequest("size or price_tier is not one of the allowed values")
        price = _get(data, "price", float, None, 0.01, 1e5)
        cost = _get(data, "cost", float, None, 0.0, 1e5)
        result = engine.cold_start(description, _get(data, "brand", str), size, tier, [str(t) for t in tags])
        alpha, beta = result.pop("alpha_draws"), result.pop("beta_draws")
        if price is not None and cost is not None:
            result["price_recommendation"] = engine.optimize(
                cost=cost, current_price=price, alpha_draws=alpha, beta_draws=beta, curves=False)
        return jsonify(result)

    @app.post("/api/v1/optimize/price")
    def optimize():
        r"""Constrained posterior-aware gross-profit price optimization.
        ---
        tags: [pricing]
        description: |
          $$P^*=\arg\max_{P\in[P^{min},P^{max}]}\frac1S\sum_s(P-c)E[Q(P)\mid\theta^{(s)}],\quad (P-c)/P\ge m^{min}$$
          c unit cost, [P^min,P^max] = current price x (1 -/+ price_band), m^min margin floor, S posterior draws.
          When the constraints cannot both hold, feasible=false and the current price is returned.
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [sku_id]
              properties:
                sku_id: {type: string, example: SKU0000}
                cost: {type: number, description: defaults to the latest observed cost}
                current_price: {type: number, description: defaults to the latest shelf price}
                price_band: {type: number, example: 0.2}
                min_margin: {type: number, example: 0.15}
                promo: {type: boolean, example: false}
                include_curves: {type: boolean, example: false}
        responses:
          200: {description: Optimal price with expected units and profit.}
          400: {description: Invalid payload.}
          404: {description: Unknown SKU.}
        """
        data = _body()
        return jsonify(engine.optimize(
            _get(data, "sku_id", str), cost=_get(data, "cost", float, None, 0.01, 1e5),
            current_price=_get(data, "current_price", float, None, 0.01, 1e5),
            price_band=_get(data, "price_band", float, None, 0.0, 0.9),
            min_margin=_get(data, "min_margin", float, None, 0.0, 0.95),
            promo=_get(data, "promo", bool, False), curves=_get(data, "include_curves", bool, False)))

    return app


if __name__ == "__main__":
    config = load_config()
    create_app(config).run(host="127.0.0.1", port=config["serving"]["api_port"], threaded=False)
