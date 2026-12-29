"""Flask REST API with Swagger UI at /apidocs."""
from __future__ import annotations

from flasgger import Swagger
from flask import Flask, jsonify, request
from pydantic import ValidationError
from werkzeug.exceptions import HTTPException

from src.serving import Service
from src.utils import load_config, seed_everything
from src.utils.logger import get_logger

OFFER = {"type": "object", "description": "multi_tier, basket or bundle offer",
         "example": {"type": "multi_tier", "tiers": [{"threshold": 60, "reward": 3}, {"threshold": 90, "reward": 6}]}}
SHOPPER = {"type": "object", "description": "shopper_id, or segment with baseline_spend / baseline_units",
           "example": {"segment": "Budget Stretchers", "baseline_spend": 48}}


def doc(summary: str, properties: dict, required: list | None = None) -> dict:
    spec = {"tags": ["offers"], "summary": summary,
            "responses": {200: {"description": "result"}, 400: {"description": "invalid request"}}}
    if properties:
        spec["consumes"] = ["application/json"]
        spec["parameters"] = [{"in": "body", "name": "body", "required": True,
                               "schema": {"type": "object", "properties": properties, "required": required or []}}]
    return spec


def num(example, kind="number"):
    return {"type": kind, "example": example}


def create_app(cfg: dict | None = None) -> Flask:
    cfg = cfg or load_config()
    seed_everything(cfg["seed"])
    log = get_logger("api", "api.log", cfg)
    service = Service(cfg)
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
    Swagger(app, template={"info": {"title": "Conditional Offer Redemption API", "version": "1.0.0",
                                    "description": "Hurdle + bunching and nested logit models"}})

    def body() -> dict:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise ValueError("request body must be a JSON object")
        return data

    def reply(result: dict):
        log.info("%s %s ok", request.method, request.path)
        return jsonify(result)

    def fail(status: int, message: str, details=None):
        log.warning("%s %s -> %d %s", request.method, request.path, status, message)
        return jsonify({"error": message, **({"details": details} if details else {})}), status

    @app.errorhandler(ValidationError)
    def invalid(exc):
        return fail(400, "validation failed", [{"field": ".".join(map(str, e["loc"])), "message": e["msg"]}
                                               for e in exc.errors()])

    @app.errorhandler(ValueError)
    def bad_value(exc):
        return fail(400, str(exc))

    @app.errorhandler(HTTPException)
    def http_error(exc):
        return fail(exc.code, exc.description)

    @app.errorhandler(Exception)
    def crash(exc):
        log.exception("unhandled error")
        return fail(500, "internal error; see outputs/logs/api.log")

    def offer_body():
        data = body()
        extra = set(data) - {"offer", "shopper"}
        if extra or "offer" not in data:
            raise ValueError("body must be {\"offer\": {...}, \"shopper\": {...}}")
        return data["offer"], data.get("shopper")

    @app.get("/health")
    def health():
        """Service health.
        ---
        tags: [system]
        responses:
          200: {description: status, device and artifact versions}
        """
        return reply(service.health())

    def post(path, spec, handler):
        from flasgger import swag_from
        name = path.rsplit("/", 1)[-1].replace("-", "_")
        view = swag_from(spec)(lambda: reply(handler()))
        app.add_url_rule(path, name, view, methods=["POST"])

    post("/api/v1/decompose-offer", doc("Threshold distance, marginal rate, complexity, bundle advantage",
                                        {"offer": OFFER, "shopper": SHOPPER}, ["offer"]),
         lambda: service.decompose(*offer_body()))
    post("/api/v1/predict-hurdle", doc("Qualification, bunching, expansion, OSR and incremental margin",
                                       {"offer": OFFER, "shopper": SHOPPER}, ["offer"]),
         lambda: service.predict_hurdle(*offer_body()))
    post("/api/v1/predict-bundle", doc("Nested logit shares, inclusive values and cannibalization ratio",
                                       {"family_id": num(0, "integer"), "trio_price": num(8.5),
                                        "duo_price": num(6.0), "segment": {"type": "string",
                                                                           "example": "Convenience Combo Buyers"},
                                        "delta_synergy": num(0.5), "lambda_a": num(0.7), "lambda_b": num(0.5)},
                                       ["family_id"]),
         lambda: service.predict_bundle(body()))
    post("/api/v1/optimize-offer", doc("Profit-maximizing threshold and reward under an OSR limit",
                                       {"offer_type": {"type": "string", "enum": ["spend", "units"]},
                                        "segment": {"type": "string", "example": "Budget Stretchers"},
                                        "category": {"type": "string", "example": "Snacks"},
                                        "n_tiers": num(1, "integer"), "tau_osr": num(0.45)}),
         lambda: service.optimize(body()))
    return app


if __name__ == "__main__":
    configuration = load_config()
    create_app(configuration).run(host="127.0.0.1", port=configuration["serving"]["api_port"], debug=False)
