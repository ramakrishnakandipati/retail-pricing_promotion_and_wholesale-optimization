"""Flask REST API with Swagger UI at /apidocs."""
from __future__ import annotations

import math
from typing import Any

from flasgger import Swagger, swag_from
from flask import Flask, jsonify, request
from werkzeug.exceptions import BadRequest

from src import __version__
from src.formulas import FORMULAS, GLOSSARY
from src.serving import Engine, get_engine
from src.utils import load_config
from src.utils.logger import get_logger

log = get_logger("api", "api.log")

DESCRIPTION = ("Stackelberg leader-follower pricing for wholesalers.\n\n"
               + "\n\n".join(f"**{title}**\n\n    {tex}" for title, tex in FORMULAS)
               + "\n\n**Parameters**\n\n" + "\n".join(f"- `{s}`: {t}" for s, t in GLOSSARY))

_NUM = {"type": "number"}
_LIST = {"type": "array", "items": {"type": "string"}}


def _spec(summary: str, properties: dict[str, Any], required: list[str], example: dict[str, Any]) -> dict[str, Any]:
    return {"tags": ["pricing"], "summary": summary, "consumes": ["application/json"],
            "parameters": [{"in": "body", "name": "body", "required": True,
                            "schema": {"type": "object", "properties": properties, "required": required,
                                       "example": example}}],
            "responses": {"200": {"description": "Success"}, "400": {"description": "Invalid request"}}}


def _number(body: dict[str, Any], key: str, lo: float = 0.0, hi: float = 1e12, required: bool = False) -> float | None:
    value = body.get(key)
    if value is None:
        if required:
            raise BadRequest(f"'{key}' is required")
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
            or not lo <= value <= hi:
        raise BadRequest(f"'{key}' must be a number between {lo} and {hi}")
    return float(value)


def _names(body: dict[str, Any], key: str) -> list[str] | None:
    value = body.get(key)
    if value is None:
        return None
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise BadRequest(f"'{key}' must be a list of strings")
    return value


def _body() -> dict[str, Any]:
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise BadRequest("request body must be a JSON object")
    return body


def create_app(engine: Engine | None = None) -> Flask:
    app = Flask(__name__)
    app.json.sort_keys = False
    Swagger(app, template={"info": {"title": "Dual Price Optimization API", "version": __version__,
                                    "description": DESCRIPTION}},
            config={**Swagger.DEFAULT_CONFIG, "specs_route": "/apidocs/"})

    def eng() -> Engine:
        return engine or get_engine()

    @app.errorhandler(BadRequest)
    def bad_request(err: BadRequest):
        return jsonify(error=err.description), 400

    @app.errorhandler(ValueError)
    def value_error(err: ValueError):
        return jsonify(error=str(err)), 400

    @app.get("/health")
    def health():
        """GPU status, loaded model artifacts and version.
        ---
        tags: [system]
        responses:
          200: {description: Service is healthy}
        """
        return jsonify(eng().health())

    @app.post("/api/v1/predict/demand-and-passthrough")
    def predict():
        body = _body()
        for key in ("sku", "account"):
            if not isinstance(body.get(key), str):
                raise BadRequest(f"'{key}' is required and must be a string")
        p_w = _number(body, "p_w", 0.01, 1000, required=True)
        a_off = _number(body, "a_off", 0, p_w) or 0.0
        a_scan = _number(body, "a_scan", 0, p_w) or 0.0
        result = eng().predict(body["sku"], body["account"], p_w, a_off, a_scan)
        log.info("predict %s %s", body["sku"], body["account"])
        return jsonify(result)

    @app.post("/api/v1/optimize/bilevel")
    def optimize():
        body = _body()
        kwargs = {"m_w_min": _number(body, "m_w_min", 0, 0.9), "delta_max": _number(body, "delta_max", 0),
                  "phi_div": _number(body, "phi_div", 0, 100), "budget": _number(body, "B_trade", 0)}
        ids = eng().select(_names(body, "skus"), _names(body, "accounts"))
        if len(ids) == 0:
            raise BadRequest("no SKU-account pairs selected")
        result = eng().optimize(ids, **kwargs)
        log.info("optimize pairs=%d profit=%.0f", len(ids), result["summary"]["wholesaler_profit"])
        return jsonify(summary=result["summary"], plan=result["plan"].to_dict(orient="records"))

    @app.post("/api/v1/simulate/trade-spend")
    def simulate():
        body = _body()
        ids = eng().select(_names(body, "skus"), _names(body, "accounts"))
        if len(ids) == 0:
            raise BadRequest("no SKU-account pairs selected")
        points = int(_number(body, "points", 2, 51) or 21)
        result = eng().trade_spend_surface(ids, p_w=_number(body, "p_w", 0.01, 1000), points=points,
                                           max_frac=_number(body, "max_allowance_share", 0.01, 0.5))
        log.info("simulate pairs=%d points=%d", len(ids), points)
        return jsonify(result)

    specs = {
        "predict": _spec("Retailer best response, pass-through, demand and margins",
                         {"sku": {"type": "string"}, "account": {"type": "string"}, "p_w": _NUM, "a_off": _NUM,
                          "a_scan": _NUM}, ["sku", "account", "p_w"],
                         {"sku": "SKU-001", "account": "ACC-02", "p_w": 11.0, "a_off": 0.0, "a_scan": 1.0}),
        "optimize": _spec("Bi-level optimal (p_w, a_off, a_scan) under constraints",
                          {"skus": _LIST, "accounts": _LIST, "m_w_min": _NUM, "B_trade": _NUM, "delta_max": _NUM,
                           "phi_div": _NUM}, [],
                          {"skus": ["SKU-001", "SKU-002"], "m_w_min": 0.12, "delta_max": 0.25, "phi_div": 0.5}),
        "simulate": _spec("Sweep a_off x a_scan and return response surfaces",
                          {"skus": _LIST, "accounts": _LIST, "p_w": _NUM, "points": {"type": "integer"},
                           "max_allowance_share": _NUM}, [], {"skus": ["SKU-001"], "points": 11}),
    }
    for name, spec in specs.items():
        app.view_functions[name] = swag_from(spec)(app.view_functions[name])
    return app


def main() -> None:
    cfg = load_config()["serving"]
    get_engine()
    create_app().run(host=cfg["api_host"], port=cfg["api_port"], threaded=True)


if __name__ == "__main__":
    main()
