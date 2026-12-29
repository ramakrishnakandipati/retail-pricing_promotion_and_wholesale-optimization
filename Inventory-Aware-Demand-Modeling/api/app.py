r"""Flask REST API with Swagger UI at /apidocs.

    python -m api.app
"""
from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List, Optional

from flasgger import Swagger
from flask import Flask, g, jsonify, request
from werkzeug.exceptions import HTTPException

from src.pipeline.inference import InferenceService, InvalidRequest, UnknownSKU
from src.utils import formulas
from src.utils.device import gpu_name, load_config, output_dir
from src.utils.logger import get_logger

PROMO_KEYS = ("promo_depth", "display", "feature")
MATHJAX = """
<script>window.MathJax = {tex: {inlineMath: [['$', '$']]}};</script>
<script id="mj" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
<script>
  // Swagger UI renders asynchronously, so typeset whenever new text appears.
  let timer = null;
  new MutationObserver(() => {
    clearTimeout(timer);
    timer = setTimeout(() => window.MathJax && MathJax.typesetPromise && MathJax.typesetPromise(), 300);
  }).observe(document.documentElement, {childList: true, subtree: true});
</script>
"""


class ValidationError(Exception):
    def __init__(self, errors: List[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def _number(body, name, errors, *, required=False, low=None, high=None, integer=False):
    value = body.get(name)
    if value is None:
        if required:
            errors.append(f"'{name}' is required")
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        errors.append(f"'{name}' must be a finite number")
        return None
    if integer and int(value) != value:
        errors.append(f"'{name}' must be an integer")
        return None
    if low is not None and value < low:
        errors.append(f"'{name}' must be >= {low}")
    if high is not None and value > high:
        errors.append(f"'{name}' must be <= {high}")
    return int(value) if integer else float(value)


def _promo(entry: Any, label: str, errors: List[str]) -> Dict[str, float]:
    if entry is None:
        return {}
    if not isinstance(entry, dict):
        errors.append(f"'{label}' must be an object")
        return {}
    unknown = set(entry) - set(PROMO_KEYS)
    if unknown:
        errors.append(f"'{label}' has unknown keys {sorted(unknown)}; allowed: {list(PROMO_KEYS)}")
    out = {}
    for key in PROMO_KEYS:
        value = entry.get(key, 0)
        if not isinstance(value, (int, float)) or not 0 <= value <= (0.9 if key == "promo_depth" else 1):
            errors.append(f"'{label}.{key}' is out of range")
        else:
            out[key] = float(value)
    return out


def _body() -> Dict[str, Any]:
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise ValidationError(["request body must be a JSON object"])
    return body


def _sku(body, errors) -> Optional[str]:
    sku = body.get("sku_id")
    if not isinstance(sku, str) or not sku:
        errors.append("'sku_id' is required and must be a string")
    return sku


def _escape(tex: str) -> str:
    """Protect LaTeX from Swagger UI's Markdown pass, which eats backslashes, _ and *."""
    for char in ("\\", "_", "*", "{", "}"):
        tex = tex.replace(char, "\\" + char)
    return tex


def _math(*equations: str) -> str:
    return " ".join(f"$$ {_escape(e)} $$" for e in equations)


def _glossary() -> str:
    """The glossary table with every $...$ span escaped."""
    parts = formulas.glossary_markdown().split("$")
    return "$".join(_escape(part) if i % 2 else part for i, part in enumerate(parts))


def swagger_template() -> Dict[str, Any]:
    return {
        "swagger": "2.0",
        "info": {
            "title": "Inventory-Aware Pricing API",
            "version": "1.0.0",
            "description": (
                "Censored demand forecasting and scarcity-constrained price optimization.\n\n"
                + "".join(f"**{name}** {_math(eq)}\n\n" for name, eq in formulas.EQUATIONS)
                + "### Parameter glossary\n\n" + _glossary()
            ),
        },
        "consumes": ["application/json"],
        "produces": ["application/json"],
    }


PREDICT_SPEC = {
    "tags": ["demand"],
    "summary": "Unconstrained demand curves from the censored and naive models",
    "description": "Evaluates the demand forecast $D(p)$ on a price ladder. " + _math(formulas.STRUCTURE),
    "parameters": [{
        "in": "body", "name": "body", "required": True,
        "schema": {
            "type": "object", "required": ["sku_id", "prices"],
            "properties": {
                "sku_id": {"type": "string", "description": "SKU identifier"},
                "prices": {"type": "array", "items": {"type": "number"}, "description": "Candidate prices $p>0$ (USD)"},
                "promo": {"type": "object", "description": "promo_depth in [0, 0.9], display and feature in {0, 1}"},
                "day": {"type": "integer", "description": "Calendar day index; defaults to the first test day"},
            },
            "example": {"sku_id": "SKU0001", "prices": [4.0, 5.0, 6.0, 7.0],
                        "promo": {"promo_depth": 0.2, "display": 1, "feature": 0}},
        },
    }],
    "responses": {200: {"description": "Demand curves"}, 400: {"description": "Invalid request"},
                  404: {"description": "Unknown SKU"}},
}

OPTIMIZE_SPEC = {
    "tags": ["pricing"],
    "summary": "Optimal price schedule and inventory shadow price",
    "description": "Solves the constrained problem by dual bisection. "
                   + _math(formulas.PRIMAL, formulas.LAGRANGIAN, formulas.SLACKNESS, formulas.CLOSED_FORM),
    "parameters": [{
        "in": "body", "name": "body", "required": True,
        "schema": {
            "type": "object", "required": ["sku_id", "inventory", "horizon"],
            "properties": {
                "sku_id": {"type": "string"},
                "unit_cost": {"type": "number", "description": "$c\\ge0$ (USD); defaults to the SKU cost"},
                "horizon": {"type": "integer", "description": "$T\\in[1,90]$ days"},
                "inventory": {"type": "number", "description": "$I_{total}\\ge0$ (units)"},
                "price_min": {"type": "number", "description": "$p_{min}>0$"},
                "price_max": {"type": "number", "description": "$p_{max}>p_{min}$"},
                "horizon_features": {"type": "array", "items": {"type": "object"},
                                     "description": "One promo object per horizon day"},
                "promo_lift_pct": {"type": "number", "description": "Extra demand uplift in percent"},
                "start_day": {"type": "integer"},
            },
            "example": {"sku_id": "SKU0001", "inventory": 120, "horizon": 14},
        },
    }],
    "responses": {200: {"description": "Optimal schedule, shadow price and margin lift"},
                  400: {"description": "Invalid request"}, 404: {"description": "Unknown SKU"}},
}


def create_app(cfg: Optional[Dict[str, Any]] = None, service: Optional[InferenceService] = None) -> Flask:
    cfg = cfg or load_config()
    logger = get_logger("api", output_dir(cfg, "logs") / "api.log")
    app = Flask(__name__)
    app.json.sort_keys = False

    if service is None:
        try:
            service = InferenceService(cfg)
        except FileNotFoundError as error:
            logger.error("models unavailable: %s", error)

    swagger_config = dict(Swagger.DEFAULT_CONFIG, specs_route="/apidocs/", head_text=MATHJAX)
    Swagger(app, config=swagger_config, template=swagger_template(), merge=False)

    def require_service() -> InferenceService:
        if service is None:
            raise HTTPException(description="Models are not trained yet")
        return service

    @app.before_request
    def start_timer():
        g.started = time.perf_counter()

    @app.after_request
    def log_request(response):
        logger.info("%s %s %s", request.method, request.path, response.status_code, extra={"fields": {
            "status": response.status_code,
            "latency_ms": round((time.perf_counter() - g.get("started", time.perf_counter())) * 1000, 2),
        }})
        return response

    @app.errorhandler(ValidationError)
    def invalid(error):
        return jsonify(error="validation_error", details=error.errors), 400

    @app.errorhandler(UnknownSKU)
    def unknown_sku(error):
        return jsonify(error="not_found", details=[f"unknown sku_id {error.args[0]!r}"]), 404

    @app.errorhandler(InvalidRequest)
    def bad_value(error):
        return jsonify(error="validation_error", details=[str(error)]), 400

    @app.errorhandler(Exception)
    def unexpected(error):
        if isinstance(error, HTTPException):
            code = error.code or 503
            return jsonify(error=error.name if error.code else "service_unavailable",
                           details=[error.description]), code
        logger.exception("unhandled error")
        return jsonify(error="internal_error", details=["see outputs/logs/api.log"]), 500

    @app.get("/health")
    def health():
        """Service status, compute device and loaded model versions.
        ---
        tags: [ops]
        responses:
          200:
            description: Service status
        """
        device = service.device.type if service else "unavailable"
        return jsonify(status="ok" if service else "degraded", device=device,
                       gpu_name=gpu_name() if device == "cuda" else None,
                       models=service.model_versions() if service else {})

    @app.post("/api/v1/predict-demand")
    def predict_demand():
        svc, body, errors = require_service(), _body(), []
        sku = _sku(body, errors)
        prices = body.get("prices")
        if (not isinstance(prices, list) or not 1 <= len(prices) <= 500
                or not all(isinstance(p, (int, float)) and not isinstance(p, bool) and 0 < p < 1e6 for p in prices)):
            errors.append("'prices' must be a list of 1 to 500 positive numbers")
        promo = _promo(body.get("promo"), "promo", errors)
        day = _number(body, "day", errors, low=0, high=100000, integer=True)
        if errors:
            raise ValidationError(errors)
        return jsonify(svc.predict_demand(sku, prices, promo, day))

    predict_demand.specs_dict = PREDICT_SPEC

    @app.post("/api/v1/optimize-price")
    def optimize_price():
        svc, body, errors = require_service(), _body(), []
        sku = _sku(body, errors)
        horizon = _number(body, "horizon", errors, required=True, low=1, high=90, integer=True)
        inventory = _number(body, "inventory", errors, required=True, low=0, high=1e9)
        cost = _number(body, "unit_cost", errors, low=0, high=1e6)
        price_min = _number(body, "price_min", errors, low=0.01, high=1e6)
        price_max = _number(body, "price_max", errors, low=0.01, high=1e6)
        lift = _number(body, "promo_lift_pct", errors, low=-90, high=1000)
        start = _number(body, "start_day", errors, low=0, high=100000, integer=True)
        features = body.get("horizon_features")
        if features is not None:
            if not isinstance(features, list) or (horizon and len(features) != horizon):
                errors.append("'horizon_features' must be a list with one entry per horizon day")
                features = None
            else:
                features = [_promo(f, f"horizon_features[{i}]", errors) for i, f in enumerate(features)]
        if errors:
            raise ValidationError(errors)
        return jsonify(svc.optimize_price(sku, inventory, horizon, cost, price_min, price_max,
                                          features, lift or 0.0, start))

    optimize_price.specs_dict = OPTIMIZE_SPEC

    @app.get("/api/v1/metrics")
    def benchmark_metrics():
        """Latest benchmark metrics from outputs/metrics/benchmark_summary.json.
        ---
        tags: [ops]
        responses:
          200:
            description: Benchmark summary
          404:
            description: Pipeline has not been run
        """
        path = output_dir(cfg, "metrics") / "benchmark_summary.json"
        if not path.exists():
            return jsonify(error="not_found", details=["benchmark_summary.json not found"]), 404
        return jsonify(json.loads(path.read_text(encoding="utf-8")))

    return app


if __name__ == "__main__":
    config = load_config()
    create_app(config).run(host=config["api"]["host"], port=config["api"]["port"], debug=False)
