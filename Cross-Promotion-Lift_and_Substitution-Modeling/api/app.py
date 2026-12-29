"""Flask REST API with Flasgger Swagger UI (/apidocs), Pydantic validation and outputs/logs/api.log."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flasgger import Swagger  # noqa: E402
from flask import Flask, g, jsonify, redirect, request  # noqa: E402
from pydantic import ValidationError  # noqa: E402
from werkzeug.exceptions import HTTPException  # noqa: E402

from api import schemas  # noqa: E402
from src.serving import NotFound, PromoEngine  # noqa: E402
from src.utils import device_report, get_logger, load_config, out_dir, read_json  # noqa: E402

PROMOTIONS_EXAMPLE = {"promotions": [{"sku_id": "SKU000", "discount_depth": 0.25}], "duration_weeks": 1}


def _spec(summary: str, parameters: list | None = None) -> dict:
    return {"summary": summary, "tags": ["cross-promotion"], "parameters": parameters or [],
            "responses": {"200": {"description": "OK"}, "400": {"description": "Invalid request"},
                          "404": {"description": "Unknown SKU"}}}


def _body_param(example: dict) -> list:
    return [{"in": "body", "name": "body", "required": True, "schema": {"type": "object", "example": example}}]


def create_app(cfg: dict | None = None) -> Flask:
    cfg = cfg or load_config()
    engine = PromoEngine(cfg)
    log = get_logger(cfg, "api", "api.log")
    hardware = device_report(cfg)
    log.info("API loaded %d SKUs, %d posterior draws on %s", len(engine.skus), len(engine.draws["beta"]),
             hardware["torch_device"])
    app = Flask(__name__)
    Swagger(app, config={**Swagger.DEFAULT_CONFIG, "specs_route": "/apidocs/"}, template={"info": {
        "title": "Cross-Promotion Lift and Substitution API", "version": "1.0.0",
        "description": "Posterior cannibalization and halo effects, campaign simulation and calendar ranking. "
                       "See docs/MATHEMATICAL_FORMULATION.md."}})

    def respond(model, payload):
        return jsonify(model.model_validate(payload).model_dump())

    def parse(model):
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise ValueError("request body must be a JSON object")
        return model.model_validate(data)

    @app.before_request
    def _start():
        g.start = time.perf_counter()

    @app.after_request
    def _log(response):
        if request.path == "/health" or request.path.startswith("/api/"):
            log.info("%s %s -> %d in %.1f ms", request.method, request.path, response.status_code,
                     1000 * (time.perf_counter() - g.start))
        return response

    @app.errorhandler(ValidationError)
    def _invalid(error):
        return jsonify(error="validation failed",
                       details=[{"field": ".".join(map(str, e["loc"])), "message": e["msg"]}
                                for e in error.errors()]), 400

    @app.errorhandler(ValueError)
    def _bad(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(NotFound)
    def _missing(error):
        return jsonify(error=error.args[0]), 404

    @app.errorhandler(Exception)
    def _unexpected(error):
        if isinstance(error, HTTPException):
            return jsonify(error=error.description), error.code
        log.exception("unhandled error on %s", request.path)
        return jsonify(error="internal server error"), 500

    @app.get("/")
    def root():
        return redirect("/apidocs/")

    def health():
        metrics = read_json(out_dir(cfg, "metrics") / "convergence.json")
        return respond(schemas.Health, {
            "status": "ok", "device": hardware["torch_device"],
            "gpu": {**hardware, "nvidia_smi": hardware["nvidia_smi"]},
            "model": {"n_sku": len(engine.skus), "posterior_draws": len(engine.draws["beta"]),
                      "method": metrics["method"], "max_rhat": metrics.get("max_rhat"),
                      "divergences": metrics.get("divergences")}})

    def skus():
        rows = engine.catalog()
        return respond(schemas.SkuList, {"count": len(rows), "skus": rows})

    def sku_graph(sku_id: str):
        return respond(schemas.SkuGraph, engine.sku_graph(sku_id))

    def simulate():
        body = parse(schemas.SimulateRequest)
        campaign = {p.sku_id: p.discount_depth for p in body.promotions}
        return respond(schemas.SimulateResponse, engine.simulate(campaign, body.duration_weeks))

    def optimize():
        body = parse(schemas.OptimizeRequest)
        ranking = engine.optimize_calendar(body.discount_depths, body.sku_ids, body.duration_weeks, body.top_n)
        return respond(schemas.OptimizeResponse, {"ranking": ranking})

    from flasgger import swag_from

    routes = [
        ("/health", "GET", health, _spec("Service status, GPU device and model metadata")),
        ("/api/v1/skus", "GET", skus, _spec("Catalog with elasticity, margin and top neighbours")),
        ("/api/v1/sku/<sku_id>/graph", "GET", sku_graph, _spec(
            "Substitute and complement neighbourhoods with posterior intervals",
            [{"in": "path", "name": "sku_id", "required": True, "type": "string", "default": "SKU000"}])),
        ("/api/v1/simulate", "POST", simulate, _spec("Simulate a promotional campaign",
                                                     _body_param(PROMOTIONS_EXAMPLE))),
        ("/api/v1/optimize-calendar", "POST", optimize, _spec(
            "Rank SKU promotions by risk-adjusted net category margin",
            _body_param({"discount_depths": [0.1, 0.2, 0.3], "top_n": 5})))]
    for rule, method, view, spec in routes:
        app.add_url_rule(rule, view.__name__, swag_from(spec)(view), methods=[method])
    return app


if __name__ == "__main__":
    config = load_config()
    create_app(config).run(host="127.0.0.1", port=config["serving"]["api_port"], debug=False)
