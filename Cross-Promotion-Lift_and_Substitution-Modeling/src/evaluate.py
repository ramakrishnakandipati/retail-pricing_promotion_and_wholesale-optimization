"""Holdout accuracy (solo vs co-promo), parameter recovery, decision audit and metric export."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.common import expected_units, gamma_parts, load_graph, load_panel
from src.optimizer import simulate_campaign
from src.serving import PromoEngine
from src.utils import get_logger, load_config, log_gpu, out_dir, write_json

MODELS = {"bayesian": "Sign-constrained Bayesian", "ridge": "Unconstrained ridge", "poisson": "Single-SKU Poisson"}


def test_masks(promo: np.ndarray, graph: dict) -> dict:
    """Classify each (week, SKU) by how many SKUs of {i} and its neighbourhood are on promotion."""
    hood = (graph["sub_adj"] | graph["comp_adj"] | np.eye(promo.shape[1], dtype=bool)).astype(int)
    count = (promo > 0).astype(int) @ hood.T
    return {"all": np.ones_like(count, dtype=bool), "no_promo": count == 0, "solo_promo": count == 1,
            "co_promo": count >= 2}


def errors(actual: np.ndarray, predicted: np.ndarray, mask: np.ndarray) -> dict:
    diff = predicted[mask] - actual[mask]
    return {"n": int(mask.sum()), "rmse": float(np.sqrt(np.mean(diff**2))), "mae": float(np.mean(np.abs(diff))),
            "wape": float(np.abs(diff).sum() / actual[mask].sum())}


def recovery(truth: np.ndarray, estimate: np.ndarray, learned: np.ndarray, sign: int) -> dict:
    """Scored on the union of true and learned edges; a missing edge counts as estimate 0."""
    actual = truth != 0
    union = actual | learned
    t, e = truth[union], estimate[union]
    matched = actual & learned
    tm, em = truth[matched], estimate[matched]
    return {"r2_matched": float(1 - np.sum((em - tm) ** 2) / np.sum((tm - tm.mean()) ** 2)),
            "correlation_matched": float(np.corrcoef(tm, em)[0, 1]),
            "edges_union": int(union.sum()), "r2": float(1 - np.sum((e - t) ** 2) / np.sum((t - t.mean()) ** 2)),
            "rmse": float(np.sqrt(np.mean((e - t) ** 2))),
            "sign_accuracy": float(np.mean(np.sign(estimate[actual]) == sign)),
            "sign_accuracy_learned_true": float(np.mean(np.sign(estimate[actual & learned]) == sign)),
            "wrong_sign_count": int(np.sum(np.sign(estimate[learned]) == -sign)),
            "learned_edges": int(learned.sum())}


def true_net(engine: PromoEngine, truth, campaign: dict[str, float]) -> float:
    """Weekly net margin change of a campaign under the data-generating parameters."""
    base = (truth["alpha"] + truth["theta"] @ np.array([engine.cfg["data"]["train_weeks"] / 156.0, 0, 0, 0]))[None]
    gamma = {k: truth[f"gamma_{k}"][None] for k in ("sub", "comp", "lowrank")}
    return float(simulate_campaign(base, truth["beta"][None], gamma, engine.price, engine.cost,
                                   {engine.position(s): d for s, d in campaign.items()},
                                   engine.cfg["data"]["ref_depth"])["net"][0])


def decision_audit(engine: PromoEngine, truth, depth: float = 0.25) -> dict:
    """Compare approve/reject calls for single-SKU promotions with the data-generating truth."""
    n = len(engine.skus)
    approve, actual = np.zeros(n, bool), np.zeros(n)
    estimate = np.zeros(n)
    for i, sku_id in enumerate(engine.skus.sku_id):
        net = engine.simulate_raw({sku_id: depth})["net"]
        approve[i], estimate[i] = (net > 0).mean() >= engine.cfg["business"]["tau_prob"], net.mean()
        actual[i] = true_net(engine, truth, {sku_id: depth})
    return {"discount_depth": depth, "approved": int(approve.sum()), "truly_profitable": int((actual > 0).sum()),
            "approved_and_profitable": int((approve & (actual > 0)).sum()),
            "approved_but_loses": int((approve & (actual <= 0)).sum()),
            "rejected_but_profitable": int((~approve & (actual > 0)).sum()),
            "net_profit_mae": float(np.mean(np.abs(estimate - actual))),
            "net_profit_correlation": float(np.corrcoef(estimate, actual)[0, 1])}


def markdown_report(report: dict) -> str:
    lines = ["# Evaluation report", "", "## Holdout demand accuracy (units)", "",
             "| Model | Segment | n | RMSE | MAE | WAPE |", "|---|---|---|---|---|---|"]
    for model, segments in report["accuracy"].items():
        lines += [f"| {MODELS[model]} | {seg} | {m['n']} | {m['rmse']:.2f} | {m['mae']:.2f} | {m['wape']:.1%} |"
                  for seg, m in segments.items()]
    lines += ["", "## Cross-effect parameter recovery", "",
              "| Model | Effect | R² (all edges) | R² (matched) | Correlation (matched) | RMSE | Sign accuracy | "
              "Wrong-sign edges |", "|---|---|---|---|---|---|---|---|"]
    for model, kinds in report["recovery"].items():
        lines += [f"| {MODELS[model]} | {kind} | {m['r2']:.3f} | {m['r2_matched']:.3f} | {m['correlation_matched']:.3f} | "
                  f"{m['rmse']:.4f} | {m['sign_accuracy']:.1%} | {m['wrong_sign_count']} / {m['learned_edges']} |" for kind, m in kinds.items()]
    d = report["decision_audit"]
    lines += ["", "'All edges' = true and learned edges together (a missed or false edge is an error). 'Matched' = edges "
              "that are both true and learned. Sign accuracy counts every true edge; a missed edge counts as wrong.", "",
              "## Own-price elasticity", "",
              f"Bayesian R² {report['beta_recovery']['r2']:.3f}, RMSE {report['beta_recovery']['rmse']:.3f}", "",
              f"## Decision audit ({d['discount_depth']:.0%} single-SKU promotions vs ground truth)", "",
              f"* Approved: {d['approved']} (truly profitable: {d['approved_and_profitable']}, "
              f"loss-making: {d['approved_but_loses']})",
              f"* Rejected although profitable: {d['rejected_but_profitable']}",
              f"* Net profit MAE {d['net_profit_mae']:.2f}, correlation {d['net_profit_correlation']:.3f}", "",
              "## Promotion ROI (weekly, best depth per SKU)", "",
              "| Rank | SKU | Depth | E[ΔΠ] | P(ΔΠ>0) | Verdict |", "|---|---|---|---|---|---|"]
    for r in report["roi"]["top"] + report["roi"]["bottom"]:
        lines.append(f"| {r['rank']} | {r['name']} | {r['discount_depth']:.0%} | {r['expected_net_profit']:.1f} | "
                     f"{r['prob_positive']:.2f} | {r['verdict']} |")
    lines += ["", f"False winners flagged: {report['roi']['false_winners']}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    cfg = load_config()
    log = get_logger(cfg, "evaluate")
    data, models, metrics = out_dir(cfg, "data"), out_dir(cfg, "models"), out_dir(cfg, "metrics")
    panel, graph = load_panel(data, cfg["data"]["ref_depth"]), load_graph(data)
    engine = PromoEngine(cfg)
    truth = dict(np.load(data / "ground_truth.npz"))
    base = dict(np.load(models / "baselines.npz"))
    test = slice(cfg["data"]["train_weeks"], None)

    predictions = {"bayesian": expected_units(engine.draws, graph, panel["log_price"][test], panel["promo"][test],
                                              panel["controls"][test]),
                   "ridge": base["ridge_pred"][test], "poisson": base["poisson_pred"][test]}
    masks = test_masks(panel["promo"][test], graph)
    accuracy = {m: {seg: errors(panel["y"][test], p, mask) for seg, mask in masks.items()}
                for m, p in predictions.items()}

    parts = gamma_parts(engine.draws, graph)
    ridge = base["ridge_gamma"]
    estimates = {"bayesian": {k: parts[k].mean(0) for k in ("sub", "comp")},
                 "ridge": {k: ridge * graph[f"{k}_adj"] for k in ("sub", "comp")}}
    recover = {m: {kind: recovery(truth[f"gamma_{kind}"], est[kind], graph[f"{kind}_adj"],
                                  -1 if kind == "sub" else 1) for kind in ("sub", "comp")}
               for m, est in estimates.items()}

    beta_hat = engine.draws["beta"].mean(0)
    beta = truth["beta"]
    calendar = engine.optimize_calendar()
    pd.DataFrame(calendar).to_csv(metrics / "promotion_roi.csv", index=False)
    report = {"accuracy": accuracy, "recovery": recover,
              "beta_recovery": {"r2": float(1 - np.sum((beta_hat - beta) ** 2) / np.sum((beta - beta.mean()) ** 2)),
                                "rmse": float(np.sqrt(np.mean((beta_hat - beta) ** 2)))},
              "decision_audit": decision_audit(engine, truth),
              "roi": {"top": calendar[:5], "bottom": calendar[-5:],
                      "approved": sum(r["verdict"] == "APPROVE" for r in calendar),
                      "false_winners": sum(r["false_winner"] for r in calendar)}}
    write_json(metrics / "evaluation_report.json", report)
    (metrics / "evaluation_report.md").write_text(markdown_report(report), encoding="utf-8")
    log_gpu(cfg, "evaluate")
    for model, segments in accuracy.items():
        log.info("%-8s holdout RMSE all=%.2f solo=%.2f co=%.2f", model, segments["all"]["rmse"],
                 segments["solo_promo"]["rmse"], segments["co_promo"]["rmse"])
    for model, kinds in recover.items():
        for kind, m in kinds.items():
            log.info("%-8s %-4s recovery r2=%.3f sign_acc=%.3f wrong_sign=%d", model, kind, m["r2"],
                     m["sign_accuracy"], m["wrong_sign_count"])
    log.info("decision audit: %s", report["decision_audit"])


if __name__ == "__main__":
    main()
