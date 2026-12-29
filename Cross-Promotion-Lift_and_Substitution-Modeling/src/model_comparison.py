r"""Compare all three models at the decision stage: campaign profit and approve/reject calls.

Every SKU is promoted alone at every candidate depth (60 x 4 campaigns, the same set for all
models) and each model's weekly net margin change is scored against the data-generating truth.
The Bayesian model uses its rule $P(\Delta\Pi>0)\ge\tau$; the point-estimate models
(and the "Bayesian, point rule" row) approve when the expected change is positive.
"""
from __future__ import annotations

import numpy as np
import torch

from src.evaluate import true_net
from src.models.baselines import _design, ridge_solve
from src.models.common import load_graph, load_panel
from src.serving import PromoEngine
from src.utils import get_logger, load_config, out_dir, read_json, torch_device, write_json


def baseline_nets(engine: PromoEngine) -> dict:
    """Return f(campaign) -> weekly net margin change for the ridge and Poisson fits."""
    cfg = engine.cfg
    data = out_dir(cfg, "data")
    panel, graph = load_panel(data, cfg["data"]["ref_depth"]), load_graph(data)
    base = np.load(out_dir(cfg, "models") / "baselines.npz")
    device = torch_device(cfg)
    train, n = cfg["data"]["train_weeks"], len(engine.skus)
    target = torch.log1p(torch.tensor(panel["y"], dtype=torch.float64, device=device))
    sparse = graph["sub_adj"] | graph["comp_adj"]
    ridge = [ridge_solve(_design(panel, i, np.flatnonzero(sparse[i]).tolist(), device)[:train],
                         target[:train, i], float(base["ridge_lambda"])).cpu().numpy() for i in range(n)]
    context = np.array([train / 156.0, 0.0, 0.0, 0.0])
    ridge_level = np.array([c[0] + c[2:6] @ context for c in ridge])
    ridge_beta = np.array([c[1] for c in ridge])
    poisson = base["poisson_coef"]
    poisson_level = poisson[:, 0] + poisson[:, 2:] @ context
    zero = np.zeros((n, n))
    fits = {"ridge": (ridge_level, ridge_beta, base["ridge_gamma"], np.expm1),
            "poisson": (poisson_level, poisson[:, 1], zero, np.exp)}

    def net_function(level, beta, gamma, inverse):
        def net(campaign: dict) -> float:
            depth = np.zeros(n)
            for sku, d in campaign.items():
                depth[engine.position(sku)] = d
            y0 = np.clip(inverse(level), 0, None)
            y1 = np.clip(inverse(level + beta * np.log1p(-depth) + gamma @ (depth / cfg["data"]["ref_depth"])), 0, None)
            return float(y1 @ (engine.price * (1 - depth) - engine.cost) - y0 @ (engine.price - engine.cost))
        return net

    return {name: net_function(*fit) for name, fit in fits.items()}


def score(estimate: np.ndarray, actual: np.ndarray, approve: np.ndarray) -> dict:
    profitable = actual > 0
    return {"profit_mae": float(np.abs(estimate - actual).mean()),
            "profit_correlation": float(np.corrcoef(estimate, actual)[0, 1]),
            "sign_agreement": float(np.mean((estimate > 0) == profitable)),
            "approved": int(approve.sum()), "approved_profitable": int((approve & profitable).sum()),
            "approved_loss": int((approve & ~profitable).sum()),
            "missed_profitable": int((~approve & profitable).sum()),
            "true_profit_of_approved": float(actual[approve].sum())}


def main() -> None:
    cfg = load_config()
    engine = PromoEngine(cfg)
    truth = dict(np.load(out_dir(cfg, "data") / "ground_truth.npz"))
    nets = baseline_nets(engine)
    campaigns = [{s: d} for s in engine.skus.sku_id for d in cfg["business"]["candidate_depths"]]
    draws = [engine.simulate_raw(c)["net"] for c in campaigns]
    actual = np.array([true_net(engine, truth, c) for c in campaigns])
    bayes = np.array([d.mean() for d in draws])
    rows = {"bayesian": score(bayes, actual, np.array([(d > 0).mean() >= cfg["business"]["tau_prob"] for d in draws])),
            "bayesian_point": score(bayes, actual, bayes > 0)}
    for name, net in nets.items():
        estimate = np.array([net(c) for c in campaigns])
        rows[name] = score(estimate, actual, estimate > 0)
    flows = [{"label": f["label"], "title": f["title"], "truth": f["result"]["true_net"],
              "bayesian": f["result"]["expected_net"], "ridge": nets["ridge"](f["campaign"]),
              "poisson": nets["poisson"](f["campaign"])}
             for f in read_json(out_dir(cfg, "metrics") / "flow_examples.json")["flows"]]
    write_json(out_dir(cfg, "metrics") / "model_comparison.json",
               {"campaigns": len(campaigns), "truly_profitable": int((actual > 0).sum()),
                "best_possible_profit": float(actual[actual > 0].sum()), "decision": rows, "flows": flows})
    log = get_logger(cfg, "comparison")
    for name, row in rows.items():
        log.info("%-15s %s", name, row)


if __name__ == "__main__":
    main()
