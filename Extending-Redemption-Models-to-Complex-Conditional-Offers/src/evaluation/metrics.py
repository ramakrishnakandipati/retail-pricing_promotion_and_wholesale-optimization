r"""Holdout evaluation: BCE, OSR, $\Delta GM$, BCR and recovery of the generating truth.

$$BCE = \left| \hat P(B \in [T_m, 1.05 T_m]) - P_{obs}(B \in [T_m, 1.05 T_m]) \right|$$

$\hat P$ is the model mass in the window, $P_{obs}$ the observed share of trips in it (for unit hurdles the
window is at least one unit). BCE is reported per tier (share-weighted) and pooled. Because the data is
synthetic, $\Delta GM$, OSR and BCR are also computed from the true counterfactual and compared.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from src.features.offer_decomposer import hurdle_features
from src.models import hurdle_bunching_net as hbn
from src.models.nested_logit_bundle import economics, event_batch
from src.models.offer_optimizer import STRETCH_ANCHOR
from src.serving import Service
from src.utils import load_config, out_dir, read_json, seed_everything, write_json
from src.utils.logger import get_logger


@torch.no_grad()
def score_holdout(service: Service) -> pd.DataFrame:
    """Per holdout tier row: P_qual, window mass, expected excess and the no-offer probability."""
    cfg = service.cfg
    data_dir = out_dir(cfg, "data")
    trips = pd.read_parquet(data_dir / "trips.parquet")
    rows = hbn.tier_rows(cfg, trips, pd.read_parquet(data_dir / "baseline_scores.parquet"))
    rows = rows[rows.day >= cfg["data"]["holdout_start_day"]].sort_values(["trip_id", "tier"]).reset_index(drop=True)
    d = hbn.tensors(cfg, rows, service.residuals, service.device)
    out = service.hurdle(d["x"], d["segment"], d["shopper"], d["organic"])
    T = torch.as_tensor(rows["T"].to_numpy(), dtype=torch.float32, device=service.device)
    base = torch.as_tensor(rows.baseline.to_numpy(), dtype=torch.float32, device=service.device)
    window = torch.where(d["is_units"] > 0.5, torch.clamp(0.05 * T, min=1.0), 0.05 * T)
    rows["p_qual"] = torch.sigmoid(out["logit"]).cpu().numpy()
    rows["pi_bunch"] = torch.sigmoid(out["pi_logit"]).cpu().numpy()
    rows["excess_hat"] = hbn.excess_mean(out, d["is_units"]).cpu().numpy()
    rows["cdf_window"] = hbn.excess_cdf(out, window).cpu().numpy()
    mover = hurdle_features(torch.minimum(base, STRETCH_ANCHOR * T), T,
                            torch.as_tensor(rows.R.to_numpy(copy=True), dtype=torch.float32, device=service.device),
                            torch.as_tensor(rows.H.to_numpy(copy=True), dtype=torch.float32, device=service.device),
                            d["is_units"],
                            torch.as_tensor(rows.unit_price.to_numpy(copy=True), dtype=torch.float32, device=service.device),
                            cfg["economics"]["epsilon"])
    rows["excess_move"] = hbn.excess_mean(service.hurdle(mover, d["segment"], d["shopper"]), d["is_units"]).cpu().numpy()
    organic = np.zeros(len(rows))
    anchor = np.zeros(len(rows))
    for kind, flag in (("spend", 0.0), ("units", 1.0)):
        mask = rows.is_units.to_numpy() == flag
        o, a = service.residuals[kind].organic(T[mask], base[mask])
        organic[mask] = o.cpu().numpy()
        anchor[mask] = a.cpu().numpy()
    kappa = service.hurdle.kappa.cpu().numpy()[rows.is_units.to_numpy().astype(int)]
    rows["mover_start"] = anchor + kappa * np.clip(rows["T"].to_numpy() - anchor, 0, None)
    rows["p_organic"], rows["anchor"] = organic, anchor
    window_np = window.cpu().numpy()
    rows["p_window"] = rows.p_qual * rows.cdf_window
    upper = rows["T"] + window_np
    rows["in_window"] = ((rows.y >= rows["T"] - 1e-9) & np.where(rows.is_units > 0, rows.y < upper - 1e-9,
                                                                 rows.y <= upper)).astype(float)
    return rows


def trip_economics(cfg: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """Model and true incremental margin, reward and subsidised reward for every holdout trip."""
    margins = np.array([c["margin"] for c in cfg["data"]["categories"].values()])
    r = rows.copy()
    group = r.groupby("trip_id", sort=False)
    r["p"] = np.maximum(group.p_qual.cummin(), r.p_organic)
    for col, source in (("q", "p"), ("o", "p_organic")):
        r[col] = r[source] - r.groupby("trip_id", sort=False)[source].shift(-1).fillna(0)
    ceiling = (group["T"].shift(-1) - r["T"]).fillna(np.inf)
    counterfactual = np.where(r.tier == 1, (r.p - r.p_organic) * r.mover_start, 0.0)
    r["lift"] = (r.q - r.o) * (r["T"] + np.minimum(r.excess_move, ceiling)) - counterfactual
    r["exp_reward"] = r.q * r.R
    r["exp_subsidy"] = r.exp_reward * (r.baseline >= r["T"])
    r["exp_organic"] = np.minimum(r.o, r.q).clip(lower=0) * r.R
    r["paid"] = np.where(r.qualified > 0, r.R, 0.0)            # highest tier reached is paid
    r["paid_organic"] = np.where(r.y0_true >= r["T"], r.R, 0.0)
    trips = r.groupby("trip_id", sort=False).agg(
        segment=("segment", "first"), offer_type=("offer_type", "first"), unit_price=("unit_price", "first"),
        focal_category=("focal_category", "first"), y=("y", "first"), y0=("y0_true", "first"),
        lift=("lift", "sum"), reward=("exp_reward", "sum"), subsidy=("exp_subsidy", "sum"),
        organic_subsidy=("exp_organic", "sum"),
        paid=("paid", "last"), redeemed=("qualified", "max"))
    last_paid = r[r.qualified > 0].groupby("trip_id").R.last()
    trips["paid"] = last_paid.reindex(trips.index).fillna(0.0)
    trips["paid_organic"] = r[r.y0_true >= r["T"]].groupby("trip_id").R.last().reindex(trips.index).fillna(0.0)
    margin = np.where(trips.offer_type == "units", margins[trips.focal_category], cfg["economics"]["margin"])
    trips["gm_model"] = trips.lift * trips.unit_price * margin - trips.reward
    trips["gm_true"] = (trips.y - trips.y0) * trips.unit_price * margin - trips.paid
    return trips


def aggregate(frame: pd.DataFrame) -> dict:
    return {"trips": int(len(frame)), "redemption_rate": float(frame.redeemed.mean()),
            "delta_gm_model": float(frame.gm_model.mean()), "delta_gm_true": float(frame.gm_true.mean()),
            "osr_model": float(frame.subsidy.sum() / max(frame.reward.sum(), 1e-9)),
            "osr_probabilistic": float(frame.organic_subsidy.sum() / max(frame.reward.sum(), 1e-9)),
            "osr_true": float(frame.paid_organic.sum() / max(frame.paid.sum(), 1e-9)),
            "incremental_model": float((frame.lift * frame.unit_price).mean()),
            "incremental_true": float(((frame.y - frame.y0) * frame.unit_price).mean())}


def true_choice_model(service: Service):
    """A nested logit holding the generating parameters, to score decisions against."""
    cfg, truth = service.cfg, service.cfg["bundle_truth"]
    model = type(service.bundle)(len(service.families), affinity_min=cfg["economics"]["affinity_min"])
    segments = list(cfg["segments"].values())
    inverse = lambda v: torch.log(torch.expm1(torch.tensor(v, dtype=torch.float32)))
    with torch.no_grad():
        model.a_item.fill_(truth["alpha_base"] + truth["seg_offset"][0])
        model.a_seg_free.copy_(torch.tensor(truth["seg_offset"][1:]) - truth["seg_offset"][0])
        model.w_affinity.fill_(truth["affinity_weight"])
        model.raw_beta.copy_(inverse([s["beta"] for s in segments]))
        model.delta.copy_(torch.tensor([s["delta"] for s in segments]))
        model.raw_gamma.copy_(inverse(truth["gamma"]))
        model.raw_lambda.copy_(torch.logit(torch.tensor([truth["lambda_a"], truth["lambda_b"]])))
    return model.to(service.device).eval()


def bundle_report(service: Service) -> dict:
    """Holdout BCR and bundle margin under the fitted and under the generating parameters."""
    cfg, truth = service.cfg, service.cfg["bundle_truth"]
    events = pd.read_parquet(out_dir(cfg, "data") / "bundle_events.parquet")
    hold = events.iloc[int(len(events) * 0.8):]
    batch = event_batch(hold, service.device)
    batch["offered"] = torch.ones_like(batch["offered"])
    costs = torch.tensor([f["unit_costs"] for f in service.families], device=service.device)[batch["family"]]
    true_model = true_choice_model(service)
    with torch.no_grad():
        result = {}
        for name, model in (("model", service.bundle), ("true", true_model)):
            with_b = model(batch)[0].exp()
            without = model({**batch, "offered": torch.zeros_like(batch["offered"])})[0].exp()
            result[name] = economics(with_b, without, batch, costs)
        probs = service.bundle(batch)[0].exp()
        offered = torch.as_tensor(hold.offered.to_numpy(copy=True), device=service.device) > 0
        result["bundle_share_observed"] = float((hold[hold.offered == 1].choice >= 5).mean())
        result["bundle_share_predicted"] = float(probs[offered, 5:].sum(1).mean())
    estimates = service.bundle.parameters_dict()
    recovery = {"lambda_a": [truth["lambda_a"], estimates["lambda_a"]],
                "lambda_b": [truth["lambda_b"], estimates["lambda_b"]],
                "gamma_friction": [truth["gamma"], estimates["gamma"]],
                "affinity_weight": [truth["affinity_weight"], estimates["affinity_weight"]]}
    for i, (name, seg) in enumerate(cfg["segments"].items()):
        recovery[f"beta[{name}]"] = [seg["beta"], estimates["beta"][i]]
        recovery[f"delta[{name}]"] = [seg["delta"], estimates["delta"][i]]
    result["parameter_recovery"] = {k: {"true": v[0], "estimated": v[1]} for k, v in recovery.items()}
    return result


def evaluate(cfg: dict) -> dict:
    log = get_logger("evaluation", cfg=cfg)
    seed_everything(cfg["seed"])
    metrics_dir = out_dir(cfg, "metrics")
    service = Service(cfg)
    rows = score_holdout(service)
    rows.to_parquet(out_dir(cfg, "data") / "holdout_scores.parquet", index=False)

    by_tier = rows.groupby(["offer_type", "tier"])[["p_window", "in_window"]].mean()
    counts = rows.groupby(["offer_type", "tier"]).size()
    gaps = (by_tier.p_window - by_tier.in_window).abs()
    hurdle = {
        "bce": float((gaps * counts).sum() / counts.sum()),
        "bce_pooled": float(abs(rows.p_window.mean() - rows.in_window.mean())),
        "window_share_observed": float(rows.in_window.mean()), "window_share_predicted": float(rows.p_window.mean()),
        "auc": float(roc_auc_score(rows.qualified, rows.p_qual)),
        "brier": float(((rows.p_qual - rows.qualified) ** 2).mean()),
        "excess_mae": float(np.abs(rows.excess_hat - (rows.y - rows["T"]))[rows.qualified > 0].mean()),
        "bce_by_offer_tier": {f"{a}_tier{b}": float(v) for (a, b), v in gaps.items()}}

    trips = trip_economics(cfg, rows)
    table = []
    for (segment, kind), frame in trips.groupby(["segment", "offer_type"]):
        table.append({"segment": service.segments[segment], "offer_type": kind, **aggregate(frame)})
    pd.DataFrame(table).to_csv(metrics_dir / "segment_incrementality.csv", index=False)

    bundle = bundle_report(service)
    summary = {
        "holdout_start_day": cfg["data"]["holdout_start_day"], "device": service.device.type,
        "hurdle": hurdle, "overall": aggregate(trips),
        "by_segment": {service.segments[s]: aggregate(f) for s, f in trips.groupby("segment")},
        "by_offer_type": {k: aggregate(f) for k, f in trips.groupby("offer_type")},
        "bundle": bundle, "baseline": read_json(metrics_dir / "baseline_metrics.json"),
        "kpis": {"bce": hurdle["bce"], "osr": aggregate(trips)["osr_model"],
                 "delta_gm": aggregate(trips)["delta_gm_model"],
                 "bcr": bundle["model"]["bcr"]}}
    write_json(metrics_dir / "evaluation_summary.json", summary)

    optimized = []
    for segment in [None] + service.segments:
        for request in ({"offer_type": "spend"}, {"offer_type": "spend", "n_tiers": 3},
                        {"offer_type": "units", "category": "Snacks"}):
            optimized.append(service.optimize({**request, "segment": segment}))
    write_json(metrics_dir / "optimization_results.json", optimized)
    log.info("kpis %s", summary["kpis"])
    return summary


if __name__ == "__main__":
    evaluate(load_config())
