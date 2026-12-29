"""Every model against simpler alternatives, stage by stage, on the same holdout.

``python -m src.model_comparison`` writes ``outputs/metrics/model_comparison.json``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from src.flow import BASKETS, BCR_LIMIT, LADDERS, FlowBuilder
from src.models import hurdle_bunching_net as hbn
from src.models import nested_logit_bundle as nlb
from src.models.baseline_estimator import load_residuals
from src.utils import load_config, out_dir, read_json, seed_everything, write_json
from src.utils.logger import get_logger


def regression(y, prediction) -> dict:
    error = y - prediction
    return {"mae": float(np.abs(error).mean()), "rmse": float(np.sqrt((error**2).mean())),
            "r2": float(1 - (error**2).mean() / y.var()), "bias": float(-error.mean())}


def baselines(trips, shoppers, scores, start) -> list[dict]:
    control = trips.offer_type == "control"
    train, test = control & (trips.day < start), control & (trips.day >= start)
    spend = trips.spend.to_numpy()
    who = shoppers.iloc[trips.shopper_id[test].to_numpy()]
    segment_mean = trips[train].groupby("segment").spend.mean()
    models = {"Segment average": segment_mean.loc[trips.segment[test]].to_numpy(),
              "Shopper historical mean": who.hist_mean_spend.to_numpy(),
              "XGBoost (used)": scores.b0_spend[test].to_numpy()}
    return [{"model": name, **regression(spend[test], p)} for name, p in models.items()]


def calibration_error(y, p, bins=15) -> float:
    groups = pd.qcut(p, bins, duplicates="drop", labels=False)
    frame = pd.DataFrame({"g": groups, "y": y, "p": p}).groupby("g")
    return float((np.abs(frame.y.mean() - frame.p.mean()) * frame.size()).sum() / len(y))


def reward_violations(predict, rows) -> float:
    """Share of rows whose predicted probability falls when the reward is doubled."""
    richer = rows.assign(R=rows.R * 2)
    return float((predict(richer) < predict(rows) - 1e-6).mean())


def qualification(cfg, builder, rows) -> tuple[list[dict], np.ndarray]:
    service, device = builder.service, builder.service.device
    start = cfg["data"]["holdout_start_day"]
    train, test = rows[rows.day < start], rows[rows.day >= start].reset_index(drop=True)
    residuals = load_residuals(cfg, device)

    def design(frame):
        d = hbn.tensors(cfg, frame, residuals, device)
        segment = np.eye(4)[frame.segment.to_numpy()]
        return np.column_stack([d["x"].cpu().numpy(), segment]), d

    X_train, _ = design(train)
    y_train, y = train.qualified.to_numpy(), test.qualified.to_numpy()

    def net(model, floor):
        @torch.no_grad()
        def predict(frame):
            d = hbn.tensors(cfg, frame, residuals, device)
            out = model(d["x"], d["segment"], d["shopper"], d["organic"] if floor else None)
            return torch.sigmoid(out["logit"]).cpu().numpy()
        return predict

    logistic = LogisticRegression(max_iter=2000).fit(X_train, y_train)
    boosted = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, tree_method="hist",
                                device=device.type, random_state=cfg["seed"]).fit(X_train, y_train)
    boosted.set_params(device="cpu")
    seed_everything(cfg["seed"])
    plain, _, _ = hbn.fit(cfg, train, device, use_floor=False)

    def floor_only(frame):
        d = hbn.tensors(cfg, frame, residuals, device)
        return d["organic"].cpu().numpy()

    models = [("No-offer floor only", floor_only),
              ("Logistic regression", lambda f: logistic.predict_proba(design(f)[0])[:, 1]),
              ("XGBoost classifier", lambda f: boosted.predict_proba(design(f)[0])[:, 1]),
              ("Hurdle net, pure sigmoid (spec)", net(plain.eval(), False)),
              ("Hurdle net with floor (used)", net(service.hurdle, True))]
    report, chosen = [], None
    for name, predict in models:
        p = np.clip(predict(test), 1e-6, 1 - 1e-6)
        report.append({"model": name, "auc": float(roc_auc_score(y, p)), "brier": float(((p - y) ** 2).mean()),
                       "log_loss": float(log_loss(y, p)), "calibration_error": calibration_error(y, p),
                       "reward_violations": reward_violations(predict, test)})
        chosen = p
    return report, chosen


def bunching(rows, scored, start) -> list[dict]:
    """Excess above the threshold and the mass just above it, for spend hurdles."""
    train = rows[(rows.day < start) & (rows.qualified > 0) & (rows.is_units == 0)]
    test = scored[scored.is_units == 0]
    qualified = test.qualified > 0
    excess = (test.y - test["T"]).to_numpy()
    observed = float(test.in_window.mean())
    shape, _, scale = stats.gamma.fit(np.clip(train.y - train["T"], 1e-3, None), floc=0)
    width = 0.05 * test["T"].to_numpy()
    share = (train.y - train["T"] <= 0.05 * train["T"]).groupby(train.segment).mean()
    mean = (train.y - train["T"]).groupby(train.segment).mean()
    options = [("Segment empirical average", mean.loc[test.segment].to_numpy(), share.loc[test.segment].to_numpy()),
               ("Single Gamma", np.full(len(test), shape * scale), stats.gamma.cdf(width, shape, scale=scale)),
               ("HalfNormal + Gamma mixture (used)", test.excess_hat.to_numpy(), test.cdf_window.to_numpy())]
    report = []
    for name, expected, inside in options:
        predicted = float((test.p_qual.to_numpy() * inside).mean())
        report.append({"model": name, "excess_mae": float(np.abs(expected - excess)[qualified].mean()),
                       "window_predicted": predicted, "window_observed": observed,
                       "window_error": abs(predicted - observed)})
    return report


def choice(cfg, builder) -> list[dict]:
    service, device = builder.service, builder.service.device
    events = pd.read_parquet(out_dir(cfg, "data") / "bundle_events.parquet")
    cut = int(len(events) * 0.8)
    train_frame, test_frame = events.iloc[:cut], events.iloc[cut:]
    train, test = nlb.event_batch(train_frame, device), nlb.event_batch(test_frame, device)
    costs = torch.tensor([f["unit_costs"] for f in service.families], device=device)[test["family"]]
    observed = float((test_frame[test_frame.offered == 1].choice >= 5).mean())
    offered = test["offered"] > 0.5

    seed_everything(cfg["seed"])
    mnl = nlb.NestedLogitBundle(len(service.families), affinity_min=cfg["economics"]["affinity_min"]).to(device)
    with torch.no_grad():
        mnl.raw_lambda.fill_(30.0)            # sigmoid(30) = 1: no nesting
    mnl.raw_lambda.requires_grad_(False)
    nlb.fit(cfg, mnl, train)

    keys = ["segment", "family_id", "offered"]
    counts = train_frame.groupby(keys + ["choice"]).size().unstack(fill_value=0) + 1.0
    shares = counts.div(counts.sum(1), axis=0).reindex(columns=range(7), fill_value=1e-9)
    looked = shares.loc[pd.MultiIndex.from_frame(test_frame[keys])].to_numpy()
    picked = looked[np.arange(len(test_frame)), test_frame.choice.to_numpy()]
    report = [{"model": "Segment x family shares", "nll": float(-np.log(picked).mean()),
               "bundle_share_predicted": float(looked[test_frame.offered.to_numpy() == 1, 5:].sum(1).mean()),
               "bcr": None, "delta_gm": None}]
    with torch.no_grad():
        for name, model in (("Multinomial logit", mnl.eval()), ("Nested logit (used)", service.bundle),
                            ("Synthetic truth", builder.truth_model)):
            everyone = {**test, "offered": torch.ones_like(test["offered"])}
            with_bundle = model(everyone)[0].exp()
            without = model({**test, "offered": torch.zeros_like(test["offered"])})[0].exp()
            result = nlb.economics(with_bundle, without, everyone, costs)
            report.append({"model": name, "nll": float(nlb.mean_nll(model, test)),
                           "bundle_share_predicted": float(model(test)[0].exp()[offered, 5:].sum(1).mean()),
                           "bcr": result["bcr"], "delta_gm": result["delta_gm"]})
    for row in report:
        row["bundle_share_observed"] = observed
    return report


def incrementality(cfg, trips, scores, start) -> list[dict]:
    """Extra dollars of spend per exposed spend-offer trip on the holdout: estimators against the truth."""
    test = trips.day >= start
    exposed = test & trips.offer_type.isin(["multi_tier", "spend"])
    control = test & (trips.offer_type == "control")
    frame, base = trips[exposed], scores.b0_spend[exposed].to_numpy()
    redeemed = frame.y.to_numpy() >= frame.T1.to_numpy()
    model = read_json(out_dir(cfg, "metrics") / "evaluation_summary.json")["by_offer_type"]
    weights = frame.offer_type.value_counts(normalize=True)
    estimates = [
        ("Credit redeemers' spend above baseline", float(((frame.y.to_numpy() - base) * redeemed).mean())),
        ("Exposed spend minus model baseline", float((frame.y.to_numpy() - base).mean())),
        ("Mover-based estimator (used)", float(sum(model[k]["incremental_model"] * w for k, w in weights.items()))),
        ("Randomized control difference", float(frame.spend.mean() - trips[control].spend.mean()))]
    truth = float((frame.y - frame.y0_true).mean())
    return [{"model": n, "estimate": v, "truth": truth, "error": v - truth} for n, v in estimates]


def decisions(builder) -> list[dict]:
    """Launch / reject rules applied to every candidate offer and segment, scored with the true margin."""
    service = builder.service
    offers = [{"type": "multi_tier", "tiers": [{"threshold": t, "reward": r} for t, r in ladder]} for ladder in LADDERS]
    offers += [{"type": "basket", "category": c, "min_units": n, "discount_pct": z} for c, n, z in BASKETS]
    offers += [{"type": "bundle", "family_id": f["family_id"]} for f in service.families]
    cases = []
    for offer in offers:
        for segment in service.segments:
            case = builder._evaluate(offer, segment)
            bundle = offer["type"] == "bundle"
            truth = (builder._true_bundle if bundle else builder._true_hurdle)(offer, segment)
            uptake = case["out"]["p_bundle"] if bundle else case["out"]["tiers"][0]["p_qual"]
            cases.append({"model": case["out"]["delta_gm"], "passes": case["passes"], "uptake": uptake,
                          "truth": truth["delta_gm"]})
    cases = pd.DataFrame(cases)
    rules = [("Launch everything", np.ones(len(cases), bool)), ("Launch if uptake >= 25%", cases.uptake >= 0.25),
             ("Launch if model margin > 0", cases.model > 0),
             ("Model margin > 0 and guardrails (used)", (cases.model > 0) & cases.passes),
             ("Perfect foresight", cases.truth > 0)]
    report = []
    for name, launch in rules:
        launch = np.asarray(launch)
        won = cases.truth > 0
        report.append({"model": name, "cases": len(cases), "launched": int(launch.sum()),
                       "accuracy": float((launch == won).mean()),
                       "precision": float(won[launch].mean()) if launch.any() else 0.0,
                       "true_margin": float(cases.truth[launch].sum())})
    return report


def compare(cfg: dict) -> dict:
    log = get_logger("comparison", cfg=cfg)
    seed_everything(cfg["seed"])
    data = out_dir(cfg, "data")
    trips = pd.read_parquet(data / "trips.parquet")
    shoppers = pd.read_parquet(data / "shoppers.parquet")
    scores = pd.read_parquet(data / "baseline_scores.parquet")
    start = cfg["data"]["holdout_start_day"]
    builder = FlowBuilder()
    rows = hbn.tier_rows(cfg, trips, scores)
    qualification_report, _ = qualification(cfg, builder, rows)
    result = {"baseline": baselines(trips, shoppers, scores, start), "qualification": qualification_report,
              "bunching": bunching(rows, pd.read_parquet(data / "holdout_scores.parquet"), start),
              "choice": choice(cfg, builder), "incrementality": incrementality(cfg, trips, scores, start),
              "decision": decisions(builder)}
    write_json(out_dir(cfg, "metrics") / "model_comparison.json", result)
    for stage, table in result.items():
        for row in table:
            log.info("%s %s", stage, {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
    return result


if __name__ == "__main__":
    compare(load_config())
