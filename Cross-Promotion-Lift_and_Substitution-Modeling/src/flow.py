"""End-to-end flow of individual promotions, with the metrics produced at every stage.

One builder feeds the workbench tab, ``outputs/metrics/flow_examples.json`` and the README
section, so all three show the same numbers.  ``python -m src.flow [--update-readme]``

Examples are picked by fixed rules that use model estimates only, never the ground truth.
The truth is used afterwards to check each decision.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.evaluate import errors, true_net
from src.models.common import expected_units
from src.serving import PromoEngine
from src.utils import ROOT, get_logger, load_config, out_dir, read_json, write_json

START, END = "<!-- flows:start -->", "<!-- flows:end -->"
STAGES = ["Data", "Dual graph", "Bayesian model", "Holdout forecast", "Campaign simulation", "Decision"]
FLOW_TYPES = {
    "approve": ("Approved promotion", "Approve",
                "the two highest risk-adjusted scores among approved single-SKU promotions"),
    "cannibal": ("Cannibalization trap", "Cannibal",
                 "the two largest expected losses where cannibalization is the main driver"),
    "subsidy": ("Discount-subsidy rejection", "Subsidy",
                "the two largest expected losses where the discount subsidy is the main driver"),
    "multi": ("Multi-SKU campaign", "Multi",
              "rival brands promoted together, and a complement bundle, both at 25%"),
}
MODELS = ["Bayesian", "Ridge", "Poisson"]


def num(value: float, digits: int = 1) -> str:
    return f"{value:,.{digits}f}"


def signed(value: float, digits: int = 1) -> str:
    return f"{value:+,.{digits}f}"


class FlowBuilder:
    def __init__(self, engine: PromoEngine | None = None):
        self.engine = engine or PromoEngine()
        cfg = self.cfg = self.engine.cfg
        data, models = out_dir(cfg, "data"), out_dir(cfg, "models")
        panel = pd.read_csv(data / "panel.csv")
        n = len(self.engine.skus)
        self.train_weeks = cfg["data"]["train_weeks"]
        self.units = panel.units.to_numpy().reshape(-1, n).astype(float)
        self.depth = panel.discount_depth.to_numpy().reshape(-1, n)
        holiday = panel.holiday.to_numpy().reshape(-1, n)[:, 0]
        self.baskets = pd.read_csv(data / "baskets.csv")
        self.truth = dict(np.load(data / "ground_truth.npz"))
        base = np.load(models / "baselines.npz")
        self.ridge_gamma = base["ridge_gamma"]
        from src.data_generator import controls_matrix

        test = slice(self.train_weeks, None)
        controls = controls_matrix(holiday.astype(bool))
        self.pred = {"Bayesian": expected_units(self.engine.draws, self.engine.graph, np.log1p(-self.depth[test]),
                                                self.depth[test] / cfg["data"]["ref_depth"], controls[test]),
                     "Ridge": base["ridge_pred"][test], "Poisson": base["poisson_pred"][test]}
        self.actual = self.units[test]
        self.summary = self.engine.summary_table().set_index("parameter")
        self.vif = self.engine.metrics("graph_vif_diagnostics")
        self.calendar = self.engine.optimize_calendar()
        for row in self.calendar:
            campaign = {row["sku_id"]: row["discount_depth"]}
            row["driver"] = self.engine.simulate(campaign)["rejection_driver"]
            row["true_net"] = true_net(self.engine, self.truth, campaign)

    # ---- example selection -------------------------------------------------------------
    def examples(self) -> list[tuple[str, int, dict[str, float]]]:
        approved = [r for r in self.calendar if r["verdict"] == "APPROVE"]
        losses = {k: sorted((r for r in self.calendar if r["driver"] == d), key=lambda r: r["expected_net_profit"])
                  for k, d in (("cannibal", "cannibalization"), ("subsidy", "discount subsidy"))}
        picks = {"approve": approved[:2], **{k: v[:2] for k, v in losses.items()}}
        out = [(kind, n, {r["sku_id"]: r["discount_depth"]}) for kind, rows in picks.items()
               for n, r in enumerate(rows, 1)]
        trap, best = losses["cannibal"][0]["sku_id"], approved[0]["sku_id"]
        rival = self.engine.sku_graph(trap)["affects_as_substitute"][0]["sku_id"]
        partner = self.engine.sku_graph(best)["affects_as_complement"][0]["sku_id"]
        out += [("multi", 1, {trap: 0.25, rival: 0.25}), ("multi", 2, {best: 0.25, partner: 0.25})]
        return out

    # ---- stages ------------------------------------------------------------------------
    def _affected(self, positions: list[int]) -> list[int]:
        """Promoted SKUs plus every SKU whose neighbourhood contains one of them."""
        g = self.engine.graph
        hit = (g["sub_adj"] | g["comp_adj"])[:, positions].any(axis=1)
        return sorted(set(positions) | set(np.flatnonzero(hit).tolist()))

    def _data(self, ids: list[int]) -> tuple[str, list]:
        train_units, train_depth = self.units[:self.train_weeks], self.depth[:self.train_weeks]
        rows = []
        for i in ids:
            sku = self.engine.skus.iloc[i]
            on = train_depth[:, i] > 0
            rows += [(f"{sku['name']}: regular price / unit cost", f"{sku.price_reg:.2f} / {sku.unit_cost:.2f}"),
                     (f"{sku['name']}: promo weeks in training", f"{int(on.sum())} of {self.train_weeks}"),
                     (f"{sku['name']}: mean units, promo vs regular weeks",
                      f"{train_units[on, i].mean():.0f} vs {train_units[~on, i].mean():.0f}"),
                     (f"{sku['name']}: receipts containing it",
                      f"{int((self.baskets.sku_id == sku.sku_id).sum()):,}")]
        return f"{self.train_weeks} weeks of POS history and receipt baskets", rows

    def _graph(self, ids: list[int]) -> tuple[str, list]:
        g = self.engine.graph
        rows, total = [], 0
        for i in ids:
            name = self.engine.skus["name"][i]
            learned = g["sub_adj"][i] | g["comp_adj"][i]
            actual = (self.truth["gamma_sub"][i] != 0) | (self.truth["gamma_comp"][i] != 0)
            reverse = int((g["sub_adj"] | g["comp_adj"])[:, i].sum())
            total += reverse
            rows += [(f"{name}: substitutes / complements", f"{g['sub_adj'][i].sum()} / {g['comp_adj'][i].sum()}"),
                     (f"{name}: SKUs it can affect", str(reverse)),
                     (f"{name}: neighbour precision / recall vs truth",
                      f"{(learned & actual).sum() / max(learned.sum(), 1):.0%} / "
                      f"{(learned & actual).sum() / max(actual.sum(), 1):.0%}"),
                     (f"{name}: max VIF, all promos then neighbours",
                      f"{self.vif['per_sku_max_before'][i]:.1f} then {self.vif['per_sku_max_after'][i]:.1f}")]
        return f"{total} SKU links can carry this campaign's spillover", rows

    def _model(self, ids: list[int]) -> tuple[str, list]:
        g, rows, rhats = self.engine.graph, [], []
        wrong_ridge, outgoing = 0, []
        for i in ids:
            name = self.engine.skus["name"][i]
            beta = self.engine.draws["beta"][:, i]
            rows.append((f"{name}: price elasticity, estimate (90%) vs truth",
                         f"{beta.mean():.2f} ({np.percentile(beta, 5):.2f} to {np.percentile(beta, 95):.2f}) "
                         f"vs {self.truth['beta'][i]:.2f}"))
            rhats.append(self.summary.r_hat[f"beta[{i}]"])
            for kind, sign in (("sub", -1), ("comp", 1)):
                targets, sources = g[f"{kind}_edges"]
                edges = np.flatnonzero(sources == i)
                if not len(edges):
                    continue
                estimate = self.engine.gamma[kind][:, targets[edges], i].mean(0)
                truth = self.truth[f"gamma_{kind}"][targets[edges], i]
                outgoing.extend(np.abs(estimate - truth))
                wrong_ridge += int((np.sign(self.ridge_gamma[targets[edges], i]) == -sign).sum())
                rhats += [self.summary.r_hat[f"gamma_{kind}[{e}]"] for e in edges]
                label = "cannibalization" if kind == "sub" else "halo"
                rows.append((f"{name}: mean {label} it causes, estimate vs truth ({len(edges)} links)",
                             f"{estimate.mean():.3f} vs {truth.mean():.3f}"))
        rows += [("Cross-effect MAE on these links", num(float(np.mean(outgoing)), 3)),
                 ("Wrong-sign links: Bayesian / ridge", f"0 / {wrong_ridge}"),
                 ("Worst R-hat of these parameters", num(float(max(rhats)), 2))]
        return f"sign-constrained posterior; ridge gets {wrong_ridge} of these signs wrong", rows

    def _holdout(self, ids: list[int]) -> tuple[str, list]:
        affected = self._affected(ids)
        mask = np.zeros_like(self.actual, dtype=bool)
        mask[:, affected] = True
        scores = {m: errors(self.actual, self.pred[m], mask) for m in MODELS}
        rows = [("SKUs scored (promoted and affected)", str(len(affected)))]
        rows += [(f"{m}: RMSE / MAE / WAPE",
                  f"{s['rmse']:.1f} / {s['mae']:.1f} / {s['wape']:.1%}") for m, s in scores.items()]
        best = min(MODELS, key=lambda m: scores[m]["rmse"])
        return f"weeks {self.train_weeks + 1} to 156, lowest RMSE: {best}", rows

    def _simulation(self, campaign: dict) -> tuple[str, list, dict]:
        out = self.engine.simulate(campaign)
        rows = [(f"Margin: {name}", signed(out["margin"][key]["mean"])) for key, name in (
            ("incremental", "incremental units"), ("subsidy", "discount subsidy"),
            ("cannibalization", "cannibalization"), ("halo", "halo"), ("spillover", "residual spillover"))]
        net = out["net_profit"]
        rows += [("Net margin change per week (90%)",
                  f"{signed(net['mean'])} ({signed(net['p05'])} to {signed(net['p95'])})"),
                 ("Promoted unit lift", f"{out['promoted_lift_pct']:.0%}"),
                 ("Units: promoted / cannibalized / halo",
                  " / ".join(signed(out["units"][k]["mean"], 0)
                             for k in ("promoted_lift", "cannibalization", "halo")))]
        return f"expected net margin {signed(net['mean'], 0)} per week", rows, out

    def _decision(self, campaign: dict, out: dict) -> tuple[str, list, dict]:
        actual = true_net(self.engine, self.truth, campaign)
        approved = out["verdict"] == "APPROVE"
        correct = approved == (actual > 0)
        rows = [("P(net margin change > 0)", f"{out['prob_positive']:.2f} (threshold "
                                              f"{self.cfg['business']['tau_prob']:.2f})"),
                ("Verdict", out["verdict"]),
                ("Main reason if rejected", out["rejection_driver"] or "not applicable"),
                ("Net margin change under ground truth", signed(actual)),
                ("Decision agrees with ground truth", "yes" if correct else "no")]
        result = {"verdict": out["verdict"], "prob_positive": out["prob_positive"],
                  "expected_net": out["net_profit"]["mean"], "true_net": actual, "correct": bool(correct)}
        reason = out["rejection_driver"]
        return out["verdict"] + (f", mainly {reason}" if reason else ""), rows, result

    def build(self, kind: str, number: int, campaign: dict[str, float]) -> dict:
        ids = [self.engine.position(s) for s in campaign]
        sim_summary, sim_rows, out = self._simulation(campaign)
        decision_summary, decision_rows, result = self._decision(campaign, out)
        parts = [self._data(ids), self._graph(ids), self._model(ids), self._holdout(ids),
                 (sim_summary, sim_rows), (decision_summary, decision_rows)]
        title = " + ".join(f"{self.engine.skus['name'][i]} at {d:.0%} off" for i, d in zip(ids, campaign.values()))
        return {"slug": f"{kind}_{number}", "type": kind, "number": number, "label":
                f"{FLOW_TYPES[kind][1]} {number}", "title": title, "campaign": campaign,
                "stages": [{"stage": i + 1, "name": STAGES[i], "summary": s, "metrics": [list(r) for r in rows]}
                           for i, (s, rows) in enumerate(parts)],
                "result": result}

    # ---- overall metrics ---------------------------------------------------------------
    def overall(self) -> list[list[str]]:
        report = self.engine.metrics("evaluation_report")
        conv = self.engine.metrics("convergence")
        data = read_json(out_dir(self.cfg, "data") / "data_summary.json")
        acc, rec, vif = report["accuracy"], report["recovery"], self.vif
        names = {"Bayesian": "bayesian", "Ridge": "ridge", "Poisson": "poisson"}
        rows = [(1, "SKUs / weeks / receipts", f"{data['n_sku']} / {data['n_weeks']} / {data['n_baskets']:,}"),
                (1, "Share of SKU-weeks on promotion", f"{data['promo_rate']:.1%}"),
                (2, "Substitute edges: precision / recall",
                 f"{vif['sub_edges']['precision']:.0%} / {vif['sub_edges']['recall']:.0%}"),
                (2, "Complement edges: precision / recall",
                 f"{vif['comp_edges']['precision']:.0%} / {vif['comp_edges']['recall']:.0%}"),
                (2, "Max VIF, all promos then neighbours",
                 f"{vif['before']['max']:.1f} then {vif['after']['max']:.1f}"),
                (3, "Max R-hat / min ESS / divergences",
                 f"{conv.get('max_rhat', 'n/a')} / {conv.get('min_ess_bulk', 'n/a')} / "
                 f"{conv.get('divergences', 'n/a')}"),
                (3, "Price elasticity R² / RMSE",
                 f"{report['beta_recovery']['r2']:.2f} / {report['beta_recovery']['rmse']:.3f}")]
        for kind, label in (("sub", "Substitute"), ("comp", "Complement")):
            ours, theirs = rec["bayesian"][kind], rec["ridge"][kind]
            rows.append((3, f"{label} effects, sign accuracy: Bayesian / ridge",
                         f"{ours['sign_accuracy']:.1%} / {theirs['sign_accuracy']:.1%}"))
            rows.append((3, f"{label} effects, RMSE: Bayesian / ridge",
                         f"{ours['rmse']:.3f} / {theirs['rmse']:.3f}"))
        for segment, label in (("all", "all weeks"), ("solo_promo", "solo-promo"), ("co_promo", "co-promo")):
            rows.append((4, f"Holdout RMSE, {label}: Bayesian / ridge / Poisson",
                         " / ".join(f"{acc[names[m]][segment]['rmse']:.2f}" for m in MODELS)))
        drivers = [r["driver"] for r in self.calendar]
        approve = np.array([r["verdict"] == "APPROVE" for r in self.calendar])
        profitable = np.array([r["true_net"] > 0 for r in self.calendar])
        estimate = np.array([r["expected_net_profit"] for r in self.calendar])
        actual = np.array([r["true_net"] for r in self.calendar])
        rows += [(5, "Single-SKU promotions simulated (best depth each)", str(len(self.calendar))),
                 (5, "Expected net margin: MAE / correlation vs truth",
                  f"{np.abs(estimate - actual).mean():.1f} / {np.corrcoef(estimate, actual)[0, 1]:.3f}"),
                 (6, "Approved / rejected for cannibalization / rejected for subsidy",
                  f"{int(approve.sum())} / {drivers.count('cannibalization')} / "
                  f"{drivers.count('discount subsidy')}"),
                 (6, "Approvals that are truly profitable",
                  f"{int((approve & profitable).sum())} of {int(approve.sum())}"),
                 (6, "Profitable promotions rejected",
                  f"{int((~approve & profitable).sum())} of {int(profitable.sum())}"),
                 (6, "Decisions that agree with ground truth", f"{np.mean(approve == profitable):.0%}")]
        return [[f"{s}. {STAGES[s - 1]}", metric, value] for s, metric, value in rows]

    def run(self) -> dict:
        return {"overall": self.overall(), "flows": [self.build(*example) for example in self.examples()]}


# ---- README ----------------------------------------------------------------------------
def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    return lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]


def mermaid(flow: dict) -> list[str]:
    nodes = [f'  s{s["stage"]}["{s["stage"]}. {s["name"]}<br/>{s["summary"]}"]' for s in flow["stages"]]
    return ["```mermaid", "flowchart TD", *nodes, "  s1 --> s2 --> s3 --> s4 --> s5 --> s6", "```"]


def walkthrough(flow: dict) -> list[str]:
    """The six stages of one example as plain numbered sentences."""
    def value(stage: int, key: str) -> str:
        return " and ".join(v for name, v in flow["stages"][stage - 1]["metrics"] if key in name)

    res = flow["result"]
    reason = value(6, "Main reason")
    outcome = "approved" if res["verdict"] == "APPROVE" else f"rejected, mainly because of the {reason}"
    return [f"1. **Data:** promoted in {value(1, 'promo weeks')} training weeks; mean units in promotion versus "
            f"regular weeks were {value(1, 'mean units')}.",
            f"2. **Graph:** {value(2, 'SKUs it can affect')} linked SKUs can feel this campaign.",
            f"3. **Model:** price elasticity (estimate vs truth) is {value(3, 'price elasticity')}; cross-effect "
            f"error on these links is {value(3, 'Cross-effect MAE')}.",
            f"4. **Forecast:** Bayesian RMSE / MAE / WAPE on the affected SKUs is {value(4, 'Bayesian:')}, against "
            f"{value(4, 'Ridge:')} for ridge.",
            f"5. **Simulation (weekly margin):** incremental {value(5, 'Margin: incremental')}, subsidy "
            f"{value(5, 'Margin: discount')}, "
            f"cannibalization {value(5, 'Margin: cannibalization')}, halo {value(5, 'Margin: halo')}; net "
            f"{value(5, 'Net margin change')}.",
            f"6. **Decision:** {outcome} (P(gain) = {res['prob_positive']:.2f}). Under the true parameters the net "
            f"change is {signed(res['true_net'])}, so the call is {'right' if res['correct'] else 'wrong'}."]


def examples_table(flows: list[dict]) -> list[list[str]]:
    return [[FLOW_TYPES[f["type"]][0], f["title"], signed(f["result"]["expected_net"]),
             f"{f['result']['prob_positive']:.2f}", f["result"]["verdict"], signed(f["result"]["true_net"]),
             "yes" if f["result"]["correct"] else "no"] for f in flows]


EXAMPLE_HEADERS = ["Flow", "Campaign", "Expected net margin", "P(>0)", "Verdict", "Truth", "Agrees"]


def readme_section(result: dict) -> str:
    lines = ["## End-to-end flows", "",
             "Generated by `python -m src.flow --update-readme`; the same numbers appear in the "
             "**End-to-End Flow** tab and in `outputs/metrics/flow_examples.json`. Margins are weekly, in "
             "currency units. Examples are chosen from model estimates only; ground truth is used afterwards "
             "to check each decision. The selection rules pick the clearest cases, so agreement on these examples "
             "is higher than across all promotions (see the last row of the overall table).", "",
             "```mermaid", "flowchart LR",
             "  " + " --> ".join(f's{i}["{i}. {name}"]' for i, name in enumerate(STAGES, 1)), "```", "",
             "### Overall metrics by stage", "", *_table(["Stage", "Metric", "Value"], result["overall"]), "",
             "### All examples", "", *_table(EXAMPLE_HEADERS, examples_table(result["flows"])), ""]
    for kind, (name, _, rule) in FLOW_TYPES.items():
        lines += [f"### Flow: {name.lower()}", "", f"Selection rule: {rule}.", ""]
        for flow in (f for f in result["flows"] if f["type"] == kind):
            lines += [f"#### Example {flow['number']}: {flow['title']}", "", *mermaid(flow), "",
                      *walkthrough(flow), "",
                      "<details><summary>Metrics at each stage</summary>", ""]
            for stage in flow["stages"]:
                lines += [f"**Stage {stage['stage']}: {stage['name']}**", "",
                          *_table(["Metric", "Value"], stage["metrics"]), ""]
            lines += ["</details>", "", f"![{flow['label']}](outputs/screenshots/flow_{flow['slug']}.png)", ""]
    return "\n".join(lines)


def update_readme(section: str, start: str = START, end: str = END) -> None:
    """Replace the text between two marker comments in README.md."""
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    head, rest = text.split(start, 1)
    path.write_text(f"{head}{start}\n{section}\n{end}{rest.split(end, 1)[1]}", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update-readme", action="store_true")
    args = parser.parse_args()
    cfg = load_config()
    result = FlowBuilder(PromoEngine(cfg)).run()
    write_json(out_dir(cfg, "metrics") / "flow_examples.json", result)
    if args.update_readme:
        update_readme(readme_section(result))
    log = get_logger(cfg, "flow")
    for flow in result["flows"]:
        log.info("%-11s %s -> %s (truth %+.1f, agrees=%s)", flow["label"], flow["title"], flow["result"]["verdict"],
                 flow["result"]["true_net"], flow["result"]["correct"])


if __name__ == "__main__":
    main()
