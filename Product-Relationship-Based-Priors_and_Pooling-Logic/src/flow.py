r"""End-to-end flow of individual SKUs, with the metrics produced at every stage.

One builder feeds the workbench tab, ``outputs/metrics/flow_examples.json`` and the
README section, so they always show the same numbers.

``python -m src.flow [--update-readme]``

Examples are chosen by a fixed rule that uses model estimates only (never the truth):
warm SKUs at the 10th and 90th percentile of the Graph-CAR posterior mean elasticity,
cold-start SKUs at the 25th and 75th.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.evaluation.evaluator import TrueDemand, forecast_metrics, hdi, predict_rows
from src.evaluation.model_comparison import compare
from src.models.endogeneity import pooled_elasticities, residuals
from src.serving import PricingEngine
from src.utils.config import ROOT, load_config, out_dir
from src.utils.gpu_utils import configure_env

START, END = "<!-- flows:start -->", "<!-- flows:end -->"


class FlowBuilder:
    def __init__(self, engine: PricingEngine):
        self.engine = engine
        cfg = engine.cfg
        data = out_dir(cfg, "data")
        self.truth = pd.read_csv(data / "sku_truth.csv")
        self.train = pd.read_parquet(data / "panel_train.parquet")
        test = pd.read_parquet(data / "panel_test.parquet")
        cold = pd.read_parquet(data / "panel_coldstart.parquet")
        cold = cold[cold.week >= cfg["data"]["n_weeks"] - cfg["data"]["holdout_weeks"]]
        self.holdout = pd.concat([test, cold], ignore_index=True)
        self.demand = TrueDemand(engine, self.truth, json.loads((data / "dgp_truth.json").read_text()))

    def example_ids(self) -> list[tuple[str, str]]:
        e = self.engine
        mean = e.posterior["graph_car"][1].mean(0)
        out = []
        for kind, pool, quantiles in (("Warm", e.warm, (0.10, 0.90)), ("Cold-start", e.cold, (0.25, 0.75))):
            order = pool[np.argsort(mean[pool])]
            for n, q in enumerate(quantiles, 1):
                out.append((f"{kind} example {n}", e.skus.sku_id.iat[int(order[round(q * (len(order) - 1))])]))
        return out

    # ---- stages ---------------------------------------------------------------------------
    def _data(self, i: int, cold: bool) -> dict:
        train = self.train[self.train.sku_idx == i]
        info = self.engine.skus.iloc[i]
        metrics = {"Training rows": f"{len(train):,}",
                   "Holdout rows": f"{int((self.holdout.sku_idx == i).sum()):,}"}
        if cold:
            summary = "no sales history, description and attributes only"
            metrics["List price"] = f"{info.base_price:.2f}"
        else:
            summary = f"{len(train):,} training rows, mean {train.units.mean():.1f} units per store-week"
            metrics["Mean weekly units per store"] = f"{train.units.mean():.1f}"
            metrics["Mean price"] = f"{train.price.mean():.2f}"
            metrics["Price variation (CV)"] = f"{train.price.std() / train.price.mean():.1%}"
        return {"key": "data", "title": "Data", "summary": summary, "metrics": metrics,
                "note": str(info.description)}

    def _graph(self, i: int, sku_id: str) -> dict:
        info = self.engine.neighbors(sku_id, k=len(self.engine.warm))
        neighbors = info["neighbors"]
        idx = np.array([self.engine.pos[n["sku_id"]] for n in neighbors])
        weight = np.array([n["w_tilde"] for n in neighbors])
        same_dept = float(weight[self.engine.skus.department.to_numpy()[idx] == info["department"]].sum())
        archetype = self.truth.archetype.to_numpy()
        same_arch = float(weight[archetype[idx] == archetype[i]].sum())
        return {"key": "graph", "title": "Similarity graph",
                "summary": f"{len(neighbors)} neighbours, degree {info['degree']:.2f}",
                "metrics": {"Neighbours": str(len(neighbors)), "Weighted degree": f"{info['degree']:.2f}",
                            "Weight in own department": f"{same_dept:.0%}",
                            "Weight on same hidden archetype": f"{same_arch:.0%}"},
                "note": "The archetype is hidden from the models; it is shown to judge the graph. "
                        "A random neighbour would share it about 13% of the time.",
                "table": [{"neighbour": n["sku_id"], "name": n["name"], "weight": round(n["weight"], 3),
                           "text": round(n["w_emb"], 3), "basket": round(n["w_pmi"], 3),
                           "attribute": round(n["w_attr"], 3), "elasticity": round(n["beta_mean"], 2)}
                          for n in neighbors[:5]]}

    def _control(self, i: int, cold: bool) -> dict:
        if cold:
            return {"key": "control", "title": "Control function",
                    "summary": "not applicable, no observed prices",
                    "metrics": {"First-stage residuals": "none"},
                    "note": "The correction is learned on warm SKUs; its coefficient δ is shared by all."}
        train = self.train[self.train.sku_idx == i]
        v = residuals(self.engine.stage, train, self.engine.device)
        ols, cf = pooled_elasticities(train, v)
        true = float(self.truth.beta_true.iat[i])
        return {"key": "control", "title": "Control function",
                "summary": f"elasticity OLS {ols:.2f}, corrected {cf:.2f}",
                "metrics": {"OLS elasticity (biased)": f"{ols:.2f}", "With control function": f"{cf:.2f}",
                            "True elasticity": f"{true:.2f}", "Residual sd": f"{v.std():.3f}"},
                "note": "Single-SKU regressions without pooling, so they are noisy."}

    def _elasticity(self, i: int, cold: bool) -> dict:
        e = self.engine
        true = float(self.truth.beta_true.iat[i])
        draws = {m: e.posterior[m][1][:, i] for m in ("graph_car", "taxonomy")}
        car, tax = draws["graph_car"], draws["taxonomy"]
        lo, hi = hdi(car[:, None])
        t_lo, t_hi = hdi(tax[:, None])
        metrics = {"Graph-CAR mean": f"{car.mean():.2f}", "Graph-CAR 90% HDI": f"{lo[0]:.2f} to {hi[0]:.2f}",
                   "Taxonomy mean": f"{tax.mean():.2f}", "Taxonomy 90% HDI": f"{t_lo[0]:.2f} to {t_hi[0]:.2f}",
                   "True elasticity": f"{true:.2f}", "Graph-CAR abs. error": f"{abs(car.mean() - true):.2f}",
                   "Taxonomy abs. error": f"{abs(tax.mean() - true):.2f}"}
        note = "Posterior from the joint Bayesian fit."
        if cold:
            d = e.draws["graph_car"]
            w = e.w_cold[e.cold_pos[i]]
            neighbour_mean = float((d["beta"] @ (w / w.sum())).mean())
            mu0, rho, tau = (float(d[k].mean()) for k in ("mu0", "rho", "tau"))
            note = (f"CAR conditional at posterior means: {mu0:.2f} + {rho:.2f} × ({neighbour_mean:.2f} − "
                    f"({mu0:.2f})) = {mu0 + rho * (neighbour_mean - mu0):.2f}, "
                    f"sd {tau / np.sqrt(w.sum()):.2f}.")
        return {"key": "elasticity", "title": "Elasticity posterior",
                "summary": f"Graph-CAR {car.mean():.2f}, taxonomy {tax.mean():.2f}, true {true:.2f}",
                "metrics": metrics, "note": note}

    def _forecast(self, i: int) -> dict:
        rows = self.holdout[self.holdout.sku_idx == i]
        actual = rows.units.to_numpy()
        metrics, result = {"Mean actual units": f"{actual.mean():.1f}"}, {}
        for model, label in (("graph_car", "Graph-CAR"), ("taxonomy", "Taxonomy")):
            pred = predict_rows(self.engine, model, rows)
            result[model] = forecast_metrics(actual, pred)
            metrics[f"{label} WAPE"] = f"{result[model]['wape']:.3f}"
            metrics[f"{label} RMSE"] = f"{result[model]['rmse']:.2f}"
        return {"key": "forecast", "title": "Holdout forecast (last 12 weeks)",
                "summary": f"WAPE {result['graph_car']['wape']:.3f}, taxonomy {result['taxonomy']['wape']:.3f}",
                "metrics": metrics,
                "note": "Store-week units. WAPE includes the simulator's noise, which no model can remove."}

    def _price(self, i: int, sku_id: str) -> dict:
        res = self.engine.optimize(sku_id, curves=True)
        prices = self.engine.market.current_price.to_numpy().copy()
        before = float(self.demand.profit(prices)[i])
        prices[i] = res["optimal_price"]
        true_lift = 100 * (float(self.demand.profit(prices)[i]) / before - 1)
        change = res["optimal_price"] / res["current_price"] - 1
        at_bound = abs(change) > res["price_band"] - 0.005
        return {"key": "price", "title": "Price optimisation",
                "summary": f"{res['current_price']:.2f} to {res['optimal_price']:.2f} ({change:+.0%}), "
                           f"true profit {true_lift:+.1f}%",
                "metrics": {"Unit cost": f"{res['cost']:.2f}", "Current price": f"{res['current_price']:.2f}",
                            "Optimal price": f"{res['optimal_price']:.2f}", "Price change": f"{change:+.1%}",
                            "Weekly units": f"{res['expected_units_current']:.0f} to "
                                            f"{res['expected_units_optimal']:.0f}",
                            "Profit lift, model belief": f"{res['profit_lift_pct']:+.1f}%",
                            "Profit lift, true demand": f"{true_lift:+.1f}%",
                            "At guardrail": "yes" if at_bound else "no"},
                "note": "At the guardrail, the price limit and not the model decides the price."
                        if at_bound else "The optimum lies inside the price guardrail.",
                "curves": res["curves"]}

    def build(self, sku_id: str, label: str = "") -> dict:
        i = self.engine.index(sku_id)
        cold = bool(self.engine.skus.is_cold.iat[i])
        info = self.engine.skus.iloc[i]
        return {"label": label, "sku_id": sku_id, "name": info["name"], "department": info.department,
                "is_cold": cold,
                "stages": [self._data(i, cold), self._graph(i, sku_id), self._control(i, cold),
                           self._elasticity(i, cold), self._forecast(i), self._price(i, sku_id)]}


def overall_metrics(cfg: dict) -> list[dict]:
    """Stage-by-stage metrics over the whole catalogue, from the saved artifacts."""
    metrics = out_dir(cfg, "metrics")
    s = json.loads((metrics / "benchmark_summary.json").read_text())
    car, tax = s["models"]["graph_car"], s["models"]["taxonomy"]
    opt = json.loads((metrics / "optimization_results.json").read_text())["results"]
    band = cfg["business"]["price_band"]
    rows: list[dict] = []

    def add(stage, metric, graph_car, taxonomy=""):
        rows.append({"Stage": stage, "Metric": metric, "Graph-CAR": graph_car, "Taxonomy": taxonomy})

    def both(stage, metric, path, fmt):
        values = []
        for model in (car, tax):
            value = model
            for key in path:
                value = value[key]
            values.append(fmt.format(value))
        add(stage, metric, *values)

    def shared(stage, metric, value):
        add(stage, metric, value, value)

    graph, endo = s["graph"], s["endogeneity"]
    shared("1 Data", "SKUs (cold-start)", f"{s['n_skus']} ({s['n_cold']})")
    add("2 Graph", "Edges / density", f"{graph['n_edges']:,} / {graph['density']:.1%}", "not used")
    add("2 Graph", "Mean weighted degree", f"{graph['degree_mean']:.2f}", "not used")
    shared("3 Control function", "Instrument F statistic", f"{endo['instrument_F']:,.0f}")
    shared("3 Control function", "Pooled elasticity: OLS / corrected / true",
           f"{endo['pooled_ols_elasticity']:.2f} / {endo['pooled_control_function_elasticity']:.2f} / "
           f"{endo['true_mean_elasticity']:.2f}")
    both("4 Training", "Max R-hat", ("convergence", "max_rhat"), "{:.3f}")
    both("4 Training", "Min bulk ESS", ("convergence", "min_ess_bulk"), "{:.0f}")
    both("4 Training", "Divergences", ("convergence", "divergences"), "{}")
    both("4 Training", "GPU seconds", ("train_seconds",), "{:.0f}")
    both("5 Elasticity", "Warm MAE", ("warm_elasticity", "mae"), "{:.3f}")
    both("5 Elasticity", "Cold-start MAE", ("cold_elasticity", "mae"), "{:.3f}")
    both("5 Elasticity", "Cold-start RMSE", ("cold_elasticity", "rmse"), "{:.3f}")
    both("5 Elasticity", "Warm 90% coverage", ("warm_elasticity", "coverage90"), "{:.1%}")
    both("5 Elasticity", "Cold-start 90% coverage", ("cold_elasticity", "coverage90"), "{:.1%}")
    both("6 Forecast", "Warm holdout WAPE", ("warm_oos", "wape"), "{:.3f}")
    both("6 Forecast", "Warm holdout RMSE", ("warm_oos", "rmse"), "{:.2f}")
    both("6 Forecast", "Cold-start WAPE", ("cold_demand", "wape"), "{:.3f}")
    both("7 Pricing", "Margin lift, model belief", ("margin_lift", "model_expected_pct"), "{:.2f}%")
    both("7 Pricing", "Margin lift, true demand", ("margin_lift", "true_demand_pct"), "{:.2f}%")
    shared("7 Pricing", "Oracle margin lift", f"{s['oracle_margin_lift_pct']:.2f}%")
    for metric, test in (("Prices at the guardrail",
                          lambda r: abs(r["optimal_price"] / r["current_price"] - 1) > band - 0.005),
                         ("SKUs losing true profit", lambda r: r["true_profit_lift"] < 0),
                         ("Infeasible SKUs", lambda r: not r["feasible"])):
        add("7 Pricing", metric, *(str(sum(map(test, opt[m]))) for m in ("graph_car", "taxonomy")))
    sanity = out_dir(cfg, "scenarios") / "taxonomy" / "metrics" / "benchmark_summary.json"
    if sanity.exists():
        other = json.loads(sanity.read_text())["models"]
        add("8 Sanity check", "Cold-start MAE when elasticity follows the taxonomy",
            *(f"{other[m]['cold_elasticity']['mae']:.3f}" for m in ("graph_car", "taxonomy")))
    return rows


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def mermaid(flow: dict) -> str:
    nodes = [f'  s{n}["{n + 1}. {s["title"]}<br/>{s["summary"]}"]' for n, s in enumerate(flow["stages"])]
    links = "  " + " --> ".join(f"s{n}" for n in range(len(flow["stages"])))
    return "```mermaid\nflowchart TD\n" + "\n".join(nodes + [links]) + "\n```"


def reading(flow: dict) -> str:
    """Plain-language reading of one example, derived from its own metrics."""
    m = {s["key"]: s["metrics"] for s in flow["stages"]}
    car, true = float(m["elasticity"]["Graph-CAR mean"]), float(m["elasticity"]["True elasticity"])
    err_car = float(m["elasticity"]["Graph-CAR abs. error"])
    err_tax = float(m["elasticity"]["Taxonomy abs. error"])
    lines = [f"* **Sensitivity:** demand is {'elastic' if car < -1 else 'inelastic'}. A 10% price rise changes "
             f"units by about {((1.1 ** car) - 1):+.0%} (true curve: {((1.1 ** true) - 1):+.0%})."]
    if abs(err_car - err_tax) < 0.05:
        lines.append(f"* **Models:** both are about equally close to the truth (absolute error {err_car:.2f} "
                     f"and {err_tax:.2f}).")
    else:
        winner = "Graph-CAR" if err_car < err_tax else "the taxonomy baseline"
        lines.append(f"* **Models:** {winner} is closer to the truth (absolute error: Graph-CAR {err_car:.2f}, "
                     f"taxonomy {err_tax:.2f}).")
    if flow["is_cold"]:
        lines.append("* **Evidence:** nothing was learned from this product's own sales, so the interval "
                     f"is wide ({m['elasticity']['Graph-CAR 90% HDI']}).")
    else:
        lines.append(f"* **Bias correction:** the naive estimate was {m['control']['OLS elasticity (biased)']}, "
                     f"the corrected one {m['control']['With control function']}.")
    limit = "the price limit decided it" if m["price"]["At guardrail"] == "yes" else "it lies inside the limits"
    lines.append(f"* **Price:** {m['price']['Price change']} ({limit}); true profit changes by "
                 f"{m['price']['Profit lift, true demand']}.")
    return "\n".join(lines)


def path_metrics(cfg: dict) -> list[list[str]]:
    """Warm path against cold-start path, over every SKU on each path."""
    metrics = out_dir(cfg, "metrics")
    s = json.loads((metrics / "benchmark_summary.json").read_text())
    opt = json.loads((metrics / "optimization_results.json").read_text())["results"]
    band = cfg["business"]["price_band"]
    models = ("graph_car", "taxonomy")

    def values(key, field, fmt):
        return [fmt.format(s["models"][m][key][field]) for m in models]

    def prices(cold, fn, fmt):
        out = []
        for m in models:
            rows = [r for r in opt[m] if r["is_cold"] == cold]
            out.append(fmt.format(sum(map(fn, rows)) / len(rows)))
        return out

    def change(r):
        return r["optimal_price"] / r["current_price"] - 1

    n_cold, n_warm = str(s["n_cold"]), str(s["n_skus"] - s["n_cold"])
    rows = [["SKUs", n_warm, n_warm, n_cold, n_cold]]
    for label, warm_key, cold_key, field, fmt in (
            ("Elasticity MAE", "warm_elasticity", "cold_elasticity", "mae", "{:.3f}"),
            ("Elasticity RMSE", "warm_elasticity", "cold_elasticity", "rmse", "{:.3f}"),
            ("90% interval coverage", "warm_elasticity", "cold_elasticity", "coverage90", "{:.1%}"),
            ("Mean interval width", "warm_elasticity", "cold_elasticity", "mean_hdi_width", "{:.2f}"),
            ("Forecast WAPE", "warm_oos", "cold_demand", "wape", "{:.3f}"),
            ("Forecast RMSE (units)", "warm_oos", "cold_demand", "rmse", "{:.2f}")):
        rows.append([label, *values(warm_key, field, fmt), *values(cold_key, field, fmt)])
    for label, fn, fmt in (("Average price change", change, "{:+.1%}"),
                           ("Share of prices at the guardrail", lambda r: abs(change(r)) > band - 0.005, "{:.0%}"),
                           ("Share losing true profit", lambda r: r["true_profit_lift"] < 0, "{:.0%}")):
        rows.append([label, *prices(False, fn, fmt), *prices(True, fn, fmt)])
    return rows


ESTIMATORS = {
    "Per-SKU OLS (no correction)": "One regression per product; price is treated as if set at random",
    "Per-SKU control function (no pooling)": "Same, plus the price residual; no sharing between products",
    "Taxonomy baseline (SVI)": "Hierarchical prior, fast variational approximation",
    "Taxonomy baseline (NUTS)": "Hierarchical prior, full sampling",
    "Graph-CAR (SVI)": "Graph prior, fast variational approximation",
    "Graph-CAR (NUTS)": "Graph prior, full sampling",
    "Catalogue mean of warm SKUs": "Give every new product the same average",
    "Department mean": "Give a new product its department's average",
    "Taxonomy baseline": "Draw from the product's subcategory",
    "Graph-CAR": "Draw from the product's graph neighbours",
}


def comparison_section(result: dict) -> list[str]:
    parts = ["## Model comparison in numbers", "",
             "Error of each estimator's elasticity against the simulator truth. MAE is the average miss; RMSE "
             "penalises large misses more. Lower is better for both."]
    for key, title in (("warm", "Existing products (with sales history)"),
                       ("cold", "New products (no sales history)")):
        parts += ["", f"### {title}", "",
                  _table(["Estimator", "What it does", "MAE", "RMSE"],
                         [[name, ESTIMATORS[name], f"{v['mae']:.3f}", f"{v['rmse']:.3f}"]
                          for name, v in result[key].items()])]
        mae = {name: v["mae"] for name, v in result[key].items()}
        if key == "warm":
            ols, single = mae["Per-SKU OLS (no correction)"], mae["Per-SKU control function (no pooling)"]
            car, tax = mae["Graph-CAR (NUTS)"], mae["Taxonomy baseline (NUTS)"]
            parts += ["", "Reading the table from top to bottom shows what each ingredient adds:", "",
                      f"1. **Bias correction** takes the per-product error from {ols:.3f} to {single:.3f}.",
                      f"2. **Pooling** (sharing information between products) takes it from {single:.3f} to about "
                      f"{car:.3f}.",
                      f"3. **The choice of pooling prior** hardly matters here: {car:.3f} for Graph-CAR and "
                      f"{tax:.3f} for the taxonomy. A product's own data dominates.",
                      f"4. **SVI and NUTS** give nearly the same point estimates "
                      f"({mae['Graph-CAR (SVI)']:.3f} and {car:.3f} for Graph-CAR)."]
        else:
            parts += ["", "Per-product regressions are missing because a new product has no rows to fit.", "",
                      f"* The department average ({mae['Department mean']:.3f}) and the taxonomy hierarchy "
                      f"({mae['Taxonomy baseline']:.3f}) sit close to the catalogue average "
                      f"({mae['Catalogue mean of warm SKUs']:.3f}): in this scenario the hierarchy says little "
                      "about price sensitivity.",
                      f"* Graph-CAR ({mae['Graph-CAR']:.3f}) finds relatives across departments, which the "
                      "hierarchy cannot."]
    return parts


def readme_section(flows: list[dict], overall: list[dict], paths: list[list[str]], comparison: dict) -> str:
    parts = ["## Example flows", "",
             "Generated by `python -m src.flow --update-readme` from the saved artifacts, as are the metric and "
             "model comparison tables that follow. Warm examples sit at the 10th and 90th percentile of estimated "
             "elasticity, cold-start examples at the 25th and 75th, so none was picked for how well it turned out.",
             "", "![Flow overview](outputs/screenshots/tab6_end_to_end_flow.png)"]
    for flow in flows:
        number = flow["label"].rsplit(" ", 1)[1]
        kind = "cold" if flow["is_cold"] else "warm"
        parts += ["", f"### {flow['label']}: {flow['name']} ({flow['sku_id']}, {flow['department']})", "",
                  mermaid(flow), "", reading(flow), "", "<details><summary>Metrics at each stage</summary>", "",
                  _table(["Stage", "Metric", "Value"],
                         [[s["title"], k, v] for s in flow["stages"] for k, v in s["metrics"].items()]), "",
                  f"![{flow['label']}](outputs/screenshots/flow_{kind}_{number}.png)", "", "</details>"]
    parts += ["", "## Metrics", "", "### Overall metrics by stage", "",
              _table(["Stage", "Metric", "Graph-CAR", "Taxonomy"], [list(r.values()) for r in overall]), "",
              "### Flow level: existing products against new products", "",
              _table(["Metric", "Warm: Graph-CAR", "Warm: Taxonomy", "Cold: Graph-CAR", "Cold: Taxonomy"], paths),
              "", *comparison_section(comparison)]
    return "\n".join(parts)


def update_readme(section: str) -> None:
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    head, rest = text.split(START, 1)
    tail = rest.split(END, 1)[1]
    path.write_text(f"{head}{START}\n{section}\n{END}{tail}", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--update-readme", action="store_true")
    args = parser.parse_args()
    configure_env()
    cfg = load_config()
    builder = FlowBuilder(PricingEngine(cfg))
    flows = [builder.build(sku, label) for label, sku in builder.example_ids()]
    overall = overall_metrics(cfg)
    comparison = compare(cfg)
    saved = [{**f, "stages": [{k: v for k, v in s.items() if k != "curves"} for s in f["stages"]]} for f in flows]
    path = out_dir(cfg, "metrics") / "flow_examples.json"
    path.write_text(json.dumps({"examples": saved, "overall": overall}, indent=1), encoding="utf-8")
    if args.update_readme:
        update_readme(readme_section(flows, overall, path_metrics(cfg), comparison))
    for f in flows:
        print(f["label"], f["sku_id"], "|", " | ".join(s["summary"] for s in f["stages"]))


if __name__ == "__main__":
    main()
