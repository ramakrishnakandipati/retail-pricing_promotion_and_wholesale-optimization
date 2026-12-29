"""Write the measured benchmark table and screenshot gallery into README.md."""
from __future__ import annotations

import json

from src.utils.device import ROOT, load_config, output_dir

LABELS = {
    "naive_xgb": "Naive XGBoost", "drop_oos_xgb": "Drop-OOS XGBoost", "uncensored_poisson": "Uncensored Poisson",
    "censored_poisson": "Censored Poisson", "censored_negbin": "Censored NegBin", "oracle": "Oracle",
}
SHOTS = [
    ("swagger_apidocs.png", "Swagger UI"), ("tab1_overview.png", "Overview"),
    ("tab2_demand_recovery.png", "Demand recovery"), ("tab3_shadow_price.png", "Shadow price simulator"),
    ("tab4_benchmarks.png", "Benchmarks"), ("tab5_api_playground.png", "API playground"),
    ("tab6_end_to_end_flow.png", "End-to-end flow: overall metrics"),
]


def cell(text: str) -> str:
    """Keep dollar amounts from being parsed as math on GitHub."""
    return text.replace("$", "<span>$</span>").replace("|", "/")


def comparison_section(summary, compare, flows) -> str:
    """Every model at every stage, then every model on every example flow."""
    keys = list(LABELS)
    scores = summary["regimes"][summary["primary_regime"]]["models"]
    stages = compare["stages"]
    header = ["| " + " | ".join(["{}"] + [LABELS[k] for k in keys]) + " |", "|---" * (len(keys) + 1) + "|"]

    def table(first, rows):
        return [header[0].format(first), header[1]] + [
            "| " + " | ".join([name] + [cell(fmt(k)) for k in keys]) + " |" for name, fmt in rows]

    lines = [f"#### Scorecard by stage ({summary['primary_regime']}% censored regime)", ""]
    lines += table("Stage and metric", [
        ("2. Elasticity MAPE", lambda k: f"{scores[k]['elasticity_mape']:.1f}%"),
        ("2. Stockout-day demand WAPE", lambda k: f"{scores[k]['oos_wape']:.1f}%"),
        ("2. Stockout-day demand bias", lambda k: f"{scores[k]['oos_bias_pct']:+.1f}%"),
        ("2. All-day demand WAPE", lambda k: f"{scores[k]['all_wape']:.1f}%"),
        ("3. Horizon forecast error", lambda k: f"{stages[k]['horizon_wape']:.1f}%"),
        ("3. Horizon forecast bias", lambda k: f"{stages[k]['horizon_bias']:+.1f}%"),
        ("4. Unconstrained / scarce / rationed", lambda k: " / ".join(
            f"{stages[k]['share_' + s]:.0f}" for s in ("unconstrained", "scarce", "rationed")) + "%"),
        ("4. Mean shadow price (scarce)", lambda k: f"${stages[k]['mean_shadow_price']:.2f}"),
        ("5. Price / reference price", lambda k: f"{stages[k]['price_ratio']:.2f}"),
        ("6. Gross margin per SKU", lambda k: f"${scores[k]['gross_margin']:,.1f}"),
        ("6. Margin lift vs naive", lambda k: f"{scores[k]['margin_lift_pct']:+.1f}%"),
        ("6. Stockout days", lambda k: f"{scores[k]['stockout_rate']:.1f}%"),
        ("6. Stock sold", lambda k: f"{scores[k]['sell_through']:.0f}%"),
    ])
    lines += ["", "#### Every model on every example flow"]
    for title, key, fmt in [
        ("Realized gross margin", "gross_margin", "${:,.0f}"),
        ("Price chosen", "price", "${:.2f}"),
        ("Elasticity used", "elasticity", "{:.2f}"),
        ("Horizon demand forecast at reference price (units)", "horizon_demand", "{:,.0f}"),
    ]:
        rows = []
        for f in flows["flows"]:
            models = compare["flows"][f["key"]]["models"]
            rows.append((f"{f['scenario']} {f['number']} ({f['sku_id']})",
                         lambda k, m=models, key=key, fmt=fmt: fmt.format(m[k][key])))
        lines += ["", f"**{title}**", ""] + table("Flow (SKU)", rows)
    return "\n".join(lines)


def flow_story(f) -> list:
    """A diagram of the six stage results and one plain-language reading of them."""
    out = f["series"]["outcomes"]
    ours, blind = out["censored"], out["blind"]
    lines = ["```mermaid", "flowchart LR"]
    nodes = [f'    N{i}["{i}. {s["name"]}<br/>{s["headline"]}"]' for i, s in enumerate(f["stages"], start=1)]
    lines += nodes + ["    N1 --> N2 --> N3 --> N4 --> N5 --> N6", "```", ""]
    if f["status"] == "unconstrained":
        text = (f"Stock covers demand, so the shadow price is zero and the price is the ordinary "
                f"margin-maximizing price of ${ours['price']:.2f}. Ignoring stock gives the same result.")
    elif f["status"] == "scarce":
        text = (f"At the stock-blind price of ${blind['price']:.2f} the shelf would empty early. The shadow price "
                f"raises it to ${ours['price']:.2f}, and realized margin goes from ${blind['gross_margin']:,.0f} "
                f"to ${ours['gross_margin']:,.0f}.")
    else:
        text = (f"Even the ceiling price leaves unmet demand, so the price goes to the ceiling of "
                f"${ours['price']:.2f}. Ignoring stock would charge ${blind['price']:.2f} and earn "
                f"${blind['gross_margin']:,.0f} instead of ${ours['gross_margin']:,.0f}.")
    return lines + [cell(text), ""]


def flow_section(data, shots) -> str:
    lines = [
        f"All numbers below come from `outputs/metrics/flow_examples.json` ({data['regime']}% censored regime, "
        f"{data['horizon_days']}-day horizon) and match the **End-to-End Flow** tab.", "",
        "```mermaid", "flowchart LR",
        "    " + " --> ".join(f"S{i}[{i}. {name}]" for i, name in enumerate(data["stages"], start=1)),
        "```", "", "### Overall metrics by stage", "", "| Stage | Metric | Value |", "|---|---|---|",
    ]
    for number, stage in enumerate(data["overall"], start=1):
        lines += [f"| {number}. {stage['name']} | {cell(m)} | {cell(v)} |" for m, v in stage["metrics"]]
    lines += [
        "", "### Example decisions", "",
        "Two SKUs per solver outcome. Among eligible SKUs, example 1 has the most censored training days and "
        "example 2 the fewest; ground truth plays no part in the choice.", "",
        "| Flow | SKU | Stock | Shadow price | Margin: scarcity-aware | ignores stock | naive | oracle |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for f in data["flows"]:
        margins = [f"{f['series']['outcomes'][k]['gross_margin']:,.0f}" for k in ("censored", "blind", "naive", "oracle")]
        lines.append(f"| {f['scenario']} {f['number']} | {f['sku_id']} | {f['inventory']:,.0f} | {cell('$')}{f['shadow_price']:.2f} | "
                     + " | ".join(cell("$") + m for m in margins) + " |")
    for f in data["flows"]:
        name = f"flow_{f['key']}.png"
        if not (shots / name).exists():
            raise SystemExit(f"missing screenshot: {name}")
        lines += ["", f"### {f['title']}, example {f['number']}: {f['sku_id']}", ""] + flow_story(f)
        lines += ["| Stage | Metric | Value |", "|---|---|---|"]
        for number, stage in enumerate(f["stages"], start=1):
            lines += [f"| {number}. {stage['name']} | {cell(m)} | {cell(v)} |" for m, v in stage["metrics"]]
        lines += ["", f"![{f['scenario']} {f['number']} flow](outputs/screenshots/{name})"]
    return "\n".join(lines)


def replace_block(text: str, name: str, body: str) -> str:
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    return f"{head}{start}\n{body}\n{end}{tail}"


def main() -> None:
    cfg = load_config()
    summary = json.loads((output_dir(cfg, "metrics") / "benchmark_summary.json").read_text(encoding="utf-8"))
    lines = [
        f"Measured on `{summary['device']}` ({summary['gpu'] or 'no GPU'}); "
        f"pipeline runtime {summary['runtime_seconds']:.0f} s.", "",
        "| Censored days | Model | Elasticity MAPE % | OOS-day WAPE % | Gross margin $ | Lift vs naive % | Stockout rate % |",
        "|---|---|---|---|---|---|---|",
    ]
    for regime, block in summary["regimes"].items():
        for key, m in block["models"].items():
            lines.append(
                f"| {regime}% | {LABELS[key]} | {m['elasticity_mape']:.1f} | {m['oos_wape']:.1f} | "
                f"{m['gross_margin']:.1f} | {m['margin_lift_pct']:+.1f} | {m['stockout_rate']:.1f} |")

    shots = output_dir(cfg, "screenshots")
    missing = [name for name, _ in SHOTS if not (shots / name).exists()]
    if missing:
        raise SystemExit(f"missing screenshots: {missing}")
    gallery = "\n\n".join(f"### {title}\n![{title}](outputs/screenshots/{name})" for name, title in SHOTS)

    readme = ROOT / "README.md"
    text = readme.read_bytes().decode("utf-8").replace("\r\n", "\n")
    text = replace_block(text, "results", "\n".join(lines))
    text = replace_block(text, "screenshots", gallery)
    flows = json.loads((output_dir(cfg, "metrics") / "flow_examples.json").read_text(encoding="utf-8"))
    text = replace_block(text, "flows", flow_section(flows, shots))
    compare = json.loads((output_dir(cfg, "metrics") / "model_comparison.json").read_text(encoding="utf-8"))
    text = replace_block(text, "comparison", comparison_section(summary, compare, flows))
    readme.write_bytes(text.encode("utf-8"))
    print("README.md updated")


if __name__ == "__main__":
    main()
