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
        lines += ["", f"### {f['title']}, example {f['number']}: {f['sku_id']}", "",
                  "| Stage | Metric | Value |", "|---|---|---|"]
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
    readme.write_bytes(text.encode("utf-8"))
    print("README.md updated")


if __name__ == "__main__":
    main()
