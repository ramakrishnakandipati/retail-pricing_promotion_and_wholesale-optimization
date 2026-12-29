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
]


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
    readme.write_bytes(text.encode("utf-8"))
    print("README.md updated")


if __name__ == "__main__":
    main()
