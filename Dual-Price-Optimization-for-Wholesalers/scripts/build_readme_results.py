"""Rewrite the results section of README.md from outputs/metrics, so its numbers match the last run."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import out_dir, read_json  # noqa: E402

START, END = "<!-- results:start -->", "<!-- results:end -->"


def build() -> str:
    metrics = out_dir("metrics")
    demand, ecm, policy = (read_json(metrics / f"{n}.json") for n in ("demand_metrics", "ecm_metrics",
                                                                       "policy_report"))
    lines = [f"Run on `{policy['gpu'].get('device_name', 'CPU')}`. Data is synthetic.", "",
             "**Demand, 16-week holdout**", "", "| Model | WAPE | RMSE (units) | R² |", "|---|---|---|---|"]
    for key, name in (("elasticity_net", "ElasticityNet"), ("xgboost", "XGBoost")):
        m = demand[key]
        lines.append(f"| {name} | {m['wape']:.3f} | {m['rmse']:.1f} | {m['r2']:.3f} |")
    r = demand["elasticity_recovery"]
    lines += ["", f"Elasticity recovery: correlation {r['eta_corr']:.3f}, MAE {r['eta_mae']:.3f} against the "
              "planted values.", "", "**Pass-through (estimate / planted)**", "",
              "| Channel | τ+ | τ- | θ |", "|---|---|---|---|"]
    for channel, v in ecm["by_channel"].items():
        lines.append(f"| {channel} | {v['tau_up']:.2f} / {v['true_tau_up']:.2f} | "
                     f"{v['tau_down']:.2f} / {v['true_tau_down']:.2f} | {v['theta']:.2f} / {v['true_theta']:.2f} |")
    lines += ["", f"Holdout R² of Δp_r is {ecm['holdout']['r2']:.2f}. τ is recovered well; θ is estimated much "
              "more negative than planted, because temporary price cuts and price-ending rounding revert "
              "quickly. Do not read θ as a reliable adjustment speed.", "",
              "**Policies, weekly totals on the ground-truth simulator**", "",
              "| Policy | Wholesaler profit | Retailer profit | Volume | Trade spend | ROI | Leakage |",
              "|---|---|---|---|---|---|---|"]
    names = {"historical": "Status quo", "naive": "Naive single-level", "stackelberg": "Stackelberg bi-level",
             "oracle": "Oracle (solver with true demand)"}
    for key, name in names.items():
        t = policy["policies"][key]
        lines.append(f"| {name} | ${t['wholesaler_profit']:,.0f} | ${t['retailer_profit']:,.0f} | "
                     f"{t['volume']:,.0f} | ${t['trade_spend']:,.0f} | {t['trade_spend_roi']:.2f} | "
                     f"${t['leakage']:,.0f} |")
    lift = policy["lift"]
    planned = policy["model_predicted"]["stackelberg"]["wholesaler_profit"]
    lines += ["", f"- Stackelberg vs status quo: {lift['stackelberg_vs_historical_pct']:+.1f}% wholesaler profit; "
              f"vs naive: {lift['stackelberg_vs_naive_pct']:+.1f}%.",
              f"- It reaches {lift['share_of_oracle_pct']:.1f}% of the oracle. Its own model expected "
              f"${planned:,.0f}, more than it realised.",
              f"- Retailer profit vs status quo: {lift['stackelberg_retailer_profit_vs_historical_pct']:+.1f}%.",
              f"- Trade budget: ${policy['trade_budget']:,.0f} per week (status-quo spend). Realised Stackelberg "
              f"spend is ${policy['policies']['stackelberg']['trade_spend']:,.0f}, because some scan-backs the "
              "model expected to trigger do not."]
    return "\n".join(lines)


def main() -> None:
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    head, rest = text.split(START, 1)
    tail = rest.split(END, 1)[1]
    path.write_text(f"{head}{START}\n{build()}\n{END}{tail}", encoding="utf-8", newline="\n")
    print("README results updated")


if __name__ == "__main__":
    main()
