"""Splice the formulas and the latest results into README.md and ARCHITECTURE.md between markers."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.formulas import FORMULAS  # noqa: E402
from src.utils import load_config, out_dir, read_json  # noqa: E402


def github_math(text: str) -> str:
    """Fenced display math and backticked inline math survive GitHub's Markdown processing."""
    parts = re.split(r"\$\$(.+?)\$\$", text, flags=re.S)
    for i, part in enumerate(parts):
        if i % 2:
            parts[i] = f"```math\n{part.strip()}\n```"
        else:       # a dollar sign used as a unit is followed by a space, comma or pipe; math is not
            parts[i] = re.sub(r"(?<![\\\w$`])\$(?![\s,|;)])([^$\n]+?)(?<![\s\\])\$(?![\w`])", r"$`\1`$", part)
    return "".join(parts)


def money(value: float) -> str:
    return f"{'-' if value < 0 else ''}\\${abs(value):.2f}"


def results(cfg) -> str:
    s = read_json(out_dir(cfg, "metrics") / "evaluation_summary.json")
    hurdle_log = read_json(out_dir(cfg, "metrics") / "hurdle_training.json")
    h, k, b = s["hurdle"], s["kpis"], s["bundle"]
    lines = [
        f"Time-based holdout (days {s['holdout_start_day']} onward), device `{s['device']}`.", "",
        "| KPI | Value |", "|---|---|",
        f"| Qualification AUC / Brier | {h['auc']:.3f} / {h['brier']:.3f} |",
        f"| Bunching calibration error (per tier, weighted) | {h['bce']:.2%} |",
        f"| Organic subsidy rate: indicator / probabilistic / truth | {s['overall']['osr_model']:.1%} / "
        f"{s['overall']['osr_probabilistic']:.1%} / {s['overall']['osr_true']:.1%} |",
        f"| Incremental margin per exposed trip: model / truth | {money(k['delta_gm'])} / "
        f"{money(s['overall']['delta_gm_true'])} |",
        f"| Bundle cannibalization ratio: model / truth | {b['model']['bcr']:.3f} / {b['true']['bcr']:.3f} |",
        f"| Mover position kappa (spend / units) | {hurdle_log['kappa_spend']:.2f} / {hurdle_log['kappa_units']:.2f} |",
        "", "**Incrementality against the synthetic truth** (per exposed trip)", "",
        "| Group | Redemption | Extra spend, model | Extra spend, truth | Margin, model | Margin, truth | OSR, truth |",
        "|---|---|---|---|---|---|---|"]
    for group in ("by_segment", "by_offer_type"):
        for name, v in s[group].items():
            lines.append(f"| {name} | {v['redemption_rate']:.1%} | {money(v['incremental_model'])} | "
                         f"{money(v['incremental_true'])} | {money(v['delta_gm_model'])} | {money(v['delta_gm_true'])} | "
                         f"{v['osr_true']:.0%} |")
    lines += ["", "**Nested logit parameter recovery**", "", "| Parameter | True | Estimated |", "|---|---|---|"]
    lines += [f"| {n} | {v['true']:.2f} | {v['estimated']:.3f} |" for n, v in b["parameter_recovery"].items()]
    best = read_json(out_dir(cfg, "metrics") / "optimization_results.json")
    lines += ["", "**Optimizer, single-tier spend offers** (model estimates)", "",
              "| Segment | Threshold | Reward | Margin per shopper | OSR | Advice |", "|---|---|---|---|---|---|"]
    for r in best:
        if r["offer_type"] == "spend" and r["n_tiers"] == 1 and r["feasible"]:
            tier = r["best"]["tiers"][0]
            lines.append(f"| {r['segment'] or 'All shoppers'} | {money(tier['threshold'])} | {money(tier['reward'])} | "
                         f"{money(r['best']['delta_gm'])} | {r['best']['osr']:.0%} | {r['recommendation']} |")
    return "\n".join(lines)


def splice(path: Path, name: str, body: str) -> None:
    text = path.read_text(encoding="utf-8")
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    if start not in text:
        return
    text = re.sub(f"{start}.*?{end}", lambda _: f"{start}\n{body}\n{end}", text, flags=re.S)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def main() -> None:
    cfg = load_config()
    for name in ("README.md", "ARCHITECTURE.md"):
        splice(ROOT / name, "formulas", github_math(FORMULAS.strip()))
        splice(ROOT / name, "results", results(cfg))
        print(f"updated {name}")


if __name__ == "__main__":
    main()
