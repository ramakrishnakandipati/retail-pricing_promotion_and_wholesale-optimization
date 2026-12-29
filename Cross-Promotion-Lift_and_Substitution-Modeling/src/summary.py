"""Verify every expected artifact exists and print the final summary table."""
from __future__ import annotations

import sys
from pathlib import Path

from src.utils import load_config, read_json

EXPECTED = {
    "data": ["skus.csv", "panel.csv", "baskets.csv", "ground_truth.npz", "graph.npz", "data_summary.json"],
    "models": ["posterior.nc", "posterior_draws.npz", "posterior_summary.csv", "baselines.npz"],
    "feature_visualizations": ["pmi_and_similarity_heatmaps.png", "substitution_complement_network.png",
                               "collinearity_vif_comparison.png"],
    "plots": ["parameter_recovery_comparison.png", "posterior_cross_elasticity_forest.png",
              "category_incrementality_waterfall.png"],
    "screenshots": ["tab1_executive_overview.png", "tab2_dual_graph_explorer.png", "tab3_promotion_simulator.png",
                    "tab4_calendar_optimizer.png", "tab5_model_theory.png", "tab6_end_to_end_flow.png", "swagger_apidocs.png"]
    + [f"flow_{kind}_{n}.png" for kind in ("approve", "cannibal", "subsidy", "multi") for n in (1, 2)],
    "metrics": ["graph_vif_diagnostics.json", "convergence.json", "evaluation_report.json", "evaluation_report.md",
                "promotion_roi.csv", "flow_examples.json", "model_comparison.json"],
    "logs": ["gpu_runtime.log", "pipeline_run.log", "api.log"],
}


def main() -> int:
    out = Path(load_config()["paths"]["outputs"])
    missing = []
    print(f"\n{'Artifact':<66}{'Size (KB)':>10}")
    for folder, files in EXPECTED.items():
        for name in files:
            path = out / folder / name
            if path.is_file() and path.stat().st_size > 0:
                print(f"{'outputs/' + folder + '/' + name:<66}{path.stat().st_size / 1024:>10.1f}")
            else:
                missing.append(f"outputs/{folder}/{name}")
    if missing:
        print("MISSING OR EMPTY:", ", ".join(missing))
        return 1
    report, conv = read_json(out / "metrics" / "evaluation_report.json"), read_json(out / "metrics" / "convergence.json")
    print(f"\n{'Metric':<34}{'Bayesian':>12}{'Ridge':>12}{'Poisson':>12}")
    for segment in ("all", "solo_promo", "co_promo"):
        row = "".join(f"{report['accuracy'][m][segment]['rmse']:>12.2f}" for m in ("bayesian", "ridge", "poisson"))
        print(f"{'holdout RMSE, ' + segment:<34}{row}")
    for kind in ("sub", "comp"):
        for key in ("r2", "r2_matched", "sign_accuracy", "wrong_sign_count"):
            values = "".join(f"{report['recovery'][m][kind][key]:>12.3f}" for m in ("bayesian", "ridge"))
            print(f"{kind + ' recovery ' + key:<34}{values}")
    print(f"\nDevice: {conv['device']} | max R-hat {conv.get('max_rhat')} | min ESS {conv.get('min_ess_bulk')} | "
          f"divergences {conv.get('divergences')} | NUTS {conv['nuts_seconds']}s")
    print(f"Approved promotions: {report['roi']['approved']} | False Winners: {report['roi']['false_winners']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
