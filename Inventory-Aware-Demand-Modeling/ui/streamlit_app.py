r"""Five-tab workbench over the API (with in-process fallback) and outputs/.

    streamlit run ui/streamlit_app.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from api.app import create_app
from src.evaluation.visualizer import MODEL_COLORS, MODEL_LABELS
from src.utils import formulas
from src.utils.device import gpu_name, load_config, output_dir

CFG = load_config()
API_URL = os.environ.get("IAP_API_URL", f"http://{CFG['api']['host']}:{CFG['api']['port']}")

st.set_page_config(page_title="Inventory-Aware Pricing", layout="wide")


@st.cache_resource
def local_client():
    return create_app(CFG).test_client()


def call_api(method: str, path: str, payload=None):
    """Call the live API; fall back to the same Flask app in-process if it is down."""
    try:
        response = requests.request(method, API_URL + path, json=payload, timeout=30)
        return response.status_code, response.json(), "HTTP API"
    except requests.ConnectionError:
        response = local_client().open(path, method=method, json=payload)
        return response.status_code, response.get_json(), "in-process fallback"


@st.cache_data
def load_summary(stamp: float):
    return json.loads((output_dir(CFG, "metrics") / "benchmark_summary.json").read_text(encoding="utf-8"))


@st.cache_data
def load_history(stamp: float):
    return pd.read_csv(output_dir(CFG, "data") / "history.csv.gz")


def show_image(*parts: str, caption: str) -> None:
    path = output_dir(CFG, *parts[:-1]) / parts[-1]
    if path.exists():
        st.image(str(path), caption=caption)
    else:
        st.warning(f"{parts[-1]} not found. Run the training pipeline.")


def line_chart(x, series, title: str, y_title: str, x_title: str):
    figure = go.Figure()
    for name, values, style in series:
        figure.add_trace(go.Scatter(x=x, y=values, name=name, **style))
    figure.update_layout(title=title, xaxis_title=x_title, yaxis_title=y_title, height=420,
                         margin=dict(l=10, r=10, t=90, b=50), hovermode="x unified",
                         legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    st.plotly_chart(figure, use_container_width=True)


summary_path = output_dir(CFG, "metrics") / "benchmark_summary.json"
if not summary_path.exists():
    st.error("No artifacts yet. Run `python -m src.pipeline.train_and_evaluate` first.")
    st.stop()
STAMP = summary_path.stat().st_mtime
summary = load_summary(STAMP)
history = load_history(STAMP)
_, health, source = call_api("GET", "/health")
serving = json.loads((output_dir(CFG, "models") / "serving.json").read_text(encoding="utf-8"))
skus = pd.DataFrame(serving["skus"]).set_index("sku_id")

st.title("Inventory-Aware Demand Modeling and Scarcity Pricing")
badge = f"GPU: {gpu_name()}" if health.get("device") == "cuda" else "Compute: CPU"
st.caption(f"**{badge}**  ·  served via {source}  ·  synthetic retail benchmark")

tabs = st.tabs(["1 · Overview", "2 · Demand Recovery", "3 · Shadow Price Simulator",
                "4 · Benchmarks", "5 · API Playground"])

with tabs[0]:
    head = summary["headline"]
    cols = st.columns(3)
    cols[0].metric("Elasticity MAPE", f"{head['elasticity_mape_censored']:.1f}%",
                   f"-{head['elasticity_mape_reduction_pct']:.0f}% vs naive", delta_color="inverse")
    cols[1].metric("OOS-day demand WAPE", f"{head['oos_wape_censored']:.1f}%",
                   f"-{head['oos_wape_improvement_pct']:.0f}% vs naive", delta_color="inverse")
    cols[2].metric("Gross margin lift", f"{head['gross_margin_lift_pct']:+.1f}%", "vs naive XGBoost")
    st.caption(f"Censored NegBin against naive XGBoost, {summary['primary_regime']}% censored regime. "
               "Margin is replayed in the simulator that generated the data, so it is not a field result.")
    st.subheader("Architecture")
    st.graphviz_chart("""digraph { rankdir=LR; node [shape=box, style=rounded];
        "Simulator\\n(NegBin demand, stockouts)" -> "Features" -> "Censored likelihood models";
        "Features" -> "XGBoost baselines";
        "Censored likelihood models" -> "Lagrangian pricer" -> "Evaluation" -> "outputs/";
        "XGBoost baselines" -> "Evaluation"; "outputs/" -> "Flask API" -> "Streamlit UI"; }""")
    st.subheader("Model")
    for name, equation in formulas.EQUATIONS:
        st.markdown(f"**{name}**")
        st.latex(equation)
    st.subheader("Parameter glossary")
    st.markdown(formulas.glossary_markdown())

with tabs[1]:
    st.latex(formulas.CENSORING)
    busiest = history.groupby("sku_id")["stockout"].sum().sort_values(ascending=False).index[0]
    ids = list(skus.index)
    left, right = st.columns([1, 2])
    sku = left.selectbox("SKU", ids, index=ids.index(busiest), key="explore_sku")
    one = history[history["sku_id"] == sku]
    low, high = int(one["day"].min()), int(one["day"].max())
    window = right.slider("Days", low, high, (high - 89, high))
    one = one[one["day"].between(*window)]
    flagged = one[one["stockout"] == 1]
    line_chart(one["day"], [
        ("Stock at start of day", one["inv_start"], dict(line=dict(color="#999999", width=1, dash="dot"))),
        ("Sales y", one["sales"], dict(line=dict(color="#666666"))),
        ("Latent demand estimate (censored NegBin)", one["pred_censored_negbin"],
         dict(line=dict(color=MODEL_COLORS["censored_negbin"]))),
        ("Naive XGBoost", one["pred_naive_xgb"], dict(line=dict(color=MODEL_COLORS["naive_xgb"]))),
        ("True demand (simulator only)", one["demand_true"], dict(line=dict(color="#191919", width=1))),
    ], f"{sku}: inventory, sales and recovered demand", "Units", "Day")
    st.markdown(f"**{len(flagged)}** of {len(one)} days in view are censored ($s_t=1$).")
    st.dataframe(one[["day", "price", "promo_depth", "inv_start", "sales", "stockout", "pred_censored_negbin"]]
                 .rename(columns={"pred_censored_negbin": "demand_estimate"}), hide_index=True, height=240)
    show_image("feature_visualizations", "stockout_censorship_heatmap.png", caption="Censorship severity")
    show_image("feature_visualizations", "feature_importance_and_drivers.png", caption="Demand drivers")

with tabs[2]:
    st.latex(formulas.LAGRANGIAN)
    demo = summary["frontier"]["sku_id"]
    ids = list(skus.index)
    cols = st.columns(5)
    sku = cols[0].selectbox("SKU", ids, index=ids.index(demo), key="sim_sku")
    row = skus.loc[sku]
    inventory = cols[1].slider("Available inventory (units)", 0, 800, 150, 5)
    cost = cols[2].slider("Unit cost c ($)", 0.0, float(round(row["ref_price"] * 1.2, 2)),
                          float(row["unit_cost"]), 0.05, key=f"cost_{sku}")
    horizon = cols[3].slider("Horizon T (days)", 1, 60, 14)
    lift = cols[4].slider("Promo lift (% extra demand)", 0, 200, 0, 5)
    code, result, _ = call_api("POST", "/api/v1/optimize-price", {
        "sku_id": sku, "inventory": inventory, "horizon": horizon, "unit_cost": cost, "promo_lift_pct": lift})
    if code != 200:
        st.error(f"Request failed: {result}")
    else:
        cols = st.columns(4)
        cols[0].metric("Shadow price λ* ($/unit)", f"{result['shadow_price']:.3f}")
        cols[1].metric("Optimal price (day 1)", f"${result['optimal']['prices'][0]:.2f}")
        cols[2].metric("Expected margin", f"${result['optimal']['gross_margin']:,.0f}",
                       f"{result['expected_margin_lift_pct']:+.1f}% vs λ=0")
        cols[3].metric("Status", result["status"])
        if result["status"] == "rationed":
            st.warning("Demand exceeds stock even at the maximum price, so price alone cannot ration it.")
        st.caption("With constant elasticity and one shared stock pool the optimal price is the same on every day.")
        days = np.arange(1, horizon + 1)
        ours, blind = result["optimal"], result["inventory_blind"]
        solid = dict(line=dict(color=MODEL_COLORS["censored_negbin"]), mode="lines+markers")
        dashed = dict(line=dict(color=MODEL_COLORS["naive_xgb"], dash="dash"), mode="lines+markers")
        left, right = st.columns(2)
        with left:
            line_chart(days, [("Scarcity-aware (λ*)", ours["prices"], solid), ("Inventory-blind (λ=0)", blind["prices"], dashed)],
                       "Price schedule", "USD", "Horizon day")
        with right:
            line_chart(days, [("Scarcity-aware (λ*)", inventory - np.cumsum(ours["sales"]), solid),
                              ("Inventory-blind (λ=0)", inventory - np.cumsum(blind["sales"]), dashed)],
                       "Inventory depletion", "Units remaining", "Horizon day")
    show_image("plots", "shadow_price_efficient_frontier.png", caption="Three stock regimes")

with tabs[3]:
    rows = [{"regime_%": int(k), "model": MODEL_LABELS[m], **v}
            for k, regime in summary["regimes"].items() for m, v in regime["models"].items()]
    table = pd.DataFrame(rows)
    choice = st.multiselect("Stockout regimes (% censored days)", sorted(table["regime_%"].unique()),
                            default=sorted(table["regime_%"].unique()))
    shown = table[table["regime_%"].isin(choice)]
    columns = ["regime_%", "model", "elasticity_mape", "oos_wape", "gross_margin", "margin_lift_pct", "stockout_rate"]
    st.dataframe(shown[columns].round(2), hide_index=True, height=38 + 35 * len(shown))
    metric = st.selectbox("Metric", ["elasticity_mape", "oos_wape", "gross_margin", "stockout_rate"])
    figure = go.Figure()
    for key, label in MODEL_LABELS.items():
        part = shown[shown["model"] == label]
        figure.add_trace(go.Bar(x=part["regime_%"].astype(str) + "%", y=part[metric], name=label,
                                marker_color=MODEL_COLORS[key]))
    figure.update_layout(height=380, barmode="group", yaxis_title=metric, xaxis_title="Censored share of training days")
    st.plotly_chart(figure, use_container_width=True)
    for name in ("margin_lift_by_oos_regime.png", "elasticity_recovery_comparison.png", "demand_censorship_recovery.png"):
        show_image("plots", name, caption=name)

with tabs[4]:
    demo = summary["frontier"]["sku_id"]
    reference = float(skus.loc[demo, "ref_price"])
    examples = {
        "/api/v1/predict-demand": {"sku_id": demo, "prices": [round(reference * m, 2) for m in (0.8, 1.0, 1.2)],
                                   "promo": {"promo_depth": 0.2, "display": 1, "feature": 0}},
        "/api/v1/optimize-price": {"sku_id": demo, "inventory": 120, "horizon": 7},
    }
    endpoint = st.selectbox("Endpoint", list(examples), index=1)
    text = st.text_area("Request body (JSON)", json.dumps(examples[endpoint], indent=2), height=200,
                        key=f"body_{endpoint}")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        st.error(f"Invalid JSON: {error}")
    else:
        code, result, used = call_api("POST", endpoint, payload)
        st.markdown(f"**POST** `{endpoint}` returned **{code}** via {used}")
        st.json(result, expanded=2)
    st.markdown(f"Swagger UI: {API_URL}/apidocs/")
    st.subheader("Formulas")
    for name, equation in formulas.EQUATIONS:
        st.markdown(f"**{name}**")
        st.latex(equation)
    st.subheader("Parameter reference")
    st.markdown(formulas.glossary_markdown())
