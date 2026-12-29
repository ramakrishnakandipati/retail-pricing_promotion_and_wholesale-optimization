"""Streamlit workbench. Models and solver run in-process; the telemetry tab also calls the Flask API."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import requests  # noqa: E402
import streamlit as st  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from src.evaluation.flow import money  # noqa: E402
from src.formulas import FORMULAS, markdown_glossary  # noqa: E402
from src.serving import Engine  # noqa: E402
from src.utils import load_config, out_dir, read_json  # noqa: E402
from src.utils.gpu_utils import telemetry  # noqa: E402

BLUE, ORANGE, AQUA, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#6b6a65"
POLICIES = {"historical": ("Status quo", MUTED), "naive": ("Naive single-level", ORANGE),
            "stackelberg": ("Stackelberg", BLUE)}

st.set_page_config(page_title="Dual Price Optimization", layout="wide")


@st.cache_resource
def engine() -> Engine:
    return Engine()


@st.cache_data(show_spinner="Solving the bi-level problem...")
def optimize(skus: tuple[str, ...], accounts: tuple[str, ...], m_w_min: float, delta_max: float, phi_div: float,
             budget: float | None, overrides: tuple[tuple[str, float], ...] = ()) -> dict:
    eng = engine()
    return eng.optimize(eng.select(list(skus), list(accounts)), m_w_min=m_w_min, delta_max=delta_max,
                        phi_div=phi_div, budget=budget, overrides=dict(overrides))


def show(fig: go.Figure, height: int = 380, title: str | None = None) -> None:
    fig.update_layout(height=height, title=title, template="plotly_white",
                      margin={"l": 10, "r": 10, "t": 50 if title else 20, "b": 10},
                      legend={"orientation": "h", "y": -0.18})
    st.plotly_chart(fig, width="stretch")


eng = engine()
cfg = load_config()
CONS = cfg["constraints"]
SKUS, ACCOUNTS = sorted(eng.pairs.sku.unique()), sorted(eng.pairs.account.unique())

st.title("Dual Price Optimization for Wholesalers")
st.caption(f"Stackelberg leader-follower pricing on {telemetry().get('device_name', 'CPU')} · synthetic data")
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["Executive Overview", "Stackelberg Simulator", "Account Diagnostics",
                                              "Trade Promotion Planner", "Math & Telemetry", "End-to-End Flow"])

# ------------------------------------------------------------------ 1. overview
with tab1:
    report = read_json(out_dir("metrics") / "policy_report.json")
    totals, lift = report["policies"], report["lift"]
    best, hist = totals["stackelberg"], totals["historical"]
    cols = st.columns(4)
    cols[0].metric("Wholesaler net margin lift", f"{lift['stackelberg_vs_historical_pct']:+.1f}%",
                   f"{lift['stackelberg_vs_naive_pct']:+.1f}% vs naive")
    cols[1].metric("Trade spend ROI", f"{best['trade_spend_roi']:.2f}",
                   f"{best['trade_spend_roi'] - hist['trade_spend_roi']:+.2f} vs status quo")
    cols[2].metric("Diverting leakage saved", f"${lift['leakage_saved_vs_historical']:,.0f}/wk",
                   f"${hist['leakage']:,.0f} status quo", delta_color="off", delta_arrow="off")
    cols[3].metric("Pass-through efficiency", f"{best['passthrough_efficiency']:.2f}",
                   f"{best['passthrough_efficiency'] - hist['passthrough_efficiency']:+.2f} vs status quo")
    st.caption("All policies are scored with the ground-truth demand and retailer best response. ROI = incremental "
               "wholesaler profit per allowance dollar. Pass-through efficiency = shelf-price reduction per "
               "allowance dollar.")
    charts = st.columns(3)
    for col, key, title in zip(charts, ("wholesaler_profit", "retailer_profit", "volume"),
                               ("Wholesaler net profit ($/week)", "Retailer profit ($/week)", "Volume (units/week)")):
        fig = go.Figure(go.Bar(x=[POLICIES[p][0] for p in POLICIES], y=[totals[p][key] for p in POLICIES],
                               marker_color=[POLICIES[p][1] for p in POLICIES], texttemplate="%{y:,.0f}"))
        with col:
            show(fig, 340, title)
    st.subheader("Policy detail")
    st.dataframe(pd.DataFrame(totals).T.rename(index={**{k: v[0] for k, v in POLICIES.items()},
                                                      "oracle": "Oracle (true demand)"}).round(3), width="stretch")
    st.info(f"Stackelberg reaches {lift['share_of_oracle_pct']:.1f}% of the oracle. Its model expected "
            f"${report['model_predicted']['stackelberg']['wholesaler_profit']:,.0f} and realised "
            f"${best['wholesaler_profit']:,.0f}: scan-back triggers are cliffs, so small demand errors matter. "
            f"Retailer profit changes {lift['stackelberg_retailer_profit_vs_historical_pct']:+.1f}% against status quo.")

# ------------------------------------------------------------------ 2. simulator
with tab2:
    left, right = st.columns([1, 3])
    with left:
        sku = st.selectbox("SKU", SKUS, key="sim_sku")
        account = st.selectbox("Account", ACCOUNTS, index=1, key="sim_acc")
        pid = eng.pair_id(sku, account)
        row = eng.pairs.iloc[pid]
        st.caption(f"{row.channel} · {row.dma} · list ${row.p_list:.2f}")
        c_w = st.slider("Unit cost c_w ($)", 0.5 * row.c_w, 1.3 * row.c_w, float(row.c_w), 0.05, key=f"cw{pid}")
        p_promo = st.slider("Promo ceiling p_promo ($)", float(0.75 * row.p_promo), float(1.25 * row.p_promo),
                            float(row.p_promo), 0.10, key=f"pp{pid}")
        m_bar = st.slider("Retailer margin target", 0.10, 0.55, float(row.m_bar), 0.01, key=f"mb{pid}")
        lam_mult = st.slider("Margin penalty λ (x baseline)", 0.0, 4.0, 1.0, 0.1)
        a_off = st.slider("Off-invoice a_off ($)", 0.0, float(0.2 * row.p_list), 0.0, 0.05, key=f"ao{pid}")
        a_scan = st.slider("Scan-back a_scan ($)", 0.0, float(0.2 * row.p_list), float(0.1 * row.p_list), 0.05,
                           key=f"as{pid}")
        phi = st.slider("Diverting penalty φ", 0.0, 3.0, float(CONS["phi_div"]), 0.1)
        delta_max = st.slider("DMA parity Δmax ($)", 0.0, 1.5, float(CONS["delta_max"]), 0.05)
        budget_mult = st.slider("Trade budget B (x status quo)", 0.0, 3.0, 1.0, 0.1)
    overrides = {"c_w": c_w, "p_promo": p_promo, "m_bar": m_bar, "lam": lam_mult * float(row.lam)}
    curve = eng.reaction_curve(pid, a_off, a_scan, overrides, phi)
    with right:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06)
        fig.add_trace(go.Scatter(x=curve.p_w, y=curve.p_r, name="retail price p_r*",
                                 line={"color": BLUE, "shape": "hv"}), row=1, col=1)
        fig.add_hline(y=p_promo, line_dash="dash", line_color=MUTED, row=1, col=1)
        fig.add_trace(go.Scatter(x=curve.p_w, y=curve.wholesaler_profit, name="wholesaler profit",
                                 line={"color": ORANGE, "shape": "hv"}), row=2, col=1)
        fig.add_trace(go.Scatter(x=curve.p_w, y=curve.retailer_profit, name="retailer profit",
                                 line={"color": AQUA, "shape": "hv"}), row=2, col=1)
        fig.update_yaxes(title_text="p_r* ($)", row=1, col=1)
        fig.update_yaxes(title_text="profit ($/week)", row=2, col=1)
        fig.update_xaxes(title_text="wholesale price p_w ($)", row=2, col=1)
        show(fig, 520, "Retailer best-response step function (dashed: p_promo)")

        scans = np.linspace(0, 0.2 * row.p_list, 25)
        surface = [eng.reaction_curve(pid, a_off, float(s), overrides, phi, points=60) for s in scans]
        heat = go.Figure(go.Surface(x=surface[0].p_w, y=scans, z=[s.wholesaler_profit for s in surface],
                                    colorscale="Blues", colorbar={"title": "$/week"}))
        heat.update_layout(scene={"xaxis_title": "p_w", "yaxis_title": "a_scan", "zaxis_title": "profit"})
        show(heat, 500, "Wholesaler profit surface over (p_w, a_scan)")

        group = eng.pairs[(eng.pairs.sku == sku) & (eng.pairs.dma == row.dma)].account.tolist()
        ids = eng.select([sku], group)
        budget = budget_mult * eng.status_quo_spend(ids)
        result = optimize((sku,), tuple(group), CONS["m_w_min"], delta_max, phi, budget,
                          tuple(overrides.items()))   # overrides apply to every account in the DMA
        s = result["summary"]
        st.subheader(f"Optimal terms for {sku} across {row.dma}")
        cols = st.columns(4)
        cols[0].metric("Wholesaler profit", f"${s['wholesaler_profit']:,.0f}")
        cols[1].metric("Lift vs naive", f"{s['profit_lift_vs_naive_pct']:+.1f}%")
        cols[2].metric("Trade spend / budget", f"${s['trade_spend']:,.0f} / ${s['budget']:,.0f}")
        cols[3].metric("p_w spread", f"${s['max_dma_spread']:.2f}")
        st.dataframe(result["plan"][["account", "channel", "p_w", "a_off", "a_scan", "p_r", "demand",
                                     "wholesaler_profit", "feasible"]], width="stretch", hide_index=True)

# ------------------------------------------------------------------ 3. diagnostics
with tab3:
    account = st.selectbox("Retail account", ACCOUNTS, index=1, key="diag_acc")
    coef = eng.ecm[eng.ecm.account == account]
    st.caption(f"Channel: {coef.channel.iloc[0]}")
    cols = st.columns(4)
    cols[0].metric("τ+ (increase)", f"{coef.tau_up.mean():.2f}")
    cols[1].metric("τ- (cut)", f"{coef.tau_down.mean():.2f}")
    cols[2].metric("θ error-correction speed", f"{coef.theta.mean():.2f}")
    cols[3].metric("β long-run markup", f"{coef.beta.mean():.2f}")
    a, b = st.columns(2)
    with a:
        fig = go.Figure([go.Bar(x=coef.category, y=coef.tau_up, name="τ+", marker_color=BLUE),
                         go.Bar(x=coef.category, y=coef.tau_down, name="τ-", marker_color=ORANGE)])
        show(fig, 360, "Asymmetric pass-through by category")
    with b:
        fig = go.Figure(go.Bar(x=coef.category, y=coef.theta, marker_color=BLUE, name="θ"))
        show(fig, 360, "Error-correction speed θ (more negative = faster)")
    ids = eng.pairs[eng.pairs.account == account].pair_id
    hist = eng.history[eng.history.pair_id.isin(ids)]
    weekly = hist.groupby("week")[["shipments", "units"]].sum()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.08)
    fig.add_trace(go.Scatter(x=weekly.index, y=weekly.shipments / weekly.units, name="shipments / scan units",
                             line={"color": BLUE}), row=1, col=1)
    fig.add_hline(y=1.0, line_dash="dash", line_color=MUTED, row=1, col=1)
    share = hist.assign(on=hist.a_off > 0).groupby("week").on.mean()
    fig.add_trace(go.Bar(x=share.index, y=100 * share, name="% of SKUs on off-invoice", marker_color=ORANGE),
                  row=2, col=1)
    fig.update_xaxes(title_text="week", row=2, col=1)
    show(fig, 430, "Forward-buying ratio and off-invoice activity")
    table = eng.pairs.loc[ids, ["sku", "category"]].assign(
        elasticity=eng.params.loc[ids, "eta"].round(3), promo_lift=eng.params.loc[ids, "delta"].round(3),
        ship_scan_ratio_4w=hist.sort_values("week").groupby("pair_id").ship_scan_ratio_4w.last().loc[ids].round(3).values)
    st.dataframe(table, width="stretch", hide_index=True, height=300)

# ------------------------------------------------------------------ 4. planner
with tab4:
    a, b = st.columns(2)
    skus = a.multiselect("SKUs", SKUS, default=SKUS[:5])
    accounts = b.multiselect("Accounts", ACCOUNTS, default=ACCOUNTS)
    c = st.columns(4)
    m_w_min = c[0].number_input("Margin floor m_w_min", 0.0, 0.6, float(CONS["m_w_min"]), 0.01)
    delta_max = c[1].number_input("DMA parity Δmax ($)", 0.0, 5.0, float(CONS["delta_max"]), 0.05)
    phi = c[2].number_input("Diverting penalty φ", 0.0, 10.0, float(CONS["phi_div"]), 0.1)
    budget_in = c[3].number_input("Trade budget B ($/week, 0 = status quo)", 0.0, value=0.0, step=500.0)
    if not skus or not accounts:
        st.warning("Select at least one SKU and one account.")
    else:
        result = optimize(tuple(skus), tuple(accounts), m_w_min, delta_max, phi, budget_in or None)
        s, plan = result["summary"], result["plan"]
        cols = st.columns(4)
        cols[0].metric("Wholesaler profit", f"${s['wholesaler_profit']:,.0f}", f"{s['profit_lift_vs_naive_pct']:+.1f}% vs naive")
        cols[1].metric("Trade spend", f"${s['trade_spend']:,.0f}", f"budget ${s['budget']:,.0f}", delta_color="off", delta_arrow="off")
        cols[2].metric("Largest DMA spread", f"${s['max_dma_spread']:.2f}", f"limit ${delta_max:.2f}", delta_color="off", delta_arrow="off")
        cols[3].metric("Infeasible pairs", s["infeasible_pairs"])
        if not s["budget_met"]:
            st.error("The trade budget could not be met.")
        if s["infeasible_pairs"]:
            st.warning("Some pairs cannot meet the margin floor; see the 'feasible' column.")
        st.dataframe(plan, width="stretch", hide_index=True, height=420)
        st.download_button("Download promotion plan (CSV)", plan.to_csv(index=False), "promotion_plan.csv",
                           "text/csv")

# ------------------------------------------------------------------ 5. math and telemetry
with tab5:
    st.subheader("Mathematical architecture")
    for title, tex in FORMULAS:
        st.markdown(f"**{title}**")
        st.latex(tex)
    st.subheader("Parameter glossary")
    st.markdown(markdown_glossary())
    st.subheader("GPU telemetry")
    info = telemetry()
    cols = st.columns(4)
    cols[0].metric("Device", info.get("device_name", "CPU").removeprefix("NVIDIA GeForce "))
    cols[1].metric("CUDA", info.get("cuda", "n/a"))
    cols[2].metric("Memory in use", f"{info.get('memory_used_gb', 0)} / {info.get('memory_total_gb', 0)} GB")
    cols[3].metric("UI process peak", f"{info.get('process_peak_gb', 0)} GB")
    st.subheader("Live API tester")
    api = f"http://{cfg['serving']['api_host']}:{cfg['serving']['api_port']}"
    examples = {
        "GET /health": None,
        "POST /api/v1/predict/demand-and-passthrough": {"sku": "SKU-001", "account": "ACC-02", "p_w": 11.0,
                                                        "a_off": 0.0, "a_scan": 1.0},
        "POST /api/v1/optimize/bilevel": {"skus": ["SKU-001"], "delta_max": 0.25},
        "POST /api/v1/simulate/trade-spend": {"skus": ["SKU-001"], "points": 5},
    }
    choice = st.selectbox("Endpoint", list(examples))
    method, path = choice.split(" ")
    payload = st.text_area("JSON body", json.dumps(examples[choice], indent=2) if examples[choice] else "",
                           height=160, key=f"body_{path}")
    if st.button("Send request") or method == "GET":
        try:
            response = requests.request(method, api + path, json=json.loads(payload) if payload else None, timeout=60)
            st.write(f"HTTP {response.status_code}")
            st.json(response.json(), expanded=2)
        except json.JSONDecodeError as err:
            st.error(f"Invalid JSON: {err}")
        except requests.RequestException:
            st.warning(f"API not reachable at {api}. Start it with `python -m src.api.app`.")

# ------------------------------------------------------------------ 6. end-to-end flow
def md(text: str) -> str:
    """Keep dollar signs from being read as math delimiters."""
    return text.replace("$", "\\$")


def render_flow(flow: dict) -> None:
    st.markdown(f"#### {md(flow['title'])}")
    message = md(f"{flow['verdict']}: predicted change {money(flow['predicted_change'])}, "
                 f"true change {money(flow['true_change'])} per week")
    (st.success if flow["correct"] else st.warning)(message + ("" if flow["correct"] else " (direction wrong)"))
    st.markdown(" → ".join(f"**{s['stage']}** {md(s['summary'])}" for s in flow["stages"]))
    for start in (0, 3):
        for col, stage in zip(st.columns(3), flow["stages"][start:start + 3]):
            with col.container(border=True):
                st.markdown(f"**Stage {stage['stage']}: {stage['name']}**")
                st.table(pd.DataFrame([[md(k), md(v)] for k, v in stage["metrics"]],
                                      columns=["Metric", "Value"]).set_index("Metric"))
    left, right = st.columns([3, 2])
    terms = flow["terms"]
    curve = eng.reaction_curve(flow["pair_id"], terms["a_off"], terms["a_scan"])
    with left:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08)
        for r, (column, name, color) in enumerate((("p_r", "retail price p_r*", BLUE),
                                                   ("wholesaler_profit", "wholesaler profit", ORANGE)), 1):
            fig.add_trace(go.Scatter(x=curve.p_w, y=curve[column], name=name,
                                     line={"color": color, "shape": "hv"}), row=r, col=1)
            fig.add_vline(x=terms["p_w"], line_dash="dash", line_color=MUTED, row=r, col=1)
        fig.update_xaxes(title_text="wholesale price p_w ($); dashed = chosen", row=2, col=1)
        fig.update_layout(height=380, template="plotly_white", margin={"l": 10, "r": 10, "t": 40, "b": 10},
                          title="Best response at the chosen allowances", legend={"orientation": "h", "y": -0.25})
        st.plotly_chart(fig, width="stretch", key=f"curve_{flow['slug']}")
    with right:
        values = [flow["true_profit"][p] for p in POLICIES]
        fig = go.Figure(go.Bar(x=[POLICIES[p][0] for p in POLICIES], y=values,
                               marker_color=[POLICIES[p][1] for p in POLICIES], texttemplate="$%{y:,.0f}"))
        fig.update_layout(height=380, template="plotly_white", margin={"l": 10, "r": 10, "t": 40, "b": 10},
                          title="True weekly wholesaler profit")
        st.plotly_chart(fig, width="stretch", key=f"bar_{flow['slug']}")


with tab6:
    flows = read_json(out_dir("metrics") / "flow_examples.json")
    st.subheader("Overall metrics by stage")
    st.dataframe(pd.DataFrame(flows["overall"], columns=["Stage", "Metric", "Value"]), width="stretch",
                 hide_index=True, height="content")
    st.subheader("All examples")
    st.dataframe(pd.DataFrame([{"Example": f["title"], "Verdict": f["verdict"],
                                "Predicted change ($/week)": round(f["predicted_change"]),
                                "True change ($/week)": round(f["true_change"]),
                                "Direction matches": "yes" if f["correct"] else "no"} for f in flows["flows"]]),
                 width="stretch", hide_index=True)
    st.caption("Two examples per channel: the largest and smallest change predicted by the model. These are "
               "extremes, not typical pairs. The synthetic truth is used only afterwards to check them.")
    st.subheader("Stage-by-stage flows")
    for inner, flow in zip(st.tabs([f["label"] for f in flows["flows"]]), flows["flows"]):
        with inner:
            render_flow(flow)
