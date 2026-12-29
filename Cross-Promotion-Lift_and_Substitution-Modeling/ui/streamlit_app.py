"""Six-tab retail workbench over the trained posterior (same inference engine as the REST API)."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from src.flow import EXAMPLE_HEADERS, FLOW_TYPES, STAGES, examples_table  # noqa: E402
from src.optimizer import COMPONENTS  # noqa: E402
from src.serving import PromoEngine  # noqa: E402
from src.utils import load_config, nvidia_smi, out_dir  # noqa: E402

BLUE, RED, GREEN = "#257de0", "#ec4647", "#008a17"
LABELS = {"incremental": "Incremental units margin", "subsidy": "Discount subsidy",
          "cannibalization": "Cannibalization loss", "halo": "Halo lift", "spillover": "Residual spillover"}

st.set_page_config(page_title="Cross-Promotion Workbench", layout="wide")
CFG = load_config()


@st.cache_resource
def get_engine() -> PromoEngine:
    return PromoEngine(CFG)


@st.cache_data
def get_calendar(weeks: int) -> pd.DataFrame:
    return pd.DataFrame(get_engine().optimize_calendar(weeks=weeks))


engine = get_engine()
report = engine.metrics("evaluation_report")
convergence = engine.metrics("convergence")
vif = engine.metrics("graph_vif_diagnostics")
names = dict(zip(engine.skus.sku_id, engine.skus["name"]))


def label(sku_id: str) -> str:
    return f"{sku_id} · {names[sku_id]}"


def money(value: float) -> str:
    """Signed dollars with the dollar sign escaped so Streamlit markdown does not read it as LaTeX."""
    return f"{'-' if value < 0 else ''}\\${abs(value):,.0f}"


def table(frame: pd.DataFrame, **kwargs) -> None:
    st.dataframe(frame, hide_index=True, width="stretch", **kwargs)


def roi_view(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Rank": frame["rank"], "SKU": frame["name"], "Depth": frame.discount_depth.map("{:.0%}".format),
        "E[ΔΠ] $": frame.expected_net_profit.round(1), "5%": frame.p05.round(1), "95%": frame.p95.round(1),
        "P(ΔΠ>0)": frame.prob_positive.round(2), "Own lift": frame.promoted_lift_pct.map("{:.0%}".format),
        "Cannibalization $": frame.cannibalization.round(1), "Halo $": frame.halo.round(1),
        "Verdict": frame.verdict, "False Winner": frame.false_winner.map({True: "⚠ yes", False: ""})})


def waterfall_figure(result: dict) -> go.Figure:
    """Margin decomposition of a ``PromoEngine.simulate`` result with 90% posterior bands."""
    parts = [result["margin"][k] for k in COMPONENTS] + [result["net_profit"]]
    means = [p["mean"] for p in parts]
    ends = list(np.cumsum(means[:-1])) + [means[-1]]
    x = [f"{name}<br><b>{m:+,.0f}</b>"
         for name, m in zip([LABELS[k] for k in COMPONENTS] + ["Net margin change"], means)]
    fig = go.Figure(go.Waterfall(
        x=x, y=means, measure=["relative"] * len(COMPONENTS) + ["total"],
        increasing={"marker": {"color": GREEN}}, decreasing={"marker": {"color": RED}},
        totals={"marker": {"color": BLUE}}))
    fig.add_trace(go.Scatter(x=x, y=ends, mode="markers", marker={"color": "#191919", "size": 1},
                             showlegend=False, hoverinfo="skip", error_y={
                                 "type": "data", "symmetric": False,
                                 "array": [p["p95"] - p["mean"] for p in parts],
                                 "arrayminus": [p["mean"] - p["p05"] for p in parts]}))
    fig.update_layout(height=430, showlegend=False, yaxis_title="Contribution margin ($)",
                      title="Margin decomposition with 90% posterior bands", margin={"t": 50})
    return fig


def render_flow(flow: dict) -> None:
    res = flow["result"]
    st.markdown(f"#### {flow['title']}")
    banner = (f"**{res['verdict']}** · P(net > 0) = {res['prob_positive']:.2f} · agrees with ground truth: "
              f"{'yes' if res['correct'] else 'no'}")
    (st.success if res["verdict"] == "APPROVE" else st.error)(banner)
    nodes = "".join(f's{s["stage"]} [label="{s["stage"]}. {s["name"]}\\n{s["summary"]}"];' for s in flow["stages"])
    st.graphviz_chart("digraph { rankdir=TB; node [shape=box, style=rounded, fontsize=11, width=6]; "
                      f"{nodes} s1->s2->s3->s4->s5->s6; }}", width="content")
    for stage in flow["stages"]:
        st.markdown(f"##### Stage {stage['stage']}: {stage['name']}")
        table(pd.DataFrame(stage["metrics"], columns=["Metric", "Value"]), height=38 + 35 * len(stage["metrics"]))
        if stage["name"] == "Campaign simulation":
            st.plotly_chart(waterfall_figure(engine.simulate(flow["campaign"])), key=f"flow_{flow['slug']}")


st.title("Cross-Promotion Lift and Substitution Workbench")
overview, explorer, simulator, calendar_tab, theory, flow_tab = st.tabs(
    ["Executive Overview", "Dual-Graph Explorer", "Promotion Simulator", "Calendar Optimizer", "Model Theory",
     "End-to-End Flow"])

with overview:
    acc, rec = report["accuracy"], report["recovery"]
    wrong = {m: sum(k["wrong_sign_count"] for k in rec[m].values()) for m in rec}
    cols = st.columns(4)
    cols[0].metric("Co-promo holdout RMSE", f"{acc['bayesian']['co_promo']['rmse']:.1f}",
                   f"{acc['bayesian']['co_promo']['rmse'] - acc['ridge']['co_promo']['rmse']:+.1f} vs ridge",
                   delta_color="inverse")
    cols[1].metric("Wrong-sign cross effects", wrong["bayesian"], f"{wrong['bayesian'] - wrong['ridge']} vs ridge",
                   delta_color="inverse")
    cols[2].metric("Approved SKU promotions", f"{report['roi']['approved']} / {len(engine.skus)}")
    cols[3].metric("False Winners flagged", report["roi"]["false_winners"])

    st.subheader("Holdout accuracy vs baselines")
    model_names = {"bayesian": "Sign-constrained Bayesian", "ridge": "Unconstrained ridge",
                   "poisson": "Single-SKU Poisson"}
    table(pd.DataFrame([{"Model": model_names[m], "Weeks": seg, "n": v["n"], "RMSE": round(v["rmse"], 2),
                         "MAE": round(v["mae"], 2), "WAPE": f"{v['wape']:.1%}"}
                        for m, segs in acc.items() for seg, v in segs.items()]), height=460)

    left, right = st.columns(2)
    with left:
        st.subheader("Sign-flip prevention audit")
        table(pd.DataFrame([{"Model": model_names[m], "Effect": kind, "Wrong-sign edges": v["wrong_sign_count"],
                             "Edges": v["learned_edges"], "R² (all)": round(v["r2"], 3),
                             "R² (matched)": round(v["r2_matched"], 3)}
                            for m, kinds in rec.items() for kind, v in kinds.items()]))
        audit = report["decision_audit"]
        st.caption(f"Against ground truth at {audit['discount_depth']:.0%} depth: {audit['approved_and_profitable']} "
                   f"of {audit['approved']} approvals are truly profitable; {audit['rejected_but_profitable']} "
                   "profitable promotions were rejected.")
    with right:
        st.subheader("GPU runtime")
        smi = nvidia_smi()
        table(pd.DataFrame({"Item": ["Training device", "JAX backend", "Peak JAX memory (MB)", "SVI seconds",
                                     "NUTS seconds", "Max R-hat", "Min ESS", "Divergences", "Current GPU"],
                            "Value": [str(convergence.get(k, "n/a")) for k in (
                                "device", "jax_backend", "jax_peak_mb", "svi_seconds", "nuts_seconds", "max_rhat",
                                "min_ess_bulk", "divergences")] + [smi.get("name", "none")]}))

    ranking = get_calendar(1)
    st.subheader("Top 5 promotions by risk-adjusted net margin")
    table(roi_view(ranking.head(5)))
    st.subheader("Bottom 5 promotions")
    table(roi_view(ranking.tail(5)))

with explorer:
    sku = st.selectbox("SKU", list(engine.skus.sku_id), format_func=label, key="graph_sku")
    graph = engine.sku_graph(sku)
    beta = engine.draws["beta"][:, engine.position(sku)]
    st.markdown(f"**Own-price elasticity** $\\beta_i$ = {beta.mean():.2f} "
                f"(90% interval {np.percentile(beta, 5):.2f} to {np.percentile(beta, 95):.2f})")
    left, right = st.columns(2)
    for column, key, title, color in (
            (left, "substitutes", "Substitutes $\\mathcal{S}_i$: promotions that cannibalize this SKU", RED),
            (right, "complements", "Complements $\\mathcal{C}_i$: promotions that lift this SKU", GREEN)):
        with column:
            st.markdown(f"#### {title}")
            edges = graph[key]
            if not edges:
                st.info("No neighbours passed the graph thresholds.")
                continue
            fig = go.Figure(go.Scatter(
                x=[e["gamma"]["mean"] for e in edges], y=[e["name"] for e in edges], mode="markers",
                marker={"color": color, "size": 10},
                error_x={"type": "data", "symmetric": False,
                         "array": [e["gamma"]["p95"] - e["gamma"]["mean"] for e in edges],
                         "arrayminus": [e["gamma"]["mean"] - e["gamma"]["p05"] for e in edges]}))
            fig.update_layout(height=300, margin={"l": 10, "r": 10, "t": 10, "b": 30},
                              xaxis_title="γ (posterior mean, 90% interval)")
            fig.add_vline(x=0, line_color="#888888")
            st.plotly_chart(fig, key=f"edges_{key}")
            table(pd.DataFrame([{"SKU": e["name"], "γ": round(e["gamma"]["mean"], 3),
                                 "cosine": round(e["cosine"], 2), "PMI": round(e["pmi"], 2)} for e in edges]))
    features = out_dir(CFG, "feature_visualizations")
    st.subheader("Similarity and co-occurrence")
    st.image(str(features / "pmi_and_similarity_heatmaps.png"), width="stretch")
    st.image(str(features / "substitution_complement_network.png"), width="stretch")
    st.subheader("Collinearity diagnostics (VIF)")
    cols = st.columns(4)
    cols[0].metric("Max VIF, all promo columns", f"{vif['before']['max']:.1f}")
    cols[1].metric("Max VIF, neighbours only", f"{vif['after']['max']:.1f}")
    cols[2].metric("Substitute edge recall", f"{vif['sub_edges']['recall']:.0%}")
    cols[3].metric("Complement edge precision", f"{vif['comp_edges']['precision']:.0%}")
    st.image(str(features / "collinearity_vif_comparison.png"), width="stretch")

with simulator:
    ranking = get_calendar(1)
    default = [ranking.sku_id.iloc[0], ranking[ranking.false_winner].sku_id.iloc[-1]]
    chosen = st.multiselect("SKUs to promote (1 to 3)", list(engine.skus.sku_id), default=default,
                            format_func=label, max_selections=3)
    if not chosen:
        st.info("Select at least one SKU.")
    else:
        cols = st.columns(len(chosen) + 1)
        campaign = {s: cols[i].slider(f"Discount % · {names[s]}", 5, 50, 25, 5, key=f"depth_{s}") / 100
                    for i, s in enumerate(chosen)}
        weeks = cols[-1].slider("Duration (weeks)", 1, 8, 1)
        result = engine.simulate(campaign, weeks)
        net = result["net_profit"]
        message = (f"**{result['verdict']}** · P(ΔΠ > 0) = {result['prob_positive']:.2f} · "
                   f"E[ΔΠ] = {money(net['mean'])} (90%: {money(net['p05'])} to {money(net['p95'])})")
        if result["verdict"] == "APPROVE":
            st.success(message)
        else:
            st.error(f"{message} · main driver: {result['rejection_driver']}")
        cols = st.columns(4)
        for column, (key, title) in zip(cols, (("promoted_lift", "Promoted unit lift"),
                                               ("cannibalization", "Cannibalized units"),
                                               ("halo", "Halo units"), ("spillover", "Spillover units"))):
            column.metric(title, f"{result['units'][key]['mean']:+,.0f}")
        fig = waterfall_figure(result)
        st.plotly_chart(fig, key="waterfall")
        left, right = st.columns(2)
        with left:
            st.markdown("#### Posterior of net margin change")
            draws = engine.simulate_raw(campaign, weeks)["net"]
            hist = go.Figure(go.Histogram(x=draws, nbinsx=40, marker_color=BLUE))
            hist.add_vline(x=0, line_color=RED)
            hist.update_layout(height=330, xaxis_title="ΔΠ ($)", yaxis_title="draws", margin={"t": 10})
            st.plotly_chart(hist, key="posterior")
        with right:
            st.markdown("#### Most affected non-promoted SKUs")
            table(pd.DataFrame([{"SKU": a["name"], "Δ units": round(a["delta_units"], 1),
                                 "Δ margin $": round(a["delta_margin"], 1)} for a in result["affected_skus"]]))

with calendar_tab:
    weeks = st.slider("Campaign duration (weeks)", 1, 8, 1, key="calendar_weeks")
    ranking = get_calendar(weeks)
    st.caption("Best discount depth per SKU, ranked by E[ΔΠ] − 0.5·SD. A False Winner lifts its own units by "
               "15% or more while losing category margin.")
    only_false = st.checkbox("Show only False Winners")
    table(roi_view(ranking[ranking.false_winner] if only_false else ranking), height=520)
    st.subheader("Own volume lift vs net category margin")
    fig = go.Figure()
    for flag, name, color in ((False, "Other promotions", BLUE), (True, "False Winner trap", RED)):
        part = ranking[ranking.false_winner == flag]
        fig.add_trace(go.Scatter(x=part.promoted_lift_pct, y=part.expected_net_profit, mode="markers", name=name,
                                 text=part["name"], marker={"color": color, "size": 9}))
    fig.add_hline(y=0, line_color="#888888")
    fig.update_layout(height=420, xaxis_title="Own unit lift", xaxis_tickformat=".0%",
                      yaxis_title="E[ΔΠ net] ($)", margin={"t": 20})
    st.plotly_chart(fig, key="false_winner")

with theory:
    # the doc uses ```math fences so GitHub renders it; Streamlit needs $$ blocks
    theory = (ROOT / "docs" / "MATHEMATICAL_FORMULATION.md").read_text(encoding="utf-8")
    st.markdown(re.sub(r"```math\n(.*?)\n```", r"$$\n\1\n$$", theory, flags=re.S))

with flow_tab:
    flows = engine.metrics("flow_examples")
    st.markdown(" → ".join(f"**{i}. {name}**" for i, name in enumerate(STAGES, 1)))
    st.subheader("Overall metrics by stage")
    table(pd.DataFrame(flows["overall"], columns=["Stage", "Metric", "Value"]),
          height=38 + 35 * len(flows["overall"]))
    st.subheader("All examples")
    table(pd.DataFrame(examples_table(flows["flows"]), columns=EXAMPLE_HEADERS),
          height=38 + 35 * len(flows["flows"]))
    st.subheader("Stage-by-stage flows")
    st.caption("Margins are weekly. " + " ".join(f"{name}: {rule}." for name, _, rule in FLOW_TYPES.values()))
    for panel, flow in zip(st.tabs([f["label"] for f in flows["flows"]]), flows["flows"]):
        with panel:
            render_flow(flow)
