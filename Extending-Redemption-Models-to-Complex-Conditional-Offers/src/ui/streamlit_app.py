"""Six-tab workbench over the trained models."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.features.offer_decomposer import parse_offer
from src.formulas import FORMULAS
from src.serving import Service, ShopperState
from src.utils import out_dir, read_json

BLUE, ORANGE, AQUA, VIOLET, GREY = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#b9bec6"
ALL = "All shoppers"


def render_flow(flow):
    st.markdown(f"#### {flow['title']}")
    banner = (f"**{flow['verdict']}** · model {money(flow['result']['expected'], 3)} per shopper · truth "
              f"{money(flow['result']['true'], 3)} · " + ("same sign" if flow["correct"] else "**the model is wrong here**"))
    (st.success if flow["verdict"] == "LAUNCH" and flow["correct"] else
     st.info if flow["correct"] else st.warning)(banner)
    nodes = "".join(f's{s["stage"]} [label="{s["stage"]}. {s["name"]}\\n{s["summary"]}"];' for s in flow["stages"])
    nodes = nodes.replace("$", "USD ")
    st.graphviz_chart("digraph { rankdir=TB; node [shape=box, style=rounded, fontsize=11, width=6]; "
                      f"{nodes} s1->s2->s3->s4->s5->s6; }}")
    for stage in flow["stages"]:
        st.markdown(f"##### Stage {stage['stage']}: {stage['name']}")
        st.table(pd.DataFrame(stage["metrics"], columns=["Metric", "Value"]).set_index("Metric")
                 .map(lambda v: v.replace("$", "\\$")))
        if stage["stage"] == 5:
            flow_chart(flow)


def flow_chart(flow):
    data, fig = flow["chart"], go.Figure()
    if data["type"] == "margin":
        fig.add_bar(x=data["labels"], y=data["model"], name="model", marker_color=BLUE)
        fig.add_bar(x=data["labels"], y=data["truth"], name="synthetic truth", marker_color=GREY)
        title, axis = "Margin per shopper, model against truth", "$"
    else:
        labels = [k.replace("_", " ") for k in data["labels"]]
        fig.add_bar(x=labels, y=data["without"], name="without bundle", marker_color=GREY)
        fig.add_bar(x=labels, y=data["with"], name="with bundle", marker_color=BLUE)
        title, axis = "Choice shares", "share"
    fig.update_layout(title=title, yaxis_title=axis, height=320, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, key=f"flow_{flow['slug']}")


def end_to_end():
    path = metrics_dir / "flow_examples.json"
    if not path.exists():
        st.info("Run `python -m src.flow` to build the end-to-end examples.")
        return
    flows = read_json(path)
    st.subheader("Overall metrics by stage")
    st.table(pd.DataFrame(flows["overall"], columns=["Stage", "Metric", "Value"]).set_index("Stage")
             .map(lambda v: v.replace("$", "\\$")))
    st.subheader("All examples")
    st.dataframe(pd.DataFrame([{"Example": f["title"], "Verdict": f["verdict"],
                                "Model margin ($)": round(f["result"]["expected"], 3),
                                "True margin ($)": round(f["result"]["true"], 3),
                                "Sign matches": "yes" if f["correct"] else "no"} for f in flows["flows"]]),
                 hide_index=True)
    st.caption("Examples are chosen from model estimates only; the synthetic truth is used afterwards to check them.")
    st.subheader("Stage-by-stage flows")
    for tab, flow in zip(st.tabs([f["label"] for f in flows["flows"]]), flows["flows"]):
        with tab:
            render_flow(flow)


def money(value, digits=2):
    return f"{'-' if value < 0 else ''}${abs(value):.{digits}f}"

st.set_page_config(page_title="Conditional Offer Workbench", layout="wide")


@st.cache_resource(show_spinner="Loading models...")
def get_service() -> Service:
    return Service()


service = get_service()
cfg = service.cfg
metrics_dir = out_dir(cfg, "metrics")


def chart(fig, title, x, y, height=360):
    fig.update_layout(title=title, xaxis_title=x, yaxis_title=y, height=height, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig)


def segment_picker(key, default=0):
    choice = st.selectbox("Shopper segment", [ALL] + service.segments, index=default, key=key)
    return None if choice == ALL else choice


def offer_inputs(prefix):
    """Widgets for a multi-tier or basket offer, seeded from retail presets."""
    presets = {"Spend $60 get $3, $90 get $6": ("multi", [(60, 3.0), (90, 6.0)]),
               "Spend $50 get $2": ("multi", [(50, 2.0)]),
               "Three tiers: 40 / 70 / 100": ("multi", [(40, 1.5), (70, 4.0), (100, 8.0)]),
               "Buy 4 snacks, get 20% off": ("basket", ("Snacks", 4, 20)),
               "Buy 3 household items, get 25% off": ("basket", ("Household", 3, 25))}
    name = st.selectbox("Scenario", list(presets), key=f"{prefix}_preset")
    kind, values = presets[name]
    key = f"{prefix}_{name}"
    if kind == "multi":
        tiers = []
        for i, (t, r) in enumerate(values):
            a, b = st.columns(2)
            tiers.append({"threshold": a.slider(f"Tier {i + 1} spend ($)", 20, 180, t, key=f"{key}_t{i}"),
                          "reward": b.slider(f"Tier {i + 1} reward ($)", 0.5, 30.0, r, 0.5, key=f"{key}_r{i}")})
        offer = {"type": "multi_tier", "tiers": tiers}
    else:
        category, units, pct = values
        category = st.selectbox("Category", service.categories, service.categories.index(category), key=f"{key}_c")
        a, b = st.columns(2)
        offer = {"type": "basket", "category": category,
                 "min_units": a.slider("Minimum units", 1, 12, units, key=f"{key}_n"),
                 "discount_pct": b.slider("Discount (%)", 2, 40, pct, key=f"{key}_z") / 100}
    a, b = st.columns(2)
    offer["multi_category"] = a.checkbox("Needs several categories", key=f"{key}_multi")
    offer["exact_sku"] = b.checkbox("Needs exact SKUs", key=f"{key}_exact")
    return offer


def overview():
    info = service.health()
    summary = read_json(metrics_dir / "evaluation_summary.json")
    data = read_json(out_dir(cfg, "data") / "dataset_summary.json")
    kpi = summary["kpis"]
    st.subheader("System")
    cols = st.columns(4)
    cols[0].metric("Device", info["device"].upper())
    cols[1].metric("GPU", (info["gpu_name"] or "none").replace("NVIDIA GeForce ", ""))
    cols[2].metric("Trips", f"{data['trips']:,}")
    cols[3].metric("Shoppers / SKUs", f"{data['shoppers']:,} / {data['skus']:,}")
    st.subheader("Holdout KPIs")
    cols = st.columns(4)
    cols[0].metric("Bunching calibration error", f"{kpi['bce']:.2%}")
    cols[1].metric("Organic subsidy rate", f"{kpi['osr']:.1%}")
    cols[2].metric("Incremental margin / shopper", money(kpi['delta_gm']))
    cols[3].metric("Bundle cannibalization ratio", f"{kpi['bcr']:.2f}")
    st.caption("Margin and OSR are model estimates. The synthetic truth, shown in the table, lets you judge them.")
    table = pd.DataFrame(summary["by_segment"]).T[
        ["redemption_rate", "delta_gm_model", "delta_gm_true", "osr_model", "osr_probabilistic", "osr_true",
         "incremental_model", "incremental_true"]]
    st.dataframe(table.astype(float).round(3))
    st.subheader("Diagnostics")
    for folder in ("plots", "feature_visualizations"):
        files = sorted(out_dir(cfg, folder).glob("*.png"))
        cols = st.columns(2)
        for i, path in enumerate(files):
            cols[i % 2].image(str(path), caption=path.stem.replace("_", " "))


def decomposer():
    left, right = st.columns([1, 2])
    with left:
        kind = st.radio("Offer family", ["Spend / basket", "Bundle"], horizontal=True)
        if kind == "Bundle":
            names = [f["name"] for f in service.families]
            fam = names.index(st.selectbox("Bundle", names, key="dec_family"))
            variant = st.radio("Variant", ["duo", "trio"], 1, horizontal=True)
            default = service.families[fam][f"{variant}_price"]
            price = st.slider("Bundle price ($)", 0.5, float(round(default * 1.8, 1)), float(default), 0.1,
                              key=f"dec_price_{fam}_{variant}")
        else:
            offer = offer_inputs("dec")
    with right:
        if kind == "Bundle":
            out = service.decompose({"type": "bundle", "family_id": fam, "variant": variant, "bundle_price": price})
            cols = st.columns(3)
            cols[0].metric("List savings", f"${out['list_savings']:.2f}")
            cols[1].metric("PMI", f"{out['pmi']:.2f}")
            cols[2].metric("Price advantage (dP_B)", f"${out['delta_p_b']:.2f}")
            return
        rows = []
        for segment in service.segments:
            for i, tier in enumerate(service.decompose(offer, {"segment": segment})["tiers"]):
                rows.append({"segment": segment, "tier": i + 1, **tier})
        frame = pd.DataFrame(rows)
        for column, title, axis in (("delta_b", "Threshold distance (dB)", frame.delta_b_unit[0]),
                                    ("r_marg", "Median marginal discount rate (log scale)", "r_marg"),
                                    ("organic_qualifier_share", "Organic qualifiers", "share")):
            fig = go.Figure()
            for (tier, group), color in zip(frame.groupby("tier"), (BLUE, ORANGE, AQUA)):
                fig.add_bar(x=group.segment, y=group[column], name=f"tier {tier}", marker_color=color)
            if column == "r_marg":
                fig.update_yaxes(type="log")
            chart(fig, title, "", axis, 300)
        st.metric("Hurdle complexity H (top tier)", f"{frame.h_m.iloc[-1]:.2f}")
        st.dataframe(frame.drop(columns="delta_b_unit").round(3))


def simulator():
    left, right = st.columns([1, 2])
    with left:
        segment = segment_picker("sim_segment", 1)
        offer = offer_inputs("sim")
    with right:
        pred = service.predict_hurdle(offer, {"segment": segment})
        top = pred["tiers"][0]
        cols = st.columns(4)
        cols[0].metric("P(qualify), tier 1", f"{top['p_qual']:.1%}",
                       f"{(top['p_qual'] - top['p_qual_no_offer']) * 100:+.1f} pts vs no offer")
        cols[1].metric("Bunching probability", f"{top['pi_bunch']:.1%}")
        cols[2].metric("Organic subsidy rate", f"{pred['osr']:.1%}", help="Probabilistic: "
                       f"{pred['osr_probabilistic']:.1%}")
        cols[3].metric("Incremental margin", money(pred['delta_gm']))

        # simulate the predicted spend distribution from the fitted model
        T, R, is_units, price, category = service.ladder(parse_offer(offer))
        pop = service.population(ShopperState(segment=segment), is_units, category)
        base = pop["baseline"].cpu().numpy()
        rng = np.random.default_rng(cfg["seed"])
        n = 60000
        b0 = rng.choice(base, n)
        if is_units:
            organic = rng.poisson(b0).astype(float)
        else:
            organic = b0 * rng.choice(service.residuals["spend"].ratios.cpu().numpy(), n)
        first = T[0]
        extra = max(top["p_qual"] - top["p_qual_no_offer"], 0)
        below = np.flatnonzero(organic < first)
        # movers are the shoppers closest to the threshold
        closeness = rng.random(len(below)) * np.exp(-6 * (first - organic[below]) / first)
        movers = below[np.argsort(-closeness)[:int(extra * n)]]
        result = organic.copy()
        bunch = rng.random(len(movers)) < top["pi_bunch"]
        spread = np.where(bunch, np.abs(rng.normal(0, 1.2, len(movers))),
                          rng.gamma(2.0, max(top["expected_excess"], 0.5) / 2, len(movers)))
        result[movers] = first + (np.floor(spread) if is_units else spread)
        width = 1 if is_units else 2
        hi = max(first * 2.2, np.percentile(result, 98))
        edges = np.arange(first % width, hi + width, width)
        fig = go.Figure()
        mid = edges[:-1] + width / 2
        fig.add_bar(x=mid, y=np.histogram(organic, edges)[0] / n, name="no offer", marker_color=GREY, opacity=0.8)
        fig.add_scatter(x=mid, y=np.histogram(result, edges)[0] / n, name="with offer", mode="lines",
                        line=dict(color=BLUE, width=2))
        for t in T:
            fig.add_vline(x=t, line_dash="dash", line_color=ORANGE)
        fig.update_layout(barmode="overlay")
        chart(fig, "Simulated distribution (dashed: thresholds)", "units" if is_units else "basket spend ($)",
              "share of trips")
        shares = {"Organic qualifiers": float((organic >= first).mean()),
                  "Threshold stretchers": len(movers) / n,
                  "Below threshold": float((result < first).mean())}
        fig = go.Figure(go.Bar(x=list(shares.values()), y=list(shares), orientation="h",
                               marker_color=[VIOLET, BLUE, GREY], text=[f"{v:.1%}" for v in shares.values()]))
        chart(fig, "Who redeems (tier 1)", "share of trips", "", 250)
        st.dataframe(pd.DataFrame(pred["tiers"]).round(3))


def bundle_lab():
    left, right = st.columns([1, 2])
    names = [f["name"] for f in service.families]
    with left:
        fid = names.index(st.selectbox("Bundle family", names))
        segment = segment_picker("lab_segment", 4)
        fam = service.families[fid]
        fitted = service.bundle.parameters_dict()
        full = sum(fam["prices"])
        trio = st.slider("Trio bundle price ($)", float(round(full * 0.4, 1)), float(round(full * 1.1, 1)),
                         float(round(fam["trio_price"], 1)), 0.1, key=f"trio_{fid}")
        default_delta = fitted["delta"][service.segments.index(segment)] if segment else float(np.mean(fitted["delta"]))
        delta = st.slider("Synergy (delta)", -1.0, 3.0, float(round(default_delta, 2)), 0.05, key=f"delta_{segment}")
        la = st.slider("Lambda, a la carte nest", 0.1, 1.0, float(round(fitted["lambda_a"], 2)), 0.01)
        lb = st.slider("Lambda, bundle nest", 0.1, 1.0, float(round(fitted["lambda_b"], 2)), 0.01)
        st.caption("Component prices: " + ", ".join(f"${p:.2f}" for p in fam["prices"]))
    request = {"family_id": fid, "segment": segment, "trio_price": trio, "delta_synergy": delta,
               "lambda_a": la, "lambda_b": lb}
    out = service.predict_bundle(request)
    with right:
        cols = st.columns(4)
        cols[0].metric("P(bundle)", f"{out['p_bundle']:.1%}")
        cols[1].metric("Cannibalization ratio", f"{out['bcr']:.2f}")
        cols[2].metric("Incremental margin", money(out['delta_gm'], 3))
        cols[3].metric("Inclusive values A / B", f"{out['inclusive_value_a']:.2f} / {out['inclusive_value_b']:.2f}")
        fig = go.Figure()
        labels = [k.replace("_", " ") for k in out["shares"]]
        fig.add_bar(x=labels, y=list(out["shares_without_bundle"].values()), name="without bundle", marker_color=GREY)
        fig.add_bar(x=labels, y=list(out["shares"].values()), name="with bundle", marker_color=BLUE)
        chart(fig, "Choice shares", "", "share")
        grid = np.linspace(full * 0.5, full * 1.05, 30)
        sweep = [service.predict_bundle({**request, "trio_price": float(p)}) for p in grid]
        a, b = st.columns(2)
        with a:
            chart(go.Figure(go.Scatter(x=grid, y=[r["delta_gm"] for r in sweep], line_color=BLUE)),
                  "Incremental margin by price", "trio price ($)", "$ per shopper", 300)
        with b:
            chart(go.Figure(go.Scatter(x=grid, y=[r["bcr"] for r in sweep], line_color=ORANGE)),
                  "Cannibalization by price", "trio price ($)", "BCR", 300)


def optimizer():
    left, right = st.columns([1, 2])
    with left:
        offer_type = st.radio("Hurdle type", ["spend", "units"], horizontal=True)
        category = st.selectbox("Category", service.categories, 1) if offer_type == "units" else None
        segment = segment_picker("opt_segment", 1)
        n_tiers = st.slider("Number of tiers", 1, 3, 1)
        tau = st.slider("Maximum organic subsidy rate", 0.05, 1.0, float(cfg["guardrails"]["tau_osr"]), 0.05)
        run = st.button("Run GPU optimization")
    request = {"offer_type": offer_type, "segment": segment, "category": category, "n_tiers": n_tiers, "tau_osr": tau}
    if run or "optimum" not in st.session_state:
        with st.spinner("Searching..."):
            st.session_state.optimum = service.optimize(request)
    result = st.session_state.optimum
    with right:
        st.caption(f"Searched {result['candidates']:,} ladders on {result['population']:,} shoppers, "
                   f"{result['offer_type']}, segment: {result['segment'] or ALL}")
        if not result["feasible"]:
            st.warning(result["recommendation"])
        else:
            best = result["best"]
            (st.success if best["delta_gm"] > 0 else st.warning)(f"Recommendation: {result['recommendation']}")
            cols = st.columns(4)
            cols[0].metric("Incremental margin", money(best['delta_gm']))
            cols[1].metric("Organic subsidy rate", f"{best['osr']:.1%}")
            cols[2].metric("Redemption", f"{best['redemption']:.1%}")
            cols[3].metric("Reward cost", f"${best['reward']:.2f}")
            st.dataframe(pd.DataFrame(best["tiers"]))
        points = pd.DataFrame(result["frontier"])
        fig = go.Figure(go.Scatter(x=points.osr, y=points.delta_gm, mode="markers", name="candidates",
                                   marker=dict(color=BLUE, size=8, opacity=0.35),
                                   customdata=points[["threshold", "reward_rate"]],
                                   hovertemplate="T %{customdata[0]:.0f}, rate %{customdata[1]:.1%}<br>"
                                                 "OSR %{x:.2f}, margin %{y:.2f}"))
        fig.add_vline(x=result["tau_osr"], line_dash="dash", line_color=ORANGE)
        chart(fig, "Margin against subsidy (dashed: limit)", "organic subsidy rate", "incremental margin ($)", 420)
    st.divider()
    st.header("Mathematical formulations and parameter glossary")
    st.markdown(FORMULAS)


tabs = st.tabs(["Executive Overview", "Offer Decomposer", "Bunching Simulator", "Bundle Lab", "Offer Optimizer",
                "End-to-End Flow"])
for tab, render in zip(tabs, (overview, decomposer, simulator, bundle_lab, optimizer, end_to_end)):
    with tab:
        render()
