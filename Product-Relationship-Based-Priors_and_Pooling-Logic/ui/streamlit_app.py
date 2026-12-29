"""6-tab Retail Pricing & Graph Workbench (reads artifacts from outputs/)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from src.evaluation.evaluator import hdi  # noqa: E402
from src.flow import FlowBuilder, overall_metrics  # noqa: E402
from src.serving import MODELS, PricingEngine  # noqa: E402
from src.utils.config import load_config, out_dir  # noqa: E402

BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
COLORS = [BLUE, ORANGE, AQUA, "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MODEL_COLOR = {"graph_car": BLUE, "taxonomy": ORANGE}
MODEL_LABEL = {"graph_car": "Graph-CAR", "taxonomy": "Taxonomy baseline"}

st.set_page_config(page_title="Graph-CAR Pricing Workbench", layout="wide")


@st.cache_resource
def engine() -> PricingEngine:
    return PricingEngine(load_config())


E = engine()
CFG = E.cfg
SUMMARY = json.loads((out_dir(CFG, "metrics") / "benchmark_summary.json").read_text())
DEPT_COLOR = dict(zip(sorted(E.skus.department.unique()), COLORS))
LABEL = dict(zip(E.skus.sku_id, E.skus.sku_id + " · " + E.skus["name"]))


def chart(fig: go.Figure, height: int = 420):
    fig.update_layout(template="plotly_white", height=height, margin={"l": 10, "r": 10, "t": 40, "b": 10})
    st.plotly_chart(fig, width="stretch")


def image(folder: str, name: str):
    path = out_dir(CFG, folder) / name
    if path.exists():
        st.image(str(path), width="stretch", caption=name)
    else:
        st.warning(f"{name} has not been generated yet; run run_e2e.sh.")


def overview():
    car, tax = (SUMMARY["models"][m] for m in MODELS)
    st.subheader("Benchmark: Graph-CAR vs Taxonomy baseline")
    cards = [("Cold-start elasticity MAE", "cold_elasticity", "mae", "{:.3f}", True),
             ("Warm OOS WAPE", "warm_oos", "wape", "{:.2%}", True),
             ("Warm 90% HDI coverage", "warm_elasticity", "coverage90", "{:.1%}", False),
             ("True-demand margin lift", "margin_lift", "true_demand_pct", "{:.2f}%", False)]
    for col, (title, group, key, fmt, lower_better) in zip(st.columns(4), cards):
        delta = car[group][key] - tax[group][key]
        col.metric(title, fmt.format(car[group][key]), f"{delta:+.4f} vs baseline",
                   delta_color="inverse" if lower_better else "normal")
    table = {MODEL_LABEL[m]: {
        "Warm WAPE": s["warm_oos"]["wape"], "Warm RMSE": s["warm_oos"]["rmse"],
        "Cold demand WAPE": s["cold_demand"]["wape"], "Warm beta MAE": s["warm_elasticity"]["mae"],
        "Cold beta MAE": s["cold_elasticity"]["mae"], "Cold beta RMSE": s["cold_elasticity"]["rmse"],
        "Cold 90% coverage": s["cold_elasticity"]["coverage90"],
        "Lift, model belief (%)": s["margin_lift"]["model_expected_pct"],
        "Lift, true demand (%)": s["margin_lift"]["true_demand_pct"],
        "Training seconds": s["train_seconds"]} for m, s in SUMMARY["models"].items()}
    st.dataframe(pd.DataFrame(table).style.format("{:.3f}"), width="stretch")
    st.caption(f"Results come from a simulator whose true elasticities mostly follow latent behavioural "
               f"archetypes, which favours a similarity graph. Oracle margin lift: "
               f"{SUMMARY['oracle_margin_lift_pct']:.2f}%.")

    st.subheader("Architecture")
    st.graphviz_chart("""digraph { rankdir=LR; node [shape=box, style=rounded, fontname=Helvetica, fontsize=10];
      data [label="Retail panel\\n+ baskets + text"]; graph_ [label="Similarity graph W\\n(emb, PMI, Jaccard)"];
      cf [label="Control function\\nv-hat"]; car [label="Graph-CAR\\n(NumPyro NUTS)"];
      tax [label="Taxonomy baseline"]; opt [label="Price optimizer"]; serve [label="API + Workbench"];
      data -> graph_ -> car; data -> cf -> car; cf -> tax; data -> tax; car -> opt -> serve; car -> serve;
      tax -> serve }""")

    st.subheader("Mathematical specification")
    for title, latex, params in [
        ("1. Similarity fusion", r"W_{ij}=\sum_{m\in\mathcal M_i}\tilde\alpha_m W^{(m)}_{ij},\quad "
         r"\tilde\alpha_m=\frac{\alpha_m}{\sum_{r\in\mathcal M_i}\alpha_r},\quad \tilde W=D^{-1}W",
         "- $W^{(m)}$: embedding cosine, normalised PMI, attribute Jaccard\n- $\\alpha_m$: base weight\n"
         "- $\\mathcal M_i$: modalities available to SKU $i$\n- $D$: diagonal weighted-degree matrix"),
        ("2. Demand with control function", r"\log(Q_{ist}+1)\sim\mathcal N(\alpha_i+\gamma_s+"
         r"\beta_i\log(P_{ist}/P^0_i)+\delta\hat v_{ist}+X_{ist}\theta,\ \sigma^2)",
         "- $Q,P$: units and price; $P^0_i$: list price\n- $\\alpha_i,\\gamma_s$: SKU and store effects\n"
         "- $\\beta_i$: own-price elasticity\n- $\\hat v$: first-stage residual, $\\delta$ its coefficient\n"
         "- $X,\\theta$: controls and weights; $\\sigma$: residual sd"),
        ("3. CAR prior", r"\beta\sim\mathcal N\big(\mu_0\mathbf 1,\ \tau^2(D-\rho W)^{-1}\big)",
         "- $\\mu_0$: global mean elasticity\n- $\\rho\\in[0,1)$: pooling strength\n- $\\tau$: dispersion"),
        ("4. Cold start", r"\beta_u\sim\mathcal N\Big(\mu_0+\rho\sum_j\tilde W_{uj}(\beta_j-\mu_0),\ "
         r"\tau^2/d_u\Big)",
         "- $u$: unseen SKU\n- $\\tilde W_{uj}$: normalised similarity to warm SKU $j$\n- $d_u$: total similarity"),
        ("5. Price optimization", r"P_i^*=\arg\max_{P\in[P^{min},P^{max}]}\frac1S\sum_s(P-c_i)"
         r"\mathbb E[Q_i(P)\mid\theta^{(s)}]\ \ \text{s.t.}\ \frac{P-c_i}{P}\ge m_i^{min}",
         "- $c_i$: unit cost\n- $[P^{min},P^{max}]$: guardrails\n- $m^{min}$: margin floor\n- $S$: posterior draws"),
    ]:
        st.markdown(f"**{title}**")
        st.latex(latex)
        st.markdown(params)


def graph_explorer():
    left, right = st.columns([2, 1])
    sku = left.selectbox("SKU", E.skus.sku_id, format_func=LABEL.get, key="graph_sku")
    k = right.slider("Neighbours", 3, 30, 12)
    info = E.neighbors(sku, k)
    st.markdown(f"**{info['name']}** · {info['department']} · {'cold-start' if info['is_cold'] else 'warm'} · "
                f"degree {info['degree']:.2f} · elasticity {info['beta']['mean']:.2f} "
                f"(90% {info['beta']['p05']:.2f} to {info['beta']['p95']:.2f})")
    nodes = [sku] + [n["sku_id"] for n in info["neighbors"]]
    g = nx.Graph()
    g.add_nodes_from(nodes)
    for n in info["neighbors"]:
        g.add_edge(sku, n["sku_id"], weight=n["weight"])
    warm_nodes = [(s, E.warm_pos[E.pos[s]]) for s in nodes if E.pos[s] in E.warm_pos and s != sku]
    for a, (s1, i) in enumerate(warm_nodes):
        for s2, j in warm_nodes[a + 1:]:
            if E.w_warm[i, j] > 0:
                g.add_edge(s1, s2, weight=float(E.w_warm[i, j]))
    pos = nx.spring_layout(g, seed=CFG["seed"], weight="weight")
    fig = go.Figure()
    for a, b in g.edges():
        direct = sku in (a, b)
        fig.add_trace(go.Scatter(x=[pos[a][0], pos[b][0]], y=[pos[a][1], pos[b][1]], mode="lines",
                                 hoverinfo="skip", showlegend=False,
                                 line={"color": "#888888" if direct else "#dddddd",
                                       "width": 1 + 3 * g[a][b]["weight"] if direct else 1}))
    for dept, color in DEPT_COLOR.items():
        members = [s for s in nodes if E.skus.department.iat[E.pos[s]] == dept]
        if members:
            fig.add_trace(go.Scatter(
                x=[pos[s][0] for s in members], y=[pos[s][1] for s in members], mode="markers", name=dept,
                hovertext=[LABEL[s] for s in members], hoverinfo="text",
                marker={"color": color, "size": [26 if s == sku else 14 for s in members],
                        "line": {"color": INK, "width": [2 if s == sku else 0 for s in members]}}))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    a, b = st.columns(2)
    with a:
        fig.update_layout(title="Ego network (colour = department)")
        chart(fig)
    with b:
        frame = pd.DataFrame(info["neighbors"])
        bars = go.Figure()
        for key, label, color in (("w_emb", "Text embedding", BLUE), ("w_pmi", "Basket PMI", ORANGE),
                                  ("w_attr", "Attribute Jaccard", AQUA)):
            bars.add_trace(go.Bar(x=frame.sku_id, y=frame[key], name=label, marker_color=color))
        bars.update_layout(barmode="group", title="Similarity by modality (before fusion weights)")
        chart(bars)
    st.dataframe(frame, width="stretch", hide_index=True)
    st.subheader("Feature visualizations")
    for name in ("modality_similarity_distributions.png", "umap_product_graph_clusters.png",
                 "node_degree_and_sparsity.png", "price_volume_eda_and_endogeneity.png"):
        image("feature_visualizations", name)


def diagnostics():
    default = [E.skus.sku_id.iat[i] for i in np.concatenate([E.warm[::45], E.cold[::12]])]
    chosen = st.multiselect("SKUs in the forest plot", E.skus.sku_id, default=default, format_func=LABEL.get)
    truth = pd.read_csv(out_dir(CFG, "data") / "sku_truth.csv")
    if chosen:
        idx = [E.pos[s] for s in chosen]
        fig = go.Figure()
        for name in MODELS:
            draws = E.posterior[name][1][:, idx]
            lo, hi = hdi(draws)
            mean = draws.mean(0)
            fig.add_trace(go.Scatter(x=mean, y=chosen, mode="markers", orientation="h", name=MODEL_LABEL[name],
                                     marker={"color": MODEL_COLOR[name], "size": 8},
                                     error_x={"type": "data", "symmetric": False, "array": hi - mean,
                                              "arrayminus": mean - lo}))
        fig.add_trace(go.Scatter(x=truth.beta_true.to_numpy()[idx], y=chosen, mode="markers", name="ground truth",
                                 marker={"color": INK, "symbol": "line-ns-open", "size": 14,
                                         "line": {"width": 2}}))
        fig.update_layout(title="Posterior elasticity, 90% HDI", xaxis_title="own-price elasticity",
                          scattermode="group")
        chart(fig, 160 + 24 * len(chosen))
    st.subheader("Hyperparameter posteriors")
    for name in MODELS:
        model = SUMMARY["models"][name]
        conv = model["convergence"]
        st.markdown(f"**{MODEL_LABEL[name]}** · max R-hat {conv['max_rhat']:.3f} · min ESS "
                    f"{conv['min_ess_bulk']:.0f} · divergences {conv['divergences']}")
        st.dataframe(pd.DataFrame(model["hyperparameters"]).T.style.format("{:.3f}"), width="stretch")
    for name in ("mcmc_trace_and_hyperpriors.png", "elasticity_forest_comparison.png",
                 "cold_start_recovery_scatter.png"):
        image("plots", name)


def simulator():
    st.markdown("Describe a product with no sales history. It is attached to the graph with text and attribute "
                "similarity only, then inherits an elasticity posterior through the CAR conditional.")
    with st.form("cold"):
        desc = st.text_area("Description", "Sunfield granola, large pack. Nutritious choice for a healthy "
                                           "lifestyle. Organic.")
        a, b, c = st.columns(3)
        brands = sorted(E.skus.brand.unique())
        brand = a.selectbox("Brand", brands, index=brands.index("Sunfield") if "Sunfield" in brands else 0)
        size = b.selectbox("Pack size", ["single", "regular", "large", "multipack"], index=2)
        tier = c.selectbox("Price tier", ["value", "mid", "premium"], index=1)
        tags = st.multiselect("Dietary / attribute tags",
                              ["Organic", "Gluten-Free", "Low-Sugar", "Vegan", "Eco-Friendly", "Bulk", "Artisan",
                               "Family-Size", "Party", "On-The-Go", "Limited-Edition", "Everyday-Value"],
                              default=["Organic"])
        price = a.number_input("Planned price", 0.5, 100.0, 5.5, 0.1)
        cost = b.number_input("Unit cost", 0.1, 100.0, 3.2, 0.1)
        submitted = st.form_submit_button("Infer elasticity", type="primary")
    if submitted:
        st.session_state["cold_request"] = (desc, brand, size, tier, tags, price, cost)
    if "cold_request" not in st.session_state:
        st.session_state["cold_request"] = (desc, brand, size, tier, tags, price, cost)
    desc, brand, size, tier, tags, price, cost = st.session_state["cold_request"]
    if not desc.strip():
        st.error("Enter a description.")
        return
    res = E.cold_start(desc, brand, size, tier, tags)
    rec = E.optimize(cost=cost, current_price=price, alpha_draws=res["alpha_draws"],
                     beta_draws=res["beta_draws"], curves=False)
    cols = st.columns(4)
    cols[0].metric("Inherited elasticity", f"{res['beta']['mean']:.2f}")
    cols[1].metric("90% interval", f"{res['beta']['p05']:.2f} to {res['beta']['p95']:.2f}")
    cols[2].metric("Similarity degree", f"{res['degree']:.2f}")
    cols[3].metric("Suggested price", f"{rec['optimal_price']:.2f}", f"{rec['optimal_price'] - price:+.2f}")
    a, b = st.columns(2)
    with a:
        fig = go.Figure(go.Histogram(x=res["beta_draws"], nbinsx=60, marker_color=BLUE))
        fig.update_layout(title="CAR elasticity posterior", xaxis_title="elasticity", yaxis_title="draws")
        chart(fig, 360)
    with b:
        frame = pd.DataFrame(res["neighbors"])
        fig = go.Figure(go.Bar(x=frame.w_tilde, y=frame.sku_id, orientation="h", marker_color=BLUE,
                               hovertext=frame["name"]))
        fig.update_layout(title="Normalised weight of closest warm neighbours", yaxis={"autorange": "reversed"})
        chart(fig, 360)
    st.dataframe(frame, width="stretch", hide_index=True)


def optimizer():
    sku = st.selectbox("SKU", E.skus.sku_id, format_func=LABEL.get, key="opt_sku")
    i = E.pos[sku]
    price = float(E.market.current_price.iat[i])
    a, b, c = st.columns(3)
    cost = a.slider("Unit cost", round(price * 0.2, 2), round(price * 1.0, 2),
                    float(E.market.current_cost.iat[i]), 0.01, key=f"cost_{sku}")
    band = b.slider("Price guardrail (± %)", 0, 50, int(CFG["business"]["price_band"] * 100)) / 100
    margin = c.slider("Margin floor (%)", 0, 60, int(CFG["business"]["min_margin"] * 100)) / 100
    promo = st.toggle("Promotion running", False)
    res = E.optimize(sku, cost=cost, price_band=band, min_margin=margin, promo=promo)
    if not res["feasible"]:
        st.warning("No price inside the guardrail meets the margin floor. The current price is kept.")
    cols = st.columns(4)
    cols[0].metric("Current price", f"{res['current_price']:.2f}")
    cols[1].metric("Optimal price", f"{res['optimal_price']:.2f}",
                   f"{res['optimal_price'] - res['current_price']:+.2f}")
    cols[2].metric("Expected weekly units", f"{res['expected_units_optimal']:.0f}",
                   f"{res['expected_units_optimal'] - res['expected_units_current']:+.0f}")
    lift = res["profit_lift_pct"]
    cols[3].metric("Expected weekly profit", f"{res['expected_profit_optimal']:.0f}",
                   None if lift is None else f"{lift:+.1f}%")
    curves = res["curves"]
    for col, key, title in zip(st.columns(2), ("profit", "units"), ("Expected gross profit", "Expected units")):
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=curves["price"], y=curves[f"{key}_p95"], line={"width": 0}, showlegend=False))
        fig.add_trace(go.Scatter(x=curves["price"], y=curves[f"{key}_p05"], fill="tonexty", line={"width": 0},
                                 fillcolor="rgba(37,125,224,0.18)", name="90% credible band"))
        fig.add_trace(go.Scatter(x=curves["price"], y=curves[f"{key}_mean"], line={"color": BLUE, "width": 2},
                                 name="posterior mean"))
        fig.add_vline(x=res["current_price"], line={"color": MUTED, "dash": "dash"}, annotation_text="current")
        fig.add_vline(x=res["optimal_price"], line={"color": ORANGE, "width": 2}, annotation_text="P*",
                      annotation_position="bottom right")
        fig.update_layout(title=title, xaxis_title="price")
        with col:
            chart(fig)


@st.cache_resource
def flow_builder() -> FlowBuilder:
    return FlowBuilder(engine())


@st.cache_data(show_spinner=False)
def flow_for(sku_id: str) -> dict:
    return flow_builder().build(sku_id)


STAGE_MATH = {
    "data": (r"\log(Q_{ist}+1),\ \log P_{ist},\ X_{ist}",
             "- $Q$: units, $P$: price, $X$: controls, for SKU $i$, store $s$, week $t$"),
    "graph": (r"W_{ij}=\sum_{m\in\mathcal M_i}\tilde\alpha_mW^{(m)}_{ij},\quad d_i=\sum_jW_{ij}",
              "- $W^{(m)}$: text, basket, attribute similarity\n- $\\tilde\\alpha_m$: re-normalised weight\n"
              "- $d_i$: weighted degree"),
    "control": (r"\hat v_{ist}=\log P_{ist}-\widehat{\log P}_{ist}(Z_{ist},X_{ist})",
                "- $Z$: cost, lagged price, freight\n- $\\hat v$: the part of price that follows the demand shock"),
    "elasticity": (r"\beta_u\sim\mathcal N\Big(\mu_0+\rho\sum_j\tilde W_{uj}(\beta_j-\mu_0),\ \tau^2/d_u\Big)",
                   "- $\\mu_0$: mean elasticity, $\\rho$: pooling, $\\tau$: dispersion\n"
                   "- $\\tilde W_{uj}$: normalised weight, $d_u$: degree"),
    "forecast": (r"\text{WAPE}=\sum|Q-\hat Q|/\sum Q,\quad\text{RMSE}=\sqrt{\tfrac1n\sum(Q-\hat Q)^2}",
                 "- $Q$: actual units, $\\hat Q$: posterior-mean prediction, $n$: store-weeks"),
    "price": (r"P^*=\arg\max_P\ \tfrac1S\sum_s(P-c)\,\mathbb E[Q(P)\mid\theta^{(s)}]\ \ \text{s.t.}\ "
              r"\tfrac{P-c}{P}\ge m^{min}",
              "- $c$: unit cost, $m^{min}$: margin floor, $S$: posterior draws"),
}


def show_flow(flow: dict):
    kind = "cold-start" if flow["is_cold"] else "warm"
    st.markdown(f"#### {flow['sku_id']} · {flow['name']} · {flow['department']} · {kind}")
    steps = "; ".join(
        f'n{n} [label="{n + 1}. {s["title"]}\\n{s["summary"]}"]' for n, s in enumerate(flow["stages"]))
    links = " -> ".join(f"n{n}" for n in range(len(flow["stages"])))
    st.graphviz_chart("digraph { rankdir=TB; nodesep=0.2; ranksep=0.25; node [shape=box, style=rounded, "
                      f"fontname=Helvetica, fontsize=11, width=5.5]; {steps}; {links} }}", width="content")
    for n, stage in enumerate(flow["stages"], 1):
        with st.container(border=True):
            st.markdown(f"**Stage {n}: {stage['title']}**")
            left, right = st.columns([3, 2])
            with left:
                st.dataframe(pd.DataFrame({"Metric": list(stage["metrics"]),
                                           "Value": list(stage["metrics"].values())}),
                             hide_index=True, width="stretch")
                st.caption(stage["note"])
                if stage.get("table"):
                    st.dataframe(pd.DataFrame(stage["table"]), hide_index=True, width="stretch")
                if stage.get("curves"):
                    c = stage["curves"]
                    fig = go.Figure(go.Scatter(x=c["price"], y=c["profit_mean"], line={"color": BLUE}))
                    fig.add_vline(x=float(stage["metrics"]["Current price"]),
                                  line={"color": MUTED, "dash": "dash"}, annotation_text="current")
                    fig.add_vline(x=float(stage["metrics"]["Optimal price"]), line={"color": ORANGE},
                                  annotation_text="P*", annotation_position="bottom right")
                    fig.update_layout(xaxis_title="price", yaxis_title="expected weekly profit")
                    chart(fig, 280)
            with right:
                formula, params = STAGE_MATH[stage["key"]]
                st.latex(formula)
                st.markdown(params)


def end_to_end():
    st.markdown("How individual SKUs travel through the pipeline, with the metrics produced at every stage, "
                "followed by the totals for the whole catalogue.")
    examples = flow_builder().example_ids()
    views = st.tabs(["Overall metrics"] + [label for label, _ in examples] + ["Any SKU"])
    with views[0]:
        st.subheader("Overall metrics by stage")
        frame = pd.DataFrame(overall_metrics(CFG))
        st.dataframe(frame, hide_index=True, width="stretch", height="content")
        st.subheader("The four examples side by side")
        side = {}
        for label, sku in examples:
            flow = flow_for(sku)
            side[f"{label} ({sku})"] = {s["title"]: s["summary"] for s in flow["stages"]}
        st.table(pd.DataFrame(side))
        st.caption("Warm examples sit at the 10th and 90th percentile of estimated elasticity, cold-start "
                   "examples at the 25th and 75th.")
    for view, (_, sku) in zip(views[1:-1], examples):
        with view:
            show_flow(flow_for(sku))
    with views[-1]:
        sku = st.selectbox("SKU", E.skus.sku_id, format_func=LABEL.get, key="flow_sku")
        show_flow(flow_for(sku))


st.title("Graph-CAR Retail Pricing Workbench")
TABS = ["Overview", "Graph Explorer", "Elasticity Diagnostics", "Cold-Start Simulator", "Price Optimizer", "End-to-End Flow"]
for tab, render in zip(st.tabs(TABS), (overview, graph_explorer, diagnostics, simulator, optimizer, end_to_end)):
    with tab:
        render()
