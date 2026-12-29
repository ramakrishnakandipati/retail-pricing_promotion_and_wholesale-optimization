"""Publication-grade charts saved to outputs/plots/ and outputs/feature_visualizations/."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from src.data.synthetic_generator import CHANNELS  # noqa: E402
from src.serving import Engine  # noqa: E402
from src.utils import out_dir, read_json  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#1a1a19", "#6b6a65", "#e4e3df"
CHANNEL_COLORS = dict(zip(CHANNELS, (BLUE, ORANGE, AQUA)))

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": GRID, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False, "savefig.dpi": 170, "axes.axisbelow": True,
})


def _save(fig: plt.Figure, folder: str, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out_dir(folder) / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def passthrough_by_channel(engine: Engine) -> None:
    table = engine.ecm
    fig, ax = plt.subplots(figsize=(9, 5))
    rng = np.random.default_rng(0)
    for offset, column, color, label in ((-0.19, "tau_up", BLUE, "tau+ (cost increase)"),
                                         (0.19, "tau_down", ORANGE, "tau- (cost cut)")):
        means = [table[table.channel == c][column].mean() for c in CHANNELS]
        ax.bar(np.arange(3) + offset, means, 0.35, color=color, alpha=0.75, label=label)
        for i, channel in enumerate(CHANNELS):
            values = table[table.channel == channel][column]
            ax.scatter(i + offset + rng.uniform(-0.09, 0.09, len(values)), values, s=14, color=color,
                       edgecolor="#fcfcfb", linewidth=0.6, zorder=3)
            truth = table[table.channel == channel][f"true_{column}"].mean()
            ax.plot([i + offset - 0.17, i + offset + 0.17], [truth, truth], color=INK, lw=1.8, zorder=4)
            ax.text(i + offset, 0.03, f"{means[i]:.2f}", ha="center", color="white", fontweight="bold")
    ax.plot([], [], color=INK, lw=1.8, label="planted truth (mean)")
    ax.set_xticks(range(3), CHANNELS)
    ax.set_ylabel(r"pass-through (\$ shelf per \$ wholesale)")
    ax.set_title("Rockets and feathers: asymmetric pass-through by channel (dots = account-category)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    _save(fig, "feature_visualizations", "asymmetric_passthrough_by_channel")


def shipment_vs_scan(engine: Engine) -> None:
    df = engine.history
    hilo = df[df.channel_id == 1]
    # the Hi-Lo pair whose shipments diverge most from scan-out in off-invoice weeks
    pid = hilo[hilo.a_off > 0].groupby("pair_id").ship_scan_ratio.mean().idxmax()
    one = df[df.pair_id == pid].sort_values("week").iloc[:52]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 7.5), gridspec_kw={"height_ratios": [1.2, 1]})
    top.plot(one.week, one.shipments, color=BLUE, lw=2, label="wholesale shipments Q_w")
    top.plot(one.week, one.units, color=ORANGE, lw=2, label="retail scan-out D_r")
    for i, week in enumerate(one.week[one.a_off > 0]):
        top.axvspan(week - 0.5, week + 0.5, color=MUTED, alpha=0.15, label="off-invoice week" if i == 0 else None)
    row = engine.pairs.iloc[pid]
    top.set_title(f"Forward-buying: {row.sku} at {row.account} ({row.channel}), first 52 weeks")
    top.set_xlabel("week")
    top.set_ylabel("units")
    top.legend(ncol=3)

    offsets = np.arange(-2, 5)
    for mask, color, label in (((df.a_off > 0) & (df.a_scan == 0), BLUE, "off-invoice only"),
                               ((df.a_scan > 0) & (df.a_off == 0), ORANGE, "scan-back only")):
        events = mask.astype(int).groupby(df.pair_id)
        means = [df.ship_scan_ratio[events.shift(k) == 1].mean() for k in offsets]
        bottom.plot(offsets, means, marker="o", ms=8, lw=2, color=color, label=label)
    bottom.axhline(1.0, color=MUTED, lw=1, ls="--")
    bottom.set_xlabel("weeks from allowance event")
    bottom.set_ylabel("shipments / scan units")
    bottom.set_title("Average over all pairs: off-invoice pulls volume forward, scan-back does not")
    bottom.legend()
    _save(fig, "feature_visualizations", "shipment_vs_scan_diverting")


def elasticity_distribution(engine: Engine) -> None:
    est, truth = engine.params.eta.to_numpy(), engine.pairs.true_eta.to_numpy()
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8))
    for channel, color in CHANNEL_COLORS.items():
        m = (engine.pairs.channel == channel).to_numpy()
        left.scatter(truth[m], est[m], s=16, alpha=0.75, color=color, label=channel)
        right.hist(est[m], bins=np.linspace(est.min(), est.max(), 30), histtype="step", lw=2, color=color,
                   label=channel)
    lim = [min(est.min(), truth.min()), max(est.max(), truth.max())]
    left.plot(lim, lim, color=INK, lw=1, ls="--")
    left.set_xlabel("ground-truth elasticity")
    left.set_ylabel("learned elasticity")
    left.set_title(f"Recovery: corr {np.corrcoef(est, truth)[0, 1]:.2f}, MAE {np.abs(est - truth).mean():.2f}")
    left.legend()
    right.set_xlabel("learned elasticity")
    right.set_ylabel("SKU-account pairs")
    right.set_title("Distribution by channel")
    right.legend()
    _save(fig, "feature_visualizations", "price_elasticity_distribution")


def pick_cliff_pair(engine: Engine) -> tuple[int, float]:
    """A Hi-Lo pair whose scan-back trigger switches on and off across the p_w range."""
    for pid in engine.pairs[engine.pairs.channel_id == 1].pair_id:
        row = engine.pairs.iloc[pid]
        scan = round(float(0.10 * row.p_list), 2)
        curve = engine.reaction_curve(int(pid), 0.0, scan)
        share = float((curve.p_r <= row.p_promo + 1e-4).mean())
        if 0.3 < share < 0.7:
            return int(pid), scan
    return 1, round(float(0.10 * engine.pairs.p_list.iloc[1]), 2)


def reaction_curve(engine: Engine) -> None:
    pid, scan = pick_cliff_pair(engine)
    row = engine.pairs.iloc[pid]
    curves = {"no allowance": (engine.reaction_curve(pid, 0.0, 0.0), BLUE),
              f"scan-back ${scan:.2f}": (engine.reaction_curve(pid, 0.0, scan), ORANGE)}
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    html = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04)
    panels = (("p_r", "retail shelf price p_r* ($)"), ("wholesaler_profit", "wholesaler profit ($/week)"),
              ("retailer_profit", "retailer profit ($/week)"))
    for r, (column, label) in enumerate(panels):
        for name, (curve, color) in curves.items():
            axes[r].step(curve.p_w, curve[column], where="post", lw=2, color=color, label=name)
            html.add_trace(go.Scatter(x=curve.p_w, y=curve[column], name=name, line={"color": color, "shape": "hv"},
                                      legendgroup=name, showlegend=r == 0), row=r + 1, col=1)
        axes[r].set_ylabel(label)
        html.update_yaxes(title_text=label, row=r + 1, col=1)
    axes[0].axhline(row.p_promo, color=MUTED, ls="--", lw=1.2, label=f"p_promo ${row.p_promo:.2f}")
    html.add_hline(y=row.p_promo, line_dash="dash", line_color=MUTED, row=1, col=1)
    axes[0].set_title(f"Retailer best response to wholesale price: {row.sku} at {row.account} ({row.channel})")
    axes[0].legend()
    axes[2].set_xlabel("wholesale price p_w ($)")
    html.update_xaxes(title_text="wholesale price p_w ($)", row=3, col=1)
    html.update_layout(height=850, template="plotly_white", title="Retailer best response step function")
    _save(fig, "plots", "stackelberg_reaction_curve")
    html.write_html(out_dir("plots") / "stackelberg_reaction_curve.html", include_plotlyjs="cdn")


def trade_spend_frontier(engine: Engine) -> None:
    surface = engine.trade_spend_surface(engine.pairs.pair_id.to_numpy(), points=21)
    share = 100 * np.array(surface["allowance_share"])
    w, r, v = (np.array(surface[k]) for k in ("wholesaler_profit", "retailer_profit", "volume"))
    n = len(share)
    half = np.arange(n)
    paths = (("off-invoice only", BLUE, (half, np.zeros(n, int))),
             ("scan-back only", ORANGE, (np.zeros(n, int), half)),
             ("50/50 split", AQUA, (half[: (n + 1) // 2], half[: (n + 1) // 2])))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, other, label in ((axes[0], v, "consumer volume (units/week)"), (axes[1], r, "retailer profit ($/week)")):
        for name, color, idx in paths:
            ax.plot(other[idx], w[idx], marker="o", ms=4, lw=2, color=color, label=name)
        total = share[:, None] + share[None, :]
        within = total <= share[-1] + 1e-9                       # same total allowance range as the paths
        flat_x, flat_y = other[within], w[within]
        order = np.argsort(-flat_x)
        keep = flat_y[order] >= np.maximum.accumulate(flat_y[order])
        ax.plot(flat_x[order][keep], flat_y[order][keep], color=INK, lw=1.2, ls="--", label="Pareto frontier")
        ax.scatter(other[0, 0], w[0, 0], s=80, color=INK, zorder=5, label="no allowance")
        ax.set_xlabel(label)
        ax.set_ylabel("wholesaler net profit ($/week)")
    axes[0].legend()
    fig.suptitle("Off-invoice vs scan-back frontier (all pairs, p_w at list price)", fontweight="bold")
    _save(fig, "plots", "trade_spend_frontier")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for ax, data, title in zip(axes, (w, r, v), ("wholesaler net profit", "retailer profit", "consumer volume")):
        mesh = ax.pcolormesh(share, share, data, cmap="Blues", shading="nearest")
        ax.set_title(title)
        ax.set_xlabel("scan-back (% of list)")
        ax.set_ylabel("off-invoice (% of list)")
        ax.grid(False)
        fig.colorbar(mesh, ax=ax)
    _save(fig, "plots", "trade_spend_heatmap")
    heat = go.Figure(go.Heatmap(x=share, y=share, z=w, colorscale="Blues", colorbar={"title": "$/week"}))
    heat.update_layout(title="Wholesaler net profit by allowance mix", xaxis_title="scan-back (% of list)",
                       yaxis_title="off-invoice (% of list)", template="plotly_white")
    heat.write_html(out_dir("plots") / "trade_spend_heatmap.html", include_plotlyjs="cdn")


def policy_waterfall() -> None:
    report = read_json(out_dir("metrics") / "policy_report.json")["policies"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    for ax, key, title in zip(axes, ("wholesaler_profit", "retailer_profit", "volume"),
                              ("wholesaler net profit ($/week)", "retailer profit ($/week)", "volume (units/week)")):
        h, n, s = (report[p][key] for p in ("historical", "naive", "stackelberg"))
        bars = [("Status quo", 0, h, MUTED), ("to Naive", h, n - h, None), ("to Stackelberg", n, s - n, None),
                ("Stackelberg", 0, s, BLUE)]
        for i, (_, base, height, color) in enumerate(bars):
            color = color or (AQUA if height >= 0 else ORANGE)
            ax.bar(i, height, bottom=base, color=color, width=0.65)
            text = f"{height:,.0f}" if i in (0, 3) else f"{height:+,.0f}"
            ax.text(i, max(base, base + height), text, ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(4), [b[0] for b in bars], rotation=20)
        ax.set_title(title)
        ax.set_ylim(0, 1.12 * max(h, n, s))
        ax.grid(axis="x", visible=False)
    fig.suptitle("Policy comparison, scored on the ground-truth simulator (green = gain, orange = loss)",
                 fontweight="bold")
    _save(fig, "plots", "policy_comparison_waterfall")


def main() -> None:
    log = get_logger("visualizer")
    engine = Engine()
    passthrough_by_channel(engine)
    shipment_vs_scan(engine)
    elasticity_distribution(engine)
    reaction_curve(engine)
    trade_spend_frontier(engine)
    policy_waterfall()
    for folder in ("plots", "feature_visualizations"):
        log.info("%s: %s", folder, sorted(p.name for p in out_dir(folder).iterdir()))


if __name__ == "__main__":
    main()
