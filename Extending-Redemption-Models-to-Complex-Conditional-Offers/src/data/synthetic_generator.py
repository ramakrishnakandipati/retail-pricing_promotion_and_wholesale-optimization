r"""Synthetic grocery receipts with threshold stretching, bunching and nested bundle choice.

Each shopper has an unpromoted spend level. On an exposed trip the organic (counterfactual)
outcome $Y^0$ is drawn first; a shopper below threshold $T_m$ then stretches with probability

$$p = \left(1 - e^{-50 R_m / T_m}\right) \sigma\left(s_{seg} - 9\,\frac{T_m - Y^0}{T_m} + 3\min\left(\frac{R_m}{T_m - Y^0}, 1\right) - 0.5 H_m + 0.5 \eta_u\right)$$

and, if stretching, either bunches just above $T_m$ or overshoots by a Gamma amount.
| Symbol | Meaning |
|---|---|
| $s_{seg}$ | segment stretch propensity |
| $R_m, H_m$ | tier reward ($) and complexity score |
| $\eta_u$ | latent shopper promotion sensitivity |

The latent truth ($Y^0$, stretch and bunch flags, choice-model parameters) is saved so that
model recovery can be measured.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils import ensure_dirs, load_config, out_dir, seed_everything, write_json
from src.utils.logger import get_logger

BUNDLE_FAMILIES = [
    ("Game Night", [1, 0, 3]), ("Breakfast", [2, 3, 0]), ("Movie Snack", [1, 0, 2]),
    ("Pasta Dinner", [3, 2, 0]), ("Clean Home", [4, 4, 5]), ("Self Care", [5, 5, 0]),
    ("Lunchbox", [1, 2, 3]), ("Party Pack", [0, 1, 4]),
]
ALTERNATIVES = ["none", "item_1", "item_2", "item_3", "all_separate", "bundle_duo", "bundle_trio"]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def make_skus(cfg, rng):
    cats = list(cfg["data"]["categories"])
    n = cfg["data"]["n_skus"]
    cat = np.arange(n) % len(cats)
    mean = np.array([cfg["data"]["categories"][c]["mean_price"] for c in cats])[cat]
    price = np.round(mean * rng.lognormal(-0.5 * 0.25**2, 0.25, n), 2)
    rank = np.arange(n) // len(cats) + 1
    return pd.DataFrame({"sku_id": np.arange(n), "category": cat, "price": price, "popularity": 1.0 / rank**0.8})


def make_shoppers(cfg, rng):
    segs = list(cfg["segments"].values())
    n = cfg["data"]["n_shoppers"]
    seg = rng.choice(len(segs), n, p=[s["share"] for s in segs])
    level = np.array([s["spend"] for s in segs])[seg] * rng.lognormal(-0.5 * 0.3**2, 0.3, n)
    n_cat = len(cfg["data"]["categories"])
    affinity = rng.dirichlet(np.full(n_cat, 2.0), n)
    # pre-period history: eight noisy trips per shopper, the only view of `level` a model gets
    history = level[:, None] * rng.lognormal(-0.5 * 0.22**2, 0.22, (n, 8))
    unit_price = 3.5 * rng.lognormal(0.0, 0.10, n)
    frame = pd.DataFrame({
        "shopper_id": np.arange(n), "segment": seg, "spend_level": level, "eta_true": rng.normal(0, 1, n),
        "hist_mean_spend": history.mean(1), "hist_std_spend": history.std(1),
        "hist_unit_price": unit_price, "hist_units": history.mean(1) / unit_price,
        "tenure_months": rng.integers(3, 72, n)})
    for c in range(n_cat):
        frame[f"affinity_{c}"] = affinity[:, c]
    return frame


def respond(cfg, rng, seg, stretch, y0, T, R, price, is_units, multi_cat, exact, exposed):
    """The generating behaviour: realized outcome, stretch flag and bunch flag per trip.

    ``T`` and ``R`` are (n, 3) with NaN for absent tiers; ``y0`` is the outcome without the offer.
    """
    segs = list(cfg["segments"].values())
    n = len(y0)
    w1, w2, w3 = cfg["economics"]["friction_weights"]
    target = np.full(n, -1)           # highest tier the shopper stretches to
    alive = np.array(exposed, dtype=bool)
    for j in range(3):
        below = alive & ~np.isnan(T[:, j]) & (y0 < np.nan_to_num(T[:, j]))
        gap = np.where(below, np.nan_to_num(T[:, j]) - y0, 1.0)
        H = w1 * multi_cat + w2 * exact + w3 * np.log1p(np.where(is_units, np.nan_to_num(T[:, j]), 0))
        z = stretch - 9 * gap / np.where(below, T[:, j], 1.0) \
            + 3 * np.minimum(np.where(below, np.nan_to_num(R[:, j]), 0) / (gap * price), 1) - 0.5 * H
        # no reward, no stretch: the response saturates once the reward is a few percent of the threshold
        salience = 1 - np.exp(-50 * np.nan_to_num(R[:, j]) / (np.nan_to_num(T[:, j], nan=1.0) * price))
        go = below & (rng.random(n) < sigmoid(z) * salience)
        target[go] = j
        alive &= ~(below & ~go)      # a shopper who declines a tier ignores the higher ones

    stretched = target >= 0
    goal = np.where(stretched, T[np.arange(n), np.maximum(target, 0)], 0.0)
    bunch = stretched & (rng.random(n) < np.array([s["bunch"] for s in segs])[seg])
    over_spend = np.where(bunch, np.abs(rng.normal(0, 1.2, n)), rng.gamma(2.0, 0.06 * np.maximum(goal, 1)))
    over_units = np.where(bunch, 0, rng.poisson(1.2, n))
    y = np.where(stretched, goal + np.where(is_units, over_units, over_spend), y0)
    return np.round(y, 2), stretched, bunch


def make_trips(cfg, rng, shoppers, skus):
    data, econ = cfg["data"], cfg["economics"]
    segs = list(cfg["segments"].values())
    n, n_cat = data["n_trips"], len(data["categories"])
    who = rng.integers(0, len(shoppers), n)
    seg = shoppers.segment.to_numpy()[who]
    day = rng.integers(0, data["n_days"], n)
    dow, weekend = day % 7, (day % 7 >= 5).astype(int)
    payweek = ((day % 30) < 7).astype(int)
    season = (1 + 0.08 * weekend) * (1 + 0.06 * payweek)
    noise = rng.lognormal(-0.5 * 0.22**2, 0.22, n)
    spend0 = shoppers.spend_level.to_numpy()[who] * season * noise

    focal = rng.integers(0, n_cat, n)
    affinity = shoppers[[f"affinity_{c}" for c in range(n_cat)]].to_numpy()[who, focal]
    lam = shoppers.spend_level.to_numpy()[who] / shoppers.hist_unit_price.to_numpy()[who] * affinity * season
    units0 = rng.poisson(lam * rng.lognormal(-0.5 * 0.2**2, 0.2, n))
    cat_price = skus.groupby("category").price.mean().to_numpy()

    control = data["control_share"]
    kind = rng.choice(["control", "multi_tier", "units", "spend"], n,
                      p=[control, 0.40 * (1 - control) / 0.8, 0.22 * (1 - control) / 0.8, 0.18 * (1 - control) / 0.8])
    multi_cat = (rng.random(n) < 0.20).astype(int)
    exact = (rng.random(n) < 0.10).astype(int)
    T = np.full((n, 3), np.nan)
    R = np.full((n, 3), np.nan)

    m = kind == "multi_tier"
    first = rng.choice([30, 40, 50, 60, 75, 90], m.sum()).astype(float)
    rate = rng.uniform(0.03, 0.12, m.sum())
    for j, mult in enumerate((1.0, 1.5, 2.0)):
        T[m, j] = first * mult
        R[m, j] = np.round(first * mult * rate * (1 + 0.15 * j), 2)
    m = kind == "spend"
    T[m, 0] = np.round(rng.uniform(25, 150, m.sum()))
    R[m, 0] = np.round(T[m, 0] * rng.uniform(0.02, 0.20, m.sum()), 2)
    m = kind == "units"
    T[m, 0] = rng.choice([2, 3, 4, 5, 6, 8], m.sum())
    R[m, 0] = np.round(rng.uniform(0.05, 0.30, m.sum()) * T[m, 0] * cat_price[focal[m]], 2)

    is_units = kind == "units"
    price = np.where(is_units, cat_price[focal], 1.0)
    y0 = np.where(is_units, units0, np.round(spend0, 2)).astype(float)
    stretch = np.array([s["stretch"] for s in segs])[seg] + 0.5 * shoppers.eta_true.to_numpy()[who]
    y, stretched, bunch = respond(cfg, rng, seg, stretch, y0, T, R, price, is_units, multi_cat, exact,
                                  kind != "control")

    trips = pd.DataFrame({
        "trip_id": np.arange(n), "shopper_id": who, "segment": seg, "day": day, "dow": dow, "weekend": weekend,
        "payweek": payweek, "month": day // 30, "offer_type": kind, "focal_category": focal,
        "unit_price": price, "multi_category": multi_cat, "exact_sku": exact,
        "y": y, "y0_true": y0, "stretched": stretched.astype(int), "bunched": bunch.astype(int),
        "spend": np.round(np.where(is_units, spend0 + (y - y0) * cat_price[focal], y), 2),
        "focal_units0": units0})
    for j in range(3):
        trips[f"T{j + 1}"] = T[:, j]
        trips[f"R{j + 1}"] = R[:, j]
    return trips


def make_receipts(cfg, rng, trips, shoppers, skus, families):
    """SKU-level receipt lines, used for co-purchase affinity (PMI) and SKU mix."""
    n_cat = len(cfg["data"]["categories"])
    units = np.clip(np.rint(trips.spend.to_numpy() / 3.7), 1, 60).astype(int)
    trip = np.repeat(trips.trip_id.to_numpy(), units)
    who = trips.shopper_id.to_numpy()[trip]
    cum = shoppers[[f"affinity_{c}" for c in range(n_cat)]].to_numpy().cumsum(1)
    cat = np.minimum((rng.random(len(trip))[:, None] > cum[who]).sum(1), n_cat - 1)
    sku = np.empty(len(trip), dtype=np.int32)
    for c in range(n_cat):
        pool = skus[skus.category == c]
        mask = cat == c
        p = pool.popularity.to_numpy() / pool.popularity.sum()
        sku[mask] = rng.choice(pool.sku_id.to_numpy(), mask.sum(), p=p)
    lines = [pd.DataFrame({"trip_id": trip.astype(np.int32), "sku_id": sku})]
    for fam in families:                 # planted co-purchase occasions
        together = np.flatnonzero(rng.random(len(trips)) < 0.012)
        for s in fam["sku_ids"]:
            keep = together[rng.random(len(together)) < 0.85]
            lines.append(pd.DataFrame({"trip_id": keep.astype(np.int32), "sku_id": np.int32(s)}))
    return pd.concat(lines, ignore_index=True)


def make_families(cfg, rng, skus):
    margins = [c["margin"] for c in cfg["data"]["categories"].values()]
    used: set[int] = set()
    families = []
    for fid, (name, cats) in enumerate(BUNDLE_FAMILIES):
        ids = []
        for c in cats:
            pool = skus[(skus.category == c) & ~skus.sku_id.isin(used)].sku_id.to_numpy()[:40]
            ids.append(int(rng.choice(pool)))
            used.add(ids[-1])
        prices = skus.price.to_numpy()[ids]
        families.append({"family_id": fid, "name": name, "sku_ids": ids, "categories": cats,
                         "prices": prices.tolist(),
                         "unit_costs": [round(float(p) * (1 - margins[c]), 3) for p, c in zip(prices, cats)],
                         "duo_price": round(float(prices[:2].sum()) * 0.88, 2),
                         "trio_price": round(float(prices.sum()) * 0.82, 2)})
    return families


def add_family_pmi(families, receipts, n_trips):
    wanted = [s for f in families for s in f["sku_ids"]]
    lines = receipts[receipts.sku_id.isin(wanted)]
    baskets = {s: np.unique(g.trip_id.to_numpy()) for s, g in lines.groupby("sku_id")}
    for fam in families:
        sets = [baskets[s] for s in fam["sku_ids"]]
        for name, k in (("duo", 2), ("trio", 3)):
            joint = sets[0]
            for other in sets[1:k]:
                joint = np.intersect1d(joint, other, assume_unique=True)
            p_joint = max(len(joint), 1) / n_trips
            marg = np.prod([len(s) / n_trips for s in sets[:k]])
            fam[f"pmi_{name}"] = round(float(np.log(p_joint / marg)), 4)


def make_bundle_events(cfg, rng, shoppers, families):
    truth, data = cfg["bundle_truth"], cfg["data"]
    segs = list(cfg["segments"].values())
    n = data["n_bundle_events"]
    who = rng.integers(0, len(shoppers), n)
    seg = shoppers.segment.to_numpy()[who]
    fam = rng.integers(0, len(families), n)
    prices = np.array([f["prices"] for f in families])[fam] * rng.uniform(0.85, 1.05, (n, 3))
    duo = prices[:, :2].sum(1) * rng.uniform(0.72, 0.98, n)
    trio = prices.sum(1) * rng.uniform(0.65, 0.97, n)
    cats = np.array([f["categories"] for f in families])[fam]
    n_cat = len(data["categories"])
    aff_matrix = shoppers[[f"affinity_{c}" for c in range(n_cat)]].to_numpy()
    aff = aff_matrix[who[:, None], cats] * n_cat
    offered = (rng.random(n) >= 0.2).astype(int)        # 20% holdout sees no bundle

    alpha = truth["alpha_base"] + np.array(truth["seg_offset"])[seg][:, None] + truth["affinity_weight"] * (aff - 1)
    beta = np.array([s["beta"] for s in segs])[seg]
    delta = np.array([s["delta"] for s in segs])[seg]
    unwanted = aff < cfg["economics"]["affinity_min"]
    single = alpha - beta[:, None] * prices
    va = np.column_stack([single, single.sum(1)])
    vb = np.column_stack([
        alpha[:, :2].sum(1) + delta - beta * duo - truth["gamma"] * unwanted[:, :2].any(1),
        alpha.sum(1) + delta - beta * trio - truth["gamma"] * unwanted.any(1)])
    la, lb = truth["lambda_a"], truth["lambda_b"]
    ia = np.log(np.exp(va / la).sum(1))
    ib = np.log(np.exp(vb / lb).sum(1))
    nest_a, nest_b = np.exp(la * ia), np.exp(lb * ib) * offered
    total = 1 + nest_a + nest_b
    probs = np.column_stack([1 / total, np.exp(va / la - ia[:, None]) * (nest_a / total)[:, None],
                             np.exp(vb / lb - ib[:, None]) * (nest_b / total)[:, None]])
    choice = np.minimum((rng.random(n)[:, None] > probs.cumsum(1)).sum(1), len(ALTERNATIVES) - 1)
    return pd.DataFrame({
        "shopper_id": who, "segment": seg, "family_id": fam, "offered": offered,
        "p1": prices[:, 0], "p2": prices[:, 1], "p3": prices[:, 2], "duo_price": duo, "trio_price": trio,
        "aff_1": aff[:, 0], "aff_2": aff[:, 1], "aff_3": aff[:, 2], "choice": choice})


def generate(cfg: dict) -> None:
    log = get_logger("data", cfg=cfg)
    seed_everything(cfg["seed"])
    ensure_dirs(cfg)
    rng = np.random.default_rng(cfg["seed"])
    out = out_dir(cfg, "data")
    skus = make_skus(cfg, rng)
    shoppers = make_shoppers(cfg, rng)
    trips = make_trips(cfg, rng, shoppers, skus)
    families = make_families(cfg, rng, skus)
    receipts = make_receipts(cfg, rng, trips, shoppers, skus, families)
    add_family_pmi(families, receipts, len(trips))
    events = make_bundle_events(cfg, rng, shoppers, families)
    for name, frame in [("skus", skus), ("shoppers", shoppers), ("trips", trips), ("receipts", receipts),
                        ("bundle_events", events)]:
        frame.to_parquet(out / f"{name}.parquet", index=False)
    write_json(out / "bundle_catalog.json", families)
    summary = {
        "shoppers": len(shoppers), "skus": len(skus), "trips": len(trips), "receipt_lines": len(receipts),
        "bundle_events": len(events), "segments": list(cfg["segments"]),
        "offer_mix": trips.offer_type.value_counts().to_dict(),
        "bunched_share_of_offer_trips": round(float(trips[trips.offer_type != "control"].bunched.mean()), 4)}
    write_json(out / "dataset_summary.json", summary)
    log.info("generated %s", summary)


if __name__ == "__main__":
    generate(load_config())
