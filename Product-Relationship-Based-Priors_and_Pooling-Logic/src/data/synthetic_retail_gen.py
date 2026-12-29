r"""Synthetic retail panel with cross-taxonomy behavioural archetypes and cold-start SKUs.

Data-generating process for SKU :math:`i`, store :math:`s`, week :math:`t`:

$$\log(Q_{ist}+1)=\alpha_i+\gamma_s+\beta_i(\log P_{ist}-\log P^{0}_i)+\mathbf{X}_{ist}\theta+u_{it}+\epsilon_{ist}$$
$$\log P_{ist}=\log P^{0}_i+\lambda\log(c_{it}/c^0_i)+\kappa u_{it}+d\,\text{Promo}_{it}+z_s+\eta_{ist}$$

| Symbol | Meaning |
|---|---|
| $P^0_i$ | list (reference) price of SKU $i$ |
| $u_{it}\sim N(0,\sigma_u^2)$ | demand shock seen by the price setter (source of endogeneity) |
| $\kappa$ | price response to the shock |
| $c_{it}$ | wholesale cost (random walk plus freight index) |
| $\beta_i$ | $w\cdot$ archetype elasticity $+(1-w)\cdot$ taxonomy elasticity; $w$ = ``archetype_strength`` |

The models never see the archetype; they only observe it noisily through text,
attributes and baskets.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.utils.config import ensure_dirs, load_config, out_dir
from src.utils.logging_utils import get_logger

# name: (elasticity mean, log base units, price-tier weights [value, mid, premium], phrases, tags)
ARCHETYPES = {
    "value_staple": (-2.8, 3.4, [0.75, 0.20, 0.05],
                     ["everyday low price essential", "budget friendly household staple", "great value for every week"],
                     ["Everyday-Value"]),
    "premium_loyal": (-0.8, 2.6, [0.02, 0.18, 0.80],
                      ["artisan small-batch craftsmanship", "signature reserve quality", "crafted for discerning connoisseurs"],
                      ["Artisan"]),
    "health_conscious": (-1.3, 2.8, [0.08, 0.42, 0.50],
                         ["clean wholesome ingredients for wellness", "nutritious choice for a healthy lifestyle",
                          "nothing artificial, naturally good for you"], ["Organic", "Gluten-Free", "Low-Sugar"]),
    "stock_up_bulk": (-2.4, 3.0, [0.55, 0.40, 0.05],
                      ["bulk supply to stock the pantry", "multi-pack that lasts for months", "warehouse size savings"],
                      ["Bulk"]),
    "impulse_treat": (-1.8, 3.2, [0.20, 0.60, 0.20],
                      ["indulgent treat you deserve", "irresistible little reward", "fun flavour for a sweet moment"],
                      ["Limited-Edition"]),
    "convenience_grab": (-0.7, 3.1, [0.10, 0.60, 0.30],
                         ["ready in seconds for busy days", "grab and go convenience", "no prep quick solution"],
                         ["On-The-Go"]),
    "family_essentials": (-2.0, 3.3, [0.35, 0.55, 0.10],
                          ["made for the whole family", "kid approved for school lunches", "family favourite at home"],
                          ["Family-Size"]),
    "seasonal_entertaining": (-1.6, 2.5, [0.10, 0.45, 0.45],
                              ["perfect for hosting guests", "party ready for celebrations", "festive table centrepiece"],
                              ["Party"]),
}

TAXONOMY = {
    "Pantry": {"Breakfast": ["cereal", "granola"], "Cooking": ["pasta sauce", "olive oil"], "Grains": ["rice", "pasta"]},
    "Beverages": {"Hot Drinks": ["coffee", "tea"], "Soft Drinks": ["sparkling water", "cola"], "Juice": ["orange juice", "smoothie"]},
    "Dairy": {"Milk": ["milk", "oat drink"], "Cheese": ["cheddar", "mozzarella"], "Yogurt": ["yogurt", "kefir"]},
    "Snacks": {"Sweet": ["chocolate bar", "cookies"], "Savory": ["potato chips", "crackers"], "Bars": ["protein bar", "trail mix"]},
    "Household": {"Cleaning": ["surface cleaner", "dish soap"], "Paper": ["paper towels", "tissue"], "Laundry": ["detergent", "softener"]},
    "Personal Care": {"Hair": ["shampoo", "conditioner"], "Skin": ["body wash", "lotion"], "Oral": ["toothpaste", "mouthwash"]},
}

BRANDS = {"value": ["Basics Co", "ThriftLine", "DailyMart", "SaveRight", "PlainGood", "Budgetree"],
          "mid": ["Harbor", "Sunfield", "BrightHome", "Maple & Co", "Northway", "Everwell", "Cedar", "Bluebird"],
          "premium": ["Maison Vale", "Gildcrest", "Orchard Reserve", "Atelier Nine", "Verdant", "Kinfolk Select"]}
TIERS = ["value", "mid", "premium"]
SIZES = ["single", "regular", "large", "multipack"]


def week_controls(n_weeks: int) -> pd.DataFrame:
    """Calendar controls shared by all SKUs: two Fourier harmonics and a holiday flag."""
    t = np.arange(n_weeks)
    frame = pd.DataFrame({"week": t})
    for k in (1, 2):
        frame[f"sin{k}"] = np.sin(2 * np.pi * k * t / 52)
        frame[f"cos{k}"] = np.cos(2 * np.pi * k * t / 52)
    frame["holiday"] = np.isin(t % 52, [0, 13, 26, 47, 50, 51]).astype(float)
    return frame


# true control effects, order: sin1, cos1, sin2, cos2, holiday, promo, comp_price
THETA_TRUE = np.array([0.10, 0.06, -0.04, 0.03, 0.18, 0.25, 0.30])
CONTROL_NAMES = ["sin1", "cos1", "sin2", "cos2", "holiday", "promo", "comp_price"]


def make_skus(cfg: dict, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = cfg["data"]["n_skus"]
    w = cfg["data"]["archetype_strength"]
    leaves = [(d, c, s) for d, cats in TAXONOMY.items() for c, subs in cats.items() for s in subs]
    dept_beta = {d: rng.normal(-1.7, 0.45) for d in TAXONOMY}
    cat_beta = {(d, c): dept_beta[d] + rng.normal(0, 0.35) for d, cats in TAXONOMY.items() for c in cats}
    sub_beta = {leaf: cat_beta[leaf[:2]] + rng.normal(0, 0.30) for leaf in leaves}
    names = list(ARCHETYPES)
    rows, truth, used = [], [], set()
    for i in range(n):
        dept, cat, sub = leaves[i % len(leaves)]
        arch = names[rng.integers(len(names))]
        beta_mean, log_units, tier_p, _, arch_tags = ARCHETYPES[arch]
        tier = TIERS[rng.choice(3, p=tier_p)]
        brand = BRANDS[tier][rng.integers(len(BRANDS[tier]))]
        size_p = {"stock_up_bulk": [0.02, 0.08, 0.30, 0.60], "convenience_grab": [0.70, 0.22, 0.05, 0.03],
                  "family_essentials": [0.02, 0.18, 0.55, 0.25]}.get(arch, [0.2, 0.55, 0.15, 0.10])
        size = SIZES[rng.choice(4, p=size_p)]
        tags = [t for t in arch_tags if rng.random() < 0.55]
        if rng.random() < 0.15:  # noise tag unrelated to behaviour
            tags.append(["Organic", "Vegan", "Gluten-Free", "Low-Sugar", "Eco-Friendly"][rng.integers(5)])
        tags = sorted(set(tags))
        phrase_arch = arch if rng.random() < cfg["data"]["p_text_signal"] else names[rng.integers(len(names))]
        phrase = ARCHETYPES[phrase_arch][3][rng.integers(3)]
        desc = f"{brand} {sub}, {size} pack. {phrase.capitalize()}."
        if tags:
            desc += " " + ", ".join(tags) + "."
        name = f"{brand} {sub.title()} ({size})"
        if name in used:
            name = f"{name} #{i}"
        used.add(name)

        tier_mult = {"value": 0.75, "mid": 1.0, "premium": 1.45}[tier]
        size_mult = {"single": 0.6, "regular": 1.0, "large": 1.6, "multipack": 2.6}[size]
        base_price = round(float(np.exp(rng.normal(np.log(4.0), 0.25))) * tier_mult * size_mult, 2)
        base_cost = round(base_price * float(rng.uniform(0.50, 0.70)), 2)
        beta = w * (beta_mean + rng.normal(0, 0.18)) + (1 - w) * (sub_beta[(dept, cat, sub)] + rng.normal(0, 0.18))
        beta = float(np.clip(beta, -4.0, -0.3))
        alpha = w * log_units + (1 - w) * 3.0 + rng.normal(0, 0.25)
        rows.append({"sku_idx": i, "sku_id": f"SKU{i:04d}", "name": name, "department": dept, "category": cat,
                     "subcategory": sub, "brand": brand, "size": size, "price_tier": tier,
                     "dietary_tags": "|".join(tags), "description": desc, "base_price": base_price,
                     "base_cost": base_cost})
        truth.append({"sku_idx": i, "sku_id": f"SKU{i:04d}", "archetype": arch, "alpha_true": float(alpha),
                      "beta_true": beta})
    skus = pd.DataFrame(rows)
    cold = rng.choice(n, size=int(round(n * cfg["data"]["cold_fraction"])), replace=False)
    skus["is_cold"] = skus.sku_idx.isin(cold)
    return skus, pd.DataFrame(truth)


def make_panel(cfg: dict, skus: pd.DataFrame, truth: pd.DataFrame, rng: np.random.Generator):
    d = cfg["data"]
    n, ns, nt = len(skus), d["n_stores"], d["n_weeks"]
    weeks = week_controls(nt)
    freight = np.cumsum(rng.normal(0, 0.015, nt))
    freight -= freight.mean()
    cats = sorted(skus.category.unique())
    comp = rng.normal(0, 0.08, (len(cats), nt))
    cat_idx = skus.category.map({c: k for k, c in enumerate(cats)}).to_numpy()

    store_effect = rng.normal(0, 0.30, ns)
    store_effect -= store_effect.mean()
    zone = rng.normal(0, 0.02, ns)

    walk = np.cumsum(rng.normal(0, 0.025, (n, nt)), axis=1)
    walk -= walk.mean(axis=1, keepdims=True)
    log_cost_rel = walk + rng.normal(0, 0.05, (n, nt)) + 0.5 * freight[None, :]
    promo = (rng.random((n, nt)) < 0.12).astype(float)
    shock = rng.normal(0, d["noise_common"], (n, nt))
    log_base = np.log(skus.base_price.to_numpy())

    log_p = (log_base[:, None, None] + (0.7 * log_cost_rel + d["price_response"] * shock - 0.12 * promo)[:, None, :]
             + zone[None, :, None] + rng.normal(0, 0.02, (n, ns, nt)))
    price = np.round(np.exp(log_p), 2)
    x = np.log(price) - log_base[:, None, None]

    season = weeks[["sin1", "cos1", "sin2", "cos2", "holiday"]].to_numpy() @ THETA_TRUE[:5]
    exog = season[None, :] + THETA_TRUE[5] * promo + THETA_TRUE[6] * comp[cat_idx]
    mu = (truth.alpha_true.to_numpy()[:, None, None] + store_effect[None, :, None]
          + truth.beta_true.to_numpy()[:, None, None] * x + (exog + shock)[:, None, :]
          + rng.normal(0, d["noise_idio"], (n, ns, nt)))
    units = np.maximum(np.round(np.exp(mu) - 1), 0).astype(np.int32)

    i_idx, s_idx, t_idx = np.meshgrid(np.arange(n), np.arange(ns), np.arange(nt), indexing="ij")
    flat_i, flat_t = i_idx.ravel(), t_idx.ravel()
    panel = pd.DataFrame({"sku_idx": flat_i.astype(np.int32), "store": s_idx.ravel().astype(np.int16),
                          "week": flat_t.astype(np.int16), "price": price.ravel(), "units": units.ravel()})
    panel["log_cost"] = (np.log(skus.base_cost.to_numpy())[:, None] + log_cost_rel)[flat_i, flat_t]
    panel["freight"] = freight[flat_t]
    panel["promo"] = promo[flat_i, flat_t]
    panel["comp_price"] = comp[cat_idx[flat_i], flat_t]
    for col in ["sin1", "cos1", "sin2", "cos2", "holiday"]:
        panel[col] = weeks[col].to_numpy()[flat_t]
    lag = np.concatenate([np.broadcast_to(log_base[:, None, None], (n, ns, 1)), np.log(price)[:, :, :-1]], axis=2)
    panel["lag_log_price"] = lag.ravel()
    return panel, store_effect


def make_baskets(cfg: dict, skus: pd.DataFrame, truth: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Receipts from training weeks only; cold-start SKUs never appear."""
    warm = skus[~skus.is_cold]
    idx = warm.sku_idx.to_numpy()
    arch = truth.archetype.to_numpy()[idx]
    dept = warm.department.to_numpy()
    popularity = np.exp(rng.normal(0, 0.6, len(idx)))
    pools = {}
    for kind, labels in (("arch", arch), ("dept", dept)):
        for label in np.unique(labels):
            members = np.flatnonzero(labels == label)
            pools[(kind, label)] = (idx[members], popularity[members] / popularity[members].sum())
    everything = (idx, popularity / popularity.sum())
    arch_names, dept_names = np.unique(arch), np.unique(dept)

    n_b = cfg["data"]["n_baskets"]
    mission = rng.choice(3, size=n_b, p=[0.60, 0.28, 0.12])
    sizes = rng.integers(2, 7, size=n_b)
    basket_ids, items = [], []
    for kind, names in ((0, arch_names), (1, dept_names), (2, [None])):
        sel = np.flatnonzero(mission == kind)
        choice = rng.integers(len(names), size=len(sel))
        for k, label in enumerate(names):
            group = sel[choice == k]
            members, p = everything if kind == 2 else pools[("arch" if kind == 0 else "dept", label)]
            total = int(sizes[group].sum())
            basket_ids.append(np.repeat(group, sizes[group]))
            items.append(rng.choice(members, size=total, p=p))
    frame = pd.DataFrame({"basket_id": np.concatenate(basket_ids), "sku_idx": np.concatenate(items)})
    return frame.drop_duplicates().sort_values(["basket_id", "sku_idx"]).reset_index(drop=True)


def main() -> None:
    cfg = load_config()
    ensure_dirs(cfg)
    log = get_logger(cfg, "data")
    rng = np.random.default_rng(cfg["seed"])
    skus, truth = make_skus(cfg, rng)
    panel, store_effect = make_panel(cfg, skus, truth, rng)
    baskets = make_baskets(cfg, skus, truth, rng)

    out = out_dir(cfg, "data")
    cold = skus.is_cold.to_numpy()[panel.sku_idx.to_numpy()]
    test_week = panel.week.to_numpy() >= cfg["data"]["n_weeks"] - cfg["data"]["holdout_weeks"]
    splits = {"panel_train": panel[~cold & ~test_week], "panel_test": panel[~cold & test_week],
              "panel_coldstart": panel[cold]}
    for name, frame in splits.items():
        frame.to_parquet(out / f"{name}.parquet", index=False)
    skus.to_csv(out / "skus.csv", index=False)
    truth.to_csv(out / "sku_truth.csv", index=False)
    baskets.to_parquet(out / "baskets.parquet", index=False)
    (out / "dgp_truth.json").write_text(json.dumps(
        {"theta": dict(zip(CONTROL_NAMES, THETA_TRUE.tolist())), "store_effect": store_effect.tolist(),
         "noise_idio": cfg["data"]["noise_idio"], "noise_common": cfg["data"]["noise_common"]}, indent=2))
    log.info("SKUs=%d (cold=%d) | train=%d test=%d cold=%d rows | baskets=%d lines=%d",
             len(skus), int(skus.is_cold.sum()), *(len(v) for v in splits.values()),
             baskets.basket_id.nunique(), len(baskets))


if __name__ == "__main__":
    main()
