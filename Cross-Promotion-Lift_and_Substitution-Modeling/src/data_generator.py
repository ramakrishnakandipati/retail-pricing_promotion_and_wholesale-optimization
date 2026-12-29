r"""Synthetic weekly POS panel and receipt baskets with a known cross-promotion structure.

Data-generating process (all cross effects are per unit of ``Promo`` = depth / ref_depth):

$$\log\mu_{it}=\alpha_i+\beta_i\log(p_{it}/p_i^{reg})+\sum_j\Gamma_{ij}\,Promo_{jt}+X_{it}\theta,
\qquad y_{it}\sim NB2(\mu_{it},\phi)$$

with $\Gamma=\Gamma^{sub}+\Gamma^{comp}+\Gamma^{lr}$. Competing brands are deliberately promoted
together (holiday weeks and paired deals) so promotion columns are collinear.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils import ensure_dirs, get_logger, load_config, out_dir, write_json

# category -> subcategory -> (number of SKUs, mean regular price, mean weekly units, product noun)
CATALOG = {
    "Snacks": {"Tortilla Chips": (7, 3.8, 120, "tortilla chips"), "Potato Chips": (4, 3.9, 110, "potato chips"),
               "Pretzels": (3, 3.2, 60, "pretzels")},
    "Dips": {"Salsa": (6, 3.5, 80, "salsa"), "Guacamole": (4, 4.9, 55, "guacamole"),
             "Queso": (3, 4.2, 45, "queso dip")},
    "Beverages": {"Soda": (6, 6.5, 150, "cola soda"), "Sparkling Water": (3, 5.2, 70, "sparkling water")},
    "Beer": {"Craft Beer": (5, 11.0, 55, "craft ipa beer"), "Domestic Lager": (4, 9.5, 95, "lager beer")},
    "Produce": {"Limes & Citrus": (4, 2.4, 100, "limes citrus"), "Avocados": (3, 4.0, 75, "avocados")},
    "Dairy & Bakery": {"Shredded Cheese": (3, 3.6, 70, "shredded cheese"), "Tortillas": (3, 3.0, 65, "tortillas"),
                       "Sour Cream": (2, 2.6, 50, "sour cream")},
}
BRANDS = ["Casa Verde", "Sunridge", "Blue Mesa", "Harbor Lane", "Red Fox", "Green Valley", "Northpeak"]
SEGMENTS = ["classic", "premium"]
COMPLEMENT_PAIRS = [("Tortilla Chips", "Salsa"), ("Tortilla Chips", "Guacamole"), ("Tortilla Chips", "Queso"),
                    ("Potato Chips", "Soda"), ("Pretzels", "Domestic Lager"), ("Craft Beer", "Limes & Citrus"),
                    ("Sparkling Water", "Limes & Citrus"), ("Avocados", "Limes & Citrus"),
                    ("Tortillas", "Shredded Cheese"), ("Tortillas", "Sour Cream")]
CONTROLS = ["trend", "season_sin", "season_cos", "holiday"]
THETA_TRUE = np.array([0.10, 0.12, -0.08, 0.20])
HOLIDAY_WEEKS = {1, 6, 18, 21, 22, 27, 36, 37, 47, 48, 51, 52}


def build_catalog(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for category, subcats in CATALOG.items():
        for subcat, (count, price, units, noun) in subcats.items():
            brands = rng.permutation(BRANDS)[:count]
            for k in range(count):
                segment = SEGMENTS[k % 2]
                p_reg = round(price * (1.2 if segment == "premium" else 0.9) * rng.uniform(0.92, 1.08), 2)
                rows.append({"sku_id": f"SKU{len(rows):03d}", "name": f"{brands[k]} {subcat}", "brand": brands[k],
                             "category": category, "subcategory": subcat, "segment": segment,
                             "description": f"{segment} {noun} by {brands[k]}", "price_reg": p_reg,
                             "unit_cost": round(p_reg * rng.uniform(0.45, 0.70), 2),
                             "base_units": float(units * rng.uniform(0.6, 1.4))})
    return pd.DataFrame(rows)


def build_truth(skus: pd.DataFrame, rng: np.random.Generator) -> dict:
    n = len(skus)
    sub = skus.subcategory.to_numpy()
    seg = skus.segment.to_numpy()
    gamma_sub, gamma_comp = np.zeros((n, n)), np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j and sub[i] == sub[j]:
                scale = 1.0 if seg[i] == seg[j] else 0.5
                gamma_sub[i, j] = -scale * rng.uniform(0.08, 0.28)
    pairs: set[tuple[int, int]] = set()
    for a, b in COMPLEMENT_PAIRS:
        left, right = np.flatnonzero(sub == a), np.flatnonzero(sub == b)
        small, large = (left, right) if len(left) <= len(right) else (right, left)
        for pos, k in enumerate(rng.permutation(large)):  # every SKU gets one partner
            pairs.add(tuple(sorted((int(k), int(small[pos % len(small)])))))
    for i, k in sorted(pairs):
        gamma_comp[i, k] = rng.uniform(0.07, 0.22)
        gamma_comp[k, i] = rng.uniform(0.07, 0.22)
    u, v = rng.normal(0, 0.09, (n, 2)), rng.normal(0, 0.09, (n, 2))
    outside = (gamma_sub == 0) & (gamma_comp == 0) & ~np.eye(n, dtype=bool)
    return {"alpha": np.log(skus.base_units.to_numpy()), "beta": np.clip(rng.normal(-1.8, 0.45, n), -2.8, -0.9),
            "gamma_sub": gamma_sub, "gamma_comp": gamma_comp, "gamma_lowrank": (u @ v.T) * outside,
            "theta": THETA_TRUE, "phi": 25.0, "pairs": sorted(pairs)}


def build_calendar(skus: pd.DataFrame, n_weeks: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Discount depth per (week, SKU) and the holiday flag. Rival brands move together."""
    n = len(skus)
    groups = [np.flatnonzero(skus.subcategory.to_numpy() == s) for s in skus.subcategory.unique()]
    holiday = np.array([(w % 52) + 1 in HOLIDAY_WEEKS for w in range(n_weeks)])
    depth = np.zeros((n_weeks, n))
    levels = np.array([0.15, 0.20, 0.25, 0.30, 0.40])
    for t in range(n_weeks):
        active = rng.random(n) < 0.07                      # independent (solo) deals
        for members in groups:
            if rng.random() < (0.35 if holiday[t] else 0.04):  # category-wide holiday events
                active[members] |= rng.random(len(members)) < 0.8
            if rng.random() < 0.10:                        # paired deal on the two lead brands
                active[members[:2]] = True
        depth[t, active] = rng.choice(levels, active.sum())
        for members in groups:                             # rival lead brands mirror each other
            lead, rival = members[0], members[1]
            if rng.random() < 0.75:
                depth[t, rival] = depth[t, lead]
    return depth, holiday


def controls_matrix(holiday: np.ndarray) -> np.ndarray:
    week = np.arange(len(holiday))
    return np.column_stack([week / 156.0, np.sin(2 * np.pi * week / 52), np.cos(2 * np.pi * week / 52),
                            holiday.astype(float)])


def simulate_sales(skus, truth, depth, holiday, ref_depth, rng) -> np.ndarray:
    gamma = truth["gamma_sub"] + truth["gamma_comp"] + truth["gamma_lowrank"]
    log_mu = (truth["alpha"] + truth["beta"] * np.log1p(-depth) + (depth / ref_depth) @ gamma.T
              + (controls_matrix(holiday) @ truth["theta"])[:, None])
    phi = truth["phi"]
    return rng.negative_binomial(phi, phi / (phi + np.exp(log_mu)))


def simulate_baskets(skus, truth, depth, n_baskets, rng) -> pd.DataFrame:
    n = len(skus)
    partners = [[] for _ in range(n)]
    for i, k in truth["pairs"]:
        partners[i].append(k)
        partners[k].append(i)
    popularity = skus.base_units.to_numpy()
    weeks = rng.integers(0, len(depth), n_baskets)
    probs = popularity * (1.0 + 2.0 * depth)
    probs /= probs.sum(axis=1, keepdims=True)
    cdf = probs.cumsum(axis=1)
    sub = skus.subcategory.to_numpy()
    rows = []
    for b, week in enumerate(weeks):
        items = {int(min(np.searchsorted(cdf[week], rng.random()), n - 1))}
        for anchor in list(items):
            for partner in partners[anchor]:
                if rng.random() < 0.45:
                    items.add(partner)
        for _ in range(rng.poisson(1.2)):  # unrelated fill-in items, rarely a second brand of a subcategory
            extra = int(min(np.searchsorted(cdf[week], rng.random()), n - 1))
            if all(sub[extra] != sub[i] for i in items) or rng.random() < 0.05:
                items.add(extra)
        rows.extend((b, int(week) + 1, skus.sku_id.iat[i]) for i in sorted(items))
    return pd.DataFrame(rows, columns=["basket_id", "week", "sku_id"])


def main() -> None:
    cfg = load_config()
    ensure_dirs(cfg)
    log = get_logger(cfg, "data")
    rng = np.random.default_rng(cfg["seed"])
    dcfg = cfg["data"]
    out = out_dir(cfg, "data")

    skus = build_catalog(rng)
    truth = build_truth(skus, rng)
    depth, holiday = build_calendar(skus, dcfg["n_weeks"], rng)
    units = simulate_sales(skus, truth, depth, holiday, dcfg["ref_depth"], rng)
    baskets = simulate_baskets(skus, truth, depth, dcfg["n_baskets"], rng)

    n_weeks, n = units.shape
    panel = pd.DataFrame({
        "week": np.repeat(np.arange(1, n_weeks + 1), n), "sku_id": np.tile(skus.sku_id, n_weeks),
        "units": units.ravel(), "discount_depth": depth.ravel(),
        "price": (skus.price_reg.to_numpy() * (1 - depth)).round(4).ravel(),
        "holiday": np.repeat(holiday.astype(int), n)})

    skus.drop(columns="base_units").to_csv(out / "skus.csv", index=False)
    panel.to_csv(out / "panel.csv", index=False)
    baskets.to_csv(out / "baskets.csv", index=False)
    np.savez_compressed(out / "ground_truth.npz", **{k: np.asarray(v) for k, v in truth.items()})
    summary = {"n_sku": n, "n_category": skus.category.nunique(), "n_subcategory": skus.subcategory.nunique(),
               "n_weeks": n_weeks, "n_baskets": int(baskets.basket_id.nunique()), "basket_lines": len(baskets),
               "promo_rate": float((depth > 0).mean()), "true_sub_edges": int((truth["gamma_sub"] != 0).sum()),
               "true_comp_edges": int((truth["gamma_comp"] != 0).sum())}
    write_json(out / "data_summary.json", summary)
    log.info("synthetic data written: %s", summary)


if __name__ == "__main__":
    main()
