"""Loads the trained artifacts once and answers the questions the API and the UI ask."""
from __future__ import annotations

from typing import List, Literal, Optional

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from pydantic import Field

from src.features.offer_decomposer import (BasketOffer, BundleOffer, MultiTierOffer, Strict, bundle_advantage,
                                           complexity, marginal_rate, parse_offer, pmi, threshold_distance)
from src.models import baseline_estimator, hurdle_bunching_net, nested_logit_bundle, offer_optimizer
from src.utils import load_config, out_dir, read_json
from src.utils.device import get_device, telemetry


class ShopperState(Strict):
    """Either a known shopper, an explicit baseline, or a segment (none of these: all shoppers)."""
    shopper_id: Optional[int] = Field(default=None, ge=0)
    segment: Optional[str] = None
    baseline_spend: Optional[float] = Field(default=None, gt=0, le=100000)
    baseline_units: Optional[float] = Field(default=None, gt=0, le=1000)


class BundleRequest(Strict):
    family_id: int = Field(ge=0)
    segment: Optional[str] = None
    shopper_id: Optional[int] = Field(default=None, ge=0)
    item_prices: Optional[List[float]] = Field(default=None, min_length=3, max_length=3)
    duo_price: Optional[float] = Field(default=None, gt=0)
    trio_price: Optional[float] = Field(default=None, gt=0)
    delta_synergy: Optional[float] = Field(default=None, ge=-5, le=5)
    lambda_a: Optional[float] = Field(default=None, gt=0.05, le=1)
    lambda_b: Optional[float] = Field(default=None, gt=0.05, le=1)


class OptimizeRequest(Strict):
    offer_type: Literal["spend", "units"] = "spend"
    segment: Optional[str] = None
    category: Optional[str] = None
    n_tiers: int = Field(default=1, ge=1, le=3)
    tau_osr: Optional[float] = Field(default=None, ge=0, le=1)
    margin: Optional[float] = Field(default=None, gt=0, lt=1)
    multi_category: bool = False
    exact_sku: bool = False


class Service:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        self.device = get_device(self.cfg)
        data_dir, model_dir = out_dir(self.cfg, "data"), out_dir(self.cfg, "models")
        if not (model_dir / "hurdle_bunching.pt").exists():
            raise FileNotFoundError("no trained artifacts: run scripts/run_e2e.sh first")
        self.segments = list(self.cfg["segments"])
        self.categories = list(self.cfg["data"]["categories"])
        self.shoppers = pd.read_parquet(data_dir / "shoppers.parquet")
        self.skus = pd.read_parquet(data_dir / "skus.parquet")
        self.families = read_json(data_dir / "bundle_catalog.json")
        self.category_price = self.skus.groupby("category").price.mean().to_numpy()
        self.hurdle = hurdle_bunching_net.load(self.cfg, self.device)
        self.bundle = nested_logit_bundle.load(self.cfg, self.device)
        self.residuals = baseline_estimator.load_residuals(self.cfg, self.device)
        boosters = {}
        for name in ("spend", "units"):
            boosters[name] = xgb.XGBRegressor()
            boosters[name].load_model(model_dir / f"baseline_{name}.json")
            boosters[name].set_params(device="cpu")
        # every shopper's baseline on a typical trip, per category for units
        typical = pd.DataFrame({"shopper_id": self.shoppers.shopper_id, "dow": 2, "weekend": 0, "payweek": 0,
                                "month": 5, "focal_category": 0})
        frame = baseline_estimator.feature_frame(typical, self.shoppers)
        self.baseline_spend = boosters["spend"].predict(frame[baseline_estimator.SPEND_FEATURES])
        self.baseline_units = []
        for c in range(len(self.categories)):
            frame["focal_category"] = c
            frame["focal_affinity"] = self.shoppers[f"affinity_{c}"]
            frame["expected_units"] = frame.hist_units * frame.focal_affinity
            self.baseline_units.append(np.clip(boosters["units"].predict(frame[baseline_estimator.UNIT_FEATURES]),
                                               0.05, None))

    # ---------------------------------------------------------------- shared
    def segment_index(self, name: str) -> int:
        if name not in self.segments:
            raise ValueError(f"unknown segment {name!r}; expected one of {self.segments}")
        return self.segments.index(name)

    def category_index(self, name: str | None) -> int:
        if name not in self.categories:
            raise ValueError(f"unknown category {name!r}; expected one of {self.categories}")
        return self.categories.index(name)

    def population(self, state: ShopperState, is_units: bool = False, category: int = 0, size: int | None = None):
        """Baseline, segment and shopper tensors for the shopper(s) described by ``state``."""
        values = self.baseline_units[category] if is_units else self.baseline_spend
        given = state.baseline_units if is_units else state.baseline_spend
        unknown = len(self.shoppers)
        if state.shopper_id is not None:
            if state.shopper_id >= len(self.shoppers):
                raise ValueError(f"unknown shopper_id {state.shopper_id}")
            ids = np.array([state.shopper_id])
            seg = self.shoppers.segment.to_numpy()[ids]
            base = values[ids] if given is None else np.array([given])
        elif given is not None:
            seg = np.array([self.segment_index(state.segment) if state.segment else 0])
            ids, base = np.array([unknown]), np.array([given])
        else:
            pool = np.arange(len(self.shoppers))
            if state.segment:
                pool = pool[self.shoppers.segment.to_numpy() == self.segment_index(state.segment)]
            size = size or self.cfg["optimizer"]["population"]
            ids = np.random.default_rng(self.cfg["seed"]).choice(pool, min(size, len(pool)), replace=False)
            seg, base = self.shoppers.segment.to_numpy()[ids], values[ids]
        t = lambda a, dtype: torch.as_tensor(np.array(a), dtype=dtype, device=self.device)
        return {"baseline": t(base, torch.float32), "segment": t(seg, torch.long), "shopper": t(ids, torch.long)}

    def ladder(self, offer):
        """(thresholds, rewards in $, is_units, unit_price, category index) for a hurdle offer."""
        if isinstance(offer, MultiTierOffer):
            return [t.threshold for t in offer.tiers], [t.reward for t in offer.tiers], False, 1.0, 0
        category = self.category_index(offer.category)
        price = float(self.category_price[category])
        return [offer.min_units], [offer.discount_pct * offer.min_units * price], True, price, category

    def health(self) -> dict:
        files = sorted(out_dir(self.cfg, "models").glob("*"))
        return {"status": "ok", **telemetry(self.cfg),
                "artifacts": {f.name: {"bytes": f.stat().st_size, "modified": int(f.stat().st_mtime)}
                              for f in files}}

    # ---------------------------------------------------------------- decomposition
    def decompose(self, raw_offer: dict, raw_state: dict | None = None) -> dict:
        offer, state = parse_offer(raw_offer), ShopperState.model_validate(raw_state or {})
        econ = self.cfg["economics"]
        if isinstance(offer, BundleOffer):
            return self._decompose_bundle(offer)
        T, R, is_units, price, category = self.ladder(offer)
        pop = self.population(state, is_units, category)
        base = pop["baseline"].cpu()
        tiers = []
        for t, r in zip(T, R):
            distance = threshold_distance(t, base)
            rate = marginal_rate(r, distance, price, econ["epsilon"])
            H = float(complexity(offer.multi_category, offer.exact_sku, t if is_units else 0.0,
                                 econ["friction_weights"]))
            tiers.append({"threshold": t, "reward": round(r, 2), "delta_b": float(distance.mean()),
                          "delta_b_unit": "units" if is_units else "dollars",
                          "r_marg": float(rate.median()), "h_m": H,
                          "organic_qualifier_share": float((distance == 0).float().mean())})
        return {"type": offer.type, "shoppers": len(base), "baseline": float(base.mean()),
                "unit_price": price, "tiers": tiers}

    def _decompose_bundle(self, offer: BundleOffer) -> dict:
        k = 2 if offer.variant == "duo" else 3
        value = None
        prices, bundle_price = offer.component_prices, offer.bundle_price
        if offer.family_id is not None:
            if offer.family_id >= len(self.families):
                raise ValueError(f"unknown family_id {offer.family_id}")
            fam = self.families[offer.family_id]
            prices = prices or fam["prices"][:k]
            bundle_price = bundle_price or fam[f"{offer.variant}_price"]
            value = fam[f"pmi_{offer.variant}"]
        if offer.joint_prob and offer.component_probs:
            value = pmi(offer.joint_prob, offer.component_probs)
        value = 0.0 if value is None else value
        return {"type": "bundle", "component_prices": prices, "bundle_price": bundle_price, "pmi": value,
                "list_savings": sum(prices) - bundle_price,
                "delta_p_b": bundle_advantage(prices, bundle_price, value)}

    # ---------------------------------------------------------------- hurdle
    def predict_hurdle(self, raw_offer: dict, raw_state: dict | None = None) -> dict:
        offer, state = parse_offer(raw_offer), ShopperState.model_validate(raw_state or {})
        if isinstance(offer, BundleOffer):
            raise ValueError("use /api/v1/predict-bundle for bundle offers")
        T, R, is_units, price, category = self.ladder(offer)
        pop = self.population(state, is_units, category)
        margin = self.cfg["data"]["categories"][offer.category]["margin"] if isinstance(offer, BasketOffer) \
            else self.cfg["economics"]["margin"]
        Tt = torch.tensor([T], dtype=torch.float32, device=self.device)
        Rt = torch.tensor([R], dtype=torch.float32, device=self.device)
        H = complexity(float(offer.multi_category), float(offer.exact_sku),
                       torch.tensor([T]) if is_units else torch.zeros(1, len(T)),
                       self.cfg["economics"]["friction_weights"]).to(self.device).expand_as(Tt)
        res = offer_optimizer.evaluate_ladder(self.cfg, self.hurdle, self.residuals["units" if is_units else "spend"],
                                              pop, Tt, Rt, H, is_units, price, margin)
        total = offer_optimizer.summarize(res)
        mean = lambda key: res[key][0].mean(0).tolist()
        p = res["p_qual"][0]
        weight = lambda key: ((res[key][0] * p).sum(0) / p.sum(0).clamp(min=1e-9)).tolist()
        tiers = [{"threshold": T[m], "reward": round(R[m], 2), "p_qual": mean("p_qual")[m],
                  "p_qual_no_offer": mean("p_organic")[m], "pi_bunch": weight("pi_bunch")[m],
                  "expected_excess": weight("excess")[m], "p_window_5pct": mean("p_window")[m]}
                 for m in range(len(T))]
        return {"shoppers": len(pop["baseline"]), "baseline": float(pop["baseline"].mean()), "margin": margin,
                "unit": "units" if is_units else "dollars", "tiers": tiers,
                "expected_incremental": float(total["incremental"][0]), "expected_reward": float(total["reward"][0]),
                "osr": float(total["osr"][0]),
                "osr_probabilistic": float(total["osr_probabilistic"][0]), "delta_gm": float(total["delta_gm"][0])}

    # ---------------------------------------------------------------- bundle
    def predict_bundle(self, raw: dict) -> dict:
        req = BundleRequest.model_validate(raw)
        if req.family_id >= len(self.families):
            raise ValueError(f"unknown family_id {req.family_id}")
        fam = self.families[req.family_id]
        state = ShopperState(shopper_id=req.shopper_id, segment=req.segment)
        pop = self.population(state)
        ids = pop["shopper"].cpu().numpy()
        n = len(ids)
        aff = self.shoppers[[f"affinity_{c}" for c in range(len(self.categories))]].to_numpy()[ids]
        prices = req.item_prices or fam["prices"]
        fill = lambda v: torch.full((n,), float(v), device=self.device)
        batch = {"segment": pop["segment"], "family": torch.full((n,), req.family_id, device=self.device),
                 "prices": torch.tensor(prices, dtype=torch.float32, device=self.device).expand(n, 3),
                 "duo": fill(req.duo_price or fam["duo_price"]), "trio": fill(req.trio_price or fam["trio_price"]),
                 "affinity": torch.as_tensor(aff[:, fam["categories"]] * len(self.categories),
                                             dtype=torch.float32, device=self.device),
                 "offered": fill(1)}
        fitted = self.bundle.parameters_dict()
        lambdas = [req.lambda_a or fitted["lambda_a"], req.lambda_b or fitted["lambda_b"]]
        costs = torch.tensor(fam["unit_costs"], dtype=torch.float32, device=self.device).expand(n, 3)
        with torch.no_grad():
            logp, ia, ib = self.bundle(batch, delta=req.delta_synergy, lambdas=lambdas)
            without = self.bundle({**batch, "offered": fill(0)}, delta=req.delta_synergy, lambdas=lambdas)[0].exp()
        probs = logp.exp()
        share = probs.mean(0).tolist()
        base = without.mean(0).tolist()
        names = ["none", "item_1", "item_2", "item_3", "all_separate", "bundle_duo", "bundle_trio"]
        return {"family": fam["name"], "shoppers": n, "item_prices": prices,
                "duo_price": float(batch["duo"][0]), "trio_price": float(batch["trio"][0]),
                "lambda_a": lambdas[0], "lambda_b": lambdas[1],
                "shares": dict(zip(names, share)), "shares_without_bundle": dict(zip(names, base)),
                "p_bundle": share[5] + share[6], "inclusive_value_a": float(ia.mean()),
                "inclusive_value_b": float(ib.mean()), **nested_logit_bundle.economics(probs, without, batch, costs)}

    # ---------------------------------------------------------------- optimizer
    def optimize(self, raw: dict) -> dict:
        req = OptimizeRequest.model_validate(raw)
        is_units = req.offer_type == "units"
        category = self.category_index(req.category) if is_units else 0
        pop = self.population(ShopperState(segment=req.segment), is_units, category)
        margin = req.margin or (self.cfg["data"]["categories"][req.category]["margin"] if is_units else None)
        result = offer_optimizer.optimize(
            self.cfg, self.hurdle, self.residuals[req.offer_type], pop, is_units=is_units,
            unit_price=float(self.category_price[category]) if is_units else 1.0, margin=margin, n_tiers=req.n_tiers,
            tau_osr=req.tau_osr, multi_category=req.multi_category, exact_sku=req.exact_sku)
        return {"offer_type": req.offer_type, "segment": req.segment, "category": req.category, **result}
