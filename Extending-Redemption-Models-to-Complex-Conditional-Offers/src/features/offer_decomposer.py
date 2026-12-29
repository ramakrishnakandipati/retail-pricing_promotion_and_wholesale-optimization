r"""Structural offer decomposition, shared by training, serving, the UI and the optimizer.

Threshold distance        $\Delta B_{u,m} = \max(0, T_m - \hat B^0_{u,t})$
Marginal discount rate    $r_{marg,u,m} = R_m / (\Delta B_{u,m} + \epsilon)$
Hurdle complexity         $H_m = w_1 I(multi) + w_2 I(exact SKU) + w_3 \ln(1 + T_{m,units})$
Bundle price advantage    $\Delta P_B = (\sum_{k \in B} P_k - P_{bundle}) (1 + PMI(B))$

For unit-quantity hurdles the threshold distance is in units; it is converted to dollars with the
category unit price before entering ``r_marg`` so the rate stays dollars per dollar.
Parameter tables are in ``src/formulas.py``.
"""
from __future__ import annotations

import math
from typing import List, Literal, Optional, Union

import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator

MONO_UP = 3     # leading features that may only raise the qualification probability
MONO_DOWN = 3   # following features that may only lower it
N_FEATURES = 8


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Tier(Strict):
    threshold: float = Field(gt=0, le=100000)
    reward: float = Field(gt=0, le=100000)


class MultiTierOffer(Strict):
    """"Spend $X get $Y", one to three cumulative tiers."""
    type: Literal["multi_tier"]
    tiers: List[Tier] = Field(min_length=1, max_length=3)
    multi_category: bool = False
    exact_sku: bool = False

    @model_validator(mode="after")
    def increasing(self):
        for low, high in zip(self.tiers, self.tiers[1:]):
            if high.threshold <= low.threshold or high.reward <= low.reward:
                raise ValueError("tier thresholds and rewards must both increase")
        return self


class BasketOffer(Strict):
    """"Buy N items from a category, get Z% off"."""
    type: Literal["basket"]
    category: str
    min_units: int = Field(ge=1, le=50)
    discount_pct: float = Field(gt=0, lt=1)
    multi_category: bool = False
    exact_sku: bool = False


class BundleOffer(Strict):
    """Fixed-price bundle: a catalogue family, or explicit component prices."""
    type: Literal["bundle"]
    family_id: Optional[int] = Field(default=None, ge=0)
    variant: Literal["duo", "trio"] = "trio"
    component_prices: Optional[List[float]] = Field(default=None, min_length=2, max_length=10)
    bundle_price: Optional[float] = Field(default=None, gt=0)
    component_probs: Optional[List[float]] = None
    joint_prob: Optional[float] = Field(default=None, gt=0, le=1)

    @model_validator(mode="after")
    def complete(self):
        if self.family_id is None and (self.component_prices is None or self.bundle_price is None):
            raise ValueError("give family_id, or component_prices with bundle_price")
        if self.component_prices and min(self.component_prices) <= 0:
            raise ValueError("component prices must be positive")
        if self.component_probs and any(not 0 < p <= 1 for p in self.component_probs):
            raise ValueError("component probabilities must be in (0, 1]")
        return self


Offer = Union[MultiTierOffer, BasketOffer, BundleOffer]


def parse_offer(raw: dict) -> Offer:
    kinds = {"multi_tier": MultiTierOffer, "basket": BasketOffer, "bundle": BundleOffer}
    if not isinstance(raw, dict) or raw.get("type") not in kinds:
        raise ValueError(f"offer.type must be one of {sorted(kinds)}")
    return kinds[raw["type"]].model_validate(raw)


def threshold_distance(threshold, baseline):
    return torch.clamp(threshold - baseline, min=0.0)


def marginal_rate(reward, distance, unit_price=1.0, eps: float = 0.01):
    return reward / (distance * unit_price + eps)


def complexity(multi_category, exact_sku, units, weights):
    w1, w2, w3 = weights
    units = torch.as_tensor(units, dtype=torch.float32)
    return w1 * torch.as_tensor(multi_category, dtype=torch.float32) + \
        w2 * torch.as_tensor(exact_sku, dtype=torch.float32) + w3 * torch.log1p(units)


def pmi(joint: float, marginals) -> float:
    return math.log(joint / math.prod(marginals))


def bundle_advantage(prices, bundle_price: float, pmi_value: float = 0.0) -> float:
    return (sum(prices) - bundle_price) * (1.0 + pmi_value)


def hurdle_features(baseline, threshold, reward, friction, is_units, unit_price, eps: float = 0.01):
    """Network inputs, broadcast over any leading shape. ``reward`` is always in dollars.

    Order: MONO_UP features, MONO_DOWN features, then free context (hurdle type, threshold size).
    """
    baseline, threshold, reward, friction, is_units, unit_price = torch.broadcast_tensors(
        baseline, threshold, reward, friction, is_units, unit_price)
    distance = threshold_distance(threshold, baseline)
    rate = marginal_rate(reward, distance, unit_price, eps)
    ratio = baseline.clamp(min=0.05) / threshold
    return torch.stack([
        torch.log1p(rate) / 3.0,
        torch.log(ratio).clamp(-3, 3),
        reward / (threshold * unit_price) * 5.0,
        distance / threshold * 3.0,
        torch.log1p(distance * unit_price) / 3.0,
        friction,
        is_units,
        torch.log(threshold) / 4.0,
    ], dim=-1)
