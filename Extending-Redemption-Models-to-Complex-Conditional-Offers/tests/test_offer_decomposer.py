import math

import pytest
import torch
from pydantic import ValidationError

from src.features.offer_decomposer import (bundle_advantage, complexity, hurdle_features, marginal_rate, parse_offer,
                                           pmi, threshold_distance)


def test_threshold_distance_is_zero_for_organic_qualifiers():
    assert threshold_distance(60.0, torch.tensor([45.0, 60.0, 80.0])).tolist() == [15.0, 0.0, 0.0]


def test_marginal_rate_by_hand():
    assert float(marginal_rate(3.0, torch.tensor(15.0))) == pytest.approx(3 / 15.01)
    assert float(marginal_rate(3.0, torch.tensor(0.0))) == pytest.approx(300.0)
    assert float(marginal_rate(3.0, torch.tensor(2.0), unit_price=3.5)) == pytest.approx(3 / 7.01)


def test_complexity_score():
    assert float(complexity(1, 1, 3, [0.5, 1.0, 0.3])) == pytest.approx(1.5 + 0.3 * math.log(4))
    assert float(complexity(0, 0, 0, [0.5, 1.0, 0.3])) == 0.0


def test_bundle_advantage_scales_with_affinity():
    value = pmi(0.02, [0.1, 0.1])
    assert value == pytest.approx(math.log(2))
    assert bundle_advantage([3.0, 4.0], 6.0, value) == pytest.approx(1.0 * (1 + math.log(2)))


def test_features_move_in_the_declared_directions():
    args = [torch.tensor(v) for v in (40.0, 60.0, 3.0, 0.5, 0.0, 1.0)]
    low = hurdle_features(*args)
    richer = hurdle_features(args[0], args[1], torch.tensor(6.0), *args[3:])
    assert (richer[:3] >= low[:3]).all() and torch.equal(richer[3:], low[3:])


@pytest.mark.parametrize("raw", [
    {"type": "coupon"},
    {"type": "multi_tier", "tiers": []},
    {"type": "multi_tier", "tiers": [{"threshold": 60, "reward": 3}, {"threshold": 50, "reward": 6}]},
    {"type": "basket", "category": "Snacks", "min_units": 3, "discount_pct": 1.5},
    {"type": "bundle"},
    {"type": "multi_tier", "tiers": [{"threshold": -1, "reward": 3}]},
])
def test_invalid_offers_are_rejected(raw):
    with pytest.raises((ValueError, ValidationError)):
        parse_offer(raw)
