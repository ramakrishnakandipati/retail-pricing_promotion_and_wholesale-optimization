import numpy as np
import pytest
import torch

from src.features.offer_decomposer import hurdle_features
from src.models.baseline_estimator import PoissonBaseline, Residuals
from src.models.hurdle_bunching_net import HurdleBunchingNet, excess_cdf, excess_mean, excess_nll
from src.models.nested_logit_bundle import NestedLogitBundle
from src.utils import out_dir, read_json


def features(baseline, threshold, reward, friction):
    n = len(baseline)
    return hurdle_features(baseline, threshold, reward, friction, torch.zeros(n), torch.ones(n))


@pytest.mark.parametrize("seed", [0, 1])
def test_qualification_is_monotone_for_any_weights(seed):
    torch.manual_seed(seed)
    model = HurdleBunchingNet(10, hidden=16).eval()
    with torch.no_grad():
        for p in model.qualify.parameters():
            p.add_(torch.randn_like(p))
    base, T, H = torch.full((50,), 40.0), torch.full((50,), 60.0), torch.full((50,), 0.5)
    who = torch.zeros(50, dtype=torch.long)
    logit = lambda x: model(x, who, who)["logit"]
    by_reward = logit(features(base, T, torch.linspace(0.5, 20, 50), H))
    assert (by_reward.diff() >= -1e-5).all()
    by_friction = logit(features(base, T, torch.full((50,), 3.0), torch.linspace(0, 3, 50)))
    assert (by_friction.diff() <= 1e-5).all()


def test_mixture_density_is_consistent():
    out = {"pi_logit": torch.tensor([0.3]), "alpha": torch.tensor([2.0]), "beta": torch.tensor([0.4]),
           "sigma0": torch.tensor([1.0])}
    grid = torch.linspace(1e-3, 80, 200000)
    density = torch.exp(-excess_nll(out, grid))
    assert float(torch.trapezoid(density, grid)) == pytest.approx(1.0, abs=2e-3)
    assert float(torch.trapezoid(density * grid, grid)) == pytest.approx(float(excess_mean(out, torch.zeros(1))), rel=1e-2)
    assert float(excess_cdf(out, torch.tensor([80.0]))) == pytest.approx(1.0, abs=1e-4)


def test_baseline_distributions():
    ratios = np.array([0.5, 0.8, 1.2, 1.5])
    p, below = Residuals(ratios, "cpu").organic(torch.tensor([10.0]), torch.tensor([10.0]))
    assert float(p) == 0.5 and float(below) == pytest.approx(6.5)
    p, below = PoissonBaseline().organic(torch.tensor([1.0]), torch.tensor([2.0]))
    assert float(p) == pytest.approx(1 - np.exp(-2)) and float(below) == 0.0


def test_choice_probabilities_sum_to_one_and_respect_availability():
    torch.manual_seed(0)
    model = NestedLogitBundle(2)
    batch = {"segment": torch.tensor([0, 1]), "family": torch.tensor([0, 1]), "prices": torch.full((2, 3), 3.0),
             "duo": torch.full((2,), 5.0), "trio": torch.full((2,), 7.0), "affinity": torch.ones(2, 3),
             "offered": torch.tensor([1.0, 0.0])}
    probs = model(batch)[0].exp()
    assert probs.sum(1).tolist() == pytest.approx([1.0, 1.0])
    assert probs[1, 5:].sum().item() == pytest.approx(0.0, abs=1e-6)


def test_parameters_are_recovered(service, cfg):
    fitted, truth = service.bundle.parameters_dict(), cfg["bundle_truth"]
    assert fitted["lambda_a"] == pytest.approx(truth["lambda_a"], abs=0.05)
    assert fitted["lambda_b"] == pytest.approx(truth["lambda_b"], abs=0.05)
    betas = [s["beta"] for s in cfg["segments"].values()]
    assert fitted["beta"] == pytest.approx(betas, abs=0.05)


def test_holdout_quality(service, cfg):
    summary = read_json(out_dir(cfg, "metrics") / "evaluation_summary.json")
    assert summary["hurdle"]["auc"] > 0.85
    assert summary["hurdle"]["bce"] < 0.03
    osr = {k: v["osr_true"] for k, v in summary["by_segment"].items()}
    assert max(osr, key=osr.get) == "Organic Heavy Buyers"


def test_optimizer_respects_the_guardrails(service, cfg):
    result = service.optimize({"segment": "Budget Stretchers", "tau_osr": 0.4})
    assert result["feasible"]
    assert result["best"]["osr"] <= 0.4 + 1e-6
    assert result["best"]["redemption"] >= cfg["guardrails"]["min_redemption"]
    assert not service.optimize({"tau_osr": 0.0, "segment": "Organic Heavy Buyers"})["feasible"]


def test_flows_cover_each_offer_type_twice(service, cfg):
    data = read_json(out_dir(cfg, "metrics") / "flow_examples.json")
    assert sorted(f["kind"] for f in data["flows"]) == sorted(["multi_tier", "basket", "bundle"] * 2)
    for flow in data["flows"]:
        assert [s["name"] for s in flow["stages"]] == data["stages"]
        assert all(s["metrics"] for s in flow["stages"])
        assert flow["correct"] == ((flow["result"]["expected"] > 0) == (flow["result"]["true"] > 0))


def test_model_comparison_covers_every_stage(cfg):
    result = read_json(out_dir(cfg, "metrics") / "model_comparison.json")
    assert set(result) == {"baseline", "qualification", "bunching", "choice", "incrementality", "decision"}
    for stage, rows in result.items():
        assert len(rows) >= 3, stage
    assert sum("(used)" in r["model"] for r in result["qualification"]) == 1
