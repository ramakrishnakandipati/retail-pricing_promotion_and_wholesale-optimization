r"""Two-level nested logit: a la carte (nest A) against promotional bundles (nest B), plus no purchase.

$$V_{u,B} = \sum_{k \in B} \alpha_{u,k} + \delta_{synergy} - \beta_{u,p} P_{bundle} - \gamma_{friction} I(\mathrm{Unwanted}_u \in B)$$

$$I_{u,N} = \ln \sum_{j \in N} e^{V_{u,j}/\lambda_N}, \qquad P_u(j) = \frac{e^{V_{u,j}/\lambda_N}}{e^{I_{u,N}}} \cdot \frac{e^{\lambda_N I_{u,N}}}{1 + \sum_M e^{\lambda_M I_{u,M}}}$$

The "1" is the no-purchase option (utility 0), which lets a bundle grow the category.
Nest A holds the three single items and "all three separately"; nest B holds the duo and trio bundles.
$\alpha_{u,k}$ = item intercept + segment offset + weight x (relative category affinity - 1).
Fitted by full-batch maximum likelihood, AdamW then L-BFGS, on the GPU.
"""
from __future__ import annotations

import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from src.utils import load_config, out_dir, read_json, seed_everything, write_json
from src.utils.device import get_device
from src.utils.logger import get_logger

UNITS_A = (1.0, 1.0, 1.0, 3.0)   # units sold by each nest-A alternative
UNITS_B = (2.0, 3.0)             # duo, trio


class NestedLogitBundle(nn.Module):
    def __init__(self, n_families: int, n_segments: int = 4, affinity_min: float = 0.4):
        super().__init__()
        self.affinity_min = affinity_min
        self.a_item = nn.Parameter(torch.zeros(n_families, 3))
        self.a_seg_free = nn.Parameter(torch.zeros(n_segments - 1))   # segment 0 is the reference
        self.w_affinity = nn.Parameter(torch.tensor(0.0))
        self.raw_beta = nn.Parameter(torch.zeros(n_segments))
        self.delta = nn.Parameter(torch.zeros(n_segments))
        self.raw_gamma = nn.Parameter(torch.tensor(0.0))
        self.raw_lambda = nn.Parameter(torch.tensor([1.0, 1.0]))

    def parameters_dict(self) -> dict:
        lam = torch.sigmoid(self.raw_lambda)
        return {"a_seg": [0.0] + self.a_seg_free.tolist(), "affinity_weight": self.w_affinity.item(),
                "beta": F.softplus(self.raw_beta).tolist(), "delta": self.delta.tolist(),
                "gamma": F.softplus(self.raw_gamma).item(), "lambda_a": lam[0].item(), "lambda_b": lam[1].item()}

    def utilities(self, batch: dict, delta=None):
        """Return (V_A, V_B) with shapes (n, 4) and (n, 2)."""
        seg = batch["segment"]
        a_seg = torch.cat([self.a_seg_free.new_zeros(1), self.a_seg_free])
        alpha = self.a_item[batch["family"]] + a_seg[seg][:, None] + self.w_affinity * (batch["affinity"] - 1)
        beta = F.softplus(self.raw_beta)[seg]
        gamma = F.softplus(self.raw_gamma)
        synergy = self.delta[seg] if delta is None else torch.full_like(beta, float(delta))
        unwanted = batch["affinity"] < self.affinity_min
        single = alpha - beta[:, None] * batch["prices"]
        va = torch.cat([single, single.sum(1, keepdim=True)], 1)
        vb = torch.stack([
            alpha[:, :2].sum(1) + synergy - beta * batch["duo"] - gamma * unwanted[:, :2].any(1),
            alpha.sum(1) + synergy - beta * batch["trio"] - gamma * unwanted.any(1)], 1)
        return va, vb

    def forward(self, batch: dict, delta=None, lambdas=None):
        """Log-probabilities over [none, 4 nest-A alternatives, 2 bundles] and the inclusive values."""
        va, vb = self.utilities(batch, delta)
        lam = torch.sigmoid(self.raw_lambda) if lambdas is None else torch.tensor(lambdas, device=va.device)
        ia = torch.logsumexp(va / lam[0], 1)
        ib = torch.logsumexp(vb / lam[1], 1)
        offered = batch["offered"] > 0.5
        nest_a = lam[0] * ia
        nest_b = torch.where(offered, lam[1] * ib, torch.full_like(ib, -1e9))
        top = torch.stack([torch.zeros_like(ia), nest_a, nest_b], 1)
        top = top - torch.logsumexp(top, 1, keepdim=True)
        logp = torch.cat([top[:, :1], va / lam[0] - ia[:, None] + top[:, 1:2], vb / lam[1] - ib[:, None] + top[:, 2:]], 1)
        return logp, ia, ib


def economics(probs_with, probs_without, batch: dict, costs) -> dict:
    """Unit volumes, BCR and gross margin per shopper, with and without the bundle on offer."""
    units_a = probs_with.new_tensor(UNITS_A)
    units_b = probs_with.new_tensor(UNITS_B)
    margin_single = batch["prices"] - costs
    margin_a = torch.cat([margin_single, margin_single.sum(1, keepdim=True)], 1)
    margin_b = torch.stack([batch["duo"] - costs[:, :2].sum(1), batch["trio"] - costs.sum(1)], 1)
    dq_bundle = (probs_with[:, 5:] * units_b).sum(1).mean()
    dq_alacarte = ((probs_with[:, 1:5] - probs_without[:, 1:5]) * units_a).sum(1).mean()
    gm_with = (probs_with[:, 1:5] * margin_a).sum(1) + (probs_with[:, 5:] * margin_b).sum(1)
    gm_without = (probs_without[:, 1:5] * margin_a).sum(1)
    return {"delta_q_bundle": dq_bundle.item(), "delta_q_alacarte": dq_alacarte.item(),
            "bcr": (-dq_alacarte / dq_bundle.clamp(min=1e-9)).item(),
            "delta_gm": (gm_with - gm_without).mean().item()}


def event_batch(events: pd.DataFrame, device) -> dict:
    f = lambda cols: torch.as_tensor(events[cols].to_numpy(copy=True), dtype=torch.float32, device=device)
    i = lambda col: torch.as_tensor(events[col].to_numpy(copy=True), device=device).long()
    return {"segment": i("segment"), "family": i("family_id"), "prices": f(["p1", "p2", "p3"]),
            "duo": f("duo_price"), "trio": f("trio_price"), "affinity": f(["aff_1", "aff_2", "aff_3"]),
            "offered": f("offered"), "choice": i("choice")}


def mean_nll(model, batch):
    return -model(batch)[0].gather(1, batch["choice"][:, None]).mean()


def fit(cfg: dict, model: NestedLogitBundle, train_batch: dict, log=None) -> None:
    """Full-batch maximum likelihood: AdamW, then L-BFGS."""
    hp = cfg["nested_logit"]
    free = [p for p in model.parameters() if p.requires_grad]
    adam = torch.optim.AdamW(free, lr=hp["adam_lr"], weight_decay=0.0)
    for step in range(hp["adam_steps"]):
        adam.zero_grad()
        loss = mean_nll(model, train_batch)
        loss.backward()
        adam.step()
        if log and step % 100 == 0:
            log.info("adam step %d nll %.5f", step, loss.item())
    lbfgs = torch.optim.LBFGS(free, max_iter=hp["lbfgs_iters"], line_search_fn="strong_wolfe",
                              tolerance_grad=1e-7, history_size=50)

    def closure():
        lbfgs.zero_grad()
        loss = mean_nll(model, train_batch)
        loss.backward()
        return loss

    lbfgs.step(closure)


def train(cfg: dict) -> dict:
    log = get_logger("nested_logit", cfg=cfg)
    seed_everything(cfg["seed"])
    device = get_device(cfg)
    data_dir = out_dir(cfg, "data")
    events = pd.read_parquet(data_dir / "bundle_events.parquet")
    n_families = len(read_json(data_dir / "bundle_catalog.json"))
    cut = int(len(events) * 0.8)
    train_batch, test_batch = event_batch(events.iloc[:cut], device), event_batch(events.iloc[cut:], device)
    model = NestedLogitBundle(n_families, affinity_min=cfg["economics"]["affinity_min"]).to(device)

    fit(cfg, model, train_batch, log)
    with torch.no_grad():
        report = {"device": device.type, "train_nll": mean_nll(model, train_batch).item(), "holdout_nll": mean_nll(model, test_batch).item(),
                  "train_rows": cut, "estimates": model.parameters_dict()}
    torch.save({"state_dict": model.state_dict(), "n_families": n_families, "affinity_min": model.affinity_min},
               out_dir(cfg, "models") / "nested_logit.pt")
    write_json(out_dir(cfg, "metrics") / "nested_logit_training.json", report)
    log.info("nested logit on %s: holdout nll %.5f, lambda_a %.3f, lambda_b %.3f", device.type, report["holdout_nll"],
             report["estimates"]["lambda_a"], report["estimates"]["lambda_b"])
    return report


def load(cfg: dict, device) -> NestedLogitBundle:
    blob = torch.load(out_dir(cfg, "models") / "nested_logit.pt", map_location=device, weights_only=True)
    model = NestedLogitBundle(blob["n_families"], affinity_min=blob["affinity_min"]).to(device)
    model.load_state_dict(blob["state_dict"])
    return model.eval()


if __name__ == "__main__":
    train(load_config())
