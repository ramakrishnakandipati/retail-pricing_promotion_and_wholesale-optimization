r"""Sparse dual-graph neighbourhoods and collinearity diagnostics.

Substitutes:
$$\mathcal S_i=\{j\ne i: Subcat(i)=Subcat(j)\land\cos(e_i,e_j)>\tau_{sub}\land PMI(i,j)<\tau_{co}\}$$
(top $K_{sub}$ by cosine). Complements:
$$\mathcal C_i=\{k: Subcat(i)\ne Subcat(k)\land PMI(i,k)>\tau_{comp}\land Support(i,k)\ge s_{min}\}$$
(top $K_{comp}$ by PMI), with $PMI(i,k)=\log\frac{P(i,k)}{P(i)P(k)}$.
``M_outside`` marks pairs outside $\mathcal S_i\cup\mathcal C_i$ (diagonal excluded).
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import torch

from src.utils import get_logger, load_config, log_gpu, out_dir, torch_device, write_json


def sku_embeddings(skus: pd.DataFrame, device, text_dim: int = 64) -> torch.Tensor:
    """Attribute one-hots, price tier and a hashed bag of description words, L2-normalised."""
    blocks = [(1.2, pd.get_dummies(skus.subcategory)), (0.6, pd.get_dummies(skus.category)),
              (0.5, pd.get_dummies(skus.segment)), (0.3, pd.get_dummies(skus.brand))]
    parts = [w * torch.tensor(b.to_numpy(np.float32), device=device) for w, b in blocks]
    text = torch.zeros(len(skus), text_dim, device=device)
    for row, description in enumerate(skus.description):
        for word in description.lower().split():
            text[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % text_dim] += 1.0
    parts.append(0.6 * torch.nn.functional.normalize(text, dim=1))
    log_price = torch.tensor(np.log(skus.price_reg.to_numpy(np.float32)), device=device)
    parts.append(0.3 * ((log_price - log_price.mean()) / log_price.std()).unsqueeze(1))
    return torch.nn.functional.normalize(torch.cat(parts, dim=1), dim=1)


def basket_statistics(baskets: pd.DataFrame, sku_ids: list[str], device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (PMI, joint support) computed from the basket-SKU incidence matrix."""
    position = {s: i for i, s in enumerate(sku_ids)}
    rows = torch.tensor(pd.factorize(baskets.basket_id)[0], device=device)
    cols = torch.tensor(baskets.sku_id.map(position).to_numpy(), device=device)
    incidence = torch.zeros(int(rows.max()) + 1, len(sku_ids), device=device)
    incidence[rows, cols] = 1.0
    n_basket = incidence.shape[0]
    support = (incidence.T @ incidence) / n_basket
    marginal = support.diagonal()
    pmi = torch.log((support + 0.5 / n_basket) / torch.outer(marginal, marginal))
    return pmi, support


def top_neighbors(score: np.ndarray, eligible: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(score)
    idx, mask = np.zeros((n, k), dtype=np.int32), np.zeros((n, k), dtype=bool)
    for i in range(n):
        candidates = np.flatnonzero(eligible[i])
        chosen = candidates[np.argsort(-score[i, candidates], kind="stable")][:k]
        idx[i, :len(chosen)], mask[i, :len(chosen)] = chosen, True
    return idx, mask


def adjacency(idx: np.ndarray, mask: np.ndarray) -> np.ndarray:
    n = len(idx)
    out = np.zeros((n, n), dtype=bool)
    rows, slots = np.nonzero(mask)
    out[rows, idx[rows, slots]] = True
    return out


def build_graph(skus, baskets, gcfg: dict, device) -> dict:
    embedding = sku_embeddings(skus, device)
    cosine = embedding @ embedding.T
    pmi, support = basket_statistics(baskets, skus.sku_id.tolist(), device)
    cos, pmi, support = cosine.cpu().numpy(), pmi.cpu().numpy(), support.cpu().numpy()
    subcat = skus.subcategory.to_numpy()
    same = subcat[:, None] == subcat[None, :]
    other = ~np.eye(len(skus), dtype=bool)
    sub_idx, sub_mask = top_neighbors(cos, same & other & (cos > gcfg["tau_sub"]) & (pmi < gcfg["tau_co"]),
                                      gcfg["k_sub"])
    comp_idx, comp_mask = top_neighbors(pmi, ~same & (pmi > gcfg["tau_comp"]) & (support >= gcfg["s_min"]),
                                        gcfg["k_comp"])
    outside = other & ~adjacency(sub_idx, sub_mask) & ~adjacency(comp_idx, comp_mask)
    return {"sub_idx": sub_idx, "sub_mask": sub_mask, "comp_idx": comp_idx, "comp_mask": comp_mask,
            "m_outside": outside, "cosine": cos, "pmi": pmi, "support": support,
            "embeddings": embedding.cpu().numpy()}


def vif(columns: np.ndarray, device) -> np.ndarray:
    """Variance inflation factors = diagonal of the inverse correlation matrix."""
    x = torch.tensor(columns, device=device, dtype=torch.float64)
    keep = x.std(dim=0) > 0
    out = np.ones(x.shape[1])
    if keep.sum() > 1:
        z = x[:, keep]
        z = (z - z.mean(0)) / z.std(0)
        corr = z.T @ z / (len(z) - 1)
        corr += 1e-8 * torch.eye(len(corr), device=device, dtype=torch.float64)
        out[keep.cpu().numpy()] = torch.linalg.inv(corr).diagonal().cpu().numpy()
    return out


def vif_diagnostics(depth: np.ndarray, graph: dict, device) -> dict:
    """VIF of the promotion regressors in each SKU equation, before and after pruning."""
    n = depth.shape[1]
    sparse = adjacency(graph["sub_idx"], graph["sub_mask"]) | adjacency(graph["comp_idx"], graph["comp_mask"])
    before, after = [], []
    for i in range(n):
        full = [j for j in range(n) if j != i]
        pruned = np.flatnonzero(sparse[i]).tolist()
        before.append(vif(depth[:, [i] + full], device)[1:])
        after.append(vif(depth[:, [i] + pruned], device)[1:] if pruned else np.ones(1))

    def stats(values):
        flat = np.concatenate(values)
        return {"mean": float(flat.mean()), "median": float(np.median(flat)), "p95": float(np.percentile(flat, 95)),
                "max": float(flat.max()), "share_above_5": float((flat > 5).mean()),
                "columns_per_equation": float(np.mean([len(v) for v in values]))}

    return {"before": stats(before), "after": stats(after),
            "per_sku_max_before": [float(v.max()) for v in before],
            "per_sku_max_after": [float(v.max()) for v in after]}


def main() -> None:
    cfg = load_config()
    log = get_logger(cfg, "graph")
    device = torch_device(cfg)
    data = out_dir(cfg, "data")
    skus = pd.read_csv(data / "skus.csv")
    baskets = pd.read_csv(data / "baskets.csv")
    panel = pd.read_csv(data / "panel.csv")

    graph = build_graph(skus, baskets, cfg["graph"], device)
    np.savez_compressed(data / "graph.npz", **graph)

    train = panel[panel.week <= cfg["data"]["train_weeks"]]
    depth = train.discount_depth.to_numpy().reshape(-1, len(skus))
    report = vif_diagnostics(depth, graph, device)
    truth = np.load(data / "ground_truth.npz")
    for kind in ("sub", "comp"):
        learned = adjacency(graph[f"{kind}_idx"], graph[f"{kind}_mask"])
        actual = truth[f"gamma_{kind}"] != 0
        hit = int((learned & actual).sum())
        report[f"{kind}_edges"] = {"learned": int(learned.sum()), "true": int(actual.sum()),
                                   "precision": hit / max(int(learned.sum()), 1),
                                   "recall": hit / max(int(actual.sum()), 1)}
    write_json(out_dir(cfg, "metrics") / "graph_vif_diagnostics.json", report)
    log_gpu(cfg, "graph_builder")
    log.info("graph built on %s: sub %s, comp %s; max VIF %.1f -> %.1f", device, report["sub_edges"],
             report["comp_edges"], report["before"]["max"], report["after"]["max"])


if __name__ == "__main__":
    main()
