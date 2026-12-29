r"""Multi-signal product similarity graph, computed on GPU with PyTorch.

$$W^{emb}_{ij}=\max\!\left(0,\frac{e_i^\top e_j}{\|e_i\|_2\|e_j\|_2}\right)\mathbb{I}(j\in\mathcal N_k(i)),\qquad
W^{pmi}_{ij}=\frac{\max\left(0,\log\frac{P(i,j)}{P(i)P(j)}\right)}{-\log P(i,j)}\mathbb{I}(C_{ij}\ge c_{min},\,j\in\mathcal N^{pmi}_k(i)),\qquad
W^{attr}_{ij}=\frac{|A_i\cap A_j|}{|A_i\cup A_j|}\mathbb{I}(j\in\mathcal N^{attr}_k(i))$$

$$W_{ij}=\sum_{m\in\mathcal M_i}\tilde\alpha_m W^{(m)}_{ij},\quad
\tilde\alpha_m=\alpha_m\Big/\sum_{r\in\mathcal M_i}\alpha_r,\quad W\leftarrow\tfrac12(W+W^\top),\ W_{ii}=0$$

| Symbol | Meaning |
|---|---|
| $e_i$ | text embedding of SKU $i$ |
| $\mathcal N_k(i)$ | top-$k$ neighbours of $i$ |
| $C_{ij}$, $B$ | co-occurrence count and number of baskets; $P(i,j)=C_{ij}/B$ |
| $c_{min}$ | minimum co-occurrence support |
| $A_i$ | attribute set (brand, size, price tier, dietary tags) |
| $\mathcal M_i$ | modalities available for SKU $i$ (no `pmi` without receipts) |
| $\alpha_m$ | base fusion weight |

The PMI term is divided by $-\log P(i,j)$ (normalised PMI) so that it lies in
$[0,1]$ like the other two signals before fusion. It is also cut to the top-$k$
per row: ``c_min`` alone leaves a graph that is far from sparse.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from src.utils.config import ensure_dirs, load_config, out_dir
from src.utils.gpu_utils import audit, configure_env, torch_device
from src.utils.logging_utils import get_logger

MODALITIES = ("emb", "pmi", "attr")


def attribute_set(brand: str, size: str, price_tier: str, dietary_tags) -> set[str]:
    if isinstance(dietary_tags, str):
        dietary_tags = dietary_tags.split("|")
    elif not isinstance(dietary_tags, (list, tuple, set)):
        dietary_tags = []  # NaN from an empty CSV cell
    tags = {f"tag={t.strip()}" for t in dietary_tags if str(t).strip()}
    return {f"brand={brand}", f"size={size}", f"tier={price_tier}"} | tags


def multi_hot(sets: list[set[str]], vocab: list[str], device) -> torch.Tensor:
    pos = {v: k for k, v in enumerate(vocab)}
    mat = torch.zeros(len(sets), len(vocab), device=device)
    for row, items in enumerate(sets):
        cols = [pos[a] for a in items if a in pos]
        mat[row, cols] = 1.0
    return mat


def load_encoder(name: str, device):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, device=str(device))


def embed(encoder, texts: list[str]) -> torch.Tensor:
    return encoder.encode(texts, convert_to_tensor=True, normalize_embeddings=True, batch_size=256,
                          show_progress_bar=False).float()


def topk_mask(sim: torch.Tensor, k: int) -> torch.Tensor:
    """Keep each row's k largest non-negative entries, zero elsewhere."""
    values, idx = torch.topk(sim, min(k, sim.shape[1]), dim=1)
    out = torch.zeros_like(sim)
    return out.scatter_(1, idx, values.clamp_min(0.0))


def jaccard(a: torch.Tensor, b: torch.Tensor, b_sizes: torch.Tensor | None = None) -> torch.Tensor:
    inter = a @ b.T
    sizes_b = b.sum(1) if b_sizes is None else b_sizes
    union = a.sum(1, keepdim=True) + sizes_b[None, :] - inter
    return inter / union.clamp_min(1.0)


def pmi_matrix(baskets: pd.DataFrame, warm_idx: np.ndarray, c_min: int, device):
    """Normalised positive PMI among warm SKUs and each SKU's basket count."""
    col = pd.Series(np.arange(len(warm_idx)), index=warm_idx)
    b_codes = pd.factorize(baskets.basket_id)[0]
    n_baskets = int(b_codes.max()) + 1
    incidence = torch.zeros(n_baskets, len(warm_idx), device=device)
    incidence[torch.as_tensor(b_codes, device=device),
              torch.as_tensor(col.loc[baskets.sku_idx].to_numpy(copy=True), device=device)] = 1.0
    counts = incidence.T @ incidence
    c_i = torch.diagonal(counts).clone()
    joint = counts / n_baskets
    marg = c_i / n_baskets
    pmi = torch.log(joint.clamp_min(1e-12) / (marg[:, None] * marg[None, :]).clamp_min(1e-12))
    npmi = (pmi.clamp_min(0.0) / (-torch.log(joint.clamp_min(1e-12)))).clamp(0.0, 1.0)
    npmi[counts < c_min] = 0.0
    npmi.fill_diagonal_(0.0)
    return npmi, c_i


def fuse(mods: dict[str, torch.Tensor], active: dict[str, torch.Tensor], alpha: dict[str, float]) -> torch.Tensor:
    """Row-wise fusion with weights re-normalised over each SKU's active modalities."""
    weights = torch.stack([alpha[m] * active[m].float() for m in MODALITIES], dim=1)
    weights = weights / weights.sum(1, keepdim=True)
    return sum(weights[:, k:k + 1] * mods[m] for k, m in enumerate(MODALITIES))


def build_warm_graph(emb: torch.Tensor, attrs: torch.Tensor, pmi: torch.Tensor, counts: torch.Tensor,
                     gcfg: dict):
    n = emb.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=emb.device)
    cos = emb @ emb.T
    mods = {"emb": topk_mask(cos.masked_fill(eye, -1.0), gcfg["top_k"]),
            "pmi": topk_mask(pmi, gcfg["pmi_top_k"]),
            "attr": topk_mask(jaccard(attrs, attrs).masked_fill(eye, -1.0), gcfg["attr_top_k"])}
    ones = torch.ones(n, dtype=torch.bool, device=emb.device)
    active = {"emb": ones, "attr": ones, "pmi": counts > 0}
    w = fuse(mods, active, gcfg["alpha"])
    w = 0.5 * (w + w.T)
    w.fill_diagonal_(0.0)
    # k_min floor: every node keeps at least k_min embedding neighbours, so d_i > 0
    short = torch.nonzero((w > 0).sum(1) < gcfg["k_min"]).flatten()
    if len(short):
        vals, idx = torch.topk(cos.masked_fill(eye, -2.0)[short], gcfg["k_min"], dim=1)
        for row, node in enumerate(short.tolist()):
            floor = gcfg["alpha"]["emb"] * vals[row].clamp_min(1e-3)
            w[node, idx[row]] = torch.maximum(w[node, idx[row]], floor)
            w[idx[row], node] = w[node, idx[row]]
    return w, {m: 0.5 * (v + v.T) for m, v in mods.items()}


def attach(new_emb: torch.Tensor, new_attrs: torch.Tensor, warm_emb: torch.Tensor, warm_attrs: torch.Tensor,
           gcfg: dict, new_attr_sizes: torch.Tensor | None = None):
    """Attach unseen SKUs to the warm graph using only `emb` and `attr` (no receipts).

    Returns (W_new x warm, per-modality matrices). ``new_attr_sizes`` carries |A_u|
    when some attributes of a new SKU are outside the training vocabulary.
    """
    cos = new_emb @ warm_emb.T
    union_sizes = new_attrs.sum(1) if new_attr_sizes is None else new_attr_sizes
    inter = new_attrs @ warm_attrs.T
    jac = inter / (union_sizes[:, None] + warm_attrs.sum(1)[None, :] - inter).clamp_min(1.0)
    mods = {"emb": topk_mask(cos, gcfg["top_k"]), "attr": topk_mask(jac, gcfg["attr_top_k"]),
            "pmi": torch.zeros_like(cos)}
    ones = torch.ones(len(new_emb), dtype=torch.bool, device=new_emb.device)
    active = {"emb": ones, "attr": ones, "pmi": ~ones}
    w = fuse(mods, active, gcfg["alpha"])
    vals, idx = torch.topk(cos, gcfg["k_min"], dim=1)
    floor = gcfg["alpha"]["emb"] * vals.clamp_min(1e-3)
    w.scatter_(1, idx, torch.maximum(w.gather(1, idx), floor))
    return w, mods


def main() -> None:
    configure_env()
    cfg = load_config()
    ensure_dirs(cfg)
    log = get_logger(cfg, "graph")
    device = torch_device()
    gcfg = cfg["graph"]
    data, out = out_dir(cfg, "data"), out_dir(cfg, "graph")

    skus = pd.read_csv(data / "skus.csv")
    baskets = pd.read_parquet(data / "baskets.parquet")
    warm = np.flatnonzero(~skus.is_cold.to_numpy())
    cold = np.flatnonzero(skus.is_cold.to_numpy())

    encoder = load_encoder(gcfg["encoder"], device)
    emb = embed(encoder, skus.description.tolist())
    sets = [attribute_set(r.brand, r.size, r.price_tier, r.dietary_tags) for r in skus.itertuples()]
    vocab = sorted(set().union(*[sets[i] for i in warm]))
    attrs = multi_hot(sets, vocab, device)
    sizes = torch.tensor([len(s) for s in sets], dtype=torch.float32, device=device)

    pmi, counts = pmi_matrix(baskets, warm, gcfg["c_min"], device)
    w, mods = build_warm_graph(emb[warm], attrs[warm], pmi, counts, gcfg)
    w_cold, cold_mods = attach(emb[cold], attrs[cold], emb[warm], attrs[warm], gcfg, sizes[cold])

    def save(name: str, tensor: torch.Tensor):
        matrix = sp.csr_matrix(tensor.cpu().numpy().astype(np.float64))
        sp.save_npz(out / f"{name}.npz", matrix)
        return matrix

    w_np = save("W_warm", w)
    for m in MODALITIES:
        save(f"W_warm_{m}", mods[m])
        save(f"W_cold_{m}", cold_mods[m])
    w_cold_np = save("W_cold", w_cold)
    np.save(out / "embeddings.npy", emb.cpu().numpy())
    np.save(out / "warm_idx.npy", warm)
    np.save(out / "cold_idx.npy", cold)

    coo = sp.triu(w_np, k=1).tocoo()
    ids = skus.sku_id.to_numpy()
    pd.DataFrame({"source": ids[warm[coo.row]], "target": ids[warm[coo.col]], "weight": coo.data}).to_csv(
        out / "edges.csv", index=False)

    degree = np.asarray(w_np.sum(1)).ravel()
    cold_degree = np.asarray(w_cold_np.sum(1)).ravel()
    stats = {"n_warm": int(len(warm)), "n_cold": int(len(cold)), "n_edges": int(coo.nnz),
             "density": float(w_np.nnz / (len(warm) * (len(warm) - 1))),
             "degree_min": float(degree.min()), "degree_mean": float(degree.mean()),
             "degree_max": float(degree.max()), "cold_degree_mean": float(cold_degree.mean()),
             "min_neighbors": int(np.diff(w_np.indptr).min()),
             "edges_per_modality": {m: int((mods[m] > 0).sum().item() // 2) for m in MODALITIES},
             "symmetric": bool(abs(w_np - w_np.T).max() < 1e-7)}
    (out / "graph_stats.json").write_text(json.dumps(stats, indent=2))
    (out_dir(cfg, "models") / "encoder.json").write_text(json.dumps(
        {"encoder": gcfg["encoder"], "attribute_vocab": vocab, "graph": gcfg}, indent=2))
    audit(cfg, "graph", include_jax=False)
    log.info("graph: %s", stats)


if __name__ == "__main__":
    main()
