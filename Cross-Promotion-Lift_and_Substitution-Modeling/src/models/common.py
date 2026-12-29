"""Panel tensors and demand mathematics shared by training, evaluation and serving (NumPy only).

Array shapes: ``T`` weeks, ``N`` SKUs, ``F`` controls, ``S`` posterior draws.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_generator import CONTROLS, controls_matrix
from src.graph_builder import adjacency


def load_panel(data_dir: Path, ref_depth: float) -> dict:
    skus = pd.read_csv(data_dir / "skus.csv")
    panel = pd.read_csv(data_dir / "panel.csv")
    n = len(skus)
    wide = {c: panel[c].to_numpy().reshape(-1, n) for c in ("units", "discount_depth", "holiday")}
    depth = wide["discount_depth"]
    return {"skus": skus, "y": wide["units"].astype(float), "depth": depth, "promo": depth / ref_depth,
            "log_price": np.log1p(-depth),          # log(p_it / p_i^reg)
            "controls": controls_matrix(wide["holiday"][:, 0].astype(bool)), "control_names": CONTROLS}


def load_graph(data_dir: Path) -> dict:
    with np.load(data_dir / "graph.npz") as z:
        graph = {k: z[k] for k in z.files}
    for kind in ("sub", "comp"):
        rows, slots = np.nonzero(graph[f"{kind}_mask"])
        graph[f"{kind}_edges"] = (rows, graph[f"{kind}_idx"][rows, slots])
        graph[f"{kind}_adj"] = adjacency(graph[f"{kind}_idx"], graph[f"{kind}_mask"])
    return graph


def dense_gamma(edges: tuple[np.ndarray, np.ndarray], values: np.ndarray, n: int) -> np.ndarray:
    """Scatter edge coefficients (..., E) into (..., N, N); row = affected SKU, column = promoted SKU."""
    out = np.zeros(values.shape[:-1] + (n, n), dtype=np.float32)
    out[..., edges[0], edges[1]] = values
    return out


def gamma_parts(draws: dict, graph: dict) -> dict:
    """Per-draw dense substitute, complement and residual low-rank matrices (S, N, N)."""
    n = draws["beta"].shape[1]
    low = np.einsum("sim,sjm->sij", draws["U"], draws["V"]) * graph["m_outside"]
    return {"sub": dense_gamma(graph["sub_edges"], draws["gamma_sub"], n),
            "comp": dense_gamma(graph["comp_edges"], draws["gamma_comp"], n),
            "lowrank": low.astype(np.float32)}


def expected_units(draws: dict, graph: dict, log_price: np.ndarray, promo: np.ndarray,
                   controls: np.ndarray, batch: int = 100) -> np.ndarray:
    """Posterior-mean expected units (T, N)."""
    gamma = sum(gamma_parts(draws, graph).values())
    total = 0.0
    s = len(draws["beta"])
    for start in range(0, s, batch):
        part = slice(start, start + batch)
        base = controls @ draws["theta"][part].T                       # (T, b)
        log_mu = (draws["alpha"][part][None] + draws["beta"][part][None] * log_price[:, None, :]
                  + base[:, :, None] + np.einsum("tj,bij->tbi", promo, gamma[part]))
        total = total + np.exp(log_mu).sum(axis=1)
    return total / s
