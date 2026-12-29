"""Score every estimator in the flow, including the simple references, against the simulator truth.

``python -m src.evaluation.model_comparison`` (also run by ``python -m src.flow``).
Needs the artifacts of a finished pipeline run.
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

from src.models.endogeneity import pooled_elasticities, residuals
from src.utils.config import load_config, out_dir
from src.utils.gpu_utils import configure_env, torch_device


def compare(cfg: dict) -> dict:
    """{"warm"|"cold": {estimator: {mae, rmse}}}, also written to metrics/model_comparison.json."""
    data, models, metrics = (out_dir(cfg, n) for n in ("data", "models", "metrics"))
    skus = pd.read_csv(data / "skus.csv")
    truth = pd.read_csv(data / "sku_truth.csv").beta_true.to_numpy()
    train = pd.read_parquet(data / "panel_train.parquet")
    with open(models / "first_stage.pkl", "rb") as fh:
        stage = pickle.load(fh)
    warm = np.flatnonzero(~skus.is_cold.to_numpy())
    cold = np.flatnonzero(skus.is_cold.to_numpy())

    def score(pred, idx):
        err = pred - truth[idx]
        return {"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err**2).mean()))}

    v = residuals(stage, train, torch_device())
    rows = train.groupby("sku_idx").indices
    per_sku = np.array([pooled_elasticities(train.iloc[rows[i]], v[rows[i]]) for i in warm])
    result = {"warm": {"Per-SKU OLS (no correction)": score(per_sku[:, 0], warm),
                       "Per-SKU control function (no pooling)": score(per_sku[:, 1], warm)},
              "cold": {}}
    means = {}
    for key, label in (("taxonomy", "Taxonomy baseline"), ("graph_car", "Graph-CAR")):
        with open(models / f"{key}_svi.pkl", "rb") as fh:
            svi = pickle.load(fh)["median"]["beta"]
        means[key] = np.load(models / f"{key}_draws.npz")["beta"].mean(0)
        result["warm"][f"{label} (SVI)"] = score(np.asarray(svi), warm)
        result["warm"][f"{label} (NUTS)"] = score(means[key], warm)

    car = means["graph_car"]
    posterior = pd.read_csv(metrics / "sku_elasticities.csv")
    by_dept = pd.Series(car).groupby(skus.department.to_numpy()[warm]).mean()
    result["cold"]["Catalogue mean of warm SKUs"] = score(np.full(len(cold), car.mean()), cold)
    result["cold"]["Department mean"] = score(by_dept.loc[skus.department.to_numpy()[cold]].to_numpy(), cold)
    for key, label in (("taxonomy", "Taxonomy baseline"), ("graph_car", "Graph-CAR")):
        mean = posterior[posterior.model == key].set_index("sku_id").loc[skus.sku_id.iloc[cold], "mean"]
        result["cold"][label] = score(mean.to_numpy(), cold)

    (metrics / "model_comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    configure_env()
    print(json.dumps(compare(load_config()), indent=1))
