"""Score every estimator in the flow against the simulator truth (feeds the slide deck).

Run from the project root after run_e2e.sh:  python presentation/model_comparison.py
"""
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.models.endogeneity import pooled_elasticities, residuals  # noqa: E402
from src.utils.gpu_utils import torch_device  # noqa: E402

OUT = Path("outputs")
skus = pd.read_csv(OUT / "data/skus.csv")
truth = pd.read_csv(OUT / "data/sku_truth.csv").beta_true.to_numpy()
train = pd.read_parquet(OUT / "data/panel_train.parquet")
stage = pickle.load(open(OUT / "models/first_stage.pkl", "rb"))
warm = np.flatnonzero(~skus.is_cold.to_numpy())
cold = np.flatnonzero(skus.is_cold.to_numpy())


def score(pred, idx):
    err = pred - truth[idx]
    return {"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err**2).mean()))}


v = residuals(stage, train, torch_device())
per_sku = np.array([pooled_elasticities(train.iloc[rows], v[rows])
                    for rows in (np.flatnonzero(train.sku_idx.to_numpy() == i) for i in warm)])
result = {"warm": {"Per-SKU OLS (no correction)": score(per_sku[:, 0], warm),
                   "Per-SKU control function (no pooling)": score(per_sku[:, 1], warm)},
          "cold": {}}
means = {}
for key, label in (("taxonomy", "Taxonomy baseline"), ("graph_car", "Graph-CAR")):
    svi = pickle.load(open(OUT / f"models/{key}_svi.pkl", "rb"))["median"]["beta"]
    means[key] = np.load(OUT / f"models/{key}_draws.npz")["beta"].mean(0)
    result["warm"][f"{label} (SVI)"] = score(np.asarray(svi), warm)
    result["warm"][f"{label} (NUTS)"] = score(means[key], warm)

posterior = pd.read_csv(OUT / "metrics/sku_elasticities.csv")
warm_post = means["graph_car"]
result["cold"]["Catalogue mean of warm SKUs"] = score(np.full(len(cold), warm_post.mean()), cold)
by_dept = pd.Series(warm_post).groupby(skus.department.to_numpy()[warm]).mean()
result["cold"]["Department mean"] = score(by_dept.loc[skus.department.to_numpy()[cold]].to_numpy(), cold)
for key, label in (("taxonomy", "Taxonomy baseline"), ("graph_car", "Graph-CAR")):
    mean = posterior[posterior.model == key].set_index("sku_id").loc[skus.sku_id.iloc[cold], "mean"].to_numpy()
    result["cold"][label] = score(mean, cold)

(OUT / "metrics/model_comparison.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=1))
